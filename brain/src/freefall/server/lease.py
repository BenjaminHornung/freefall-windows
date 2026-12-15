"""Host-agnostic action lease shared by MCP, planner tasks and Live Voice.

Live Voice always wins: when it starts acting it preempts an in-flight MCP or
planner action immediately. MCP mutations fail fast while voice is acting or
inside the short trailing cooldown, so a stale plan can never race a command
the user just finished speaking. Read-only operations never take the lease.
"""
from __future__ import annotations

import asyncio
import inspect
import threading
import time
from typing import Any, Callable

OWNERS = ("voice", "mcp", "task")
DEFAULT_COOLDOWN_S = 1.5


class BusyVoiceError(ValueError):
    """A mutating MCP call was rejected because voice is acting or cooling down."""

    def __init__(self, reason: str, *, code: str = "busy_voice"):
        self.code = code
        self.reason = str(reason)
        super().__init__(f"{self.code}: {self.reason}")

    def to_dict(self) -> dict[str, str]:
        return {"error": self.code, "code": self.code, "reason": self.reason}


class LeaseBusyError(ValueError):
    """Another exclusive owner currently holds the lease."""

    def __init__(self, reason: str, *, code: str = "busy"):
        self.code = code
        self.reason = str(reason)
        super().__init__(f"{self.code}: {self.reason}")


class LeaseToken:
    """Handle for one acquired lease; supports sync/async context and await."""

    def __init__(self, lease: "ActionLease", owner: str, *, preempted_owner: str | None = None):
        self.lease = lease
        self.owner = owner
        self.preempted_owner = preempted_owner
        self.preempted = False
        self.preempted_by_user_voice = False
        self.released = False
        self.preempt_error: str | None = None
        self._active = True
        self._pending_preempt: Any = None
        self._scheduled_preempt: asyncio.Task | None = None

    @property
    def active(self) -> bool:
        return self._active and not self.released

    async def _run_pending_preempt(self) -> None:
        pending, self._pending_preempt = self._pending_preempt, None
        if pending is None:
            return
        try:
            await pending
        except Exception as exc:  # preemption must never stop voice from acting
            self.preempt_error = f"{type(exc).__name__}: {exc}"[:300]

    def __enter__(self) -> "LeaseToken":
        pending = self._pending_preempt
        if pending is not None and inspect.isawaitable(pending):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                try:
                    asyncio.run(self._run_pending_preempt())
                except Exception as exc:
                    self.preempt_error = f"{type(exc).__name__}: {exc}"[:300]
            else:
                self._scheduled_preempt = loop.create_task(self._run_pending_preempt())
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False

    async def __aenter__(self) -> "LeaseToken":
        await self._run_pending_preempt()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False

    def __await__(self):
        async def _wait() -> "LeaseToken":
            await self._run_pending_preempt()
            return self

        return _wait().__await__()

    def release(self) -> bool:
        return self.lease.release(self)


class ActionLease:
    """Single-writer lease with voice preemption and a trailing MCP cooldown."""

    def __init__(
        self,
        ledger=None,
        *,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock: Callable[[], float] | None = None,
    ):
        self.ledger = ledger
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._clock = clock or time.monotonic
        self.owner: str | None = None
        self.cooldown_until: float = 0.0
        self.preempted_by_user_voice: bool = False
        self.last_preempted_owner: str | None = None
        self._tokens: list[LeaseToken] = []
        self._lock = threading.RLock()

    @property
    def current_owner(self) -> str | None:
        return self.owner

    def cooldown_remaining(self) -> float:
        return max(0.0, self.cooldown_until - self._clock())

    def note_fresh_observe(self) -> None:
        """A fresh observation clears the voice trailing cooldown."""
        with self._lock:
            self.cooldown_until = 0.0

    def acquire(self, owner: str, *, preempt_cb=None) -> LeaseToken:
        if owner not in OWNERS:
            raise ValueError(f"unknown lease owner {owner!r}")
        now = self._clock()
        with self._lock:
            current = self.owner
            if owner == "voice":
                preempted_owner = None
                if current in ("mcp", "task"):
                    preempted_owner = current
                    for old in self._tokens:
                        old._active = False
                        old.preempted = True
                        old.preempted_by_user_voice = True
                    self._tokens.clear()
                    self.last_preempted_owner = current
                    self.preempted_by_user_voice = True
                elif current is None:
                    self.preempted_by_user_voice = False
                self.owner = "voice"
                token = LeaseToken(self, owner, preempted_owner=preempted_owner)
                self._tokens.append(token)
            elif owner == "mcp":
                if current == "voice":
                    raise BusyVoiceError("voice is currently acting; re-observe before mutating")
                if now < self.cooldown_until:
                    left = max(0.0, self.cooldown_until - now)
                    raise BusyVoiceError(
                        f"voice just finished acting ({left:.2f}s cooldown); "
                        "re-observe with fresh=true before mutating"
                    )
                if current not in (None, "mcp"):
                    raise LeaseBusyError(f"{current} action is currently running", code="busy_task")
                self.owner = "mcp"
                token = LeaseToken(self, owner)
                self._tokens.append(token)
            else:  # task
                if current == "voice":
                    raise BusyVoiceError("voice is currently acting", code="busy_voice")
                if current not in (None, "task"):
                    raise LeaseBusyError(f"{current} action is currently running", code="busy_mcp")
                self.owner = "task"
                token = LeaseToken(self, owner)
                self._tokens.append(token)

        pending = None
        if owner == "voice" and token.preempted_owner is not None:
            if preempt_cb is not None:
                try:
                    result = preempt_cb()
                    if inspect.isawaitable(result):
                        pending = result
                except Exception as exc:
                    token.preempt_error = f"{type(exc).__name__}: {exc}"[:300]
            token._pending_preempt = pending
            self._record_preemption(token.preempted_owner, token.preempt_error)
        return token

    def _record_preemption(self, preempted_owner: str, error: str | None = None) -> None:
        if self.ledger is None:
            return
        detail: dict[str, Any] = {
            "preempted_owner": preempted_owner,
            "preempted_by_user_voice": True,
        }
        if error:
            detail["preempt_error"] = error
        try:
            self.ledger.append(
                source="voice",
                kind="preempted",
                summary=f"Voice preempted {preempted_owner} action",
                lines=[],
                ok=error is None,
                window=None,
                detail=detail,
            )
        except Exception:
            pass

    def release(self, token: LeaseToken | None = None) -> bool:
        with self._lock:
            if token is None:
                if not self._tokens:
                    return False
                token = self._tokens[-1]
            if token not in self._tokens:
                token.released = True
                token._active = False
                return False
            self._tokens.remove(token)
            token.released = True
            token._active = False
            if not self._tokens:
                previous = self.owner
                self.owner = None
                if previous == "voice":
                    self.cooldown_until = self._clock() + self.cooldown_s
            return True

    def clear_cooldown(self) -> None:
        self.note_fresh_observe()


__all__ = [
    "OWNERS",
    "ActionLease",
    "BusyVoiceError",
    "LeaseBusyError",
    "LeaseToken",
]
