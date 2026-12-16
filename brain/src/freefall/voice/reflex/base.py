"""Reflex-brain protocol, result types and shared warm-process plumbing."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_STREAM_LIMIT = 16 * 1024 * 1024


class ReflexBrainError(RuntimeError):
    """A warm reflex CLI process could not complete a turn."""


class ProcessGoneError(ReflexBrainError):
    """The warm subprocess exited or its stdin closed."""


@dataclass
class ReflexTurnContext:
    """Dynamic per-turn context appended after the frozen static prefix."""

    screen_summary: str = ""
    ledger_tail: str = ""
    active_window: str = ""


@dataclass
class ReflexPlanResult:
    """Parsed micro-program and metadata for one reflex turn."""

    lines: list[str] = field(default_factory=list)
    say: str | None = None
    handoff: str | None = None
    latency_ms: float = 0.0
    cache_hit: bool | None = None
    backend: str = ""
    turn_count: int = 0


def coerce_turn_context(ctx: Any) -> ReflexTurnContext:
    """Accept ReflexTurnContext, router dicts and duck-typed context objects."""
    if ctx is None:
        return ReflexTurnContext()
    if isinstance(ctx, ReflexTurnContext):
        return ctx
    if isinstance(ctx, Mapping):
        active = ctx.get("active_window") or ctx.get("window") or ctx.get("title") or ""
        screen = ctx.get("screen_summary") or ctx.get("screen") or ctx.get("uia_diff") or ctx.get("ocr_diff") or ""
        ledger = (
            ctx.get("ledger_tail")
            or ctx.get("ledger")
            or ctx.get("recent_actions")
            or ""
        )
        if isinstance(screen, (dict, list)):
            screen = json.dumps(screen, ensure_ascii=False, sort_keys=True, default=str)
        if isinstance(ledger, (dict, list)):
            if isinstance(ledger, list):
                ledger = "\n".join(str(item) for item in ledger)
            else:
                ledger = json.dumps(ledger, ensure_ascii=False, sort_keys=True, default=str)
        consumed = {
            "active_window",
            "window",
            "title",
            "screen_summary",
            "screen",
            "uia_diff",
            "ocr_diff",
            "ledger_tail",
            "ledger",
            "recent_actions",
        }
        extras = {
            str(key): value
            for key, value in ctx.items()
            if key not in consumed and value not in (None, "")
        }
        if extras and not str(screen).strip():
            screen = "Context: " + json.dumps(extras, ensure_ascii=False, sort_keys=True, default=str)
        return ReflexTurnContext(
            screen_summary=str(screen or ""),
            ledger_tail=str(ledger or ""),
            active_window=str(active or ""),
        )
    return ReflexTurnContext(
        screen_summary=str(getattr(ctx, "screen_summary", "") or getattr(ctx, "screen", "") or ""),
        ledger_tail=str(getattr(ctx, "ledger_tail", "") or getattr(ctx, "ledger", "") or ""),
        active_window=str(getattr(ctx, "active_window", "") or getattr(ctx, "window", "") or ""),
    )


@runtime_checkable
class ReflexBrain(Protocol):
    """A warm, low-latency planner used by Live Voice."""

    async def warm(self) -> None: ...

    async def plan(self, utterance: str, ctx: ReflexTurnContext) -> ReflexPlanResult: ...

    async def close(self) -> None: ...

    @property
    def is_warm(self) -> bool: ...


def split_reflex_output(parsed: Sequence[str]) -> tuple[list[str], str | None, str | None]:
    """Split parsed model lines into executable lines, spoken reply and handoff."""
    lines: list[str] = []
    say: str | None = None
    handoff: str | None = None
    for item in parsed:
        stripped = item.lstrip()
        upper = stripped.upper()
        if upper.startswith("HANDOFF:"):
            reason = stripped[8:].strip()
            if reason:
                handoff = reason
            continue
        if upper.startswith("SAY:"):
            reply = stripped[4:].strip()
            if reply:
                say = reply
            continue
        lines.append(item)
    return lines, say, handoff


_CACHE_READ_KEYS = (
    "cache_read_input_tokens",
    "cacheReadInputTokens",
    "cache_read_tokens",
    "cacheRead",
)


def cache_hit_from_usage(data: Any) -> bool | None:
    """Inspect Claude/agy/Pi usage payloads for cache-read token accounting."""
    if isinstance(data, dict):
        found = False
        for key in _CACHE_READ_KEYS:
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                found = True
                if value > 0:
                    return True
        for value in data.values():
            if isinstance(value, (dict, list)):
                nested = cache_hit_from_usage(value)
                if nested is True:
                    return True
                if nested is False:
                    found = True
        return False if found else None
    if isinstance(data, list):
        found = False
        for value in data:
            nested = cache_hit_from_usage(value)
            if nested is True:
                return True
            if nested is False:
                found = True
        return False if found else None
    return None


def resolve_command(argv: Sequence[str]) -> list[str]:
    """Resolve an executable on PATH while preserving explicit paths."""
    items = [str(a) for a in argv]
    if not items:
        raise ValueError("command must not be empty")
    first = items[0]
    if os.path.exists(first) or os.sep in first or "/" in first:
        return items
    found = shutil.which(first)
    if found:
        items[0] = found
    return items


class WarmProcess:
    """One warm NDJSON subprocess with background stdout and stderr readers."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.argv = resolve_command(argv)
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self.proc: asyncio.subprocess.Process | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._eof = False
        self._stderr_tail = ""

    @property
    def pid(self) -> int | None:
        if self.proc is None or self.proc.returncode is not None:
            return None
        return self.proc.pid

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and not self._eof

    @property
    def stderr_tail(self) -> str:
        return self._stderr_tail

    async def start(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            return
        self._queue = asyncio.Queue()
        self._eof = False
        self._stderr_tail = ""
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "limit": _STREAM_LIMIT,
        }
        if self.cwd is not None:
            kwargs["cwd"] = self.cwd
        if self.env is not None:
            kwargs["env"] = self.env
        if _CREATE_NO_WINDOW:
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        try:
            self.proc = await asyncio.create_subprocess_exec(*self.argv, **kwargs)
        except OSError:
            # A .cmd/.bat wrapper can require cmd.exe on some Windows setups.
            if os.name == "nt" and self.argv and self.argv[0].lower().endswith((".cmd", ".bat")):
                comspec = os.environ.get("COMSPEC", "cmd.exe")
                cmdline = subprocess.list2cmdline(self.argv)
                self.proc = await asyncio.create_subprocess_exec(comspec, "/d", "/s", "/c", cmdline, **kwargs)
            else:
                raise
        self._stdout_task = asyncio.create_task(self._read_stdout(self.proc))
        self._stderr_task = asyncio.create_task(self._read_stderr(self.proc))

    async def _read_stdout(self, proc: asyncio.subprocess.Process) -> None:
        try:
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    await self._queue.put(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        finally:
            self._eof = True
            with contextlib.suppress(Exception):
                await self._queue.put(None)

    async def _read_stderr(self, proc: asyncio.subprocess.Process) -> None:
        try:
            assert proc.stderr is not None
            while True:
                chunk = await proc.stderr.read(4096)
                if not chunk:
                    break
                self._stderr_tail = (self._stderr_tail + chunk.decode("utf-8", errors="replace"))[-4000:]
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def send_json(self, obj: dict[str, Any]) -> None:
        if not self.alive or self.proc is None or self.proc.stdin is None:
            raise ProcessGoneError("warm CLI process is not running")
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.proc.stdin.write(data)
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise ProcessGoneError(f"failed to write to warm CLI: {exc}") from exc

    async def next_event(self, timeout: float | None = None) -> dict[str, Any] | None:
        try:
            if timeout is None:
                return await self._queue.get()
            return await asyncio.wait_for(self._queue.get(), timeout=max(0.0, timeout))
        except asyncio.TimeoutError:
            raise TimeoutError("timed out waiting for warm CLI response") from None

    def drain_pending(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    async def close(self) -> None:
        proc = self.proc
        tasks = [t for t in (self._stdout_task, self._stderr_task) if t is not None]
        self.proc = None
        self._stdout_task = None
        self._stderr_task = None
        self._eof = True
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    if not proc.stdin.is_closing():
                        proc.stdin.close()
                    await asyncio.wait_for(proc.stdin.wait_closed(), timeout=0.5)
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    await self._terminate_tree(proc)
            else:
                with contextlib.suppress(Exception):
                    await proc.wait()
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    async def _terminate_tree(proc: asyncio.subprocess.Process) -> None:
        if os.name == "nt" and proc.pid:
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/PID",
                    str(proc.pid),
                    "/T",
                    "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW,
                )
                await asyncio.wait_for(killer.wait(), timeout=3.0)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                if proc.returncode is not None:
                    return
            except Exception:
                pass
        with contextlib.suppress(Exception):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
