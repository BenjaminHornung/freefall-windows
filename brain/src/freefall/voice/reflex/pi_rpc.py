"""Warm Pi RPC (pi --mode rpc --no-session) reflex brain."""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Mapping, Sequence

from ..prompt import build_reflex_prefix, build_reflex_user_turn, parse_micro_program_response
from .base import (
    ProcessGoneError,
    ReflexBrainError,
    ReflexPlanResult,
    ReflexTurnContext,
    WarmProcess,
    cache_hit_from_usage,
    coerce_turn_context,
    resolve_command,
    split_reflex_output,
)
from .stream_cli import split_command_template


class _TurnError(Exception):
    """Pi answered a turn with an explicit error."""


def build_pi_rpc_command(
    *,
    executable: str = "pi",
    model: str | None = None,
    provider: str | None = None,
    isolated: bool = True,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the verified Pi RPC argv (--mode rpc --no-session)."""
    if provider and not model:
        raise ValueError("--provider requires --model for pi")
    argv = [executable, "--mode", "rpc", "--no-session"]
    if provider:
        argv.extend(["--provider", provider])
    if model:
        argv.extend(["--model", model])
    if isolated:
        argv.extend(
            [
                "--no-tools",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
            ]
        )
    argv.extend(str(arg) for arg in extra_args)
    return argv


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts)


class PiRpcBrain:
    """One warm Pi RPC process reused across reflex utterances."""

    def __init__(
        self,
        *,
        command: str | Sequence[str] | None = None,
        executable: str = "pi",
        model: str | None = None,
        provider: str | None = None,
        isolated: bool = True,
        extra_args: Sequence[str] = (),
        timeout_s: float = 20.0,
        max_turns: int = 10,
        idle_ttl_s: float = 290.0,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if command is not None:
            tokens = split_command_template(command) if isinstance(command, str) else tuple(str(a) for a in command)
            if not tokens:
                raise ValueError("pi command must not be empty")
            argv = list(tokens)
        else:
            argv = build_pi_rpc_command(
                executable=executable,
                model=model,
                provider=provider,
                isolated=isolated,
                extra_args=extra_args,
            )
        self.backend = "pi-fast"
        self._argv = resolve_command(argv)
        self.timeout_s = float(timeout_s)
        self.max_turns = int(max_turns)
        self.idle_ttl_s = float(idle_ttl_s)
        self._cwd = cwd
        self._env = dict(env) if env is not None else None
        self._lock = asyncio.Lock()
        self._runner: WarmProcess | None = None
        self._process_turns = 0
        self._sent_prefix = False
        self._turn_count = 0
        self._request_id = 0
        self._last_used = 0.0

    @property
    def command_argv(self) -> list[str]:
        return list(self._argv)

    @property
    def is_warm(self) -> bool:
        return self._runner is not None and self._runner.alive

    @property
    def pid(self) -> int | None:
        return self._runner.pid if self._runner is not None else None

    async def warm(self) -> None:
        async with self._lock:
            await self._ensure_process_locked()

    async def close(self) -> None:
        async with self._lock:
            await self._stop_process_locked()

    async def plan(
        self,
        utterance: str,
        ctx: ReflexTurnContext | Mapping[str, Any] | None = None,
    ) -> ReflexPlanResult:
        turn_ctx = coerce_turn_context(ctx)
        async with self._lock:
            for attempt in range(2):
                runner = await self._ensure_process_locked()
                user_text = build_reflex_user_turn(
                    utterance,
                    screen_summary=turn_ctx.screen_summary,
                    ledger_tail=turn_ctx.ledger_tail,
                    active_window=turn_ctx.active_window,
                )
                if not self._sent_prefix:
                    user_text = build_reflex_prefix() + "\n" + user_text
                started = time.perf_counter()
                try:
                    raw_text, cache_hit = await self._execute_turn(runner, user_text)
                except ProcessGoneError:
                    await self._stop_process_locked()
                    if attempt == 0:
                        continue
                    raise ReflexBrainError("warm pi RPC process exited during turn") from None
                except TimeoutError:
                    await self._stop_process_locked()
                    raise
                except _TurnError as exc:
                    await self._stop_process_locked()
                    raise ReflexBrainError(str(exc)) from exc
                self._sent_prefix = True
                self._process_turns += 1
                self._turn_count += 1
                self._last_used = time.monotonic()
                latency_ms = (time.perf_counter() - started) * 1000.0
                parsed = parse_micro_program_response(raw_text)
                lines, say, handoff = split_reflex_output(parsed)
                return ReflexPlanResult(
                    lines=lines,
                    say=say,
                    handoff=handoff,
                    latency_ms=latency_ms,
                    cache_hit=cache_hit,
                    backend=self.backend,
                    turn_count=self._turn_count,
                )
        raise ReflexBrainError("warm pi RPC could not complete the turn")

    async def _ensure_process_locked(self) -> WarmProcess:
        now = time.monotonic()
        reroll = False
        if self._runner is not None:
            if not self._runner.alive:
                reroll = True
            elif self.max_turns > 0 and self._process_turns >= self.max_turns:
                reroll = True
            elif self.idle_ttl_s > 0 and self._last_used > 0 and now - self._last_used > self.idle_ttl_s:
                reroll = True
        if reroll:
            await self._stop_process_locked()
        if self._runner is None:
            await self._start_process_locked()
        assert self._runner is not None
        return self._runner

    async def _start_process_locked(self) -> None:
        env = {**os.environ, **self._env} if self._env else None
        runner = WarmProcess(self._argv, cwd=self._cwd, env=env)
        await runner.start()
        self._runner = runner
        self._process_turns = 0
        self._sent_prefix = False
        self._last_used = time.monotonic()

    async def _stop_process_locked(self) -> None:
        runner = self._runner
        self._runner = None
        if runner is not None:
            await runner.close()

    async def _next_event(self, runner: WarmProcess, deadline: float) -> dict[str, Any]:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for warm pi RPC response")
        event = await runner.next_event(remaining)
        if event is None:
            detail = runner.stderr_tail.strip()
            raise ProcessGoneError(f"warm pi RPC exited{': ' + detail[-300:] if detail else ''}")
        return event

    async def _execute_turn(self, runner: WarmProcess, user_text: str) -> tuple[str, bool | None]:
        runner.drain_pending()
        self._request_id += 1
        request_id = str(self._request_id)
        await runner.send_json({"id": request_id, "type": "prompt", "message": user_text})
        deadline = asyncio.get_running_loop().time() + self.timeout_s
        assistant_text = ""
        cache_hit: bool | None = None
        saw_assistant = False
        while True:
            event = await self._next_event(runner, deadline)
            kind = event.get("type")
            if kind == "response" and str(event.get("id")) == request_id:
                if not event.get("success", False):
                    raise _TurnError(str(event.get("error") or "pi prompt failed"))
                data = event.get("data") if isinstance(event.get("data"), dict) else {}
                if data.get("disposition") == "handled":
                    return assistant_text.strip(), cache_hit
            elif kind == "extension_ui_request":
                if event.get("method") in {"select", "confirm", "input", "editor"}:
                    await runner.send_json(
                        {"type": "extension_ui_response", "id": event.get("id"), "cancelled": True}
                    )
            elif kind in {"message_end", "turn_end"}:
                message = event.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    saw_assistant = True
                    text = _extract_content_text(message.get("content"))
                    if text:
                        assistant_text = text
                    usage_hit = cache_hit_from_usage(message.get("usage"))
                    if usage_hit is not None:
                        cache_hit = usage_hit if cache_hit is None else (cache_hit or usage_hit)
                    if message.get("stopReason") == "error" or message.get("errorMessage"):
                        raise _TurnError(str(message.get("errorMessage") or "pi assistant error"))
            elif kind == "agent_end":
                messages = event.get("messages")
                if isinstance(messages, list) and not saw_assistant:
                    for message in reversed(messages):
                        if isinstance(message, dict) and message.get("role") == "assistant":
                            if not assistant_text:
                                assistant_text = _extract_content_text(message.get("content"))
                            usage_hit = cache_hit_from_usage(message.get("usage"))
                            if usage_hit is not None:
                                cache_hit = usage_hit if cache_hit is None else (cache_hit or usage_hit)
                            break
            elif kind == "agent_settled":
                if event.get("aborted"):
                    raise _TurnError("pi turn aborted")
                return assistant_text.strip(), cache_hit


WarmPiRpcBrain = PiRpcBrain
