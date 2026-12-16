"""Warm NDJSON stream-json CLI reflex brain (Claude Code and Antigravity)."""
from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import tempfile
import time
from dataclasses import dataclass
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
    split_reflex_output,
)

_SYSTEM_PROMPT_PLACEHOLDERS = ("{system_prompt_file}", "{prompt_file}")


class _TurnError(Exception):
    """The CLI answered a turn with an explicit error."""


def split_command_template(template: str) -> tuple[str, ...]:
    """Split a user-configured command template into argv tokens."""
    text = template.strip()
    if not text:
        raise ValueError("command template must not be empty")
    if os.name == "nt":
        tokens = shlex.split(text, posix=False)
        cleaned: list[str] = []
        for token in tokens:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
                token = token[1:-1]
            cleaned.append(token)
        return tuple(cleaned)
    return tuple(shlex.split(text))


@dataclass(frozen=True)
class StreamCliProfile:
    """How to start one warm stream-json CLI process."""

    name: str
    command: tuple[str, ...]
    dialect: str = "claude"  # "claude" or "agy"
    system_prompt_delivery: str = "first_turn"  # "file" or "first_turn"
    model: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.command, str):
            object.__setattr__(self, "command", split_command_template(self.command))
        elif not isinstance(self.command, tuple):
            object.__setattr__(self, "command", tuple(str(token) for token in self.command))
        if self.dialect not in {"claude", "agy"}:
            raise ValueError(f"unknown stream CLI dialect {self.dialect!r}")
        if self.system_prompt_delivery not in {"file", "first_turn"}:
            raise ValueError(f"unknown system prompt delivery {self.system_prompt_delivery!r}")
        if not self.command:
            raise ValueError("stream CLI command must not be empty")
        if self.system_prompt_delivery == "file" and not any(
            marker in token for token in self.command for marker in _SYSTEM_PROMPT_PLACEHOLDERS
        ):
            raise ValueError("file system prompt delivery needs a {system_prompt_file} placeholder")

    def command_argv(self, *, system_prompt_file: str | None = None) -> list[str]:
        if self.system_prompt_delivery == "file" and not system_prompt_file:
            raise ValueError("this profile needs a static system prompt file")
        path = system_prompt_file or ""
        argv: list[str] = []
        for token in self.command:
            value = token
            for marker in _SYSTEM_PROMPT_PLACEHOLDERS:
                value = value.replace(marker, path)
            argv.append(value)
        return argv

    def argv(self, *, system_prompt_file: str | None = None) -> list[str]:
        return self.command_argv(system_prompt_file=system_prompt_file)

    @classmethod
    def from_command(
        cls,
        name: str,
        command: str | Sequence[str],
        *,
        dialect: str | None = None,
        system_prompt_delivery: str | None = None,
        model: str | None = None,
    ) -> "StreamCliProfile":
        tokens = split_command_template(command) if isinstance(command, str) else tuple(str(t) for t in command)
        if not tokens:
            raise ValueError("stream CLI command must not be empty")
        if dialect is None:
            exe = os.path.basename(tokens[0]).lower()
            dialect = "agy" if "agy" in exe else "claude"
        if system_prompt_delivery is None:
            has_placeholder = any(
                marker in token for token in tokens for marker in _SYSTEM_PROMPT_PLACEHOLDERS
            )
            system_prompt_delivery = "file" if has_placeholder else "first_turn"
        return cls(
            name=name,
            command=tokens,
            dialect=dialect,
            system_prompt_delivery=system_prompt_delivery,
            model=model,
        )


def _claude_profile(name: str, model: str) -> StreamCliProfile:
    return StreamCliProfile(
        name=name,
        command=(
            "claude",
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--system-prompt-file",
            "{system_prompt_file}",
            "--tools",
            "",
            "--exclude-dynamic-system-prompt-sections",
            "--model",
            model,
        ),
        dialect="claude",
        system_prompt_delivery="file",
        model=model,
    )


def _agy_profile(name: str, model: str) -> StreamCliProfile:
    # Verified against the installed agy 1.5.31 CLI:
    # * `-p --input-format stream-json` treats `--input-format` as the prompt;
    #   `-p ""` attaches an empty inline prompt and lets stream-json drive turns.
    # * `--effort none` is advertised in --help but rejected by every available
    #   model ("has no 'none' effort" / "conflicts with --effort=none"), so the
    #   presets encode low effort in the verified `-low` model names instead.
    return StreamCliProfile(
        name=name,
        command=(
            "agy",
            "-p",
            "",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--model",
            model,
        ),
        dialect="agy",
        system_prompt_delivery="first_turn",
        model=model,
    )


STREAM_CLI_PRESETS: dict[str, StreamCliProfile] = {
    "claude-haiku": _claude_profile("claude-haiku", "haiku"),
    "claude-sonnet": _claude_profile("claude-sonnet", "sonnet"),
    "agy-hydrogen": _agy_profile("agy-hydrogen", "gemini-4-hydrogen"),
    # No Flash model is exposed by the installed agy 1.5.31 model list; the
    # lowest-latency verified choice is Hydrogen at low effort.
    "agy-flash": _agy_profile("agy-flash", "gemini-4-hydrogen-low"),
}
PROFILES = STREAM_CLI_PRESETS
STREAM_CLI_PROFILES = STREAM_CLI_PRESETS


def get_stream_cli_profile(name: str) -> StreamCliProfile:
    key = name.strip().lower()
    aliases = {"claude": "claude-haiku", "agy": "agy-hydrogen"}
    key = aliases.get(key, key)
    try:
        return STREAM_CLI_PRESETS[key]
    except KeyError as exc:
        known = ", ".join(sorted(STREAM_CLI_PRESETS))
        raise ValueError(f"unknown stream CLI profile {name!r}; known: {known}") from exc


def profile_from_command(
    command: str | Sequence[str],
    *,
    name: str = "custom",
    dialect: str | None = None,
    system_prompt_delivery: str | None = None,
    model: str | None = None,
) -> StreamCliProfile:
    """Build a custom StreamCliProfile from `voice_cli_command` or argv."""
    return StreamCliProfile.from_command(
        name,
        command,
        dialect=dialect,
        system_prompt_delivery=system_prompt_delivery,
        model=model,
    )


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


class StreamCliBrain:
    """One warm stream-json CLI process reused across reflex utterances."""

    def __init__(
        self,
        profile: StreamCliProfile | str = "claude-haiku",
        *,
        timeout_s: float = 20.0,
        max_turns: int = 10,
        idle_ttl_s: float = 290.0,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.profile = get_stream_cli_profile(profile) if isinstance(profile, str) else profile
        self.backend = self.profile.name
        self.timeout_s = float(timeout_s)
        self.max_turns = int(max_turns)
        self.idle_ttl_s = float(idle_ttl_s)
        self._cwd = cwd
        self._env = dict(env) if env is not None else None
        self._lock = asyncio.Lock()
        self._runner: WarmProcess | None = None
        self._prompt_file: str | None = None
        self._process_turns = 0
        self._sent_prefix = False
        self._turn_count = 0
        self._last_used = 0.0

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
            if self._prompt_file:
                with contextlib.suppress(OSError):
                    os.unlink(self._prompt_file)
                self._prompt_file = None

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
                if self.profile.system_prompt_delivery == "first_turn" and not self._sent_prefix:
                    user_text = build_reflex_prefix() + "\n" + user_text
                started = time.perf_counter()
                try:
                    raw_text, cache_hit = await self._execute_turn(runner, user_text)
                except ProcessGoneError:
                    await self._stop_process_locked()
                    if attempt == 0:
                        continue
                    raise ReflexBrainError("warm stream CLI exited during turn") from None
                except TimeoutError:
                    await self._stop_process_locked()
                    raise
                except _TurnError as exc:
                    await self._stop_process_locked()
                    raise ReflexBrainError(str(exc)) from exc
                if self.profile.system_prompt_delivery == "first_turn":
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
        raise ReflexBrainError("warm stream CLI could not complete the turn")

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
        prompt_path = self._ensure_prompt_file() if self.profile.system_prompt_delivery == "file" else None
        argv = self.profile.command_argv(system_prompt_file=prompt_path)
        env = {**os.environ, **self._env} if self._env else None
        runner = WarmProcess(argv, cwd=self._cwd, env=env)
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

    def _ensure_prompt_file(self) -> str:
        if self._prompt_file and os.path.exists(self._prompt_file):
            return self._prompt_file
        fd, path = tempfile.mkstemp(prefix="freefall-reflex-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_reflex_prefix())
        self._prompt_file = path
        return path

    def _input_message(self, user_text: str) -> dict[str, Any]:
        if self.profile.dialect == "claude":
            return {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": user_text}],
                },
                "parent_tool_use_id": None,
            }
        return {"event": "user", "message": {"content": user_text}}

    async def _execute_turn(self, runner: WarmProcess, user_text: str) -> tuple[str, bool | None]:
        runner.drain_pending()
        await runner.send_json(self._input_message(user_text))
        deadline = asyncio.get_running_loop().time() + self.timeout_s
        if self.profile.dialect == "claude":
            return await self._read_claude_turn(runner, deadline)
        return await self._read_agy_turn(runner, deadline)

    async def _next_event(self, runner: WarmProcess, deadline: float) -> dict[str, Any]:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for warm stream CLI response")
        event = await runner.next_event(remaining)
        if event is None:
            detail = runner.stderr_tail.strip()
            raise ProcessGoneError(f"warm stream CLI exited{': ' + detail[-300:] if detail else ''}")
        return event

    async def _read_claude_turn(self, runner: WarmProcess, deadline: float) -> tuple[str, bool | None]:
        assistant_parts: list[str] = []
        cache_hit: bool | None = None
        while True:
            event = await self._next_event(runner, deadline)
            kind = event.get("type")
            if kind == "assistant":
                message = event.get("message") if isinstance(event.get("message"), dict) else {}
                text = _extract_content_text(message.get("content"))
                if text:
                    assistant_parts.append(text)
                usage_hit = cache_hit_from_usage(message.get("usage"))
                if usage_hit is not None:
                    cache_hit = usage_hit if cache_hit is None else (cache_hit or usage_hit)
            elif kind == "result":
                usage_hit = cache_hit_from_usage(event)
                if usage_hit is not None:
                    cache_hit = usage_hit if cache_hit is None else (cache_hit or usage_hit)
                subtype = str(event.get("subtype", ""))
                if event.get("is_error") or subtype.startswith("error"):
                    errors = event.get("errors")
                    detail = event.get("result") or event.get("error") or ""
                    if not detail and isinstance(errors, list):
                        detail = "; ".join(str(e) for e in errors)
                    raise _TurnError(str(detail or subtype or "claude turn failed"))
                text = "\n".join(part for part in assistant_parts if part).strip()
                if not text and isinstance(event.get("result"), str):
                    text = event["result"].strip()
                return text, cache_hit
            elif kind == "error":
                detail = event.get("error") or event.get("message") or "claude stream error"
                raise _TurnError(str(detail))

    async def _read_agy_turn(self, runner: WarmProcess, deadline: float) -> tuple[str, bool | None]:
        while True:
            event = await self._next_event(runner, deadline)
            if event.get("event") != "result":
                continue
            payload = event.get("result") if isinstance(event.get("result"), dict) else {}
            cache_hit = cache_hit_from_usage(payload.get("usage"))
            status = str(payload.get("status", "")).upper()
            finished = str(payload.get("finished_reason", "")).lower()
            if status in {"ERROR", "FAILED"} or payload.get("error") or finished in {"error", "interrupted"}:
                detail = payload.get("error") or payload.get("response") or status or finished
                raise _TurnError(str(detail or "agy turn failed"))
            response = payload.get("response")
            return (response.strip() if isinstance(response, str) else ""), cache_hit


WarmStreamCliBrain = StreamCliBrain
