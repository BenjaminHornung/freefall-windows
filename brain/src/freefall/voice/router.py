"""VoiceRouter: STT -> barge-in -> dictate/fast-lane/reflex -> handoff.

Routing order for one final transcript:

1. instant barge-in check (`Stopp`/`Stop`/`Abbrechen`/...) preempts active work;
2. `dictate_to_chat` mode emits a `type` paste into the focused window;
3. deterministic `parse_fastlane` runs locally with zero LLM tokens;
4. otherwise an optional duck-typed `reflex_brain.plan(utterance, ctx)` runs;
5. otherwise the utterance is recorded as a `handoff` entry in the ledger.

Every route records `timings` (`stt_ms`, `route_ms`, `exec_ms`, `total_ms`) and
emits state changes for the HUD overlay (`idle`, `armed`, `recording`,
`transcribing`, `acting`, `handed_off`).
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..audio.stt import STT
from .fastlane import FastLaneMatch, parse_fastlane
from .ptt import PTTStateMachine, is_barge_in_stop


class ReflexBrain(Protocol):
    """Optional pluggable planning brain (duck-typed)."""

    def plan(self, utterance: str, ctx: dict[str, Any]) -> Any: ...


class VoiceExecutor(Protocol):
    """Actions the router may call; any method may be sync or async."""

    def act(self, lines: list[str], *, fallback_lines: list[str] | None = None) -> Any: ...
    def window(self, op: str, *, target: str | None = None) -> Any: ...
    def workspace(self, op: str, *, target: str | None = None) -> Any: ...


@dataclass
class RouteResult:
    kind: str  # stop | dictate | fastlane | reflex | handoff | empty
    utterance: str = ""
    match: FastLaneMatch | None = None
    lines: list[str] = field(default_factory=list)
    fallback_lines: list[str] = field(default_factory=list)
    op: str = ""
    target: str | None = None
    executed: bool = False
    exec_result: Any = None
    reflex_result: Any = None
    handoff: dict[str, Any] | None = None
    ledger_entry: dict[str, Any] | None = None
    barge_in: bool = False
    reason: str = ""
    error: str | None = None
    context: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(
        default_factory=lambda: {
            "stt_ms": 0.0,
            "route_ms": 0.0,
            "exec_ms": 0.0,
            "total_ms": 0.0,
        }
    )

    @property
    def text(self) -> str:
        return self.utterance


@dataclass
class _PlannedAction:
    kind: str = "none"  # act | window | workspace | none
    lines: list[str] = field(default_factory=list)
    fallback_lines: list[str] = field(default_factory=list)
    op: str = ""
    target: str | None = None


def _chain_callbacks(
    first: Callable[[str], Any] | None,
    second: Callable[[str], Any] | None,
) -> Callable[[str], Any] | None:
    if first is None:
        return second
    if second is None:
        return first

    def chained(state: str) -> Any:
        left = first(state)
        right = second(state)
        if inspect.isawaitable(left) or inspect.isawaitable(right):
            async def collect() -> None:
                if inspect.isawaitable(left):
                    await left
                if inspect.isawaitable(right):
                    await right

            return collect()
        return None

    return chained


class VoiceRouter:
    """Coordinates local STT, barge-in, fast-lane, reflex and handoff."""

    def __init__(
        self,
        stt: STT,
        *,
        mode: str | None = None,
        ptt: PTTStateMachine | None = None,
        reflex_brain: ReflexBrain | None = None,
        executor: VoiceExecutor | None = None,
        ledger: Any | None = None,
        context: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
        on_state_change: Callable[[str], Any] | None = None,
        silence_ms: int = 350,
        speech_threshold_db: float = -45.0,
    ) -> None:
        if reflex_brain is not None and not callable(getattr(reflex_brain, "plan", None)):
            raise TypeError("reflex_brain must provide a callable plan(utterance, ctx)")
        if ledger is not None and not (
            isinstance(ledger, list)
            or callable(ledger)
            or callable(getattr(ledger, "record", None))
            or callable(getattr(ledger, "append", None))
        ):
            raise TypeError("ledger must be a list, callable, or expose record()/append()")
        self.stt = stt
        self.reflex_brain = reflex_brain
        self.executor = executor
        self.context = context
        self.on_state_change = on_state_change
        self.timings: dict[str, float] = {
            "stt_ms": 0.0,
            "route_ms": 0.0,
            "exec_ms": 0.0,
            "total_ms": 0.0,
        }
        self.ledger: list[dict[str, Any]] = ledger if isinstance(ledger, list) else []
        self._ledger_sink = ledger if ledger is not None and not isinstance(ledger, list) else None
        self._active_task: asyncio.Task[Any] | None = None
        if ptt is None:
            self.ptt = PTTStateMachine(
                mode=mode or "ptt",
                silence_ms=silence_ms,
                speech_threshold_db=speech_threshold_db,
                on_state_change=self._handle_ptt_state,
            )
        else:
            self.ptt = ptt
            ptt.on_state_change = _chain_callbacks(ptt.on_state_change, self._handle_ptt_state)
            if mode is not None and ptt.mode != mode:
                ptt.set_mode(mode)

    # ------------------------------------------------------------- properties
    @property
    def mode(self) -> str:
        return self.ptt.mode

    @mode.setter
    def mode(self, mode: str) -> None:
        self.set_mode(mode)

    @property
    def state(self) -> str:
        return self.ptt.state

    def set_mode(self, mode: str) -> None:
        self.ptt.set_mode(mode)

    def arm(self) -> None:
        self.ptt.arm()

    def _handle_ptt_state(self, state: str) -> Any:
        callback = self.on_state_change
        if callback is None:
            return None
        return callback(state)

    # -------------------------------------------------------------- lifecycle
    async def warm(self) -> None:
        warm = getattr(self.stt, "warm", None)
        if callable(warm):
            outcome = warm()
            if inspect.isawaitable(outcome):
                await outcome

    async def close(self) -> None:
        close = getattr(self.stt, "close", None)
        if callable(close):
            outcome = close()
            if inspect.isawaitable(outcome):
                await outcome

    # ----------------------------------------------------------- audio inputs
    def key_down(self) -> bool:
        return self.ptt.key_down()

    async def push_audio(
        self,
        pcm_bytes: bytes,
        *,
        language: str | None = None,
        ctx: dict[str, Any] | None = None,
    ) -> RouteResult | None:
        utterance = self.ptt.push_audio(pcm_bytes)
        if not utterance:
            return None
        return await self.process_audio(
            utterance, sample_rate=self.ptt.sample_rate, language=language, ctx=ctx
        )

    async def key_up(
        self,
        *,
        language: str | None = None,
        ctx: dict[str, Any] | None = None,
    ) -> RouteResult | None:
        utterance = self.ptt.key_up()
        if not utterance:
            return None
        return await self.process_audio(
            utterance, sample_rate=self.ptt.sample_rate, language=language, ctx=ctx
        )

    async def process_audio(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int | None = None,
        language: str | None = None,
        ctx: dict[str, Any] | None = None,
    ) -> RouteResult:
        """Transcribe a PCM16 utterance with the local STT then route it."""
        rate = int(sample_rate if sample_rate is not None else self.ptt.sample_rate)
        started = time.perf_counter()
        if self.ptt.state != "transcribing":
            self.ptt.set_state("transcribing")
        try:
            text = await self._transcribe(pcm_bytes, rate, language)
        except BaseException:
            self.ptt.finish()
            raise
        stt_ms = (time.perf_counter() - started) * 1000.0
        return await self._route(
            text, ctx=ctx, stt_ms=stt_ms, total_start=started
        )

    async def route_transcript(
        self,
        utterance: str,
        *,
        ctx: dict[str, Any] | None = None,
    ) -> RouteResult:
        """Route an already-transcribed utterance (stt_ms = 0)."""
        return await self._route(
            utterance, ctx=ctx, stt_ms=0.0, total_start=time.perf_counter()
        )

    async def _transcribe(self, pcm_bytes: bytes, rate: int, language: str | None) -> str:
        fn = self.stt.transcribe
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None:
            accepts_kwargs = any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            if "sample_rate" in params or accepts_kwargs:
                kwargs: dict[str, Any] = {"sample_rate": rate}
                if language is not None and ("language" in params or accepts_kwargs):
                    kwargs["language"] = language
                outcome = fn(pcm_bytes, **kwargs)
            else:
                outcome = fn(pcm_bytes, rate)
        else:
            try:
                outcome = fn(pcm_bytes, sample_rate=rate, language=language)
            except TypeError:
                outcome = fn(pcm_bytes, rate)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return str(outcome or "").strip()

    # ------------------------------------------------------------- routing
    async def _route(
        self,
        utterance: str,
        *,
        ctx: dict[str, Any] | None,
        stt_ms: float,
        total_start: float,
    ) -> RouteResult:
        text = (utterance or "").strip()
        route_context = self._build_context(ctx)
        if not text:
            self.ptt.finish()
            result = RouteResult(kind="empty", context=route_context)
            self._set_timings(
                result,
                total_start=total_start,
                stt_ms=stt_ms,
                route_ms=(time.perf_counter() - total_start) * 1000.0,
                exec_ms=0.0,
            )
            return result

        route_started = time.perf_counter()
        if is_barge_in_stop(text):
            self.ptt.cancel()
            exec_started = time.perf_counter()
            stop_result = await self._stop_active()
            exec_ms = (time.perf_counter() - exec_started) * 1000.0
            result = RouteResult(
                kind="stop",
                utterance=text,
                match=FastLaneMatch(kind="stop", utterance=text),
                barge_in=True,
                exec_result=stop_result,
                context=route_context,
            )
            self._set_timings(
                result,
                total_start=total_start,
                stt_ms=stt_ms,
                route_ms=(exec_started - route_started) * 1000.0,
                exec_ms=exec_ms,
            )
            await self._record(result)
            return result

        if self.ptt.state != "transcribing":
            self.ptt.set_state("transcribing")
        current = asyncio.current_task()
        self._active_task = current
        try:
            if self.mode == "dictate_to_chat":
                return await self._route_dictate(
                    text,
                    route_context,
                    route_started,
                    stt_ms,
                    total_start,
                )

            match = parse_fastlane(text)
            route_ms = (time.perf_counter() - route_started) * 1000.0
            if match is not None:
                return await self._route_fastlane(
                    text,
                    match,
                    route_context,
                    route_ms,
                    stt_ms,
                    total_start,
                )

            if self.reflex_brain is not None:
                return await self._route_reflex(
                    text,
                    route_context,
                    route_started,
                    stt_ms,
                    total_start,
                )

            return await self._handoff(
                text,
                route_context,
                reason="no_fastlane_match",
                route_ms=route_ms,
                stt_ms=stt_ms,
                total_start=total_start,
            )
        except asyncio.CancelledError:
            self.ptt.finish()
            raise
        finally:
            if self._active_task is current:
                self._active_task = None

    async def _route_dictate(
        self,
        text: str,
        ctx: dict[str, Any],
        route_started: float,
        stt_ms: float,
        total_start: float,
    ) -> RouteResult:
        lines = [f"type {text}"]
        route_ms = (time.perf_counter() - route_started) * 1000.0
        self.ptt.set_state("acting")
        exec_started = time.perf_counter()
        executed, exec_result, error = await self._execute_lines(lines, [])
        exec_ms = (time.perf_counter() - exec_started) * 1000.0
        self.ptt.finish()
        result = RouteResult(
            kind="dictate",
            utterance=text,
            lines=lines,
            executed=executed,
            exec_result=exec_result,
            error=error,
            context=ctx,
        )
        self._set_timings(
            result,
            total_start=total_start,
            stt_ms=stt_ms,
            route_ms=route_ms,
            exec_ms=exec_ms,
        )
        await self._record(result)
        return result

    async def _route_fastlane(
        self,
        text: str,
        match: FastLaneMatch,
        ctx: dict[str, Any],
        route_ms: float,
        stt_ms: float,
        total_start: float,
    ) -> RouteResult:
        self.ptt.set_state("acting")
        exec_started = time.perf_counter()
        executed, exec_result, error = await self._dispatch_match(match)
        exec_ms = (time.perf_counter() - exec_started) * 1000.0
        self.ptt.finish()
        result = RouteResult(
            kind="fastlane",
            utterance=text,
            match=match,
            lines=list(match.lines),
            fallback_lines=list(match.fallback_lines),
            op=match.op,
            target=match.target,
            executed=executed,
            exec_result=exec_result,
            error=error,
            context=ctx,
        )
        self._set_timings(
            result,
            total_start=total_start,
            stt_ms=stt_ms,
            route_ms=route_ms,
            exec_ms=exec_ms,
        )
        await self._record(result)
        return result

    async def _route_reflex(
        self,
        text: str,
        ctx: dict[str, Any],
        route_started: float,
        stt_ms: float,
        total_start: float,
    ) -> RouteResult:
        self.ptt.set_state("acting")
        try:
            plan_result = self.reflex_brain.plan(text, ctx)
            if inspect.isawaitable(plan_result):
                plan_result = await plan_result
        except Exception as exc:
            route_ms = (time.perf_counter() - route_started) * 1000.0
            return await self._handoff(
                text,
                ctx,
                reason="reflex_error",
                route_ms=route_ms,
                stt_ms=stt_ms,
                total_start=total_start,
                error=f"{type(exc).__name__}: {exc}",
            )
        route_ms = (time.perf_counter() - route_started) * 1000.0
        if plan_result is None:
            return await self._handoff(
                text,
                ctx,
                reason="reflex_declined",
                route_ms=route_ms,
                stt_ms=stt_ms,
                total_start=total_start,
            )
        action = _plan_to_action(plan_result)
        exec_started = time.perf_counter()
        executed, exec_result, error = await self._dispatch_action(action)
        exec_ms = (time.perf_counter() - exec_started) * 1000.0
        self.ptt.finish()
        result = RouteResult(
            kind="reflex",
            utterance=text,
            lines=list(action.lines),
            fallback_lines=list(action.fallback_lines),
            op=action.op,
            target=action.target,
            executed=executed,
            exec_result=exec_result,
            reflex_result=plan_result,
            error=error,
            context=ctx,
        )
        self._set_timings(
            result,
            total_start=total_start,
            stt_ms=stt_ms,
            route_ms=route_ms,
            exec_ms=exec_ms,
        )
        await self._record(result)
        return result

    async def _handoff(
        self,
        text: str,
        ctx: dict[str, Any],
        *,
        reason: str,
        route_ms: float,
        stt_ms: float,
        total_start: float,
        error: str | None = None,
    ) -> RouteResult:
        self.ptt.set_state("handed_off")
        result = RouteResult(
            kind="handoff",
            utterance=text,
            reason=reason,
            error=error,
            context=ctx,
        )
        self._set_timings(
            result,
            total_start=total_start,
            stt_ms=stt_ms,
            route_ms=route_ms,
            exec_ms=0.0,
        )
        await self._record(result)
        result.handoff = result.ledger_entry
        return result

    # ------------------------------------------------------------ dispatch
    async def _dispatch_match(
        self, match: FastLaneMatch
    ) -> tuple[bool, Any, str | None]:
        if match.kind == "act":
            return await self._execute_lines(match.lines, match.fallback_lines)
        if match.kind == "window":
            return await self._call_executor("window", match.op, target=match.target)
        if match.kind == "workspace":
            return await self._call_executor("workspace", match.op, target=match.target)
        if match.kind == "stop":
            return False, None, None
        return False, None, f"unsupported fast-lane kind {match.kind!r}"

    async def _dispatch_action(
        self, action: _PlannedAction
    ) -> tuple[bool, Any, str | None]:
        if action.kind == "window":
            return await self._call_executor("window", action.op, target=action.target)
        if action.kind == "workspace":
            return await self._call_executor("workspace", action.op, target=action.target)
        if action.lines:
            return await self._execute_lines(action.lines, action.fallback_lines)
        return False, None, None

    async def _execute_lines(
        self, lines: list[str], fallback_lines: list[str]
    ) -> tuple[bool, Any, str | None]:
        if fallback_lines:
            return await self._call_executor(
                "act", list(lines), fallback_lines=list(fallback_lines)
            )
        return await self._call_executor("act", list(lines))

    async def _call_executor(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> tuple[bool, Any, str | None]:
        if self.executor is None:
            return False, None, None
        method = getattr(self.executor, method_name, None)
        if not callable(method):
            return False, None, f"executor does not provide {method_name}()"
        try:
            outcome = method(*args, **kwargs)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            return True, outcome, None
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    async def _stop_active(self) -> Any:
        current = asyncio.current_task()
        active = self._active_task
        if active is not None and active is not current and not active.done():
            active.cancel()
        if self._active_task is active:
            self._active_task = None
        stop_result: Any = None
        if self.executor is not None:
            stop_fn = getattr(self.executor, "stop", None)
            if callable(stop_fn):
                try:
                    stop_result = stop_fn()
                    if inspect.isawaitable(stop_result):
                        stop_result = await stop_result
                except Exception as exc:
                    stop_result = {"error": f"{type(exc).__name__}: {exc}"}
        return stop_result

    # --------------------------------------------------------------- ledger
    async def _record(self, result: RouteResult) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "kind": result.kind,
            "utterance": result.utterance,
            "mode": self.mode,
            "context": dict(result.context),
            "timings": dict(result.timings),
            "ts": time.time(),
        }
        if result.reason:
            entry["reason"] = result.reason
        if result.op:
            entry["op"] = result.op
        if result.target is not None:
            entry["target"] = result.target
        if result.lines:
            entry["lines"] = list(result.lines)
        if result.error:
            entry["error"] = result.error
        result.ledger_entry = entry
        self.ledger.append(entry)
        sink = self._ledger_sink
        if sink is not None:
            if callable(sink):
                outcome = sink(entry)
            elif callable(getattr(sink, "record", None)):
                outcome = sink.record(entry)
            else:
                outcome = sink.append(entry)
            if inspect.isawaitable(outcome):
                await outcome
        return entry

    # -------------------------------------------------------------- helpers
    def _set_timings(
        self,
        result: RouteResult,
        *,
        total_start: float,
        stt_ms: float,
        route_ms: float,
        exec_ms: float,
    ) -> None:
        timings = {
            "stt_ms": round(max(0.0, stt_ms), 2),
            "route_ms": round(max(0.0, route_ms), 2),
            "exec_ms": round(max(0.0, exec_ms), 2),
            "total_ms": round(max(0.0, (time.perf_counter() - total_start) * 1000.0), 2),
        }
        result.timings = timings
        self.timings = timings

    def _build_context(self, ctx: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if callable(self.context):
            value = self.context()
            if isinstance(value, dict):
                merged.update(value)
        elif isinstance(self.context, dict):
            merged.update(self.context)
        if ctx:
            merged.update(ctx)
        return merged


def _plan_to_action(plan: Any) -> _PlannedAction:
    if isinstance(plan, FastLaneMatch):
        return _PlannedAction(
            kind=plan.kind,
            lines=list(plan.lines),
            fallback_lines=list(plan.fallback_lines),
            op=plan.op,
            target=plan.target,
        )
    if isinstance(plan, dict):
        lines = [str(item) for item in (plan.get("lines") or [])]
        fallback_lines = [str(item) for item in (plan.get("fallback_lines") or [])]
        op = str(plan.get("op") or "")
        target = plan.get("target")
        kind = str(plan.get("kind") or ("act" if lines else "workspace" if op else "none"))
        return _PlannedAction(
            kind=kind,
            lines=lines,
            fallback_lines=fallback_lines,
            op=op,
            target=str(target) if target is not None else None,
        )
    if isinstance(plan, (list, tuple)):
        return _PlannedAction(kind="act", lines=[str(item) for item in plan])
    lines_attr = getattr(plan, "lines", None)
    if lines_attr is not None:
        target = getattr(plan, "target", None)
        return _PlannedAction(
            kind=str(getattr(plan, "kind", "act") or "act"),
            lines=[str(item) for item in lines_attr],
            fallback_lines=[
                str(item) for item in (getattr(plan, "fallback_lines", None) or [])
            ],
            op=str(getattr(plan, "op", "") or ""),
            target=str(target) if target is not None else None,
        )
    return _PlannedAction(kind="none")


__all__ = [
    "ReflexBrain",
    "RouteResult",
    "VoiceExecutor",
    "VoiceRouter",
]
