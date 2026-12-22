"""DualLanePointer: route one pointer instruction to Ground or Dexter.

Ground (Holo, one shot over HTTP) handles named single-target clicks. Dexter
(servo loop over a WebSocket) handles continuous gestures such as drags,
sliders, resizes and "scroll until". An explicit lane override always wins.

In auto mode a ground miss or failure falls back to Dexter when configured.
If Ground clicked but the frame did not change within a short settle check,
at most one Dexter fallback runs. Both lanes share pointer_max_presses so a
fallback can never double-toggle past the configured press budget.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Awaitable, Callable

from ..act.errors import action_failure, classify_point_failure
from ..act.verify import changed_frame, safe_ui_snapshot, verify_click, verify_frame_diff
from ..trace import current_trace
from .dexter import PointResult

# local_click_region_changed stays importable from here for existing callers.
from .grounder import local_click_region_changed, local_click_region_changed_async

logger = logging.getLogger(__name__)

_QUOTED_LABEL = re.compile(
    r'"[^"]*"|\'[^\']*\'|\u201c[^\u201d]*\u201d|\u2018[^\u2019]*\u2019'
    r'|\u201e[^\u201c]*\u201c|\u201a[^\u2018]*\u2018'
)
SERVO = re.compile(
    r"\b(?:"
    r"scroll|scrolle|hover|schwebe|move\s+(?:the\s+)?mouse|bewege\s+(?:die\s+)?maus|"
    r"drag|ziehe|zieh|verschiebe|slide|slider|schieberegler|resize|"
    r"draw|zeichne|male|scrub|pan|hold|halte|keep|until|bis|while|w\u00e4hrend|"
    r"continuously|follow|trace|lasso|freehand|freihand"
    r")\b",
    re.IGNORECASE,
)
_PAINT_VERB = re.compile(r"(?:^|[.!?]\s+)[Pp]aint\b|\bpaint\b")
CLICK_VERB = re.compile(
    r"\b(?:"
    r"click|double[-\s]?click|right[-\s]?click|middle[-\s]?click|"
    r"tap|press|hit|select|open|close|toggle|check|uncheck|focus|activate|"
    r"klick|klicke|doppelklick|rechtsklick|tippe|dr\u00fcck|dr\u00fccke|"
    r"w\u00e4hle|ausw\u00e4hlen|\u00f6ffne|schlie\u00dfe|schliesse|"
    r"aktiviere|deaktiviere|markiere"
    r")\b",
    re.IGNORECASE,
)
PRESS_VERBS = {"click", "double", "drag", "right"}
VERIFY_TIMEOUT_S = 0.8


def _strip_quoted_labels(instruction: str) -> str:
    """Drop quoted UI labels so a tab called Draw/Scroll is not a verb."""
    return _QUOTED_LABEL.sub(" ", str(instruction))


def _has_servo_action(text: str) -> bool:
    # Mid-sentence capital "Paint" usually names the Windows app, as in
    # `Double-click the Paint icon`; sentence-initial or lowercase is the verb.
    return bool(SERVO.search(text) or _PAINT_VERB.search(text))


def _is_ground_eligible(instruction: str) -> bool:
    """Two-step auto rule: reject continuous actions, then require a click verb."""
    text = _strip_quoted_labels(instruction)
    if _has_servo_action(text):
        return False
    return bool(CLICK_VERB.search(text))


def route_instruction(instruction: str) -> str:
    """Route auto mode to Ground only for discrete click/tap/select verbs."""
    return "ground" if _is_ground_eligible(instruction) else "dexter"


def wants_dexter(instruction: str) -> bool:
    """True for continuous or non-click instructions that need Dexter's loop."""
    return not _is_ground_eligible(instruction)


def _is_press(line: str) -> bool:
    parts = str(line).strip().split()
    return bool(parts) and parts[0].lower() in PRESS_VERBS


async def _read_frame(frames) -> object | None:
    """Current frame; rings answer synchronously, async sources are awaited."""
    newest = getattr(frames, "newest", None)
    if newest is None:
        return None
    frame = newest()
    if inspect.isawaitable(frame):
        return await frame
    return frame


async def _call_lane(
    lane,
    instruction: str,
    *,
    frames,
    dispatch,
    should_stop,
    stop_after_press: bool,
) -> PointResult:
    method = lane.point
    kwargs = {"frames": frames, "dispatch": dispatch}
    try:
        params = inspect.signature(method).parameters
        variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if variadic or "should_stop" in params:
            kwargs["should_stop"] = should_stop
        if variadic or "stop_after_press" in params:
            kwargs["stop_after_press"] = stop_after_press
    except (TypeError, ValueError):
        kwargs["should_stop"] = should_stop
        kwargs["stop_after_press"] = stop_after_press
    return await method(instruction, **kwargs)


def _attach_failure(result: PointResult) -> PointResult:
    if getattr(result, "reason_code", None) is None:
        failure = classify_point_failure(result.status, result.detail)
        result.reason_code = failure.reason_code
        result.hint = failure.hint
    return result


def _attach_attempts(result: PointResult, attempts: list[str]) -> PointResult:
    result.strategy = result.lane
    result.attempts = list(attempts)
    return result


class DualLanePointer:
    name = "auto"

    def __init__(
        self,
        ground,
        dexter,
        *,
        max_presses: int = 2,
        fallback: str = "dexter",
        verify_change: bool = True,
        verify_timeout_s: float = VERIFY_TIMEOUT_S,
        ui_snapshot_fn: Callable[[bool], Awaitable[object]] | None = None,
    ):
        self.ground = ground
        self.dexter = dexter
        self.max_presses = max(0, int(max_presses))
        self.fallback = (fallback or "off").strip().lower()
        self.verify_change = bool(verify_change)
        self.verify_timeout_s = float(verify_timeout_s)
        self.ui_snapshot_fn = ui_snapshot_fn

    def set_window_identity(self, identity) -> None:
        setter = getattr(self.ground, "set_window_identity", None)
        if callable(setter):
            setter(identity)

    async def close(self) -> None:
        for lane in (self.ground, self.dexter):
            close = getattr(lane, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    pass

    async def point(
        self,
        instruction: str,
        *,
        frames,
        dispatch: Callable[[str], Awaitable[bool]],
        should_stop: Callable[[], bool] = lambda: False,
        stop_after_press: bool = False,
        lane: str = "auto",
    ) -> PointResult:
        choice = (lane or "auto").strip().lower()
        if choice == "auto":
            choice = str(getattr(instruction, "lane", None) or "auto").strip().lower()
        if choice not in ("auto", "ground", "dexter"):
            failure = action_failure("error", f"unknown lane {choice!r}")
            result = PointResult("error", failure.detail, lane=choice)
            result.reason_code, result.hint = failure.reason_code, failure.hint
            return result

        presses = 0
        attempts: list[str] = []
        ui_task: asyncio.Task | None = None
        trace = current_trace()

        def budgeted(inner: Callable[[str], Awaitable[bool]]) -> Callable[[str], Awaitable[bool]]:
            async def run(line: str) -> bool:
                nonlocal presses
                press = _is_press(line)
                if press and presses >= self.max_presses:
                    return False
                ok = await inner(line)
                if press and ok:
                    presses += 1
                return ok

            return run

        async def call_dexter(inner_dispatch, existing: PointResult | None = None, reason: str = "") -> PointResult:
            attempts.append("dexter")
            if self.dexter is None:
                return _attach_failure(PointResult("error", "dexter lane not configured", lane="dexter"))
            if reason:
                logger.info("pointer fallback to dexter: %s", reason)
            try:
                result = await _call_lane(
                    self.dexter,
                    instruction,
                    frames=frames,
                    dispatch=budgeted(inner_dispatch),
                    should_stop=should_stop,
                    stop_after_press=stop_after_press,
                )
            except Exception as exc:
                result = PointResult("error", f"dexter: {type(exc).__name__}", lane="dexter")
                return _attach_attempts(_attach_failure(result), attempts)
            if existing is not None:
                result.lines = [*existing.lines, *result.lines]
                result.steps += existing.steps
                result.step_ms = [*existing.step_ms, *result.step_ms]
                result.inference_ms = [*existing.inference_ms, *result.inference_ms]
                if result.first_press_ms is None:
                    result.first_press_ms = existing.first_press_ms
            if result.status not in ("done", "pressed"):
                _attach_failure(result)
            return _attach_attempts(result, attempts)

        async def call_ground(inner_dispatch) -> PointResult:
            attempts.append("ground")
            if self.ground is None:
                return _attach_failure(PointResult("error", "ground lane not configured", lane="ground"))
            async def gated_dispatch(line: str) -> bool:
                # The baseline UI snapshot must exist before the click leaves,
                # but its query can overlap the grounder HTTP round trip.
                if ui_task is not None and not ui_task.done():
                    wait_mark = trace.mark() if trace is not None else None
                    try:
                        await asyncio.shield(ui_task)
                    finally:
                        if trace is not None:
                            trace.add_since("verify_ms", wait_mark)
                return await inner_dispatch(line)
            try:
                result = await _call_lane(
                    self.ground,
                    instruction,
                    frames=frames,
                    dispatch=budgeted(gated_dispatch),
                    should_stop=should_stop,
                    stop_after_press=stop_after_press,
                )
            except Exception as exc:
                result = PointResult("error", f"ground: {type(exc).__name__}", lane="ground")
            if result.status not in ("done", "pressed"):
                _attach_failure(result)
            return result

        if choice == "dexter":
            before_frame = await _read_frame(frames) if self.verify_change and not stop_after_press else None
            result = await call_dexter(dispatch)
            return await self._verify_low_risk(frames, before_frame, result)
        if choice == "ground":
            before_click = None

            async def dispatch_from_baseline(line: str) -> bool:
                # Read at the click: a change during the grounder round trip
                # would otherwise count as the reaction to it.
                nonlocal before_click
                if self.verify_change and not stop_after_press:
                    before_click = await _read_frame(frames)
                return await dispatch(line)

            result = _attach_attempts(await call_ground(dispatch_from_baseline), attempts)
            verify_mark = trace.mark() if trace is not None else None
            result = await self._verify_low_risk(
                frames, before_click, result, timeout_s=self.verify_timeout_s
            )
            if trace is not None:
                trace.add_since("verify_ms", verify_mark)
            if getattr(result, "verified", None) is False:
                # No second lane may retry here, so the caller has to see it.
                result.detail = f"unverified: {result.verify_detail}"
                result.reason_code = "occluded"
                result.hint = action_failure(result.reason_code).hint
            return result

        if route_instruction(instruction) == "dexter":
            # On Grounder-only stacks (no Dexter configured), route bare target
            # labels like "Bold" or "Red color circle" to Ground instead of
            # failing with "dexter lane not configured". Real continuous servo
            # gestures (drag/scroll/draw) still require Dexter and fail closed.
            can_ground_bare_target = (
                self.dexter is None
                and self.ground is not None
                and not _has_servo_action(_strip_quoted_labels(instruction))
            )
            if not can_ground_bare_target:
                before_frame = (
                    await _read_frame(frames)
                    if self.verify_change and not stop_after_press
                    else None
                )
                result = await call_dexter(dispatch)
                return await self._verify_low_risk(frames, before_frame, result)

        if self.ground is None:
            if self.dexter is not None:
                return await call_dexter(dispatch, reason="ground lane not configured")
            return PointResult("error", "no pointer lanes configured", lane="auto")

        presses_before = presses
        want_ui = (
            self.verify_change
            and not stop_after_press
            and self.ui_snapshot_fn is not None
        )
        before_ui = None
        if want_ui:
            ui_task = asyncio.create_task(self._safe_ui_snapshot(fresh=False))
            await asyncio.sleep(0)
            before_frame = await _read_frame(frames)
        else:
            before_frame = await _read_frame(frames)
        try:
            ground_result = await call_ground(dispatch)

            if ground_result.status not in ("done", "pressed"):
                if ground_result.status == "stopped":
                    return _attach_attempts(ground_result, attempts)
                if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                    return await call_dexter(dispatch, ground_result, reason=ground_result.detail or ground_result.status)
                return _attach_attempts(ground_result, attempts)

            clicked = presses > presses_before or any(_is_press(line) for line in ground_result.lines)
            if self.verify_change and clicked and not stop_after_press:
                if ui_task is not None:
                    try:
                        if not ui_task.done():
                            wait_mark = trace.mark() if trace is not None else None
                            try:
                                before_ui = await ui_task
                            finally:
                                if trace is not None:
                                    trace.add_since("verify_ms", wait_mark)
                        else:
                            before_ui = await ui_task
                    except Exception:
                        before_ui = None
                verify_mark = trace.mark() if trace is not None else None
                verdict = await self._verify_click(frames, before_frame, ground_result, before_ui)
                if trace is not None:
                    trace.add_since("verify_ms", verify_mark)
                ground_result.verified = verdict.verified
                ground_result.verify_method = verdict.method
                if not verdict.verified:
                    ground_result.verify_detail = verdict.detail
                    if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                        return await call_dexter(dispatch, ground_result, reason="ground click changed no frame")
                    ground_result.reason_code = verdict.reason_code or "occluded"
                    ground_result.hint = action_failure(ground_result.reason_code).hint
                    return _attach_attempts(ground_result, attempts)
            else:
                ground_result.verified = None
                ground_result.verify_method = None
            return _attach_attempts(ground_result, attempts)
        finally:
            if ui_task is not None:
                if not ui_task.done():
                    ui_task.cancel()
                await asyncio.gather(ui_task, return_exceptions=True)

    async def _verify_low_risk(
        self, frames, before, result: PointResult, *, timeout_s: float = 0.0
    ) -> PointResult:
        """Low-risk verbs verify from the frame diff only; no UIA or OCR.

        Dexter's loop streams frames while it acts. A one-shot click returns
        before the next frame can arrive, so its caller sets ``timeout_s``.
        """
        if before is not None and result.status in ("done", "pressed"):
            try:
                verdict = await verify_frame_diff(frames, before, timeout_s=timeout_s)
                result.verified = verdict.verified
                result.verify_method = verdict.method or "frame"
                if not verdict.verified:
                    result.verify_detail = verdict.detail
            except Exception:
                result.verified = None
                result.verify_method = "frame"
        return result

    async def _safe_ui_snapshot(self, *, fresh: bool) -> object | None:
        return await safe_ui_snapshot(self.ui_snapshot_fn, fresh=fresh)

    async def _click_verified(self, frames, before, result: PointResult, before_ui: object | None = None) -> bool:
        verdict = await self._verify_click(frames, before, result, before_ui)
        return verdict.verified

    async def _verify_click(self, frames, before, result: PointResult, before_ui: object | None = None):
        return await verify_click(
            frames,
            before,
            getattr(result, "x", None),
            getattr(result, "y", None),
            before_ui=before_ui,
            ui_snapshot_fn=self.ui_snapshot_fn,
            timeout_s=self.verify_timeout_s,
        )

    async def _changed_frame(self, frames, before):
        return await changed_frame(frames, before, self.verify_timeout_s)

    async def _frame_changed(self, frames, before) -> bool:
        return await self._changed_frame(frames, before) is not None
