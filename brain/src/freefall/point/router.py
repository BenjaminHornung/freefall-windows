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
            return PointResult("error", f"unknown lane {choice!r}", lane=choice)

        presses = 0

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
            if self.dexter is None:
                return PointResult("error", "dexter lane not configured", lane="dexter")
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
                return PointResult("error", f"dexter: {type(exc).__name__}", lane="dexter")
            if existing is not None:
                result.lines = [*existing.lines, *result.lines]
                result.steps += existing.steps
                result.step_ms = [*existing.step_ms, *result.step_ms]
                result.inference_ms = [*existing.inference_ms, *result.inference_ms]
                if result.first_press_ms is None:
                    result.first_press_ms = existing.first_press_ms
            return result

        async def call_ground(inner_dispatch) -> PointResult:
            if self.ground is None:
                return PointResult("error", "ground lane not configured", lane="ground")
            try:
                return await _call_lane(
                    self.ground,
                    instruction,
                    frames=frames,
                    dispatch=budgeted(inner_dispatch),
                    should_stop=should_stop,
                    stop_after_press=stop_after_press,
                )
            except Exception as exc:
                return PointResult("error", f"ground: {type(exc).__name__}", lane="ground")

        if choice == "dexter":
            return await call_dexter(dispatch)
        if choice == "ground":
            return await call_ground(dispatch)

        if route_instruction(instruction) == "dexter":
            return await call_dexter(dispatch)

        if self.ground is None:
            if self.dexter is not None:
                return await call_dexter(dispatch, reason="ground lane not configured")
            return PointResult("error", "no pointer lanes configured", lane="auto")

        presses_before = presses
        trace = current_trace()
        want_ui = (
            self.verify_change
            and not stop_after_press
            and self.ui_snapshot_fn is not None
        )
        # Both snapshots belong to the state before the click; take them
        # concurrently so the UI query is not paid on top of the frame read.
        if want_ui:
            verify_mark = trace.mark() if trace is not None else None
            before_frame, before_ui = await asyncio.gather(
                _read_frame(frames), self._safe_ui_snapshot(fresh=False)
            )
            if trace is not None:
                trace.add_since("verify_ms", verify_mark)
        else:
            before_frame = await _read_frame(frames)
            before_ui = None
        ground_result = await call_ground(dispatch)

        if ground_result.status not in ("done", "pressed"):
            if ground_result.status == "stopped":
                return ground_result
            if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                return await call_dexter(dispatch, ground_result, reason=ground_result.detail or ground_result.status)
            return ground_result

        clicked = presses > presses_before or any(_is_press(line) for line in ground_result.lines)
        if self.verify_change and clicked and not stop_after_press:
            verify_mark = trace.mark() if trace is not None else None
            matched = await self._click_verified(frames, before_frame, ground_result, before_ui)
            if trace is not None:
                trace.add_since("verify_ms", verify_mark)
            if not matched:
                if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                    return await call_dexter(dispatch, ground_result, reason="ground click changed no frame")
                return ground_result
        return ground_result

    async def _safe_ui_snapshot(self, *, fresh: bool) -> object | None:
        if self.ui_snapshot_fn is None:
            return None
        try:
            return await asyncio.wait_for(self.ui_snapshot_fn(fresh), timeout=0.6)
        except Exception:
            logger.debug("pointer UI snapshot failed; continuing without UI diff", exc_info=True)
            return None

    async def _click_verified(self, frames, before, result: PointResult, before_ui: object | None = None) -> bool:
        after = await self._changed_frame(frames, before)
        if after is not None and before is not None:
            x = getattr(result, "x", None)
            y = getattr(result, "y", None)
            if x is None or y is None:
                return True  # coordinates unavailable: global change check already passed
            try:
                if await local_click_region_changed_async(
                    before.jpeg, after.jpeg, int(x), int(y)
                ):
                    return True
            except Exception:
                logger.debug("local click verification failed; using global change", exc_info=True)
                return True
        if before_ui is not None:
            after_ui = await self._safe_ui_snapshot(fresh=True)
            if after_ui is not None and after_ui != before_ui:
                return True
        return False

    async def _changed_frame(self, frames, before):
        if before is None:
            return None
        before_seq = getattr(before, "seq", 0)

        def changed(frame) -> bool:
            if frame is None or frame is before:
                return False
            if not getattr(frame, "changed", True):
                return False
            seq = getattr(frame, "seq", 0)
            if before_seq or seq:
                return seq > before_seq
            return True

        wait_for = getattr(frames, "wait_for", None)
        if callable(wait_for):
            try:
                found = await wait_for(changed, self.verify_timeout_s)
                if found is not None:
                    return found
                newest = frames.newest()
                return newest if changed(newest) else None
            except Exception:
                pass
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.verify_timeout_s
        while True:
            newest = frames.newest()
            if changed(newest):
                return newest
            if loop.time() >= deadline:
                return None
            await asyncio.sleep(0.02)

    async def _frame_changed(self, frames, before) -> bool:
        return await self._changed_frame(frames, before) is not None
