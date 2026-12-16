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

from .dexter import PointResult

logger = logging.getLogger(__name__)

SERVO = re.compile(
    r"\b(?:drag|slider|resize|draw|zeichne|hold)\b|\bhover\s+then\b|\bscroll\s+(?:until|bis)\b",
    re.IGNORECASE,
)
PRESS_VERBS = {"click", "double", "drag", "right"}
VERIFY_TIMEOUT_S = 0.8


def wants_dexter(instruction: str) -> bool:
    """True for continuous/servo instructions that need Dexter's closed loop."""
    return bool(SERVO.search(str(instruction)))


def _is_press(line: str) -> bool:
    parts = str(line).strip().split()
    return bool(parts) and parts[0].lower() in PRESS_VERBS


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
    ):
        self.ground = ground
        self.dexter = dexter
        self.max_presses = max(0, int(max_presses))
        self.fallback = (fallback or "off").strip().lower()
        self.verify_change = bool(verify_change)
        self.verify_timeout_s = float(verify_timeout_s)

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

        if wants_dexter(instruction):
            return await call_dexter(dispatch)

        if self.ground is None:
            if self.dexter is not None:
                return await call_dexter(dispatch, reason="ground lane not configured")
            return PointResult("error", "no pointer lanes configured", lane="auto")

        presses_before = presses
        before_frame = frames.newest()
        ground_result = await call_ground(dispatch)

        if ground_result.status not in ("done", "pressed"):
            if ground_result.status == "stopped":
                return ground_result
            if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                return await call_dexter(dispatch, ground_result, reason=ground_result.detail or ground_result.status)
            return ground_result

        clicked = presses > presses_before or any(_is_press(line) for line in ground_result.lines)
        if (
            self.verify_change
            and clicked
            and not stop_after_press
            and not await self._frame_changed(frames, before_frame)
        ):
            if self.fallback == "dexter" and self.dexter is not None and presses < self.max_presses and not should_stop():
                return await call_dexter(dispatch, ground_result, reason="ground click changed no frame")
            return ground_result
        return ground_result

    async def _frame_changed(self, frames, before) -> bool:
        if before is None:
            return False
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
                    return True
                return changed(frames.newest())
            except Exception:
                pass
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.verify_timeout_s
        while True:
            if changed(frames.newest()):
                return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.02)
