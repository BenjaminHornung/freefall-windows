"""Optimistic action verification: cheap pixel verdict first.

Clicks verify the click box; UIA/OCR evidence is only requested when that
pixel verdict is ambiguous (no readable local change). Low-risk verbs (scroll,
hover, move, focus) never pay for UIA or OCR and rely on the frame diff alone.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import math
from dataclasses import dataclass

logger = logging.getLogger(__name__)

LOW_RISK_VERBS = frozenset({"scroll", "hover", "move", "focus"})
CLICK_VERBS = frozenset({"click", "double", "drag"})
# Minimum changed_rect area (px^2) that counts as a real off-target UI transition
# (e.g. a ribbon tab switch or dropdown menu opening below the clicked button),
# well above tiny cursor blinks or status-bar ticks.
FRAME_REGION_MIN_AREA_PX = 2500


def _substantial_changed_rect(frame) -> tuple[int, int] | None:
    meta = getattr(frame, "meta", None)
    if not isinstance(meta, dict):
        return None
    changed = meta.get("changed_rect")
    if not isinstance(changed, (list, tuple)) or len(changed) != 4:
        return None
    try:
        cw, ch = int(changed[2]), int(changed[3])
    except (TypeError, ValueError):
        return None
    if cw > 0 and ch > 0 and cw * ch >= FRAME_REGION_MIN_AREA_PX:
        return cw, ch
    return None


@dataclass
class VerifyResult:
    verified: bool
    method: str | None = None  # pixel | ui | frame
    reason_code: str | None = None
    detail: str = ""
    after: object | None = None
    mad: float | None = None


def is_low_risk(verb: str) -> bool:
    return str(verb or "").strip().lower() in LOW_RISK_VERBS


async def changed_frame(frames, before, timeout_s: float):
    """Wait for a newer changed frame than ``before``; None on timeout."""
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
            found = await wait_for(changed, timeout_s)
            if found is not None:
                return found
            newest = frames.newest()
            if inspect.isawaitable(newest):
                newest = await newest
            return newest if changed(newest) else None
        except Exception:
            logger.debug("frame wait failed during verification", exc_info=True)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, float(timeout_s))
    while True:
        newest = frames.newest()
        if inspect.isawaitable(newest):
            newest = await newest
        if changed(newest):
            return newest
        if loop.time() >= deadline:
            return None
        await asyncio.sleep(0.02)


async def pixel_verdict(
    before,
    after,
    x: float | None,
    y: float | None,
    *,
    radius_px: int | None = None,
    threshold: float | None = None,
) -> tuple[str, float | None]:
    """Return (changed|unchanged|ambiguous, mad) for the click box."""
    from ..point.grounder import (
        LOCAL_MAD_THRESHOLD,
        LOCAL_RADIUS_PX,
        local_click_region_mad_async,
    )

    radius = LOCAL_RADIUS_PX if radius_px is None else radius_px
    limit = LOCAL_MAD_THRESHOLD if threshold is None else threshold
    if before is None or after is None:
        return "ambiguous", None
    if x is None or y is None:
        return "ambiguous", None
    try:
        xf, yf = float(x), float(y)
    except (TypeError, ValueError):
        return "ambiguous", None
    if not (math.isfinite(xf) and math.isfinite(yf)):
        return "ambiguous", None
    try:
        mad = await local_click_region_mad_async(
            before.jpeg, after.jpeg, int(round(xf)), int(round(yf)), radius
        )
    except Exception:
        logger.debug("pixel verification failed; escalating", exc_info=True)
        return "ambiguous", None
    if mad is None:
        return "ambiguous", None
    if mad > limit:
        return "changed", mad
    return "unchanged", mad


async def safe_ui_snapshot(ui_snapshot_fn, *, fresh: bool):
    if ui_snapshot_fn is None:
        return None
    try:
        return await asyncio.wait_for(ui_snapshot_fn(fresh), timeout=0.6)
    except Exception:
        logger.debug("UI snapshot failed during verification", exc_info=True)
        return None


async def verify_click(
    frames,
    before,
    x: float | None,
    y: float | None,
    *,
    before_ui: object | None = None,
    ui_snapshot_fn=None,
    timeout_s: float = 0.8,
    threshold: float | None = None,
) -> VerifyResult:
    """Verify a click from its click-box pixels, escalating only when ambiguous."""
    after = await changed_frame(frames, before, timeout_s)
    if after is not None and before is not None:
        if x is None or y is None:
            # No click coordinates: the frame diff is all we can trust.
            return VerifyResult(True, "frame", after=after)
        verdict, mad = await pixel_verdict(before, after, x, y, threshold=threshold)
        if verdict == "changed":
            return VerifyResult(True, "pixel", after=after, mad=mad)
        if before_ui is not None and ui_snapshot_fn is not None:
            after_ui = await safe_ui_snapshot(ui_snapshot_fn, fresh=True)
            if after_ui is not None and after_ui != before_ui:
                return VerifyResult(True, "ui", after=after, mad=mad)
        region = _substantial_changed_rect(after)
        if region is not None:
            cw, ch = region
            return VerifyResult(
                True,
                "frame_region",
                detail=f"changed_rect={cw}x{ch}",
                after=after,
                mad=mad,
            )
        return VerifyResult(
            False,
            None,
            reason_code="occluded",
            detail=verdict,
            after=after,
            mad=mad,
        )
    if before_ui is not None and ui_snapshot_fn is not None:
        after_ui = await safe_ui_snapshot(ui_snapshot_fn, fresh=True)
        if after_ui is not None and after_ui != before_ui:
            return VerifyResult(True, "ui", after=after)
    return VerifyResult(
        False,
        None,
        reason_code="occluded",
        detail="no_frame_change",
        after=after,
    )


async def verify_frame_diff(frames, before, *, timeout_s: float = 0.0) -> VerifyResult:
    """Low-risk verbs: rely on the frame diff only, never UIA or OCR."""
    if before is None:
        return VerifyResult(False, None, reason_code="occluded", detail="no_baseline_frame")
    if timeout_s > 0:
        after = await changed_frame(frames, before, timeout_s)
    else:
        after = None
        newest = frames.newest()
        if inspect.isawaitable(newest):
            newest = await newest
        if newest is not None and newest is not before and getattr(newest, "changed", True):
            before_seq = getattr(before, "seq", 0)
            after_seq = getattr(newest, "seq", 0)
            if not (before_seq or after_seq) or after_seq > before_seq:
                after = newest
    if after is not None:
        return VerifyResult(True, "frame", after=after)
    return VerifyResult(False, None, reason_code="occluded", detail="no_frame_change")
