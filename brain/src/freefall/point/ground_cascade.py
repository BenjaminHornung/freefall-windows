"""UI-Zoomer shift-not-clip adaptive crop and GroundCascade routing.

Implements:
* UI-Zoomer (arXiv:2604.14113): shift-not-clip adaptive cropping that shifts
  the crop box inward when touching image boundaries instead of shrinking it,
  plus exact ``crop_to_full`` and ``full_to_crop`` coordinate mapping helpers.
* GroundCascade (arXiv:2611.13177): fast-exit Stage 1 primary grounder
  (Deixis-0.8B) gated by PACE decision/confidence, 50% shift-crop detail
  verification, and optional Stage 2 escalation (GUI-Owl-1.5-2B) with
  detail-agreement and context-preservation rules.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image

DEFAULT_CROP_FRAC = 0.5
DEFAULT_AGREE_PX = 24.0
DEFAULT_SAFE_CONFIDENCE = 0.70

_PACE_CODE_TO_DECISION: dict[int, str] = {
    0: "safe",
    1: "zoom",
    2: "refuse",
}


def compute_shift_crop(
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    crop_frac: float = DEFAULT_CROP_FRAC,
) -> list[int]:
    """Return ``[x, y, w, h]`` shifted inward at image edges without shrinking."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {(width, height)}")
    if not (0.0 < crop_frac <= 1.0):
        raise ValueError(f"crop_frac must be in (0, 1], got {crop_frac}")

    crop_w = max(1, min(int(width), int(round(width * crop_frac))))
    crop_h = max(1, min(int(height), int(round(height * crop_frac))))

    x = int(round(center_x - crop_w / 2.0))
    y = int(round(center_y - crop_h / 2.0))

    x = max(0, min(int(width) - crop_w, x))
    y = max(0, min(int(height) - crop_h, y))
    return [x, y, crop_w, crop_h]


def crop_to_full(
    crop_x: float,
    crop_y: float,
    crop_box: Sequence[int],
) -> tuple[int, int]:
    """Map crop-local pixel coordinates back to full-frame pixel coordinates."""
    bx, by, _, _ = crop_box
    return int(round(bx + crop_x)), int(round(by + crop_y))


def full_to_crop(
    full_x: float,
    full_y: float,
    crop_box: Sequence[int],
) -> tuple[int, int]:
    """Map full-frame pixel coordinates into crop-local pixel coordinates."""
    bx, by, _, _ = crop_box
    return int(round(full_x - bx)), int(round(full_y - by))


def crop_image_bytes(
    image_jpeg: bytes,
    crop_box: Sequence[int],
    *,
    quality: int = 85,
) -> bytes:
    """Crop ``image_jpeg`` to ``[x, y, w, h]`` and return JPEG bytes."""
    bx, by, bw, bh = (int(v) for v in crop_box)
    with Image.open(BytesIO(image_jpeg)) as img:
        rgb = img.convert("RGB")
        cropped = rgb.crop((bx, by, bx + bw, by + bh))
        buf = BytesIO()
        cropped.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def _image_size(image_jpeg: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(image_jpeg)) as img:
        return img.size


@dataclass(frozen=True)
class GroundProbe:
    """Normalized response from a single grounding call."""

    found: bool
    x: int | None = None
    y: int | None = None
    confidence: float = 0.0
    reason: str | None = None
    pace_decision: str | None = None
    pace_entropy: float | None = None
    model: str = ""

    @classmethod
    def from_raw(cls, raw: "GroundProbe | dict[str, Any]") -> "GroundProbe":
        if isinstance(raw, GroundProbe):
            return raw
        timings = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
        pace_decision = raw.get("pace_decision")
        if pace_decision is None and "pace_decision_code" in timings:
            code = timings.get("pace_decision_code")
            if isinstance(code, (int, float)) and not isinstance(code, bool):
                pace_decision = _PACE_CODE_TO_DECISION.get(int(round(code)))
        pace_entropy = raw.get("pace_entropy")
        if pace_entropy is None and "pace_entropy" in timings:
            val = timings.get("pace_entropy")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                pace_entropy = float(val)
        return cls(
            found=bool(raw.get("found", False)),
            x=None if raw.get("x") is None else int(round(float(raw["x"]))),
            y=None if raw.get("y") is None else int(round(float(raw["y"]))),
            confidence=float(raw.get("confidence", 0.0) or 0.0),
            reason=raw.get("reason"),
            pace_decision=pace_decision,
            pace_entropy=pace_entropy,
            model=str(raw.get("model", "")),
        )


@dataclass(frozen=True)
class CascadeResult:
    """Final GroundCascade decision with stage provenance."""

    found: bool
    x: int | None
    y: int | None
    confidence: float
    stage: str
    reason: str | None = None
    model: str = ""
    probes: int = 1


GrounderCallable = Callable[
    [str, bytes],
    GroundProbe | dict[str, Any] | Awaitable[GroundProbe | dict[str, Any]],
]


async def _call_grounder(
    fn: GrounderCallable, instruction: str, image_jpeg: bytes
) -> GroundProbe:
    res = fn(instruction, image_jpeg)
    if inspect.isawaitable(res):
        res = await res
    return GroundProbe.from_raw(res)


def _distance_px(ax: int, ay: int, bx: int, by: int) -> float:
    return math.hypot(ax - bx, ay - by)


class GroundCascade:
    """Adaptive two-stage grounding cascade with UI-Zoomer detail verification."""

    def __init__(
        self,
        primary_grounder: GrounderCallable,
        secondary_grounder: GrounderCallable | None = None,
        *,
        crop_frac: float = DEFAULT_CROP_FRAC,
        agree_px: float = DEFAULT_AGREE_PX,
        safe_confidence: float = DEFAULT_SAFE_CONFIDENCE,
        verify_safe_with_crop: bool = False,
    ) -> None:
        self.primary_grounder = primary_grounder
        self.secondary_grounder = secondary_grounder
        self.crop_frac = float(crop_frac)
        self.agree_px = float(agree_px)
        self.safe_confidence = float(safe_confidence)
        self.verify_safe_with_crop = bool(verify_safe_with_crop)

    def _effective_decision(self, probe: GroundProbe) -> str:
        if probe.reason == "pace_refused":
            return "refuse"
        if probe.pace_decision in {"safe", "zoom", "refuse"}:
            return probe.pace_decision
        if not probe.found:
            return "refuse"
        return "safe" if probe.confidence >= self.safe_confidence else "zoom"

    async def ground(
        self,
        instruction: str,
        image_jpeg: bytes,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> CascadeResult:
        """Run Stage 1 -> UI-Zoomer 50% crop -> optional Stage 2 escalation."""
        if width is None or height is None:
            width, height = _image_size(image_jpeg)

        p1 = await _call_grounder(self.primary_grounder, instruction, image_jpeg)
        probes = 1
        decision = self._effective_decision(p1)

        if p1.reason == "pace_refused" or decision == "refuse":
            if not p1.found and p1.reason != "pace_refused" and self.secondary_grounder is not None:
                return await self._escalate_stage2(
                    instruction, image_jpeg, width, height, p1=p1, p_crop_full=None, probes=probes
                )
            return CascadeResult(
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                stage="refused",
                reason=p1.reason or "pace_refused",
                model=p1.model,
                probes=probes,
            )

        if not p1.found or p1.x is None or p1.y is None:
            if self.secondary_grounder is not None:
                return await self._escalate_stage2(
                    instruction, image_jpeg, width, height, p1=p1, p_crop_full=None, probes=probes
                )
            return CascadeResult(
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                stage="refused",
                reason=p1.reason or "not_found",
                model=p1.model,
                probes=probes,
            )

        # Fast-exit when Stage 1 is PACE-safe and crop verification is optional.
        if decision == "safe" and not self.verify_safe_with_crop:
            return CascadeResult(
                found=True,
                x=p1.x,
                y=p1.y,
                confidence=p1.confidence,
                stage="stage1_safe",
                model=p1.model,
                probes=probes,
            )

        # UI-Zoomer 50% shift-not-clip detail crop check.
        box1 = compute_shift_crop(width, height, p1.x, p1.y, crop_frac=self.crop_frac)
        crop1_jpeg = crop_image_bytes(image_jpeg, box1)
        p_crop = await _call_grounder(self.primary_grounder, instruction, crop1_jpeg)
        probes += 1

        p_crop_full: tuple[int, int, float] | None = None
        if p_crop.found and p_crop.x is not None and p_crop.y is not None:
            cx, cy = crop_to_full(p_crop.x, p_crop.y, box1)
            p_crop_full = (cx, cy, p_crop.confidence)
            if _distance_px(cx, cy, p1.x, p1.y) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=cx,
                    y=cy,
                    confidence=max(p1.confidence, p_crop.confidence),
                    stage="stage1_safe" if decision == "safe" else "stage1_zoom",
                    model=p_crop.model or p1.model,
                    probes=probes,
                )

        if self.secondary_grounder is not None:
            return await self._escalate_stage2(
                instruction,
                image_jpeg,
                width,
                height,
                p1=p1,
                p_crop_full=p_crop_full,
                probes=probes,
            )

        return CascadeResult(
            found=False,
            x=None,
            y=None,
            confidence=0.0,
            stage="refused",
            reason="cascade_disagreement",
            model=p1.model,
            probes=probes,
        )

    async def _escalate_stage2(
        self,
        instruction: str,
        image_jpeg: bytes,
        width: int,
        height: int,
        *,
        p1: GroundProbe,
        p_crop_full: tuple[int, int, float] | None,
        probes: int,
    ) -> CascadeResult:
        assert self.secondary_grounder is not None
        p2 = await _call_grounder(self.secondary_grounder, instruction, image_jpeg)
        probes += 1

        if not p2.found or p2.x is None or p2.y is None or p2.reason == "pace_refused":
            return CascadeResult(
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                stage="refused",
                reason=p2.reason or "not_found",
                model=p2.model,
                probes=probes,
            )

        # Detail-agreement: Stage 2 agrees with Stage 1 detail crop or Stage 1 full.
        if p_crop_full is not None:
            cx, cy, crop_conf = p_crop_full
            if _distance_px(p2.x, p2.y, cx, cy) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=cx,
                    y=cy,
                    confidence=max(p2.confidence, crop_conf),
                    stage="stage2_owl",
                    model=p2.model,
                    probes=probes,
                )

        if p1.found and p1.x is not None and p1.y is not None:
            if _distance_px(p2.x, p2.y, p1.x, p1.y) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=p2.x,
                    y=p2.y,
                    confidence=p2.confidence,
                    stage="stage2_owl",
                    model=p2.model,
                    probes=probes,
                )

        # Context-preservation & detail verification on Stage 2's own 50% crop.
        box2 = compute_shift_crop(width, height, p2.x, p2.y, crop_frac=self.crop_frac)
        crop2_jpeg = crop_image_bytes(image_jpeg, box2)
        p2_crop = await _call_grounder(self.secondary_grounder, instruction, crop2_jpeg)
        probes += 1

        if p2_crop.found and p2_crop.x is not None and p2_crop.y is not None:
            c2x, c2y = crop_to_full(p2_crop.x, p2_crop.y, box2)
            if _distance_px(c2x, c2y, p2.x, p2.y) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=c2x,
                    y=c2y,
                    confidence=max(p2.confidence, p2_crop.confidence),
                    stage="stage2_owl",
                    model=p2.model,
                    probes=probes,
                )

        return CascadeResult(
            found=False,
            x=None,
            y=None,
            confidence=0.0,
            stage="refused",
            reason="cascade_disagreement",
            model=p2.model,
            probes=probes,
        )
