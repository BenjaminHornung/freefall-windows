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

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from io import BytesIO
from typing import Any

from PIL import Image

from .._jpeg import parse_jpeg_dimensions

DEFAULT_CROP_FRAC = 0.5
DEFAULT_AGREE_PX = 24.0
DEFAULT_SAFE_CONFIDENCE = 0.70

_PACE_CODE_TO_DECISION: dict[int, str] = {
    0: "safe",
    1: "zoom",
    2: "refuse",
}


def _finite_number(value: Any) -> int | float | None:
    """Return a finite int/float unchanged, or None for bool/NaN/Inf/non-numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _parse_coord(value: Any) -> int | None:
    num = _finite_number(value)
    if num is None:
        return None
    return int(round(num))


def _parse_confidence(value: Any) -> tuple[float, bool]:
    """Return ``(confidence, invalid)`` with the valid range ``[0.0, 1.0]``."""
    if value is None:
        return 0.0, False
    num = _finite_number(value)
    if num is None:
        return 0.0, True
    try:
        confidence = float(num)
    except OverflowError:
        return 0.0, True
    if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        return 0.0, True
    return confidence, False


def _normalize_crop_box(crop_box: Sequence[int]) -> tuple[int, int, int, int]:
    try:
        raw = tuple(crop_box)
    except TypeError:
        raise ValueError("crop_box must be [x, y, w, h]") from None
    if len(raw) != 4:
        raise ValueError("crop_box must be [x, y, w, h]")
    values: list[int] = []
    for value in raw:
        num = _finite_number(value)
        if num is None:
            raise ValueError(f"crop_box coordinates must be finite numbers, got {value!r}")
        values.append(int(num))
    bx, by, bw, bh = values
    if bw <= 0 or bh <= 0:
        raise ValueError(f"crop_box width and height must be positive, got {(bw, bh)}")
    return bx, by, bw, bh


def compute_shift_crop(
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    crop_frac: float = DEFAULT_CROP_FRAC,
) -> list[int]:
    """Return ``[x, y, w, h]`` shifted inward at image edges without shrinking."""
    w_num = _finite_number(width)
    h_num = _finite_number(height)
    if w_num is None or h_num is None or w_num <= 0 or h_num <= 0:
        raise ValueError(f"image dimensions must be positive, got {(width, height)}")
    frac = _finite_number(crop_frac)
    if frac is None or not (0.0 < frac <= 1.0):
        raise ValueError(f"crop_frac must be in (0, 1], got {crop_frac}")
    cx = _finite_number(center_x)
    cy = _finite_number(center_y)
    if cx is None or cy is None:
        raise ValueError(
            f"crop center must be finite, got {(center_x, center_y)}"
        )

    width_i = int(w_num)
    height_i = int(h_num)
    crop_w = max(1, min(width_i, int(round(width_i * float(frac)))))
    crop_h = max(1, min(height_i, int(round(height_i * float(frac)))))

    x = int(round(cx - crop_w / 2.0))
    y = int(round(cy - crop_h / 2.0))

    x = max(0, min(width_i - crop_w, x))
    y = max(0, min(height_i - crop_h, y))
    return [x, y, crop_w, crop_h]


def crop_to_full(
    crop_x: float,
    crop_y: float,
    crop_box: Sequence[int],
) -> tuple[int, int]:
    """Map crop-local pixel coordinates back to full-frame pixel coordinates."""
    cx = _finite_number(crop_x)
    cy = _finite_number(crop_y)
    if cx is None or cy is None:
        raise ValueError(f"crop coordinates must be finite, got {(crop_x, crop_y)}")
    bx, by, _, _ = crop_box
    return int(round(bx + cx)), int(round(by + cy))


def full_to_crop(
    full_x: float,
    full_y: float,
    crop_box: Sequence[int],
) -> tuple[int, int]:
    """Map full-frame pixel coordinates into crop-local pixel coordinates."""
    fx = _finite_number(full_x)
    fy = _finite_number(full_y)
    if fx is None or fy is None:
        raise ValueError(f"full-frame coordinates must be finite, got {(full_x, full_y)}")
    bx, by, _, _ = crop_box
    return int(round(fx - bx)), int(round(fy - by))


def _crop_image_bytes_with_box(
    image_jpeg: bytes,
    crop_box: Sequence[int],
    *,
    quality: int = 85,
) -> tuple[bytes, tuple[int, int, int, int]]:
    bx, by, bw, bh = _normalize_crop_box(crop_box)
    if not image_jpeg:
        raise ValueError("image bytes must not be empty")
    with Image.open(BytesIO(image_jpeg)) as img:
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"image dimensions must be positive, got {(width, height)}")
        left = max(0, min(width, bx))
        top = max(0, min(height, by))
        right = max(left, min(width, bx + bw))
        bottom = max(top, min(height, by + bh))
        if right <= left or bottom <= top:
            raise ValueError("crop_box does not intersect image")
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        try:
            cropped = rgb.crop((left, top, right, bottom))
            try:
                buf = BytesIO()
                cropped.save(buf, format="JPEG", quality=quality)
                return buf.getvalue(), (left, top, right - left, bottom - top)
            finally:
                cropped.close()
        finally:
            if rgb is not img:
                rgb.close()


def crop_image_bytes(
    image_jpeg: bytes,
    crop_box: Sequence[int],
    *,
    quality: int = 85,
) -> bytes:
    """Crop ``image_jpeg`` to ``[x, y, w, h]`` and return JPEG bytes.

    The box is clamped to the decoded image bounds and must overlap the image.
    RGB images are cropped in place without a redundant ``convert("RGB")`` copy.
    """
    cropped, _ = _crop_image_bytes_with_box(image_jpeg, crop_box, quality=quality)
    return cropped


def _image_size(image_jpeg: bytes) -> tuple[int, int]:
    if not image_jpeg:
        raise ValueError("image bytes must not be empty")
    with Image.open(BytesIO(image_jpeg)) as img:
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"image dimensions must be positive, got {(width, height)}")
        return width, height


def _decodable_image_size(image_jpeg: bytes) -> tuple[int, int]:
    if not image_jpeg:
        raise ValueError("image bytes must not be empty")
    dims = parse_jpeg_dimensions(image_jpeg)
    if dims is not None:
        return dims
    with Image.open(BytesIO(image_jpeg)) as img:
        img.load()
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"image dimensions must be positive, got {(width, height)}")
        return width, height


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
            confidence, bad_conf = _parse_confidence(raw.confidence)
            if bad_conf:
                return cls(
                    found=False,
                    x=None,
                    y=None,
                    confidence=0.0,
                    reason="invalid_confidence",
                    pace_decision=raw.pace_decision,
                    pace_entropy=raw.pace_entropy,
                    model=raw.model,
                )
            if raw.found and (raw.x is None or raw.y is None):
                return cls(
                    found=False,
                    x=None,
                    y=None,
                    confidence=confidence,
                    reason=raw.reason or "invalid_coordinates",
                    pace_decision=raw.pace_decision,
                    pace_entropy=raw.pace_entropy,
                    model=raw.model,
                )
            return raw
        if not isinstance(raw, dict):
            return cls(found=False, reason="invalid_response")
        raw_timings = raw.get("timings")
        timings = raw_timings if isinstance(raw_timings, dict) else {}
        raw_found = raw.get("found", False)
        if not isinstance(raw_found, bool):
            return cls(found=False, reason="invalid_response")
        pace_decision = raw.get("pace_decision")
        if not isinstance(pace_decision, str):
            pace_decision = None
        if pace_decision is None and "pace_decision_code" in timings:
            code = _finite_number(timings.get("pace_decision_code"))
            if code is not None:
                pace_decision = _PACE_CODE_TO_DECISION.get(int(round(code)))
        pace_entropy = raw.get("pace_entropy")
        if pace_entropy is None and "pace_entropy" in timings:
            pace_entropy = timings.get("pace_entropy")
        if pace_entropy is not None:
            ent_num = _finite_number(pace_entropy)
            pace_entropy = float(ent_num) if ent_num is not None else None
        raw_reason = raw.get("reason")
        reason = None if raw_reason is None else str(raw_reason)

        x = _parse_coord(raw.get("x"))
        y = _parse_coord(raw.get("y"))
        confidence, bad_conf = _parse_confidence(raw.get("confidence", 0.0))

        found = raw_found
        if bad_conf:
            found = False
            x = None
            y = None
            reason = "invalid_confidence"
        elif found:
            if x is None or y is None:
                found = False
                x = None
                y = None
                reason = reason or "invalid_coordinates"
        return cls(
            found=found,
            x=x,
            y=y,
            confidence=confidence,
            reason=reason,
            pace_decision=pace_decision,
            pace_entropy=pace_entropy,
            model=str(raw.get("model") or ""),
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
        frac = _finite_number(crop_frac)
        if frac is None or not (0.0 < frac <= 1.0):
            raise ValueError(f"crop_frac must be in (0, 1], got {crop_frac}")
        agree = _finite_number(agree_px)
        if agree is None or agree < 0:
            raise ValueError(f"agree_px must be finite and >= 0, got {agree_px}")
        safe_conf = _finite_number(safe_confidence)
        if safe_conf is None or not (0.0 <= safe_conf <= 1.0):
            raise ValueError(f"safe_confidence must be in [0, 1], got {safe_confidence}")
        self.crop_frac = float(frac)
        self.agree_px = float(agree)
        self.safe_confidence = float(safe_conf)
        self.verify_safe_with_crop = bool(verify_safe_with_crop)

    def _effective_decision(self, probe: GroundProbe) -> str:
        if probe.reason == "pace_refused":
            return "refuse"
        if probe.pace_decision in {"safe", "zoom", "refuse"}:
            return probe.pace_decision
        if not probe.found:
            return "refuse"
        return "safe" if probe.confidence >= self.safe_confidence else "zoom"

    @staticmethod
    def _point_in_bounds(x: Any, y: Any, width: int, height: int) -> bool:
        if x is None or y is None:
            return False
        x_num = _finite_number(x)
        y_num = _finite_number(y)
        if x_num is None or y_num is None:
            return False
        return 0 <= x_num < width and 0 <= y_num < height

    def _sanitize_probe(self, probe: GroundProbe, width: int, height: int) -> GroundProbe:
        _, bad_conf = _parse_confidence(probe.confidence)
        if bad_conf:
            return replace(
                probe,
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                reason="invalid_confidence",
            )
        if probe.found and not self._point_in_bounds(probe.x, probe.y, width, height):
            return replace(
                probe,
                found=False,
                x=None,
                y=None,
                reason="invalid_coordinates",
            )
        return probe

    async def _detail_crop_probe(
        self,
        grounder: GrounderCallable,
        instruction: str,
        image_jpeg: bytes,
        width: int,
        height: int,
        point_x: int,
        point_y: int,
    ) -> tuple[tuple[int, int, float, str] | None, int, str | None]:
        """Verify a point on a 50% shift crop, falling back to full frame if crop fails."""
        try:
            box = compute_shift_crop(
                width, height, point_x, point_y, crop_frac=self.crop_frac
            )
            crop_jpeg, effective_box = await asyncio.to_thread(
                _crop_image_bytes_with_box, image_jpeg, box
            )
        except Exception:
            try:
                await asyncio.to_thread(_decodable_image_size, image_jpeg)
            except Exception:
                return None, 0, "invalid_image"
            # Image is valid but could not be cropped; retry on the full frame.
            p_full = self._sanitize_probe(
                await _call_grounder(grounder, instruction, image_jpeg),
                width,
                height,
            )
            if p_full.found and p_full.x is not None and p_full.y is not None:
                return (
                    (int(p_full.x), int(p_full.y), p_full.confidence, p_full.model),
                    1,
                    None,
                )
            return None, 1, None

        _, _, bw, bh = effective_box
        p_crop = self._sanitize_probe(
            await _call_grounder(grounder, instruction, crop_jpeg),
            bw,
            bh,
        )
        if p_crop.found and p_crop.x is not None and p_crop.y is not None:
            cx, cy = crop_to_full(p_crop.x, p_crop.y, effective_box)
            return (
                (cx, cy, p_crop.confidence, p_crop.model),
                1,
                None,
            )
        return None, 1, None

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
            try:
                width, height = _decodable_image_size(image_jpeg)
            except Exception:
                return CascadeResult(
                    found=False,
                    x=None,
                    y=None,
                    confidence=0.0,
                    stage="refused",
                    reason="invalid_image",
                    probes=0,
                )
        else:
            w_num = _finite_number(width)
            h_num = _finite_number(height)
            if w_num is None or h_num is None or w_num <= 0 or h_num <= 0:
                return CascadeResult(
                    found=False,
                    x=None,
                    y=None,
                    confidence=0.0,
                    stage="refused",
                    reason="invalid_frame",
                    probes=0,
                )
            width = int(w_num)
            height = int(h_num)
            try:
                _decodable_image_size(image_jpeg)
            except Exception:
                return CascadeResult(
                    found=False,
                    x=None,
                    y=None,
                    confidence=0.0,
                    stage="refused",
                    reason="invalid_image",
                    probes=0,
                )

        p1 = self._sanitize_probe(
            await _call_grounder(self.primary_grounder, instruction, image_jpeg),
            width,
            height,
        )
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
        p_crop_full, crop_probes, crop_failure = await self._detail_crop_probe(
            self.primary_grounder,
            instruction,
            image_jpeg,
            width,
            height,
            p1.x,
            p1.y,
        )
        probes += crop_probes
        if crop_failure is not None:
            return CascadeResult(
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                stage="refused",
                reason=crop_failure,
                model=p1.model,
                probes=probes,
            )
        if p_crop_full is not None:
            cx, cy, crop_conf, crop_model = p_crop_full
            if _distance_px(cx, cy, p1.x, p1.y) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=cx,
                    y=cy,
                    confidence=max(p1.confidence, crop_conf),
                    stage="stage1_safe" if decision == "safe" else "stage1_zoom",
                    model=crop_model or p1.model,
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
        p_crop_full: tuple[int, int, float, str] | None,
        probes: int,
    ) -> CascadeResult:
        assert self.secondary_grounder is not None
        p2 = self._sanitize_probe(
            await _call_grounder(self.secondary_grounder, instruction, image_jpeg),
            width,
            height,
        )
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
            cx, cy, crop_conf, _crop_model = p_crop_full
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
        p2_crop_full, crop_probes, crop_failure = await self._detail_crop_probe(
            self.secondary_grounder,
            instruction,
            image_jpeg,
            width,
            height,
            p2.x,
            p2.y,
        )
        probes += crop_probes
        if crop_failure is not None:
            return CascadeResult(
                found=False,
                x=None,
                y=None,
                confidence=0.0,
                stage="refused",
                reason=crop_failure,
                model=p2.model,
                probes=probes,
            )
        if p2_crop_full is not None:
            c2x, c2y, p2_crop_conf, _crop_model = p2_crop_full
            if _distance_px(c2x, c2y, p2.x, p2.y) <= self.agree_px:
                return CascadeResult(
                    found=True,
                    x=c2x,
                    y=c2y,
                    confidence=max(p2.confidence, p2_crop_conf),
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
