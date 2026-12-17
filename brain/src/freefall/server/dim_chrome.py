"""CommitJIT "Dim-the-Chrome" fast visual transition preprocessor (arXiv:2611.39728).

Builds a focused transition crop in <50 ms using pure-Pillow C-accelerated ops:
1. Computes per-pixel RGB diff between `before_jpeg` and `after_jpeg`.
2. Filters sub-pixel H.264/RDP compression jitter via `jitter_threshold`.
3. Dims unchanged background pixels by `dim_factor` (0.2x) while keeping changed
   regions at full brightness.
4. Crops around the changed bounding box (padded and shifted into bounds) and
   resizes cleanly to `out_size`.
5. Optionally draws a compact 2-line dark header bar with the UIA diff summary.
"""

from __future__ import annotations

import io
import time
from functools import lru_cache
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFont

from ..capture.gate import encode_jpeg

_HEADER_BG = (16, 18, 24)
_HEADER_BORDER = (48, 54, 68)
_HEADER_TEXT = (240, 244, 248)
_HEADER_LINE_H = 14
_HEADER_PAD_Y = 4
_HEADER_PAD_X = 6


@lru_cache(maxsize=16)
def _mask_lut(thresh: int) -> tuple[int, ...]:
    """Binary threshold LUT for an 8-bit mode `L` mask."""
    return tuple(255 if v > thresh else 0 for v in range(256))


@lru_cache(maxsize=32)
def _dim_rgb_lut(factor: float) -> tuple[int, ...]:
    """768-entry RGB LUT that scales every channel by `factor` (Pillow C LUT)."""
    return tuple(int(v * factor) for _ in range(3) for v in range(256))


def _load_rgb(jpeg: bytes, label: str) -> Image.Image:
    if not jpeg:
        raise ValueError(f"{label} jpeg bytes must not be empty")
    im = Image.open(io.BytesIO(jpeg))
    if im.mode != "RGB":
        try:
            return im.convert("RGB")
        finally:
            im.close()
    # Avoid Pillow's full-frame copy in `.convert("RGB")` for already-RGB JPEGs.
    im.load()
    return im


def _fit_into_box(width: int, height: int, max_w: int, max_h: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return max(1, max_w), max(1, max_h)
    scale = min(max_w / width, max_h / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _truncate_line(text: str, max_chars: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3] + "..."


def _draw_uia_header(img: Image.Image, uia_diff_lines: list[str]) -> Image.Image:
    lines = [ln for ln in (str(x or "").strip() for x in uia_diff_lines) if ln][:2]
    if not lines:
        return img
    header_h = _HEADER_PAD_Y * 2 + _HEADER_LINE_H * len(lines)
    canvas = Image.new("RGB", (img.width, img.height + header_h), _HEADER_BG)
    canvas.paste(img, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, header_h - 1), (img.width - 1, header_h - 1)], fill=_HEADER_BORDER, width=1)
    font = ImageFont.load_default()
    max_chars = max(16, (img.width - _HEADER_PAD_X * 2) // 6)
    for idx, line in enumerate(lines):
        y = _HEADER_PAD_Y + idx * _HEADER_LINE_H
        draw.text((_HEADER_PAD_X, y), _truncate_line(line, max_chars), fill=_HEADER_TEXT, font=font)
    return canvas


def _padded_crop_box(
    changed_box: tuple[int, int, int, int] | None,
    img_w: int,
    img_h: int,
    out_size: int,
) -> tuple[int, int, int, int]:
    if changed_box is None:
        return (0, 0, img_w, img_h)
    x0, y0, x1, y1 = changed_box
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = max(24, int(bw * 0.25))
    pad_y = max(24, int(bh * 0.25))
    min_crop = max(96, out_size // 2)
    crop_w = min(img_w, max(bw + 2 * pad_x, min_crop))
    crop_h = min(img_h, max(bh + 2 * pad_y, min_crop))
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    left = max(0, min(img_w - crop_w, cx - crop_w // 2))
    top = max(0, min(img_h - crop_h, cy - crop_h // 2))
    return (left, top, left + crop_w, top + crop_h)


def build_dimmed_transition_crop(
    before_jpeg: bytes,
    after_jpeg: bytes,
    *,
    uia_diff_lines: list[str] | None = None,
    jitter_threshold: int = 18,
    dim_factor: float = 0.2,
    out_size: int = 384,
) -> tuple[bytes, dict[str, Any]]:
    """Build a CommitJIT Dim-the-Chrome transition crop and stats dict."""
    started = time.perf_counter()

    after_rgb = _load_rgb(after_jpeg, "after")
    before_rgb = _load_rgb(before_jpeg, "before")
    if before_rgb.size != after_rgb.size:
        before_rgb = before_rgb.resize(after_rgb.size, Image.Resampling.BILINEAR)

    thresh = max(0, min(255, int(jitter_threshold)))
    factor = max(0.0, min(1.0, float(dim_factor)))
    target_size = max(64, int(out_size))

    diff_rgb = ImageChops.difference(before_rgb, after_rgb)
    r_ch, g_ch, b_ch = diff_rgb.split()
    max_diff = ImageChops.lighter(ImageChops.lighter(r_ch, g_ch), b_ch)
    mask = max_diff.point(_mask_lut(thresh), mode="L")

    changed_box = mask.getbbox()
    total_pixels = after_rgb.width * after_rgb.height
    changed_ratio = (mask.histogram()[255] / total_pixels) if total_pixels else 0.0

    # Crop around the changed region BEFORE dimming/compositing: bookkeeping the
    # mask over the full 1080p frame is cheap, dimming 2M+ pixels only to discard
    # ~95% of them is not.
    crop_box = _padded_crop_box(changed_box, after_rgb.width, after_rgb.height, target_size)
    after_crop = after_rgb.crop(crop_box)
    mask_crop = mask.crop(crop_box)
    dimmed_bg = after_crop.point(_dim_rgb_lut(factor))
    cropped = Image.composite(after_crop, dimmed_bg, mask_crop)

    header_lines = [ln for ln in (str(x or "").strip() for x in (uia_diff_lines or [])) if ln][:2]
    header_h = (_HEADER_PAD_Y * 2 + _HEADER_LINE_H * len(header_lines)) if header_lines else 0
    body_max_h = max(32, target_size - header_h)
    resized_size = _fit_into_box(cropped.width, cropped.height, target_size, body_max_h)
    if resized_size != cropped.size:
        cropped = cropped.resize(resized_size, Image.Resampling.BILINEAR)

    if header_lines:
        cropped = _draw_uia_header(cropped, header_lines)

    out_jpeg = encode_jpeg(cropped, quality=80)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    stats: dict[str, Any] = {
        "changed_ratio": round(changed_ratio, 6),
        "changed_box": list(changed_box) if changed_box is not None else None,
        "crop_box": list(crop_box),
        "out_size": [cropped.width, cropped.height],
        "ms": elapsed_ms,
    }
    return out_jpeg, stats


def _roi_zoom_crop_box(
    roi_box: tuple[int, int, int, int] | None,
    img_w: int,
    img_h: int,
    zoom_fraction: float,
) -> tuple[int, int, int, int]:
    frac = max(0.05, min(1.0, float(zoom_fraction)))
    if roi_box is None:
        top = min(48, int(round(img_h * 0.04)))
        right = max(1, int(round(img_w * 0.55)))
        bottom = max(top + 1, int(round(img_h * 0.65)))
        return (0, top, min(img_w, right), min(img_h, bottom))

    x, y, w, h = (int(v) for v in roi_box)
    if w <= 0 or h <= 0:
        return _roi_zoom_crop_box(None, img_w, img_h, zoom_fraction)
    x0 = max(0, min(img_w - 1, x))
    y0 = max(0, min(img_h - 1, y))
    x1 = max(x0 + 1, min(img_w, x + w))
    y1 = max(y0 + 1, min(img_h, y + h))
    roi_w = x1 - x0
    roi_h = y1 - y0

    pad = int(round(max(roi_w, roi_h) * 0.25))
    crop_w = min(img_w, max(roi_w + 2 * pad, int(round(img_w * frac))))
    crop_h = min(img_h, max(roi_h + 2 * pad, int(round(img_h * frac))))
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    left = max(0, min(img_w - crop_w, cx - crop_w // 2))
    top = max(0, min(img_h - crop_h, cy - crop_h // 2))
    return (left, top, left + crop_w, top + crop_h)


def build_roi_zoom_crop(
    jpeg_bytes: bytes,
    *,
    roi_box: tuple[int, int, int, int] | None = None,
    zoom_fraction: float = 0.5,
    out_max_edge: int = 960,
    quality: int = 85,
) -> bytes:
    """Build a fast high-resolution ROI zoom crop for uncertain visual claims.

    `roi_box` is `(x, y, w, h)` in full-frame pixels. When provided, crops around
    it with generous context padding (at least `zoom_fraction` of the frame) and
    shifts the crop window into bounds instead of clipping the ROI. When omitted,
    crops the primary upper-left content workspace quadrant so dense tables,
    ribbons and forms get roughly 2x effective pixel density.
    """
    rgb = _load_rgb(jpeg_bytes, "frame")
    if rgb.width <= 0 or rgb.height <= 0:
        raise ValueError("frame dimensions must be positive")
    crop_box = _roi_zoom_crop_box(roi_box, rgb.width, rgb.height, zoom_fraction)
    cropped = rgb.crop(crop_box)
    if cropped.width <= 0 or cropped.height <= 0:
        raise ValueError("empty ROI zoom crop")

    max_edge = max(64, int(out_max_edge))
    longest = max(cropped.width, cropped.height)
    if longest > max_edge:
        scale = max_edge / longest
        resized = (
            max(1, int(round(cropped.width * scale))),
            max(1, int(round(cropped.height * scale))),
        )
        cropped = cropped.resize(resized, Image.Resampling.LANCZOS)

    q = max(1, min(95, int(quality)))
    return encode_jpeg(cropped, quality=q)
