"""Smart crop, zoom, Set-of-Mark (SoM) overlays, and compact UIA tree formatting."""
from __future__ import annotations

import math
import threading
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw, ImageFont

_TLS = threading.local()
_PALETTE = [
    (0, 195, 255),
    (255, 110, 0),
    (50, 220, 100),
    (255, 60, 150),
    (255, 200, 0),
    (160, 110, 255),
]


def _buf() -> BytesIO:
    b = getattr(_TLS, "buf", None)
    if b is None:
        b = BytesIO()
        _TLS.buf = b
    b.seek(0)
    b.truncate(0)
    return b


def crop_zoom_jpeg(
    jpeg: bytes,
    *,
    crop: list[int] | tuple[int, int, int, int] | None = None,
    zoom: float = 1.0,
    max_edge: int | None = None,
    quality: int = 78,
) -> tuple[bytes, int, int]:
    """Optionally crop [x, y, w, h], zoom (>1.0), and/or cap max_edge on a JPEG."""
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
        im.load()
        rgb = im if im.mode == "RGB" else im.convert("RGB")

    # Remember whether any step really touched the pixels: a capped max_edge
    # resizes rgb, so re-testing rgb.size afterwards would hand back the
    # original full-resolution bytes next to the downscaled dimensions.
    scaled = False

    if crop is not None:
        if len(crop) != 4:
            raise ValueError("crop must be [x, y, w, h]")
        x, y, w, h = (int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3]))
        x0 = max(0, min(rgb.width - 1, x))
        y0 = max(0, min(rgb.height - 1, y))
        x1 = max(x0 + 1, min(rgb.width, x + max(1, w)))
        y1 = max(y0 + 1, min(rgb.height, y + max(1, h)))
        rgb = rgb.crop((x0, y0, x1, y1))
        scaled = True

    if zoom and zoom > 1.01:
        scale = min(float(zoom), 4.0)
        nw = min(2048, max(1, round(rgb.width * scale)))
        nh = min(2048, max(1, round(rgb.height * scale)))
        if (nw, nh) != rgb.size:
            rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
            scaled = True

    if max_edge and max(rgb.size) > max_edge:
        scale = max_edge / max(rgb.size)
        nw = max(1, round(rgb.width * scale))
        nh = max(1, round(rgb.height * scale))
        rgb = rgb.resize((nw, nh), Image.Resampling.BOX)
        scaled = True

    if not scaled:
        return jpeg, rgb.width, rgb.height

    out = _buf()
    rgb.save(out, "JPEG", quality=max(30, min(95, int(quality))), subsampling=2)
    return out.getvalue(), rgb.width, rgb.height


def draw_set_of_mark(
    jpeg: bytes,
    elements: list[dict],
    *,
    crop: list[int] | tuple[int, int, int, int] | None = None,
    zoom: float = 1.0,
    quality: int = 78,
) -> bytes:
    """Draw numbered Set-of-Mark (#e1..#eN) bounding boxes on top of a JPEG."""
    if not elements:
        return jpeg
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
        im.load()
        canvas = (im if im.mode == "RGB" else im.convert("RGB")).copy()

    ox, oy = (int(crop[0]), int(crop[1])) if crop is not None and len(crop) == 4 else (0, 0)
    z = min(float(zoom), 4.0) if zoom and zoom > 1.01 else 1.0
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, el in enumerate(elements[:120]):
        try:
            ex = round((int(el["x"]) - ox) * z)
            ey = round((int(el["y"]) - oy) * z)
            ew = max(2, round(int(el["w"]) * z))
            eh = max(2, round(int(el["h"]) * z))
        except (KeyError, TypeError, ValueError):
            continue
        if ex + ew <= 0 or ey + eh <= 0 or ex >= canvas.width or ey >= canvas.height:
            continue
        x0 = max(0, ex)
        y0 = max(0, ey)
        x1 = min(canvas.width - 1, ex + ew)
        y1 = min(canvas.height - 1, ey + eh)
        color = _PALETTE[idx % len(_PALETTE)]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        tag = str(el.get("id") or f"e{idx + 1}")
        tw = len(tag) * 6 + 6
        th = 12
        ly0 = max(0, y0 - th if y0 >= th else y0)
        lx0 = max(0, min(canvas.width - tw - 1, x0))
        draw.rectangle([lx0, ly0, lx0 + tw, ly0 + th], fill=color)
        draw.text((lx0 + 3, ly0 + 1), tag, fill=(0, 0, 0), font=font)

    out = _buf()
    canvas.save(out, "JPEG", quality=max(35, min(95, int(quality))), subsampling=2)
    return out.getvalue()


def format_ui_tree_compact(
    elements: list[dict], max_items: int | None = 120
) -> list[dict]:
    """Trim UIA element dicts to minimal high-signal JSON for MCP agents."""
    out: list[dict] = []
    items = elements if max_items is None else elements[:max_items]
    for idx, el in enumerate(items):
        item: dict = {
            "id": el.get("id") or f"e{idx + 1}",
            "role": el.get("role", ""),
            "title": el.get("title", ""),
            "box": [el.get("x", 0), el.get("y", 0), el.get("w", 0), el.get("h", 0)],
        }
        is_password = el.get("is_password") is True
        if is_password:
            item["is_password"] = True
        else:
            val = el.get("value")
            if val:
                item["value"] = val
        if el.get("occluded") is True:
            item["occluded"] = True
        desc = str(el.get("description") or "").strip()
        if desc:
            item["description"] = desc if len(desc) <= 120 else desc[:117] + "..."
        pats = el.get("patterns")
        if pats:
            item["patterns"] = pats
        if el.get("enabled") is False:
            item["enabled"] = False
        out.append(item)
    return out


def _valid_frame_dims(frame) -> tuple[float, float] | None:
    if not isinstance(frame, (list, tuple)) or len(frame) < 2:
        return None
    if isinstance(frame[0], bool) or isinstance(frame[1], bool):
        return None
    try:
        width = float(frame[0])
        height = float(frame[1])
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(width) or not math.isfinite(height):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def _scale_box_value(value, factor: float) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return int(round(float(value) * factor))


def _copy_ui_element(element):
    if not isinstance(element, dict):
        return element
    copied = dict(element)
    box = element.get("box")
    if isinstance(box, list):
        copied["box"] = list(box)
    return copied


def scale_ui_elements_to_frame(
    elements: list[dict],
    src_frame: list[int] | tuple[int, int] | None,
    dst_frame: list[int] | tuple[int, int] | None,
) -> list[dict]:
    """Scale UIA element boxes from ``src_frame`` into ``dst_frame``.

    Scales both compact ``box: [x, y, w, h]`` entries and flat ``x/y/w/h``
    fields proportionally while preserving every other field. Inputs are never
    mutated; identical or invalid frames return shallow copies unchanged.
    """
    items = list(elements or [])
    src = _valid_frame_dims(src_frame)
    dst = _valid_frame_dims(dst_frame)
    if src is None or dst is None or src == dst:
        return [_copy_ui_element(el) for el in items]

    scale_x = dst[0] / src[0]
    scale_y = dst[1] / src[1]
    scaled_elements: list = []
    for element in items:
        if not isinstance(element, dict):
            scaled_elements.append(element)
            continue
        item = dict(element)
        box = element.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            scaled_box = [
                _scale_box_value(box[0], scale_x),
                _scale_box_value(box[1], scale_y),
                _scale_box_value(box[2], scale_x),
                _scale_box_value(box[3], scale_y),
            ]
            if all(value is not None for value in scaled_box):
                item["box"] = scaled_box
            elif isinstance(box, list):
                item["box"] = list(box)
        for key, factor in (
            ("x", scale_x),
            ("y", scale_y),
            ("w", scale_x),
            ("h", scale_y),
        ):
            if key not in element:
                continue
            scaled_value = _scale_box_value(element.get(key), factor)
            if scaled_value is not None:
                item[key] = scaled_value
        scaled_elements.append(item)
    return scaled_elements


def _expand_and_clamp_box(
    box: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    *,
    pad: int,
    min_size: int,
) -> list[int]:
    x0, y0, x1, y1 = box
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(full_w, x1 + pad)
    y1 = min(full_h, y1 + pad)
    w = x1 - x0
    h = y1 - y0
    if w < min_size and full_w > w:
        grow = min(min_size, full_w) - w
        x0 = max(0, x0 - grow // 2)
        x1 = min(full_w, x0 + min(min_size, full_w))
        x0 = max(0, x1 - min(min_size, full_w))
    if h < min_size and full_h > h:
        grow = min(min_size, full_h) - h
        y0 = max(0, y0 - grow // 2)
        y1 = min(full_h, y0 + min(min_size, full_h))
        y0 = max(0, y1 - min(min_size, full_h))
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def compute_diff_crop(
    prev_jpeg: bytes | None,
    curr_jpeg: bytes,
    *,
    changed_rect: list[int] | tuple[int, int, int, int] | None = None,
    pad: int = 48,
    min_size: int = 240,
    max_area_ratio: float = 0.65,
    threshold: int = 12,
) -> tuple[list[int] | None, bool]:
    """Locate the changed screen region between two JPEGs.

    Returns ``(crop_rect, unchanged)``:
    - ``(None, True)`` when the frame did not change (caller can skip sending any image);
    - ``([x, y, w, h], False)`` when a localized region changed (<= ``max_area_ratio``);
    - ``(None, False)`` when most of the screen changed or no previous frame exists.
    """
    if prev_jpeg is not None and prev_jpeg == curr_jpeg:
        return None, True

    with Image.open(BytesIO(curr_jpeg), formats=["JPEG"]) as curr_im:
        full_w, full_h = curr_im.size
        if full_w <= 0 or full_h <= 0:
            return None, False

        if (
            isinstance(changed_rect, (list, tuple))
            and len(changed_rect) == 4
            and int(changed_rect[2]) > 0
            and int(changed_rect[3]) > 0
        ):
            cx, cy, cw, ch = (
                int(changed_rect[0]),
                int(changed_rect[1]),
                int(changed_rect[2]),
                int(changed_rect[3]),
            )
            rect = _expand_and_clamp_box(
                (cx, cy, cx + cw, cy + ch), full_w, full_h, pad=pad, min_size=min_size
            )
            if (rect[2] * rect[3]) <= full_w * full_h * max_area_ratio:
                return rect, False
            return None, False

        if prev_jpeg is None:
            return None, False

        curr_im.load()
        with Image.open(BytesIO(prev_jpeg), formats=["JPEG"]) as prev_im:
            if prev_im.size != (full_w, full_h):
                return None, False
            prev_im.load()
            step = 4 if max(full_w, full_h) >= 400 else 1
            sw = max(1, full_w // step)
            sh = max(1, full_h // step)
            p_gray = prev_im.convert("L").resize((sw, sh), Image.Resampling.BOX)
            c_gray = curr_im.convert("L").resize((sw, sh), Image.Resampling.BOX)

    diff = ImageChops.difference(p_gray, c_gray)
    mask = diff.point(lambda px: 255 if px >= threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return None, True

    sx0, sy0, sx1, sy1 = bbox
    raw_box = (
        int(sx0 * full_w / sw),
        int(sy0 * full_h / sh),
        int((sx1 * full_w + sw - 1) / sw),
        int((sy1 * full_h + sh - 1) / sh),
    )
    rect = _expand_and_clamp_box(raw_box, full_w, full_h, pad=pad, min_size=min_size)
    if (rect[2] * rect[3]) > full_w * full_h * max_area_ratio:
        return None, False
    return rect, False
