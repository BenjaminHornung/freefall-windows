"""Smart crop, zoom, Set-of-Mark (SoM) overlays, and compact UIA tree formatting."""
from __future__ import annotations

import threading
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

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


def format_ui_tree_compact(elements: list[dict], max_items: int = 120) -> list[dict]:
    """Trim UIA element dicts to minimal high-signal JSON for MCP agents."""
    out: list[dict] = []
    for idx, el in enumerate(elements[:max_items]):
        item: dict = {
            "id": el.get("id") or f"e{idx + 1}",
            "role": el.get("role", ""),
            "title": el.get("title", ""),
            "box": [el.get("x", 0), el.get("y", 0), el.get("w", 0), el.get("h", 0)],
        }
        val = el.get("value")
        if val:
            item["value"] = val
        pats = el.get("patterns")
        if pats:
            item["patterns"] = pats
        if el.get("enabled") is False:
            item["enabled"] = False
        out.append(item)
    return out
