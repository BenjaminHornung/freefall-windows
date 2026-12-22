"""Smart crop, zoom, Set-of-Mark (SoM) overlays, and compact UIA tree formatting."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw, ImageFont

# (x0, y0, x1, y1), as Pillow uses it: x1 and y1 are exclusive.
PixelBox = tuple[int, int, int, int]

# A change thinner or smaller than this is a blinking caret or glyph jitter.
DIFF_CARET_THICKNESS_PX = 4
DIFF_NOISE_AREA_PX = 256
# In a small explicit crop, a change above this share of the image is always real.
DIFF_NOISE_MAX_FRAME_SHARE = 0.05
# Rounding to 4 px cells and JPEG ringing widen a measured change by about this much.
DIFF_EDGE_SLACK_PX = 8
# Changes in touching tiles of this size form one region, so a text line stays whole.
DIFF_REGION_TILE_PX = 16

_TLS = threading.local()
_PALETTE = [
    (0, 195, 255),
    (255, 110, 0),
    (50, 220, 100),
    (255, 60, 150),
    (255, 200, 0),
    (160, 110, 255),
]


@dataclass(frozen=True)
class DiffCrop:
    """The part of a frame worth sending after a screen change."""

    # [x, y, w, h] in frame pixels. None means no image if ``unchanged``, else the full frame.
    crop_box: list[int] | None
    unchanged: bool
    # Share of the frame's pixels to send: 0.0 when unchanged, 1.0 for the full frame.
    area_ratio: float
    # True when caret blinks or specks were ignored.
    noise_filtered: bool = False

    @property
    def token_savings_ratio(self) -> float:
        """Estimated share of vision tokens saved, as image tokens grow with the pixels."""
        return round(1.0 - self.area_ratio, 4)


def _buf() -> BytesIO:
    b = getattr(_TLS, "buf", None)
    if b is None:
        b = BytesIO()
        _TLS.buf = b
    b.seek(0)
    b.truncate(0)
    return b


@dataclass(frozen=True)
class DiffEncodeResult:
    """Result of diff analysis plus the optional encoded JPEG of the changed region."""

    diff: DiffCrop
    jpeg: bytes | None
    width: int
    height: int


class GrayCache:
    """Thread-safe bounded cache mapping exact JPEG ``bytes`` objects to grayscale frames.

    Keys are matched by object identity (``cached is data``) while holding a strong
    reference inside the bounded entry list, avoiding both full-buffer hashing and
    stale ``id()`` reuse after garbage collection.
    """

    def __init__(self, maxsize: int = 2) -> None:
        self._maxsize = max(0, int(maxsize))
        self._lock = threading.Lock()
        self._entries: list[tuple[bytes, Image.Image]] = []

    def get(self, jpeg: bytes) -> Image.Image | None:
        with self._lock:
            for idx, (cached_bytes, gray) in enumerate(self._entries):
                if cached_bytes is jpeg:
                    if idx != len(self._entries) - 1:
                        self._entries.append(self._entries.pop(idx))
                    return gray
        return None

    def put(self, jpeg: bytes, gray: Image.Image) -> None:
        if self._maxsize <= 0:
            return
        with self._lock:
            for idx, (cached_bytes, _) in enumerate(self._entries):
                if cached_bytes is jpeg:
                    self._entries.pop(idx)
                    self._entries.append((jpeg, gray))
                    return
            self._entries.append((jpeg, gray))
            while len(self._entries) > self._maxsize:
                self._entries.pop(0)


def _crop_box(
    crop: list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
) -> PixelBox:
    if len(crop) != 4:
        raise ValueError("crop must be [x, y, w, h]")
    x, y, w, h = (int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3]))
    x0 = max(0, min(width - 1, x))
    y0 = max(0, min(height - 1, y))
    x1 = max(x0 + 1, min(width, x + max(1, w)))
    y1 = max(y0 + 1, min(height, y + max(1, h)))
    return x0, y0, x1, y1


def _crop_zoom_encode_rgb(
    rgb: Image.Image,
    original_jpeg: bytes,
    *,
    crop: list[int] | tuple[int, int, int, int] | None = None,
    zoom: float = 1.0,
    max_edge: int | None = None,
    quality: int = 78,
) -> tuple[bytes, int, int]:
    # Remember whether any step really touched the pixels: a capped max_edge
    # resizes rgb, so re-testing rgb.size afterwards would hand back the
    # original full-resolution bytes next to the downscaled dimensions.
    scaled = False

    if crop is not None:
        rgb = rgb.crop(_crop_box(crop, rgb.width, rgb.height))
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
        return original_jpeg, rgb.width, rgb.height

    out = _buf()
    rgb.save(out, "JPEG", quality=max(30, min(95, int(quality))), subsampling=2)
    return out.getvalue(), rgb.width, rgb.height


def _decode_rgb_and_gray(jpeg: bytes) -> tuple[Image.Image, Image.Image]:
    """Decode JPEG bytes once into RGB and derive grayscale via exact RGB->L."""
    im = Image.open(BytesIO(jpeg), formats=["JPEG"])
    try:
        im.load()
        if im.mode == "RGB":
            rgb = im
            im = None
        else:
            rgb = im.convert("RGB")
    finally:
        if im is not None:
            im.close()
    try:
        gray = rgb.convert("L")
    except Exception:
        rgb.close()
        raise
    return rgb, gray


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
        return _crop_zoom_encode_rgb(
            rgb,
            jpeg,
            crop=crop,
            zoom=zoom,
            max_edge=max_edge,
            quality=quality,
        )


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


def _changed_rect_box(changed_rect, full_w: int, full_h: int) -> PixelBox | None:
    """Return the part of a reported ``[x, y, w, h]`` inside the frame, None without any."""
    if not isinstance(changed_rect, (list, tuple)) or len(changed_rect) != 4:
        return None
    x, y, w, h = (int(value) for value in changed_rect)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(full_w, x + w), min(full_h, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _is_thin_strip(width: int, height: int) -> bool:
    return min(width, height) < DIFF_CARET_THICKNESS_PX


def _changed_regions(mask: Image.Image, tile: int) -> list[PixelBox]:
    """Group the changed cells of ``mask`` into regions of touching tiles.

    Working on tiles instead of single cells keeps this fast on a full-screen change.
    """
    tiles = mask.reduce(tile)
    columns = tiles.width
    pending = {index for index, value in enumerate(tiles.tobytes()) if value}
    regions: list[PixelBox] = []
    while pending:
        stack = [pending.pop()]
        top, left = divmod(stack[0], columns)
        bottom, right = top, left
        while stack:
            row, column = divmod(stack.pop(), columns)
            top, bottom = min(top, row), max(bottom, row)
            left, right = min(left, column), max(right, column)
            for near_row in range(row - 1, row + 2):
                for near_column in range(max(0, column - 1), min(columns, column + 2)):
                    neighbor = near_row * columns + near_column
                    if neighbor in pending:
                        pending.remove(neighbor)
                        stack.append(neighbor)
        x, y = left * tile, top * tile
        window = (x, y, min(mask.width, (right + 1) * tile), min(mask.height, (bottom + 1) * tile))
        x0, y0, x1, y1 = mask.crop(window).getbbox()
        regions.append((x + x0, y + y0, x + x1, y + y1))
    return regions


def _changed_size(
    prev_gray: Image.Image, curr_gray: Image.Image, box: PixelBox, threshold: int
) -> tuple[int, int]:
    """Measure the change inside ``box`` in real pixels.

    ``box`` is rounded to whole cells and widened by JPEG ringing, which can make a
    2 px caret look 16 px wide. The hard core of the change has the true size. A box
    much larger than its core also holds a soft change, such as the light background
    of a focused text field, and then counts in full.
    """
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    diff = ImageChops.difference(prev_gray.crop(box), curr_gray.crop(box))
    core_threshold = max(threshold, diff.getextrema()[1] // 2)
    core = diff.point(lambda px: 255 if px >= core_threshold else 0).getbbox()
    if core is None:
        return width, height
    core_w, core_h = core[2] - core[0], core[3] - core[1]
    if width - core_w > DIFF_EDGE_SLACK_PX or height - core_h > DIFF_EDGE_SLACK_PX:
        return width, height
    return core_w, core_h


def _without_noise(
    regions: list[PixelBox],
    prev_gray: Image.Image,
    curr_gray: Image.Image,
    *,
    threshold: int,
    noise_area: float,
) -> list[PixelBox]:
    """Drop caret strips, and tiny specks unless together they are a real change."""
    real: list[PixelBox] = []
    specks: list[PixelBox] = []
    speck_area = 0
    for box in regions:
        width, height = _changed_size(prev_gray, curr_gray, box, threshold)
        if _is_thin_strip(width, height):
            continue
        if width * height < noise_area:
            specks.append(box)
            speck_area += width * height
        else:
            real.append(box)
    # Many small changes at once, such as a column of ticked checkboxes, are no blink.
    return real + specks if speck_area >= noise_area else real


def _reported_change_box(
    changed_rect: list[int] | tuple[int, int, int, int] | None,
    full_w: int,
    full_h: int,
    noise_area: float,
) -> PixelBox | None:
    reported = _changed_rect_box(changed_rect, full_w, full_h)
    if reported is None:
        return None
    width, height = reported[2] - reported[0], reported[3] - reported[1]
    if not _is_thin_strip(width, height) and width * height >= noise_area:
        return reported
    return None


def _analyze_gray(
    prev_gray: Image.Image | None,
    curr_gray: Image.Image | None,
    *,
    orig_w: int,
    orig_h: int,
    changed_rect: list[int] | tuple[int, int, int, int] | None = None,
    pad: int = 48,
    min_size: int = 240,
    max_area_ratio: float = 0.65,
    threshold: int = 12,
) -> DiffCrop:
    """Locate the changed region between two grayscale frames, ignoring blinking carets."""
    full_frame = DiffCrop(crop_box=None, unchanged=False, area_ratio=1.0)
    if orig_w <= 0 or orig_h <= 0:
        return full_frame
    frame_area = orig_w * orig_h
    noise_area = min(DIFF_NOISE_AREA_PX, frame_area * DIFF_NOISE_MAX_FRAME_SHARE)

    def padded_crop(box: PixelBox, *, noise_filtered: bool) -> DiffCrop:
        rect = _expand_and_clamp_box(box, orig_w, orig_h, pad=pad, min_size=min_size)
        area_ratio = rect[2] * rect[3] / frame_area
        if area_ratio > max_area_ratio:
            return replace(full_frame, noise_filtered=noise_filtered)
        return DiffCrop(
            crop_box=rect,
            unchanged=False,
            area_ratio=round(area_ratio, 4),
            noise_filtered=noise_filtered,
        )

    reported = _reported_change_box(changed_rect, orig_w, orig_h, noise_area)
    if reported is not None:
        return padded_crop(reported, noise_filtered=False)
    # The rect covers only the newest frame: a caret blink there says nothing
    # about larger changes since prev_gray, so compare the pixels instead.

    if prev_gray is None or curr_gray is None:
        return full_frame
    if prev_gray.size != (orig_w, orig_h) or curr_gray.size != (orig_w, orig_h):
        return full_frame

    step = 4 if max(orig_w, orig_h) >= 400 else 1
    sw = max(1, orig_w // step)
    sh = max(1, orig_h // step)
    diff = ImageChops.difference(
        prev_gray.resize((sw, sh), Image.Resampling.BOX),
        curr_gray.resize((sw, sh), Image.Resampling.BOX),
    )
    mask = diff.point(lambda px: 255 if px >= threshold else 0)
    if mask.histogram()[255] > sw * sh * max_area_ratio:
        # The changed cells alone exceed the largest crop, so skip grouping them.
        return full_frame
    regions = [
        (
            int(x0 * orig_w / sw),
            int(y0 * orig_h / sh),
            int((x1 * orig_w + sw - 1) / sw),
            int((y1 * orig_h + sh - 1) / sh),
        )
        for x0, y0, x1, y1 in _changed_regions(mask, DIFF_REGION_TILE_PX // step)
    ]
    real = _without_noise(
        regions, prev_gray, curr_gray, threshold=threshold, noise_area=noise_area
    )
    noise_filtered = len(real) < len(regions)
    if not real:
        return DiffCrop(
            crop_box=None, unchanged=True, area_ratio=0.0, noise_filtered=noise_filtered
        )
    union = (
        min(box[0] for box in real),
        min(box[1] for box in real),
        max(box[2] for box in real),
        max(box[3] for box in real),
    )
    return padded_crop(union, noise_filtered=noise_filtered)


def analyze_diff_crop(
    prev_jpeg: bytes | None,
    curr_jpeg: bytes,
    *,
    changed_rect: list[int] | tuple[int, int, int, int] | None = None,
    pad: int = 48,
    min_size: int = 240,
    max_area_ratio: float = 0.65,
    threshold: int = 12,
) -> DiffCrop:
    """Locate the changed screen region between two JPEGs, ignoring blinking carets.

    A caret strip or a change below ``DIFF_NOISE_AREA_PX`` counts as unchanged, and
    it does not widen the crop of a larger change elsewhere on the screen.
    """
    if prev_jpeg is not None and prev_jpeg == curr_jpeg:
        return DiffCrop(crop_box=None, unchanged=True, area_ratio=0.0)

    full_frame = DiffCrop(crop_box=None, unchanged=False, area_ratio=1.0)
    with Image.open(BytesIO(curr_jpeg), formats=["JPEG"]) as curr_im:
        full_w, full_h = curr_im.size
        if full_w <= 0 or full_h <= 0:
            return full_frame
        frame_area = full_w * full_h
        noise_area = min(DIFF_NOISE_AREA_PX, frame_area * DIFF_NOISE_MAX_FRAME_SHARE)
        reported = _reported_change_box(changed_rect, full_w, full_h, noise_area)
        if reported is not None or prev_jpeg is None:
            return _analyze_gray(
                None,
                None,
                orig_w=full_w,
                orig_h=full_h,
                changed_rect=changed_rect,
                pad=pad,
                min_size=min_size,
                max_area_ratio=max_area_ratio,
                threshold=threshold,
            )

        curr_im.load()
        with Image.open(BytesIO(prev_jpeg), formats=["JPEG"]) as prev_im:
            if prev_im.size != (full_w, full_h):
                return full_frame
            prev_im.load()
            prev_rgb = prev_im if prev_im.mode == "RGB" else prev_im.convert("RGB")
            curr_rgb = curr_im if curr_im.mode == "RGB" else curr_im.convert("RGB")
            prev_gray = prev_rgb.convert("L")
            curr_gray = curr_rgb.convert("L")

    return _analyze_gray(
        prev_gray,
        curr_gray,
        orig_w=full_w,
        orig_h=full_h,
        changed_rect=changed_rect,
        pad=pad,
        min_size=min_size,
        max_area_ratio=max_area_ratio,
        threshold=threshold,
    )


def diff_and_encode(
    prev_jpeg: bytes | None,
    curr_jpeg: bytes,
    *,
    changed_rect: list[int] | tuple[int, int, int, int] | None = None,
    crop: list[int] | tuple[int, int, int, int] | None = None,
    zoom: float = 1.0,
    max_edge: int | None = None,
    quality: int = 68,
    pad: int = 48,
    min_size: int = 240,
    max_area_ratio: float = 0.65,
    threshold: int = 12,
    gray_cache: GrayCache | None = None,
) -> DiffEncodeResult:
    """Analyze the diff between two JPEGs and encode the changed region in one decode pass."""
    prev_bytes = prev_jpeg if prev_jpeg is None or type(prev_jpeg) is bytes else bytes(prev_jpeg)
    curr_bytes = curr_jpeg if type(curr_jpeg) is bytes else bytes(curr_jpeg)

    if prev_bytes is not None and prev_bytes == curr_bytes:
        return DiffEncodeResult(
            diff=DiffCrop(crop_box=None, unchanged=True, area_ratio=0.0),
            jpeg=None,
            width=0,
            height=0,
        )

    explicit_crop = list(crop) if crop is not None else None
    if explicit_crop is not None and len(explicit_crop) != 4:
        raise ValueError("crop must be [x, y, w, h]")

    # Look up prev_gray before inserting curr_gray so a 1-slot cache never evicts prev.
    prev_gray_cached = (
        gray_cache.get(prev_bytes)
        if gray_cache is not None and prev_bytes is not None
        else None
    )

    curr_rgb, curr_gray = _decode_rgb_and_gray(curr_bytes)
    try:
        full_w, full_h = curr_rgb.size
        frame_area = full_w * full_h

        def _load_prev_gray() -> Image.Image:
            if prev_gray_cached is not None:
                return prev_gray_cached
            prev_rgb, prev_gray = _decode_rgb_and_gray(prev_bytes)
            prev_rgb.close()
            if gray_cache is not None:
                gray_cache.put(prev_bytes, prev_gray)
            return prev_gray

        if explicit_crop is not None:
            curr_box = _crop_box(explicit_crop, full_w, full_h)
            if prev_bytes is None:
                unchanged = False
                noise_filtered = False
            else:
                prev_gray = _load_prev_gray()
                prev_box = _crop_box(explicit_crop, prev_gray.width, prev_gray.height)
                prev_sub = prev_gray.crop(prev_box)
                curr_sub = curr_gray.crop(curr_box)
                sub_diff = _analyze_gray(
                    prev_sub,
                    curr_sub,
                    orig_w=curr_sub.width,
                    orig_h=curr_sub.height,
                    changed_rect=None,
                    pad=pad,
                    min_size=min_size,
                    max_area_ratio=max_area_ratio,
                    threshold=threshold,
                )
                unchanged = sub_diff.unchanged
                noise_filtered = sub_diff.noise_filtered
            if gray_cache is not None:
                gray_cache.put(curr_bytes, curr_gray)
            if unchanged:
                return DiffEncodeResult(
                    diff=DiffCrop(
                        crop_box=None,
                        unchanged=True,
                        area_ratio=0.0,
                        noise_filtered=noise_filtered,
                    ),
                    jpeg=None,
                    width=full_w,
                    height=full_h,
                )
            area_ratio = (
                round(
                    ((curr_box[2] - curr_box[0]) * (curr_box[3] - curr_box[1])) / frame_area,
                    4,
                )
                if frame_area > 0
                else 1.0
            )
            diff = DiffCrop(
                crop_box=explicit_crop,
                unchanged=False,
                area_ratio=area_ratio,
                noise_filtered=noise_filtered,
            )
            jpeg_bytes, out_w, out_h = _crop_zoom_encode_rgb(
                curr_rgb,
                curr_bytes,
                crop=explicit_crop,
                zoom=zoom,
                max_edge=max_edge,
                quality=quality,
            )
            return DiffEncodeResult(diff=diff, jpeg=jpeg_bytes, width=out_w, height=out_h)

        noise_area = min(DIFF_NOISE_AREA_PX, frame_area * DIFF_NOISE_MAX_FRAME_SHARE) if frame_area > 0 else 0
        reported = _reported_change_box(changed_rect, full_w, full_h, noise_area) if frame_area > 0 else None
        prev_gray = _load_prev_gray() if prev_bytes is not None and reported is None else None
        if gray_cache is not None:
            gray_cache.put(curr_bytes, curr_gray)

        diff = _analyze_gray(
            prev_gray,
            curr_gray,
            orig_w=full_w,
            orig_h=full_h,
            changed_rect=changed_rect,
            pad=pad,
            min_size=min_size,
            max_area_ratio=max_area_ratio,
            threshold=threshold,
        )
        if diff.unchanged:
            return DiffEncodeResult(diff=diff, jpeg=None, width=full_w, height=full_h)
        encode_crop = diff.crop_box if diff.crop_box is not None else [0, 0, full_w, full_h]
        jpeg_bytes, out_w, out_h = _crop_zoom_encode_rgb(
            curr_rgb,
            curr_bytes,
            crop=encode_crop,
            zoom=zoom,
            max_edge=max_edge,
            quality=quality,
        )
        return DiffEncodeResult(diff=diff, jpeg=jpeg_bytes, width=out_w, height=out_h)
    finally:
        curr_rgb.close()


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
    """Return ``(crop_rect, unchanged)`` of ``analyze_diff_crop``, without its metadata.

    - ``(None, True)`` when nothing but noise changed (caller can skip sending any image);
    - ``([x, y, w, h], False)`` when a localized region changed (<= ``max_area_ratio``);
    - ``(None, False)`` when most of the screen changed or no previous frame exists.
    """
    result = analyze_diff_crop(
        prev_jpeg,
        curr_jpeg,
        changed_rect=changed_rect,
        pad=pad,
        min_size=min_size,
        max_area_ratio=max_area_ratio,
        threshold=threshold,
    )
    return result.crop_box, result.unchanged
