"""Fast JPEG header dimension reader without decoding pixels."""
from __future__ import annotations

from io import BytesIO
import struct

from PIL import Image

# Start Of Frame markers carrying image dimensions (exclude DHT 0xC4, JPG 0xC8, DAC 0xCC).
_SOF_MARKERS = frozenset(
    {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }
)
_STANDALONE_MARKERS = frozenset({0x00, 0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9})


def parse_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) by scanning JPEG SOF markers, or None if not found."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i = 2
    while i + 1 < n:
        if data[i] != 0xFF:
            return None
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in _STANDALONE_MARKERS:
            if marker == 0xD9:  # EOI
                break
            continue
        if marker == 0xDA:  # SOS: entropy-coded scan follows, no more SOF markers
            break
        if i + 2 > n:
            return None
        seg_len = struct.unpack_from(">H", data, i)[0]
        if seg_len < 2 or i + seg_len > n:
            return None
        if marker in _SOF_MARKERS:
            if seg_len < 7 or i + 7 > n:
                return None
            height, width = struct.unpack_from(">HH", data, i + 3)
            if width <= 0 or height <= 0:
                return None
            return width, height
        i += seg_len
    return None


def jpeg_size(data: bytes) -> tuple[int, int]:
    """Read (width, height) quickly from JPEG headers, validating via PIL fallback if needed."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("a frame is no JPEG")
    dims = parse_jpeg_dimensions(data)
    if dims is not None:
        return dims
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as im:
            return im.size
    except Image.DecompressionBombError as exc:
        raise ValueError("frame too large") from exc
    except OSError as exc:
        raise ValueError("a frame is no JPEG") from exc
