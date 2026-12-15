"""Tests for fast JPEG SOF dimension parser parity and error handling."""
from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from freefall._jpeg import jpeg_size, parse_jpeg_dimensions


@pytest.mark.parametrize("size,progressive", [((128, 96), False), ((640, 360), True), ((1280, 720), False)])
def test_jpeg_size_matches_pil(size, progressive):
    buf = BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, "JPEG", progressive=progressive, quality=70)
    data = buf.getvalue()
    assert parse_jpeg_dimensions(data) == size
    assert jpeg_size(data) == size


def test_jpeg_size_rejects_invalid_bytes():
    for bad in (b"", b"bad", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xc0\x00\x02"):
        with pytest.raises(ValueError):
            jpeg_size(bad)
