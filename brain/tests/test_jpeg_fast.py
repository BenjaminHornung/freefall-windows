"""Tests for fast JPEG SOF parser, Dexter frame/encode caches, ChangeGate, and stale() fast-path."""
from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall._jpeg import jpeg_size, parse_jpeg_dimensions
from freefall.capture.gate import ChangeGate, downscale, thumbnail
from freefall.commands import parse_line
from freefall.point.dexter import DexterPointer
from freefall.point.wire import Rect
from freefall.server.dispatch import stale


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


def test_dexter_source_cache_guard_and_encode_restores_pixels():
    im = Image.new("RGB", (320, 240), (40, 80, 120))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=85)
    raw = buf.getvalue()

    guard_calls = 0

    def guard(_jpeg: bytes) -> None:
        nonlocal guard_calls
        guard_calls += 1

    ptr = DexterPointer("ws://127.0.0.1:8770/ws", guard=guard, draw_cursor=True)
    frame = SimpleNamespace(jpeg=raw)
    decoded1 = ptr._source(frame)
    decoded2 = ptr._source(SimpleNamespace(jpeg=bytes(raw)))  # identical content, new bytes obj
    assert guard_calls == 2
    assert decoded1 is decoded2
    assert decoded1.mode == "RGB"

    before_bytes = decoded1.tobytes()
    cap = Rect(0, 0, 320, 240)
    encoded_onscreen = ptr._encode(decoded1, cap, (100, 100))
    # Original image pixels must be restored identically after cursor patch restore
    assert decoded1.tobytes() == before_bytes
    assert jpeg_size(encoded_onscreen) == (320, 240)

    # Cursor drawn onto output JPEG should differ from no-cursor encoding
    encoded_offscreen = ptr._encode(decoded1, cap, (-100, -100))
    assert encoded_onscreen != encoded_offscreen
    assert decoded1.tobytes() == before_bytes


def test_change_gate_and_downscale_detect_edits():
    a = Image.new("RGB", (640, 360), (20, 20, 20))
    b = Image.new("RGB", (640, 360), (20, 20, 20))
    b.paste((240, 240, 240), (100, 100, 300, 260))

    assert downscale(a, 320).size == (320, 180)
    assert thumbnail(a).mode == "L"

    gate = ChangeGate(threshold=1.5, heartbeat_s=2.0)
    assert gate.check(a, 0.0)[:2] == (True, True)
    assert gate.check(a, 0.5)[:2] == (False, False)
    assert gate.check(b, 0.6)[:2] == (True, True)


def test_stale_skips_jpeg_decode_when_changed_rect_is_disjoint():
    cmd = parse_line("click 200 150")

    def make_jpg(color):
        b = BytesIO()
        Image.new("RGB", (400, 300), color).save(b, "JPEG", quality=85)
        return b.getvalue()

    frame = SimpleNamespace(
        width=400,
        height=300,
        t=0.0,
        seq=10,
        jpeg=b"not-decoded-when-disjoint-1",
        meta={"display": 1},
    )
    latest_disjoint = SimpleNamespace(
        width=400,
        height=300,
        t=3.0,
        seq=11,
        jpeg=b"not-decoded-when-disjoint-2",
        meta={"display": 1, "changed_rect": [0, 0, 50, 50]},
    )
    assert stale(cmd, frame, latest_disjoint, 3.0) is False

    # Overlapping changed_rect or skipped seq falls back to real JPEG pixel comparison
    f_real = SimpleNamespace(
        width=400, height=300, t=0.0, seq=10, jpeg=make_jpg((10, 10, 10)), meta={"display": 1}
    )
    l_overlap = SimpleNamespace(
        width=400,
        height=300,
        t=3.0,
        seq=11,
        jpeg=make_jpg((240, 240, 240)),
        meta={"display": 1, "changed_rect": [190, 140, 30, 30]},
    )
    assert stale(cmd, f_real, l_overlap, 3.0) is True

    l_skipped = SimpleNamespace(
        width=400,
        height=300,
        t=3.0,
        seq=12,
        jpeg=make_jpg((240, 240, 240)),
        meta={"display": 1, "changed_rect": [0, 0, 50, 50]},
    )
    assert stale(cmd, f_real, l_skipped, 3.0) is True

