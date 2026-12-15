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


def test_lit_bbox_matches_pillow_across_full_dark_masked_and_threshold_frames():
    from freefall.point.dexter import LIT, lit_bbox

    def reference(img: Image.Image):
        return img.convert("L").point(lambda v: 255 if v > LIT else 0).getbbox()

    # Full bright frame -> hits corner fast path
    full = Image.new("RGB", (120, 80), (100, 120, 140))
    assert lit_bbox(full) == (0, 0, 120, 80) == reference(full)

    # Completely dark / near-threshold frame
    dark = Image.new("RGB", (120, 80), (24, 24, 24))
    assert lit_bbox(dark) == reference(dark) is None

    # Center masked window (corners black)
    masked = Image.new("RGB", (120, 80), (0, 0, 0))
    masked.paste((180, 180, 180), (20, 15, 90, 65))
    assert lit_bbox(masked) == reference(masked) == (20, 15, 90, 65)

    # Edge pixels (top-right and bottom-left lit only)
    diag = Image.new("RGB", (120, 80), (0, 0, 0))
    diag.putpixel((119, 0), (200, 200, 200))
    diag.putpixel((0, 79), (200, 200, 200))
    assert lit_bbox(diag) == reference(diag) == (0, 0, 120, 80)


def test_dexter_cropped_encode_reuses_crop_and_restores_cursor_patch():
    im = Image.new("RGB", (320, 240), (35, 75, 115))
    ptr = DexterPointer("ws://127.0.0.1:8770/ws", draw_cursor=True)
    cap = Rect(40, 30, 160, 120)

    out1 = ptr._encode(im, cap, (100, 80))
    assert ptr._crop_cache is not None
    cached_crop = ptr._crop_cache[2]
    snapshot = cached_crop.tobytes()

    # Moving cursor on same base image reuses cached crop & restores pixels after encoding
    out2 = ptr._encode(im, cap, (120, 90))
    assert ptr._crop_cache[2] is cached_crop
    assert cached_crop.tobytes() == snapshot
    assert out1 != out2
    assert jpeg_size(out1) == (160, 120)
    assert jpeg_size(out2) == (160, 120)


def test_session_act_works_with_zero_api_keys(monkeypatch):
    import asyncio
    from mcp.shared.memory import create_connected_server_and_client_session
    from freefall.capture.capturer import Capturer
    from freefall.config import Config
    from freefall.mcp import Bridge, build
    from freefall.types import DisplayGeometry, Frame

    for var in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENCODE_API_KEY",
        "TYPESAFE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    buf = BytesIO()
    Image.new("RGB", (160, 120), (10, 20, 30)).save(buf, "JPEG", quality=80)
    jpg = buf.getvalue()
    display = DisplayGeometry(1, 0, 0, 160, 120, 1)

    monkeypatch.setattr("freefall.mcp.socket_path", lambda _: "unused-zero-api")
    monkeypatch.setattr(
        "freefall.mcp.load_config",
        lambda: Config(provider="deepseek:deepseek-chat", decider="openrouter:qwen/qwen-2.5-vl-7b-instruct"),
    )
    monkeypatch.setattr("freefall.capture.displays.pick_display", lambda _: display)
    monkeypatch.setattr("freefall.capture.backends.make_backend", lambda *_: None)
    monkeypatch.setattr(
        Capturer,
        "start",
        lambda self: (self.ring.push(Frame(jpg, 160, 120, 0.1, display=display), seq=1), self)[1],
    )

    async def _run():
        bridge = Bridge()
        try:
            async with create_connected_server_and_client_session(build(bridge)) as client:
                obs = await client.call_tool("freefall_observe", {})
                assert obs.content[1].mimeType == "image/jpeg"
                res = await client.call_tool("freefall_act", {"lines": ["click 50 50"]})
                assert not res.isError
                assert "simulated" in res.content[0].text
        finally:
            await bridge.close()

    asyncio.run(_run())


