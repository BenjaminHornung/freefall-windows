"""High-value offline tests for W5-4 diff/image decode-once and off-loop observe."""
from __future__ import annotations

import asyncio
import threading
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from freefall.capture.annotate import (
    GrayCache,
    analyze_diff_crop,
    crop_zoom_jpeg,
    diff_and_encode,
)
from freefall.config import Config
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame

FRAME_SIZE = (1366, 854)
_CARET = ((1300, 800, 1301, 819), "black")
_MENU_BOX = (1180, 640, 1339, 839)


def _screen(
    *shapes: tuple[tuple[int, int, int, int], str],
    base_rgb: tuple[int, int, int] = (245, 245, 245),
    quality: int = 80,
) -> bytes:
    image = Image.new("RGB", FRAME_SIZE, base_rgb)
    draw = ImageDraw.Draw(image)
    for box, color in shapes:
        draw.rectangle(box, fill=color)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _rich_screen(seed_offset: int, change_box: tuple[int, int, int, int] | None = None) -> bytes:
    """Create a realistic 1366x854 desktop-like JPEG with varied blocks for timing checks."""
    image = Image.new("RGB", FRAME_SIZE, (240, 242, 245))
    draw = ImageDraw.Draw(image)
    for row in range(0, FRAME_SIZE[1], 32):
        tint = (220 + (row // 32) % 25, 224 + (row // 64) % 20, 232)
        draw.rectangle((0, row, FRAME_SIZE[0], row + 18), fill=tint)
    for col in range(20, FRAME_SIZE[0] - 80, 110):
        color = ((col * 3 + seed_offset) % 180 + 40, (col * 5) % 180 + 40, (col * 7) % 180 + 40)
        draw.rectangle((col, 40, col + 70, 140), fill=color, outline=(60, 60, 60))
    if change_box is not None:
        draw.rectangle(change_box, fill=(210, 80, 30))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _decoded_size(jpeg: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
        im.load()
        return im.size


@pytest.mark.parametrize(
    ("name", "prev_shapes", "curr_shapes", "changed_rect"),
    [
        ("caret", [], [((403, 207, 403, 224), "black")], None),
        ("heading-caret", [], [((412, 400, 414, 499), "black")], None),
        (
            "checkbox-column",
            [],
            [((401, y, 412, y + 11), "blue") for y in range(300, 500, 40)],
            None,
        ),
        (
            "full-screen",
            [],
            [((0, 0, FRAME_SIZE[0] - 1, FRAME_SIZE[1] - 1), "#336699")],
            None,
        ),
        (
            "distant-caret-dialog",
            [],
            [((100, 100, 299, 249), "orange"), _CARET],
            None,
        ),
        (
            "caret-changed-rect",
            [],
            [(_MENU_BOX, "orange")],
            [200, 200, 2, 18],
        ),
        (
            "significant-changed-rect",
            [],
            [(_MENU_BOX, "orange")],
            [100, 120, 200, 140],
        ),
    ],
)
def test_diff_and_encode_exact_parity_with_legacy(
    name: str, prev_shapes, curr_shapes, changed_rect
):
    prev = _screen(*prev_shapes)
    curr = _screen(*curr_shapes)

    expected = analyze_diff_crop(prev, curr, changed_rect=changed_rect)
    result = diff_and_encode(prev, curr, changed_rect=changed_rect, max_edge=960, quality=68)

    assert result.diff == expected, name
    assert result.diff.token_savings_ratio == expected.token_savings_ratio
    if expected.unchanged:
        assert result.jpeg is None
    else:
        assert result.jpeg is not None
        assert _decoded_size(result.jpeg) == (result.width, result.height)


def test_diff_and_encode_identical_and_explicit_crop_parity():
    same = _screen(((100, 100, 220, 200), "blue"))
    res_same = diff_and_encode(same, same, max_edge=960, quality=68)
    assert res_same.diff.unchanged is True
    assert res_same.diff.crop_box is None
    assert res_same.diff.area_ratio == 0.0
    assert res_same.jpeg is None

    # Change is outside the explicit crop -> unchanged=True, no JPEG emitted.
    base = _screen(((100, 100, 200, 200), "blue"))
    outside_change = _screen(((100, 100, 200, 200), "blue"), ((900, 500, 1100, 650), "red"))
    res_crop_same = diff_and_encode(
        base, outside_change, crop=[80, 80, 200, 180], max_edge=960, quality=68
    )
    assert res_crop_same.diff.unchanged is True
    assert res_crop_same.diff.crop_box is None
    assert res_crop_same.jpeg is None

    # Change is inside the explicit crop -> unchanged=False, returns that crop.
    inside_change = _screen(((100, 100, 200, 200), "orange"))
    crop = [80, 80, 200, 180]
    res_crop_changed = diff_and_encode(
        base, inside_change, crop=crop, max_edge=960, quality=68
    )
    assert res_crop_changed.diff.unchanged is False
    assert res_crop_changed.diff.crop_box == crop
    assert res_crop_changed.jpeg is not None
    assert _decoded_size(res_crop_changed.jpeg) == (res_crop_changed.width, res_crop_changed.height) == (200, 180)


def test_diff_and_encode_decode_counts_and_gray_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
):
    frame1 = _screen(((50, 50, 150, 150), "blue"))
    frame2 = _screen(((250, 50, 350, 150), "green"))
    frame3 = _screen(((450, 50, 550, 150), "red"))
    frame4 = _screen(((650, 50, 750, 150), "orange"))

    real_open = Image.open
    decode_calls = 0

    def spy_open(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", spy_open)
    cache = GrayCache(maxsize=2)

    # Cold first call decodes prev + curr (2 decodes).
    diff_and_encode(frame1, frame2, max_edge=960, quality=68, gray_cache=cache)
    assert decode_calls == 2

    # Warm second call reuses frame2 from GrayCache -> strictly 1 decode.
    decode_calls = 0
    diff_and_encode(frame2, frame3, max_edge=960, quality=68, gray_cache=cache)
    assert decode_calls == 1

    # Warm explicit-crop call reuses frame3 and crops in memory -> strictly 1 decode.
    decode_calls = 0
    diff_and_encode(
        frame3,
        frame4,
        crop=[400, 20, 400, 200],
        max_edge=960,
        quality=68,
        gray_cache=cache,
    )
    assert decode_calls == 1

    # Identity safety: distinct bytes object with identical length/content must NOT hit.
    frame4_clone = bytes(bytearray(frame4))
    assert frame4_clone is not frame4
    assert len(frame4_clone) == len(frame4)
    assert cache.get(frame4) is not None
    assert cache.get(frame4_clone) is None

    # Eviction safety: maxsize=2 drops oldest entry (frame3) once frame1 is inserted.
    cache.put(frame1, Image.new("L", (4, 4), 0))
    assert cache.get(frame3) is None
    assert cache.get(frame4) is not None
    assert cache.get(frame1) is not None


class _OfflineSession(Session):
    def __init__(self, frame: Frame) -> None:
        super().__init__(Config(decider="local", log_sessions=False))
        self.mode = "drive"
        self.modes = {"dry-run", "drive"}
        self.consent = True
        self.local = False
        self.capabilities = {"ax.query"}
        self.ring.push(frame, seq=1)

    def brain(self, **_kwargs):
        async def raw(lines):
            return [f"{line} (ok)" for line in lines]

        return SimpleNamespace(raw=raw)

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        return [{"id": "e1", "role": "Button", "title": "OK", "x": 10, "y": 10, "w": 60, "h": 24}]

    async def ocr_query(self):
        return {"lines": []}

    async def window_list(self):
        return [{"id": 1, "title": "App", "exe": "app.exe", "focused": True}]


def test_observe_diff_and_image_do_not_block_event_loop(monkeypatch: pytest.MonkeyPatch):
    async def _run():
        f1 = _screen(((100, 100, 220, 200), "blue"))
        f2 = _screen(((300, 100, 460, 240), "orange"))
        sess = _OfflineSession(Frame(f2, *FRAME_SIZE, 1.0))
        loop_thread_id = threading.get_ident()
        real_diff = session_mod.diff_and_encode
        real_render = session_mod._render_observe_image
        diff_threads: list[int] = []
        render_threads: list[int] = []

        def slow_diff(*args, **kwargs):
            diff_threads.append(threading.get_ident())
            time.sleep(0.08)
            return real_diff(*args, **kwargs)

        def slow_render(*args, **kwargs):
            render_threads.append(threading.get_ident())
            time.sleep(0.08)
            return real_render(*args, **kwargs)

        monkeypatch.setattr(session_mod, "diff_and_encode", slow_diff)
        monkeypatch.setattr(session_mod, "_render_observe_image", slow_render)

        async def _measure_ticks(coro) -> int:
            done = asyncio.Event()
            ticks = 0

            async def ticker():
                nonlocal ticks
                while not done.is_set():
                    await asyncio.sleep(0.005)
                    ticks += 1

            task = asyncio.create_task(ticker())
            try:
                await coro
            finally:
                done.set()
                await task
            return ticks

        try:
            diff_ticks = await _measure_ticks(
                sess._call("observe", mode="diff", diff_baseline=f1)
            )
            assert diff_threads and all(tid != loop_thread_id for tid in diff_threads)
            assert diff_ticks >= 4, f"event loop starved during diff observe (ticks={diff_ticks})"

            image_ticks = await _measure_ticks(
                sess._call("observe", mode="image", annotate_ui=True)
            )
            assert render_threads and all(tid != loop_thread_id for tid in render_threads)
            assert image_ticks >= 4, f"event loop starved during image observe (ticks={image_ticks})"
        finally:
            await sess.close()

    asyncio.run(_run())


def test_diff_and_encode_warm_is_significantly_faster_than_legacy():
    frames = [
        _rich_screen(0, change_box=(200, 200, 380, 340)),
        _rich_screen(0, change_box=(600, 300, 780, 440)),
        _rich_screen(0, change_box=(900, 220, 1080, 360)),
        _rich_screen(0, change_box=(350, 500, 530, 640)),
    ]
    cache = GrayCache(maxsize=2)
    # Seed cache with frames[0] -> frames[1] so the measurement loop is strictly warm.
    diff_and_encode(frames[0], frames[1], max_edge=960, quality=68, gray_cache=cache)

    legacy_times: list[float] = []
    fast_times: list[float] = []
    pairs = [(frames[i % len(frames)], frames[(i + 1) % len(frames)]) for i in range(1, 21)]
    for prev, curr in pairs:
        t0 = time.perf_counter()
        expected = analyze_diff_crop(prev, curr)
        if not expected.unchanged:
            encode_crop = expected.crop_box if expected.crop_box is not None else [0, 0, *FRAME_SIZE]
            crop_zoom_jpeg(curr, crop=encode_crop, max_edge=960, quality=68)
        legacy_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        diff_and_encode(prev, curr, max_edge=960, quality=68, gray_cache=cache)
        fast_times.append(time.perf_counter() - t1)

    legacy_times.sort()
    fast_times.sort()
    legacy_med = legacy_times[len(legacy_times) // 2]
    fast_med = fast_times[len(fast_times) // 2]
    ratio = fast_med / legacy_med
    assert ratio <= 0.65, (
        f"warm diff_and_encode too slow: fast={fast_med * 1000:.2f}ms "
        f"legacy={legacy_med * 1000:.2f}ms ratio={ratio:.2f}"
    )
