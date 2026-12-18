"""Speed: observe text/auto fans out UIA/OCR/window and skips OCR on rich UIA."""
from __future__ import annotations

import asyncio
import time
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.server.session import LAZY_OCR_MIN_UIA_ELEMENTS, Session
from freefall.types import Frame


def _jpeg(w: int = 1280, h: int = 800) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _elements(count: int) -> list[dict]:
    return [
        {
            "id": f"e{i}",
            "role": "Button",
            "title": f"Action {i}",
            "x": 10 + (i % 8) * 40,
            "y": 12 * i,
            "w": 60,
            "h": 24,
        }
        for i in range(1, count + 1)
    ]


def _ocr_lines(count: int = 5) -> list[dict]:
    return [
        {
            "text": f"Zeile {i}",
            "x": 10,
            "y": 10 + 14 * i,
            "w": 120,
            "h": 12,
        }
        for i in range(1, count + 1)
    ]


def _windows() -> list[dict]:
    return [
        {
            "id": 1,
            "title": "Notepad",
            "exe": "notepad.exe",
            "rect": [0, 0, 1280, 800],
            "focused": True,
        }
    ]


def _session() -> Session:
    sess = Session(Config(decider="local"))
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.ring.push(Frame(_jpeg(), 1280, 800, 1.0), seq=1)
    return sess


def test_observe_text_parallelizes_uia_ocr_and_windows():
    async def _run():
        sess = _session()
        calls: list[str] = []

        async def ax_query(fresh=False):
            calls.append("ax")
            await asyncio.sleep(0.060)
            return _elements(20)

        async def ocr_query(query=None, rect=None):
            calls.append("ocr")
            await asyncio.sleep(0.060)
            return {"lines": _ocr_lines(), "frame": None, "elapsed_ms": 60.0}

        async def window_list():
            calls.append("window")
            await asyncio.sleep(0.060)
            return _windows()

        sess.ax_query = ax_query
        sess.ocr_query = ocr_query
        sess.window_list = window_list
        try:
            started = time.perf_counter()
            payload = await sess.call("observe", mode="text", detail="normal")
            wall_ms = (time.perf_counter() - started) * 1000.0
        finally:
            await sess.close()
        return payload, wall_ms, set(calls)

    payload, wall_ms, calls = asyncio.run(_run())
    timings = payload["timings"]
    assert calls == {"ax", "ocr", "window"}
    assert timings["uia_ms"] >= 55
    assert timings["ocr_ms"] >= 55
    assert timings["window_ms"] >= 55
    # Sequential would take >= 180 ms (three 60 ms calls); parallel is ~60 ms.
    assert timings["total_ms"] < 115, timings
    assert wall_ms < 115, wall_ms
    assert len(payload["ocr"]) == 5
    assert len(payload["windows"]) == 1


def test_observe_brief_auto_lazy_ocr_skips_rich_uia():
    async def _run():
        sess = _session()
        ocr_calls = 0

        async def ax_query(fresh=False):
            return _elements(LAZY_OCR_MIN_UIA_ELEMENTS + 2)

        async def ocr_query(query=None, rect=None):
            nonlocal ocr_calls
            ocr_calls += 1
            return {"lines": _ocr_lines(), "frame": None, "elapsed_ms": 1.0}

        async def window_list():
            return _windows()

        sess.ax_query = ax_query
        sess.ocr_query = ocr_query
        sess.window_list = window_list
        try:
            payload = await sess.call("observe", mode="auto", detail="brief")
        finally:
            await sess.close()
        return payload, ocr_calls

    payload, ocr_calls = asyncio.run(_run())
    assert ocr_calls == 0
    assert payload["timings"]["ocr_ms"] == 0.0
    assert payload["timings"]["ocr_skipped"] == "rich_uia"
    assert "ocr" not in payload


def test_observe_brief_auto_lazy_ocr_falls_back_on_sparse_uia():
    async def _run():
        sess = _session()
        ocr_calls = 0

        async def ax_query(fresh=False):
            return _elements(3)

        async def ocr_query(query=None, rect=None):
            nonlocal ocr_calls
            ocr_calls += 1
            return {"lines": _ocr_lines(2), "frame": None, "elapsed_ms": 1.0}

        async def window_list():
            return _windows()

        sess.ax_query = ax_query
        sess.ocr_query = ocr_query
        sess.window_list = window_list
        try:
            payload = await sess.call("observe", mode="auto", detail="brief")
        finally:
            await sess.close()
        return payload, ocr_calls

    payload, ocr_calls = asyncio.run(_run())
    assert ocr_calls == 1
    assert "ocr_skipped" not in payload["timings"]
    assert len(payload["ocr"]) == 2


def test_observe_brief_include_ocr_still_runs_ocr_on_rich_uia():
    async def _run():
        sess = _session()
        ocr_calls = 0

        async def ax_query(fresh=False):
            return _elements(LAZY_OCR_MIN_UIA_ELEMENTS + 2)

        async def ocr_query(query=None, rect=None):
            nonlocal ocr_calls
            ocr_calls += 1
            return {"lines": _ocr_lines(3), "frame": None, "elapsed_ms": 1.0}

        async def window_list():
            return _windows()

        sess.ax_query = ax_query
        sess.ocr_query = ocr_query
        sess.window_list = window_list
        try:
            payload = await sess.call(
                "observe", mode="auto", detail="brief", include_ocr=True
            )
        finally:
            await sess.close()
        return payload, ocr_calls

    payload, ocr_calls = asyncio.run(_run())
    assert ocr_calls == 1
    assert "ocr_skipped" not in payload["timings"]
    assert len(payload["ocr"]) == 3
