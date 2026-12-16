"""The ground lane must keep one HTTP connection per pointer and must verify a
click without decoding frames on the event loop."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import httpx
import pytest
from PIL import Image

from freefall.capture.ring import FrameRing
from freefall.point import grounder
from freefall.point.grounder import (
    GroundPointResult,
    GroundPointer,
    local_click_region_changed,
)
from freefall.point.router import DualLanePointer
from freefall.types import Frame


class _GroundServer:
    """Minimal keep-alive /v1/ground server that counts accepted connections."""

    def __init__(self):
        self.connections = 0
        self.bodies: list[dict] = []
        self.base_url = ""
        self._httpd = None
        self._thread = None

    def start(self):
        endpoint = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                endpoint.bodies.append(json.loads(self.rfile.read(length)))
                payload = json.dumps(
                    {"found": True, "x": 25, "y": 35, "confidence": 0.9}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        class _Server(ThreadingHTTPServer):
            def get_request(self):
                connection, address = super().get_request()
                endpoint.connections += 1
                return connection, address

        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


def _jpeg(width: int, height: int, color, box=None, spot=None) -> bytes:
    image = Image.new("RGB", (width, height), color)
    if box is not None and spot is not None:
        image.paste(spot, box)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _ring(jpeg: bytes, width: int, height: int) -> FrameRing:
    ring = FrameRing()
    ring.push(Frame(jpeg=jpeg, width=width, height=height, t=time.time()))
    return ring


def test_ground_pointer_keeps_one_connection_for_repeated_clicks():
    server = _GroundServer().start()
    try:
        async def run():
            # Keep the connection-reuse assertion independent of the ground cache.
            pointer = GroundPointer(server.base_url, cache_enabled=False)
            lines: list[str] = []

            async def dispatch(line: str) -> bool:
                lines.append(line)
                return True

            results = []
            try:
                for _ in range(5):
                    results.append(
                        await pointer.point(
                            "Click Save",
                            frames=_ring(_jpeg(320, 240, (60, 60, 60)), 320, 240),
                            dispatch=dispatch,
                        )
                    )
            finally:
                await pointer.close()
            return results, lines

        results, lines = asyncio.run(run())
        assert [result.status for result in results] == ["done"] * 5
        assert len(server.bodies) == 5
        assert server.connections == 1
        assert lines == ["click 25 35"] * 5
    finally:
        server.stop()


def test_ground_pointer_health_shares_the_connection_and_close_releases_it():
    server = _GroundServer().start()
    try:
        async def run():
            pointer = GroundPointer(server.base_url)
            try:
                first = await pointer._post_json({"instruction": "Click Save"})
                second = await pointer._post_json({"instruction": "Click Save"})
                assert first.status_code == second.status_code == 200
            finally:
                await pointer.close()

        asyncio.run(run())
        assert server.connections == 1
    finally:
        server.stop()


def test_injected_client_is_still_used_verbatim():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"found": True, "x": 1, "y": 2, "confidence": 1.0})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pointer = GroundPointer("http://127.0.0.1:8771", client=client)

        async def dispatch(_line):
            return True

        try:
            result = await pointer.point(
                "Click Go", frames=_ring(_jpeg(64, 48, (10, 10, 10)), 64, 48), dispatch=dispatch
            )
        finally:
            await pointer.close()
        assert pointer._client is None
        return result

    result = asyncio.run(run())
    assert result.status == "done"
    assert seen == ["http://127.0.0.1:8771/v1/ground"]


def test_threaded_verification_matches_the_synchronous_result():
    before = _jpeg(320, 240, (40, 60, 90), (140, 100, 180, 140), (250, 250, 250))
    unchanged = _jpeg(320, 240, (40, 60, 90), (140, 100, 180, 140), (250, 250, 250))
    changed = _jpeg(320, 240, (200, 30, 30), (140, 100, 180, 140), (10, 10, 10))
    unreadable = _jpeg(160, 120, (40, 60, 90))

    async def run():
        return [
            await grounder.local_click_region_mad_async(before, other, 160, 120)
            for other in (unchanged, changed, unreadable)
        ]

    mad_values = asyncio.run(run())
    assert mad_values[0] == 0.0
    assert mad_values[1] is not None and mad_values[1] > 3.5
    assert mad_values[2] is None
    assert mad_values == [
        grounder.local_click_region_mad(before, other, 160, 120)
        for other in (unchanged, changed, unreadable)
    ]

    async def changed_flags():
        return [
            await grounder.local_click_region_changed_async(before, other, 160, 120)
            for other in (changed, unchanged, unreadable)
        ]

    assert asyncio.run(changed_flags()) == [True, False, False]


def test_threaded_verification_survives_a_change_just_over_the_threshold():
    before = _jpeg(120, 90, (50, 50, 50))
    after = _jpeg(120, 90, (58, 58, 58))
    expected = local_click_region_changed(before, after, 60, 45)

    async def run():
        return await grounder.local_click_region_changed_async(before, after, 60, 45)

    assert asyncio.run(run()) is expected


def test_click_verification_decodes_off_the_event_loop_thread(monkeypatch):
    threads: list[threading.Thread] = []
    real_decode = grounder._decode_rgb

    def recording_decode(jpeg: bytes):
        threads.append(threading.current_thread())
        return real_decode(jpeg)

    monkeypatch.setattr(grounder, "_decode_rgb", recording_decode)
    before = _jpeg(320, 240, (40, 60, 90), (140, 100, 180, 140), (250, 250, 250))
    after = _jpeg(320, 240, (40, 60, 90), (140, 100, 180, 140), (20, 20, 20))

    async def run():
        ring = FrameRing()
        ring.push(Frame(jpeg=before, width=320, height=240, t=time.time()))

        class _Ground:
            name = "ground"

            async def point(
                self,
                instruction,
                *,
                frames,
                dispatch,
                should_stop=False,
                stop_after_press=False,
            ):
                frames.push(Frame(jpeg=after, width=320, height=240, t=time.time() + 0.1))
                return GroundPointResult(
                    "done",
                    steps=1,
                    step_ms=[1.0],
                    lines=["click 160 120"],
                    lane="ground",
                    x=160,
                    y=120,
                )

        pointer = DualLanePointer(_Ground(), None, verify_change=True, verify_timeout_s=0.2)

        async def dispatch(_line):
            return True

        return await pointer.point("Click Go", frames=ring, dispatch=dispatch)

    result = asyncio.run(run())
    assert result.status == "done"
    assert threads, "the local click diff should have decoded both frames"
    assert all(thread is not threading.main_thread() for thread in threads)


def test_threaded_verification_keeps_the_loop_iterating():
    before = _jpeg(1280, 800, (40, 60, 90), (560, 340, 720, 460), (250, 250, 250))
    after = _jpeg(1280, 800, (40, 60, 90), (560, 340, 720, 460), (20, 20, 20))

    async def worst_loop_gap(work) -> tuple[object, float]:
        """Longest gap between loop iterations while ``work`` is awaited."""
        gap = 0.0
        stop = asyncio.Event()

        async def ticker():
            nonlocal gap
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0)
                now = time.perf_counter()
                gap = max(gap, (now - last) * 1000)
                last = now

        task = asyncio.create_task(ticker())
        await asyncio.sleep(0.005)
        result = await work
        stop.set()
        await task
        return result, gap

    async def inline():
        return local_click_region_changed(before, after, 640, 400)

    async def run():
        # Same machine, same run: the inline helper blocks the loop for the
        # whole decode, the threaded one must not.
        inline_result, inline_gap = await worst_loop_gap(inline())
        threaded_result, threaded_gap = await worst_loop_gap(
            grounder.local_click_region_changed_async(before, after, 640, 400)
        )
        return inline_result, inline_gap, threaded_result, threaded_gap

    inline_result, inline_gap, threaded_result, threaded_gap = asyncio.run(run())
    assert inline_result is True and threaded_result is True
    if inline_gap < 3.0:
        pytest.skip(f"frame diff too fast to time on this machine ({inline_gap:.1f} ms)")
    assert threaded_gap < inline_gap
