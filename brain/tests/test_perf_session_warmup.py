"""Session startup warmup: primed pointer pools, bounded and failure-safe."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from PIL import Image

from freefall.capture.ring import FrameRing
from freefall.config import Config
from freefall.point.dexter import DexterPointer
from freefall.point.wire import pack
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(w: int = 64, h: int = 48, color=(40, 100, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _WarmServer:
    """Fake dexter-server HTTP front: /v1/health plus /v1/ground."""

    def __init__(self, *, health_status: int = 200, health_delay_s: float = 0.0):
        self.connections = 0
        self.requests: list[tuple[str, str]] = []
        self.health_status = health_status
        self.health_delay_s = health_delay_s
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                endpoint.requests.append(("GET", self.path))
                if endpoint.health_delay_s:
                    time.sleep(endpoint.health_delay_s)
                payload = json.dumps({
                    "resident": "ground",
                    "lanes": ["ground", "dexter"],
                }).encode()
                self.send_response(endpoint.health_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                endpoint.requests.append(("POST", self.path))
                payload = json.dumps({
                    "found": True,
                    "x": 25,
                    "y": 35,
                    "confidence": 0.9,
                    "timings": {"prep_ms": 1.0, "total_ms": 2.0},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        class Server(ThreadingHTTPServer):
            def get_request(self):
                connection, address = super().get_request()
                endpoint.connections += 1
                return connection, address

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()


class _RecordingWs:
    def __init__(self):
        self.events: list[dict] = []

    async def send(self, payload):
        if isinstance(payload, str):
            self.events.append(json.loads(payload))

    def kinds(self) -> list[str]:
        return [event["type"] for event in self.events]


def test_session_warmup_primes_ground_health_and_first_click_opens_no_connection():
    server = _WarmServer()
    try:
        async def run():
            ws = _RecordingWs()
            sess = Session(
                Config(decider="local", pointer="ground", ground_url=server.url), ws=ws
            )
            try:
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                assert "session.created" in ws.kinds()
                assert sess._warmup_task is not None
                await asyncio.wait_for(sess._warmup_task, 3.0)
                assert sess.warmup_errors == []
                assert server.connections == 1
                assert server.requests == [("GET", "/v1/health")]

                pointer = sess.pointer()
                ring = FrameRing()
                ring.push(Frame(_jpeg(), 64, 48, 0.0), seq=1)

                async def dispatch(line):
                    ring.push(Frame(_jpeg(color=(200, 200, 200)), 64, 48, 1.0), seq=2)
                    return True

                before = server.connections
                result = await pointer.point("Click Save", frames=ring, dispatch=dispatch)
                assert result.status == "done" and result.lines == ["click 25 35"]
                assert server.connections == before, "first click opened a new connection"
                assert server.connections == 1
                assert server.requests[-1] == ("POST", "/v1/ground")
            finally:
                await sess.close()

        asyncio.run(run())
    finally:
        server.stop()


def test_session_created_is_emitted_before_a_slow_warmup_finishes():
    server = _WarmServer(health_delay_s=0.25)
    try:
        async def run():
            ws = _RecordingWs()
            sess = Session(
                Config(decider="local", pointer="ground", ground_url=server.url), ws=ws
            )
            try:
                t0 = time.perf_counter()
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                create_ms = (time.perf_counter() - t0) * 1000.0
                assert "session.created" in ws.kinds()
                assert create_ms < 150.0, f"session.create waited {create_ms:.0f} ms for warmup"
                assert sess._warmup_task is not None and not sess._warmup_task.done()
                await asyncio.wait_for(sess._warmup_task, 3.0)
                assert server.connections == 1
                assert ("GET", "/v1/health") in server.requests
            finally:
                await sess.close()

        asyncio.run(run())
    finally:
        server.stop()


def test_failing_warmup_is_logged_and_swallowed(caplog):
    server = _WarmServer(health_status=500)
    try:
        async def run():
            caplog.set_level(logging.WARNING, logger="freefall.server.session")
            ws = _RecordingWs()
            sess = Session(
                Config(decider="local", pointer="ground", ground_url=server.url), ws=ws
            )
            try:
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                assert "session.created" in ws.kinds()
                assert "error" not in ws.kinds()
                await asyncio.wait_for(sess._warmup_task, 3.0)
                assert sess.warmup_errors
                assert any("ground warmup" in item for item in sess.warmup_errors)
                assert "session warmup failed" in caplog.text
                # The session still works after the warmup failed.
                sess.ring.push(Frame(_jpeg(320, 240), 320, 240, sess.clock.now()), seq=1)
                observed = await sess.call("observe")
                assert observed["width"] == 320 and observed["height"] == 240
            finally:
                await sess.close()
            return ws.kinds()

        kinds = asyncio.run(run())
        assert kinds[0] == "session.created"
        assert "error" not in kinds
    finally:
        server.stop()


def test_dexter_warm_handshakes_without_frames_and_closes():
    class FakeWs:
        def __init__(self):
            self.sent: list[dict] = []
            self.closed = False

        async def send(self, payload):
            self.sent.append(payload)

        async def recv(self):
            return pack(
                "server_config",
                protocol_version=106,
                control_hz=30,
                image_schedule={
                    "request_stride": 4,
                    "images_per_request": 1,
                    "image_stride": 1,
                    "image_on_every_capture": True,
                },
                play={
                    "button_threshold": 0.5,
                    "cursor_deadzone": 0.0,
                    "scroll_threshold": 0.5,
                    "scroll_gain": 1.0,
                },
                combine={"name": "play_steps", "numbers": {}},
                model="dexter-1-0.8b",
                allowed_features=[],
            )

        async def close(self):
            self.closed = True

    fake = FakeWs()

    async def connect(_url):
        return fake

    async def run():
        pointer = DexterPointer("ws://127.0.0.1:8770/ws", connect=connect)
        return await pointer.warm(timeout=1.0)

    status = asyncio.run(run())
    assert "dexter-1-0.8b" in status
    assert len(fake.sent) == 1
    import msgpack

    assert msgpack.unpackb(fake.sent[0], raw=False)["type"] == "config"
    assert fake.closed is True


def test_startup_facts_line_is_computed_once_and_sent_on_first_observe(monkeypatch):
    monkeypatch.setattr(
        "freefall.cli.lane_health",
        lambda cfg, caps=(): {"cdp": "degraded", "mic": "ok", "ocr": "ok"},
    )
    server = _WarmServer()
    try:
        async def run():
            ws = _RecordingWs()
            sess = Session(
                Config(decider="local", pointer="ground", ground_url=server.url), ws=ws
            )
            try:
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                assert sess._startup_task is not None
                await asyncio.wait_for(sess._startup_task, 3.0)
                assert sess._startup_line == (
                    "lanes ground=ok dexter=off cdp=degraded mic=ok ocr=ok"
                )
                sess.ring.push(Frame(_jpeg(320, 240), 320, 240, sess.clock.now()), seq=1)
                first = await sess.call("observe", mode="text")
                assert first["startup"] == sess._startup_line
                second = await sess.call("observe", mode="text")
                assert "startup" not in second
            finally:
                await sess.close()

        asyncio.run(run())
    finally:
        server.stop()


def test_startup_facts_report_failed_lane_and_never_block_or_fail_observe(monkeypatch):
    monkeypatch.setattr(
        "freefall.cli.lane_health",
        lambda cfg, caps=(): {"cdp": "down", "mic": "off", "ocr": "degraded"},
    )
    server = _WarmServer(health_status=500)
    try:
        async def run():
            ws = _RecordingWs()
            sess = Session(
                Config(decider="local", pointer="ground", ground_url=server.url), ws=ws
            )
            try:
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                await asyncio.wait_for(sess._startup_task, 3.0)
                assert sess._startup_line is not None
                assert "ground=down" in sess._startup_line
                assert "dexter=off" in sess._startup_line
                assert "cdp=down" in sess._startup_line and "ocr=degraded" in sess._startup_line
                sess.ring.push(Frame(_jpeg(320, 240), 320, 240, sess.clock.now()), seq=1)
                observed = await sess.call("observe", mode="text")
                assert observed["startup"] == sess._startup_line
                assert "error" not in ws.kinds()
            finally:
                await sess.close()

        asyncio.run(run())
    finally:
        server.stop()


def test_lane_health_reuses_doctor_checks(monkeypatch):
    import freefall.cli as cli

    monkeypatch.setattr(
        cli,
        "_cdp_browser_row",
        lambda timeout=0.3: (
            "CDP Browser",
            "ok",
            "Chrome binary found; no live CDP on 127.0.0.1:9222",
        ),
    )
    monkeypatch.setattr(
        cli, "_perm_checks", lambda: [("Microphone", "ok", "voice extra")]
    )
    monkeypatch.setattr(
        cli, "_windows_ocr_row", lambda: ("Windows OCR", "ok", "native")
    )
    monkeypatch.setattr(cli.sys, "platform", "win32")
    caps = {"ocr.query"}
    assert cli.lane_health(Config(decider="local"), caps) == {
        "cdp": "degraded",
        "mic": "ok",
        "ocr": "ok",
    }
    monkeypatch.setattr(
        cli,
        "_cdp_browser_row",
        lambda timeout=0.3: ("CDP Browser", "ok", "live CDP at 127.0.0.1:9222 (Chrome)"),
    )
    assert cli.lane_health(Config(decider="local"), set()) == {
        "cdp": "ok",
        "mic": "ok",
        "ocr": "degraded",
    }
