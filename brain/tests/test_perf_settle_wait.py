"""Perf: settle and wait_ui stop paying for work they can prove is redundant.

* A settle that already has a frame newer than the action and a quiet screen
  returns at once instead of waiting the quiet window again.
* `wait_ui` re-reads OCR only for a frame it has not seen yet; an unchanged
  screen is not re-OCR'd, and the timeout still fires at the same deadline.
* `expect text:` re-checks OCR only when the frame changed.
"""
from __future__ import annotations

import asyncio
import json
import time
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _CommandWs:
    """Client double: acknowledges commands, optionally repainting first."""

    def __init__(
        self, session: Session, *, repaint_after_s: float | None = None, ack_delay_s: float = 0.0
    ):
        self.session = session
        self.repaint_after_s = repaint_after_s
        self.ack_delay_s = ack_delay_s
        self.command_lines: list[str] = []

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        if kind == "computer.commands":
            lines = [c["line"] for c in data.get("cmds", [])]
            self.command_lines.extend(lines)
            if self.repaint_after_s is not None and any(
                not line.startswith("wait_settle") for line in lines
            ):
                await asyncio.sleep(self.repaint_after_s)
                self.session.ring.push(
                    Frame(_jpeg(), 320, 240, self.session.clock.now())
                )
                await asyncio.sleep(self.ack_delay_s)
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.0,
                "data": {"results": [
                    {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                    for c in data.get("cmds", [])
                ]},
            }))


def _online_session(
    repaint_after_s: float | None = None, ack_delay_s: float = 0.0
) -> tuple[Session, _CommandWs]:
    sess = Session(Config(decider="local"))
    ws = _CommandWs(sess, repaint_after_s=repaint_after_s, ack_delay_s=ack_delay_s)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = set()
    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
    return sess, ws


class _NoCapture:
    def stop(self):
        pass


def _local_session() -> Session:
    sess = Session(Config(decider="local"))
    sess.local = True
    sess.mode = "dry-run"
    sess.modes = {"dry-run"}
    sess.capabilities = set()
    sess.capture = _NoCapture()  # no capture backend: the sink runs wait_ui itself
    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
    return sess


def test_settle_returns_at_once_when_the_change_is_already_quiet():
    async def _run():
        # the app repaints 20 ms after the batch lands and acks 250 ms later,
        # so the change is 230 ms old and quiet before the settle starts
        sess, _ = _online_session(repaint_after_s=0.02, ack_delay_s=0.25)
        try:
            payload = await sess.call(
                "act", lines=["wait 10"], return_frame=True, wait_change_ms=800
            )
        finally:
            await sess.close()
        # the quiet window (120 ms) already elapsed before the settle started
        assert payload["timings"]["wait_ms"] < 60.0, payload["timings"]

    asyncio.run(_run())


def test_settle_still_waits_when_no_frame_arrived_after_the_action():
    async def _run():
        sess, _ = _online_session()
        try:
            t0 = time.perf_counter()
            payload = await sess.call(
                "act", lines=["wait 10"], return_frame=True, wait_change_ms=300
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            await sess.close()
        assert payload["timings"]["wait_ms"] >= 100.0, "no change yet: the quiet window runs"
        assert wall_ms >= 100.0

    asyncio.run(_run())


def test_wait_ui_skips_ocr_for_a_frame_it_has_already_read(monkeypatch):
    async def _run():
        import freefall.server.session as session_module

        calls: list[str | None] = []
        original = session_module.Session.ocr_query

        async def counting(self, query=None, rect=None):
            calls.append(query)
            return await original(self, query, rect)

        monkeypatch.setattr(session_module.Session, "ocr_query", counting)
        sess = _local_session()
        try:
            t0 = time.perf_counter()
            results = await sess.call("act", lines=['wait_ui "nie sichtbar" 400'], wait_change_ms=0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            await sess.close()
        assert "timed out" in results[-1], "the wait still fails at its deadline"
        assert len(calls) == 1, calls
        assert wall_ms >= 380.0, "no premature verdict"

    asyncio.run(_run())


def test_wait_ui_reads_each_new_frame_once(monkeypatch):
    async def _run():
        import freefall.server.session as session_module

        calls: list[str | None] = []
        original = session_module.Session.ocr_query

        async def counting(self, query=None, rect=None):
            calls.append(query)
            return await original(self, query, rect)

        monkeypatch.setattr(session_module.Session, "ocr_query", counting)
        sess = _local_session()
        pusher = None
        try:
            async def repaint():
                for _ in range(3):
                    await asyncio.sleep(0.06)
                    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()))

            pusher = asyncio.create_task(repaint())
            results = await sess.call("act", lines=['wait_ui "nie sichtbar" 300'], wait_change_ms=0)
            await pusher
        finally:
            if pusher is not None and not pusher.done():
                pusher.cancel()
            await sess.close()
        assert "timed out" in results[-1]
        assert 1 <= len(calls) <= 4, calls

    asyncio.run(_run())


def test_expect_text_rechecks_ocr_only_for_a_new_frame(monkeypatch):
    async def _run():
        import freefall.server.session as session_module

        calls: list[str | None] = []
        original = session_module.Session.ocr_query

        async def counting(self, query=None, rect=None):
            calls.append(query)
            return await original(self, query, rect)

        monkeypatch.setattr(session_module.Session, "ocr_query", counting)
        sess = _local_session()
        try:
            results = await sess.call(
                "act", lines=['expect text:"nie sichtbar" 300'], wait_change_ms=0
            )
        finally:
            await sess.close()
        assert "timed out" in results[-1]
        assert len(calls) == 1, calls

    asyncio.run(_run())


def test_wait_settle_reports_settled_on_a_quiet_ring():
    async def _run():
        sess, _ = _online_session()
        for _ in range(3):
            sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()))
        try:
            t0 = time.perf_counter()
            settled = await sess.wait_settle(80, 600, require_activity=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            await sess.close()
        # a ring holding several frames must not read as permanent activity
        assert settled is True
        assert elapsed_ms < 400.0, elapsed_ms

    asyncio.run(_run())
