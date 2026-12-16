"""Settle overlaps post-click work: UIA/OCR/window reads for the changed frame.

The prefetch is keyed by ring frame sequence; it may only be used while the
current frame still has the same sequence, and it must not change what the
model sees.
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


def _jpeg(color=(40, 100, 160), w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _PrefetchWs:
    """Client double with delayed UIA/OCR/window answers and a repaint on click."""

    def __init__(
        self,
        session: Session,
        *,
        ax_delay: float = 0.0,
        ocr_delay: float = 0.0,
        window_delay: float = 0.0,
        repaint_delay: float = 0.02,
    ):
        self.session = session
        self.ax_delay = ax_delay
        self.ocr_delay = ocr_delay
        self.window_delay = window_delay
        self.repaint_delay = repaint_delay
        self.counts = {"ax": 0, "ocr": 0, "window": 0, "commands": 0}
        self.elements = [
            {
                "id": "e1",
                "role": "Button",
                "title": "Apply",
                "x": 10,
                "y": 20,
                "w": 60,
                "h": 24,
                "patterns": ["invoke"],
            }
        ]
        self.ocr_lines = [{"text": "Apply", "x": 12, "y": 22, "w": 45, "h": 18}]
        self.windows = [{"id": 1, "title": "Notepad", "exe": "notepad.exe", "rect": [0, 0, 320, 240]}]
        self.ocr_seen = asyncio.Event()
        self.ax_seen = asyncio.Event()
        self.window_seen = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()

    def _schedule(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _deliver(self, delay: float, coro) -> None:
        try:
            if delay:
                await asyncio.sleep(delay)
            await coro()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _reply_ax(self, data: dict, delay: float) -> None:
        await self._deliver(delay, lambda: self.session.receive(json.dumps({
            "type": "ax.result",
            "id": "r_ax",
            "session": self.session.id,
            "ts": 1.0,
            "data": {
                "query_id": data["query_id"],
                "windows": [[0, 0, 320, 240]],
                "frame": [320, 240],
                "elements": list(self.elements),
            },
        })))

    async def _reply_ocr(self, data: dict, delay: float) -> None:
        await self._deliver(delay, lambda: self.session.receive(json.dumps({
            "type": "ocr.result",
            "id": "r_ocr",
            "session": self.session.id,
            "ts": 1.0,
            "data": {
                "query_id": data["query_id"],
                "frame": [320, 240],
                "lines": list(self.ocr_lines),
                "elapsed_ms": 1.0,
            },
        })))

    async def _reply_window(self, data: dict, delay: float) -> None:
        await self._deliver(delay, lambda: self.session.receive(json.dumps({
            "type": "window.op.result",
            "id": "r_win",
            "session": self.session.id,
            "ts": 1.0,
            "data": {
                "req_id": data["req_id"],
                "ok": True,
                "error": "",
                "data": {"windows": list(self.windows)},
            },
        })))

    async def _ack(self, data: dict, *, repaint: bool) -> None:
        try:
            if repaint:
                await asyncio.sleep(self.repaint_delay)
                frame = self.session.ring.newest()
                width, height = (frame.width, frame.height) if frame else (320, 240)
                self.session.ring.push(
                    Frame(
                        _jpeg((90, 90, 90), width, height),
                        width,
                        height,
                        self.session.clock.now(),
                        changed=True,
                    )
                )
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "results": [
                        {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                        for c in data.get("cmds", [])
                    ]
                },
            }))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        if kind == "ax.query":
            self.counts["ax"] += 1
            self.ax_seen.set()
            self._schedule(self._reply_ax(data, self.ax_delay))
        elif kind == "ocr.query":
            self.counts["ocr"] += 1
            self.ocr_seen.set()
            self._schedule(self._reply_ocr(data, self.ocr_delay))
        elif kind == "window.op":
            self.counts["window"] += 1
            self.window_seen.set()
            self._schedule(self._reply_window(data, self.window_delay))
        elif kind == "computer.commands":
            self.counts["commands"] += 1
            lines = [c["line"] for c in data.get("cmds", [])]
            repaint = any(not line.startswith("wait_settle") for line in lines)
            self._schedule(self._ack(data, repaint=repaint))

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()


def _make_session(ws_cls=_PrefetchWs, **ws_kwargs):
    sess = Session(Config(decider="local"))
    ws = ws_cls(sess, **ws_kwargs)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ocr.query", "window.op"}
    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
    return sess, ws


def test_prefetch_runs_during_settle_and_verify_plus_observe_reuse_it():
    async def run():
        sess, ws = _make_session(
            ax_delay=0.02, ocr_delay=0.05, window_delay=0.01
        )
        try:
            act_task = asyncio.create_task(
                sess.call(
                    "act",
                    lines=["wait 10"],
                    verify_inline=True,
                    wait_change_ms=500,
                )
            )
            await asyncio.wait_for(ws.ocr_seen.wait(), 1.0)
            assert not act_task.done(), "settle must still be running while OCR prefetches"
            payload = await asyncio.wait_for(act_task, 2.0)
            assert payload["verify"]["changed"] is False  # same UIA snapshot before/after
            assert payload["timings"]["verify_ms"] < 15.0, payload["timings"]
            assert ws.counts == {"ax": 2, "ocr": 1, "window": 2, "commands": 2}

            # The following text observe on the same frame reuses the prefetch.
            obs = await sess.call("observe", mode="text")
            assert ws.counts == {"ax": 2, "ocr": 1, "window": 2, "commands": 2}
            assert obs["seq"] == 2
            assert obs["ui_summary"][0]["title"] == "Apply"
            assert obs["ocr"][0]["text"] == "Apply"
            assert obs["windows"][0]["title"] == "Notepad"
        finally:
            await ws.close()
            await sess.close()

    asyncio.run(run())


def test_prefetch_does_not_change_what_the_observe_payload_shows():
    def content(payload):
        """Drop timing metadata recursively so only what the model sees remains.

        Nested observe payloads (act's frame) carry their own timings too; those
        depend on wall-clock scheduling and are not part of the invariant.
        """
        if isinstance(payload, dict):
            return {
                key: content(value)
                for key, value in payload.items()
                if key not in ("timings", "trace_ms")
            }
        if isinstance(payload, list):
            return [content(value) for value in payload]
        return payload

    async def run(prefetch: bool):
        sess, ws = _make_session()
        if not prefetch:
            sess._start_prefetch = lambda seq: None
        try:
            acted = await sess.call(
                "act", lines=["wait 10"], return_frame=True, wait_change_ms=500
            )
            obs_text = await sess.call("observe", mode="text")
            obs_auto = await sess.call("observe", mode="auto")
            return (
                content(acted),
                content(obs_text),
                content(obs_auto),
                dict(ws.counts),
            )
        finally:
            await ws.close()
            await sess.close()

    async def both():
        return await run(False), await run(True)

    (no_act, no_text, no_auto, no_counts), (yes_act, yes_text, yes_auto, yes_counts) = asyncio.run(both())
    assert no_act == yes_act
    assert no_text == yes_text
    assert no_auto == yes_auto
    assert yes_counts["ax"] < no_counts["ax"]
    assert yes_counts["ocr"] < no_counts["ocr"]
    assert yes_counts["window"] < no_counts["window"]


def test_prefetch_keyed_by_frame_seq_never_reuses_stale_data():
    async def run():
        sess, ws = _make_session()
        try:
            acted = await sess.call(
                "act", lines=["wait 10"], return_frame=True, wait_change_ms=500
            )
            assert acted["frame"]["seq"] == 2
            await asyncio.sleep(0.02)  # let the prefetch for seq 2 finish
            before = dict(ws.counts)

            # A new frame makes the seq-2 prefetch stale; the client now shows
            # different UIA/OCR data for it.
            ws.elements = [
                {
                    "id": "e2",
                    "role": "Button",
                    "title": "Fresh",
                    "x": 30,
                    "y": 40,
                    "w": 70,
                    "h": 26,
                    "patterns": ["invoke"],
                }
            ]
            ws.ocr_lines = [{"text": "Fresh", "x": 32, "y": 42, "w": 50, "h": 18}]
            ws.windows = [{"id": 2, "title": "Fresh window"}]
            sess.ring.push(
                Frame(_jpeg((200, 40, 40)), 320, 240, sess.clock.now(), changed=True)
            )
            obs = await sess.call("observe", mode="text")
            assert obs["seq"] == 3
            assert obs["ui_summary"][0]["title"] == "Fresh"
            assert obs["ocr"][0]["text"] == "Fresh"
            assert obs["windows"][0]["title"] == "Fresh window"
            assert ws.counts["ax"] == before["ax"] + 1
            assert ws.counts["ocr"] == before["ocr"] + 1
            assert ws.counts["window"] == before["window"] + 1
            assert not any(seq == 2 for seq, _task in sess._prefetch.values())
        finally:
            await ws.close()
            await sess.close()

    asyncio.run(run())
