"""Phase 5b W4: Jarhead inline verification and OpenDive live steering.

`act(verify_inline=True)` diffs the warm UIA/window/browser state around the
action so an agent no longer spends a follow-up `observe` turn proving the
click landed. `steer(text)` queues a mid-flight correction and interrupts the
batch that is running, so the next step already knows about it.
"""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

import pytest
from PIL import Image

from freefall.config import Config
from freefall.server.session import Session, _collect_inline_verify_delta
from freefall.types import Frame


def _make_jpeg(w: int, h: int, color=(40, 90, 180)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _ActWs:
    """Minimal client mock: scripted UIA snapshots, windows, command results."""

    def __init__(self, session: Session, snapshots: list[list[dict]] | None = None):
        self.session = session
        self.snapshots = [list(snap) for snap in (snapshots or [])]
        self.windows = [{"id": 1, "title": "Paint", "exe": "mspaint.exe", "rect": [0, 0, 320, 240]}]
        self.ax_queries: list[dict] = []
        self.window_queries: list[dict] = []

    def _snapshot(self) -> list[dict]:
        if not self.snapshots:
            return []
        index = min(len(self.ax_queries) - 1, len(self.snapshots) - 1)
        return list(self.snapshots[index])

    async def send(self, payload: str):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind = event["type"]
        data = event["data"]
        if kind == "ax.query":
            self.ax_queries.append(dict(data))
            await self.session.receive(json.dumps({
                "type": "ax.result",
                "id": "r_ax",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": data["query_id"],
                    "windows": [[0, 0, 320, 240]],
                    "frame": [320, 240],
                    "elements": self._snapshot(),
                },
            }))
        elif kind == "window.op":
            self.window_queries.append(dict(data))
            await self.session.receive(json.dumps({
                "type": "window.op.result",
                "id": "r_win",
                "session": self.session.id,
                "ts": 1.1,
                "data": {
                    "req_id": data["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {"windows": list(self.windows)},
                },
            }))
        elif kind == "computer.commands":
            results = [
                {"cmd_id": cmd["cmd_id"], "at": 1, "ok": True, "error": ""}
                for cmd in data.get("cmds", [])
            ]
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.2,
                "data": {"results": results},
            }))


def _swatch(title: str) -> dict:
    return {
        "id": "e1",
        "role": "ListItem",
        "title": title,
        "x": 10,
        "y": 20,
        "w": 160,
        "h": 30,
        "patterns": ["invoke"],
    }


def _online_session(snapshots: list[list[dict]]) -> tuple[Session, _ActWs]:
    cfg = Config(decider="local")
    sess = Session(cfg)
    ws = _ActWs(sess, snapshots)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.ring.push(Frame(_make_jpeg(320, 240), 320, 240, 1.0), seq=1)
    return sess, ws


def test_act_verify_inline_returns_compact_uia_diff_without_extra_observation():
    async def _run():
        sess, ws = _online_session([[_swatch("Farbe 1: Schwarz")], [_swatch("Farbe 1: Grün")]])
        try:
            payload = await sess.call(
                "act", lines=["wait 10"], verify_inline=True, wait_change_ms=0
            )

            assert isinstance(payload, dict)
            assert payload["results"] == ["wait 10 (ok)"]
            verify = payload["verify"]
            assert verify["changed"] is True
            assert verify["ui_diff"] == {
                "added": [],
                "removed": [],
                "changed": ["Farbe 1: Schwarz -> Farbe 1: Grün"],
            }
            assert verify["window_diff"] == {"added": [], "removed": [], "changed": []}
            assert verify["timings_ms"]["before_ms"] >= 0
            assert verify["timings_ms"]["after_ms"] >= 0
            assert "browser" not in verify, "no CDP attached means no browser evidence"
            assert payload["timings"]["verify_ms"] >= 0

            # Two cheap UIA + window reads (before/after) and nothing else: the
            # evidence an agent would otherwise buy with a full observe turn.
            assert len(ws.ax_queries) == 2
            assert len(ws.window_queries) == 2

            # The default act caller keeps the exact pre-existing list shape and
            # spends no UIA query of its own.
            plain = await sess.call("act", lines=["wait 10"], wait_change_ms=0)
            assert plain == ["wait 10 (ok)"]
            assert len(ws.ax_queries) == 2
            assert len(ws.window_queries) == 2
        finally:
            await sess.close()

    asyncio.run(_run())


def test_act_verify_inline_still_composes_with_return_frame():
    async def _run():
        sess, ws = _online_session([[_swatch("Farbe 1: Schwarz")], [_swatch("Farbe 1: Grün")]])
        try:
            payload = await sess.call(
                "act",
                lines=["wait 10"],
                verify_inline=True,
                return_frame=True,
                wait_change_ms=0,
            )
            assert payload["results"] == ["wait 10 (ok)"]
            assert payload["verify"]["changed"] is True
            assert payload["frame"]["seq"] == 1
            assert payload["timings"]["observe_ms"] >= 0
            assert payload["timings"]["verify_ms"] >= 0
            # The frame turn is the only image observation; verify added none.
            assert "jpeg" not in payload["verify"]
        finally:
            await sess.close()

    asyncio.run(_run())


def test_inline_verify_delta_keeps_relabels_adds_and_removals_separate():
    before = [
        {"id": "e1", "title": "Farbe 1: Schwarz"},
        {"id": "e2", "title": "Abbrechen"},
        {"id": "e3", "title": "Dialog"},
    ]
    after = [
        {"id": "e1", "title": "Farbe 1: Grün"},
        {"id": "e3", "title": "Dialog"},
        {"id": "e4", "title": "Übernehmen"},
    ]
    assert _collect_inline_verify_delta(before, after) == {
        "added": ["Übernehmen"],
        "removed": ["Abbrechen"],
        "changed": ["Farbe 1: Schwarz -> Farbe 1: Grün"],
    }
    # A relabelled element must never be reported as add + remove, and an
    # unchanged tree must never claim that something happened.
    assert _collect_inline_verify_delta(before, before) == {
        "added": [],
        "removed": [],
        "changed": [],
    }
    assert _collect_inline_verify_delta(None, before)["added"] == [
        "Farbe 1: Schwarz",
        "Abbrechen",
        "Dialog",
    ]


def test_steer_interrupts_the_active_batch_queues_text_and_records_the_ledger():
    async def _run():
        cfg = Config(decider="local")
        sess = Session(cfg)
        task = sess.tasks.add("paint the swatch", activate=True)
        sess.current = task.id
        sess.job = asyncio.create_task(asyncio.sleep(30))
        await asyncio.sleep(0)
        try:
            result = await sess.call("steer", text="use the other window")

            assert result["ok"] is True
            assert result["queued"] is True
            assert result["restarted"] is False
            assert result["cancelled_active"] is True
            assert result["interrupted"] is True
            assert result["steered"] == "use the other window"
            assert result["pending"] == 1
            assert sess.job is None, "the running batch was cancelled"
            assert sess.current is None
            assert task.id in sess.stopped

            steers = [e for e in sess.ledger.entries() if e["detail"].get("steer")]
            assert len(steers) == 1
            assert steers[0]["summary"] == "steer: use the other window"
            assert steers[0]["ok"] is True
            assert steers[0]["detail"]["interrupted"] is True

            # The next step folds the correction in, exactly once.
            assert sess.consume_steering() == ["use the other window"]
            assert sess.consume_steering() == []

            # A second steer reaches the next brain build as a prompt hint.
            second = await sess.call("steer", text="nimm das andere Fenster")
            assert second["queued"] is True
            assert second["restarted"] is False
            assert second["cancelled_active"] is False
            assert second["interrupted"] is False, "nothing was running any more"
            assert sess._pending_steer == ["nimm das andere Fenster"], "queued note survives idle steer"
            brain = sess.brain()
            assert any("nimm das andere Fenster" in hint for hint in brain.hints)
            assert sess.consume_steering() == []

            with pytest.raises(ValueError):
                await sess.call("steer", text="   ")
            assert sess._pending_steer == []
        finally:
            await sess.close()

    asyncio.run(_run())


def test_steer_needs_no_action_lease_while_a_job_holds_it():
    async def _run():
        cfg = Config(decider="local")
        sess = Session(cfg)
        token = sess.lease.acquire("task")
        try:
            sess.job = asyncio.create_task(asyncio.sleep(30))
            await asyncio.sleep(0)
            result = await sess.call("steer", text="stop using that menu")
            assert result["interrupted"] is True
            assert sess.consume_steering() == ["stop using that menu"]
        finally:
            token.release()
            await sess.close()

    asyncio.run(_run())


def test_mcp_act_forwards_verify_inline_and_keeps_exactly_14_tools():
    from freefall.mcp import build

    class LocalBridge:
        def __init__(self, session: Session):
            self.session = session
            self.calls: list[tuple[str, dict]] = []

        async def call(self, op, **args):
            self.calls.append((op, dict(args)))
            return await self.session.call(op, **args)

        async def close(self):
            pass

    async def _run():
        sess, _ = _online_session(
            [[_swatch("Farbe 1: Schwarz")], [_swatch("Farbe 1: Gr\u00fcn")]]
        )
        bridge = LocalBridge(sess)
        server = build(bridge)
        try:
            assert len(server._tool_manager._tools) == 14
            act = server._tool_manager._tools["freefall_act"].fn

            payload = await act(lines=["wait 10"], verify_inline=True, wait_change_ms=0)
            assert bridge.calls[-1][0] == "act"
            assert bridge.calls[-1][1]["verify_inline"] is True
            assert isinstance(payload, dict)
            assert payload["results"] == ["wait 10 (ok)"]
            assert payload["verify"]["changed"] is True
            assert payload["verify"]["ui_diff"]["changed"] == [
                "Farbe 1: Schwarz -> Farbe 1: Gr\u00fcn"
            ]

            plain = await act(lines=["wait 10"], wait_change_ms=0)
            assert bridge.calls[-1][1]["verify_inline"] is False
            assert plain == ["wait 10 (ok)"]
        finally:
            await sess.close()

    asyncio.run(_run())
