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
        self.clipboard_ops: list[dict] = []
        self.command_delay_s: float = 0.0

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
        elif kind == "clipboard.op":
            self.clipboard_ops.append(dict(data))
            await self.session.receive(json.dumps({
                "type": "clipboard.result",
                "id": "r_clip",
                "session": self.session.id,
                "ts": 1.15,
                "data": {"req_id": data["req_id"], "ok": True, "text": data.get("text") or ""},
            }))
        elif kind == "computer.commands":
            if self.command_delay_s > 0:
                await asyncio.sleep(self.command_delay_s)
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
            assert len(server._tool_manager._tools) == 16
            act = server._tool_manager._tools["freefall_act"].fn

            payload = await act(
                lines=["wait 10"], return_frame=False, verify_inline=True, wait_change_ms=0
            )
            assert bridge.calls[-1][0] == "act"
            assert bridge.calls[-1][1]["verify_inline"] is True
            assert isinstance(payload, dict)
            assert payload["results"] == ["wait 10 (ok)"]
            assert payload["verify"]["changed"] is True
            assert payload["verify"]["ui_diff"]["changed"] == [
                "Farbe 1: Schwarz -> Farbe 1: Gr\u00fcn"
            ]

            plain = await act(lines=["wait 10"], return_frame=False, wait_change_ms=0)
            assert bridge.calls[-1][1]["verify_inline"] is False
            assert plain == ["wait 10 (ok)"]
        finally:
            await sess.close()

    asyncio.run(_run())


def test_multistep_bundle_clipboard_and_focus_and_deny_guard():
    async def _run():
        sess, ws = _online_session([[_swatch("A1")]])
        sess.capabilities.add("clipboard.op")
        sess.approval_mode = "auto"
        try:
            res = await sess.call(
                "act",
                lines=[
                    'clipboard "Produkt\\tQ1\\nAlpha\\t120"',
                    'focus "Word"',
                    "wait 10",
                ],
                wait_change_ms=0,
            )
            assert len(res) == 3
            assert all("(ok)" in item for item in res)
            assert ws.clipboard_ops[-1]["op"] == "write"
            assert ws.clipboard_ops[-1]["text"] == "Produkt\tQ1\nAlpha\t120"
            assert any(
                q.get("op") == "focus" and q.get("target") == "Word"
                for q in ws.window_queries
            )

            # Dangerous shell text must be denied even via clipboard!
            denied = await sess.call(
                "act",
                lines=['clipboard "rm -rf /tmp/everything"'],
                wait_change_ms=0,
            )
            assert any("denied" in item.lower() for item in denied)
            assert len(ws.clipboard_ops) == 1
        finally:
            await sess.close()

    asyncio.run(_run())


def test_async_background_act_with_non_interrupting_live_steer_and_hard_stop():
    from freefall.mcp import build

    class LocalBridge:
        def __init__(self, session: Session):
            self.session = session

        async def call(self, op, **args):
            return await self.session.call(op, **args)

        async def close(self):
            pass

    async def _run():
        sess, ws = _online_session([[_swatch("Excel A1")], [_swatch("Excel B2")]])
        ws.command_delay_s = 0.08
        bridge = LocalBridge(sess)
        server = build(bridge)
        act = server._tool_manager._tools["freefall_act"].fn
        try:
            assert len(server._tool_manager._tools) == 16
            started = await act(
                lines=["wait 10", "wait 10"],
                background=True,
                verify_inline=True,
                wait_change_ms=0,
            )
            assert started["ok"] is True
            assert started["background"] is True
            assert started["state"] == "running"

            # Soft live steer in auto mode must NOT interrupt the running Excel batch.
            soft = await sess.call(
                "steer", text="Mach Spalte B noch fett", mode="auto"
            )
            assert soft["mode"] == "auto"
            assert soft["cancelled_active"] is False
            assert soft["interrupted"] is False
            assert sess.job is not None and not sess.job.done()

            # Wait for background batch to finish cleanly and verify steering was attached.
            await sess.job
            obs = await sess.call("observe", mode="text")
            assert "active_batch" not in obs
            assert obs["last_batch"]["state"] == "done"
            assert obs["last_batch"]["steering"] == ["Mach Spalte B noch fett"]
            assert obs["last_batch"]["verify"]["changed"] is True

            # Default background act without verify_inline must also complete cleanly.
            started_default = await act(
                lines=["wait 10", "wait 10"],
                background=True,
                wait_change_ms=0,
            )
            assert started_default["state"] == "running"
            await sess.job
            obs = await sess.call("observe", mode="text")
            assert obs["last_batch"]["state"] == "done"
            assert "verify" not in obs["last_batch"]

            # Hard stop word in auto mode MUST interrupt an active background batch.
            started2 = await act(
                lines=["wait 10", "wait 10", "wait 10"],
                background=True,
                wait_change_ms=0,
            )
            assert started2["state"] == "running"
            hard = await sess.call(
                "steer", text="Stopp! Sofort abbrechen!", mode="auto"
            )
            assert hard["cancelled_active"] is True
            assert hard["interrupted"] is True
            assert sess.job is None
        finally:
            await sess.close()

    asyncio.run(_run())


def test_multistep_batch_refreshes_frame_between_steps_without_false_stale():
    async def _run():
        sess, ws = _online_session([[_swatch("Step1")]])
        sess.approval_mode = "auto"

        orig_send = ws.send
        step_count = 0

        async def advancing_send(payload: str):
            nonlocal step_count
            ev = json.loads(payload)
            if ev.get("type") == "computer.commands":
                step_count += 1
                if step_count == 1:
                    # Simulate a screen update 2.5s later during a multi-step batch.
                    sess.ring.push(
                        Frame(_make_jpeg(320, 240, color=(20, 180, 60)), 320, 240, 3.5),
                        seq=2,
                    )
            await orig_send(payload)

        ws.send = advancing_send  # type: ignore[assignment]
        try:
            res = await sess.call(
                "act",
                lines=["click 40 40", "click 80 80"],
                wait_change_ms=0,
            )
            assert res == ["click 40 40 (ok)", "click 80 80 (ok)"]
        finally:
            await sess.close()

    asyncio.run(_run())


def test_drive_mode_enables_pointer_without_target_app_and_skips_pip():
    async def _run():
        sess, ws = _online_session([[_swatch("Excel")]])
        sess.cfg.pointer = "auto"
        sess.capabilities.add("workspace.vdd_pip")
        sess.target_app = None
        try:
            # Background without target_app: pointer stays disabled.
            sess.mode = "background"
            sess.consent = False
            assert sess.pointer() is None

            # Drive without consent: pointer stays disabled.
            sess.mode = "drive"
            sess.consent = False
            assert sess.pointer() is None

            # Consented Drive without target_app: pointer lane activates.
            sess.consent = True
            assert sess.pointer() is not None

            # Drive workspace launch must NOT open PiP or park off-screen.
            res = await sess.call(
                "workspace",
                subop="launch",
                mode="pip",
                exe="excel.exe",
                offscreen=True,
            )
            assert res["ok"] is True
            assert res["mode"] == "drive"
            assert res["pip_open"] is False
            assert res["parked_offscreen"] is False
            assert any(
                q.get("op") == "launch"
                and q.get("exe") == "excel.exe"
                and q.get("background") is False
                for q in ws.window_queries
            )
        finally:
            await sess.close()

    asyncio.run(_run())


def test_wait_settle_cap_batch_error_detail_and_acting_label_lifecycle():
    from freefall.commands import Command, parse_line

    # wait_settle up to 30_000 ms timeout is valid and clamps huge quiet_ms to <= 500 ms.
    cmd = parse_line("wait_settle 2000 12000")
    assert isinstance(cmd, Command)
    assert cmd.args["max_ms"] == 12000
    assert cmd.args["quiet_ms"] == 500

    async def _run():
        sess, ws = _online_session([[_swatch("Excel")]])
        labels: list[str] = []
        orig_label = sess.label

        async def _capture_label(text: str):
            labels.append(text)
            await orig_label(text)

        sess.label = _capture_label  # type: ignore[assignment]
        try:
            res = await sess.call("act", lines=["wait 10"], wait_change_ms=0)
            assert res == ["wait 10 (ok)"]
            assert "Acting" in labels
            assert labels[-1] == "Listening"

            # Invalid batch must report the exact line index and reason.
            err_msg = ""
            try:
                await sess.call("act", lines=["wait 10", "wait_settle 100 99999"], wait_change_ms=0)
            except ValueError as exc:
                err_msg = str(exc)
            assert "line 2" in err_msg
            assert "30000" in err_msg

            # Voice reflex context includes live windows and recent ledger.
            ctx = await sess._build_voice_context(include_screen=True)
            assert ctx["mode"] == sess.mode
            assert "ledger_tail" in ctx
            assert "screen_summary" in ctx
        finally:
            await sess.close()

    asyncio.run(_run())


def test_levers_1_2_3_diff_crop_self_healing_click_and_one_turn_act():
    from PIL import Image, ImageDraw
    from freefall.mcp import build
    from freefall.point import PointResult

    def _frame_with_popup(popup: bool) -> bytes:
        im = Image.new("RGB", (1024, 640), (245, 245, 245))
        if popup:
            draw = ImageDraw.Draw(im)
            draw.rectangle([240, 120, 420, 320], fill=(255, 110, 40), outline=(20, 20, 20), width=3)
        buf = BytesIO()
        im.save(buf, "JPEG", quality=80)
        return buf.getvalue()

    class _LocalBridge:
        def __init__(self, session: Session):
            self.session = session

        async def call(self, op, **args):
            return await self.session.call(op, **args)

        async def close(self):
            pass

    class _FakeGrounder:
        def __init__(self):
            self.calls: list[str] = []

        async def point(self, instruction: str, *, frames, dispatch, **_kw):
            self.calls.append(instruction)
            ok = await dispatch("click 330 220")
            return PointResult("done" if ok else "error", "ok", lane="ground")

    async def _run():
        base_jpg = _frame_with_popup(False)
        popup_jpg = _frame_with_popup(True)
        sess, ws = _online_session([[_swatch("Excel")]])
        sess.ring.push(Frame(base_jpg, 1024, 640, 1.0), seq=1)
        sess.mode = "drive"
        sess.consent = True
        sess.approval_mode = "auto"

        # Inject a fake grounder so UIA+OCR miss heals via local Deixis lane.
        fake_grounder = _FakeGrounder()
        sess.cfg.pointer = "auto"
        sess._pointer = fake_grounder

        # Intercept act so the screen pops open the small color box on click.
        orig_send = ws.send
        sent_lines: list[str] = []

        async def _send_with_popup(payload: str):
            ev = json.loads(payload)
            if ev.get("type") == "computer.commands":
                for item in ev.get("data", {}).get("cmds", []):
                    sent_lines.append(str(item.get("line") or ""))
                sess.ring.push(Frame(popup_jpg, 1024, 640, 1.2), seq=2)
            await orig_send(payload)

        ws.send = _send_with_popup  # type: ignore[assignment]

        server = build(_LocalBridge(sess))
        assert len(server._tool_manager._tools) == 16
        obs_fn = server._tool_manager._tools["freefall_observe"].fn
        act_fn = server._tool_manager._tools["freefall_act"].fn
        try:
            # Lever 1a: default freefall_observe() is text-first ("auto") = 0 vision tokens when UIA present.
            obs_auto = await obs_fn()
            meta_auto = json.loads(obs_auto[0].text)
            assert meta_auto["observe_mode"] == "auto"
            assert meta_auto["image_included"] is False
            assert len(obs_auto) == 1

            # Lever 2 + Lever 3: click ui:"Weitere Farben" misses UIA+OCR -> self-heals via local grounder,
            # and return_frame="diff" returns ONLY the compact popup crop in the same single turn!
            res = await act_fn(
                lines=['click ui:"Weitere Farben"'],
                return_frame="diff",
                wait_change_ms=0,
            )
            payload = json.loads(res[0].text)
            assert any("(ok)" in item for item in payload["results"])
            assert fake_grounder.calls == ['Click "Weitere Farben"']
            assert "click 330 220" in sent_lines
            frame_meta = payload["frame"]
            assert frame_meta["observe_mode"] == "diff"
            assert frame_meta["diff_crop"] is True
            assert frame_meta["image_included"] is True
            assert frame_meta["width"] < 400 and frame_meta["height"] < 400
            assert "coord_note" in frame_meta
            assert len(res) == 2 and res[1].mimeType == "image/jpeg"

            # Lever 1b: repeated observe(mode="diff") with no new screen change sends 0 vision tokens!
            obs_same = await obs_fn(mode="diff")
            meta_same = json.loads(obs_same[0].text)
            assert meta_same["unchanged"] is True
            assert meta_same["image_included"] is False
            assert len(obs_same) == 1
        finally:
            await sess.close()

    asyncio.run(_run())
