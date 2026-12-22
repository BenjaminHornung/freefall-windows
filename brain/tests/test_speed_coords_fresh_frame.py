"""S2: 1:1 observe coordinates, fresh post-act frame, stroke DSL and clipboard trust."""
from __future__ import annotations

import asyncio
import json
import time
from io import BytesIO

from PIL import Image

from freefall.commands import (
    MUTATING,
    Command,
    Rejected,
    grid_to_frame,
    parse_line,
)
from freefall.config import Config
from freefall.mcp import build
from freefall.safety.gate import SafetyGate
from freefall.server.dispatch import WireGate
from freefall.server.session import DETAIL_MAX_EDGE, Session, _batch_ends_with_settle
from freefall.types import Frame


def _jpeg(width: int = 320, height: int = 240, color=(40, 90, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _RecordingWs:
    """Client double: acknowledges commands and optional repaint callbacks."""

    def __init__(self, session: Session):
        self.session = session
        self.command_lines: list[str] = []
        self.on_commands = None
        self.tasks: list[asyncio.Task] = []

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        if kind == "computer.commands":
            cmds = data.get("cmds", [])
            self.command_lines.extend(str(c.get("line") or "") for c in cmds)
            if self.on_commands is not None:
                self.on_commands(self.session, cmds, self)
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "results": [
                        {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                        for c in cmds
                    ]
                },
            }))

    async def close(self):
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()


def _remote_session(width: int = 320, height: int = 240) -> tuple[Session, _RecordingWs]:
    sess = Session(Config(decider="local"))
    ws = _RecordingWs(sess)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.approval_mode = "auto"
    sess.capabilities = set()
    sess.ring.push(Frame(_jpeg(width, height), width, height, sess.clock.now()), seq=1)
    return sess, ws


def test_observe_image_defaults_to_1_to_1_and_explains_downscaling():
    async def _run():
        sess, ws = _remote_session(1366, 854)
        assert DETAIL_MAX_EDGE == {"brief": 960, "normal": 1366, "full": 1600}
        try:
            default = await sess.call("observe", mode="image")
            normal = await sess.call("observe", mode="image", detail="normal")
            brief = await sess.call("observe", mode="image", detail="brief")
            text = await sess.call("observe", mode="text")
        finally:
            await ws.close()
            await sess.close()
        return default, normal, brief, text

    default, normal, brief, text = asyncio.run(_run())
    for payload in (default, normal):
        assert (payload["width"], payload["height"]) == (1366, 854)
        assert payload["frame_size"] == [1366, 854]
        assert payload["image_size"] == [1366, 854]
        assert payload["coord_space"] == "1:1_frame_pixels"
        assert "coord_scale" not in payload
    assert (brief["width"], brief["height"]) == (960, 600)
    assert brief["frame_size"] == [1366, 854]
    assert brief["image_size"] == [960, 600]
    assert brief["coord_scale"] == [round(1366 / 960, 4), round(854 / 600, 4)]
    assert brief["coord_scale"] == [1.4229, 1.4233]
    assert "coord_space" not in brief
    assert text["frame_size"] == [1366, 854]
    assert "image_size" not in text and "coord_space" not in text and "coord_scale" not in text


def test_mcp_observe_defaults_image_detail_to_normal_and_documents_stroke():
    observe_calls: list[dict] = []

    class Bridge:
        async def call(self, op, **args):
            if op == "observe":
                observe_calls.append(dict(args))
                return {"image_included": False}
            if op == "ledger":
                return {"entries": [], "seq": 0}
            return {}

        async def close(self):
            pass

    server = build(Bridge())
    obs_fn = server._tool_manager._tools["freefall_observe"].fn
    act_doc = server._tool_manager._tools["freefall_act"].description or ""

    async def _run():
        await obs_fn(mode="image")
        await obs_fn(mode="text")
        await obs_fn(mode="image", detail="brief")

    asyncio.run(_run())
    assert [call["detail"] for call in observe_calls] == ["normal", "brief", "brief"]
    assert "stroke" in act_doc


def test_act_return_frame_image_matches_wire_frame_1_to_1():
    async def _run():
        sess, ws = _remote_session(1366, 854)

        def on_commands(session, _cmds, recorder):
            async def push():
                await asyncio.sleep(0.01)
                session.ring.push(
                    Frame(_jpeg(1366, 854, (90, 90, 90)), 1366, 854, session.clock.now()),
                    seq=2,
                )

            recorder.tasks.append(asyncio.create_task(push()))

        ws.on_commands = on_commands
        try:
            payload = await sess.call(
                "act", lines=["wait 10"], return_frame="image", wait_change_ms=0
            )
        finally:
            await ws.close()
            await sess.close()
        return payload

    frame = asyncio.run(_run())["frame"]
    assert (frame["width"], frame["height"]) == (1366, 854)
    assert frame["frame_size"] == [1366, 854]
    assert frame["image_size"] == [1366, 854]
    assert frame["coord_space"] == "1:1_frame_pixels"
    assert frame["seq"] == 2


def test_batch_ends_with_settle_helper_and_skips_double_settle():
    assert _batch_ends_with_settle(["click 10 10", "wait_settle 80 500"])
    assert _batch_ends_with_settle(["click 10 10", "  WAIT_SETTLE 120", ""])
    assert _batch_ends_with_settle(["- wait_settle 80 500"])
    assert not _batch_ends_with_settle(["wait_settle 80 500", "click 10 10"])
    assert not _batch_ends_with_settle(["click 10 10"])
    assert not _batch_ends_with_settle(["wait_settle_bogus 1"])
    assert not _batch_ends_with_settle([])

    async def _run():
        sess, ws = _remote_session()

        def on_commands(session, _cmds, recorder):
            async def push():
                await asyncio.sleep(0.02)
                session.ring.push(
                    Frame(_jpeg(320, 240, (90, 90, 90)), 320, 240, session.clock.now()),
                    seq=2,
                )

            recorder.tasks.append(asyncio.create_task(push()))

        ws.on_commands = on_commands
        try:
            payload = await sess.call(
                "act",
                lines=["click 10 10", "wait_settle 80 500"],
                return_frame=True,
                wait_change_ms=800,
            )
        finally:
            await ws.close()
            await sess.close()
        return payload, list(ws.command_lines)

    payload, lines = asyncio.run(_run())
    assert payload["timings"]["wait_ms"] == 0.0
    wait_lines = [line for line in lines if line.startswith("wait_settle")]
    assert wait_lines == ["wait_settle 80 500"], "only the batch's own wait_settle runs"


def test_return_frame_waits_for_post_act_frame_not_mid_batch_frame():
    async def _run():
        sess, ws = _remote_session()

        def on_commands(session, _cmds, recorder):
            # Arrived while the batch was still running: newer than before_seq
            # but older than the moment the batch finished.
            session.ring.push(
                Frame(_jpeg(320, 240, (10, 10, 10)), 320, 240, session.clock.now()),
                seq=2,
            )
            if recorder.command_lines and recorder.command_lines[0] == "wait 10":
                async def push_post_act():
                    await asyncio.sleep(0.04)
                    session.ring.push(
                        Frame(_jpeg(320, 240, (90, 90, 90)), 320, 240, session.clock.now())
                    )

                recorder.tasks.append(asyncio.create_task(push_post_act()))

        ws.on_commands = on_commands
        try:
            payload = await sess.call(
                "act", lines=["wait 10"], return_frame="image", wait_change_ms=0
            )
            await asyncio.gather(*ws.tasks)
        finally:
            await ws.close()
            await sess.close()
        return payload

    payload = asyncio.run(_run())
    assert payload["frame"]["seq"] == 3


def test_return_frame_falls_back_to_newest_when_no_fresh_frame_arrives():
    async def _run():
        sess, ws = _remote_session()

        def on_commands(session, _cmds, _recorder):
            session.ring.push(
                Frame(_jpeg(320, 240, (10, 10, 10)), 320, 240, session.clock.now()),
                seq=2,
            )

        ws.on_commands = on_commands
        started = time.perf_counter()
        try:
            payload = await sess.call(
                "act", lines=["wait 10"], return_frame="image", wait_change_ms=0
            )
        finally:
            await ws.close()
            await sess.close()
        return payload, (time.perf_counter() - started) * 1000.0

    payload, elapsed_ms = asyncio.run(_run())
    assert payload["results"] == ["wait 10 (ok)"]
    assert payload["frame"]["seq"] == 2
    assert "jpeg" in payload["frame"]
    assert elapsed_ms >= 150.0, "the bounded fresh-frame wait ran before falling back"


def test_stroke_dsl_validation_and_grid_conversion():
    cmd = parse_line("stroke 10 20 30 40 50 60", width=200, height=100)
    assert isinstance(cmd, Command) and cmd.verb == "stroke"
    assert cmd.args["points"] == [[10, 20], [30, 40], [50, 60]]
    assert cmd.raw == "stroke 10 20 30 40 50 60"
    assert "stroke" in MUTATING

    bad_cases = [
        ("stroke 10 20", "at least 2 points"),
        ("stroke 10 20 30 40 50", "even number"),
        ("stroke " + " ".join(["10"] * 130), "at most 128"),
        ("stroke 10 20 30 40 50 bad", "must be numbers"),
        ("stroke 10 20 300 40", "outside screenshot"),
    ]
    for line, reason in bad_cases:
        parsed = parse_line(line, width=200, height=100)
        assert isinstance(parsed, Rejected), line
        assert reason in parsed.reason, (line, parsed.reason)
    assert parse_line("stroke 10 20 30 40") is not None

    grid_cmd = parse_line("stroke 100 200 500 500", width=1001, height=1001)
    converted = grid_to_frame(grid_cmd, 200, 100)
    assert converted.args["points"] == [[20, 20], [100, 50]]
    assert converted.raw == "stroke 20 20 100 50"


def test_stroke_uses_drag_safety_tier():
    stroke = parse_line("stroke 10 20 30 40 50 60", width=320, height=240)
    drag = parse_line("drag 10 20 30 40", width=320, height=240)
    rule_gate = SafetyGate(decider=None, live=True, approval_mode="auto")
    stroke_rule = rule_gate.rule_check(stroke)
    drag_rule = rule_gate.rule_check(drag)
    assert stroke_rule.action == drag_rule.action == "confirm"
    assert stroke_rule.reason == drag_rule.reason

    async def _run():
        auto = SafetyGate(decider=None, live=True, approval_mode="auto")
        strict = SafetyGate(decider=None, live=True, approval_mode="per-action")
        return (
            await auto.check(stroke),
            await auto.check(drag),
            await strict.check(stroke),
        )

    auto_stroke, auto_drag, strict_stroke = asyncio.run(_run())
    assert auto_stroke.action == auto_drag.action == "allow"
    assert "auto-approved" in auto_stroke.reason
    assert strict_stroke.action == "deny"


def test_stroke_dispatches_to_client_as_wire_line():
    async def _run():
        sess, ws = _remote_session()
        try:
            results = await sess.call(
                "act", lines=["stroke 10 20 30 40 50 60"], wait_change_ms=0
            )
        finally:
            await ws.close()
            await sess.close()
        return results, list(ws.command_lines)

    results, lines = asyncio.run(_run())
    assert lines == ["stroke 10 20 30 40 50 60"]
    assert results == ["stroke 10 20 30 40 50 60 (ok)"]


class _FakeOffice:
    def __init__(self, result):
        self.result = dict(result)
        self.calls = []

    def execute(self, sub, **kwargs):
        self.calls.append((sub, kwargs))
        return dict(self.result)


class _SessionBridge:
    def __init__(self, session: Session):
        self.session = session

    async def call(self, op, **args):
        return await self.session.call(op, **args)

    async def close(self):
        pass


def test_excel_copy_range_trusts_only_a_picture_for_ctrl_v():
    async def _run():
        sess = Session(Config(decider="local"))
        fake = _FakeOffice({"ok": True, "op": "excel_copy_range", "copied_as": "bitmap"})
        sess._office_com = fake
        server = build(_SessionBridge(sess))
        ui_fn = server._tool_manager._tools["freefall_ui"].fn
        try:
            copied = await ui_fn(op="office", params={"subop": "excel_copy_range"})
            assert copied["ok"] is True
            assert sess._clipboard_known_safe is True
            gate = WireGate(sess, None)
            assert gate.clipboard_known_safe is True
            assert gate.rule_check(parse_line("press ctrl+v")) is None

            # Copied cells are workbook text that nobody checked.
            fake.result = {"ok": True, "copied_as": "cells_fallback", "clipboard_trusted": True}
            cells = await sess.call("office", subop="excel_copy_range")
            assert cells["clipboard_trusted"] is False
            assert WireGate(sess, None).rule_check(parse_line("press ctrl+v")).action == "confirm"

            fake.result = {"ok": False, "error": "nothing selected"}
            failed = await sess.call("office", subop="excel_copy_range")
            assert failed["ok"] is False
            assert sess._clipboard_known_safe is False
        finally:
            await sess.close()
        return fake

    fake = asyncio.run(_run())
    assert fake.calls[0][0] == "excel_copy_range"
