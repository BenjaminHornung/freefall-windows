"""T05: adaptive mid-batch UIA wait for freshly opened menus/dropdowns."""
from __future__ import annotations

import asyncio
import json
import time
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.point.dexter import PointResult
from freefall.server import dispatch as dispatch_mod
from freefall.server.epoch_guard import UiEpochTracker
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(width: int = 320, height: int = 240, color=(40, 90, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _frame(jpeg: bytes, t: float, width: int = 320, height: int = 240) -> Frame:
    return Frame(jpeg=jpeg, width=width, height=height, t=t, changed=True)


class _NoCapture:
    def stop(self):
        pass


class _Ws:
    """Scriptable remote client double for semantic clicks, UIA and OCR."""

    def __init__(self, session, *, elements, command_handler=None):
        self.session = session
        self.elements = elements
        self.command_handler = command_handler
        self.commands: list[str] = []
        self.ax_queries = 0
        self.fresh_queries = 0
        self.current_fresh = False
        self.ocr_queries = 0

    def _elements(self):
        if callable(self.elements):
            return list(self.elements(self))
        return list(self.elements or [])

    async def send(self, payload: str):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind = event["type"]
        data = event["data"]
        if kind == "ax.query":
            self.ax_queries += 1
            self.current_fresh = bool(data.get("fresh"))
            if self.current_fresh:
                self.fresh_queries += 1
            await self.session.receive(json.dumps({
                "type": "ax.result",
                "id": "r_ax",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": data["query_id"],
                    "windows": [[0, 0, 320, 240]],
                    "frame": [320, 240],
                    "elements": self._elements(),
                },
            }))
        elif kind == "ocr.query":
            self.ocr_queries += 1
            await self.session.receive(json.dumps({
                "type": "ocr.result",
                "id": "r_ocr",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": data["query_id"],
                    "frame": [320, 240],
                    "lines": [],
                    "elapsed_ms": 0.2,
                },
            }))
        elif kind == "window.op":
            await self.session.receive(json.dumps({
                "type": "window.op.result",
                "id": "r_win",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "req_id": data["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {"windows": []},
                },
            }))
        elif kind == "computer.commands":
            results = []
            for cmd in data.get("cmds", []):
                line = str(cmd.get("line") or "")
                self.commands.append(line)
                ok, error = True, ""
                if self.command_handler is not None:
                    outcome = self.command_handler(line, len(self.commands), self.session)
                    if outcome is not None:
                        ok, error = outcome
                results.append({
                    "cmd_id": cmd["cmd_id"],
                    "at": 1,
                    "ok": ok,
                    "error": error,
                })
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.0,
                "data": {"results": results},
            }))


class _FakeGrounder:
    name = "ground"

    def __init__(self):
        self.calls: list[str] = []

    async def point(self, instruction, *, frames, dispatch, **_kw):
        self.calls.append(str(instruction))
        return PointResult("impossible", "no ground match", lines=[], lane="ground")


class _FakeDexter:
    name = "dexter"

    def __init__(self):
        self.calls: list[str] = []

    async def point(self, instruction, *, frames, dispatch, stop_after_press=False, **_kw):
        self.calls.append(str(instruction))
        return PointResult("impossible", "no dexter match", lines=[], lane="dexter")


class _FakePointer:
    name = "auto"

    def __init__(self, *, dexter, ground):
        self.dexter = dexter
        self.ground = ground


def _swatch(title: str, *, x: int = 10, y: int = 20, role: str = "Button") -> dict:
    return {
        "id": f"e_{title}_{x}_{y}",
        "role": role,
        "title": title,
        "x": x,
        "y": y,
        "w": 160,
        "h": 30,
        "patterns": ["invoke"],
    }


def _remote_session(*, elements, command_handler=None):
    sess = Session(Config(decider="local"))
    ws = _Ws(sess, elements=elements, command_handler=command_handler)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.approval_mode = "auto"
    sess.capture = _NoCapture()
    sess.ring.push(_frame(_jpeg(), 1.0), seq=1)
    return sess, ws


def _configure_fallbacks(sess):
    ground = _FakeGrounder()
    dexter = _FakeDexter()
    sess.cfg.pointer = "auto"
    sess.target_app = "Demo"
    sess._pointer = _FakePointer(dexter=dexter, ground=ground)
    return ground, dexter


def _push_changed_frame(session, count: int) -> None:
    color = (250 - 40 * count, 60, 60)
    session.ring.push(_frame(_jpeg(320, 240, color), 1.0 + count))


def test_midbatch_wait_resolves_dropdown_item_after_click_in_one_batch():
    designs = _swatch("Designs", x=20, y=40)
    office = _swatch("Office", x=22, y=120)
    state = {"clicked_designs": False, "office_available_at": None}

    def elements(ws):
        items = [designs]
        available_at = state["office_available_at"]
        if (
            state["clicked_designs"]
            and ws.current_fresh
            and available_at is not None
            and time.monotonic() >= available_at
        ):
            items.append(office)
        return items

    def on_command(line: str, count: int, session: Session):
        if not state["clicked_designs"]:
            state["clicked_designs"] = True
            state["office_available_at"] = time.monotonic() + 0.06
        _push_changed_frame(session, count)
        return True, ""

    async def run():
        sess, ws = _remote_session(elements=elements, command_handler=on_command)
        ground, dexter = _configure_fallbacks(sess)
        try:
            result = await sess.call(
                "act",
                lines=['click ui:"Designs"', 'click ui:"Office"'],
                wait_change_ms=0,
            )
        finally:
            await sess.close()
        return result, ws, ground, dexter

    result, ws, ground, dexter = asyncio.run(run())
    assert len(result) == 2
    assert all("(ok)" in line and "strategy=uia" in line for line in result)
    assert ws.fresh_queries >= 1
    assert ws.ocr_queries == 0
    assert ground.calls == []
    assert dexter.calls == []
    assert len(ws.commands) == 2


def test_midbatch_wait_skips_cold_first_step_and_fails_fast():
    async def run():
        sess, ws = _remote_session(elements=[], command_handler=None)
        started = time.monotonic()
        try:
            result = await sess.call(
                "act", lines=['click ui:"Missing"'], wait_change_ms=0
            )
        finally:
            await sess.close()
        return result, ws, time.monotonic() - started

    result, ws, elapsed = asyncio.run(run())
    assert "not_found" in result[0]
    assert ws.ax_queries == 1
    assert ws.fresh_queries == 0
    assert ws.ocr_queries == 1
    assert elapsed < 0.3


def test_midbatch_wait_does_not_spin_on_ambiguous_step():
    designs = _swatch("Designs", x=20, y=40)
    office_a = _swatch("Office", x=22, y=120)
    office_b = _swatch("Office", x=200, y=120)
    state = {"clicked_designs": False}

    def elements(_ws):
        items = [designs]
        if state["clicked_designs"]:
            items.extend([office_a, office_b])
        return items

    def on_command(line: str, count: int, session: Session):
        state["clicked_designs"] = True
        _push_changed_frame(session, count)
        return True, ""

    async def run():
        sess, ws = _remote_session(elements=elements, command_handler=on_command)
        _configure_fallbacks(sess)
        started = time.monotonic()
        try:
            result = await sess.call(
                "act",
                lines=['click ui:"Designs"', 'click ui:"Office"'],
                wait_change_ms=0,
            )
        finally:
            await sess.close()
        return result, ws, time.monotonic() - started

    result, ws, elapsed = asyncio.run(run())
    assert len(result) == 2
    assert "strategy=uia" in result[0]
    assert "ambiguous" in result[1]
    # One walk per step, plus one before the batch for the password check of macro learning.
    assert ws.ax_queries == 3
    assert ws.fresh_queries == 0
    assert elapsed < 0.3


def test_epoch_guard_menu_and_window_show_hide_events_preserve_modal_state():
    tracker = UiEpochTracker(
        initial_epoch=1,
        foreground_title="Save As",
        foreground_exe="notepad.exe",
    )
    tracker.record_event({"kind": "dialog_opened", "title": "Save As"})
    assert tracker.modal_active is True
    assert tracker.modal_title == "Save As"
    before = tracker.epoch

    assert tracker.record_event({"kind": "menu_opened", "title": "File"}) == before + 1
    assert tracker.modal_active is True
    assert tracker.modal_title == "Save As"

    assert tracker.record_event({"kind": "menu_closed", "title": "File"}) == before + 2
    assert tracker.modal_active is True
    assert tracker.modal_title == "Save As"

    assert (
        tracker.record_event({"kind": "menu_opened", "title": "Context", "modal": True})
        == before + 3
    )
    assert tracker.modal_active is True
    assert tracker.modal_title == "Save As"

    for kind in ("window_show", "window_hide", "window_opened"):
        current = tracker.epoch
        assert tracker.record_event({"kind": kind, "title": "Save As"}) == current + 1
        assert tracker.modal_active is True
        assert tracker.modal_title == "Save As"


def test_midbatch_wait_skips_when_prior_batch_line_is_non_mutating():
    async def run():
        sess, ws = _remote_session(elements=[], command_handler=None)
        started = time.monotonic()
        try:
            result = await sess.call(
                "act",
                lines=['note "hi"', 'click ui:"Missing"'],
                wait_change_ms=0,
            )
        finally:
            await sess.close()
        return result, ws, time.monotonic() - started

    result, ws, elapsed = asyncio.run(run())
    assert len(result) == 2
    assert "not_found" in result[1]
    assert ws.fresh_queries == 0
    assert elapsed < 0.3


def test_midbatch_wait_applies_to_type_target_after_click():
    open_button = _swatch("Open finder", x=20, y=40)
    search_edit = _swatch("Search", x=20, y=120, role="Edit")
    state = {"clicked_open": False, "search_available_at": None}

    def elements(ws):
        items = [open_button]
        available_at = state["search_available_at"]
        if (
            state["clicked_open"]
            and ws.current_fresh
            and available_at is not None
            and time.monotonic() >= available_at
        ):
            items.append(search_edit)
        return items

    def on_command(line: str, count: int, session: Session):
        if not state["clicked_open"]:
            state["clicked_open"] = True
            state["search_available_at"] = time.monotonic() + 0.06
        _push_changed_frame(session, count)
        return True, ""

    async def run():
        sess, ws = _remote_session(elements=elements, command_handler=on_command)
        ground, dexter = _configure_fallbacks(sess)
        try:
            result = await sess.call(
                "act",
                lines=['click ui:"Open finder"', 'type ui:"Search" "query"'],
                wait_change_ms=0,
            )
        finally:
            await sess.close()
        return result, ws, ground, dexter

    result, ws, ground, dexter = asyncio.run(run())
    assert len(result) == 2
    assert all("(ok)" in line and "strategy=uia" in line for line in result)
    assert ws.fresh_queries >= 1
    assert any(line.startswith('type "query"') for line in ws.commands)
    assert ws.ocr_queries == 0
    assert ground.calls == []
    assert dexter.calls == []
