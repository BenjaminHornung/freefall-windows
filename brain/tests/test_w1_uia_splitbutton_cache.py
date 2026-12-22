"""UIA cache binding, split-button clicks with readback, and UIA-first `point`."""

from __future__ import annotations

import asyncio
import json
from io import BytesIO

import pytest
from PIL import Image

from freefall.config import Config
from freefall.point.dexter import PointResult
from freefall.server.dispatch import smart_uia_action_for_element
from freefall.server.program import collect_state_snapshot
from freefall.server.session import AX_CACHE_TTL_S, Session
from freefall.types import Frame


def _control(el_id: str, role: str, title: str, box: tuple[int, int, int, int], **extra) -> dict:
    x, y, w, h = box
    return {"id": el_id, "role": role, "title": title, "x": x, "y": y, "w": w, "h": h, **extra}


def _brushes(**extra) -> dict:
    """Paint's BrushesSplitButton as the Windows client reports it."""
    return _control(
        "e23",
        "RadioButton",
        "Pinsel",
        (336, 73, 36, 48),
        **{"value": "collapsed", "patterns": ["invoke", "select", "expand"], **extra},
    )


def _paint() -> list[dict]:
    return [_brushes(), _control("e30", "Button", "Radierer", (400, 73, 24, 24), patterns=["invoke"])]


def _word() -> list[dict]:
    return [
        _control("e5", "Button", "Fett", (100, 80, 24, 24), patterns=["toggle"]),
        _control("e6", "Button", "Zentriert", (200, 80, 24, 24), patterns=["invoke"]),
    ]


def _jpeg(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (1024, 768), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


BEFORE, AFTER = _jpeg((40, 90, 180)), _jpeg((220, 200, 40))


class _Client:
    """Windows client double: one foreground app that answers UIA walks and input."""

    def __init__(self, session: Session, tree: list[dict]) -> None:
        self.session = session
        self.tree = tree
        self.root_hwnd = 100
        self.walks = 0
        self.commands: list[str] = []
        self.native: list[tuple[str, str]] = []
        self.before_walk_reply = None  # async hook that runs while a walk is in flight
        self.walk_error = ""
        self.on_command = self.repaint
        self.on_native = lambda _action: {"ok": True}

    def repaint(self) -> None:
        ring = self.session.ring
        ring.push(Frame(AFTER, 1024, 768, self.session.clock.now()), seq=ring.seq + 1)

    async def event(self, kind: str, title: str) -> None:
        await self._reply("window.event", {"kind": kind, "title": title, "exe": ""})

    async def _reply(self, kind: str, data: dict) -> None:
        await self.session.receive(json.dumps(
            {"type": kind, "id": "r", "session": self.session.id, "ts": 1.0, "data": data}
        ))

    async def send(self, payload) -> None:
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        data = event["data"]
        if event["type"] == "ax.query":
            self.walks += 1
            reply = {"windows": [], "frame": [1024, 768], "root_hwnd": self.root_hwnd,
                     "elements": list(self.tree)}
            if self.before_walk_reply is not None:
                hook, self.before_walk_reply = self.before_walk_reply, None
                await hook()
            if self.walk_error:
                reply = {"error": self.walk_error}
            await self._reply("ax.result", {"query_id": data["query_id"], **reply})
        elif event["type"] == "ax.act":
            self.native.append((data["id"], data["action"]))
            await self._reply(
                "ax.act.result", {"req_id": data["req_id"], **self.on_native(data["action"])}
            )
        elif event["type"] == "ocr.query":
            await self._reply("ocr.result", {"query_id": data["query_id"], "lines": []})
        elif event["type"] == "window.op":
            await self._reply(
                "window.op.result", {"req_id": data["req_id"], "ok": True, "error": "", "data": {}}
            )
        elif event["type"] == "computer.commands":
            for cmd in data["cmds"]:
                self.commands.append(cmd["line"])
                self.on_command()
                await self._reply(
                    "computer.command.results",
                    {"results": [{"cmd_id": cmd["cmd_id"], "at": 1, "ok": True, "error": ""}]},
                )


class _Grounder:
    """Visual pointer lane that always clicks the same point."""

    name = "auto"

    def __init__(self, line: str = "click 700 500") -> None:
        self.line = line
        self.calls: list[str] = []

    async def point(self, instruction, *, frames, dispatch, **_kw):
        self.calls.append(str(instruction))
        await dispatch(self.line)
        return PointResult("done", lines=[self.line], lane="ground")


def _run(scenario, tree: list[dict], *, mode: str = "background"):
    async def run():
        session = Session(Config(decider="local", log_sessions=False, pointer="auto"))
        client = _Client(session, tree)
        session.ws = client
        session.local = False
        session.mode = mode
        session.modes = {"dry-run", "background", "drive"}
        session.consent = True
        session.approval_mode = "auto"
        session.target_app = "App"
        session.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
        session._pointer = _Grounder()
        session.ring.push(Frame(BEFORE, 1024, 768, session.clock.now()), seq=1)
        try:
            return await scenario(session, client)
        finally:
            await session.close()

    return asyncio.run(run())


def _titles(state: dict) -> list[str]:
    return [el["title"] for el in state["elements"]]


# ----------------------------------------------------------------- UIA cache


@pytest.mark.parametrize("switch", ["focus", "launch", "set_target", "background", "user"])
def test_snapshot_after_an_app_switch_never_shows_the_previous_app(switch: str) -> None:
    async def scenario(session: Session, client: _Client):
        await session.call("ui", subop="tree")
        client.tree = _word()
        if switch == "user":
            await client.event("window_focus", "Dokument1 - Word")
        else:
            # The client's own focus event can be late or lost, so none is sent here.
            await session.call("window", subop=switch, target="Word", exe="winword.exe")
        return await collect_state_snapshot(session)

    assert _titles(_run(scenario, _paint())) == ["Fett", "Zentriert"]


def test_program_final_state_is_right_when_the_app_switches_during_the_walk() -> None:
    async def scenario(session: Session, client: _Client):
        async def word_comes_to_front():
            client.tree = _word()
            await client.event("window_focus", "Dokument1 - Word")

        client.before_walk_reply = word_comes_to_front
        steps = [{"op": "window", "args": {"op": "launch", "exe": "winword.exe"}}]
        return (await session.call("run_program", steps=steps))["final_state"]

    state = _run(scenario, _paint())
    assert state["active_window"] == "Dokument1 - Word"
    assert _titles(state) == ["Fett", "Zentriert"]


def test_failed_walk_after_an_app_switch_yields_no_elements_instead_of_old_ones() -> None:
    async def scenario(session: Session, client: _Client):
        await session.call("ui", subop="tree")
        await client.event("window_focus", "Dokument1 - Word")
        client.walk_error = "UIA walk failed"
        return await collect_state_snapshot(session)

    assert _run(scenario, _paint())["elements"] == []


@pytest.mark.parametrize(
    ("outdated_by", "walks"), [(None, 1), ("age", 2), ("action", 2), ("window", 2)]
)
def test_cached_tree_is_reused_only_while_it_is_current(outdated_by, walks) -> None:
    async def scenario(session: Session, client: _Client):
        await session.call("ui", subop="tree")
        if outdated_by == "age":
            session.clock.t0_mono -= AX_CACHE_TTL_S + 0.1
        elif outdated_by == "action":
            session.clock.t0_mono -= 0.1
            session.acted.append((session.clock.now(), "type", 'type "x"'))
        elif outdated_by == "window":
            session._last_ax_root_hwnd = 200
        await collect_state_snapshot(session)
        return client.walks

    assert _run(scenario, _paint()) == walks


# -------------------------------------------------------------- split buttons


@pytest.mark.parametrize(
    ("element", "action"),
    [
        (_brushes(), "invoke"),
        (_brushes(value="", state="collapsed"), "invoke"),
        (_control("e1", "SplitButton", "Einfügen", (0, 0, 60, 24), value="collapsed",
                  patterns=["invoke", "expand"]), "invoke"),
        # A plain dropdown has no main function besides its menu.
        (_control("e2", "Button", "Drehen", (0, 0, 60, 24), value="collapsed",
                  patterns=["invoke", "expand"]), "expand"),
        (_control("e2", "Button", "Drehen", (0, 0, 60, 24), value="", state="collapsed",
                  patterns=["invoke", "expand"]), "expand"),
        # "unselected" must not read as "selected".
        (_control("e3", "TabItem", "Start", (0, 0, 60, 24), value="", state="unselected",
                  patterns=["select"]), "select"),
    ],
)
def test_split_controls_use_their_main_function_and_dropdowns_still_expand(element, action) -> None:
    assert smart_uia_action_for_element(element) == action


@pytest.mark.parametrize(
    ("element", "line"),
    [
        (_brushes(), "click 354 88"),
        (_control("e1", "SplitButton", "Pinsel", (100, 200, 100, 24), value="collapsed",
                  patterns=["invoke", "expand"]), "click 135 212"),
    ],
)
def test_drive_mode_clicks_the_main_part_of_a_split_button(element, line) -> None:
    async def scenario(session: Session, client: _Client):
        result = await session.call("act", lines=['click ui:"Pinsel"'], wait_change_ms=0)
        return result, client

    result, client = _run(scenario, [element], mode="drive")
    assert client.commands == [line]
    assert client.native == []
    assert "(ok)" in result[0]


@pytest.mark.parametrize(
    "selected",
    [
        pytest.param({"value": "selected"}, id="client-without-state"),
        pytest.param({"value": "collapsed", "state": "selected collapsed"}, id="client-with-state"),
    ],
)
def test_background_split_button_is_invoked_once_and_verified_by_its_state(selected) -> None:
    async def scenario(session: Session, client: _Client):
        def on_native(_action):
            client.tree = [_brushes(**selected)]
            return {"ok": True}

        client.on_native = on_native
        result = await session.call("act", lines=['click ui:"Pinsel"'], wait_change_ms=0)
        return result, client

    result, client = _run(scenario, [_brushes()])
    assert client.native == [("e23", "invoke")]
    assert client.commands == []
    assert "(ok)" in result[0]


def test_native_invoke_without_any_effect_is_neither_verified_nor_repeated() -> None:
    async def scenario(session: Session, client: _Client):
        result = await session.call("act", lines=['click ui:"Pinsel"'], wait_change_ms=0)
        return result, client

    result, client = _run(scenario, [_brushes()])
    assert "changed neither the control nor the screen" in result[0]
    assert client.native == [("e23", "invoke")]
    assert client.commands == [], "a second activation could run the command twice"


def test_native_select_without_any_effect_falls_back_to_a_real_click() -> None:
    async def scenario(session: Session, client: _Client):
        result = await session.call("act", lines=['click ui:"Auswahl"'], wait_change_ms=0)
        return result, client

    tool = _control("e4", "RadioButton", "Auswahl", (20, 20, 40, 40), patterns=["select"])
    result, client = _run(scenario, [tool])
    assert client.native == [("e4", "select")]
    assert client.commands == ["click 40 40"]
    assert "(ok)" in result[0]


# ------------------------------------------------------------ UIA-first point


def _point(instruction: str, tree: list[dict], *, lane: str = "auto", hit: str = "click 700 500"):
    async def scenario(session: Session, client: _Client):
        client.on_native = lambda _action: {"ok": True, "readback": "checked"}
        session._pointer = _Grounder(hit)
        result = await session.call("point", instruction=instruction, lane=lane)
        return result, client, session._pointer.calls

    return _run(scenario, tree, mode="drive")


@pytest.mark.parametrize(
    ("instruction", "tree", "line"),
    [
        ("Click Center", _word(), "click 212 92"),
        ('Klicke auf die Schaltfläche "Zentriert"', _word(), "click 212 92"),
        ("Click the eraser tool", _paint(), "click 412 85"),
        ("Click Brushes", _paint(), "click 354 88"),
        # A destructive control may still be named literally.
        ('Click "Löschen"', [_control("e1", "Button", "Löschen", (0, 0, 40, 20))], "click 20 10"),
    ],
)
def test_point_clicks_the_uniquely_named_control_without_the_grounder(instruction, tree, line) -> None:
    result, client, grounded = _point(instruction, tree)
    assert client.commands == [line]
    assert grounded == []
    assert (result["ok"], result["status"], result["lane"]) == (True, "done", "uia")


_SAVE = _control("e1", "Button", "Speichern", (0, 0, 40, 20))


@pytest.mark.parametrize(
    ("instruction", "tree"),
    [
        pytest.param("Click Save", [_SAVE, {**_SAVE, "id": "e2", "x": 300}], id="ambiguous"),
        pytest.param("Click Bold", _paint(), id="no-such-control"),
        pytest.param(
            'Click "Loeschen"', [_control("e1", "Button", "Löschen", (0, 0, 40, 20))],
            id="destructive-by-spelling",
        ),
        pytest.param(
            "Click Copy", [_control("e1", "Button", "Kopieren", (0, 0, 40, 20),
                                    description="Kopieren und Original löschen")],
            id="destructive-by-alias",
        ),
        pytest.param(
            "Click Password",
            [_control("e1", "Edit", "Password", (0, 0, 90, 20), is_password=True)],
            id="password-field",
        ),
        pytest.param(
            "Click Paste", [_control("e1", "TabItem", "Einfügen", (0, 0, 60, 20))],
            id="insert-tab-is-not-paste",
        ),
        pytest.param(
            "Click the red button", [_control("e1", "Button", "Red", (0, 0, 20, 20))],
            id="appearance",
        ),
        pytest.param('Click the arrow next to "Fett"', _word(), id="position"),
        pytest.param("Double-click Fett", _word(), id="other-gesture"),
        pytest.param("Open the Brushes menu", _paint(), id="split-button-arrow"),
    ],
)
def test_point_leaves_everything_uncertain_to_the_grounder(instruction, tree) -> None:
    result, client, grounded = _point(instruction, tree)
    assert grounded == [instruction]
    assert client.commands == ["click 700 500"]
    assert result["lane"] == "ground"


def test_explicit_ground_lane_asks_the_grounder_and_only_centers_its_hit() -> None:
    _result, client, grounded = _point("Click Center", _word(), lane="ground", hit="click 105 85")
    assert grounded == ["Click Center"]
    assert client.commands == ["click 112 92"], "the control under the hit, not the named one"


def test_explicit_dexter_lane_never_touches_uia() -> None:
    _result, client, grounded = _point("Click Center", _word(), lane="dexter")
    assert grounded == ["Click Center"]
    assert client.commands == ["click 700 500"]
    assert client.walks == 0
