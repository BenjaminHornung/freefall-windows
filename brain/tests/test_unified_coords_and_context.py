"""A1: unified observe/ui-tree coordinate space and reconnect microplanner context."""

from __future__ import annotations

import asyncio
import json
from io import BytesIO

from PIL import Image

from freefall.capture.annotate import scale_ui_elements_to_frame
from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(width: int = 32, height: int = 24) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def test_scale_ui_elements_to_frame_scales_boxes_and_is_safe_noop() -> None:
    elements = [
        {
            "id": "e1",
            "role": "Button",
            "title": "Format",
            "value": "Orange",
            "box": [395, 66, 18, 18],
            "patterns": ["invoke"],
            "is_password": False,
            "occluded": True,
            "description": "toolbar",
        },
        {
            "id": "e2",
            "role": "Edit",
            "title": "Password",
            "value": "secret",
            "x": 395,
            "y": 66,
            "w": 18,
            "h": 18,
            "is_password": True,
        },
    ]
    original = json.loads(json.dumps(elements))

    scaled = scale_ui_elements_to_frame(elements, [1920, 1140], [1366, 854])

    assert scaled is not elements
    assert scaled[0] is not elements[0]
    assert scaled[0]["box"] == [281, 49, 13, 13]
    assert scaled[0]["id"] == "e1"
    assert scaled[0]["role"] == "Button"
    assert scaled[0]["title"] == "Format"
    assert scaled[0]["value"] == "Orange"
    assert scaled[0]["patterns"] == ["invoke"]
    assert scaled[0]["is_password"] is False
    assert scaled[0]["occluded"] is True
    assert scaled[0]["description"] == "toolbar"
    assert (scaled[1]["x"], scaled[1]["y"], scaled[1]["w"], scaled[1]["h"]) == (
        281,
        49,
        13,
        13,
    )
    assert scaled[1]["is_password"] is True
    assert elements == original

    same = scale_ui_elements_to_frame(elements, [1920, 1140], [1920, 1140])
    assert same == elements
    assert same is not elements
    assert same[0] is not elements[0]
    assert same[0]["box"] is not elements[0]["box"]

    for src_frame, dst_frame in (
        ([0, 1140], [1366, 854]),
        ([1920, 1140], [-1, 854]),
        (None, [1366, 854]),
        ([1920], [1366, 854]),
        ([1920, 1140], [1366, 0]),
    ):
        unchanged = scale_ui_elements_to_frame(elements, src_frame, dst_frame)
        assert unchanged == elements
        assert unchanged is not elements
        assert elements == original


class _UiTreeWs:
    def __init__(self, session: Session, elements: list[dict], frame: list[int]):
        self.session = session
        self.elements = list(elements)
        self.frame = list(frame)

    async def send(self, payload) -> None:
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        if event.get("type") != "ax.query":
            return
        data = event["data"]
        reply = {
            "type": "ax.result",
            "id": "r_ax",
            "session": self.session.id,
            "ts": 1.0,
            "data": {
                "query_id": data["query_id"],
                "windows": [[0, 0, 1920, 1140]],
                "frame": list(self.frame),
                "elements": list(self.elements),
            },
        }
        await self.session.receive(json.dumps(reply))


def _remote_session(
    elements: list[dict],
    ax_frame: list[int],
    observe_frame: tuple[int, int] | None,
) -> Session:
    sess = Session(Config(decider="local", log_sessions=False))
    sess.ws = _UiTreeWs(sess, elements, ax_frame)
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    if observe_frame is not None:
        width, height = observe_frame
        sess.ring.push(Frame(_jpeg(), width, height, 1.0), seq=1)
    return sess


def test_ui_tree_scales_boxes_into_latest_observe_frame() -> None:
    elements = [
        {
            "id": "format",
            "role": "Button",
            "title": "Format",
            "value": "Orange",
            "x": 395,
            "y": 66,
            "w": 18,
            "h": 18,
            "patterns": ["invoke"],
        },
        {
            "id": "pw",
            "role": "Edit",
            "title": "Password",
            "value": "hunter2",
            "x": 395,
            "y": 66,
            "w": 18,
            "h": 18,
            "is_password": True,
        },
        {
            "id": "note",
            "role": "Button",
            "title": "Note",
            "x": 10,
            "y": 20,
            "w": 100,
            "h": 30,
            "occluded": True,
            "description": "keep me",
        },
    ]

    async def _run() -> None:
        sess = _remote_session(elements, [1920, 1140], (1366, 854))
        try:
            result = await sess.call("ui", subop="tree")
        finally:
            await sess.close()

        assert result["frame"] == [1366, 854]
        assert result["source_frame"] == [1920, 1140]
        assert result["coord_space"] == "observe_frame"
        by_id = {el["id"]: el for el in result["elements"]}
        assert by_id["format"]["box"] == [281, 49, 13, 13]
        assert by_id["format"]["value"] == "Orange"
        assert by_id["format"]["patterns"] == ["invoke"]
        assert by_id["pw"]["box"] == [281, 49, 13, 13]
        assert by_id["pw"]["is_password"] is True
        assert "value" not in by_id["pw"]
        assert by_id["note"]["box"] == [7, 15, 71, 22]
        assert by_id["note"]["occluded"] is True
        assert by_id["note"]["description"] == "keep me"

        # Matching frame dimensions keep boxes untouched.
        matching = _remote_session(elements, [1366, 854], (1366, 854))
        try:
            same = await matching.call("ui", subop="tree")
        finally:
            await matching.close()
        assert same["frame"] == [1366, 854]
        assert same["coord_space"] == "observe_frame"
        assert "source_frame" not in same
        same_by_id = {el["id"]: el for el in same["elements"]}
        assert same_by_id["format"]["box"] == [395, 66, 18, 18]

        # Without an observe frame yet, preserve the raw UIA frame.
        no_observe = _remote_session(elements, [1920, 1140], None)
        try:
            raw = await no_observe.call("ui", subop="tree")
        finally:
            await no_observe.close()
        assert raw["frame"] == [1920, 1140]
        assert raw["coord_space"] == "observe_frame"
        assert "source_frame" not in raw
        raw_by_id = {el["id"]: el for el in raw["elements"]}
        assert raw_by_id["format"]["box"] == [395, 66, 18, 18]

    asyncio.run(_run())


def test_read_microplanner_state_recovers_active_window_and_defaults_budget() -> None:
    async def _run() -> None:
        sess = Session(Config(decider="local", log_sessions=False))
        try:
            sess._epoch_tracker.foreground_title = ""
            elements = [
                {
                    "id": f"b{i}",
                    "role": "Button",
                    "title": f"Button {i}",
                    "x": 10,
                    "y": 10 + i * 20,
                    "w": 80,
                    "h": 18,
                }
                for i in range(1, 81)
            ]

            async def fake_call(op, **kwargs):
                assert op == "ui"
                assert kwargs.get("subop") == "tree"
                return {"elements": elements, "windows": []}

            async def fake_window_list():
                return [
                    {
                        "id": 1,
                        "title": "Taskbar",
                        "rect": [0, 0, 1920, 40],
                        "focused": False,
                    },
                    {
                        "id": 2,
                        "title": "Excel - Book1",
                        "rect": [0, 0, 1200, 800],
                        "focused": False,
                    },
                ]

            sess.call = fake_call
            sess.window_list = fake_window_list

            snap = await sess._read_microplanner_state()
            assert snap["active_window"] == "Excel - Book1"
            lines = [line for line in snap["a11y_tree"].splitlines() if line.strip()]
            assert len(lines) == 60

            override = await sess._read_microplanner_state(max_elements=35)
            override_lines = [
                line for line in override["a11y_tree"].splitlines() if line.strip()
            ]
            assert len(override_lines) == 35

            async def focused_window_list():
                return [
                    {
                        "id": 1,
                        "title": "Taskbar",
                        "rect": [0, 0, 1920, 40],
                        "focused": False,
                    },
                    {
                        "id": 2,
                        "title": "Excel - Book1",
                        "rect": [0, 0, 1200, 800],
                        "focused": False,
                    },
                    {
                        "id": 3,
                        "title": "Untitled - Notepad",
                        "rect": [100, 100, 600, 400],
                        "focused": True,
                    },
                ]

            sess.window_list = focused_window_list
            focused = await sess._read_microplanner_state(max_elements=1)
            assert focused["active_window"] == "Untitled - Notepad"

            async def failing_window_list():
                raise RuntimeError("reconnect race")

            sess.window_list = failing_window_list
            sess.state["active_window"] = "Rechner"
            fallback = await sess._read_microplanner_state(max_elements=1)
            assert fallback["active_window"] == "Rechner"
        finally:
            await sess.close()

    asyncio.run(_run())

