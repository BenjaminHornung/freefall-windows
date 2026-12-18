"""Universal-app UIA observe fixes: uncapped query, focus reporting, payload bounds."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(w: int = 1280, h: int = 800) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _firefox_elements(count: int = 400) -> list[dict]:
    elements: list[dict] = []
    long_value = "https://github.com/org/repo/commit/" + ("a" * 1470)
    for i in range(count):
        el = {
            "id": f"e{i + 1}",
            "role": "Hyperlink" if i % 3 == 0 else "Button",
            "title": f"Toolbar item {i + 1}",
            "value": long_value,
            "x": (i % 10) * 20,
            "y": (i // 10) * 15,
            "w": 120,
            "h": 14,
        }
        if i == 249:
            el.update(
                {
                    "id": "commit-nefon",
                    "title": "commit 8500",
                    "description": "Authored by nefon in repo",
                }
            )
        elif i == 349:
            el.update(
                {
                    "id": "profile-menu",
                    "role": "Menu",
                    "title": "User account",
                    "description": "Open profile menu",
                }
            )
        elif i == 399:
            el.update({"id": "tail-item", "title": "Download 8500"})
        elements.append(el)
    return elements


def _ocr_lines(count: int = 150) -> list[dict]:
    return [
        {
            "text": f"Firefox toolbar label {i} link",
            "x": 10 + (i % 8) * 20,
            "y": 10 + i * 5,
            "w": 140,
            "h": 12,
        }
        for i in range(1, count + 1)
    ]


class _ObserveWs:
    def __init__(self, session: Session, elements, ocr_lines, windows):
        self.session = session
        self.elements = list(elements)
        self.ocr_lines = list(ocr_lines)
        self.windows = list(windows)

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        reply = None
        if kind == "ax.query":
            reply = {
                "type": "ax.result",
                "data": {
                    "query_id": data["query_id"],
                    "windows": [[0, 0, 1280, 800]],
                    "frame": [1280, 800],
                    "elements": list(self.elements),
                },
            }
        elif kind == "ocr.query":
            reply = {
                "type": "ocr.result",
                "data": {
                    "query_id": data["query_id"],
                    "frame": [1280, 800],
                    "elapsed_ms": 1.0,
                    "lines": list(self.ocr_lines),
                },
            }
        elif kind == "window.op":
            reply = {
                "type": "window.op.result",
                "data": {
                    "req_id": data["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {"windows": list(self.windows)},
                },
            }
        if reply is not None:
            reply.update({"id": "r_" + kind, "session": self.session.id, "ts": 1.0})
            await self.session.receive(json.dumps(reply))


def _session(elements, ocr_lines, windows) -> tuple[Session, _ObserveWs]:
    sess = Session(Config(decider="local"))
    ws = _ObserveWs(sess, elements, ocr_lines, windows)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.ring.push(Frame(_jpeg(), 1280, 800, 1.0), seq=1)
    return sess, ws


def test_format_ui_tree_compact_wipes_password_value_and_keeps_security_flags():
    from freefall.capture.annotate import format_ui_tree_compact

    elements = [
        {
            "id": "pw",
            "role": "Edit",
            "title": "Password",
            "value": "hunter2",
            "x": 1,
            "y": 2,
            "w": 30,
            "h": 15,
            "is_password": True,
        },
        {
            "id": "ok",
            "role": "Button",
            "title": "Sign in",
            "value": "visible",
            "x": 4,
            "y": 5,
            "w": 30,
            "h": 15,
            "occluded": True,
        },
    ]
    compact = format_ui_tree_compact(elements)
    assert compact[0]["is_password"] is True
    assert "value" not in compact[0]
    assert compact[1]["value"] == "visible"
    assert compact[1]["occluded"] is True


def test_ui_tree_query_searches_all_raw_elements_including_description_and_tokens():
    async def _run():
        sess = Session(Config(decider="local"))
        elements = _firefox_elements(400)

        async def fake_ax_query(fresh=False):
            return elements

        sess.ax_query = fake_ax_query
        try:
            nefon = await sess._call("ui", subop="tree", query="nefon")
            tokens = await sess._call("ui", subop="tree", query="user menu")
            tail = await sess._call("ui", subop="tree", query="download 8500")
        finally:
            await sess.close()
        return nefon, tokens, tail

    nefon, tokens, tail = asyncio.run(_run())
    assert [el["id"] for el in nefon["elements"]] == ["commit-nefon"]
    assert nefon["elements"][0]["description"] == "Authored by nefon in repo"
    assert nefon["total_elements"] == 400
    assert nefon["matched_count"] == 1
    assert nefon["query"] == "nefon"
    assert [el["id"] for el in tokens["elements"]] == ["profile-menu"]
    assert tokens["total_elements"] == 400
    assert [el["id"] for el in tail["elements"]] == ["tail-item"]
    assert tail["total_elements"] == 400


def test_observe_text_reports_focused_window_not_topmost_shell():
    async def _run():
        sess, _ = _session(
            [{"id": "e1", "role": "Button", "title": "Reload", "x": 10, "y": 10, "w": 40, "h": 20}],
            [{"text": "Reload", "x": 12, "y": 12, "w": 40, "h": 16}],
            [
                {"id": 1, "title": "Taskbar", "exe": "explorer.exe", "rect": [0, 0, 1280, 40], "focused": False},
                {"id": 2, "title": "Mozilla Firefox", "exe": "firefox.exe", "rect": [0, 0, 1280, 800], "focused": True},
            ],
        )
        try:
            payload = await sess.call("observe", mode="text", detail="normal")
        finally:
            await sess.close()
        return payload

    payload = asyncio.run(_run())
    assert payload["focus"] == "Mozilla Firefox"


def test_observe_normal_compresses_large_tree_and_bounds_ocr_and_values():
    async def _run():
        windows = [
            {"id": 1, "title": "Taskbar", "exe": "explorer.exe", "rect": [0, 0, 1280, 40], "focused": False},
            {"id": 2, "title": "Mozilla Firefox", "exe": "firefox.exe", "rect": [0, 0, 1280, 800], "focused": True},
        ]
        sess, _ = _session(_firefox_elements(300), _ocr_lines(150), windows)
        try:
            payload = await sess.call("observe", mode="text", detail="normal")
        finally:
            await sess.close()
        return payload

    payload = asyncio.run(_run())
    size = len(json.dumps(payload, separators=(",", ":")).encode())
    assert size < 18 * 1024, size
    assert payload["focus"] == "Mozilla Firefox"
    assert payload["ocr_count"] == 150
    assert len(payload["ocr"]) == 60
    assert payload["ocr_truncated"] is True
    assert 0 < payload["ui_count"] <= 100
    assert payload["a11y_compression"]["raw_count"] <= 120
    assert payload["ui_summary"]
    assert any(str(el.get("value", "")).endswith("...") for el in payload["ui_summary"])
    assert all(len(str(el.get("value", ""))) <= 160 for el in payload["ui_summary"])
