"""Perf: the per-turn `observe` payload carries each fact once.

Before: `ui_diff.changed` shipped a full element copy before and after, a
requested `ui_tree`/`ocr` list was repeated verbatim in `ui_summary`/`ocr_diff`,
and every task the session ever ran came along on each turn.
"""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame

PAYLOAD_KEYS = {
    "width",
    "height",
    "seq",
    "label",
    "mode",
    "observe_mode",
    "tasks",
    "ui_summary",
    "ui_count",
    "text_summary",
    "ui_diff",
    "ocr",
    "ocr_diff",
    "windows",
    "image_included",
    "timings",
}


def _jpeg(w: int = 1280, h: int = 800) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _elements(colour: str = "Schwarz") -> list[dict]:
    """~100 UIA elements shaped like a paint app with its palette open."""
    elements: list[dict] = []
    for i, title in enumerate(("File", "Edit", "View", "Image", "Colors", "Help"), 1):
        elements.append(
            {"id": f"m{i}", "role": "menu", "title": title, "x": 10 * i, "y": 4,
             "w": 54, "h": 22, "patterns": ["invoke"]}
        )
    for i, title in enumerate(("Pencil", "Fill", "Text", "Eraser", "Picker"), 1):
        elements.append(
            {"id": f"t{i}", "role": "Button", "title": title, "x": 8, "y": 30 * i,
             "w": 28, "h": 28, "patterns": ["invoke", "toggle"]}
        )
    for i in range(1, 41):
        elements.append(
            {"id": f"c{i}", "role": "ListItem", "title": f"Farbe {i}: {colour if i == 1 else 'Grau'}",
             "value": f"#{i:02x}{i:02x}{i:02x}", "x": 310 + (i % 8) * 34,
             "y": 30 + (i // 8) * 32, "w": 32, "h": 30, "patterns": ["invoke", "select"]}
        )
    for i in range(1, 21):
        elements.append(
            {"id": f"s{i}", "role": "Slider", "title": f"Regler {i}", "value": str(i * 4),
             "x": 620, "y": 12 * i, "w": 160, "h": 12, "patterns": ["range_value"]}
        )
    for i in range(1, 16):
        elements.append(
            {"id": f"x{i}", "role": "Text", "title": "", "x": 620, "y": 260 + 12 * i,
             "w": 120, "h": 12}
        )
    return elements


def _ocr_lines(count: int = 60, suffix: str = "") -> list[dict]:
    return [
        {"text": f"Zeile {i} der Farbpalette{suffix}", "x": 300 + (i % 6) * 30,
         "y": 20 + i * 14, "w": 150, "h": 12}
        for i in range(1, count + 1)
    ]


def _windows() -> list[dict]:
    return [
        {"id": 101, "title": "Unbenannt - Paint", "exe": "mspaint.exe", "rect": [0, 0, 1280, 800]},
        {"id": 102, "title": "Farben bearbeiten", "exe": "mspaint.exe", "rect": [320, 180, 520, 360]},
        {"id": 103, "title": "Datei-Explorer", "exe": "explorer.exe", "rect": [40, 40, 900, 600]},
        {"id": 104, "title": "Einstellungen", "exe": "SystemSettings.exe", "rect": [200, 120, 800, 700]},
        {"id": 105, "title": "Terminal", "exe": "WindowsTerminal.exe", "rect": [10, 10, 900, 500]},
        {"id": 106, "title": "Notizen", "exe": "notepad.exe", "rect": [60, 60, 640, 480]},
    ]


class _ObserveWs:
    """Client double: scripted UIA/OCR/window answers for observe."""

    def __init__(self, session: Session):
        self.session = session
        self.elements = _elements()
        self.ocr_lines = _ocr_lines()
        self.windows = _windows()

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        reply = None
        if kind == "ax.query":
            reply = {"type": "ax.result", "data": {
                "query_id": data["query_id"], "windows": [[0, 0, 1280, 800]],
                "frame": [1280, 800], "elements": list(self.elements)}}
        elif kind == "ocr.query":
            reply = {"type": "ocr.result", "data": {
                "query_id": data["query_id"], "frame": [1280, 800],
                "elapsed_ms": 1.0, "lines": list(self.ocr_lines)}}
        elif kind == "window.op":
            reply = {"type": "window.op.result", "data": {
                "req_id": data["req_id"], "ok": True, "error": "",
                "data": {"windows": list(self.windows)}}}
        if reply is not None:
            reply.update({"id": "r_" + kind, "session": self.session.id, "ts": 1.0})
            await self.session.receive(json.dumps(reply))


def _session() -> tuple[Session, _ObserveWs]:
    sess = Session(Config(decider="local"))
    ws = _ObserveWs(sess)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.ring.push(Frame(_jpeg(), 1280, 800, 1.0), seq=1)
    return sess, ws


def _seed_tasks(sess: Session, done: int = 18, open_tasks: int = 2, notes: int = 3) -> None:
    for i in range(done):
        task = sess.tasks.add(f"Aufgabe {i + 1}: Farbe {i + 1} setzen und Leinwand speichern")
        for j in range(notes):
            sess.tasks.note(f"Schritt {j + 1} erledigt, Farbe #{i:02x}80ff gewählt", task.id)
        sess.tasks.done(task.id)
    for i in range(open_tasks):
        task = sess.tasks.add(f"Aufgabe {done + i + 1}: Export als PNG")
        sess.tasks.note("wartet auf die vorherige Aufgabe", task.id)
    sess.tasks.add("Aktuelle Aufgabe: Rechteck zeichnen und beschriften", activate=True)


def test_text_observe_keeps_every_schema_key_without_repeating_bodies():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            plain = await sess.call("observe", mode="text")
        finally:
            await sess.close()

        assert PAYLOAD_KEYS <= set(plain), "no schema key is dropped"
        assert "ui_tree" not in plain, "the tree stays opt-in"
        # without a tree the summary and the diff carry the real element bodies
        assert plain["ui_summary"] and all("role" in el for el in plain["ui_summary"])
        assert plain["ui_diff"]["added"] and all("box" in el for el in plain["ui_diff"]["added"])
        assert plain["ocr"] and plain["ocr_diff"]["added"]

    asyncio.run(_run())


def test_observe_with_tree_and_ocr_ships_each_body_once():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            payload = await sess.call(
                "observe", mode="text", include_ui_tree=True, include_ocr=True
            )
        finally:
            await sess.close()

        tree_ids = {el["id"] for el in payload["ui_tree"]}
        assert {el["id"] for el in payload["ui_summary"]} <= tree_ids
        assert all(set(el) == {"id"} for el in payload["ui_summary"]), "bodies live in ui_tree"
        assert all(set(el) == {"id"} for el in payload["ui_diff"]["added"])
        assert all(set(line) == {"text"} for line in payload["ocr_diff"]["added"])
        # the full OCR list is present, so the diff only names the added lines
        assert {line["text"] for line in payload["ocr"]} >= {
            line["text"] for line in payload["ocr_diff"]["added"]
        }
        # text_summary still spells out the top elements for a text-first agent
        assert "Farbe 1: Schwarz" in payload["text_summary"]

    asyncio.run(_run())


def test_changed_elements_report_only_the_fields_that_changed():
    async def _run():
        sess, ws = _session()
        try:
            await sess.call("observe", mode="text")
            ws.elements = [el for el in _elements(colour="Grün") if el["id"] != "c40"]
            ws.elements.append(
                {"id": "c41", "role": "ListItem", "title": "Farbe 41: Blau", "value": "#4180ff",
                 "x": 700, "y": 400, "w": 32, "h": 30, "patterns": ["invoke", "select"]}
            )
            ws.ocr_lines = _ocr_lines(suffix=" geändert")
            payload = await sess.call("observe", mode="text")
        finally:
            await sess.close()

        changed = payload["ui_diff"]["changed"]
        assert [entry["id"] for entry in changed] == ["c1"]
        entry = changed[0]
        assert set(entry) == {"id", "title", "fields"}
        assert entry["title"] == "Farbe 1: Grün"
        assert entry["fields"] == {"title": ["Farbe 1: Schwarz", "Farbe 1: Grün"]}
        assert payload["ui_diff"]["removed"] == [{"id": "c40", "title": "Farbe 40: Grau"}]
        assert [el["id"] for el in payload["ui_diff"]["added"]] == ["c41"]

    asyncio.run(_run())


def test_task_history_in_the_payload_is_windowed_but_the_tool_still_lists_all():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess, done=18, open_tasks=2, notes=3)
        try:
            payload = await sess.call("observe", mode="text")
            everything = await sess.call("tasks")
        finally:
            await sess.close()

        assert len(everything) == 21, "freefall_tasks still returns the whole history"
        assert len(payload["tasks"]) == 9, "3 open tasks plus the last 6 done"
        states = [task["state"] for task in payload["tasks"]]
        assert states.count("done") == 6
        assert {task["title"] for task in everything} >= {t["title"] for t in payload["tasks"]}

    asyncio.run(_run())


def test_observe_payload_stays_under_the_measured_budget():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            payload = await sess.call(
                "observe", mode="text", include_ui_tree=True, include_ocr=True
            )
        finally:
            await sess.close()
        size = len(json.dumps(payload).encode())
        # pre-change payload for this same fixture was 41083 B (~10271 est. tokens)
        assert size < 26000, size

    asyncio.run(_run())
