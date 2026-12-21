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
from freefall.mcp import build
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


def _has_empty(value) -> bool:
    if isinstance(value, dict):
        return any(_has_empty(v) for v in value.values()) or not value
    if isinstance(value, list):
        return any(_has_empty(v) for v in value) or not value
    return value is None


def test_observe_detail_levels_and_schema_without_repeating_bodies():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            brief = await sess.call("observe", mode="text")
            normal = await sess.call("observe", mode="text", detail="normal")
            full = await sess.call("observe", mode="text", detail="full")
        finally:
            await sess.close()

        assert PAYLOAD_KEYS - {"ui_diff", "ocr_diff"} <= set(normal), "no core schema key is dropped"
        assert "ui_tree" not in brief and "ui_tree" not in normal
        assert "ui_tree" in full and len(full["ui_tree"]) == full["ui_count"] == 86
        assert len(brief["ui_summary"]) == 8 and len(brief["ocr"]) == 12
        assert len(brief["windows"]) == 3 and brief["focus"] == "Unbenannt - Paint"
        assert len(normal["ui_summary"]) == 32 and len(normal["ocr"]) == 60
        assert len(normal["windows"]) == 6 and normal["focus"] == "Unbenannt - Paint"
        assert brief["ui_summary"] and all("role" in el for el in brief["ui_summary"])
        assert brief["ui_summary"][0]["box"] == [10, 4, 54, 22]
        assert brief["ocr"][0] == {
            "text": "Zeile 1 der Farbpalette",
            "xy": [330, 34],
            "wh": [150, 12],
        }
        assert all(not _has_empty(payload) for payload in (brief, normal, full))
        assert "ui_diff" not in brief and "ocr_diff" not in brief
        tree_ids = {el["id"] for el in full["ui_tree"]}
        assert {el["id"] for el in full["ui_summary"]} <= tree_ids
        assert all(set(el) == {"id"} for el in full["ui_summary"]), "bodies live in ui_tree"
        assert "Farbe 1: Schwarz" in full["text_summary"]

    asyncio.run(_run())


def test_observe_with_tree_and_ocr_ships_each_body_once():
    async def _run():
        sess, ws = _session()
        _seed_tasks(sess)
        try:
            payload = await sess.call(
                "observe", mode="text", include_ui_tree=True, include_ocr=True
            )
            ws.elements = [el for el in _elements(colour="Grün") if el["id"] != "c40"]
            ws.elements.append(
                {"id": "c41", "role": "ListItem", "title": "Farbe 41: Blau", "value": "#4180ff",
                 "x": 700, "y": 400, "w": 32, "h": 30, "patterns": ["invoke", "select"]}
            )
            ws.ocr_lines = _ocr_lines(suffix=" geändert")
            next_payload = await sess.call(
                "observe", mode="text", include_ui_tree=True, include_ocr=True
            )
        finally:
            await sess.close()

        tree_ids = {el["id"] for el in payload["ui_tree"]}
        assert {el["id"] for el in payload["ui_summary"]} <= tree_ids
        assert all(set(el) == {"id"} for el in payload["ui_summary"]), "bodies live in ui_tree"
        assert "ui_diff" not in payload and "ocr_diff" not in payload  # first turn: baseline only
        assert all(set(el) == {"id"} for el in next_payload["ui_diff"]["added"])
        assert next_payload["ui_diff"]["changed"][0]["id"] == "c1"
        assert next_payload["ui_diff"]["removed"] == [{"id": "c40", "title": "Farbe 40: Grau"}]
        assert all(set(line) == {"text"} for line in next_payload["ocr_diff"]["added"])
        assert all(set(line) == {"text"} for line in next_payload["ocr_diff"]["removed"])
        # the full OCR list is present, so the diff only names the added lines
        assert {line["text"] for line in next_payload["ocr"]} >= {
            line["text"] for line in next_payload["ocr_diff"]["added"]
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
        # pre-change payload for this same fixture was 41083 B (~10271 est. tokens);
        # brief default is far smaller, full detail stays well under the old size.
        assert size < 26000, size

    asyncio.run(_run())


class _SessionBridge:
    def __init__(self, session: Session):
        self.session = session

    async def call(self, op, **kwargs):
        return await self.session.call(op, **kwargs)

    async def close(self):
        pass


def _json_bytes(payload) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode())


def test_progressive_detail_levels_measure_smaller_than_the_old_payload():
    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            brief = await sess.call("observe", mode="text")
            normal = await sess.call("observe", mode="text", detail="normal")
            full = await sess.call("observe", mode="text", detail="full")
        finally:
            await sess.close()
        return brief, normal, full

    brief, normal, full = asyncio.run(_run())
    brief_bytes, normal_bytes, full_bytes = map(_json_bytes, (brief, normal, full))
    assert brief_bytes < normal_bytes < full_bytes
    # pre-change compact text payload on the same fixture was 24153 B
    assert brief_bytes < 0.25 * 24153, brief_bytes
    assert normal_bytes < 0.60 * 24153, normal_bytes
    assert full_bytes <= 16958, full_bytes  # old include_ui_tree+include_ocr payload
    assert len(brief["ui_summary"]) == 8 and len(normal["ui_summary"]) == 32
    assert len(full["ui_tree"]) == 86 and len(full["ocr"]) == 60
    assert "ui_diff" not in brief and "ocr_diff" not in brief


def test_observe_mcp_serialization_is_compact_and_sends_startup_once(monkeypatch):
    monkeypatch.setattr(
        "freefall.cli.lane_health",
        lambda cfg, caps=(): {"cdp": "degraded", "mic": "ok", "ocr": "ok"},
    )

    async def _run():
        sess, _ = _session()
        _seed_tasks(sess)
        try:
            fn = build(_SessionBridge(sess))._tool_manager._tools["freefall_observe"].fn
            first = await fn(mode="text")
            second = await fn(mode="text")
        finally:
            await sess.close()
        return first, second

    first, second = asyncio.run(_run())
    text = first[0].text
    parsed = json.loads(text)
    assert text == json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
    assert parsed["startup"] == "lanes ground=off dexter=off cdp=degraded mic=ok ocr=ok"
    assert "voice_events" not in parsed, "no empty event list per observe"
    assert "startup" not in json.loads(second[0].text)
    assert len(text.encode()) < 6000
    assert "jpeg" not in parsed and parsed["image_included"] is False


def test_long_session_history_payload_stops_growing_in_all_observe_modes():
    async def _run(extra_history: int):
        sess, _ = _session()
        for i in range(extra_history):
            task = sess.tasks.add(f"Alte Aufgabe {i}")
            sess.tasks.note("erledigt", task.id)
            sess.tasks.done(task.id)
        _seed_tasks(sess, done=18, open_tasks=2, notes=3)
        try:
            text = await sess.call("observe", mode="text")
            image = await sess.call("observe", mode="image")
            diff = await sess.call("observe", mode="diff")
        finally:
            await sess.close()
        return text, image, diff

    small_text, small_image, small_diff = asyncio.run(_run(0))
    big_text, big_image, big_diff = asyncio.run(_run(160))
    for payload in (small_text, small_image, small_diff, big_text, big_image, big_diff):
        assert len(payload["tasks"]) == 9, "open tasks plus the last 6 done"
        done = [task for task in payload["tasks"] if task["state"] == "done"]
        assert len(done) == 6
        assert all("notes" not in task and task.get("summary") for task in done)
        assert all("\n" not in str(task.get("summary", "")) for task in done)
    for small, big in (
        (small_text, big_text),
        (small_image, big_image),
        (small_diff, big_diff),
    ):
        def shape(payload):
            tasks = [{k: v for k, v in task.items() if k != "task_id"}
                     for task in payload["tasks"]]
            return {**{k: v for k, v in payload.items() if k not in ("timings", "tasks")},
                    "tasks": tasks}

        assert shape(small)["tasks"] == shape(big)["tasks"]
        assert _json_bytes(shape(small)) == _json_bytes(shape(big))
        # the whole payload only differs in timing noise once history is windowed
        assert shape(small) == shape(big)


def test_image_modes_only_when_needed_and_resolution_follows_detail():
    async def _run():
        sess, _ = _session()
        sess.ring.push(Frame(_jpeg(1600, 1200), 1600, 1200, 2.0), seq=2)
        _seed_tasks(sess)
        try:
            text_full = await sess.call("observe", mode="text", detail="full")
            auto_text = await sess.call("observe", mode="auto")
            auto_sparse = None
            brief = await sess.call("observe", mode="image", detail="brief")
            normal = await sess.call("observe", mode="image", detail="normal")
            full = await sess.call("observe", mode="image", detail="full")
            capped = await sess.call("observe", mode="image", max_edge=500)
            ws = sess.ws
            ws.elements = []
            ws.ocr_lines = []
            auto_sparse = await sess.call("observe", mode="auto")
        finally:
            await sess.close()
        return text_full, auto_text, brief, normal, full, capped, auto_sparse

    text_full, auto_text, brief, normal, full, capped, auto_sparse = asyncio.run(_run())
    assert "jpeg" not in text_full and text_full["image_included"] is False
    assert "ui_tree" in text_full and len(text_full["ocr"]) == 60
    assert "jpeg" not in auto_text and auto_text["image_included"] is False
    assert (brief["width"], brief["height"]) == (960, 720)
    assert (normal["width"], normal["height"]) == (1366, 1024)
    assert (full["width"], full["height"]) == (1600, 1200)
    assert (capped["width"], capped["height"]) == (500, 375)
    for payload in (brief, normal, full, capped):
        assert {"width", "height", "full_width", "full_height", "seq", "label",
                "mode", "observe_mode", "image_included", "tasks", "timings"} <= set(payload)
        assert payload["image_included"] is True and payload["jpeg"]
    assert auto_sparse["image_included"] is True and auto_sparse["jpeg"]
    assert max(auto_sparse["width"], auto_sparse["height"]) <= 960


def test_compact_payload_normalizes_exact_ints_and_has_no_nulls_or_empty_lists():
    async def _run():
        sess, ws = _session()
        ws.elements = [
            {"id": "e1", "role": "Button", "title": "Apply", "x": 10.0, "y": 20.0,
             "w": 60.0, "h": 24.0, "patterns": ["invoke"], "value": None},
            {"id": "e2", "role": "", "title": "", "x": 1, "y": 2, "w": 3, "h": 4},
        ]
        ws.ocr_lines = [{"text": "Apply", "x": 12.0, "y": 22.5, "w": 45.0, "h": 18.0}]
        ws.windows = [{"id": 1, "title": "Notepad", "exe": "", "rect": [0.0, 0.0, 320.0, 240.0]}]
        try:
            payload = await sess.call("observe", mode="text")
        finally:
            await sess.close()
        return payload

    payload = asyncio.run(_run())
    assert payload["ui_summary"][0]["box"] == [10, 20, 60, 24]
    assert payload["ui_summary"][1]["box"] == [1, 2, 3, 4]
    assert "title" not in payload["ui_summary"][1] and "role" not in payload["ui_summary"][1]
    assert payload["ocr"][0] == {"text": "Apply", "xy": [12, 22.5], "wh": [45, 18]}
    assert payload["windows"][0] == {"id": 1, "title": "Notepad", "rect": [0, 0, 320, 240]}
    assert payload["focus"] == "Notepad"
    assert not _has_empty(payload)
    assert "null" not in json.dumps(payload)
    assert "[]" not in json.dumps(payload, separators=(",", ":"))
