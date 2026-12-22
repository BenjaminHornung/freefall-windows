"""Semantic dispatch hardening: id scope, duplicate points, OCR expects, UIA snap and recovery."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from freefall.commands import Command, Target, parse_line
from freefall.server import dispatch as dispatch_mod
from freefall.server.dispatch import (
    WireSink,
    _is_duplicate_click_point,
    _resolve_semantic_lookup,
    _semantic_strategies,
    _snap_point_to_uia,
    _wait_expect_outcome_detailed,
)
from freefall.types import Frame


class _Clock:
    def now(self) -> float:
        return time.monotonic()


class _Ring:
    def __init__(self, frame: Frame) -> None:
        self._frame = frame
        self.seq = frame.seq

    def newest(self) -> Frame:
        return self._frame


class _SemanticSession:
    """Minimal session double for driving WireSink._execute_semantic."""

    def __init__(self, *, elements=None, ocr_lines=None, frame_seq: int = 10) -> None:
        self.local = False
        self.mode = "background"
        self.capabilities = set()
        self.clock = _Clock()
        self.acted: list[tuple] = []
        self.cmd_id = "c_test"
        self.frame = Frame(b"", 1024, 768, self.clock.now(), seq=frame_seq)
        self.ring = _Ring(self.frame)
        self.elements = list(elements or [])
        self.ocr_lines = ocr_lines
        self.ocr_calls: list[str | None] = []
        self.pointer_calls: list[bool] = []
        self.ax_queries: list[bool] = []
        self.requested_lines: list[str] = []
        self._last_ax_state_id = None
        self._last_ax_root_hwnd = None

    async def ax_query(self, fresh: bool = False):
        self.ax_queries.append(fresh)
        return {"elements": list(self.elements)}

    async def ocr_query(self, query=None, rect=None):
        self.ocr_calls.append(query)
        lines = self.ocr_lines(query) if callable(self.ocr_lines) else (self.ocr_lines or [])
        return {"lines": list(lines)}

    def pointer(self):
        self.pointer_calls.append(True)
        return None

    async def label(self, text: str) -> None:
        pass

    async def request(self, cmd_id, method, timeout, **payload):
        if method == "computer.commands":
            for item in payload.get("cmds", []):
                self.requested_lines.append(str(item.get("line") or ""))
        return {"ok": True}


def _element(title: str, x: int, y: int, w: int, h: int) -> dict:
    return {
        "id": "e1",
        "role": "Button",
        "title": title,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
    }


def _install_verify(monkeypatch, verified_points: set[tuple[int, int]]) -> list[tuple[int, int]]:
    seen: list[tuple[int, int]] = []

    async def fake_verify(ring, frame, x, y, **kwargs):
        seen.append((x, y))
        ok = (x, y) in verified_points
        return SimpleNamespace(
            verified=ok,
            method="frame" if ok else None,
            detail="" if ok else "no frame change",
        )

    monkeypatch.setattr(dispatch_mod, "verify_click", fake_verify)
    return seen


def test_raw_ui_id_only_uses_uia_and_never_touches_ocr_or_grounder() -> None:
    assert _semantic_strategies(Target("ui_id", "e5")) == ["uia"]
    assert _semantic_strategies(Target("ui", "Save")) == ["uia", "ocr", "ground", "dexter"]

    async def _run() -> None:
        session = _SemanticSession(elements=[])
        resolved = await _resolve_semantic_lookup(session, Target("ui_id", "e5"))
        assert resolved.point is None
        assert resolved.reason_code == "not_found"

        cmd = parse_line("click ui#e5")
        assert isinstance(cmd, Command)
        sink = WireSink(session)
        result = await sink._execute_semantic(cmd, session.frame, local=False)
        assert result.error is not None
        assert result.reason_code == "not_found"
        assert [attempt["strategy"] for attempt in result.attempts] == ["uia"]
        assert session.ocr_calls == []
        assert session.pointer_calls == []
        assert session.requested_lines == []

    asyncio.run(_run())


def test_semantic_skips_duplicate_click_point_after_unverified_uia(monkeypatch) -> None:
    assert _is_duplicate_click_point((404, 198), [(400, 200)]) is True
    assert _is_duplicate_click_point((700, 200), [(400, 200)]) is False
    verified = _install_verify(monkeypatch, set())

    async def _run() -> None:
        session = _SemanticSession(
            elements=[_element("Save", 360, 185, 80, 30)],  # center (400, 200)
            ocr_lines=[{"text": "Save", "x": 400, "y": 190, "w": 8, "h": 16}],  # center (404, 198)
        )
        cmd = parse_line('click ui:"Save"')
        assert isinstance(cmd, Command)
        sink = WireSink(session)
        result = await sink._execute_semantic(cmd, session.frame, local=False)

        assert session.requested_lines == ["click 400 200"], (
            "OCR hit near the same point must not click again"
        )
        assert verified == [(400, 200)]
        skipped = [
            attempt
            for attempt in result.attempts
            if attempt.get("status") == "skipped_duplicate_point"
        ]
        assert len(skipped) == 1
        assert skipped[0]["strategy"] == "ocr"
        assert skipped[0]["point"] == [404, 198]
        assert skipped[0]["detail"] == "same target point already clicked"
        assert result.reason_code == "occluded"

    asyncio.run(_run())


def test_semantic_clicks_distinct_ocr_point_after_unverified_uia(monkeypatch) -> None:
    verified = _install_verify(monkeypatch, {(700, 200)})

    async def _run() -> None:
        session = _SemanticSession(
            elements=[_element("Save", 360, 185, 80, 30)],  # center (400, 200)
            ocr_lines=[{"text": "Save", "x": 696, "y": 190, "w": 8, "h": 20}],  # center (700, 200)
        )
        cmd = parse_line('click ui:"Save"')
        assert isinstance(cmd, Command)
        sink = WireSink(session)
        result = await sink._execute_semantic(cmd, session.frame, local=False)

        assert session.requested_lines == ["click 400 200", "click 700 200"]
        assert verified == [(400, 200), (700, 200)]
        assert result.error is None
        assert result.strategy == "ocr"

    asyncio.run(_run())


def _control(el_id: str, role: str, title: str, box: tuple[int, int, int, int], **extra) -> dict:
    x, y, w, h = box
    return {"id": el_id, "role": role, "title": title, "x": x, "y": y, "w": w, "h": h, **extra}


class _GroundPointer:
    """Pointer double whose local grounder always reports one fixed point."""

    def __init__(self, x: int, y: int) -> None:
        self.ground = self
        self._line = f"click {x} {y}"

    async def point(self, _instruction, *, frames, dispatch):
        await dispatch(self._line)
        return SimpleNamespace(status="done", detail="")


async def _click(session: _SemanticSession, line: str):
    cmd = parse_line(line)
    assert isinstance(cmd, Command)
    return await WireSink(session)._execute_semantic(cmd, session.frame, local=False)


@pytest.mark.parametrize(
    ("point", "elements", "expected"),
    [
        pytest.param(
            (412, 207),
            [
                _control("e1", "ListItem", "Row", (300, 160, 250, 80)),
                _control("e2", "Button", "Bold", (380, 185, 40, 30)),
            ],
            (400, 200, "e2"),
            id="smallest-control-under-the-point",
        ),
        pytest.param(
            (424, 207),
            [_control("e2", "Button", "Bold", (380, 185, 40, 30))],
            (400, 200, "e2"),
            id="near-miss-within-margin",
        ),
        pytest.param(
            (412, 207),
            [
                _control("e1", "Pane", "Canvas", (0, 0, 1000, 700)),
                _control("e2", "Edit", "Document text", (100, 100, 800, 500)),
            ],
            (412, 207, None),
            id="large-containers",
        ),
        pytest.param(
            (412, 207),
            [
                _control("e1", "Edit", "Password", (300, 185, 118, 30), is_password=True),
                _control("e2", "Button", "Reveal", (420, 185, 30, 30)),
            ],
            (412, 207, None),
            id="password-field-next-to-a-button",
        ),
        pytest.param(
            (424, 207),
            [_control("e2", "Button", "Löschen", (380, 185, 40, 30))],
            (424, 207, None),
            id="near-miss-of-a-destructive-button",
        ),
        pytest.param(
            (696, 115),
            [
                _control("e1", "Edit", "Address", (100, 100, 600, 30)),
                _control("e2", "Button", "Bookmark", (702, 100, 30, 30)),
            ],
            (696, 115, None),
            id="oversized-edit-next-to-a-button",
        ),
        pytest.param(
            (412, 207),
            [
                _control("e1", "TreeItem", "Folder", (300, 185, 118, 30)),
                _control("e2", "Button", "More", (418, 185, 30, 30)),
            ],
            (412, 207, None),
            id="unlisted-tree-item-next-to-a-button",
        ),
        pytest.param(
            (424, 207),
            [
                _control("e1", "Document", "Page", (0, 0, 1000, 700), patterns=["value"]),
                _control("e2", "Button", "Bold", (380, 185, 40, 30)),
            ],
            (400, 200, "e2"),
            id="near-miss-inside-a-browser-document",
        ),
    ],
)
def test_snap_point_to_uia_only_moves_onto_the_compact_control_that_was_hit(
    point, elements, expected
) -> None:
    x, y, matched = _snap_point_to_uia(*point, elements)
    assert (x, y, matched and matched["id"]) == expected


def test_semantic_grounder_hit_clicks_center_of_unlabeled_uia_button(monkeypatch) -> None:
    _install_verify(monkeypatch, {(400, 200)})

    async def _run() -> None:
        session = _SemanticSession(elements=[_control("e2", "Button", "", (380, 185, 40, 30))])
        session.pointer = lambda: _GroundPointer(412, 207)
        result = await _click(session, 'click ui:"Fett"')

        assert result.error is None and result.strategy == "ground"
        assert session.requested_lines == ["click 400 200"]
        snapped = result.attempts[-1]["snapped_uia"]
        assert (snapped["id"], snapped["from"], snapped["to"]) == ("e2", [412, 207], [400, 200])
        assert session.ax_queries == [False], "snapping must reuse the elements already queried"

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "reason", "expected_ids"),
    [
        # Umlaut spelling and an extra word: too loose to click, close enough to suggest.
        ('click ui:"Uebersicht anzeigen"', "not_found", ["e7"]),
        ('click ui:"Speichern"', "ambiguous", ["e1", "e2", "e3", "e4", "e5"]),
        ("click ui#e9", "not_found", ["e8", "e7", "e6", "e5", "e4"]),
    ],
)
def test_semantic_failure_reports_closest_uia_controls(line, reason, expected_ids) -> None:
    async def _run() -> None:
        session = _SemanticSession(
            elements=[
                *(_control(f"e{i}", "Button", "Speichern", (i * 60, 20, 50, 30)) for i in range(1, 7)),
                _control("e7", "Button", "Übersicht", (20, 90, 90, 30)),
                _control("e8", "Edit", "PIN", (20, 140, 90, 30), is_password=True, value="4711"),
            ]
        )
        result = await _click(session, line)

        assert session.requested_lines == []
        assert result.reason_code == reason
        assert [candidate["id"] for candidate in result.top_candidates] == expected_ids
        assert set(result.top_candidates[0]) == {"id", "title", "role", "box"}
        assert result.attempts[0]["top_candidates"] == result.top_candidates
        # Only the error text reaches the cloud model through a plain `act` result.
        assert all(f"ui#{el_id} " in result.error for el_id in expected_ids)
        assert "4711" not in str(result)

    asyncio.run(_run())


def test_semantic_click_recovers_german_paraphrase_without_ocr_or_grounder() -> None:
    async def _run() -> None:
        session = _SemanticSession(
            elements=[
                _control("e4", "RadioButton", "Auswahl", (20, 20, 40, 40), patterns=["select"]),
                _control("e5", "RadioButton", "Radierer", (70, 20, 40, 40), patterns=["select"]),
            ]
        )
        session.capabilities = {"ax.act"}
        native: list[tuple[str, str]] = []

        async def ax_act(element_id, action="click", value=None, *, state_id=None):
            native.append((element_id, action))
            # The tree changes between the query and the first action.
            if len(native) == 1:
                return {"ok": False, "stale_state": True}
            return {"ok": True, "readback": "selected"}

        session.ax_act = ax_act
        result = await _click(session, 'click ui:"Auswahl-Werkzeug"')

        assert result.error is None and result.strategy == "uia"
        assert native == [("e4", "select"), ("e4", "select")]
        assert result.attempts[-1]["fuzzy_uia"]["title"] == "Auswahl"
        assert session.ocr_calls == [] and session.pointer_calls == []

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "title"),
    [
        ('click ui:"Löschen-Werkzeug"', "Löschen"),
        # A harmless request must not be stretched onto a destructive control either.
        ('click ui:"Auswahl-Werkzeug"', "Auswahl löschen"),
        # Typing needs the exact field; a paraphrase may point at a button.
        ('type ui:"Suchen-Feld" "abc"', "Suchen"),
    ],
)
def test_semantic_paraphrase_recovery_fails_closed(line, title) -> None:
    async def _run() -> None:
        session = _SemanticSession(elements=[_control("e4", "Button", title, (20, 20, 40, 40))])
        result = await _click(session, line)

        assert result.reason_code == "not_found"
        assert session.requested_lines == []
        assert session.ocr_calls, "the regular OCR/grounder fallback must still run"

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "error"),
    [
        (
            'click ui:"AutoSave"',
            "UIA action timed out (outcome unknown; skipping fallback to avoid duplicate input)",
        ),
        ('type ui:"Search" "abc"', "ax.act timed out"),
    ],
)
def test_uia_timeout_never_repeats_the_action_through_coordinates_or_keyboard(line, error) -> None:
    async def _run() -> None:
        session = _SemanticSession(
            elements=[
                _control("e1", "CheckBox", "AutoSave", (20, 20, 40, 40), patterns=["toggle"]),
                _control("e2", "Edit", "Search", (20, 80, 90, 30), patterns=["value"]),
            ]
        )
        session.capabilities = {"ax.act"}
        native: list[str] = []

        async def ax_act(element_id, action="click", value=None, *, state_id=None):
            native.append(action)
            return {"ok": False, "error": error}

        session.ax_act = ax_act
        result = await _click(session, line)

        assert result.reason_code == "timeout" and error in result.error
        assert len(native) == 1
        assert session.requested_lines == []
        assert session.ocr_calls == [] and session.pointer_calls == []

    asyncio.run(_run())


@pytest.mark.parametrize("focused", [True, False])
def test_focus_line_fails_when_the_window_did_not_reach_the_foreground(focused: bool) -> None:
    async def _run() -> None:
        session = _SemanticSession()

        async def _call(op, **_kwargs):
            assert op == "window"
            return {"ok": True, "data": {"focused": focused, "title": "Editor"}}

        session._call = _call
        result = await WireSink(session).execute(parse_line('focus "Editor"'), session.frame)

        assert (result.error is None) is focused
        assert len(session.acted) == int(focused)

    asyncio.run(_run())


class _ExpectSession:
    def __init__(self, seq: int, responses: list[dict]) -> None:
        self.ring = SimpleNamespace(newest=lambda: SimpleNamespace(seq=seq))
        self.clock = _Clock()
        self.capabilities = {"ocr.query"}
        self._ui_event_seq = 0
        self.responses = list(responses)
        self.ocr_calls: list[str | None] = []

    async def ocr_query(self, query=None, rect=None):
        self.ocr_calls.append(query)
        index = min(len(self.ocr_calls) - 1, len(self.responses) - 1)
        return self.responses[index]


def test_expect_text_repolls_stale_ocr_index_on_static_frame() -> None:
    async def _run() -> None:
        session = _ExpectSession(
            10,
            [
                {"lines": [], "indexed_seq": 9},
                {"lines": [{"text": "Loaded"}], "indexed_seq": 10},
            ],
        )
        cmd = parse_line('expect text:"Loaded" 1000')
        assert isinstance(cmd, Command)
        started = time.monotonic()
        ok, error, _detail = await _wait_expect_outcome_detailed(session, cmd)
        elapsed = time.monotonic() - started

        assert ok is True and error is None
        assert session.ocr_calls == ["Loaded", "Loaded"]
        assert elapsed < 0.8, f"stale OCR index must be repolled, took {elapsed:.3f}s"

    asyncio.run(_run())


def test_expect_text_repolls_unindexed_ocr_for_older_client_on_static_frame() -> None:
    async def _run() -> None:
        session = _ExpectSession(
            10,
            [
                {"lines": []},
                {"lines": [{"text": "Loaded"}]},
            ],
        )
        cmd = parse_line('expect text:"Loaded" 1000')
        assert isinstance(cmd, Command)
        started = time.monotonic()
        ok, error, _detail = await _wait_expect_outcome_detailed(session, cmd)
        elapsed = time.monotonic() - started

        assert ok is True and error is None
        assert session.ocr_calls == ["Loaded", "Loaded"]
        assert elapsed < 0.8, f"older-client OCR recheck took {elapsed:.3f}s"

    asyncio.run(_run())
