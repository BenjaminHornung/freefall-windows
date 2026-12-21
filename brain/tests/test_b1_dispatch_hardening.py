"""B1 hardening: raw ui_id scope, duplicate click points, OCR-indexed expect text."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from freefall.commands import Command, Target, parse_line
from freefall.server import dispatch as dispatch_mod
from freefall.server.dispatch import (
    WireSink,
    _is_duplicate_click_point,
    _resolve_semantic_lookup,
    _semantic_strategies,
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
        self.requested_lines: list[str] = []
        self._last_ax_state_id = None
        self._last_ax_root_hwnd = None

    async def ax_query(self, fresh: bool = False):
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
