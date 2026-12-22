"""S4-D action pipeline: batching, optimistic verify, retry cascade, error hints, ground cache."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

import httpx
import pytest
from PIL import Image

from freefall.act.errors import REASON_HINTS, action_failure, error_message
from freefall.act.quartz import DryRunBackend
from freefall.capture.ring import FrameRing
from freefall.commands import Rejected, parse_line
from freefall.config import Config
from freefall.point.dexter import PointResult
from freefall.point.grounder import GroundPointer
from freefall.point.router import DualLanePointer
from freefall.server import dispatch as dispatch_mod
from freefall.server.local_fast_router import try_fast_route
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(width: int = 320, height: int = 240, color=(40, 90, 180), patch=None) -> bytes:
    image = Image.new("RGB", (width, height), color)
    if patch is not None:
        x0, y0, x1, y1, pcolor = patch
        image.paste(pcolor, (x0, y0, x1, y1))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _frame(jpeg: bytes, t: float, width: int = 320, height: int = 240) -> Frame:
    return Frame(jpeg=jpeg, width=width, height=height, t=t, changed=True)


class _NoCapture:
    def stop(self):
        pass


def _local_session() -> Session:
    sess = Session(Config(decider="local"))
    sess.local = True
    sess.mode = "dry-run"
    sess.modes = {"dry-run"}
    sess.capabilities = set()
    sess.capture = _NoCapture()
    sess.ring.push(_frame(_jpeg(), 1.0), seq=1)
    return sess


class _Ws:
    """Scriptable client double for semantic clicks, frames and error responses."""

    def __init__(self, session, *, elements=None, ocr_lines=None, command_handler=None):
        self.session = session
        self.elements = elements
        self.ocr_lines = ocr_lines
        self.command_handler = command_handler
        self.commands: list[str] = []
        self.ax_queries = 0
        self.ocr_queries = 0

    def _elements(self):
        if callable(self.elements):
            return list(self.elements(self))
        return list(self.elements or [])

    def _ocr(self, query: str):
        if callable(self.ocr_lines):
            return self.ocr_lines(query, self)
        return list(self.ocr_lines or [])

    async def send(self, payload: str):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind = event["type"]
        data = event["data"]
        if kind == "ax.query":
            self.ax_queries += 1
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
                    "lines": self._ocr(str(data.get("query") or "")),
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


def _remote_session(*, elements=None, ocr_lines=None, command_handler=None):
    sess = Session(Config(decider="local"))
    ws = _Ws(sess, elements=elements, ocr_lines=ocr_lines, command_handler=command_handler)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.approval_mode = "auto"
    sess.ring.push(_frame(_jpeg(), 1.0), seq=1)
    return sess, ws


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


class _FakeDexter:
    name = "dexter"

    def __init__(self, line: str):
        self.line = line
        self.calls: list[str] = []

    async def point(self, instruction, *, frames, dispatch, stop_after_press=False, **_kw):
        self.calls.append(str(instruction))
        await dispatch(self.line)
        parts = self.line.split()
        x = int(parts[1]) if len(parts) >= 3 else 0
        y = int(parts[2]) if len(parts) >= 3 else 0
        result = PointResult("pressed", "pressed", lines=[self.line], lane="dexter")
        result.x, result.y = x, y
        return result


class _FakeGrounder:
    name = "ground"

    def __init__(self, *, line: str | None = None, status: str = "done", detail: str = ""):
        self.line = line
        self.status = status
        self.detail = detail
        self.calls: list[str] = []

    async def point(self, instruction, *, frames, dispatch, **_kw):
        self.calls.append(str(instruction))
        if self.line is not None:
            await dispatch(self.line)
        return PointResult(self.status, self.detail, lines=[self.line] if self.line else [], lane="ground")


class _FakePointer:
    name = "auto"

    def __init__(self, *, dexter=None, ground=None):
        self.dexter = dexter
        self.ground = ground


def test_act_batches_click_wait_ui_type_press_in_one_turn_and_reports_steps(monkeypatch):
    recorded: list[DryRunBackend] = []

    def make_backend():
        backend = DryRunBackend()
        recorded.append(backend)
        return backend

    monkeypatch.setattr(dispatch_mod, "DryRunBackend", make_backend)

    async def run():
        sess = _local_session()
        calls = 0

        async def ocr_query(query=None, rect=None):
            nonlocal calls
            calls += 1
            if sess.ring.seq >= 2:
                return {"lines": [{"text": "Saved", "x": 10, "y": 10, "w": 40, "h": 20}]}
            return {"lines": []}

        sess.ocr_query = ocr_query  # type: ignore[assignment]

        async def push_later():
            await asyncio.sleep(0.02)
            sess.ring.push(_frame(_jpeg(patch=(0, 0, 60, 40, (250, 240, 20))), 2.0), seq=2)

        pusher = asyncio.create_task(push_later())
        try:
            result = await sess.call(
                "act",
                lines=[
                    "click 40 40",
                    'wait_ui "Saved" 500',
                    'type "hello"',
                    "press enter",
                ],
                wait_change_ms=0,
            )
        finally:
            pusher.cancel()
            await asyncio.gather(pusher, return_exceptions=True)
            await sess.close()
        return result, recorded[-1]

    result, backend = asyncio.run(run())
    assert [line.split(" (")[0] for line in result] == [
        "click 40 40",
        'wait_ui "Saved" 500',
        'type "hello"',
        "press enter",
    ]
    assert all("(ok" in line for line in result)
    kinds = [event.kind for event in backend.posted]
    assert "mouse_down" in kinds and "unicode" in kinds and "key_down" in kinds
    assert kinds.index("mouse_down") < kinds.index("unicode") < kinds.index("key_down")


def test_act_batch_deny_stops_later_steps_and_keeps_per_step_status():
    async def run():
        sess = _local_session()
        try:
            result = await sess.call(
                "act",
                lines=["click 40 40", 'type "rm -rf /tmp/everything"', "wait 10"],
                wait_change_ms=0,
            )
        finally:
            await sess.close()
        return result

    result = asyncio.run(run())
    assert len(result) == 2
    assert result[0].startswith("click 40 40 (ok")
    assert "denied" in result[1] and "dangerous shell text" in result[1]
    assert not any("wait 10" in item for item in result)


def test_optimistic_verify_uses_ui_only_when_pixel_decode_is_unreadable(monkeypatch):
    from freefall.point import grounder as grounder_mod

    before = _jpeg(320, 240, (40, 90, 180))
    after = _jpeg(320, 240, (40, 90, 180), patch=(130, 90, 190, 150, (250, 250, 250)))

    async def broken_pixel(*_args, **_kwargs):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(grounder_mod, "local_click_region_mad_async", broken_pixel)

    class Ground:
        name = "ground"

        def __init__(self, ring):
            self.ring = ring

        async def point(self, instruction, *, frames, dispatch, **_kw):
            await dispatch("click 160 120")
            await asyncio.sleep(0)
            self.ring.push(_frame(after, 1.1), seq=2)
            result = PointResult("done", lines=["click 160 120"], lane="ground")
            result.x, result.y = 160, 120
            return result

    class Dexter:
        name = "dexter"
        calls = 0

        async def point(self, instruction, *, frames, dispatch, **_kw):
            self.calls += 1
            await dispatch("click 40 50")
            return PointResult("done", lines=["click 40 50"], lane="dexter")

    async def run(ui_changes: bool):
        ring = FrameRing()
        ring.push(_frame(before, 1.0), seq=1)
        ui_calls: list[bool] = []

        async def ui_snapshot(fresh: bool):
            ui_calls.append(fresh)
            return ("after",) if fresh and ui_changes else ("before",)

        dexter = Dexter()
        router = DualLanePointer(
            Ground(ring),
            dexter,
            verify_change=True,
            verify_timeout_s=0.02,
            ui_snapshot_fn=ui_snapshot,
        )
        lines: list[str] = []

        async def dispatch(line: str) -> bool:
            lines.append(line)
            return True

        result = await router.point("Click Save", frames=ring, dispatch=dispatch)
        return result, dexter, ui_calls, lines

    result, dexter, ui_calls, lines = asyncio.run(run(True))
    assert result.lane == "ground" and dexter.calls == 0
    assert ui_calls == [False, True]
    assert result.verify_method == "ui"

    result2, dexter2, ui_calls2, lines2 = asyncio.run(run(False))
    assert result2.lane == "dexter" and dexter2.calls == 1
    assert ui_calls2 == [False, True]
    assert lines2 == ["click 160 120", "click 40 50"]


def test_low_risk_verbs_rely_on_frame_diff_without_ui_snapshot():
    ring = FrameRing()
    ring.push(_frame(_jpeg(), 1.0), seq=1)
    ui_calls: list[bool] = []

    async def ui_snapshot(fresh: bool):
        ui_calls.append(fresh)
        return ("x",)

    class Dexter:
        name = "dexter"

        async def point(self, instruction, *, frames, dispatch, **_kw):
            await dispatch("scroll 160 120 0 300")
            ring.push(_frame(_jpeg(320, 240, (10, 10, 10)), 1.2), seq=2)
            return PointResult("done", lines=["scroll 160 120 0 300"], lane="dexter")

    router = DualLanePointer(None, Dexter(), verify_change=True, ui_snapshot_fn=ui_snapshot)

    async def dispatch(_line):
        return True

    result = asyncio.run(router.point("scroll down", frames=ring, dispatch=dispatch))
    assert result.status == "done"
    assert ui_calls == []
    assert result.verify_method == "frame" and result.verified is True


def test_semantic_click_retry_cascade_uia_then_ocr_wins_without_dexter():
    base = _jpeg(320, 240, (40, 90, 180))
    changed = _jpeg(320, 240, (40, 90, 180), patch=(210, 100, 250, 125, (250, 250, 250)))
    dexter = _FakeDexter("click 60 70")

    def on_command(line: str, count: int, session: Session):
        if count == 1:
            # UIA click landed but changed nothing: pixel verdict unchanged and UI unchanged.
            session.ring.push(_frame(base, 2.0), seq=2)
        elif count == 2:
            session.ring.push(_frame(changed, 3.0), seq=3)
        return True, ""

    async def run():
        sess, ws = _remote_session(
            elements=[_swatch("Save")],
            ocr_lines=[{"text": "Save", "x": 200, "y": 100, "w": 60, "h": 20}],
            command_handler=on_command,
        )
        sess.cfg.pointer = "auto"
        sess.target_app = "Demo"
        sess._pointer = _FakePointer(dexter=dexter)
        try:
            result = await sess.call(
                "act", lines=['click ui:"Save"'], wait_change_ms=0
            )
        finally:
            await sess.close()
        return result, ws

    result, ws = asyncio.run(run())
    assert len(result) == 1
    assert "(ok)" in result[0]
    assert "strategy=ocr" in result[0] and "attempts=2" in result[0]
    assert ws.commands == ["click 90 35", "click 230 110"]
    # Zero-GPU OCR resolves the retry without waking Dexter or thrashing the GPU slot.
    assert dexter.calls == []
    assert ws.ocr_queries >= 1


@pytest.mark.parametrize(
    ("status", "click_line", "expected_commands"),
    [
        ("done", "click 60 70", ["click 60 70", 'type "hello"']),
        ("error", None, []),
        ("timeout", None, []),
        ("impossible", None, []),
    ],
)
def test_failed_point_line_stops_the_act_batch_before_typing(status, click_line, expected_commands):
    async def run():
        sess, ws = _remote_session()
        sess.cfg.pointer = "auto"
        sess.target_app = "Demo"
        sess._pointer = _FakeGrounder(line=click_line, status=status)
        try:
            await sess.call(
                "act", lines=['point "Click the name field"', 'type "hello"'], wait_change_ms=0
            )
        finally:
            await sess.close()
        return ws

    assert asyncio.run(run()).commands == expected_commands


def test_fast_routed_scroll_reaches_the_client_as_a_canonical_scroll():
    async def run():
        sess, ws = _remote_session()
        try:
            result = await sess.call(
                "act", lines=try_fast_route("scroll down 400").lines, wait_change_ms=0
            )
        finally:
            await sess.close()
        return result, ws

    result, ws = asyncio.run(run())
    assert ws.commands == ["scroll 160 120 0 400"]
    assert result == ["scroll down 400 (ok)"]


def test_semantic_click_deny_stops_the_retry_cascade():
    dexter = _FakeDexter("click 60 70")

    def on_command(line: str, count: int, session: Session):
        return False, "denied by gate"

    async def run():
        sess, ws = _remote_session(
            elements=[_swatch("Save")],
            ocr_lines=[{"text": "Save", "x": 200, "y": 100, "w": 60, "h": 20}],
            command_handler=on_command,
        )
        sess.cfg.pointer = "auto"
        sess.target_app = "Demo"
        sess._pointer = _FakePointer(dexter=dexter)
        try:
            result = await sess.call(
                "act", lines=['click ui:"Save"'], wait_change_ms=0
            )
        finally:
            await sess.close()
        return result, ws

    result, ws = asyncio.run(run())
    assert len(ws.commands) == 1
    assert dexter.calls == []
    assert "denied" in result[0].lower() and "hint" in result[0].lower()


def test_semantic_error_codes_and_hints_cover_offscreen_ambiguous_not_found_busy_occluded():
    async def run_case(elements, ocr_lines=None, command_handler=None, pointer=None):
        sess, ws = _remote_session(
            elements=elements, ocr_lines=ocr_lines, command_handler=command_handler
        )
        if pointer is not None:
            sess.cfg.pointer = "auto"
            sess.target_app = "Demo"
            sess._pointer = pointer
        try:
            result = await sess.call("act", lines=['click ui:"Save"'], wait_change_ms=0)
        finally:
            await sess.close()
        return result, ws

    offscreen, ws = asyncio.run(
        run_case([_swatch("Save", x=500, y=20)])
    )
    assert ws.commands == []
    assert "offscreen" in offscreen[0] and "hint" in offscreen[0]

    ambiguous, ws = asyncio.run(
        run_case([_swatch("Save", x=10), _swatch("Save", x=180)])
    )
    assert ws.commands == []
    assert "ambiguous" in ambiguous[0] and "hint" in ambiguous[0]

    not_found, ws = asyncio.run(run_case([]))
    assert "not_found" in not_found[0] and "hint" in not_found[0]

    busy, ws = asyncio.run(
        run_case([], pointer=_FakePointer(ground=_FakeGrounder(status="error", detail="busy")))
    )
    assert ws.commands == []
    assert "busy" in busy[0] and "hint" in busy[0]

    base = _jpeg()

    def unchanged(line, count, session):
        session.ring.push(_frame(base, 2.0), seq=2)
        return True, ""

    occluded, ws = asyncio.run(
        run_case([_swatch("Save")], command_handler=unchanged)
    )
    assert len(ws.commands) == 1
    assert "occluded" in occluded[0] and "hint" in occluded[0]


def test_wait_ui_timeout_and_parser_rejections_include_reason_code_and_hint():
    assert isinstance(parse_line("click 2000 10", width=1280, height=800), Rejected)
    rejected = parse_line("click 2000 10", width=1280, height=800)
    assert "offscreen" in rejected.reason and "hint" in rejected.reason
    timeout_rejected = parse_line("wait 999999")
    assert "timeout" in timeout_rejected.reason and "hint" in timeout_rejected.reason
    for code in REASON_HINTS:
        assert action_failure(code, "detail").message.startswith(code)
        assert "hint" in error_message(code, "detail")

    async def run():
        sess = _local_session()

        async def no_ocr(query=None, rect=None):
            return {"lines": []}

        sess.ocr_query = no_ocr  # type: ignore[assignment]
        try:
            result = await sess.call("act", lines=['wait_ui "Never" 20'], wait_change_ms=0)
        finally:
            await sess.close()
        return result

    result = asyncio.run(run())
    assert "timeout" in result[0] and "hint" in result[0]


def test_ground_cache_hits_invalidates_and_reports_saved_latency():
    requests: list[dict] = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "found": True,
            "x": 25,
            "y": 35,
            "confidence": 0.9,
            "timings": {"total_ms": 42.0},
        })

    now = [100.0]
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    pointer = GroundPointer(
        "http://127.0.0.1:8771",
        client=client,
        cache_ttl_s=2.0,
        now=lambda: now[0],
        window_identity="Word",
    )
    lines: list[str] = []

    async def dispatch(line: str) -> bool:
        lines.append(line)
        return True

    async def run():
        first = await pointer.point("Click Save", frames=_ring(_jpeg()), dispatch=dispatch)
        second = await pointer.point("Click Save", frames=_ring(_jpeg()), dispatch=dispatch)
        stats = pointer.cache_stats()
        # A new frame hash invalidates the cached entry.
        different = await pointer.point(
            "Click Save", frames=_ring(_jpeg(color=(200, 30, 30))), dispatch=dispatch
        )
        # A different target window identity misses too.
        pointer.set_window_identity("Excel")
        other_window = await pointer.point(
            "Click Save", frames=_ring(_jpeg(color=(200, 30, 30))), dispatch=dispatch
        )
        # Same window/frame after the TTL misses.
        now[0] += 2.1
        expired = await pointer.point(
            "Click Save", frames=_ring(_jpeg(color=(200, 30, 30))), dispatch=dispatch
        )
        await pointer.close()
        return first, second, stats, different, other_window, expired

    first, second, stats, different, other_window, expired = asyncio.run(run())
    assert first.status == "done" and first.cache_hit is False
    assert second.status == "done" and second.cache_hit is True
    assert second.cache_saved_ms == 42.0
    assert len(requests) == 4
    assert lines == ["click 25 35"] * 5
    assert stats["hits"] == 1 and stats["misses"] == 1
    assert stats["saved_ms"] == 42.0 and stats["entries"] == 1
    assert different.cache_hit is False and other_window.cache_hit is False
    assert expired.cache_hit is False


def _ring(jpeg: bytes) -> FrameRing:
    ring = FrameRing()
    ring.push(Frame(jpeg=jpeg, width=320, height=240, t=1.0))
    return ring
