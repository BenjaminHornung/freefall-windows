"""Per-action click trace: cheap stage marks, consistent sums, never raises."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from PIL import Image

from freefall import trace as trace_module
from freefall.capture.ring import FrameRing
from freefall.config import Config
from freefall.mcp import build
from freefall.point.dexter import DexterPointer
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 100, 160)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _stage_sum(trace: dict) -> float:
    return round(
        sum(
            value
            for key, value in trace.items()
            if key.endswith("_ms") and key != "total_ms" and isinstance(value, (int, float))
        ),
        1,
    )


class _GroundServer:
    """Loopback /v1/ground double returning dexter-server timings."""

    def __init__(self):
        endpoint = self
        self.connections = 0
        self.requests: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                endpoint.requests.append(self.path)
                payload = json.dumps({"resident": "ground", "lanes": ["ground", "dexter"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                endpoint.requests.append(self.path)
                payload = json.dumps({
                    "found": True,
                    "x": 25,
                    "y": 35,
                    "confidence": 0.9,
                    "timings": {
                        "prep_ms": 1.5,
                        "prefill_ms": 9.25,
                        "decode_ms": 4.0,
                        "total_ms": 14.75,
                        "wake_ms": 0.0,
                    },
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        class Server(ThreadingHTTPServer):
            def get_request(self):
                connection, address = super().get_request()
                endpoint.connections += 1
                return connection, address

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()


class _ClickWs:
    """Client double: acknowledges commands after pushing a changed frame."""

    def __init__(self, session: Session):
        self.session = session

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        if event["type"] != "computer.commands":
            return
        data = event["data"]
        frame = self.session.ring.newest()
        if frame is not None:
            self.session.ring.push(
                Frame(
                    _jpeg(frame.width, frame.height),
                    frame.width,
                    frame.height,
                    self.session.clock.now(),
                    changed=True,
                )
            )
        await self.session.receive(json.dumps({
            "type": "computer.command.results",
            "id": "r_cmd",
            "session": self.session.id,
            "ts": 1.0,
            "data": {
                "results": [
                    {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                    for c in data.get("cmds", [])
                ]
            },
        }))


def test_fake_clock_synthetic_action_has_expected_keys_and_consistent_sums(monkeypatch, caplog):
    now = [100.0]

    def fake_now():
        return now[0]

    def step(ms: float):
        now[0] += ms / 1000.0

    monkeypatch.setattr(trace_module, "perf_now", fake_now)
    caplog.set_level(logging.DEBUG, logger="freefall.trace")
    trace = trace_module.ActionTrace()
    token = trace_module.set_action_trace(trace)
    try:
        trace.note(lane="ground", frame_seq=17, frame_t=1.25)
        step(3.0)
        trace.add_ms("frame_age_ms", 3.0)
        mark = trace.mark()
        step(1.0)
        trace.add_since("prep_ms", mark)
        mark = trace.mark()
        step(25.0)
        trace.add_since("ground_ms", mark)
        trace.note(ground_timings={
            "prep_ms": 2.0,
            "prefill_ms": 9.5,
            "decode_ms": 4.0,
            "total_ms": 15.5,
            "wake_ms": 0.0,
        })
        mark = trace.mark()
        step(4.0)
        trace.add_since("dispatch_ms", mark)
        mark = trace.mark()
        step(6.0)
        trace.add_since("verify_ms", mark)
        mark = trace.mark()
        step(50.0)
        trace.add_since("settle_ms", mark)
        snapshot = trace_module.finish_trace(trace, total_ms=95.0)
    finally:
        trace_module.reset_action_trace(token)

    expected = {
        "lane",
        "frame_seq",
        "frame_t",
        "frame_age_ms",
        "prep_ms",
        "ground_ms",
        "ground_timings",
        "dispatch_ms",
        "verify_ms",
        "settle_ms",
        "other_ms",
        "total_ms",
    }
    assert expected <= set(snapshot)
    assert snapshot["lane"] == "ground"
    assert snapshot["frame_seq"] == 17 and snapshot["frame_t"] == 1.25
    assert snapshot["frame_age_ms"] == 3.0
    assert snapshot["prep_ms"] == 1.0
    assert snapshot["ground_ms"] == 25.0
    assert snapshot["ground_timings"]["prefill_ms"] == 9.5
    assert snapshot["dispatch_ms"] == 4.0
    assert snapshot["verify_ms"] == 6.0
    assert snapshot["settle_ms"] == 50.0
    assert snapshot["other_ms"] == 6.0
    assert snapshot["total_ms"] == 95.0
    assert _stage_sum(snapshot) == snapshot["total_ms"]

    lines = [r for r in caplog.records if "action trace" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.DEBUG
    logged = json.loads(lines[0].getMessage().split(" ", 2)[2])
    assert logged == snapshot


def test_failing_stage_still_yields_a_usable_trace(monkeypatch, caplog):
    calls = 0

    def flaky_clock():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("clock failed")
        return calls * 0.01

    caplog.set_level(logging.DEBUG, logger="freefall.trace")
    trace = trace_module.ActionTrace(now=flaky_clock)
    trace.note(lane="ground", frame_seq=9)
    trace.add_ms("prep_ms", 1.5)
    mark = trace.mark()
    trace.add_since("dispatch_ms", mark)  # clock raises inside the stage
    trace.add_ms("settle_ms", 40.0)
    snapshot = trace_module.finish_trace(trace)

    assert snapshot["lane"] == "ground"
    assert snapshot["frame_seq"] == 9
    assert snapshot["prep_ms"] == 1.5
    assert snapshot["dispatch_ms"] == 0.0
    assert snapshot["verify_ms"] == 0.0
    assert snapshot["settle_ms"] == 40.0
    assert "other_ms" in snapshot and "total_ms" in snapshot
    assert _stage_sum(snapshot) == snapshot["total_ms"]
    assert any("action trace" in record.getMessage() for record in caplog.records)


def test_session_act_adds_trace_ms_and_keeps_existing_keys(monkeypatch, caplog):
    class _NoCapture:
        def stop(self):
            pass

    async def run():
        caplog.set_level(logging.DEBUG, logger="freefall.trace")
        sess = Session(Config(decider="local"))
        sess.local = True
        sess.mode = "dry-run"
        sess.modes = {"dry-run"}
        sess.capabilities = set()
        sess.capture = _NoCapture()
        sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
        try:
            payload = await sess.call(
                "act", lines=["click 10 10"], return_frame=True, wait_change_ms=0
            )
        finally:
            await sess.close()
        return payload

    payload = asyncio.run(run())
    assert {"results", "frame", "timings", "trace_ms"} <= set(payload)
    assert payload["results"] and payload["results"][0].startswith("click 10 10")
    trace = payload["trace_ms"]
    assert trace["frame_seq"] == 1
    assert trace["lane"] == "direct"
    assert {"frame_age_ms", "prep_ms", "dispatch_ms", "verify_ms", "settle_ms", "other_ms", "total_ms"} <= set(trace)
    assert trace["dispatch_ms"] >= 0.0
    assert _stage_sum(trace) == trace["total_ms"]
    assert len([r for r in caplog.records if "action trace" in r.getMessage()]) == 1


def test_real_ground_click_trace_records_http_and_server_timings(caplog):
    server = _GroundServer()
    try:
        async def run():
            caplog.set_level(logging.DEBUG, logger="freefall.trace")
            sample = Image.open(BytesIO(_jpeg(640, 480)))
            buf = BytesIO()
            sample.save(buf, "JPEG", quality=85)
            big_jpeg = buf.getvalue()
            sess = Session(
                Config(decider="local", pointer="auto", ground_url=server.url, dexter_url=""),
                ws=_ClickWs(None),
            )
            sess.ws.session = sess
            try:
                await sess.create({
                    "modes": ["background"],
                    "displays": [],
                    "mode": "background",
                    "target_app": "Notepad",
                })
                if sess._warmup_task is not None:
                    await asyncio.wait_for(sess._warmup_task, 2.0)
                sess.local = False
                sess.mode = "background"
                sess.modes = {"dry-run", "background", "drive"}
                sess.ring.push(Frame(big_jpeg, 640, 480, sess.clock.now()), seq=1)
                payload = await sess.call(
                    "act", lines=['point "Click Save"'], return_frame=False, wait_change_ms=0
                )
            finally:
                await sess.close()
            return payload

        result = asyncio.run(run())
        assert isinstance(result, list)
        assert result[0] == "click 25 35 (ok)"
        assert result[-1].startswith('point "Click Save"')
    finally:
        server.stop()

    lines = [r for r in caplog.records if "action trace" in r.getMessage()]
    assert len(lines) == 1
    trace = json.loads(lines[0].getMessage().split(" ", 2)[2])
    assert trace["lane"] == "ground"
    assert trace["ground_ms"] >= 0.0
    assert trace["ground_timings"] == {
        "prep_ms": 1.5,
        "prefill_ms": 9.25,
        "decode_ms": 4.0,
        "total_ms": 14.75,
        "wake_ms": 0.0,
    }
    assert trace["dispatch_ms"] >= 0.0
    assert trace["verify_ms"] > 0.0
    assert trace["frame_seq"] == 1
    assert _stage_sum(trace) == trace["total_ms"]


def test_ground_http_failure_still_logs_a_usable_trace(caplog):
    async def run():
        ws = _ClickWs(None)
        sess = Session(
            Config(
                decider="local",
                pointer="ground",
                ground_url="http://127.0.0.1:1",
                ground_timeout_s=0.2,
            ),
            ws=ws,
        )
        ws.session = sess
        try:
            await sess.create({
                "modes": ["background"],
                "displays": [],
                "mode": "background",
                "target_app": "Notepad",
            })
            if sess._warmup_task is not None:
                await asyncio.wait_for(sess._warmup_task, 2.0)
            sess.local = False
            sess.mode = "background"
            sess.modes = {"dry-run", "background", "drive"}
            sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
            return await sess.call(
                "act", lines=['point "Click Save"'], return_frame=False, wait_change_ms=0
            )
        finally:
            await sess.close()

    caplog.set_level(logging.DEBUG, logger="freefall.trace")
    result = asyncio.run(run())
    assert isinstance(result, list)
    assert "timeout" in result[-1].lower() or "error" in result[-1].lower()
    lines = [r for r in caplog.records if "action trace" in r.getMessage()]
    assert len(lines) == 1
    trace = json.loads(lines[0].getMessage().split(" ", 2)[2])
    assert trace["lane"] == "ground"
    assert trace["ground_ms"] >= 0.0
    assert "ground_timings" not in trace
    assert _stage_sum(trace) == trace["total_ms"]


def test_trace_inside_budget_has_no_over_budget_marker(caplog):
    caplog.set_level(logging.WARNING, logger="freefall.trace")
    trace = trace_module.ActionTrace()
    trace.add_ms("frame_age_ms", 30.0)
    trace.add_ms("prep_ms", 10.0)
    trace.add_ms("ground_ms", 250.0)
    trace.add_ms("dispatch_ms", 30.0)
    trace.add_ms("settle_ms", 100.0)
    trace.add_ms("verify_ms", 50.0)
    snapshot = trace_module.finish_trace(trace)
    assert "over_budget" not in snapshot
    assert not [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "action trace" in record.getMessage()
    ]


def test_trace_over_budget_marks_exact_stage_and_warns(caplog):
    caplog.set_level(logging.WARNING, logger="freefall.trace")
    trace = trace_module.ActionTrace()
    trace.add_ms("frame_age_ms", 5.0)
    trace.add_ms("prep_ms", 2.0)
    trace.add_ms("ground_ms", 300.0)
    trace.add_ms("dispatch_ms", 4.0)
    trace.add_ms("settle_ms", 40.0)
    trace.add_ms("verify_ms", 10.0)
    snapshot = trace_module.finish_trace(trace)
    assert snapshot["over_budget"] == ["ground_ms"]
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "over budget" in record.getMessage()
    ]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "ground_ms" in message and "300.0" in message and "250.0" in message

    # The derived settle+verify budget marks only that logical stage.
    other = trace_module.ActionTrace()
    other.add_ms("frame_age_ms", 5.0)
    other.add_ms("prep_ms", 2.0)
    other.add_ms("dexter_ms", 100.0)
    other.add_ms("dispatch_ms", 4.0)
    other.add_ms("settle_ms", 100.0)
    other.add_ms("verify_ms", 60.0)
    snapshot2 = trace_module.finish_trace(other)
    assert snapshot2["over_budget"] == ["settle_verify_ms"]


def test_missing_stage_is_not_marked(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="freefall.trace")
    trace = trace_module.ActionTrace()
    trace.note(lane="direct", frame_seq=1)
    trace.add_ms("prep_ms", 2.0)
    snapshot = trace_module.finish_trace(trace)
    assert "ground_ms" not in snapshot and "dexter_ms" not in snapshot
    assert "over_budget" not in snapshot

    # Even a zero budget for an absent stage invents no violation.
    monkeypatch.setattr(trace_module, "STAGE_BUDGETS_MS", {
        "prep_ms": 10.0,
        "ground_ms": 0.0,
        "dexter_ms": 0.0,
        "settle_verify_ms": 0.0,
    })
    snapshot2 = trace_module.finish_trace(trace)
    assert "over_budget" not in snapshot2
    assert not [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "over budget" in record.getMessage()
    ]


def test_dexter_pointer_trace_records_step_count_and_total():
    from test_pointer import dexter, masked_jpeg, ring_with, rows

    steps = [(rows(0.5, 0.5, left=(1, 0, 0, 0)), "complete")]

    async def run():
        lines: list[str] = []

        async def dispatch(line):
            lines.append(line)
            return True

        async with dexter(steps) as (_fake, connect):
            pointer = DexterPointer(
                "ws://127.0.0.1:8770/ws", max_seconds=3, connect=connect
            )
            trace = trace_module.ActionTrace()
            token = trace_module.set_action_trace(trace)
            try:
                result = await pointer.point(
                    "Click A", frames=ring_with(masked_jpeg()), dispatch=dispatch
                )
            finally:
                trace_module.reset_action_trace(token)
            return result, trace, lines

    result, trace, lines = asyncio.run(run())
    assert result.status == "done"
    snapshot = trace_module.finish_trace(trace)
    assert snapshot["lane"] == "dexter"
    assert snapshot["dexter_steps"] == 1
    assert snapshot["dexter_ms"] >= 0.0
    assert snapshot["prep_ms"] >= 0.0
    assert _stage_sum(snapshot) == snapshot["total_ms"]


def test_mcp_act_and_point_preserve_trace_ms_in_return_frame_payloads():
    class Bridge:
        async def call(self, op, **args):
            return {
                "results": ["ok"],
                "frame": {
                    "jpeg": None,
                    "width": 64,
                    "height": 48,
                    "seq": 3,
                },
                "timings": {"total_ms": 12.5},
                "trace_ms": {
                    "lane": "ground",
                    "frame_seq": 3,
                    "dispatch_ms": 2.0,
                    "other_ms": 1.0,
                    "total_ms": 3.0,
                },
            }

        async def close(self):
            pass

    mcp = build(Bridge())

    async def run():
        act = mcp._tool_manager._tools["freefall_act"].fn
        point = mcp._tool_manager._tools["freefall_point"].fn
        act_result = await act(lines=["click 1 2"], return_frame=True)
        point_result = await point(instruction="Click OK", return_frame=True)
        return act_result, point_result

    assert len(mcp._tool_manager._tools) == 14
    act_result, point_result = asyncio.run(run())
    for result in (act_result, point_result):
        payload = json.loads(result[0].text)
        assert payload["results"] == ["ok"]
        assert payload["frame"]["seq"] == 3
        assert payload["timings"]["total_ms"] == 12.5
        assert payload["trace_ms"]["lane"] == "ground"
        assert payload["trace_ms"]["total_ms"] == 3.0
