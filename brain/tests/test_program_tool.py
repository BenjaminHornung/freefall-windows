"""Tests for the cross-lane freefall_run program tool and act failure context."""
from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from freefall.capture.ring import FrameRing
from freefall.config import Config
from freefall.mcp import build
from freefall.point.dexter import PointResult
from freefall.point.grounder import GroundPointer
from freefall.server.program import ALLOWED_PROGRAM_OPS, act_line_error, run_program
from freefall.server.session import Session
from freefall.types import Frame


def _element(index: int, *, actionable: bool = False) -> dict:
    element = {
        "id": f"e{index}",
        "role": "Button" if actionable else "Text",
        "title": f"Control {index}",
        "x": 10,
        "y": 10 + index,
        "w": 80,
        "h": 24,
    }
    if actionable:
        element["patterns"] = ["invoke"]
    return element


class FakeSession:
    def __init__(self, responses: dict[str, list] | None = None):
        self.responses = {
            op: deque(values) for op, values in (responses or {}).items()
        }
        self.calls: list[tuple[str, dict]] = []
        self.state = {"active_window": "Book1 - Excel"}
        self.ax_elements = [_element(i, actionable=(i % 3 == 0)) for i in range(1, 41)]
        self._epoch_tracker = SimpleNamespace(
            foreground_title="Book1 - Excel", foreground_exe="excel.exe"
        )
        self._stop_generation = 0

    def _cached_ax_elements(self) -> list[dict]:
        return list(self.ax_elements)

    async def call(self, op: str, **kwargs):
        self.calls.append((op, kwargs))
        queue = self.responses.get(op)
        if not queue:
            return {"ok": True}
        outcome = queue.popleft() if len(queue) > 1 else queue[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_run_program_batches_multi_lane_happy_path_with_final_state():
    async def _run():
        fake = FakeSession(
            {
                "window": [{"ok": True, "launched": "excel.exe"}],
                "ui": [{"ok": True, "subop": "office", "rows": 3}],
                "act": [["type \"Hello\" (ok)", "press enter (ok)"]],
                "say": [{"ok": True, "text": "Done"}],
            }
        )
        steps = [
            {
                "op": "window",
                "args": {"subop": "launch", "exe": "excel.exe"},
                "label": "Open Excel",
            },
            {
                "op": "ui",
                "args": {"subop": "office", "params": {"subop": "excel_inspect"}},
                "label": "Inspect sheet",
            },
            {
                "op": "act",
                "args": {"lines": ['type "Hello"', "press enter"]},
                "label": "Type and enter",
            },
            {"op": "say", "args": {"text": "Done"}, "label": "Report"},
        ]

        res = await run_program(fake, steps)

        assert res["ok"] is True
        assert res["completed_steps"] == 4
        assert res["total_steps"] == 4
        assert [item["ok"] for item in res["results"]] == [True, True, True, True]
        assert [op for op, _ in fake.calls] == ["window", "ui", "act", "say"]
        assert fake.calls[1][1]["subop"] == "office"
        assert fake.calls[3][1] == {"text": "Done"}
        final_state = res["final_state"]
        assert final_state["active_window"] == "Book1 - Excel"
        assert len(final_state["elements"]) == 25
        assert set(res["timings"]) >= {"total_ms", "steps_ms"}
        assert res["timings"]["total_ms"] >= 0

    asyncio.run(_run())


def test_run_program_on_fail_stop_returns_diagnostic_snapshot():
    async def _run():
        fake = FakeSession(
            {
                "window": [{"ok": True}],
                "act": [
                    [
                        'click ui:"Save" (error: not_found: no Save button)',
                        'type "after" (ok)',
                    ]
                ],
                "say": [{"ok": True}],
            }
        )
        steps = [
            {
                "op": "window",
                "args": {"subop": "focus", "target": "Excel"},
                "label": "Focus Excel",
            },
            {
                "op": "act",
                "args": {"lines": ['click ui:"Save"', 'type "after"']},
                "label": "Click Save",
            },
            {"op": "say", "args": {"text": "Saved"}, "label": "Announce"},
        ]

        res = await run_program(fake, steps)

        assert res["ok"] is False
        assert res["completed_steps"] == 1
        assert res["failed_step_index"] == 1
        assert res["failed_step"]["index"] == 1
        assert res["failed_step"]["op"] == "act"
        assert res["failed_step"]["label"] == "Click Save"
        assert "not_found" in res["failed_step"]["error"]
        assert res["remaining_steps"] == [
            {
                "index": 2,
                "op": "say",
                "label": "Announce",
                "args": {"text": "Saved"},
            }
        ]
        assert [op for op, _ in fake.calls] == ["window", "act"]
        assert len(res["results"]) == 2
        assert res["results"][-1]["ok"] is False
        assert "not_found" in res["results"][-1]["error"]
        state = res["state"]
        assert state["active_window"] == "Book1 - Excel"
        assert len(state["elements"]) == 25
        assert set(res["timings"]) >= {"total_ms", "steps_ms"}

    asyncio.run(_run())


def test_run_program_retry_once_and_skip_continue(monkeypatch):
    async def _run():
        delays: list[float] = []

        async def fake_sleep(delay: float):
            delays.append(delay)

        monkeypatch.setattr("freefall.server.program.asyncio.sleep", fake_sleep)

        retry_fake = FakeSession(
            {
                "window": [
                    RuntimeError("flaky lane"),
                    {"ok": True, "focused": "Excel"},
                ]
            }
        )
        retry_res = await run_program(
            retry_fake,
            [
                {
                    "op": "window",
                    "args": {"subop": "focus", "target": "Excel"},
                    "label": "Focus",
                    "on_fail": "retry",
                }
            ],
        )
        assert retry_res["ok"] is True
        assert retry_res["completed_steps"] == 1
        assert retry_res["results"][0]["ok"] is True
        assert retry_res["results"][0]["attempts"] == 2
        assert [op for op, _ in retry_fake.calls] == ["window", "window"]
        assert delays == [0.12]

        skip_fake = FakeSession(
            {
                "window": [{"ok": True}],
                "say": [{"ok": False, "error": "tts unavailable"}],
                "clipboard": [{"ok": True, "text": "hello"}],
            }
        )
        skip_res = await run_program(
            skip_fake,
            [
                {"op": "window", "args": {"subop": "focus"}, "label": "Focus"},
                {
                    "op": "say",
                    "args": {"text": "hi"},
                    "label": "Say hi",
                    "on_fail": "skip",
                },
                {
                    "op": "clipboard",
                    "args": {"subop": "read"},
                    "label": "Read clipboard",
                },
            ],
        )
        assert skip_res["ok"] is True
        assert skip_res["completed_steps"] == 2
        assert skip_res["total_steps"] == 3
        assert [op for op, _ in skip_fake.calls] == ["window", "say", "clipboard"]
        skipped = [item for item in skip_res["results"] if item.get("skipped_on_fail")]
        assert len(skipped) == 1
        assert skipped[0]["op"] == "say"
        assert skipped[0]["error"] == "tts unavailable"
        assert skip_res["results"][2]["ok"] is True

    asyncio.run(_run())


def test_run_program_rejects_disallowed_or_invalid_steps_before_execution():
    async def _run():
        fake = FakeSession()
        with pytest.raises(ValueError, match="exec_shell"):
            await run_program(
                fake,
                [
                    {"op": "window", "args": {"subop": "list"}},
                    {"op": "exec_shell", "args": {"cmd": "whoami"}},
                ],
            )
        assert fake.calls == []

        with pytest.raises(ValueError, match="max_steps"):
            await run_program(
                fake,
                [
                    {"op": "say", "args": {"text": "a"}},
                    {"op": "say", "args": {"text": "b"}},
                ],
                max_steps=1,
            )
        with pytest.raises(ValueError, match="max_steps=100"):
            await run_program(
                fake, [{"op": "say", "args": {"text": "a"}}] * 101, max_steps=10_000
            )
        with pytest.raises(ValueError, match="on_fail"):
            await run_program(
                fake,
                [{"op": "say", "args": {"text": "a"}, "on_fail": "explode"}],
            )
        with pytest.raises(ValueError, match="return_final"):
            await run_program(
                fake,
                [{"op": "say", "args": {"text": "a"}}],
                return_final="video",
            )
        assert fake.calls == []
        assert ALLOWED_PROGRAM_OPS >= {
            "window",
            "ui",
            "act",
            "browser",
            "point",
            "say",
            "observe",
            "clipboard",
            "read",
        }

    asyncio.run(_run())


def test_act_return_frame_text_failure_includes_failure_context():
    async def _run():
        sess = Session(Config(decider="local", log_sessions=False))
        sess.local = False
        sess.mode = "dry-run"
        sess.state = {"active_window": "Word"}
        sess.ax_elements = [
            _element(i, actionable=(i % 4 == 0)) for i in range(1, 31)
        ]

        class _FakeBrain:
            async def raw(self, lines):
                return ['click ui:"Save" (error: not_found: no Save button)']

        sess.brain = lambda *args, **kwargs: _FakeBrain()  # type: ignore[method-assign]

        async def _no_wait(*args, **kwargs):
            return None

        sess.ring.wait_for = _no_wait  # type: ignore[method-assign]
        orig_call = sess._call

        async def wrapper(op, **kwargs):
            if op == "observe":
                return {"seq": 1, "mode": "text", "frame_size": [800, 600]}
            return await orig_call(op, **kwargs)

        sess._call = wrapper  # type: ignore[method-assign]

        payload = await wrapper(
            "act",
            lines=['click ui:"Save"', 'type "after"'],
            return_frame="text",
            wait_change_ms=0,
        )

        assert isinstance(payload, dict)
        assert payload["results"] == ['click ui:"Save" (error: not_found: no Save button)']
        context = payload["failure_context"]
        assert context["failed_step_index"] == 0
        assert context["remaining_lines"] == ['type "after"']
        assert context["active_window"] == "Word"
        assert len(context["elements"]) == 20

        # Backward compatibility: plain act still returns a list.
        plain = await orig_call(
            "act",
            lines=['click ui:"Save"'],
            wait_change_ms=0,
        )
        assert isinstance(plain, list)
        assert "not_found" in plain[0]
        await sess.close()

    asyncio.run(_run())


def test_freefall_run_mcp_tool_registers_and_forwards_to_bridge():
    class RecordingBridge:
        def __init__(self):
            self.calls: list[tuple[str, dict]] = []

        async def call(self, op, **kwargs):
            self.calls.append((op, kwargs))
            return {"ok": True, "final_state": {"active_window": "Word", "elements": []}}

    async def _run():
        bridge = RecordingBridge()
        mcp = build(bridge)
        tools = mcp._tool_manager._tools
        assert "freefall_run" in tools
        assert len(tools) == 16
        steps = [{"op": "window", "args": {"subop": "launch", "exe": "winword.exe"}}]
        res = await tools["freefall_run"].fn(
            steps=steps, return_final="none", max_steps=8
        )
        assert res["ok"] is True
        assert bridge.calls == [
            (
                "run_program",
                {"steps": steps, "return_final": "none", "max_steps": 8},
            )
        ]
        description = tools["freefall_run"].description or ""
        for lane in (
            "window",
            "ui",
            "act",
            "browser",
            "point",
            "say",
            "observe",
            "clipboard",
        ):
            assert lane in description

    asyncio.run(_run())


def test_freefall_act_mcp_preserves_failure_context_for_frame_modes():
    class RecordingBridge:
        async def call(self, op, **kwargs):
            return {
                "results": ['click ui:"Save" (error: not_found)'],
                "frame": {"seq": 1, "mode": "text"},
                "timings": {"total_ms": 1.0},
                "failure_context": {
                    "failed_step_index": 0,
                    "remaining_lines": ['type "after"'],
                    "active_window": "Word",
                    "elements": [],
                },
            }

    async def _run():
        mcp = build(RecordingBridge())
        content = await mcp._tool_manager._tools["freefall_act"].fn(
            lines=['click ui:"Save"', 'type "after"'], return_frame="text"
        )
        payload = json.loads(content[0].text)
        assert payload["failure_context"]["failed_step_index"] == 0
        assert payload["failure_context"]["remaining_lines"] == ['type "after"']

    asyncio.run(_run())


def test_run_program_accepts_mcp_op_spelling_on_a_real_session():
    """MCP callers name the sub-operation `op`, which `Session._call` reserves."""

    async def _run():
        sess = Session(Config(decider="local", log_sessions=False))
        sess.mode = "drive"
        focused: list[str] = []
        office: list[tuple[str, dict]] = []

        async def _window_op(op, **kwargs):
            focused.append(f"{op}:{kwargs['target']}")
            return {"ok": True, "focused": True}

        def _execute(op, **kwargs):
            office.append((op, kwargs))
            return {"ok": True, "op": op}

        sess._local_window_op = _window_op  # type: ignore[method-assign]
        sess._office_com = SimpleNamespace(execute=_execute)
        write = {"start_cell": "A1", "rows": [["Repo", "Stars"]]}

        res = await run_program(
            sess,
            [
                {"op": "window", "args": {"op": "focus", "target": "Firefox"}},
                {
                    "op": "ui",
                    "args": {"op": "office", "params": {"op": "excel_write_range", **write}},
                },
                {"op": "office", "args": {"subop": "excel_write_range", **write}},
                {"op": "office", "args": {"op": "excel_write_range", **write}},
                {"op": "office", "args": {"params": {"subop": "excel_write_range", **write}}},
            ],
            return_final="none",
        )

        assert [step.get("error") for step in res["results"]] == [None] * 5
        assert res["ok"] is True
        assert focused == ["focus:Firefox"]
        assert office == [("excel_write_range", write)] * 4
        await sess.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("subop", "reply", "act_runs"),
    [
        # Native client shape: the request succeeded but another window stayed in front.
        ("focus", {"ok": True, "error": "", "data": {"title": "Firefox", "focused": False}}, False),
        ("focus", {"ok": True, "focused": False}, False),
        ("focus", {"ok": False, "error": "window.op timed out"}, False),
        ("launch", {"ok": False, "error": "executable not found"}, False),
        ("focus", {"ok": True, "error": "", "data": {"title": "Firefox", "focused": True}}, True),
        # `list` reports unfocused windows as plain data, not as a failure.
        ("list", {"ok": True, "focused": False}, True),
    ],
)
def test_run_program_stops_before_typing_into_the_wrong_window(subop, reply, act_runs):
    async def _run():
        fake = FakeSession({"window": [reply], "act": [["press ctrl+t (ok)"]]})
        res = await run_program(
            fake,
            [
                {"op": "window", "args": {"op": subop, "target": "Firefox"}},
                {"op": "act", "args": {"lines": ["press ctrl+t"]}},
            ],
            return_final="none",
        )
        assert [op for op, _ in fake.calls] == (["window", "act"] if act_runs else ["window"])
        assert res["ok"] is act_runs
        if not act_runs:
            assert res["failed_step_index"] == 0
            assert res["failed_step"]["error"]

    asyncio.run(_run())


@pytest.mark.parametrize("zoom", [True, False])
def test_point_response_reports_the_real_grounder_cascade(zoom):
    """Covers both callers: the MCP tool and a `freefall_run` point step."""
    buf = BytesIO()
    Image.new("RGB", (640, 480), (40, 90, 180)).save(buf, "JPEG")

    def _ground(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        image = Image.open(BytesIO(base64.b64decode(body["image_jpeg_b64"])))
        if image.width == 640:
            decision = "zoom" if zoom else "accept"
            return httpx.Response(
                200,
                json={"found": True, "x": 320, "y": 240, "confidence": 0.6, "pace_decision": decision},
            )
        # The second stage sees the crop and confirms its centre.
        return httpx.Response(
            200,
            json={"found": True, "x": image.width // 2, "y": image.height // 2, "confidence": 0.9},
        )

    async def _run():
        sess = Session(Config(decider="local", log_sessions=False))
        sess.local = False
        pointer = GroundPointer(
            "http://127.0.0.1:8771",
            client=httpx.AsyncClient(transport=httpx.MockTransport(_ground)),
            cache_enabled=False,
            cascade_enabled=True,
        )
        sess.pointer = lambda: pointer  # type: ignore[method-assign]

        async def _acked(*_args, **_kwargs):
            return {"ok": True}

        sess.request = _acked  # type: ignore[method-assign]
        sess.ring.push(Frame(buf.getvalue(), 640, 480, sess.clock.now()), seq=1)

        class LocalBridge:
            async def call(self, op, **kwargs):
                return await sess.call(op, **kwargs)

        tool = build(LocalBridge())._tool_manager._tools["freefall_point"].fn
        direct = await tool(instruction='Click "Save"')
        program = await run_program(
            sess,
            [{"op": "point", "args": {"instruction": 'Click "Save"'}}],
            return_final="none",
        )
        await sess.close()
        return direct, program["results"][0]["result"]

    for response in asyncio.run(_run()):
        assert response["ok"] is True, response
        assert response["lane"] == "ground"
        assert response["latency_ms"] >= 0
        assert response["cascade_stage"] == ("stage1_zoom" if zoom else None)
        assert response["cascade_probes"] == (2 if zoom else None)


def test_stringified_return_frame_reaches_act_as_a_clean_mode():
    class RecordingBridge:
        def __init__(self):
            self.modes: list = []

        async def call(self, op, **kwargs):
            self.modes.append(kwargs["return_frame"])
            return {"results": ["press enter (ok)"], "frame": {"seq": 1}}

    async def _run():
        bridge = RecordingBridge()
        fake = FakeSession({"act": [["press enter (ok)"]]})
        for value in ('"image"', "True", "false", "diff"):
            await build(bridge).call_tool(
                "freefall_act", {"lines": ["press enter"], "return_frame": value}
            )
            await run_program(
                fake,
                [{"op": "act", "args": {"lines": ["press enter"], "return_frame": value}}],
                return_final="none",
            )
        assert bridge.modes == ["image", True, False, "diff"]
        assert [args["return_frame"] for _, args in fake.calls] == bridge.modes

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "failed"),
    [
        ('click text:"Retry (failed)" (ok)', False),
        ('type "status (error 5)" (ok, simulated)', False),
        ('click ui:"Save" (ok) [strategy=uia, attempts=2, readback=Last run (failed)]', False),
        (f'point "Open (error) log" ({PointResult("pressed", "zoom (2 probes)").summary()})', False),
        ('click ui:"Save (ok)" (error: not_found: no match (hint: observe again))', True),
        ('click ui:"Save" (error: timeout) [strategy=uia, readback=Saved (ok)]', True),
        ('type "a" (denied: dangerous shell text)', True),
        (f'point "Save (ok)" ({PointResult("error", "cascade_disagreement").summary()})', True),
        (f'point "Save" ({PointResult("timeout").summary()})', True),
        (f'point "Save" ({PointResult("stopped", "interrupted").summary()})', True),
    ],
)
def test_act_line_error_reads_only_the_closing_status(line, failed):
    assert act_line_error(line) == (line if failed else None)


class _DesktopSession(Session):
    """Real lease, ledger, stop and voice handling with recorded input."""

    def __init__(self):
        super().__init__(Config(decider="local", log_sessions=False))
        self.local = False
        self.mode = "drive"
        self.modes = {"dry-run", "drive"}
        self.consent = True
        self.sent: list[str] = []
        self.on_read = None
        self.on_line = None

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        return []

    async def _local_clipboard_op(self, op, text=None):
        if self.on_read is not None:
            await self.on_read()
        return {"ok": True, "text": ""}

    def brain(self, **_kwargs):
        async def raw(lines):
            for line in lines:
                self.sent.append(line)
                if self.on_line is not None:
                    await self.on_line(line)
            return [f"{line} (ok)" for line in lines]

        return SimpleNamespace(raw=raw)


@pytest.mark.parametrize("on_fail", ["stop", "skip", "retry"])
@pytest.mark.parametrize("moment", ["during_act", "between_steps"])
@pytest.mark.parametrize("source", ["stop", "voice", "steer"])
def test_user_stop_and_voice_end_the_program_whatever_on_fail_says(source, moment, on_fail):
    async def _run():
        sess = _DesktopSession()

        async def interrupt():
            sess.on_read = sess.on_line = None
            if source == "stop":
                await sess.stop()
            elif source == "voice":
                await sess.live_act(["press f5"])
                sess.lease.clear_cooldown()  # The halt must not depend on the short cooldown.
            else:
                await sess.steer("stopp", mode="auto")

        background: list[asyncio.Task] = []

        async def interrupt_running_act(_line):
            background.append(asyncio.create_task(interrupt()))
            await asyncio.Event().wait()

        if moment == "during_act":
            sess.on_line = interrupt_running_act
        else:
            sess.on_read = interrupt
        steps = [
            # A read holds no lease that voice could preempt.
            {"op": "clipboard", "args": {"op": "read"}},
            {"op": "act", "args": {"lines": ["press enter"]}, "on_fail": on_fail},
            {"op": "act", "args": {"lines": ["press delete"]}, "on_fail": on_fail},
        ]
        res = await run_program(sess, steps, return_final="none", yield_on_steer=True)
        await asyncio.gather(*background)

        program_input = [line for line in sess.sent if line != "press f5"]
        assert program_input == (["press enter"] if moment == "during_act" else [])
        assert res["ok"] is False
        assert res["failed_step_index"] == 1
        assert "interrupted" in res["failed_step"]["error"]
        assert res.get("steering") == (["stopp"] if source == "steer" else None)
        await sess.close()

    asyncio.run(_run())


@pytest.mark.parametrize("yield_on_steer", [False, True])
@pytest.mark.parametrize("moment", ["during_act", "between_steps"])
def test_live_correction_reaches_the_host_and_yields_only_on_request(moment, yield_on_steer):
    async def _run():
        sess = _DesktopSession()

        async def correct(*_args):
            sess.on_read = sess.on_line = None
            await sess.steer("Nimm lieber Spalte B", mode="auto")

        if moment == "during_act":
            sess.on_line = correct
        else:
            sess.on_read = correct
        steps = [
            {"op": "clipboard", "args": {"op": "read"}},
            {"op": "act", "args": {"lines": ["press enter"]}, "label": "Confirm"},
            {"op": "act", "args": {"lines": ["press delete"]}, "label": "Clear"},
        ]
        res = await sess.call(
            "run_program", steps=steps, return_final="none", yield_on_steer=yield_on_steer
        )

        assert res["ok"] is True
        assert res["steering"] == ["Nimm lieber Spalte B"]
        assert sess.consume_steering() == []
        done = 3
        if yield_on_steer:
            done = 2 if moment == "during_act" else 1
            assert res["stopped_reason"] == "user_steer"
            assert [step["index"] for step in res["remaining_steps"]] == list(range(done, 3))
            assert res["remaining_steps"][-1]["args"] == {"lines": ["press delete"]}
            assert set(res["state"]) == {"active_window", "elements"}
        else:
            assert "stopped_reason" not in res
        assert res["completed_steps"] == done
        assert sess.sent == ["press enter", "press delete"][: done - 1]
        await sess.close()

    asyncio.run(_run())


def test_only_the_user_can_steer_a_program():
    fake = FakeSession(
        {
            "browser": [{"ok": True, "steering": ["page"], "result": {"steering": ["page"]}}],
            # The final observe takes a correction from the queue like any other observe.
            "observe": [{"seq": 1, "steering": ["user"]}],
        }
    )
    steps = [{"op": "browser", "args": {"op": "evaluate"}}, {"op": "say", "args": {"text": "ok"}}]
    res = asyncio.run(run_program(fake, steps, return_final="image", yield_on_steer=True))
    assert res["completed_steps"] == 2
    assert res["steering"] == ["user"]


def test_run_program_steps_respect_the_voice_cooldown_and_reach_the_ledger():
    async def _run():
        sess = _DesktopSession()
        steps = [
            {"op": "act", "args": {"lines": ["press enter"]}, "on_fail": "skip"},
            {"op": "act", "args": {"lines": ["press tab"]}, "on_fail": "skip"},
        ]
        await sess.live_act(["press f5"])
        blocked = await run_program(sess, steps, return_final="none")
        assert blocked["ok"] is False
        assert blocked["failed_step_index"] == 0
        assert "busy_voice" in blocked["failed_step"]["error"]
        assert sess.sent == ["press f5"]

        sess.lease.clear_cooldown()
        assert (await run_program(sess, steps, return_final="none"))["ok"] is True
        entries, _seq = sess.ledger.read_since(0, sources={"mcp"})
        assert [entry["lines"] for entry in entries if entry["lines"]] == [
            ["press enter"],
            ["press tab"],
        ]
        await sess.close()

    asyncio.run(_run())


def test_act_retry_resumes_at_the_failed_line():
    async def _run():
        lines = ['point "Open"', 'type "42"', 'click ui:"Pay"', "press enter"]
        fake = FakeSession(
            {
                "act": [
                    [
                        # A point line reports the click it made before its own status.
                        "click 10 20 (ok)",
                        'point "Open" (pointer pressed, setup 3 ms)',
                        'type "42" (ok)',
                        'click ui:"Pay" (error: occluded)',
                    ],
                    ['click ui:"Pay" (ok)', "press enter (ok)"],
                ]
            }
        )
        res = await run_program(
            fake, [{"op": "act", "args": {"lines": lines}, "on_fail": "retry"}], return_final="none"
        )
        assert [args["lines"] for _op, args in fake.calls] == [lines, lines[2:]]
        assert res["ok"] is True
        assert res["results"][0]["retried_lines"] == lines[2:]

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("step", "outcome"),
    [
        (
            {"op": "window", "args": {"op": "launch", "exe": "excel.exe"}},
            {"ok": False, "error": "window.op timed out"},
        ),
        # The connection broke, so nobody knows which lines already ran.
        ({"op": "act", "args": {"lines": ["press enter"]}}, RuntimeError("connection lost")),
    ],
    ids=["launch-timeout", "act-unknown-progress"],
)
def test_retry_never_repeats_a_step_that_may_have_run(step, outcome):
    fake = FakeSession({step["op"]: [outcome]})
    res = asyncio.run(run_program(fake, [{**step, "on_fail": "retry"}], return_final="none"))
    assert res["ok"] is False
    assert len(fake.calls) == 1


def test_freefall_run_returns_step_images_as_image_content():
    class ImageBridge:
        async def call(self, op, **kwargs):
            return {
                "ok": True,
                "results": [
                    {"op": "observe", "result": {"seq": 1, "jpeg": "T0JTRVJWRQ=="}},
                    {"op": "act", "result": {"results": ["press a (ok)"], "frame": {"jpeg": "QUNU"}}},
                ],
                "final_state": {"jpeg": "RklOQUw="},
            }

    content = asyncio.run(build(ImageBridge())._tool_manager._tools["freefall_run"].fn(steps=[]))
    images = [item.data for item in content if item.type == "image"]
    assert images == ["T0JTRVJWRQ==", "QUNU", "RklOQUw="]
    assert not any(image in content[0].text for image in images)
    assert json.loads(content[0].text)["results"][0]["result"]["seq"] == 1


class _RepaintOnWaitRing(FrameRing):
    """The app repaints only after the program started to wait for it."""

    def capture(self) -> None:
        self.push(Frame(b"jpeg", 1366, 854, 0.0))

    async def wait_for(self, predicate, timeout, poll=0.015):
        asyncio.get_running_loop().call_soon(self.capture)
        return await super().wait_for(predicate, timeout)


class _PaintingSession(FakeSession):
    """Every step but `act` and `say` also streams one frame that still shows the old screen."""

    def __init__(self):
        super().__init__()
        self.ring = _RepaintOnWaitRing()
        self.ring.capture()

    async def call(self, op: str, **kwargs):
        if op == "observe":
            return {"seq": self.ring.newest().seq}
        if op not in ("act", "say"):
            self.ring.capture()
        return await super().call(op, **kwargs)


_WRITE = {"op": "office", "args": {"subop": "excel_write_range", "start_cell": "A1", "rows": [[1]]}}


@pytest.mark.parametrize(
    ("steps", "waits"),
    [
        ([_WRITE, {"op": "office", "args": {"op": "excel_apply_theme", "theme": "Office"}}], True),
        ([{"op": "window", "args": {"op": "maximize", "target": "Excel"}}], True),
        ([_WRITE, {"op": "say", "args": {"text": "done"}}], True),
        ([_WRITE, {"op": "act", "args": {"lines": ["press ctrl+home"]}}], True),
        ([_WRITE, {"op": "point", "args": {"instruction": "Click the orange swatch"}}], True),
        ([{"op": "ui", "args": {"op": "act", "id": "e3"}}], True),
        ([{"op": "ui", "args": {"op": "macro", "params": {"op": "auto_replay", "goal": "Sort"}}}], True),
        ([{"op": "browser", "args": {"op": "click", "ref": "@e1"}}], True),
        ([{"op": "browser", "args": {"op": "snapshot"}}], False),
        ([{"op": "ui", "args": {"op": "macro", "params": {"op": "list"}}}], False),
        ([{"op": "office", "args": {"subop": "excel_read_range", "cell_range": "A1"}}], False),
        ([{"op": "window", "args": {"op": "list"}}], False),
        ([_WRITE, {"op": "act", "args": {"lines": ["press ctrl+home"], "return_frame": "image"}}], False),
    ],
    ids=[
        "office",
        "window",
        "office-then-say",
        "office-then-blind-act",
        "office-then-point",
        "ui-act",
        "macro-replay",
        "browser-click",
        "browser-snapshot",
        "macro-list",
        "office-read",
        "window-list",
        "office-then-framed-act",
    ],
)
def test_final_image_shows_the_screen_after_the_last_change(steps, waits):
    sess = _PaintingSession()
    res = asyncio.run(run_program(sess, steps, return_final="image"))
    assert res["ok"] is True
    last_old_frame = 1 + sum(step["op"] not in ("act", "say") for step in steps)
    assert res["final_state"]["seq"] == last_old_frame + waits
