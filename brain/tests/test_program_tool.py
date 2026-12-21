"""Tests for the cross-lane freefall_run program tool and act failure context."""
from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from freefall.config import Config
from freefall.mcp import build
from freefall.server.program import ALLOWED_PROGRAM_OPS, run_program
from freefall.server.session import Session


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

    async def _call(self, op: str, **kwargs):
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
