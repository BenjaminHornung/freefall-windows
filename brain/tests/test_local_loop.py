"""High-value behavioral tests for the Local Micro-Planner Fast-Loop."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.mcp import build
from freefall.server.local_loop import LoopUiSnapshot, run_local_microplanner_loop
from freefall.server.microplanner import MicroPlannerClient, MicroPlanResult


def test_local_loop_happy_path_exits_early_on_done_visual() -> None:
    async def _run() -> None:
        snapshots = [
            LoopUiSnapshot(
                ui_epoch=1,
                active_window="Settings",
                a11y_tree="tab#e10 'Export'\nbutton#e11 'Close'",
                a11y_digest="tree-step-1",
            ),
            LoopUiSnapshot(
                ui_epoch=2,
                active_window="Settings - Export",
                a11y_tree="button#e20 'Run Export'\nbutton#e11 'Close'",
                a11y_digest="tree-step-2",
            ),
        ]
        snap_idx = 0
        seen_goals: list[str] = []
        act_calls: list[dict] = []
        visual_checks: list[str] = []

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal snap_idx
            snap = snapshots[min(snap_idx, len(snapshots) - 1)]
            snap_idx += 1
            return snap

        async def plan_fn(*, active_window: str, ui_epoch: int, a11y_tree: str, task_goal: str) -> MicroPlanResult:
            seen_goals.append(task_goal)
            if ui_epoch == 1:
                return MicroPlanResult(action="batch", lines=["click ui#e10"], confidence=0.93, ms=42.0)
            return MicroPlanResult(action="batch", lines=["click ui#e20"], confidence=0.91, ms=38.0)

        async def act_fn(*, lines: list[str], base_epoch: int, verify_inline: bool, return_frame: bool):
            act_calls.append({
                "lines": lines,
                "base_epoch": base_epoch,
                "verify_inline": verify_inline,
                "return_frame": return_frame,
            })
            return {"results": [f"{line} (ok)" for line in lines]}

        async def verify_visual_fn(assertion: str) -> dict:
            visual_checks.append(assertion)
            passed = len(visual_checks) >= 2
            return {"ok": passed, "prob": 0.94 if passed else 0.12, "available": True}

        res = await run_local_microplanner_loop(
            None,
            "Open Export tab and click Run Export",
            max_steps=5,
            done_visual="Export complete badge visible",
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
            verify_visual_fn=verify_visual_fn,
        )

        assert res["ok"] is True
        assert res["loop"] is True
        assert res["status"] == "done"
        assert res["action"] == "done"
        assert res["done_verified"] is True
        assert res["steps_executed"] == 2
        assert len(act_calls) == 2
        assert act_calls[0] == {
            "lines": ["click ui#e10"],
            "base_epoch": 1,
            "verify_inline": True,
            "return_frame": False,
        }
        assert act_calls[1] == {
            "lines": ["click ui#e20"],
            "base_epoch": 2,
            "verify_inline": True,
            "return_frame": False,
        }
        assert visual_checks == ["Export complete badge visible", "Export complete badge visible"]
        # Step 2 prompt must carry compact LocalLSTC progress so the 1.7B planner does not repeat step 1.
        assert "<lstc_state>" not in seen_goals[0]
        assert "<lstc_state>" in seen_goals[1]
        assert "click ui#e10" in seen_goals[1]
        assert len(res["lstc_summary"]["verified_facts"]) == 2

    asyncio.run(_run())


def test_local_loop_fail_closed_escalate_cloud_on_step_2() -> None:
    async def _run() -> None:
        snapshots = [
            LoopUiSnapshot(ui_epoch=3, active_window="Admin", a11y_tree="button#e1 'Settings'", a11y_digest="s1"),
            LoopUiSnapshot(ui_epoch=4, active_window="Admin - Danger", a11y_tree="button#e2 'Delete All'", a11y_digest="s2"),
        ]
        snap_idx = 0
        act_calls: list[list[str]] = []

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal snap_idx
            snap = snapshots[min(snap_idx, len(snapshots) - 1)]
            snap_idx += 1
            return snap

        async def plan_fn(*, active_window: str, ui_epoch: int, a11y_tree: str, task_goal: str) -> MicroPlanResult:
            if ui_epoch == 3:
                return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.92, ms=30.0)
            return MicroPlanResult(
                action="escalate_cloud",
                lines=[],
                confidence=0.0,
                reason="destructive_confirmation_needed",
                ms=25.0,
            )

        async def act_fn(*, lines: list[str], base_epoch: int, verify_inline: bool, return_frame: bool):
            act_calls.append(lines)
            return [f"{line} (ok)" for line in lines]

        res = await run_local_microplanner_loop(
            None,
            "Open Settings and reset workspace",
            max_steps=5,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
        )

        assert res["ok"] is True
        assert res["status"] == "escalated"
        assert res["action"] == "escalate_cloud"
        assert res["reason"] == "destructive_confirmation_needed"
        assert res["steps_executed"] == 1
        assert res["ui_epoch"] == 4
        assert res["active_window"] == "Admin - Danger"
        assert res["done_verified"] is False
        assert res["total_ms"] >= 0.0
        assert len(res["steps"]) == 2
        assert res["steps"][0]["executed"] is True
        assert res["steps"][1]["executed"] is False
        assert act_calls == [["click ui#e1"]]

        # Low confidence below min_confidence also fails closed before executing act.
        low_conf_acts: list[list[str]] = []

        async def low_plan(**_kwargs) -> MicroPlanResult:
            return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.62, ms=20.0)

        async def low_act(*, lines: list[str], **_kwargs):
            low_conf_acts.append(lines)
            return ["should not execute"]

        low_res = await run_local_microplanner_loop(
            None,
            "Click Settings",
            max_steps=3,
            min_confidence=0.80,
            read_state=lambda fresh=True: asyncio.sleep(0, result=snapshots[0]),
            plan_fn=low_plan,
            act_fn=low_act,
        )
        assert low_res["status"] == "escalated"
        assert low_res["action"] == "escalate_cloud"
        assert low_res["reason"] == "low_confidence"
        assert low_res["steps_executed"] == 0
        assert low_conf_acts == []

    asyncio.run(_run())


def test_local_loop_candid_stagnation_aborts_before_max_steps() -> None:
    async def _run() -> None:
        unchanged = LoopUiSnapshot(
            ui_epoch=9,
            active_window="Frozen App",
            a11y_tree="button#e10 'Apply'",
            a11y_digest="static-digest",
        )
        act_calls: list[list[str]] = []
        plan_calls = 0

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            return unchanged

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            return MicroPlanResult(action="batch", lines=["click ui#e10"], confidence=0.90, ms=20.0)

        async def act_fn(*, lines: list[str], **_kwargs):
            act_calls.append(lines)
            return ["click ui#e10 (ok)"]

        res = await run_local_microplanner_loop(
            None,
            "Click Apply until dialog closes",
            max_steps=5,
            stagnation_limit=2,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
        )

        assert res["status"] == "stagnated"
        assert res["action"] == "escalate_cloud"
        assert res["reason"] == "candid_stagnation"
        assert res["steps_executed"] == 2
        assert len(act_calls) == 2
        assert plan_calls == 2
        assert len(res["steps"]) == 2
        assert res["candid_blocked"]["blocked"] is True
        assert res["candid_blocked"]["stagnation_count"] == 2

    asyncio.run(_run())


def test_local_loop_stops_immediately_on_safety_deny_and_paused_interrupt() -> None:
    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=2,
            active_window="Terminal",
            a11y_tree="edit#e1 'Prompt'",
            a11y_digest="term-1",
        )

        # 1) Safety hard deny in act results -> stop immediately without retrying.
        deny_acts = 0

        async def deny_act(**_kwargs):
            nonlocal deny_acts
            deny_acts += 1
            return ['type "sudo rm -rf /" (denied: dangerous shell text)']

        deny_res = await run_local_microplanner_loop(
            None,
            "Run cleanup command",
            max_steps=5,
            read_state=lambda fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=lambda **_kw: asyncio.sleep(
                0,
                result=MicroPlanResult(action="batch", lines=['type "sudo rm -rf /"'], confidence=0.95),
            ),
            act_fn=deny_act,
        )
        assert deny_res["status"] == "escalated"
        assert deny_res["action"] == "escalate_cloud"
        assert "safety_denied" in deny_res["reason"]
        assert deny_acts == 1
        assert deny_res["steps_executed"] == 0

        # 2) Interrupted exception from act -> stop immediately with status="aborted".
        interrupt_acts = 0

        async def interrupt_act(**_kwargs):
            nonlocal interrupt_acts
            interrupt_acts += 1
            raise ValueError("interrupted")

        int_res = await run_local_microplanner_loop(
            None,
            "Click through wizard",
            max_steps=5,
            read_state=lambda fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=lambda **_kw: asyncio.sleep(
                0,
                result=MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.92),
            ),
            act_fn=interrupt_act,
        )
        assert int_res["status"] == "aborted"
        assert int_res["action"] == "escalate_cloud"
        assert int_res["reason"] == "interrupted"
        assert interrupt_acts == 1
        assert int_res["steps_executed"] == 0

        # 3) Paused label returned by act / session -> stop immediately without retrying.
        paused_flag = False
        pause_acts = 0

        async def pause_act(**_kwargs):
            nonlocal paused_flag, pause_acts
            pause_acts += 1
            paused_flag = True
            return {"label": "Paused", "results": []}

        pause_res = await run_local_microplanner_loop(
            None,
            "Fill form",
            max_steps=5,
            read_state=lambda fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=lambda **_kw: asyncio.sleep(
                0,
                result=MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.92),
            ),
            act_fn=pause_act,
            is_paused_fn=lambda: paused_flag,
        )
        assert pause_res["status"] == "aborted"
        assert pause_res["action"] == "escalate_cloud"
        assert pause_res["reason"] == "paused"
        assert pause_acts == 1

    asyncio.run(_run())


def test_local_loop_max_steps_outcomes_and_clamping() -> None:
    async def _run() -> None:
        counter = 0

        async def advancing_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal counter
            counter += 1
            return LoopUiSnapshot(
                ui_epoch=counter,
                active_window=f"Wizard Step {counter}",
                a11y_tree=f"button#e{counter} 'Next'",
                a11y_digest=f"digest-{counter}",
            )

        async def next_plan(*, ui_epoch: int, **_kwargs) -> MicroPlanResult:
            return MicroPlanResult(action="batch", lines=[f"click ui#e{ui_epoch}"], confidence=0.9)

        async def ok_act(*, lines: list[str], **_kwargs):
            return [f"{lines[0]} (ok)"]

        # Without done_visual -> status="completed_steps"
        completed = await run_local_microplanner_loop(
            None,
            "Advance two wizard pages",
            max_steps=2,
            read_state=advancing_state,
            plan_fn=next_plan,
            act_fn=ok_act,
        )
        assert completed["status"] == "completed_steps"
        assert completed["done_verified"] is False
        assert completed["steps_executed"] == 2
        assert completed["max_steps"] == 2

        # With done_visual still False -> status="max_steps"
        unverified = await run_local_microplanner_loop(
            None,
            "Reach Finish screen",
            max_steps=2,
            done_visual="Finish screen visible",
            read_state=advancing_state,
            plan_fn=next_plan,
            act_fn=ok_act,
            verify_visual_fn=lambda _a: asyncio.sleep(0, result={"ok": False, "prob": 0.1}),
        )
        assert unverified["status"] == "max_steps"
        assert unverified["action"] == "escalate_cloud"
        assert unverified["done_verified"] is False
        assert unverified["steps_executed"] == 2

        # max_steps > 10 is clamped to 10
        clamped = await run_local_microplanner_loop(
            None,
            "Clamp check",
            max_steps=25,
            read_state=advancing_state,
            plan_fn=lambda **_kw: asyncio.sleep(
                0,
                result=MicroPlanResult(action="escalate_cloud", reason="stop_early"),
            ),
            act_fn=ok_act,
        )
        assert clamped["max_steps"] == 10

    asyncio.run(_run())


def test_mcp_14_tool_invariant_and_freefall_ui_plan_loop_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.config import Config
    from freefall.server.session import Session

    async def _run() -> None:
        step_elements = [
            [{"id": "e10", "role": "tab", "title": "General", "x": 10, "y": 10, "w": 80, "h": 24}],
            [{"id": "e20", "role": "button", "title": "Save", "x": 10, "y": 60, "w": 80, "h": 28}],
        ]
        current_stage = 0

        def mp_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            user_text = payload["messages"][1]["content"]
            if "button#e20 'Save'" in user_text:
                reply = {"action": "batch", "lines": ["click ui#e20"], "confidence": 0.94}
            else:
                reply = {"action": "batch", "lines": ["click ui#e10"], "confidence": 0.91}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(mp_handler)) as http:
            cfg = Config()
            cfg.microplanner_url = "http://127.0.0.1:8783"
            sess = Session(cfg)
            sess._microplanner = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            sess._microplanner_init = True
            sess._epoch_tracker.record_event({
                "kind": "window_focus",
                "title": "Settings",
                "exe": "settings.exe",
            })

            async def fake_ax_query(*, fresh: bool = False):
                return list(step_elements[min(current_stage, len(step_elements) - 1)])

            monkeypatch.setattr(sess, "ax_query", fake_ax_query)

            act_calls: list[dict] = []
            orig_call = sess.call

            async def spy_call(op, **kwargs):
                nonlocal current_stage
                if op == "act":
                    act_calls.append(kwargs)
                    current_stage += 1
                    sess._epoch_tracker.record_event({
                        "kind": "window_focus",
                        "title": f"Settings - Stage {current_stage}",
                        "exe": "settings.exe",
                    })
                    return {"results": [f"{kwargs['lines'][0]} (ok)"]}
                return await orig_call(op, **kwargs)

            monkeypatch.setattr(sess, "call", spy_call)

            visual_assertions: list[str] = []

            async def fake_verify_visual(assertion: str, *, threshold=None):
                visual_assertions.append(assertion)
                return {"ok": current_stage >= 2, "prob": 0.92 if current_stage >= 2 else 0.1, "available": True}

            monkeypatch.setattr(sess, "verify_visual_assertion", fake_verify_visual)

            mcp = build(sess)
            # Enforce the 14-tool MCP invariant (zero new top-level MCP tools).
            assert len(mcp._tool_manager._tools) == 14

            ui_fn = mcp._tool_manager._tools["freefall_ui"].fn
            res = await ui_fn(
                op="plan",
                query="Open General tab and click Save",
                params={"loop": True, "max_steps": 4, "done_visual": "Saved toast visible"},
            )

            assert res["ok"] is True
            assert res["loop"] is True
            assert res["status"] == "done"
            assert res["done_verified"] is True
            assert res["steps_executed"] == 2
            assert res["max_steps"] == 4
            assert visual_assertions == ["Saved toast visible", "Saved toast visible"]
            assert len(act_calls) == 2
            assert act_calls[0]["lines"] == ["click ui#e10"]
            assert act_calls[0]["verify_inline"] is True
            assert act_calls[0]["return_frame"] is False
            assert act_calls[1]["lines"] == ["click ui#e20"]
            assert act_calls[1]["base_epoch"] > act_calls[0]["base_epoch"]

            # Default loop=False preserves single-step op="plan" behavior untouched.
            single = await ui_fn(op="plan", query="Click Save")
            assert single["ok"] is True
            assert single["action"] == "batch"
            assert single["executed"] is False
            assert "loop" not in single
            assert len(act_calls) == 2

            await sess.close()

    asyncio.run(_run())


def test_local_loop_never_marks_done_verified_after_occluded_step_error():
    async def _run():
        visual_calls = 0

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            return LoopUiSnapshot(
                ui_epoch=1,
                active_window="Mappe1 - Excel",
                a11y_tree="button#e10 'Schnellformatvorlagen' [100,100,140,30]",
                a11y_digest="d1",
            )

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            return MicroPlanResult(
                action="batch",
                lines=["click ui#e10"],
                confidence=0.92,
                available=True,
                ms=12.0,
            )

        async def act_fn(**_kwargs):
            return {"results": ["click ui#e10 (error: occluded: click did not change screen)"]}

        async def verify_visual_fn(_assertion: str):
            nonlocal visual_calls
            visual_calls += 1
            return {"ok": True, "verdict": "PASS"}

        res = await run_local_microplanner_loop(
            None,
            goal="Open Quick Styles gallery",
            max_steps=2,
            done_visual="Quick Styles gallery open",
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
            verify_visual_fn=verify_visual_fn,
        )
        assert res["done_verified"] is False
        assert res["status"] != "done"
        assert visual_calls == 0

    asyncio.run(_run())

