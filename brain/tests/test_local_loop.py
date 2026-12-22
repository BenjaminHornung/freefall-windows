"""High-value behavioral tests for the Local Micro-Planner Fast-Loop."""

from __future__ import annotations

import asyncio
import json
import re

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
            # Enforce the 16-tool MCP invariant (14 core + freefall_say + freefall_run).
            assert len(mcp._tool_manager._tools) == 16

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


def test_local_loop_echopath_zero_llm_fast_path_and_fallback() -> None:
    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=5,
            active_window="Invoices_2026.xlsx - Excel",
            a11y_tree="button#e1 'Apply'",
            a11y_digest="d1",
        )
        plan_calls = 0
        acts: list[list[str]] = []

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.93, ms=20.0)

        async def act_fn(*, lines: list[str], **_kwargs):
            acts.append(lines)
            return [f"{line} (ok)" for line in lines]

        async def replay_hit(*, goal: str, active_window: str, **_kwargs):
            assert goal == "Filter Invoices"
            assert active_window == "Invoices_2026.xlsx - Excel"
            return {
                "ok": True,
                "matched": True,
                "replayed": True,
                "passed": True,
                "macro_id": "m_verified_invoice_filter",
                "steps": 2,
            }

        res = await run_local_microplanner_loop(
            None,
            "Filter Invoices",
            max_steps=4,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
            auto_replay_fn=replay_hit,
        )
        assert res["status"] == "done"
        assert res["action"] == "done"
        assert res["via"] == "echopath"
        assert res["steps_executed"] == 2
        assert len(res["steps"]) == 1
        assert res["steps"][0]["action"] == "macro"
        assert res["steps"][0]["via"] == "echopath"
        assert res["steps"][0]["macro_id"] == "m_verified_invoice_filter"
        assert res["steps"][0]["steps"] == 2
        assert res["steps"][0]["executed"] is True
        assert res["done_verified"] is True
        assert res["macro_id"] == "m_verified_invoice_filter"
        assert plan_calls == 0
        assert res["llm_calls"] == 0
        assert res["plan_ms_total"] == 0.0
        assert res["act_ms_total"] == 0.0
        assert res["verify_ms_total"] == 0.0
        assert res["prompt_chars_avg"] == 0.0
        assert acts == []

        # matched=False falls through cleanly to the local Micro-Planner (step 1).
        async def replay_miss(**_kwargs):
            return {"ok": True, "matched": False, "replayed": False, "reason": "no verified macro matched"}

        async def verify_visual_fn(_assertion: str):
            return {"ok": True, "verdict": "PASS"}

        miss = await run_local_microplanner_loop(
            None,
            "Click Apply",
            max_steps=1,
            done_visual="Applied toast visible",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
            verify_visual_fn=verify_visual_fn,
            auto_replay_fn=replay_miss,
        )
        assert miss["status"] == "done"
        assert miss["via"] == "microplanner"
        assert miss["steps_executed"] == 1
        assert plan_calls == 1
        assert miss["llm_calls"] == 1
        assert miss["plan_ms_total"] == 20.0
        assert miss["act_ms_total"] >= 0.0
        assert miss["verify_ms_total"] >= 0.0
        assert miss["prompt_chars_avg"] > 0
        assert miss["steps"][0]["prompt_chars"] > 0
        assert "verify_ms" in miss["steps"][0]
        assert acts == [["click ui#e1"]]

        # Default callback wires `session.call("macro", subop="auto_replay", goal=...)`.
        class _FakeSession:
            def __init__(self) -> None:
                self.calls: list[tuple[str, dict]] = []

            async def call(self, op: str, **kwargs):
                self.calls.append((op, kwargs))
                if op == "macro":
                    return {"ok": True, "matched": False, "replayed": False}
                raise AssertionError(f"unexpected op {op}")

        sess = _FakeSession()
        default_res = await run_local_microplanner_loop(
            sess,
            "Click Apply",
            max_steps=1,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
        )
        assert sess.calls == [
            (
                "macro",
                {
                    "subop": "auto_replay",
                    "goal": "Click Apply",
                    "process_name": "",
                    "window_title": "Invoices_2026.xlsx - Excel",
                    "ui_epoch": 5,
                    "verify_inline": True,
                },
            )
        ]
        assert default_res["status"] == "completed_steps"
        assert default_res["via"] == "microplanner"

    asyncio.run(_run())


def test_local_loop_echopath_fast_path_runs_done_visual_before_done_verified() -> None:
    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=5,
            active_window="Invoices_2026.xlsx - Excel",
            a11y_tree="button#e1 'Apply'",
            a11y_digest="d1",
            process_name="EXCEL.EXE",
        )
        plan_calls = 0
        replay_calls: list[dict] = []

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.93)

        async def replay_hit(**kwargs):
            replay_calls.append(kwargs)
            return {
                "ok": True,
                "matched": True,
                "replayed": True,
                "passed": True,
                "macro_id": "m_verified_invoice_filter",
                "steps": 3,
            }

        visual_calls: list[str] = []
        visual_passed = True

        async def verify_visual_fn(assertion: str):
            visual_calls.append(assertion)
            return {"ok": visual_passed, "verdict": "PASS" if visual_passed else "FAIL"}

        res = await run_local_microplanner_loop(
            None,
            "Filter Invoices",
            max_steps=4,
            done_visual="Invoices filtered badge visible",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            auto_replay_fn=replay_hit,
            verify_visual_fn=verify_visual_fn,
        )
        assert res["status"] == "done"
        assert res["done_verified"] is True
        assert res["steps_executed"] == 3
        assert len(res["steps"]) == 1
        assert res["steps"][0]["done_check"]["ok"] is True
        assert res["steps"][0]["verify_ms"] >= 0.0
        assert visual_calls == ["Invoices filtered badge visible"]
        assert replay_calls[0]["process_name"] == "EXCEL.EXE"
        assert replay_calls[0]["window_title"] == "Invoices_2026.xlsx - Excel"
        assert replay_calls[0]["ui_epoch"] == 5
        assert replay_calls[0]["verify_inline"] is True
        assert plan_calls == 0

        visual_calls.clear()
        visual_passed = False
        failed = await run_local_microplanner_loop(
            None,
            "Filter Invoices",
            max_steps=4,
            done_visual="Invoices filtered badge visible",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            auto_replay_fn=replay_hit,
            verify_visual_fn=verify_visual_fn,
        )
        assert failed["status"] != "done"
        assert failed["done_verified"] is False
        assert failed["steps_executed"] == 3
        assert failed["steps"][0]["done_check"]["ok"] is False
        assert visual_calls == ["Invoices filtered badge visible"]
        assert plan_calls == 0

        # Dry-run matches must never take the done fast-path.
        async def replay_dry_run(**kwargs):
            return {
                "ok": True,
                "matched": True,
                "replayed": False,
                "passed": True,
                "dry_run": True,
                "macro_id": "m_verified_invoice_filter",
                "steps": 3,
            }

        async def ok_act(*, lines: list[str], **_kwargs):
            return [f"{line} (ok)" for line in lines]

        dry = await run_local_microplanner_loop(
            None,
            "Filter Invoices",
            max_steps=1,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=ok_act,
            auto_replay_fn=replay_dry_run,
        )
        assert dry["via"] == "microplanner"
        assert dry["status"] == "completed_steps"
        assert dry["done_verified"] is False
        assert plan_calls == 1

    asyncio.run(_run())


def test_local_loop_passes_goal_tag_to_act_for_echopath_learning() -> None:
    from freefall.config import Config
    from freefall.server.session import Session

    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=1,
            active_window="Invoices_2026.xlsx - Excel",
            a11y_tree="button#e1 'Apply'",
            a11y_digest="d1",
            process_name="EXCEL.EXE",
        )
        sess = Session(Config(decider="local", log_sessions=False))
        sess.mode = "dry-run"
        act_calls: list[dict] = []

        async def fake_call(op: str, **kwargs):
            if op == "macro":
                return {"ok": True, "matched": False, "replayed": False}
            if op == "act":
                act_calls.append(kwargs)
                return {"results": ["click ui#e1 (ok)"]}
            return await orig_call(op, **kwargs)

        orig_call = sess.call
        sess.call = fake_call  # type: ignore[method-assign]
        res = await run_local_microplanner_loop(
            sess,
            "Filter Invoices",
            max_steps=1,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=lambda **_kw: asyncio.sleep(
                0, result=MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.9)
            ),
        )
        assert res["status"] == "completed_steps"
        assert act_calls and act_calls[0]["goal_tag"] == "Filter Invoices"
        await sess.close()

    asyncio.run(_run())


def test_compact_a11y_for_planner_preserves_ids_trims_titles_and_bounds_tree() -> None:
    from freefall.server.microplanner import compact_a11y_for_planner, extract_allowed_ui_ids

    long_title = "Seitenlayout " + "mit einem sehr langen Titel " * 4
    tree = (
        f"tab#e10 '{long_title}' [10,20,90,24]\n"
        "\n\n"
        "button#e11 'Save' [10,50,80,28]\n"
        "\n\n"
        "edit#e12 'Search' [10,90,180,28]\n"
    )
    out = compact_a11y_for_planner(tree)
    assert extract_allowed_ui_ids(out) == {"e10", "e11", "e12"}
    assert "#e10" in out and "#e11" in out and "#e12" in out
    assert long_title not in out
    assert "..." in out
    assert "\n\n\n" not in out
    for line in out.splitlines():
        if not line:
            continue
        for match in re.finditer(r"'([^']*)'", line):
            assert len(match.group(1)) <= 60
    assert compact_a11y_for_planner(tree, max_chars=0) == ""

    runaway = "\n".join(f"button#e{i} 'Click {i}' [10,{i},80,24]" for i in range(1, 401))
    bounded = compact_a11y_for_planner(runaway, max_chars=500)
    assert 0 < len(bounded) <= 500
    kept_lines = bounded.splitlines()
    assert len(kept_lines) < 400
    for line in kept_lines:
        assert line.startswith("button#e")
        assert line.endswith("]")


def test_local_loop_fast_router_tier1_zero_llm_and_done_visual_guard() -> None:
    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=4,
            active_window="Desktop",
            a11y_tree="button#e1 'System'",
            a11y_digest="d4",
        )
        plan_calls = 0
        act_calls: list[dict] = []
        visual_calls: list[str] = []
        visual_ok = True

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.9)

        async def act_fn(
            *, lines: list[str], base_epoch: int, verify_inline: bool, return_frame: bool
        ):
            act_calls.append(
                {
                    "lines": lines,
                    "base_epoch": base_epoch,
                    "verify_inline": verify_inline,
                    "return_frame": return_frame,
                }
            )
            return [f"{line} (ok)" for line in lines]

        async def verify_visual_fn(assertion: str) -> dict:
            visual_calls.append(assertion)
            return {
                "ok": visual_ok,
                "verdict": "PASS" if visual_ok else "FAIL",
                "available": True,
            }

        res = await run_local_microplanner_loop(
            None,
            "scroll down 600",
            max_steps=4,
            done_visual="content scrolled into view",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
            verify_visual_fn=verify_visual_fn,
        )
        assert res["ok"] is True
        assert res["status"] == "done"
        assert res["action"] == "done"
        assert res["via"] == "fast_router"
        assert res["llm_calls"] == 0
        assert res["steps_executed"] == 1
        assert res["done_verified"] is True
        assert plan_calls == 0
        assert len(act_calls) == 1
        assert act_calls[0]["lines"] == ["scroll down 600"]
        assert res["steps"][0]["action"] == "fast_route"
        assert res["steps"][0]["via"] == "fast_router"
        assert res["steps"][0]["lines"] == ["scroll down 600"]
        assert visual_calls == ["content scrolled into view"]

        # Never claim done_verified=True when done_visual fails.
        visual_ok = False
        visual_calls.clear()
        failed = await run_local_microplanner_loop(
            None,
            "scroll down 600",
            max_steps=4,
            done_visual="content scrolled into view",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
            verify_visual_fn=verify_visual_fn,
        )
        assert failed["status"] == "escalated"
        assert failed["action"] == "escalate_cloud"
        assert failed["via"] == "fast_router"
        assert failed["llm_calls"] == 0
        assert failed["steps_executed"] == 1
        assert failed["done_verified"] is False
        assert failed["reason"] == "done_visual_unverified"
        assert failed["steps"][0]["done_check"]["ok"] is False
        assert visual_calls == ["content scrolled into view"]
        assert plan_calls == 0

    asyncio.run(_run())


@pytest.mark.parametrize("effective", [True, False])
def test_local_loop_fast_router_click_uses_unique_session_element(effective: bool) -> None:
    class _ElementSession:
        def __init__(self) -> None:
            self.ax_queries = 0

        async def _cached_ax_elements(self) -> list[dict]:
            return []

        async def ax_query(self, fresh: bool = False) -> list[dict]:
            self.ax_queries += 1
            return [
                {"id": "e5", "title": "System", "role": "Button", "enabled": True},
                {"id": "e6", "title": "Bluetooth & devices", "role": "Button"},
            ]

    async def _run() -> None:
        sess = _ElementSession()
        acts: list[list[str]] = []

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            return LoopUiSnapshot(
                ui_epoch=2,
                active_window="Settings",
                a11y_tree="button#e5 'System'",
                a11y_digest="d3" if effective and acts else "d2",
            )

        async def act_fn(*, lines: list[str], **_kwargs):
            acts.append(lines)
            return {"results": [f"{line} (ok)" for line in lines]}

        async def plan_fn(**_kwargs):
            raise AssertionError("fast router click must not call the micro-planner")

        res = await run_local_microplanner_loop(
            sess,
            "click System",
            max_steps=3,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
        )
        # A click without any visible effect is executed, but never claimed as done.
        assert res["status"] == ("done" if effective else "escalated")
        assert res["done_verified"] is effective
        assert res["via"] == "fast_router"
        assert res["llm_calls"] == 0
        assert res["steps_executed"] == 1
        assert acts == [["click ui#e5"]]
        assert sess.ax_queries == 1

    asyncio.run(_run())


def test_local_loop_smart_verify_skips_inline_verify_on_uia_progress_and_re_enables_on_stagnation() -> None:
    async def _run() -> None:
        snapshots = [
            LoopUiSnapshot(
                ui_epoch=i,
                active_window=f"Wizard Step {i}",
                a11y_tree=f"button#e{i} 'Next'",
                a11y_digest=f"digest-{i}",
            )
            for i in range(1, 4)
        ]
        snap_idx = 0

        async def advancing_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal snap_idx
            snap = snapshots[min(snap_idx, len(snapshots) - 1)]
            snap_idx += 1
            return snap

        async def plan_fn(*, ui_epoch: int, **_kwargs) -> MicroPlanResult:
            return MicroPlanResult(
                action="batch", lines=[f"click ui#e{ui_epoch}"], confidence=0.9
            )

        progress_acts: list[bool] = []

        async def progress_act(*, lines: list[str], verify_inline: bool, **_kwargs):
            progress_acts.append(verify_inline)
            return [f"{lines[0]} (ok)"]

        progressed = await run_local_microplanner_loop(
            None,
            "Advance two wizard pages",
            max_steps=2,
            smart_verify=True,
            read_state=advancing_state,
            plan_fn=plan_fn,
            act_fn=progress_act,
        )
        assert progressed["status"] == "completed_steps"
        assert progressed["steps_executed"] == 2
        assert progress_acts == [False, False]
        assert progressed["verify_skipped_uia_progressed"] == 2
        assert all(step["smart_verify_skipped"] for step in progressed["steps"])
        assert all(step["uia_progressed"] for step in progressed["steps"])

        # Stagnating UIA: first step skips inline verify, detects no progress,
        # then the next step must re-enable inline verify (and CANDID still blocks).
        frozen = LoopUiSnapshot(
            ui_epoch=1,
            active_window="Frozen App",
            a11y_tree="button#e1 'Apply'",
            a11y_digest="static",
        )
        stagnating_acts: list[bool] = []

        async def stagnating_act(*, lines: list[str], verify_inline: bool, **_kwargs):
            stagnating_acts.append(verify_inline)
            return [f"{lines[0]} (ok)"]

        stagnant = await run_local_microplanner_loop(
            None,
            "Click Apply twice",
            max_steps=2,
            stagnation_limit=3,
            smart_verify=True,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=frozen),
            plan_fn=plan_fn,
            act_fn=stagnating_act,
        )
        assert stagnant["status"] == "completed_steps"
        assert stagnant["steps_executed"] == 2
        assert stagnating_acts == [False, True]
        assert stagnant["verify_skipped_uia_progressed"] == 0
        assert stagnant["steps"][0].get("smart_verify_re_enabled") is True

        # CANDID stagnation still blocks repeated no-ops with smart_verify on.
        stagnating_acts.clear()
        blocked = await run_local_microplanner_loop(
            None,
            "Click Apply twice",
            max_steps=3,
            stagnation_limit=2,
            smart_verify=True,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=frozen),
            plan_fn=plan_fn,
            act_fn=stagnating_act,
        )
        assert blocked["status"] == "stagnated"
        assert blocked["reason"] == "candid_stagnation"
        assert blocked["steps_executed"] == 2
        assert stagnating_acts == [False, True]

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "act_outcome", "changes_state", "status"),
    [
        ("click ui#e1", "(ok)", True, "done"),
        ("click ui#e1", "(ok)", False, "escalated"),
        ("click ui#e1", "(error: not_found: no UIA element)", True, "escalated"),
        ('point "Click Next"', "(pointer error (pace_refused), setup 0 ms)", True, "escalated"),
        # Typed text that only looks like a failure is not one.
        ('type ui#e1 "error: (failed) not_found"', "(ok) [strategy=uia]", True, "done"),
    ],
)
def test_local_loop_planner_done_ends_loop_only_after_a_verified_step(
    line: str, act_outcome: str, changes_state: bool, status: str
) -> None:
    """Without done_visual the loop used to keep clicking after the goal was reached."""

    async def _run() -> None:
        planned = [
            # Below the client default of 0.75: only the per-call override lets it run.
            {"action": "batch", "lines": [line], "confidence": 0.6},
            {"action": "done", "lines": [], "confidence": 0.6, "reason": "goal_reached"},
        ]
        prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            prompts.append(json.loads(request.content)["messages"][1]["content"])
            content = json.dumps(planned[len(prompts) - 1])
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        acted: list[list[str]] = []

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            epoch = len(acted) + 1 if changes_state else 1
            return LoopUiSnapshot(
                ui_epoch=epoch,
                active_window=f"Wizard {epoch}",
                a11y_tree="button#e1 'Next'",
                a11y_digest=f"d{epoch}",
            )

        async def act_fn(*, lines: list[str], **_kwargs) -> list[str]:
            acted.append(lines)
            return [f"{line} {act_outcome}" for line in lines]

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            res = await run_local_microplanner_loop(
                None,
                "Advance the wizard",
                max_steps=5,
                min_confidence=0.5,
                read_state=read_state,
                plan_fn=client.plan,
                act_fn=act_fn,
            )

        assert acted == [[line]]
        assert len(prompts) == 2
        assert res["status"] == status
        assert res["reason"] == ("" if status == "done" else "done_unverified_no_evidence")
        assert res["done_verified"] is (status == "done")
        assert res["done_gate"]["approved"] is (status == "done")

    asyncio.run(_run())
