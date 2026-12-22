"""NOCA-inspired runtime guarantees: state-bound UIA actions + evidence-gated completion."""

from __future__ import annotations

import asyncio
import json
from io import BytesIO

from PIL import Image

from freefall.act.quartz import DryRunBackend
from freefall.commands import parse_line
from freefall.config import Config
from freefall.server.dispatch import SemanticLookup, WireSink
from freefall.server.local_loop import LoopUiSnapshot, run_local_microplanner_loop
from freefall.server.microplanner import MicroPlanResult
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(width: int = 320, height: int = 240, color=(40, 90, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _frame(jpeg: bytes, t: float, width: int = 320, height: int = 240) -> Frame:
    return Frame(jpeg=jpeg, width=width, height=height, t=t, changed=True)


class _NoCapture:
    def stop(self) -> None:
        pass


class _FakeClock:
    def now(self) -> float:
        return 1.0


class _Ws:
    """Minimal remote client double for ax.query/ax.act/computer.commands."""

    def __init__(self, session, provider, ax_act_handler=None, command_handler=None):
        self.session = session
        self.provider = provider
        self.ax_act_handler = ax_act_handler
        self.command_handler = command_handler
        self.commands: list[str] = []
        self.ax_act_calls: list[dict] = []
        self.ax_queries: list[bool] = []
        self.fresh_queries = 0

    async def send(self, payload) -> None:
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind = event["type"]
        data = event["data"]
        if kind == "ax.query":
            fresh = bool(data.get("fresh"))
            if fresh:
                self.fresh_queries += 1
            self.ax_queries.append(fresh)
            elements, state_id = self.provider(fresh)
            await self.session.receive(json.dumps({
                "type": "ax.result",
                "id": "r_ax",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": data["query_id"],
                    "windows": [[0, 0, 320, 240]],
                    "frame": [320, 240],
                    "elements": elements,
                    "state_id": state_id,
                    "root_hwnd": 99,
                },
            }))
        elif kind == "ax.act":
            self.ax_act_calls.append(dict(data))
            result = (
                self.ax_act_handler(data)
                if self.ax_act_handler is not None
                else {"ok": True}
            )
            await self.session.receive(json.dumps({
                "type": "ax.act.result",
                "id": "r_act",
                "session": self.session.id,
                "ts": 1.0,
                "data": {"req_id": data["req_id"], **result},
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


def _remote_session(provider, ax_act_handler=None, command_handler=None):
    sess = Session(Config(decider="local", log_sessions=False))
    ws = _Ws(sess, provider, ax_act_handler, command_handler)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
    sess.approval_mode = "auto"
    sess.capture = _NoCapture()
    sess.ring.push(_frame(_jpeg(), 1.0), seq=1)
    return sess, ws


def _checkbox(title: str = "AutoSave", element_id: str = "e5") -> dict:
    return {
        "id": element_id,
        "role": "CheckBox",
        "title": title,
        "value": "unchecked",
        "x": 20,
        "y": 30,
        "w": 120,
        "h": 28,
        "patterns": ["toggle"],
    }


def test_session_ax_query_state_id_and_ax_act_metadata() -> None:
    async def _run() -> None:
        sess = Session(Config(decider="local", log_sessions=False))
        sess.local = False
        sess.capabilities = {"ax.query", "ax.act"}
        calls: list[tuple[str, dict]] = []

        async def fake_request(key, kind, timeout, **data):
            calls.append((kind, dict(data)))
            if kind == "ax.query":
                return {
                    "elements": [{"id": "e1", "title": "Save"}],
                    "state_id": "st-1",
                    "root_hwnd": 1234,
                    "windows": [],
                    "frame": [320, 240],
                }
            return {
                "ok": True,
                "id": data["id"],
                "action": data["action"],
                "readback": "checked",
                "stale_state": False,
            }

        sess.request = fake_request  # type: ignore[assignment]
        elements = await sess.ax_query(fresh=True)
        assert elements == [{"id": "e1", "title": "Save"}]
        assert sess._last_ax_state_id == "st-1"
        assert sess._last_ax_root_hwnd == 1234

        result = await sess.ax_act("e1", "toggle", state_id="st-1")
        assert result["readback"] == "checked"
        assert result["stale_state"] is False
        act_payload = next(data for kind, data in calls if kind == "ax.act")
        assert act_payload["state_id"] == "st-1"
        assert act_payload["id"] == "e1"
        assert act_payload["action"] == "toggle"

        calls.clear()
        await sess.ax_act("e1", "click")
        act_payload = next(data for kind, data in calls if kind == "ax.act")
        assert "state_id" not in act_payload

        async def dict_live(fresh: bool = False):
            return {"elements": [], "state_id": "st-dict", "root_hwnd": 77}

        sess._ax_query_live = dict_live  # type: ignore[assignment]
        dict_result = await sess.ax_query(fresh=True)
        assert isinstance(dict_result, dict)
        assert dict_result["state_id"] == "st-dict"
        assert sess._last_ax_state_id == "st-dict"

    asyncio.run(_run())


def test_dispatch_raw_ui_id_stale_state_fails_closed_without_retry() -> None:
    async def _run() -> None:
        def provider(fresh: bool):
            return [_checkbox()], "st-1"

        def on_ax_act(data: dict):
            return {
                "ok": False,
                "stale_state": True,
                "error": "stale_state: accessibility tree changed",
            }

        sess, ws = _remote_session(provider, on_ax_act)
        try:
            result = await sess.call("act", lines=["click ui#e5"], wait_change_ms=0)
        finally:
            await sess.close()
        assert len(ws.ax_act_calls) == 1
        assert ws.ax_act_calls[0]["state_id"] == "st-1"
        assert ws.ax_act_calls[0]["action"] == "toggle"
        assert ws.fresh_queries == 0
        assert ws.commands == []
        assert "stale_state" in result[0]
        assert "(ok)" not in result[0]

    asyncio.run(_run())


def test_dispatch_semantic_stale_state_refreshes_once_and_reports_readback() -> None:
    async def _run() -> None:
        def provider(fresh: bool):
            if fresh:
                return [_checkbox(element_id="e9")], "st-2"
            return [_checkbox(element_id="e5")], "st-1"

        calls: list[dict] = []

        def on_ax_act(data: dict):
            calls.append(dict(data))
            if len(calls) == 1:
                return {"ok": False, "stale_state": True, "error": "stale_state: outdated"}
            return {"ok": True, "readback": "checked"}

        sess, ws = _remote_session(provider, on_ax_act)
        try:
            result = await sess.call("act", lines=['click ui:"AutoSave"'], wait_change_ms=0)
        finally:
            await sess.close()
        assert len(calls) == 2
        assert calls[0]["id"] == "e5" and calls[0]["state_id"] == "st-1"
        assert calls[1]["id"] == "e9" and calls[1]["state_id"] == "st-2"
        assert calls[1]["action"] == "toggle"
        assert ws.fresh_queries == 1
        assert "(ok)" in result[0]
        assert "readback=checked" in result[0]

    asyncio.run(_run())


class _ActOnlySession:
    def __init__(self) -> None:
        self.mode = "background"
        self.capabilities = {"ax.act"}
        self.acted: list[tuple] = []
        self.clock = _FakeClock()
        self.calls: list[tuple] = []

    async def ax_act(self, element_id, action="click", value=None, *, state_id=None):
        self.calls.append((element_id, action, value, state_id))
        return {"ok": True, "readback": "Beste Leistung"}


def test_dispatch_supports_set_text_and_range_actions_with_state_id() -> None:
    async def _run() -> None:
        sink = object.__new__(WireSink)
        sink.scripted = False
        session = _ActOnlySession()
        sink.s = session

        type_cmd = parse_line('type ui:"Search" "hello"')
        edit = {
            "id": "e7",
            "role": "Edit",
            "title": "Search",
            "patterns": ["value"],
            "x": 10,
            "y": 10,
            "w": 80,
            "h": 24,
        }
        lookup = SemanticLookup((50, 22), element=edit, uia_action="click", ax_state_id="st-9")
        typed = await sink._try_smart_uia_action(type_cmd, lookup)
        assert typed is not None and typed.error is None
        assert typed.verify_method == "uia_set_text"
        assert getattr(typed, "readback", None) == "Beste Leistung"
        assert session.calls[-1] == ("e7", "set_text", "hello", "st-9")

        slider = {
            "id": "e8",
            "role": "Slider",
            "title": "Volume",
            "patterns": ["increment"],
            "x": 10,
            "y": 10,
            "w": 80,
            "h": 24,
        }
        increment = await sink._try_smart_uia_action(
            parse_line("click ui#e8"),
            SemanticLookup((50, 22), element=slider, uia_action="increment", ax_state_id="st-9"),
        )
        assert increment is not None and increment.error is None
        assert session.calls[-1] == ("e8", "increment", None, "st-9")

    asyncio.run(_run())


def test_unanimous_done_gate_blocks_hallucinated_done_without_evidence() -> None:
    async def _run() -> None:
        snap = LoopUiSnapshot(
            ui_epoch=1,
            active_window="Editor",
            a11y_tree="button#e1 'Save'",
            a11y_digest="d1",
        )
        plan_calls = 0

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            return MicroPlanResult(action="done", reason="I think it is finished", confidence=0.99)

        async def act_fn(**_kwargs):
            raise AssertionError("act must not run for a done proposal")

        res = await run_local_microplanner_loop(
            None,
            "Save document",
            max_steps=3,
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snap),
            plan_fn=plan_fn,
            act_fn=act_fn,
        )
        assert res["status"] == "escalated"
        assert res["reason"] == "done_unverified_no_evidence"
        assert res["done_verified"] is False
        assert res["steps_executed"] == 0
        assert res["done_gate"]["approved"] is False
        assert res["step_ledger"] == []
        assert plan_calls == 1

    asyncio.run(_run())


def test_unanimous_done_gate_approves_done_with_step_or_visual_evidence() -> None:
    async def _run() -> None:
        snaps = [
            LoopUiSnapshot(
                ui_epoch=i,
                active_window=f"Wizard {i}",
                a11y_tree=f"button#e{i} 'Next'",
                a11y_digest=f"d{i}",
            )
            for i in range(1, 4)
        ]
        idx = 0

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal idx
            snap = snaps[min(idx, len(snaps) - 1)]
            idx += 1
            return snap

        plan_calls = 0

        async def plan_fn(**_kwargs) -> MicroPlanResult:
            nonlocal plan_calls
            plan_calls += 1
            if plan_calls == 1:
                return MicroPlanResult(action="batch", lines=["click ui#e1"], confidence=0.9)
            return MicroPlanResult(action="done", confidence=0.99)

        async def act_fn(*, lines, **_kwargs):
            return [f"{line} (ok)" for line in lines]

        res = await run_local_microplanner_loop(
            None,
            "Advance wizard",
            max_steps=3,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
        )
        assert res["status"] == "done"
        assert res["action"] == "done"
        assert res["done_verified"] is True
        assert res["done_gate"]["approved"] is True
        assert res["steps_executed"] == 1
        assert len(res["step_ledger"]) == 1

        async def plan_done(**_kwargs) -> MicroPlanResult:
            return MicroPlanResult(action="done", confidence=0.99)

        async def verify_visual(assertion: str):
            assert assertion == "Saved badge visible"
            return {"ok": True, "verdict": "PASS"}

        visual = await run_local_microplanner_loop(
            None,
            "Save document",
            max_steps=2,
            done_visual="Saved badge visible",
            read_state=lambda *, fresh=True: asyncio.sleep(0, result=snaps[0]),
            plan_fn=plan_done,
            act_fn=act_fn,
            verify_visual_fn=verify_visual,
        )
        assert visual["status"] == "done"
        assert visual["done_verified"] is True
        assert visual["done_gate"]["approved"] is True
        assert visual["done_gate"]["failed_checks"] == []

    asyncio.run(_run())


def test_compact_step_ledger_tracks_multi_step_evidence_and_prompt() -> None:
    async def _run() -> None:
        snapshots = [
            LoopUiSnapshot(
                ui_epoch=i,
                active_window=f"App Step {i}",
                a11y_tree=f"button#e{i} 'Next'",
                a11y_digest=f"d{i}",
            )
            for i in range(1, 5)
        ]
        idx = 0

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            nonlocal idx
            snap = snapshots[min(idx, len(snapshots) - 1)]
            idx += 1
            return snap

        goals: list[str] = []

        async def plan_fn(*, ui_epoch: int, task_goal: str, **_kwargs) -> MicroPlanResult:
            goals.append(task_goal)
            if ui_epoch == 2:
                return MicroPlanResult(
                    action="batch",
                    lines=['type ui:"Password" "hunter2"'],
                    confidence=0.9,
                )
            return MicroPlanResult(
                action="batch",
                lines=[f"click ui#e{ui_epoch}"],
                confidence=0.9,
            )

        async def act_fn(*, lines, **_kwargs):
            return [f"{line} (ok)" for line in lines]

        res = await run_local_microplanner_loop(
            None,
            "Advance app",
            max_steps=3,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
        )
        assert res["status"] == "completed_steps"
        assert res["steps_executed"] == 3
        ledger = res["step_ledger"]
        assert len(ledger) == 3
        assert [entry["step"] for entry in ledger] == [1, 2, 3]
        assert all(entry["via"] == "microplanner" for entry in ledger)
        assert all(entry["ok"] is True for entry in ledger)
        assert all(entry["state"] for entry in ledger)
        assert all(entry["facts"] for entry in ledger)
        assert ledger[0]["evidence_id"] == "obs_e2_s1"
        assert ledger[1]["evidence_id"] == "obs_e3_s2"
        assert len(ledger[0]["action"]) <= 120
        assert "click ui#e1" in ledger[0]["action"]
        assert "hunter2" not in json.dumps(ledger)
        # Compact ledger evidence feeds the next step goal without losing cache-stable LSTC.
        assert ledger[0]["evidence_id"] in goals[1]
        assert "click ui#e1" in goals[1]
        assert "<lstc_state>" in goals[1]
        assert "<lstc_state>" not in goals[0]

    asyncio.run(_run())


def test_single_step_plan_falls_back_to_zero_llm_fast_router_when_offline() -> None:
    async def _run() -> None:
        cfg = Config()
        cfg.microplanner_url = "http://127.0.0.1:18082"
        sess = Session(cfg)
        sess.capabilities = {"ax.query", "ax.act"}
        sess.ax_elements = [
            {
                "id": "e5",
                "role": "Button",
                "title": "Verlauf",
                "description": "HistoryButton",
                "x": 100,
                "y": 50,
                "w": 40,
                "h": 30,
                "patterns": ["invoke"],
                "enabled": True,
            }
        ]

        async def _fake_read_state(*, fresh=False, max_elements=35):
            return {
                "ui_epoch": 3,
                "active_window": "Rechner",
                "a11y_tree": '[e5] button "Verlauf" [invoke]',
            }

        class _OfflineMP:
            async def plan(self, **_kwargs):
                return SimpleNamespace(
                    action="escalate_cloud",
                    lines=[],
                    confidence=0.0,
                    reason="offline",
                    available=False,
                    ms=1.0,
                )

        called_act: list[dict] = []

        async def _fake_call(op, **kwargs):
            if op == "act":
                called_act.append(kwargs)
                return {"ok": True, "results": ["click ui#e5 (ok)"]}
            return await Session.call(sess, op, **kwargs)

        sess._read_microplanner_state = _fake_read_state  # type: ignore[method-assign]
        sess._microplanner = _OfflineMP()
        sess._microplanner_init = True
        sess.call = _fake_call  # type: ignore[method-assign]

        res = await Session.call(
            sess,
            "plan",
            goal="Click Verlauf",
            execute=True,
            use_fast_router=True,
        )
        assert res["ok"] is True
        assert res["via"] == "fast_router"
        assert res["executed"] is True
        assert res["lines"] == ["click ui#e5"]
        assert len(res["step_ledger"]) == 1
        assert res["done_gate"]["approved"] is True
        assert len(called_act) == 1
        await sess.close()

    asyncio.run(_run())



def test_failed_uia_walk_keeps_the_cached_elements():
    async def _run():
        sess = Session(Config(decider="local", log_sessions=False))
        sess.local = False
        sess.capabilities = {"ax.query"}
        cached = [{"id": "e1", "role": "Button", "title": "Save"}]
        sess.ax_elements = list(cached)

        async def _request(*_args, **_kwargs):
            return {"error": "UIA walk failed", "elements": [], "windows": []}

        sess.request = _request  # type: ignore[method-assign]
        assert await sess.ax_query(fresh=True) is None
        assert sess.ax_elements == cached
        await sess.close()

    asyncio.run(_run())
