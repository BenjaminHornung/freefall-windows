"""T07: auto-EchoPath learning and one-call verified auto_replay wiring."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from freefall.config import Config
from freefall.server.echopath import EchoPathStore, WorkflowMacro
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(color: tuple[int, int, int] = (40, 90, 180), w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _FakeBrain:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls: list[list[str]] = []

    async def raw(self, lines: list[str]) -> list[dict]:
        self.calls.append(list(lines))
        if self.responses:
            response = self.responses.pop(0)
            if callable(response):
                return response(lines)
            return response
        return [{"ok": True, "line": line} for line in lines]


class _FakeSession(Session):
    def __init__(
        self,
        store_path: Path,
        *,
        responses=None,
        ui_elements: list[dict] | None = None,
    ):
        super().__init__(Config(decider="local", log_sessions=False))
        self.local = False
        self.capabilities = {"ax.query", "ax.act", "window.op"}
        self.ui_elements = list(ui_elements or [])
        self.ax_elements = list(ui_elements or [])
        self.windows_list = [
            {"id": 1, "title": "Invoices_2026.xlsx - Excel", "exe": "EXCEL.EXE", "rect": [0, 0, 320, 240]}
        ]
        self._fake_brain = _FakeBrain(responses)
        self._echopath = EchoPathStore(store_path)

    def brain(self, *, consume_steer: bool = True):
        return self._fake_brain

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        self.ax_elements = list(self.ui_elements)
        return list(self.ui_elements)

    async def ocr_query(self):
        return {"lines": []}

    async def window_list(self):
        return list(self.windows_list)


def _prepare(sess: _FakeSession, *, exe: str = "EXCEL.EXE", title: str = "Invoices_2026.xlsx - Excel") -> None:
    sess.mode = "drive"
    sess.modes = {"dry-run", "drive"}
    sess.consent = True
    sess._epoch_tracker.foreground_exe = exe
    sess._epoch_tracker.foreground_title = title
    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)


def _invoice_elements() -> list[dict]:
    return [
        {
            "id": "e1",
            "role": "Edit",
            "title": "Search",
            "automation_id": "SearchBox",
            "x": 10,
            "y": 10,
            "w": 120,
            "h": 24,
        },
        {
            "id": "e2",
            "role": "Button",
            "title": "Apply",
            "automation_id": "ApplyBtn",
            "x": 140,
            "y": 10,
            "w": 80,
            "h": 24,
        },
    ]


def _verified_invoice_macro(lifecycle: str = "verified") -> WorkflowMacro:
    return WorkflowMacro(
        macro_id=f"m_{lifecycle}_invoice_filter",
        name="Filter Invoices",
        process_name="EXCEL.EXE",
        preconditions={
            "window_title_substring": "Invoices",
            "required_selectors": [
                {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
                {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
            ],
        },
        steps=[
            {"action": "click", "line": 'click ui:"Search"'},
            {"action": "click", "line": "click ui#ApplyBtn"},
        ],
        lifecycle=lifecycle,  # type: ignore[arg-type]
        success_count=2,
    )


def test_auto_learning_promotes_clean_multi_step_act_batches(tmp_path: Path):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(store_path, ui_elements=_invoice_elements())
        _prepare(sess)
        lines = ['click ui:"Search"', "click ui#ApplyBtn"]

        first = await sess.call("act", lines=lines, goal_tag="Filter Invoices")
        assert isinstance(first, list) and len(first) == 2
        macros = sess._echopath.list_macros()
        assert len(macros) == 1
        macro = macros[0]
        assert macro.lifecycle == "candidate"
        assert macro.success_count == 1
        assert [step["line"] for step in macro.steps] == lines
        selectors = macro.preconditions.get("required_selectors") or []
        assert len(selectors) == 2
        assert all(sel.get("automation_id") for sel in selectors)

        sess._invalidate_ax_cache()  # learning walks the tree again once it is outdated
        await sess.call("act", lines=lines, goal_tag="Filter Invoices")
        reloaded = EchoPathStore(store_path)
        promoted = reloaded.get(macro.macro_id)
        assert promoted is not None
        assert promoted.lifecycle == "verified"
        assert promoted.success_count == 2
        assert len(reloaded.list_macros()) == 1

    asyncio.run(_run())


@pytest.mark.parametrize("uia_tree", ["cached", "walk_failed"])
def test_auto_learning_refuses_recording_when_targeted_element_is_password(
    tmp_path: Path, uia_tree: str
):
    async def _run():
        store_path = tmp_path / "password.json"
        elements = [
            {
                "id": "e1",
                "role": "Edit",
                "title": "Password",
                "automation_id": "PasswordBox",
                "x": 10,
                "y": 10,
                "w": 120,
                "h": 24,
                "is_password": True,
            },
            {
                "id": "e2",
                "role": "Button",
                "title": "Sign in",
                "automation_id": "SignInBtn",
                "x": 140,
                "y": 10,
                "w": 80,
                "h": 24,
            },
        ]
        sess = _FakeSession(store_path, ui_elements=elements)
        _prepare(sess)
        if uia_tree == "walk_failed":

            async def _failed_walk(*, fresh: bool = False):
                return None

            sess._invalidate_ax_cache()
            sess.ax_query = _failed_walk  # type: ignore[method-assign]
        lines = ['click ui:"Password"', 'click ui:"Sign in"']
        await sess.call("act", lines=lines, goal_tag="Sign in")
        assert sess._echopath.list_macros() == []
        assert not store_path.exists()

    asyncio.run(_run())


def test_unclean_raw_or_secret_act_batches_are_never_recorded(tmp_path: Path):
    async def _run():
        scenarios = [
            (
                "error",
                ['click ui:"Search"', 'click ui:"Apply"'],
                [[{"ok": True}, {"ok": False, "error": "element_missing"}]],
            ),
            (
                "raw_pixel",
                ["click 100 200", "press enter"],
                None,
            ),
            (
                "secret",
                ['click ui:"Editor"', 'type "sk-proj-secret1234567890"'],
                None,
            ),
            (
                "missing_ok_dict",
                ['click ui:"Search"', 'click ui:"Apply"'],
                [[{"line": 'click ui:"Search"'}, {"line": 'click ui:"Apply"'}]],
            ),
            (
                "string_without_ok_marker",
                ['click ui:"Search"', 'click ui:"Apply"'],
                [['click ui:"Search"', 'click ui:"Apply"']],
            ),
        ]
        for name, lines, responses in scenarios:
            store_path = tmp_path / f"{name}.json"
            sess = _FakeSession(store_path, responses=responses)
            _prepare(sess)
            await sess.call("act", lines=lines, goal_tag=f"Task {name}")
            assert sess._echopath.list_macros() == [], name
            assert not store_path.exists(), name

    asyncio.run(_run())


def test_auto_learning_refuses_literal_type_and_clipboard_and_redacts_metadata(
    tmp_path: Path,
):
    async def _run():
        for name, lines in (
            ("type_payload", ['click ui:"Editor"', 'type "hunter2"']),
            ("write_alias_payload", ['click ui:"Editor"', 'write "hunter2"']),
            ("prefixed_type_payload", ['click ui:"Editor"', '- type "hunter2"']),
            ("numbered_clipboard_payload", ['click ui:"Editor"', '1. clipboard "secret"']),
            ("clipboard_payload", ['click ui:"Editor"', 'clipboard "secret clipboard"']),
        ):
            store_path = tmp_path / f"{name}.json"
            sess = _FakeSession(store_path)
            _prepare(sess)
            await sess.call("act", lines=lines, goal_tag=f"Task {name}")
            assert sess._echopath.list_macros() == [], name
            assert not store_path.exists(), name

        store = EchoPathStore(tmp_path / "redact.json")
        macro = store.record_verified_batch(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx password=WindowSecret42",
            lines=['click ui:"Search"', 'click ui:"Apply"'],
            goal_tag="Filter sk-proj-secret1234567890",
        )
        assert macro is not None
        serialized = macro.to_dict()
        blob = str(serialized)
        assert "WindowSecret42" not in blob
        assert "sk-proj-secret1234567890" not in blob
        assert "WindowSecret42" not in macro.preconditions.get(
            "window_title_substring", ""
        )
        assert "sk-proj-secret1234567890" not in macro.name

    asyncio.run(_run())


def test_live_rust_ax_element_description_and_title_selectors_capture_and_match(
    tmp_path: Path,
):
    rust_elements = [
        {
            "id": "e1",
            "role": "Edit",
            "title": "Search",
            "description": "SearchBox",
            "value": "",
            "x": 10,
            "y": 10,
            "w": 120,
            "h": 24,
        },
        {
            "id": "e2",
            "role": "Button",
            "title": "Save",
            "description": "btnSave",
            "value": "",
            "x": 140,
            "y": 10,
            "w": 80,
            "h": 24,
        },
    ]

    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(store_path, ui_elements=rust_elements)
        _prepare(sess)
        lines = ['click ui:"Search"', "click ui#e2", "click ui#btnSave"]

        results = await sess.call("act", lines=lines, goal_tag="Save Invoice")
        assert isinstance(results, list) and len(results) == 3
        macros = sess._echopath.list_macros()
        assert len(macros) == 1
        macro = macros[0]
        assert macro.preconditions.get("required_selectors") == [
            {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
            {"role": "Button", "name": "Save", "automation_id": "btnSave"},
        ]
        assert sess._echopath.match(
            "EXCEL.EXE", "Invoices_2026.xlsx - Excel", rust_elements
        )

        macro.lifecycle = "verified"
        macro.success_count = 2
        sess._echopath.upsert(macro)
        matched = sess._echopath.find_verified_match(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Save Invoice",
            available_elements=rust_elements,
        )
        assert matched is not None and matched.macro_id == macro.macro_id

    asyncio.run(_run())


def test_auto_learning_fails_closed_when_uia_targets_match_no_live_element(
    tmp_path: Path,
):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(
            store_path,
            ui_elements=[
                {"id": "e1", "role": "Button", "title": "Other", "description": "otherId"}
            ],
        )
        _prepare(sess)
        await sess.call(
            "act",
            lines=['click ui:"Missing"', "click ui#MissingId"],
            goal_tag="Missing Targets",
        )
        assert sess._echopath.list_macros() == []
        assert not store_path.exists()

    asyncio.run(_run())


def test_macro_replay_does_not_record_success_when_aborted_or_vetoed(tmp_path: Path):
    async def _run():
        scenarios = [
            (
                "aborted",
                {"ok": False, "aborted": "epoch_mismatch", "results": []},
            ),
            (
                "vetoed",
                {
                    "ok": True,
                    "results": [
                        {"ok": True, "line": 'click ui:"Search"'},
                        {"ok": True, "line": "click ui#ApplyBtn"},
                    ],
                    "verify": {"visual_transition": {"verdict": "VETO"}},
                },
            ),
        ]
        for name, act_res in scenarios:
            store_path = tmp_path / f"{name}.json"
            sess = _FakeSession(store_path, ui_elements=_invoice_elements())
            _prepare(sess)
            macro = _verified_invoice_macro("candidate")
            macro.success_count = 0
            macro.failure_count = 0
            macro.consecutive_failures = 0
            macro = sess._echopath.upsert(macro)
            original_call = sess._call

            async def fake_call(op, _act_res=act_res, _original=original_call, **kwargs):
                if op == "act":
                    return _act_res
                return await _original(op, **kwargs)

            sess._call = fake_call
            res = await sess.call("macro", subop="replay", macro_id=macro.macro_id)
            assert res["ok"] is False, name
            updated = sess._echopath.get(macro.macro_id)
            assert updated is not None
            assert updated.success_count == 0, name
            assert updated.failure_count == 1, name

    asyncio.run(_run())


def test_auto_learning_refuses_empty_process_name_and_process_change(tmp_path: Path):
    async def _run():
        store = EchoPathStore(tmp_path / "empty.json")
        assert (
            store.record_verified_batch(
                process_name="",
                window_title="Invoices_2026.xlsx",
                lines=['click ui:"Search"', 'click ui:"Apply"'],
            )
            is None
        )

        # Changing foreground process during the batch aborts auto-recording.
        class _SwitchingBrain(_FakeBrain):
            async def raw(self, lines):
                sess._epoch_tracker.foreground_exe = "WINWORD.EXE"
                return await super().raw(lines)

        store_path = tmp_path / "changed.json"
        sess = _FakeSession(store_path)
        sess._fake_brain = _SwitchingBrain()
        _prepare(sess)
        await sess.call(
            "act",
            lines=['click ui:"Search"', 'click ui:"Apply"'],
            goal_tag="Filter Invoices",
        )
        assert sess._echopath.list_macros() == []
        assert not store_path.exists()

    asyncio.run(_run())


def test_find_verified_match_requires_process_and_goal_coverage(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    store.upsert(
        WorkflowMacro(
            macro_id="m_delete_all_rows",
            name="Delete all rows",
            process_name="EXCEL.EXE",
            steps=[
                {"action": "click", "line": 'click ui:"Select All"'},
                {"action": "click", "line": 'click ui:"Delete"'},
            ],
            lifecycle="verified",
            success_count=1,
        )
    )
    store.upsert(
        WorkflowMacro(
            macro_id="m_delete_rows",
            name="Delete rows",
            process_name="EXCEL.EXE",
            steps=[
                {"action": "click", "line": 'click ui:"Delete"'},
                {"action": "click", "line": 'click ui:"Confirm"'},
            ],
            lifecycle="verified",
            success_count=100,
        )
    )
    store.upsert(
        WorkflowMacro(
            macro_id="m_global_unnamed_process",
            name="Filter Invoices",
            process_name="",
            steps=[{"action": "click", "line": 'click ui:"Apply"'}],
            lifecycle="verified",
            success_count=999,
        )
    )

    # Empty caller process or empty macro process never matches.
    assert (
        store.find_verified_match(
            process_name="", window_title="Invoices", goal="Filter Invoices"
        )
        is None
    )
    assert (
        store.find_verified_match(
            process_name="EXCEL.EXE", window_title="Invoices", goal="Filter Invoices"
        )
        is None
    )

    # Short query "Delete" must not match broader "Delete all rows".
    assert (
        store.find_verified_match(
            process_name="EXCEL.EXE", window_title="Sheet1", goal="Delete"
        )
        is None
    )
    exact = store.find_verified_match(
        process_name="EXCEL.EXE", window_title="Sheet1", goal="Delete all rows"
    )
    assert exact is not None and exact.macro_id == "m_delete_all_rows"

    # Goal similarity ranks above raw success_count.
    best = store.find_verified_match(
        process_name="EXCEL.EXE",
        window_title="Sheet1",
        goal="Delete all rows automatically",
    )
    assert best is not None and best.macro_id == "m_delete_all_rows"


def test_selector_compatibility_requires_all_fields_on_one_live_element(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    store.upsert(_verified_invoice_macro("verified"))
    mismatched_elements = [
        {
            "id": "e1",
            "role": "Edit",
            "title": "Other",
            "automation_id": "SearchBox",
        },
        {
            "id": "e2",
            "role": "Edit",
            "title": "Search",
            "automation_id": "WrongId",
        },
        {
            "id": "e3",
            "role": "Button",
            "title": "Apply",
            "automation_id": "WrongApplyId",
        },
    ]
    assert (
        store.find_verified_match(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Filter Invoices",
            available_ui_ids={"SearchBox", "WrongId"},
            available_labels={"Search", "Apply"},
            available_elements=mismatched_elements,
        )
        is None
    )
    matched = store.find_verified_match(
        process_name="EXCEL.EXE",
        window_title="Invoices_2026.xlsx - Excel",
        goal="Filter Invoices",
        available_ui_ids={"SearchBox", "ApplyBtn"},
        available_labels={"Search", "Apply"},
        available_elements=_invoice_elements(),
    )
    assert matched is not None and matched.macro_id == "m_verified_invoice_filter"


def test_dry_run_never_mutates_echopath_stats_or_promotes(tmp_path: Path):
    async def _run():
        sess = _FakeSession(tmp_path / "macros.json", ui_elements=_invoice_elements())
        _prepare(sess)
        verified = sess._echopath.upsert(_verified_invoice_macro("verified"))
        candidate = _verified_invoice_macro("candidate")
        candidate.macro_id = "m_candidate_invoice_filter"
        candidate.success_count = 0
        candidate.failure_count = 0
        candidate.consecutive_failures = 0
        sess._echopath.upsert(candidate)
        sess.mode = "dry-run"

        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res["dry_run"] is True
        assert res["simulated"] is True
        assert res["matched"] is True
        assert res["passed"] is False
        assert sess._fake_brain.calls == []
        after_verified = sess._echopath.get(verified.macro_id)
        assert after_verified is not None
        assert after_verified.success_count == verified.success_count
        assert after_verified.lifecycle == "verified"

        replay_res = await sess.call("macro", subop="replay", macro_id=candidate.macro_id)
        assert replay_res["dry_run"] is True
        assert replay_res["passed"] is False
        assert replay_res["steps"] == 2
        assert sess._fake_brain.calls == []
        after_candidate = sess._echopath.get(candidate.macro_id)
        assert after_candidate is not None
        assert after_candidate.success_count == 0
        assert after_candidate.lifecycle == "candidate"

    asyncio.run(_run())


def test_auto_replay_verified_macro_zero_llm_and_selector_gate(tmp_path: Path):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(store_path, ui_elements=_invoice_elements())
        _prepare(sess)
        macro = sess._echopath.upsert(_verified_invoice_macro("verified"))
        expected_lines = ['click ui:"Search"', "click ui#ApplyBtn"]

        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": True,
            "replayed": True,
            "macro_id": macro.macro_id,
            "passed": True,
            "steps": 2,
        }
        assert sess._fake_brain.calls == [expected_lines]
        updated = sess._echopath.get(macro.macro_id)
        assert updated is not None
        assert updated.lifecycle == "verified"
        assert updated.success_count == 3
        assert len(sess._echopath.list_macros()) == 1

        # Wrong process: no match, zero side effects.
        res_proc = await sess.call(
            "macro", subop="auto_replay", goal="Filter Invoices", process_name="WINWORD.EXE"
        )
        assert res_proc["matched"] is False
        assert res_proc["replayed"] is False
        assert len(sess._fake_brain.calls) == 1

        # Wrong goal: no match, zero side effects.
        res_goal = await sess.call("macro", subop="auto_replay", goal="Close Everything")
        assert res_goal["matched"] is False
        assert res_goal["replayed"] is False
        assert len(sess._fake_brain.calls) == 1

        # Missing required UIA selector on live screen: fail-closed, zero side effects.
        sess.ui_elements = [e for e in _invoice_elements() if e.get("automation_id") == "SearchBox"]
        res_missing = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res_missing == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert len(sess._fake_brain.calls) == 1

    asyncio.run(_run())


def test_failed_auto_replay_is_reported_and_stops_the_program(tmp_path: Path):
    async def _run():
        failed_batch = ['click ui:"Search" (ok)', "click ui#ApplyBtn (error: occluded)"]
        sess = _FakeSession(
            tmp_path / "macros.json",
            responses=[list(failed_batch), list(failed_batch)],
            ui_elements=_invoice_elements(),
        )
        _prepare(sess)
        sess._echopath.upsert(_verified_invoice_macro("verified"))
        replay = {"subop": "auto_replay", "goal": "Filter Invoices"}

        direct = await sess.call("macro", **replay)
        assert (direct["ok"], direct["replayed"], direct["passed"]) == (False, True, False)

        program = await sess.call(
            "run_program",
            steps=[
                {"op": "ui", "args": {"op": "macro", "params": replay}},
                {"op": "act", "args": {"lines": ["press delete"]}},
            ],
        )
        assert program["failed_step_index"] == 0
        assert "macro replay" in program["failed_step"]["error"]
        assert ["press delete"] not in sess._fake_brain.calls

    asyncio.run(_run())


def test_auto_replay_refuses_candidate_macro(tmp_path: Path):
    async def _run():
        sess = _FakeSession(tmp_path / "macros.json", ui_elements=_invoice_elements())
        _prepare(sess)
        sess._echopath.upsert(_verified_invoice_macro("candidate"))
        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert sess._fake_brain.calls == []

    asyncio.run(_run())


def test_auto_replay_refuses_quarantined_macro(tmp_path: Path):
    async def _run():
        sess = _FakeSession(tmp_path / "macros.json", ui_elements=_invoice_elements())
        _prepare(sess)
        sess._echopath.upsert(_verified_invoice_macro("quarantined"))
        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert sess._fake_brain.calls == []

    asyncio.run(_run())


def test_office_dry_run_guard_reads_mutating_ops_constant(tmp_path: Path, monkeypatch):
    from freefall.server import office_com

    async def _run():
        sess = _FakeSession(tmp_path / "macros.json")
        assert sess.mode == "dry-run"
        monkeypatch.setattr(
            office_com,
            "MUTATING_OFFICE_OPS",
            frozenset({"excel_custom_mut"}),
            raising=False,
        )
        res = await sess.call("office", subop="excel_custom_mut")
        assert res["ok"] is False
        assert res["code"] == "dry_run_only"

    asyncio.run(_run())
