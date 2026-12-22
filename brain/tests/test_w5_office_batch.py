"""Headless tests for ``office_batch`` and EchoPath nested placeholder validation.

Zero GUI / zero live Office: all tests use injectable fake COM objects.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from freefall.config import Config
from freefall.server.echopath import EchoPathStore, bind_program_steps
from freefall.server.office_com import (
    ALLOWLIST_OPS,
    BATCHABLE_OFFICE_OPS,
    MAX_BATCH_OPS,
    MUTATING_OFFICE_OPS,
    OfficeComAdapter,
)
from freefall.server.session import Session


# ---------------------------------------------------------------------------
# Fake COM doubles (zero Microsoft Office required)
# ---------------------------------------------------------------------------


class _FakeRange:
    def __init__(self, address: str, sheet: _FakeWorksheet) -> None:
        self.Address = address
        self.sheet = sheet
        self.Formula = ""
        self.WrapText = None
        self.ColumnWidth = None
        self.Font = SimpleNamespace(Size=None)
        self.EntireRow = SimpleNamespace(
            AutoFit=lambda: self.sheet.autofit_row_calls.append(self.Address)
        )
        self.Columns = SimpleNamespace(
            AutoFit=lambda: self.sheet.autofit_column_calls.append(self.Address)
        )

    @property
    def Value(self) -> Any:
        return self.sheet.values.get(self.Address)

    @Value.setter
    def Value(self, data: Any) -> None:
        app = self.sheet.app
        if app is not None:
            app.screen_updating_during_mutations.append(app.ScreenUpdating)
        if self.sheet.fail_on_write_address == self.Address:
            raise RuntimeError(f"write failed on {self.Address}")
        self.sheet.write_calls.append((self.Address, data))
        self.sheet.values[self.Address] = data


class _FakeListObjects(list):
    def Add(self, _src_type: int, rng: _FakeRange, _link: Any, _has_headers: int) -> Any:
        table = SimpleNamespace(
            Name=f"Table{len(self) + 1}",
            Range=rng,
            TableStyle="",
            ShowAutoFilter=False,
        )
        table.Resize = lambda resized: setattr(table, "Range", resized)
        self.append(table)
        return table


class _FakeWorksheet:
    def __init__(self, name: str, index: int, app: _FakeExcelApp | None = None) -> None:
        self.Name = name
        self.Index = index
        self.app = app
        self.values: dict[str, Any] = {}
        self.write_calls: list[tuple[str, Any]] = []
        self.ranges: dict[str, _FakeRange] = {}
        self.autofit_column_calls: list[str] = []
        self.autofit_row_calls: list[str] = []
        self.ListObjects = _FakeListObjects()
        self.UsedRange = SimpleNamespace(Address="$A$1:$C$3")
        self.fail_on_write_address: str | None = None

    def Range(self, address: str) -> _FakeRange:
        rng = self.ranges.get(address)
        if rng is None:
            rng = _FakeRange(address, self)
            self.ranges[address] = rng
        return rng


class _FakeWorksheets(list):
    def __call__(self, name: str) -> _FakeWorksheet:
        for ws in self:
            if ws.Name == name:
                return ws
        raise KeyError(f"worksheet {name!r} not found")


class _FakeExcelApp:
    def __init__(
        self,
        *,
        initial_screen_updating: bool = True,
        fail_restore_screen_updating: bool = False,
        on_attach_barrier: threading.Barrier | None = None,
    ) -> None:
        self._screen_updating = initial_screen_updating
        self.fail_restore_screen_updating = fail_restore_screen_updating
        self.screen_updating_during_mutations: list[bool] = []
        self.screen_updating_history: list[bool] = []
        self.on_attach_barrier = on_attach_barrier
        self.sales = _FakeWorksheet("Sales", 1, app=self)
        self.summary = _FakeWorksheet("Summary", 2, app=self)
        self.ActiveWorkbook = SimpleNamespace(
            Name="Batch.xlsx",
            Worksheets=_FakeWorksheets([self.sales, self.summary]),
            ActiveSheet=self.sales,
        )
        self.ActiveSheet = self.sales

    @property
    def ScreenUpdating(self) -> bool:
        return self._screen_updating

    @ScreenUpdating.setter
    def ScreenUpdating(self, value: bool) -> None:
        if self.fail_restore_screen_updating and value is True:
            raise RuntimeError("cannot restore Excel ScreenUpdating")
        self._screen_updating = value
        self.screen_updating_history.append(value)


class _FakeWordApp:
    def __init__(self, *, initial_screen_updating: bool = True) -> None:
        self._screen_updating = initial_screen_updating
        self.screen_updating_history: list[bool] = []
        self.inserted: list[str] = []
        self.ActiveDocument = SimpleNamespace(
            Name="Notes.docx",
            Paragraphs=SimpleNamespace(Count=1),
            Content=SimpleNamespace(
                Text="Hello",
                InsertAfter=lambda text: self.inserted.append(text),
            ),
        )

    @property
    def ScreenUpdating(self) -> bool:
        return self._screen_updating

    @ScreenUpdating.setter
    def ScreenUpdating(self, value: bool) -> None:
        self._screen_updating = value
        self.screen_updating_history.append(value)


class _CountingFactory:
    def __init__(self, excel: Any = None, word: Any = None, delay_s: float = 0.0) -> None:
        self.excel = excel if excel is not None else _FakeExcelApp()
        self.word = word if word is not None else _FakeWordApp()
        self.delay_s = delay_s
        self.calls: list[str] = []

    def __call__(self, prog_id: str) -> Any:
        self.calls.append(prog_id)
        if self.delay_s:
            time.sleep(self.delay_s)
        if "Excel" in prog_id:
            return self.excel
        if "Word" in prog_id:
            return self.word
        raise RuntimeError(f"unexpected prog_id {prog_id!r}")


# ---------------------------------------------------------------------------
# Allowlist & dry-run integration
# ---------------------------------------------------------------------------


def test_office_batch_allowlist_and_dry_run_gate():
    assert "office_batch" in ALLOWLIST_OPS
    assert "office_batch" in MUTATING_OFFICE_OPS
    assert "office_batch" not in BATCHABLE_OFFICE_OPS
    assert "excel_copy_range" not in BATCHABLE_OFFICE_OPS

    factory = _CountingFactory()

    async def _run() -> dict[str, Any]:
        sess = Session(Config(decider="local", log_sessions=False))
        sess._office_com = OfficeComAdapter(com_factory=factory)
        assert sess.mode == "dry-run"
        return await sess.call(
            "office",
            subop="office_batch",
            ops=[{"op": "excel_write_range", "start_cell": "A1", "rows": [["x"]]}],
        )

    res = asyncio.run(_run())
    assert res["ok"] is False
    assert res["code"] == "dry_run_only"
    assert res["op"] == "office_batch"
    assert factory.calls == []


# ---------------------------------------------------------------------------
# Single COM attach per prog_id & no cross-call cache
# ---------------------------------------------------------------------------


def test_six_excel_ops_attach_once_and_never_cache_across_calls():
    excel = _FakeExcelApp()
    factory = _CountingFactory(excel=excel)
    adapter = OfficeComAdapter(com_factory=factory)

    res = adapter.execute(
        "office_batch",
        ops=[
            {"op": "excel_inspect"},
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["Item", "Qty"], ["Pen", 2]]},
            {"subop": "excel_format_table", "range": "A1:B2", "style": "TableStyleMedium2"},
            {"op": "excel_add_formula", "cell_ref": "C2", "formula": "=B2*10"},
            {"op": "excel_set_layout", "range": "A1:C2", "wrap_text": True, "auto_fit_rows": True},
            {"op": "excel_read_range", "range": "A1:B2"},
        ],
    )

    assert res["ok"] is True, res
    assert res["op"] == "office_batch"
    assert res["ops_total"] == 6
    assert res["completed"] == 6
    assert res["failed_index"] is None
    assert res["not_run"] == 0
    assert res["acquisitions"] == 1
    assert res["saved"] is False
    assert isinstance(res["ms"], (int, float))
    assert res["ms"] >= 0
    assert len(res["results"]) == 6
    assert [entry["index"] for entry in res["results"]] == [0, 1, 2, 3, 4, 5]
    assert all(entry["ok"] is True for entry in res["results"])
    assert len(factory.calls) == 1

    # A subsequent top-level call must attach fresh (never cached across calls).
    follow_up = adapter.execute("excel_list_sheets")
    assert follow_up["ok"] is True
    assert len(factory.calls) == 2


# ---------------------------------------------------------------------------
# ScreenUpdating suppression & guaranteed restoration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("initial", [True, False])
def test_screen_updating_suppressed_during_mutation_and_restored_on_success(initial: bool):
    excel = _FakeExcelApp(initial_screen_updating=initial)
    adapter = OfficeComAdapter(com_factory=_CountingFactory(excel=excel))

    res = adapter.execute(
        "office_batch",
        ops=[
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["a"]]},
            {"op": "excel_write_range", "start_cell": "A2", "rows": [["b"]]},
        ],
    )

    assert res["ok"] is True
    assert excel.screen_updating_during_mutations == [False, False]
    assert excel.ScreenUpdating is initial


def test_screen_updating_restored_on_mid_batch_exception_and_independent_per_app():
    excel = _FakeExcelApp(initial_screen_updating=True, fail_restore_screen_updating=True)
    word = _FakeWordApp(initial_screen_updating=True)
    excel.sales.fail_on_write_address = "A2:A2"
    adapter = OfficeComAdapter(com_factory=_CountingFactory(excel=excel, word=word))

    res = adapter.execute(
        "office_batch",
        stop_on_error=False,
        ops=[
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
            {"op": "excel_write_range", "start_cell": "A2", "rows": [["boom"]]},
            {"op": "word_insert_text", "text": "after failure"},
        ],
    )

    assert res["ok"] is False
    assert res["failed_index"] == 1
    assert res["completed"] == 2
    assert res["not_run"] == 0
    assert excel.screen_updating_during_mutations == [False, False]
    assert word.screen_updating_history == [False, True]
    assert word.ScreenUpdating is True

    # Single-app exception path restores Excel ScreenUpdating to True.
    clean_excel = _FakeExcelApp(initial_screen_updating=True)
    clean_excel.sales.fail_on_write_address = "A2:A2"
    clean_adapter = OfficeComAdapter(com_factory=_CountingFactory(excel=clean_excel))
    fail_res = clean_adapter.execute(
        "office_batch",
        ops=[
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
            {"op": "excel_write_range", "start_cell": "A2", "rows": [["boom"]]},
        ],
    )
    assert fail_res["ok"] is False
    assert clean_excel.screen_updating_during_mutations == [False, False]
    assert clean_excel.ScreenUpdating is True


# ---------------------------------------------------------------------------
# Upfront validation (0 COM calls)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ops", "batch_kwargs", "expected_code"),
    [
        ([], {}, "invalid_args"),
        ([{"op": "excel_inspect"}] * (MAX_BATCH_OPS + 1), {}, "invalid_args"),
        (
            [
                {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
                {"op": "excel_run_vba"},
            ],
            {},
            "unsupported_op",
        ),
        (
            [
                {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
                {"op": "excel_copy_range", "range": "A1:B2"},
            ],
            {},
            "unsupported_op",
        ),
        (
            [
                {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
                {"op": "office_batch", "ops": [{"op": "excel_inspect"}]},
            ],
            {},
            "unsupported_op",
        ),
        (
            [
                {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
                {"op": "excel_read_range"},
            ],
            {},
            "invalid_args",
        ),
        (
            [
                {"op": "excel_write_range", "start_cell": "A1", "rows": [["ok"]]},
                {"op": "excel_read_range", "range": "'Other'!A1:B2"},
            ],
            {"sheet": "Sales"},
            "invalid_args",
        ),
        (
            [{"op": "excel_inspect", "subop": "excel_list_sheets"}],
            {},
            "invalid_args",
        ),
        (
            [{"range": "A1:B2"}],
            {},
            "invalid_args",
        ),
        (
            [{"op": "excel_inspect"}],
            {"stop_on_error": "false"},
            "invalid_args",
        ),
    ],
    ids=[
        "empty",
        "over-max-32",
        "unknown-op",
        "excel-copy-range",
        "nested-batch",
        "missing-required-arg",
        "sheet-prefix-conflict",
        "conflicting-op-subop",
        "missing-op",
        "non-bool-stop-on-error",
    ],
)
def test_invalid_batch_fails_upfront_with_zero_com_calls(
    ops: list[dict[str, Any]],
    batch_kwargs: dict[str, Any],
    expected_code: str,
):
    factory = _CountingFactory()
    adapter = OfficeComAdapter(com_factory=factory)

    res = adapter.execute("office_batch", ops=ops, **batch_kwargs)

    assert res["ok"] is False
    assert res["op"] == "office_batch"
    assert res["code"] == expected_code
    assert res["acquisitions"] == 0
    assert res["completed"] == 0
    assert res["results"] == []
    assert factory.calls == []


# ---------------------------------------------------------------------------
# stop_on_error behavior & no rollback
# ---------------------------------------------------------------------------


def test_stop_on_error_controls_skipping_and_continuation():
    excel_stop = _FakeExcelApp()
    excel_stop.sales.fail_on_write_address = "A2:A2"
    adapter_stop = OfficeComAdapter(com_factory=_CountingFactory(excel=excel_stop))
    ops = [
        {"op": "excel_write_range", "start_cell": "A1", "rows": [["keep"]]},
        {"op": "excel_write_range", "start_cell": "A2", "rows": [["fail"]]},
        {"op": "excel_write_range", "start_cell": "A3", "rows": [["after"]]},
        {"op": "excel_read_range", "range": "A1:A1"},
    ]

    stopped = adapter_stop.execute("office_batch", ops=ops, stop_on_error=True)
    assert stopped["ok"] is False
    assert stopped["ops_total"] == 4
    assert stopped["completed"] == 1
    assert stopped["failed_index"] == 1
    assert stopped["not_run"] == 2
    assert len(stopped["results"]) == 2
    assert stopped["results"][1]["ok"] is False
    assert "error" in stopped["results"][1]
    assert "item 1 (excel_write_range)" in stopped["error"]
    # No rollback: item 0 mutation remains.
    assert excel_stop.sales.values["A1:A1"] == (("keep",),)
    assert "A3:A3" not in excel_stop.sales.values

    excel_cont = _FakeExcelApp()
    excel_cont.sales.fail_on_write_address = "A2:A2"
    adapter_cont = OfficeComAdapter(com_factory=_CountingFactory(excel=excel_cont))

    continued = adapter_cont.execute("office_batch", ops=ops, stop_on_error=False)
    assert continued["ok"] is False
    assert continued["ops_total"] == 4
    assert continued["completed"] == 3
    assert continued["failed_index"] == 1
    assert continued["not_run"] == 0
    assert len(continued["results"]) == 4
    assert [r["ok"] for r in continued["results"]] == [True, False, True, True]
    assert excel_cont.sales.values["A3:A3"] == (("after",),)


# ---------------------------------------------------------------------------
# Batch-level sheet default & per-item override
# ---------------------------------------------------------------------------


def test_batch_sheet_default_per_item_override_and_conflict():
    excel = _FakeExcelApp()
    factory = _CountingFactory(excel=excel)
    adapter = OfficeComAdapter(com_factory=factory)

    res = adapter.execute(
        "office_batch",
        sheet="Summary",
        ops=[
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["default"]]},
            {"op": "excel_write_range", "start_cell": "A1", "rows": [["override"]], "sheet": "Sales"},
            {"op": "excel_format_table", "range": "A1:A1", "style": "TableStyleMedium2"},
            {"op": "excel_read_range", "range": "A1:A1"},
        ],
    )

    assert res["ok"] is True, res
    assert excel.summary.values["A1:A1"] == (("default",),)
    assert excel.sales.values["A1:A1"] == (("override",),)
    assert res["results"][2]["payload"]["sheet"] == "Summary"
    assert len(excel.summary.ListObjects) == 1
    assert len(excel.sales.ListObjects) == 0
    assert res["results"][3]["payload"]["sheet"] == "Summary"
    assert res["results"][3]["payload"]["rows"] == [["default"]]

    standalone_excel = _FakeExcelApp()
    standalone_adapter = OfficeComAdapter(com_factory=_CountingFactory(excel=standalone_excel))
    standalone_fmt = standalone_adapter.execute(
        "excel_format_table",
        cell_range="A1:B2",
        style_name="TableStyleMedium2",
        sheet="Summary",
    )
    assert standalone_fmt["ok"] is True, standalone_fmt
    assert standalone_fmt["sheet"] == "Summary"
    assert len(standalone_excel.summary.ListObjects) == 1
    assert len(standalone_excel.sales.ListObjects) == 0

    conflict_factory = _CountingFactory()
    conflict_adapter = OfficeComAdapter(com_factory=conflict_factory)
    conflict = conflict_adapter.execute(
        "office_batch",
        sheet="Summary",
        ops=[{"op": "excel_read_range", "range": "'Other'!A1:B2"}],
    )
    assert conflict["ok"] is False
    assert "conflicting sheet" in conflict["error"]
    assert conflict_factory.calls == []

    fmt_conflict_factory = _CountingFactory()
    fmt_conflict_adapter = OfficeComAdapter(com_factory=fmt_conflict_factory)
    fmt_conflict = fmt_conflict_adapter.execute(
        "office_batch",
        sheet="Summary",
        ops=[
            {
                "op": "excel_format_table",
                "cell_range": "'Other'!A1:B2",
                "style_name": "TableStyleMedium2",
            }
        ],
    )
    assert fmt_conflict["ok"] is False
    assert fmt_conflict["code"] == "invalid_args"
    assert fmt_conflict["acquisitions"] == 0
    assert "conflicting sheet" in fmt_conflict["error"]
    assert fmt_conflict_factory.calls == []


def test_batch_null_sheet_inherits_batch_default():
    excel = _FakeExcelApp()
    excel.sales.values["A1:B2"] = (("sales", "row"), ("wrong", "sheet"))
    excel.summary.values["A1:B2"] = (("summary", "row"), ("right", "sheet"))
    adapter = OfficeComAdapter(com_factory=_CountingFactory(excel=excel))

    res = adapter.execute(
        "office_batch",
        sheet="Summary",
        ops=[{"op": "excel_read_range", "range": "A1:B2", "sheet": None}],
    )

    assert res["ok"] is True, res
    assert res["results"][0]["payload"]["sheet"] == "Summary"
    assert res["results"][0]["payload"]["rows"] == [["summary", "row"], ["right", "sheet"]]


# ---------------------------------------------------------------------------
# Thread-local isolation
# ---------------------------------------------------------------------------


def test_concurrent_threads_do_not_share_com_apps():
    barrier = threading.Barrier(2, timeout=5.0)
    thread_apps: dict[str, _FakeExcelApp] = {}
    recorded_sheets: dict[str, str] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _thread_factory(prog_id: str) -> _FakeExcelApp:
        assert "Excel" in prog_id
        app = _FakeExcelApp()
        tid = threading.current_thread().name
        with lock:
            thread_apps[tid] = app
        barrier.wait()
        return app

    adapter = OfficeComAdapter(com_factory=_thread_factory)

    def _worker(tag: str) -> None:
        try:
            res = adapter.execute(
                "office_batch",
                ops=[
                    {"op": "excel_write_range", "start_cell": "A1", "rows": [[tag]]},
                    {"op": "excel_read_range", "range": "A1:A1"},
                ],
            )
            assert res["ok"] is True, res
            assert res["acquisitions"] == 1
            with lock:
                recorded_sheets[tag] = res["results"][1]["payload"]["rows"][0][0]
        except BaseException as exc:  # pragma: no cover - surfaced below
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("T1",), name="worker-1")
    t2 = threading.Thread(target=_worker, args=("T2",), name="worker-2")
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert thread_apps["worker-1"] is not thread_apps["worker-2"]
    assert recorded_sheets == {"T1": "T1", "T2": "T2"}


# ---------------------------------------------------------------------------
# EchoPath nested literal-input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "item",
    [
        {"op": "excel_write_range", "start_cell": "A1", "rows": [["hunter2"]]},
        {"op": "excel_write_range", "start_cell": "A1", "values": [["hunter2"]]},
        {"op": "word_insert_text", "text": "hunter2"},
        {"op": "word_find_replace", "find": "hunter2", "replace": "{{new}}"},
        {"op": "word_append_paragraph", "paragraphs": ["hunter2"]},
    ],
    ids=["nested-rows", "nested-values", "nested-text", "nested-find", "nested-paragraphs"],
)
def test_echopath_rejects_literal_inputs_inside_office_batch(tmp_path: Path, item: dict[str, Any]):
    store = EchoPathStore(tmp_path / "macros.json")
    steps = [
        {"op": "window", "args": {"op": "focus", "target": "Excel"}},
        {"op": "office", "args": {"subop": "office_batch", "ops": [item]}},
    ]

    with pytest.raises(ValueError, match="ops\\[0\\]"):
        store.save_program(name="Batch report", steps=steps)


@pytest.mark.parametrize(
    ("step", "bind_params"),
    [
        (
            {"op": "office", "args": {"subop": "office_batch", "ops": "{{batch}}"}},
            {"batch": [{"op": "word_export_pdf", "path": "C:\\tmp\\out.pdf", "overwrite": True}]},
        ),
        (
            {"op": "office", "args": {"subop": "office_batch", "ops": ["{{op1}}"]}},
            {"op1": {"op": "word_export_pdf", "path": "C:\\tmp\\out.pdf", "overwrite": True}},
        ),
        (
            {
                "op": "ui",
                "args": {
                    "op": "office",
                    "params": {"subop": "office_batch", "ops": "{{batch}}"},
                },
            },
            {"batch": [{"op": "word_export_pdf", "path": "C:\\tmp\\out.pdf", "overwrite": True}]},
        ),
        (
            {
                "op": "ui",
                "args": {
                    "op": "office",
                    "params": {"subop": "office_batch", "ops": ["{{op1}}"]},
                },
            },
            {"op1": {"op": "word_export_pdf", "path": "C:\\tmp\\out.pdf", "overwrite": True}},
        ),
    ],
    ids=[
        "office-shorthand-ops-placeholder",
        "office-shorthand-ops-element-placeholder",
        "ui-params-ops-placeholder",
        "ui-params-ops-element-placeholder",
    ],
)
def test_echopath_rejects_ops_placeholders_in_office_batch(
    tmp_path: Path, step: dict[str, Any], bind_params: dict[str, Any]
):
    store = EchoPathStore(tmp_path / "macros.json")
    steps = [{"op": "window", "args": {"op": "focus", "target": "Excel"}}, step]

    with pytest.raises(ValueError, match="control field 'ops'"):
        store.save_program(name="Batch report", steps=steps)

    with pytest.raises(ValueError, match="Control field 'ops'"):
        bind_program_steps(steps, bind_params)


@pytest.mark.parametrize(
    "bad_ops",
    ["not-a-list", [123]],
    ids=["non-list-ops", "non-object-ops-item"],
)
def test_echopath_rejects_non_object_ops_in_office_batch(tmp_path: Path, bad_ops: Any):
    store = EchoPathStore(tmp_path / "macros.json")
    steps = [
        {"op": "window", "args": {"op": "focus", "target": "Excel"}},
        {"op": "office", "args": {"subop": "office_batch", "ops": bad_ops}},
    ]

    with pytest.raises(ValueError, match="ops"):
        store.save_program(name="Batch report", steps=steps)


def test_echopath_accepts_templated_office_batch_and_binds_params(tmp_path: Path):
    store = EchoPathStore(tmp_path / "macros.json")
    steps = [
        {"op": "window", "args": {"op": "focus", "target": "Excel"}},
        {
            "op": "office",
            "args": {
                "subop": "office_batch",
                "ops": [
                    {"op": "excel_write_range", "range": "A1:B2", "rows": "{{rows}}"},
                    {"op": "word_insert_text", "text": "{{summary}}"},
                ],
            },
        },
    ]

    macro = store.save_program(name="Batch report", steps=steps)
    assert set(macro.flexible_params) == {"rows", "summary"}
    bound = bind_program_steps(
        macro.steps,
        {"rows": [["Item", "Qty"], ["Book", 3]], "summary": "Done"},
    )
    assert bound[1]["args"]["ops"][0]["rows"] == [["Item", "Qty"], ["Book", 3]]
    assert bound[1]["args"]["ops"][1]["text"] == "Done"

    ui_steps = [
        {"op": "window", "args": {"op": "focus", "target": "Excel"}},
        {
            "op": "ui",
            "args": {
                "op": "office",
                "params": {
                    "subop": "office_batch",
                    "ops": [
                        {"op": "excel_write_range", "range": "A1:B2", "rows": "{{rows}}"},
                    ],
                },
            },
        },
    ]
    ui_macro = store.save_program(name="UI batch report", steps=ui_steps)
    assert ui_macro.flexible_params == ["rows"]
    ui_bound = bind_program_steps(ui_macro.steps, {"rows": [["A", 1]]})
    assert ui_bound[1]["args"]["params"]["ops"][0]["rows"] == [["A", 1]]


# ---------------------------------------------------------------------------
# Speed ratio check
# ---------------------------------------------------------------------------


def test_eight_op_batch_is_faster_than_eight_individual_executes():
    ops = [
        {"op": "excel_write_range", "start_cell": f"A{i}", "rows": [[f"r{i}"]]}
        for i in range(1, 9)
    ]

    indiv_adapter = OfficeComAdapter(com_factory=_CountingFactory(delay_s=0.002))
    t0 = time.perf_counter()
    for item in ops:
        kwargs = {k: v for k, v in item.items() if k != "op"}
        assert indiv_adapter.execute(item["op"], **kwargs)["ok"] is True
    indiv_elapsed = time.perf_counter() - t0

    batch_adapter = OfficeComAdapter(com_factory=_CountingFactory(delay_s=0.002))
    t1 = time.perf_counter()
    batch_res = batch_adapter.execute("office_batch", ops=ops)
    batch_elapsed = time.perf_counter() - t1

    assert batch_res["ok"] is True
    assert batch_res["acquisitions"] == 1
    assert batch_elapsed < 0.5 * indiv_elapsed, (
        f"expected batch ({batch_elapsed:.4f}s) < 0.5x individual ({indiv_elapsed:.4f}s)"
    )
