"""High-value offline tests for W4-3 cloud-turn reducers."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from freefall.server import program as program_mod
from freefall.server.local_fast_router import click_goal_label, try_fast_route
from freefall.server.office_com import OfficeComAdapter
from freefall.server.program import _expect_error


# ---------------------------------------------------------------------------
# Offline Excel COM doubles
# ---------------------------------------------------------------------------


class _FakeRange:
    def __init__(self, address: str, sheet: _FakeWorksheet) -> None:
        self.Address = address
        self.sheet = sheet

    @property
    def Value(self):
        if self.sheet.readback_error is not None:
            raise self.sheet.readback_error
        return self.sheet.read_values.get(self.Address)

    @Value.setter
    def Value(self, data) -> None:
        if self.sheet.write_error is not None:
            raise self.sheet.write_error
        self.sheet.write_calls.append((self.Address, data))
        if self.sheet.preserve_read_values is False:
            self.sheet.read_values[self.Address] = data

    @property
    def Formula(self) -> str:
        return self.sheet.formulas.get(self.Address, "")

    @Formula.setter
    def Formula(self, value: str) -> None:
        self.sheet.formula_calls.append((self.Address, value))
        self.sheet.formulas[self.Address] = value


class _FakeWorksheet:
    def __init__(self, name: str) -> None:
        self.Name = name
        self.read_values: dict[str, object] = {}
        self.write_calls: list[tuple[str, object]] = []
        self.formulas: dict[str, str] = {}
        self.formula_calls: list[tuple[str, str]] = []
        self.preserve_read_values = False
        self.readback_error: Exception | None = None
        self.write_error: Exception | None = None

    def Range(self, address: str) -> _FakeRange:
        return _FakeRange(address, self)


class _FakeWorksheets(list):
    def __call__(self, name: str):
        for ws in self:
            if ws.Name == name:
                return ws
        raise KeyError(f"missing sheet {name!r}")


class _StrictWorkbook:
    def __init__(self, sheets: list[_FakeWorksheet]) -> None:
        self.Name = "W4.xlsx"
        self.Worksheets = _FakeWorksheets(sheets)
        self.active_sheet_hits = 0

    @property
    def ActiveSheet(self):
        self.active_sheet_hits += 1
        raise AssertionError("ActiveSheet must not be touched when sheet is given")


class _StrictExcelApp:
    def __init__(self, *sheets: _FakeWorksheet) -> None:
        self.ActiveWorkbook = _StrictWorkbook(list(sheets))
        self.active_sheet_hits = 0

    @property
    def ActiveSheet(self):
        self.active_sheet_hits += 1
        raise AssertionError("ActiveSheet must not be touched when sheet is given")


# ---------------------------------------------------------------------------
# 1. Sheet-aware Excel read/write, CVErr readback, signature binding
# ---------------------------------------------------------------------------


def test_excel_read_and_write_target_named_and_quoted_sheets_without_active_sheet():
    data_ws = _FakeWorksheet("Data")
    q1_ws = _FakeWorksheet("Q1 Data")
    q1_ws.read_values["A1:B2"] = (("Item", "Qty"), ("Pen", 4.0))
    app = _StrictExcelApp(data_ws, q1_ws)
    adapter = OfficeComAdapter(com_factory=lambda _prog_id: app)

    read_q1 = adapter.execute("excel_read_range", cell_range="'Q1 Data'!A1:B2")
    assert read_q1["ok"] is True
    assert read_q1["sheet"] == "Q1 Data"
    assert read_q1["rows"] == [["Item", "Qty"], ["Pen", 4.0]]

    write_data = adapter.execute(
        "excel_write_range",
        start_cell="B2",
        rows=[["Ok", 12.0]],
        sheet="Data",
    )
    assert write_data["ok"] is True
    assert write_data["sheet"] == "Data"
    assert write_data["range"] == "B2:C2"
    assert write_data["errors"] == []
    assert write_data["values"] == [["Ok", 12.0]]
    assert data_ws.write_calls == [("B2:C2", (("Ok", 12.0),))]

    read_data = adapter.execute("excel_read_range", cell_range="B2:C2", sheet="Data")
    assert read_data["ok"] is True
    assert read_data["sheet"] == "Data"
    assert read_data["rows"] == [["Ok", 12.0]]

    write_q1 = adapter.execute(
        "excel_write_range",
        range="'Q1 Data'!A3:B3",
        rows=[["Book", 2.0]],
    )
    assert write_q1["ok"] is True
    assert write_q1["sheet"] == "Q1 Data"
    assert write_q1["range"] == "A3:B3"

    missing_read = adapter.execute("excel_read_range", cell_range="A1", sheet="Missing")
    assert missing_read["ok"] is False
    assert missing_read["code"] == "sheet_not_found"

    missing_write = adapter.execute(
        "excel_write_range", start_cell="A1", rows=[[1]], sheet="Missing"
    )
    assert missing_write["ok"] is False
    assert missing_write["code"] == "sheet_not_found"

    assert app.ActiveWorkbook.active_sheet_hits == 0
    assert app.active_sheet_hits == 0


def test_excel_readback_maps_only_exact_int_cverr_and_survives_readback_failure():
    ws = _FakeWorksheet("Data")
    ws.preserve_read_values = True
    # int CVErr maps to Excel error string; matching float stays numeric.
    ws.read_values["A1:H1"] = ((
        -2146826281,
        -2146826281.0,
        -2146826246,
        -2146826259,
        -2146826288,
        -2146826252,
        -2146826265,
        -2146826273,
    ),)
    ws.read_values["C2"] = -2146826281
    app = _StrictExcelApp(ws)
    adapter = OfficeComAdapter(com_factory=lambda _prog_id: app)

    write_res = adapter.execute(
        "excel_write_range",
        start_cell="A1",
        rows=[[1, 2, 3, 4, 5, 6, 7, 8]],
        sheet="Data",
    )
    assert write_res["ok"] is True
    assert write_res["values"] == [[
        "#DIV/0!",
        -2146826281.0,
        "#N/A",
        "#NAME?",
        "#NULL!",
        "#NUM!",
        "#REF!",
        "#VALUE!",
    ]]
    assert write_res["errors"] == [
        {"cell": "A1", "error": "#DIV/0!"},
        {"cell": "C1", "error": "#N/A"},
        {"cell": "D1", "error": "#NAME?"},
        {"cell": "E1", "error": "#NULL!"},
        {"cell": "F1", "error": "#NUM!"},
        {"cell": "G1", "error": "#REF!"},
        {"cell": "H1", "error": "#VALUE!"},
    ]

    formula_res = adapter.execute(
        "excel_add_formula", cell_ref="C2", formula="=1/0", sheet="Data"
    )
    assert formula_res["ok"] is True
    assert formula_res["values"] == [["#DIV/0!"]]
    assert formula_res["errors"] == [{"cell": "C2", "error": "#DIV/0!"}]

    # >100 cells omits values and caps errors at 20.
    ws.read_values["A1:K10"] = tuple(
        tuple(-2146826281 for _ in range(11)) for _ in range(10)
    )
    large_res = adapter.execute(
        "excel_write_range",
        start_cell="A1",
        rows=[[0] * 11 for _ in range(10)],
        sheet="Data",
    )
    assert large_res["ok"] is True
    assert "values" not in large_res
    assert len(large_res["errors"]) == 20

    # Readback exception never fails the write.
    ws.readback_error = RuntimeError("COM busy during readback")
    res_err = adapter.execute(
        "excel_write_range", start_cell="A1", rows=[["kept"]], sheet="Data"
    )
    assert res_err["ok"] is True
    assert res_err["readback_error"] == "COM busy during readback"
    assert res_err["errors"] == []


def test_execute_separates_signature_bind_errors_from_internal_type_errors():
    ws = _FakeWorksheet("Data")
    ws.write_error = TypeError("unexpected COM variant type")
    app = _StrictExcelApp(ws)
    adapter = OfficeComAdapter(com_factory=lambda _prog_id: app)

    bad_args = adapter.execute("excel_read_range", unexpected_arg=1)
    assert bad_args["ok"] is False
    assert bad_args["code"] == "invalid_args"

    internal_type_err = adapter.execute(
        "excel_write_range", start_cell="A1", rows=[["x"]], sheet="Data"
    )
    assert internal_type_err["ok"] is False
    assert internal_type_err["code"] == "com_error"
    assert "unexpected COM variant type" in internal_type_err["error"]


# ---------------------------------------------------------------------------
# 2. Fast router safe connectors, role tie-break, NFC normalization
# ---------------------------------------------------------------------------


def test_fast_router_safe_connectors_role_tiebreak_and_nfc_guard():
    find_elements = [
        {"id": "e1", "role": "Button", "title": "Find and Replace"},
        {"id": "e2", "role": "MenuItem", "title": "Suchen und Ersetzen"},
        {"id": "e3", "role": "Button", "title": "System"},
        {"id": "e4", "role": "Button", "title": "Close"},
        {"id": "e5", "role": "Button", "title": "Save"},
        {"id": "e6", "role": "Button", "title": "Save and Close"},
    ]
    en = try_fast_route("click Find and Replace", find_elements)
    assert en is not None and en.lines == ["click ui#e1"]

    de = try_fast_route("Suchen und Ersetzen", find_elements)
    assert de is not None and de.lines == ["click ui#e2"]

    assert try_fast_route("click System and click Close", find_elements) is None
    assert try_fast_route("click Save and Close", find_elements) is None
    assert try_fast_route("click Find and Replace then close", find_elements) is None

    # Exact-title tie resolves when exactly one match has an interactive role.
    button_vs_text = [
        {"id": "t1", "role": "Text", "title": "Save"},
        {"id": "b1", "role": "Button", "title": "Save"},
    ]
    chosen = try_fast_route("click Save", button_vs_text)
    assert chosen is not None and chosen.lines == ["click ui#b1"]

    # Two interactive controls with the same title still fail closed.
    two_buttons = [
        {"id": "b1", "role": "Button", "title": "Save"},
        {"id": "b2", "role": "Button", "title": "Save"},
    ]
    assert try_fast_route("click Save", two_buttons) is None

    # NFD umlauts normalize to NFC before destructive filtering.
    nfd_delete = "lo\u0308schen"
    nfd_elements = [{"id": "d1", "role": "Button", "title": nfd_delete}]
    assert click_goal_label(f"click {nfd_delete}") is None
    assert try_fast_route(nfd_delete, nfd_elements) is None
    assert try_fast_route(f"click {nfd_delete}", nfd_elements) is None
    assert try_fast_route(
        "click item",
        [{"id": "d1", "role": "Button", "title": "item", "description": nfd_delete}],
    ) is None


# ---------------------------------------------------------------------------
# 3. Event-driven expect polling
# ---------------------------------------------------------------------------


class _EventExpectSession:
    def __init__(self, *, event_at_s: float | None = None) -> None:
        self._ui_event_seq = 0
        self._event_at_s = event_at_s
        self._fired = False
        self.ax_calls = 0
        self.wait_calls: list[tuple[int, float]] = []
        self._epoch_tracker = SimpleNamespace(
            epoch=1, foreground_title="App", foreground_exe="app.exe"
        )
        self.state: dict = {}

    async def ax_query(self, *, fresh: bool = False):
        assert fresh is True
        self.ax_calls += 1
        title = "Ready" if self._fired else "Loading"
        return [{"title": title, "value": ""}]

    async def wait_ui_event(self, seen_seq: int, timeout: float) -> int:
        self.wait_calls.append((seen_seq, timeout))
        if self._ui_event_seq != seen_seq:
            return self._ui_event_seq
        if self._event_at_s is not None and not self._fired and self._event_at_s <= timeout:
            await asyncio.sleep(self._event_at_s)
            self._fired = True
            self._ui_event_seq += 1
            return self._ui_event_seq
        await asyncio.sleep(timeout)
        return self._ui_event_seq


class _PollingOnlyExpectSession:
    def __init__(self, *, ready_on_call: int | None = None) -> None:
        self.ready_on_call = ready_on_call
        self.ax_calls = 0
        self._epoch_tracker = SimpleNamespace(
            epoch=1, foreground_title="App", foreground_exe="app.exe"
        )
        self.state: dict = {}

    async def ax_query(self, *, fresh: bool = False):
        assert fresh is True
        self.ax_calls += 1
        ready = self.ready_on_call is not None and self.ax_calls >= self.ready_on_call
        return [{"title": "Ready" if ready else "Loading", "value": ""}]


def test_expect_wakes_on_ui_event_bounds_failing_walks_and_falls_back(monkeypatch):
    monkeypatch.setattr(program_mod, "EXPECT_TIMEOUT_S", 0.50)
    monkeypatch.setattr(program_mod, "EXPECT_POLL_S", 0.05)

    async def _run() -> None:
        waking = _EventExpectSession(event_at_s=0.10)
        t0 = time.perf_counter()
        err = await _expect_error(waking, {"ui_contains": "Ready"}, {})
        elapsed = time.perf_counter() - t0
        assert err is None
        assert waking.ax_calls == 2
        assert elapsed < 0.35

        failing = _EventExpectSession(event_at_s=None)
        fail_err = await _expect_error(failing, {"ui_contains": "Ready"}, {})
        assert fail_err == "expect failed: no UI element contains 'Ready'"
        assert failing.ax_calls <= 4
        assert len(failing.wait_calls) >= 1

        polling = _PollingOnlyExpectSession(ready_on_call=3)
        poll_err = await _expect_error(polling, {"ui_contains": "Ready"}, {})
        assert poll_err is None
        assert polling.ax_calls == 3

    asyncio.run(_run())
