"""Focused tests for Office COM layout, clipboard copy, and argument aliases."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from freefall.server.office_com import (
    ALLOWLIST_OPS,
    MUTATING_OFFICE_OPS,
    OfficeComAdapter,
)


# ---------------------------------------------------------------------------
# Injectable COM doubles (no Microsoft Office required)
# ---------------------------------------------------------------------------


class _FakeColumn:
    def __init__(self, rng: _FakeRange, index: int) -> None:
        self._rng = rng
        self._index = index

    @property
    def ColumnWidth(self):
        return self._rng.column_widths.get(self._index)

    @ColumnWidth.setter
    def ColumnWidth(self, value: float) -> None:
        self._rng.column_widths[self._index] = value


class _FakeColumns:
    def __init__(self, rng: _FakeRange) -> None:
        self._rng = rng

    def __call__(self, index: int) -> _FakeColumn:
        return _FakeColumn(self._rng, index)

    def AutoFit(self) -> None:
        self._rng.sheet.autofit_column_calls.append(self._rng.Address)


class _FakeEntireRow:
    def __init__(self, rng: _FakeRange) -> None:
        self._rng = rng

    def AutoFit(self) -> None:
        self._rng.sheet.autofit_row_calls.append(self._rng.Address)


class _FakeRange:
    def __init__(self, address: str, sheet: _FakeWorksheet) -> None:
        self.Address = address
        self.sheet = sheet
        self.Formula = ""
        self.WrapText = None
        self.ColumnWidth = None
        self.Font = SimpleNamespace(Size=None)
        self.EntireRow = _FakeEntireRow(self)
        self.Columns = _FakeColumns(self)
        self.column_widths: dict[int, float] = {}

    @property
    def Value(self):
        return self.sheet.values.get(self.Address)

    @Value.setter
    def Value(self, data) -> None:
        self.sheet.write_calls.append((self.Address, data))
        self.sheet.values[self.Address] = data

    def CopyPicture(self, appearance: int, fmt: int) -> None:
        self.sheet.copy_picture_calls.append((self.Address, appearance, fmt))
        if self.sheet.copy_picture_error is not None:
            raise self.sheet.copy_picture_error

    def Copy(self) -> None:
        self.sheet.copy_calls.append(self.Address)


class _FakeWorksheetColumn:
    def __init__(self, sheet: _FakeWorksheet, key: str) -> None:
        self._sheet = sheet
        self._key = key

    @property
    def ColumnWidth(self):
        return self._sheet.column_widths_by_letter.get(self._key)

    @ColumnWidth.setter
    def ColumnWidth(self, value: float) -> None:
        self._sheet.column_widths_by_letter[self._key] = value


class _FakeListObjects(list):
    def __init__(self, sheet: _FakeWorksheet) -> None:
        super().__init__()
        self._sheet = sheet

    def Add(self, _src_type, rng: _FakeRange, _link, _has_headers: int):
        list_obj = SimpleNamespace(
            Name=f"Table{len(self) + 1}",
            Range=rng,
            TableStyle="",
            ShowAutoFilter=False,
        )
        self.append(list_obj)
        return list_obj


class _FakeWorksheet:
    def __init__(self, name: str, index: int) -> None:
        self.Name = name
        self.Index = index
        self.values: dict[str, object] = {}
        self.write_calls: list[tuple[str, object]] = []
        self.ranges: dict[str, _FakeRange] = {}
        self.column_widths_by_letter: dict[str, float] = {}
        self.autofit_column_calls: list[str] = []
        self.autofit_row_calls: list[str] = []
        self.copy_picture_calls: list[tuple[str, int, int]] = []
        self.copy_picture_error: Exception | None = None
        self.copy_calls: list[str] = []
        self.ListObjects = _FakeListObjects(self)

    def Range(self, address: str) -> _FakeRange:
        rng = self.ranges.get(address)
        if rng is None:
            rng = _FakeRange(address, self)
            self.ranges[address] = rng
        return rng

    def Columns(self, key: str) -> _FakeWorksheetColumn:
        return _FakeWorksheetColumn(self, key)


class _FakeWorksheets(list):
    def __call__(self, name: str):
        for ws in self:
            if ws.Name == name:
                return ws
        raise KeyError(f"worksheet {name!r} not found")


class _FakeWorkbook:
    def __init__(self, sheets: list[_FakeWorksheet], active: _FakeWorksheet) -> None:
        self.Name = "S3.xlsx"
        self.Worksheets = _FakeWorksheets(sheets)
        self.ActiveSheet = active
        self.save_calls: list[str] = []

    def Save(self) -> None:
        self.save_calls.append("Save")
        raise AssertionError("Save must never be called")


class _FakeExcelApp:
    def __init__(self) -> None:
        self.sales = _FakeWorksheet("Sales", 1)
        self.summary = _FakeWorksheet("Summary", 2)
        self.ActiveWorkbook = _FakeWorkbook([self.sales, self.summary], self.sales)
        self.ActiveSheet = self.sales


def _adapter_for(excel: _FakeExcelApp) -> OfficeComAdapter:
    return OfficeComAdapter(com_factory=lambda _prog_id: excel)


# ---------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------


def test_allowlist_includes_layout_and_copy_ops():
    assert {"excel_set_layout", "excel_copy_range"} <= ALLOWLIST_OPS
    assert "excel_set_layout" in MUTATING_OFFICE_OPS
    assert "excel_copy_range" not in MUTATING_OFFICE_OPS


# ---------------------------------------------------------------------------
# Parameter aliases
# ---------------------------------------------------------------------------


def test_excel_write_range_accepts_values_and_data_aliases():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    values_res = adapter.execute(
        "excel_write_range",
        start_cell="A1",
        values=[["Item", "Qty"], ["Widget", 3]],
    )
    assert values_res["ok"] is True
    assert values_res["range"] == "A1:B2"
    assert values_res["cells_written"] == 4
    assert excel.sales.values["A1:B2"][1] == ("Widget", 3)

    data_res = adapter.execute(
        "excel_write_range",
        start_cell="D1",
        data=[["Total", 3]],
    )
    assert data_res["ok"] is True
    assert data_res["range"] == "D1:E1"
    assert excel.sales.values["D1:E1"][0] == ("Total", 3)
    assert len(excel.sales.write_calls) == 2
    assert excel.ActiveWorkbook.save_calls == []


def test_excel_format_table_accepts_optional_table_name():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    res = adapter.execute(
        "excel_format_table",
        cell_range="A1:C3",
        style_name="TableStyleMedium2",
        table_name="  SalesTable  ",
    )
    assert res["ok"] is True
    assert res["table_name"] == "SalesTable"
    assert res["style"] == "TableStyleMedium2"
    assert res["autofilter"] is True
    assert excel.sales.ListObjects[0].Name == "SalesTable"

    default_name = adapter.execute(
        "excel_format_table",
        cell_range="E1:F2",
        style_name="TableStyleLight10",
        table_name="   ",
    )
    assert default_name["ok"] is True
    assert default_name["table_name"] == "Table2"
    assert excel.sales.ListObjects[1].Name == "Table2"

    bad_name = adapter.execute(
        "excel_format_table",
        cell_range="E1:F2",
        style_name="TableStyleLight10",
        table_name=123,
    )
    assert bad_name["ok"] is False
    assert bad_name["code"] == "invalid_args"


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_excel_set_layout_applies_wrap_font_width_and_row_autofit():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    res = adapter.execute(
        "excel_set_layout",
        cell_range="A1:C3",
        column_width=24.5,
        wrap_text=True,
        auto_fit_rows=True,
        font_size=11.5,
    )
    assert res["ok"] is True
    assert res["workbook"] == "S3.xlsx"
    assert res["sheet"] == "Sales"
    assert res["range"] == "A1:C3"
    assert res["wrap_text"] is True
    assert res["font_size"] == 11.5
    assert res["column_width"] == 24.5
    assert res["column_widths"] is None
    assert res["auto_fit_rows"] is True
    assert res["saved"] is False

    rng = excel.sales.ranges["A1:C3"]
    assert rng.WrapText is True
    assert rng.Font.Size == 11.5
    assert rng.ColumnWidth == 24.5
    assert excel.sales.autofit_row_calls == ["A1:C3"]
    assert excel.ActiveWorkbook.save_calls == []


def test_excel_set_layout_supports_list_and_letter_widths_and_range_alias():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    list_res = adapter.execute(
        "excel_set_layout",
        cell_range="A1:C3",
        column_widths=[18, 22.5, 30],
        wrap_text=False,
        auto_fit_rows=False,
    )
    assert list_res["ok"] is True
    assert list_res["column_widths"] == [18.0, 22.5, 30.0]
    assert list_res["auto_fit_rows"] is False
    rng = excel.sales.ranges["A1:C3"]
    assert rng.column_widths == {1: 18.0, 2: 22.5, 3: 30.0}
    assert rng.ColumnWidth is None
    assert rng.WrapText is False
    assert excel.sales.autofit_row_calls == []

    dict_res = adapter.execute(
        "excel_set_layout",
        range="A1:C3",
        column_widths={"a": 40, "B": 40, "C": 12},
        auto_fit_rows=True,
        sheet="Summary",
    )
    assert dict_res["ok"] is True
    assert dict_res["sheet"] == "Summary"
    assert dict_res["range"] == "A1:C3"
    assert dict_res["column_widths"] == {"A": 40.0, "B": 40.0, "C": 12.0}
    assert excel.summary.column_widths_by_letter == {"A": 40.0, "B": 40.0, "C": 12.0}
    assert excel.summary.autofit_row_calls == ["A1:C3"]
    assert excel.sales.autofit_row_calls == []
    assert excel.ActiveWorkbook.save_calls == []


def test_excel_set_layout_rejects_invalid_range_widths_and_font_size():
    excel = _FakeExcelApp()
    com_calls: list[str] = []
    adapter = OfficeComAdapter(
        com_factory=lambda prog_id: com_calls.append(prog_id) or excel
    )

    bad_range = adapter.execute("excel_set_layout", cell_range="not-a-range")
    assert bad_range["ok"] is False
    assert bad_range["code"] == "invalid_range"

    invalid_kwargs = [
        {"column_width": 0.5},
        {"column_width": 255.5},
        {"column_width": -10},
        {"column_width": float("nan")},
        {"column_width": float("inf")},
        {"column_width": "wide"},
        {"font_size": 5.5},
        {"font_size": 73},
        {"font_size": float("nan")},
        {"column_widths": [20, 0]},
        {"column_widths": [20, float("inf")]},
        {"column_widths": {"A": 40, "B": -1}},
        {"column_widths": {"1": 40}},
        {"column_widths": "A"},
    ]
    for kwargs in invalid_kwargs:
        res = adapter.execute("excel_set_layout", cell_range="A1:C3", **kwargs)
        assert res["ok"] is False, kwargs
        assert res["code"] == "invalid_args", kwargs
    assert com_calls == []
    assert excel.ActiveWorkbook.save_calls == []


# ---------------------------------------------------------------------------
# Clipboard copy
# ---------------------------------------------------------------------------


def test_excel_copy_range_uses_copy_picture_bitmap_and_cells_modes():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    bitmap = adapter.execute("excel_copy_range", cell_range="A1:C3")
    assert bitmap["ok"] is True
    assert bitmap["workbook"] == "S3.xlsx"
    assert bitmap["sheet"] == "Sales"
    assert bitmap["range"] == "A1:C3"
    assert bitmap["as_picture"] is True
    assert bitmap["copied_as"] == "bitmap"
    assert bitmap["clipboard_trusted"] is True
    assert bitmap["saved"] is False
    assert excel.sales.copy_picture_calls == [("A1:C3", 1, 2)]
    assert excel.sales.copy_calls == []

    cells = adapter.execute("excel_copy_range", range="A1:B2", as_picture=False)
    assert cells["ok"] is True
    assert cells["range"] == "A1:B2"
    assert cells["as_picture"] is False
    assert cells["copied_as"] == "cells"
    assert cells["clipboard_trusted"] is True
    assert cells["saved"] is False
    assert excel.sales.copy_calls == ["A1:B2"]
    assert excel.sales.copy_picture_calls == [("A1:C3", 1, 2)]
    assert excel.ActiveWorkbook.save_calls == []


def test_excel_copy_range_falls_back_to_cells_when_copy_picture_fails():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)
    excel.sales.copy_picture_error = TypeError("CopyPicture unsupported")

    res = adapter.execute("excel_copy_range", cell_range="A1:C3")

    assert res["ok"] is True
    assert res["as_picture"] is True
    assert res["copied_as"] == "cells_fallback"
    assert res["clipboard_trusted"] is True
    assert excel.sales.copy_picture_calls == [("A1:C3", 1, 2)]
    assert excel.sales.copy_calls == ["A1:C3"]
    assert excel.ActiveWorkbook.save_calls == []


def test_excel_copy_range_falls_back_when_copy_picture_missing(monkeypatch):
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)
    monkeypatch.delattr(_FakeRange, "CopyPicture", raising=False)

    res = adapter.execute("excel_copy_range", cell_range="A1:C3")

    assert res["ok"] is True
    assert res["copied_as"] == "cells_fallback"
    assert excel.sales.copy_calls == ["A1:C3"]


def test_excel_copy_range_rejects_invalid_range():
    excel = _FakeExcelApp()
    adapter = _adapter_for(excel)

    res = adapter.execute("excel_copy_range", cell_range="not-a-range")

    assert res["ok"] is False
    assert res["code"] == "invalid_range"
    assert excel.sales.copy_picture_calls == []
    assert excel.sales.copy_calls == []
