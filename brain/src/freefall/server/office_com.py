"""Scoped, safe Windows COM adapter (HCU / UFO2 pattern) for Microsoft Office.

Uses lazy ``win32com.client`` import so non-Windows and headless CI
environments can import and test this module via an injectable ``com_factory``
double without requiring pywin32 or Microsoft Office.

Safety invariants:
- Strict operation allowlist (``ALLOWLIST_OPS``); unknown ops return a
  structured error dict.
- Never auto-saves or overwrites files on disk.
- Never executes arbitrary VBA or macros.
- Bounded cell reads/writes (``MAX_CELLS = 5000``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

ALLOWLIST_OPS: frozenset[str] = frozenset(
    {
        "excel_inspect",
        "excel_read_range",
        "excel_write_range",
        "excel_format_table",
        "word_inspect",
    }
)

MAX_CELLS = 5000
DEFAULT_WORD_PREVIEW_CHARS = 2000

_EXCEL_PROG_ID = "Excel.Application"
_WORD_PROG_ID = "Word.Application"

# A1 single cell: optional $, 1-3 letters, optional $, 1-7 digits.
_CELL_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?([1-9][0-9]{0,6})$")
# Optional sheet prefix followed by A1 or A1:B2 range.
_RANGE_RE = re.compile(
    r"^(?:(?:'[^']+'|[A-Za-z0-9_.\- ]+)!)?"
    r"(\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6})"
    r"(?::(\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6}))?$"
)
_STYLE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")


def _col_to_index(col: str) -> int:
    idx = 0
    for ch in col.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def _index_to_col(idx: int) -> str:
    if idx < 1:
        raise ValueError(f"invalid column index {idx}")
    chars: list[str] = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _parse_cell(cell: str) -> tuple[int, int]:
    """Return (row_1based, col_1based) for an A1 cell reference."""
    match = _CELL_RE.fullmatch(str(cell or "").strip())
    if not match:
        raise ValueError(f"invalid cell reference {cell!r}")
    col_str, row_str = match.groups()
    return int(row_str), _col_to_index(col_str)


def _parse_range(cell_range: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((r1, c1), (r2, c2)) for a validated A1 or A1:B2 range."""
    raw = str(cell_range or "").strip()
    match = _RANGE_RE.fullmatch(raw)
    if not match:
        raise ValueError(f"invalid cell range {cell_range!r}")
    start_ref, end_ref = match.group(1), match.group(2)
    r1, c1 = _parse_cell(start_ref)
    if end_ref is None:
        return (r1, c1), (r1, c1)
    r2, c2 = _parse_cell(end_ref)
    return (min(r1, r2), min(c1, c2)), (max(r1, r2), max(c1, c2))


def _range_cell_count(cell_range: str) -> int:
    (r1, c1), (r2, c2) = _parse_range(cell_range)
    return (r2 - r1 + 1) * (c2 - c1 + 1)


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        return iso()
    return str(value)


def _normalize_2d_values(raw: Any) -> list[list[Any]]:
    if raw is None:
        return []
    if not isinstance(raw, (tuple, list)):
        return [[_json_scalar(raw)]]
    if not raw:
        return []
    if not isinstance(raw[0], (tuple, list)):
        return [[_json_scalar(v) for v in raw]]
    return [[_json_scalar(v) for v in row] for row in raw]


def _flatten_row(raw: Any) -> list[Any]:
    rows = _normalize_2d_values(raw)
    if not rows:
        return []
    return rows[0]


def _default_com_factory(prog_id: str) -> Any:
    """Lazily import ``win32com.client`` and attach to a running Office app."""
    import win32com.client  # type: ignore[import-not-found]

    try:
        return win32com.client.GetActiveObject(prog_id)
    except Exception:
        return win32com.client.Dispatch(prog_id)


def _error(code: str, message: str, *, op: str | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "code": code, "error": message}
    if op is not None:
        payload["op"] = op
    payload.update(extra)
    return payload


class OfficeComAdapter:
    """Scoped, allowlisted Windows COM adapter for Excel and Word."""

    def __init__(self, com_factory: Callable[[str], Any] | None = None) -> None:
        self._com_factory = com_factory

    def _get_app(self, prog_id: str, op: str) -> tuple[Any | None, dict[str, Any] | None]:
        factory = self._com_factory or _default_com_factory
        try:
            app = factory(prog_id)
        except ImportError as exc:
            return None, _error("com_unavailable", f"win32com.client unavailable: {exc}", op=op)
        except Exception as exc:
            return None, _error("com_error", f"failed to acquire {prog_id}: {exc}", op=op)
        if app is None:
            return None, _error("com_unavailable", f"no COM instance for {prog_id}", op=op)
        return app, None

    def execute(self, op: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch an allowlisted Office COM operation."""
        if op not in ALLOWLIST_OPS:
            return _error(
                "unsupported_op",
                f"Operation {op!r} is not allowed; permitted ops: {sorted(ALLOWLIST_OPS)}",
                op=op,
            )
        handler = getattr(self, op)
        try:
            return handler(**kwargs)
        except TypeError as exc:
            return _error("invalid_args", str(exc), op=op)
        except Exception as exc:
            return _error("com_error", str(exc), op=op)

    def excel_inspect(self) -> dict[str, Any]:
        """Read active Excel workbook/sheet, used range, and ListObject tables."""
        op = "excel_inspect"
        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err

        wb = getattr(app, "ActiveWorkbook", None)
        if wb is None:
            return _error("no_active_workbook", "No active Excel workbook", op=op)
        ws = getattr(wb, "ActiveSheet", None) or getattr(app, "ActiveSheet", None)
        if ws is None:
            return _error("no_active_sheet", "No active Excel worksheet", op=op)

        used_range_obj = getattr(ws, "UsedRange", None)
        used_range = str(getattr(used_range_obj, "Address", "") or "")

        tables: list[dict[str, Any]] = []
        list_objects = getattr(ws, "ListObjects", None) or ()
        for lo in list_objects:
            style_obj = getattr(lo, "TableStyle", None)
            if style_obj is None:
                style_name = ""
            elif hasattr(style_obj, "Name"):
                style_name = str(style_obj.Name)
            else:
                style_name = str(style_obj)

            header_range = getattr(lo, "HeaderRowRange", None)
            headers = _flatten_row(getattr(header_range, "Value", None)) if header_range is not None else []
            range_obj = getattr(lo, "Range", None)
            autofilter = bool(
                getattr(lo, "ShowAutoFilter", False)
                or getattr(lo, "AutoFilter", None) is not None
            )
            tables.append(
                {
                    "name": str(getattr(lo, "Name", "")),
                    "range": str(getattr(range_obj, "Address", "") or ""),
                    "style": style_name,
                    "headers": headers,
                    "autofilter": autofilter,
                }
            )

        return {
            "ok": True,
            "op": op,
            "workbook": str(getattr(wb, "Name", "")),
            "sheet": str(getattr(ws, "Name", "")),
            "used_range": used_range,
            "tables": tables,
        }

    def excel_read_range(self, cell_range: str) -> dict[str, Any]:
        """Read 2D values from a bounded A1 range (max ``MAX_CELLS`` cells)."""
        op = "excel_read_range"
        try:
            count = _range_cell_count(cell_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws = (getattr(wb, "ActiveSheet", None) if wb is not None else None) or getattr(
            app, "ActiveSheet", None
        )
        if ws is None:
            return _error("no_active_sheet", "No active Excel worksheet", op=op)

        rng = ws.Range(cell_range.strip())
        rows = _normalize_2d_values(getattr(rng, "Value", None))
        actual_cells = sum(len(r) for r in rows)
        if actual_cells > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Returned {actual_cells} cells (max {MAX_CELLS})",
                op=op,
            )
        return {
            "ok": True,
            "op": op,
            "range": str(getattr(rng, "Address", cell_range.strip())),
            "rows": rows,
            "row_count": len(rows),
            "col_count": max((len(r) for r in rows), default=0),
        }

    def excel_write_range(
        self,
        start_cell: str,
        rows: Sequence[Sequence[Any]],
    ) -> dict[str, Any]:
        """Write 2D table values atomically in one COM call (max ``MAX_CELLS`` cells)."""
        op = "excel_write_range"
        try:
            start_row, start_col = _parse_cell(start_cell)
        except ValueError as exc:
            return _error("invalid_cell", str(exc), op=op)

        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
            return _error("invalid_rows", "rows must be a non-empty 2D sequence", op=op)

        parsed_rows: list[list[Any]] = []
        for row in rows:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                return _error("invalid_rows", "each row must be a sequence", op=op)
            parsed_rows.append([_json_scalar(cell) for cell in row])

        num_rows = len(parsed_rows)
        num_cols = max((len(r) for r in parsed_rows), default=0)
        if num_cols == 0:
            return _error("invalid_rows", "rows must contain at least one column", op=op)

        total_cells = num_rows * num_cols
        if total_cells > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Write of {total_cells} cells exceeds max {MAX_CELLS}",
                op=op,
            )

        # Pad short rows so Excel receives a rectangular 2D tuple.
        rect_rows = tuple(
            tuple(r + [None] * (num_cols - len(r))) for r in parsed_rows
        )

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws = (getattr(wb, "ActiveSheet", None) if wb is not None else None) or getattr(
            app, "ActiveSheet", None
        )
        if ws is None:
            return _error("no_active_sheet", "No active Excel worksheet", op=op)

        end_row = start_row + num_rows - 1
        end_col = start_col + num_cols - 1
        target_range = f"{_index_to_col(start_col)}{start_row}:{_index_to_col(end_col)}{end_row}"

        rng = ws.Range(target_range)
        rng.Value = rect_rows
        return {
            "ok": True,
            "op": op,
            "range": str(getattr(rng, "Address", target_range)),
            "rows_written": num_rows,
            "cols_written": num_cols,
            "cells_written": total_cells,
        }

    def excel_format_table(
        self,
        cell_range: str,
        style_name: str,
        has_headers: bool = True,
    ) -> dict[str, Any]:
        """Create a ListObject table, apply ``style_name``, and ensure autofilter."""
        op = "excel_format_table"
        try:
            count = _range_cell_count(cell_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )

        style_clean = str(style_name or "").strip()
        if not _STYLE_RE.fullmatch(style_clean):
            return _error("invalid_style", f"invalid table style {style_name!r}", op=op)

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws = (getattr(wb, "ActiveSheet", None) if wb is not None else None) or getattr(
            app, "ActiveSheet", None
        )
        if ws is None:
            return _error("no_active_sheet", "No active Excel worksheet", op=op)

        xl_src_range = 1
        xl_yes = 1
        xl_no = 2
        rng = ws.Range(cell_range.strip())
        list_obj = ws.ListObjects.Add(
            xl_src_range,
            rng,
            None,
            xl_yes if has_headers else xl_no,
        )
        list_obj.TableStyle = style_clean
        list_obj.ShowAutoFilter = True

        return {
            "ok": True,
            "op": op,
            "table_name": str(getattr(list_obj, "Name", "")),
            "range": str(getattr(getattr(list_obj, "Range", None), "Address", cell_range.strip())),
            "style": style_clean,
            "has_headers": bool(has_headers),
            "autofilter": bool(getattr(list_obj, "ShowAutoFilter", True)),
        }

    def word_inspect(self, max_chars: int = DEFAULT_WORD_PREVIEW_CHARS) -> dict[str, Any]:
        """Read active Word document title, paragraph count, and first ``max_chars`` chars."""
        op = "word_inspect"
        if max_chars < 0:
            return _error("invalid_args", "max_chars must be >= 0", op=op)

        app, err = self._get_app(_WORD_PROG_ID, op)
        if err is not None:
            return err

        doc = getattr(app, "ActiveDocument", None)
        if doc is None:
            return _error("no_active_document", "No active Word document", op=op)

        paragraphs = getattr(doc, "Paragraphs", None)
        paragraph_count = int(getattr(paragraphs, "Count", 0)) if paragraphs is not None else 0
        content = getattr(doc, "Content", None)
        if content is not None and hasattr(content, "Text"):
            full_text = str(content.Text or "")
        elif paragraphs is not None:
            full_text = "\n".join(str(getattr(getattr(p, "Range", None), "Text", "") or "") for p in paragraphs)
        else:
            full_text = ""

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "paragraph_count": paragraph_count,
            "char_count": len(full_text),
            "preview": full_text[:max_chars],
        }
