"""Scoped, safe Windows COM adapter (HCU / UFO2 pattern) for Microsoft Office.

Uses lazy ``win32com.client`` import so non-Windows and headless CI
environments can import and test this module via an injectable ``com_factory``
double without requiring pywin32 or Microsoft Office.

Safety invariants:
- Strict operation allowlist (``ALLOWLIST_OPS``); unknown ops return a
  structured error dict.
- Never saves the open workbook or document. ``word_export_pdf`` is the only
  operation that writes a file: a local ``.pdf``, replaced only on request.
- Never executes arbitrary VBA or macros.
- Bounded cell reads/writes (``MAX_CELLS = 5000``).
"""

from __future__ import annotations

import inspect
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

ALLOWLIST_OPS: frozenset[str] = frozenset(
    {
        "excel_inspect",
        "excel_read_range",
        "excel_write_range",
        "excel_format_table",
        "excel_list_sheets",
        "excel_auto_fit",
        "excel_set_layout",
        "excel_copy_range",
        "excel_add_formula",
        "excel_apply_theme",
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

# Operations that change the open document/workbook (never save it) or write a file.
MUTATING_OFFICE_OPS: frozenset[str] = frozenset(
    {
        "excel_write_range",
        "excel_format_table",
        "excel_auto_fit",
        "excel_set_layout",
        "excel_add_formula",
        "excel_apply_theme",
        "word_insert_text",
        "word_append_paragraph",
        "word_format_paragraph",
        "word_insert_table",
        "word_find_replace",
        "word_export_pdf",
        "office_batch",
    }
)

# Nested batches are forbidden; excel_copy_range stays outside so Session can manage
# clipboard trust on its individual return value.
BATCHABLE_OFFICE_OPS: frozenset[str] = ALLOWLIST_OPS - {"office_batch", "excel_copy_range"}
MAX_BATCH_OPS = 32

_RANGE_PARAM_BY_OP: dict[str, str] = {
    "excel_read_range": "cell_range",
    "excel_write_range": "start_cell",
    "excel_format_table": "cell_range",
    "excel_auto_fit": "cell_range",
    "excel_set_layout": "cell_range",
    "excel_add_formula": "cell_ref",
}

_BATCH_STATE = threading.local()

MAX_CELLS = 5000
MAX_COLUMNS = 16384  # XFD
MAX_FORMULA_CELLS = 500
MAX_FORMULA_CHARS = 8192
_READBACK_MAX_VALUES_CELLS = 100
_READBACK_MAX_ERRORS = 20
_EXCEL_CVERR: dict[int, str] = {
    -2146826281: "#DIV/0!",
    -2146826246: "#N/A",
    -2146826259: "#NAME?",
    -2146826288: "#NULL!",
    -2146826252: "#NUM!",
    -2146826265: "#REF!",
    -2146826273: "#VALUE!",
}
MAX_WORD_PARAGRAPHS = 200
DEFAULT_WORD_PARAGRAPHS = 50
MAX_WORD_PARAGRAPH_CHARS = 32000
MAX_WORD_INSERT_CHARS = 16000
DEFAULT_WORD_PREVIEW_CHARS = 2000
MAX_WORD_TABLE_ROWS = 200
MAX_WORD_TABLE_COLUMNS = 20
MAX_WORD_TABLE_CHARS = 64000
MAX_WORD_FIND_CHARS = 255  # Word rejects longer find and replace strings.
MAX_WORD_REPLACEMENTS = 1000
MAX_WORD_NAME_CHARS = 128
MIN_WORD_FONT_SIZE = 6.0
MAX_WORD_FONT_SIZE = 144.0

_EXCEL_PROG_ID = "Excel.Application"
_WORD_PROG_ID = "Word.Application"

# Strict Formula Injection Guard. Denies:
# - dangerous Excel/Excel-4/COM/DDE functions (WEBSERVICE, HYPERLINK, CALL, ...)
# - DDE pipe syntax (``|``)
# - external workbook references (``[`` / ``]``), URLs, and UNC/backslash paths
DANGEROUS_FORMULA_RE = re.compile(
    r"(?:"
    r"\b(?:WEBSERVICE|FILTERXML|HYPERLINK|CALL|EXEC|RTD)\s*\("
    r"|\bREGISTER(?:\.ID)?\s*\("
    r"|\bSQL\.REQUEST\s*\("
    r"|(?:^|=)\s*cmd\s*\|"
    r"|\|"
    r"|[\[\]]"
    r"|https?://"
    r"|\\"
    r")",
    re.IGNORECASE,
)

# Built-in Office theme display names -> theme file names in the host theme dir.
_BUILTIN_THEME_FILENAMES: dict[str, str] = {
    "office": "Office Theme.thmx",
    "office theme": "Office Theme.thmx",
    "office 2007": "Office 2007.thmx",
    "badge": "Badge.thmx",
    "banded": "Banded.thmx",
    "basis": "Basis.thmx",
    "berlin": "Berlin.thmx",
    "calisto": "Calisto.thmx",
    "celestial": "Celestial.thmx",
    "circuit": "Circuit.thmx",
    "damask": "Damask.thmx",
    "depth": "Depth.thmx",
    "droplet": "Droplet.thmx",
    "facet": "Facet.thmx",
    "frame": "Frame.thmx",
    "gallery": "Gallery.thmx",
    "headline": "Headline.thmx",
    "horizon": "Horizon.thmx",
    "ion": "Ion.thmx",
    "ion boardroom": "Ion Boardroom.thmx",
    "latitude": "Latitude.thmx",
    "main event": "Main Event.thmx",
    "mesh": "Mesh.thmx",
    "metro": "Metro.thmx",
    "organic": "Organic.thmx",
    "plaza": "Plaza.thmx",
    "redwood": "Redwood.thmx",
    "retrospect": "Retrospect.thmx",
    "savon": "Savon.thmx",
    "shimmer": "Shimmer.thmx",
    "slice": "Slice.thmx",
    "trek": "Trek.thmx",
    "vapor trail": "Vapor Trail.thmx",
    "vivid": "Vivid.thmx",
    "waveform": "Waveform.thmx",
    "wisp": "Wisp.thmx",
}

# A1 single cell: optional $, 1-3 letters, optional $, 1-7 digits.
_CELL_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?([1-9][0-9]{0,6})$")
# Optional sheet prefix followed by A1 or A1:B2 range.
_RANGE_RE = re.compile(
    r"^(?:(?:'[^']+'|[A-Za-z0-9_.\- ]+)!)?"
    r"(\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6})"
    r"(?::(\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6}))?$"
)
_SHEET_PREFIX_RE = re.compile(r"^(?:'([^']+)'|([A-Za-z0-9_.\- ]+))!(.+)$")
_STYLE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")
_COLUMN_LETTER_RE = re.compile(r"^[A-Za-z]{1,3}$")
_COLUMN_INDEX_RE = re.compile(r"^[1-9][0-9]{0,4}$")

# Word object model constants (Wd* enumerations).
_WD_STYLE_NORMAL = -1
_WD_STYLE_TYPE_TABLE = 3
_WD_LIST_NO_NUMBERING = 0
_WD_UNDERLINE_NONE = 0
_WD_UNDERLINE_SINGLE = 1
_WD_WITH_IN_TABLE = 12
_WD_SEPARATE_BY_TABS = 1
_WD_WORD9_TABLE_BEHAVIOR = 1  # Visible borders.
_WD_AUTO_FIT_WINDOW = 2
_WD_FIND_STOP = 0
_WD_COLLAPSE_END = 0
_WD_REPLACE_NONE = 0
_WD_REPLACE_ONE = 1
_WD_REPLACE_ALL = 2
_WD_EXPORT_FORMAT_PDF = 17
_WORD_ALIGNMENTS: dict[str, int] = {"left": 0, "center": 1, "right": 2, "justify": 3}

# English and German names (umlauts as ae/oe/ue) of built-in styles -> WdBuiltinStyle.
# Word documents only the localized name as valid, the constant works in any language.
_WORD_BUILTIN_STYLES: dict[str, int] = {
    "normal": _WD_STYLE_NORMAL,
    "standard": _WD_STYLE_NORMAL,
    "title": -63,
    "titel": -63,
    "subtitle": -75,
    "untertitel": -75,
    "list bullet": -49,
    "aufzaehlungszeichen": -49,
    "list number": -50,
    "listennummer": -50,
    **{f"heading {level}": -1 - level for level in range(1, 10)},
    **{f"ueberschrift {level}": -1 - level for level in range(1, 10)},
}
_UMLAUT_SPELLINGS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})

# Control characters except tab and line breaks; Word reads some as cell or field marks.
_WORD_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Text that already brings its own list marker: "2. ", "2) ", "1.2 ", "a) ", "- ".
_WORD_LIST_MARKER_RE = re.compile(
    r"^\s*(?:\(?\d{1,3}(?:\.\d{1,3})*[.)]|\d{1,3}(?:\.\d{1,3})+|\(?[a-z]\)|[-*•–])(?:\s|$)"
)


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


def _column_key_label(key: Any) -> str | None:
    """Return the column label for a label or 1-based index key, else None."""
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        index = key
    elif isinstance(key, str):
        text = key.strip()
        if _COLUMN_INDEX_RE.fullmatch(text):
            index = int(text)
        elif _COLUMN_LETTER_RE.fullmatch(text):
            index = _col_to_index(text)
        else:
            return None
    else:
        return None
    return _index_to_col(index) if 1 <= index <= MAX_COLUMNS else None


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


def _split_sheet_prefix(cell_range: str) -> tuple[str | None, str]:
    """Split an optional ``Sheet!`` or ``'Sheet name'!`` prefix from a range."""
    raw = str(cell_range or "").strip()
    match = _SHEET_PREFIX_RE.match(raw)
    if not match:
        return None, raw
    sheet = match.group(1) if match.group(1) is not None else match.group(2)
    return str(sheet).strip(), match.group(3)


def _resolve_range_sheet(
    explicit_sheet: str | None,
    range_sheet: str | None,
) -> str | None:
    explicit = str(explicit_sheet).strip() if explicit_sheet is not None else ""
    prefixed = str(range_sheet).strip() if range_sheet is not None else ""
    if explicit and prefixed:
        if explicit.casefold() != prefixed.casefold():
            raise ValueError(
                f"conflicting sheet arguments: sheet={explicit!r} does not match "
                f"range prefix {prefixed!r}"
            )
        return prefixed
    return explicit or prefixed or None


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


def _readback_range(
    rng: Any,
    start_row: int,
    start_col: int,
    total_cells: int,
) -> dict[str, Any]:
    """Read back written cells in one COM call without ever failing the write."""
    try:
        raw_rows = _normalize_2d_values(rng.Value)
    except Exception as exc:
        return {"errors": [], "readback_error": str(exc)}
    include_values = total_cells <= _READBACK_MAX_VALUES_CELLS
    values: list[list[Any]] = []
    errors: list[dict[str, str]] = []
    for row_offset, row in enumerate(raw_rows):
        mapped_row: list[Any] | None = [] if include_values else None
        for col_offset, val in enumerate(row):
            # Only exact ints map to CVErr; pywin32 returns numeric cells as float.
            if type(val) is int and val in _EXCEL_CVERR:
                err_text = _EXCEL_CVERR[val]
                if mapped_row is not None:
                    mapped_row.append(err_text)
                if len(errors) < _READBACK_MAX_ERRORS:
                    cell_addr = f"{_index_to_col(start_col + col_offset)}{start_row + row_offset}"
                    errors.append({"cell": cell_addr, "error": err_text})
            elif mapped_row is not None:
                mapped_row.append(val)
        if mapped_row is not None:
            values.append(mapped_row)
    out: dict[str, Any] = {"errors": errors}
    if include_values:
        out["values"] = values
    return out


def _flatten_row(raw: Any) -> list[Any]:
    rows = _normalize_2d_values(raw)
    if not rows:
        return []
    return rows[0]


def _bounded_float(
    value: Any,
    minimum: float,
    maximum: float,
) -> float | None:
    """Return a finite float within [minimum, maximum] or None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < minimum or number > maximum:
        return None
    return number


def _office_app_from_window(main_class: str, document_class: str) -> Any | None:
    """Attach to a running Office app via AccessibleObjectFromWindow.

    An Office app may not register in the Running Object Table (ROT) until it
    loses focus once. Querying OBJID_NATIVEOM on an existing document window
    reaches the live Application object immediately without spawning a new process.
    """
    try:
        import ctypes
        from ctypes import wintypes

        import pythoncom  # type: ignore[import-not-found]
        import win32com.client  # type: ignore[import-not-found]
    except Exception:
        return None

    user32 = ctypes.windll.user32
    oleacc = ctypes.windll.oleacc
    found_hwnds: list[int] = []

    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _collect_document(hwnd: int, _lparam: int) -> bool:
        buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, buf, 64) and buf.value == document_class:
            found_hwnds.append(int(hwnd))
            return False
        return True

    def _collect_main(hwnd: int, _lparam: int) -> bool:
        buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, buf, 64) and buf.value == main_class:
            user32.EnumChildWindows(hwnd, enum_proc_t(_collect_document), 0)
            if found_hwnds:
                return False
        return True

    user32.EnumWindows(enum_proc_t(_collect_main), 0)
    if not found_hwnds:
        return None

    # OBJID_NATIVEOM = 0xFFFFFFF0 (-16), IID_IDispatch
    iid_bytes = bytes(pythoncom.IID_IDispatch)
    iid_buf = (ctypes.c_byte * 16).from_buffer_copy(iid_bytes)
    ppv = ctypes.c_void_p()
    hr = oleacc.AccessibleObjectFromWindow(
        wintypes.HWND(found_hwnds[0]),
        ctypes.c_uint(0xFFFFFFF0),
        ctypes.byref(iid_buf),
        ctypes.byref(ppv),
    )
    if hr != 0 or not ppv.value:
        return None
    try:
        disp = pythoncom.ObjectFromAddress(ppv.value, pythoncom.IID_IDispatch)
        win = win32com.client.Dispatch(disp)
        return getattr(win, "Application", None)
    except Exception:
        return None


def _excel_app_from_window() -> Any | None:
    return _office_app_from_window("XLMAIN", "EXCEL7")


def _word_app_from_window() -> Any | None:
    # Outlook hosts ``_WwG`` editors too, so the main window class must match.
    return _office_app_from_window("OpusApp", "_WwG")


class _OfficeNotRunningError(RuntimeError):
    """Raised when no running Office COM instance is available."""


def _default_com_factory(prog_id: str) -> Any:
    """Lazily import ``win32com.client`` and attach to a running Office app.

    Never falls back to ``Dispatch(prog_id)`` so missing Office apps fail fast
    instead of spawning invisible empty background instances.
    """
    try:
        import pythoncom  # type: ignore[import-not-found]

        pythoncom.CoInitialize()
    except Exception:
        pass

    import win32com.client  # type: ignore[import-not-found]

    try:
        return win32com.client.GetActiveObject(prog_id)
    except Exception as exc:
        app = None
        if prog_id == _EXCEL_PROG_ID:
            app = _excel_app_from_window()
        elif prog_id == _WORD_PROG_ID:
            app = _word_app_from_window()
        if app is not None:
            return app
        raise _OfficeNotRunningError(
            f"{prog_id} is not running or not registered in ROT: {exc}"
        ) from exc


def _error(code: str, message: str, *, op: str | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "code": code, "error": message}
    if op is not None:
        payload["op"] = op
    payload.update(extra)
    return payload


def _iter_collection(collection: Any) -> list[Any]:
    if collection is None:
        return []
    try:
        return list(collection)
    except TypeError:
        count = int(getattr(collection, "Count", 0) or 0)
        item = getattr(collection, "Item", None)
        if callable(item):
            return [item(i) for i in range(1, count + 1)]
        return []


def _resolve_worksheet(
    app: Any,
    wb: Any,
    sheet: str | None,
    op: str,
) -> tuple[Any | None, dict[str, Any] | None]:
    if sheet is not None and str(sheet).strip():
        sheet_name = str(sheet).strip()
        worksheets = getattr(wb, "Worksheets", None) if wb is not None else None
        if worksheets is None:
            return None, _error(
                "sheet_not_found",
                f"Worksheet {sheet_name!r} not found (no Worksheets collection)",
                op=op,
            )
        try:
            ws = worksheets(sheet_name)
        except Exception as exc:
            return None, _error(
                "sheet_not_found",
                f"Worksheet {sheet_name!r} not found: {exc}",
                op=op,
            )
        if ws is None:
            return None, _error("sheet_not_found", f"Worksheet {sheet_name!r} not found", op=op)
        return ws, None

    ws = (getattr(wb, "ActiveSheet", None) if wb is not None else None) or getattr(
        app, "ActiveSheet", None
    )
    if ws is None:
        return None, _error("no_active_sheet", "No active Excel worksheet", op=op)
    return ws, None


def _find_list_object(ws: Any, cell_range: str, table_name: str) -> Any | None:
    """Return the worksheet table that covers exactly ``cell_range`` or has ``table_name``.

    The exact range wins, so a call never restyles another table than the one it
    points at just because the requested name is already taken.
    """
    target = _parse_range(cell_range)
    named: Any | None = None
    for list_obj in _iter_collection(getattr(ws, "ListObjects", None)):
        address = getattr(getattr(list_obj, "Range", None), "Address", None)
        try:
            if _parse_range(address) == target:
                return list_obj
        except ValueError:
            pass  # An unreadable address can still match by name.
        name = str(getattr(list_obj, "Name", "") or "")
        if named is None and table_name and name.casefold() == table_name.casefold():
            named = list_obj
    return named


def _fit_table_to_range(ws: Any, list_obj: Any, cell_range: str, op: str) -> dict[str, Any] | None:
    """Make an existing table cover exactly ``cell_range``, or return why it cannot.

    A table that grew or shrank in place keeps its top-left cell and is resized. Any
    other range belongs to a different table that only shares the name.
    """
    target = _parse_range(cell_range)
    address = str(getattr(getattr(list_obj, "Range", None), "Address", "") or "")
    try:
        current = _parse_range(address)
    except ValueError:
        current = None  # Unknown position: never guess.
    if current == target:
        return None
    if current is not None and current[0] == target[0]:
        list_obj.Resize(ws.Range(cell_range))
        return None
    name = str(getattr(list_obj, "Name", "") or "")
    return _error(
        "table_range_mismatch",
        f"table_range_mismatch: table {name!r} covers {address or 'an unknown range'}, "
        f"not {cell_range}; use its range or another table_name",
        op=op,
        table_name=name,
        range=address,
        requested_range=cell_range,
    )


def _worksheet_used_dims(ws: Any) -> tuple[int, int]:
    used = getattr(ws, "UsedRange", None)
    if used is None:
        return 0, 0
    rows = getattr(getattr(used, "Rows", None), "Count", None)
    cols = getattr(getattr(used, "Columns", None), "Count", None)
    try:
        if rows is not None and cols is not None:
            return max(0, int(rows)), max(0, int(cols))
    except (TypeError, ValueError):
        pass
    address = str(getattr(used, "Address", "") or "")
    if address:
        try:
            (r1, c1), (r2, c2) = _parse_range(address)
            return r2 - r1 + 1, c2 - c1 + 1
        except ValueError:
            pass
    return 0, 0


def _iter_paragraphs(paragraphs: Any, count: int) -> list[Any]:
    if paragraphs is None:
        return []
    try:
        return list(paragraphs)
    except TypeError:
        item = getattr(paragraphs, "Item", None)
        if callable(item):
            return [item(i) for i in range(1, count + 1)]
        return []


def _validate_formula(formula: Any) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(formula, str):
        return None, _error("invalid_formula", "formula must be a string")
    text = formula.strip()
    if not text or not text.startswith("="):
        return None, _error("invalid_formula", "formula must start with '='")
    if len(text) > MAX_FORMULA_CHARS:
        return None, _error(
            "formula_too_long",
            f"Formula length {len(text)} exceeds max {MAX_FORMULA_CHARS}",
        )
    if "\x00" in text:
        return None, _error("invalid_formula", "formula contains NUL byte")
    match = DANGEROUS_FORMULA_RE.search(text)
    if match:
        return None, _error(
            "formula_blocked",
            f"Formula blocked by injection guard (matched {match.group(0)!r})",
        )
    return text, None


def _validate_write_cell(value: Any) -> dict[str, Any] | None:
    """Reject string cell values that Excel would interpret as injection."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.startswith("="):
        _, err = _validate_formula(text)
        return err
    if text[0] in ("+", "-", "@"):
        match = DANGEROUS_FORMULA_RE.search(text)
        if match or "|" in text:
            matched = match.group(0) if match else "|"
            return _error(
                "formula_blocked",
                f"Cell value blocked by injection guard (matched {matched!r})",
            )
    return None


def _office_themes_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return base / "Microsoft" / "Templates" / "Document Themes"


def _office_theme_dirs() -> list[Path]:
    dirs: list[Path] = [_office_themes_dir()]
    for env_key in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
        root = os.environ.get(env_key)
        if not root:
            continue
        office_root = Path(root) / "Microsoft Office"
        dirs.append(office_root / "root" / "Document Themes 16")
        dirs.append(office_root / "Document Themes 16")
    return dirs


def _resolve_theme_path(theme_path_or_name: Any) -> tuple[Path | None, dict[str, Any] | None]:
    if not isinstance(theme_path_or_name, str):
        return None, _error("invalid_theme", "theme must be a string")
    raw = theme_path_or_name.strip()
    if not raw:
        return None, _error("invalid_theme", "theme must not be empty")
    if "\x00" in raw:
        return None, _error("invalid_theme", "theme contains NUL byte")
    normalized = raw.replace("/", "\\")
    windows_path = PureWindowsPath(normalized)
    is_remote_or_unc = (
        "://" in raw
        or normalized.startswith("\\\\")
        or raw.startswith("\\")
        or windows_path.drive.startswith("\\\\")
        or (os.name == "nt" and normalized.startswith("\\"))
    )
    if is_remote_or_unc:
        return None, _error(
            "invalid_theme",
            f"Remote/UNC theme paths are not allowed: {theme_path_or_name!r}",
        )

    builtin = _BUILTIN_THEME_FILENAMES.get(raw.casefold())
    if builtin is not None:
        searched = [d / builtin for d in _office_theme_dirs()]
        for candidate in searched:
            if candidate.is_file():
                return candidate, None
        return None, _error(
            "theme_not_found",
            f"Built-in Office theme file is not available on this host: {searched[0]}",
        )

    if any(part == ".." for part in Path(raw).parts):
        return None, _error("invalid_theme", "theme path traversal is not allowed")
    path = Path(raw)
    if path.suffix.casefold() != ".thmx":
        return None, _error(
            "invalid_theme",
            f"Theme file must have a .thmx extension: {theme_path_or_name!r}",
        )
    if not path.is_file():
        return None, _error(
            "theme_not_found",
            f"Theme file not found on host: {path}",
        )
    return path, None


def _required_bool(name: str, value: Any) -> bool:
    """Return a bool; reject strings such as ``"false"``, which are truthy."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false (got {value!r})")
    return value


def _optional_bool(name: str, value: Any) -> bool | None:
    return None if value is None else _required_bool(name, value)


def _optional_word_name(name: str, value: Any) -> str | None:
    """Return a stripped style or font name, or None when it is not given."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    text = value.strip()
    if len(text) > MAX_WORD_NAME_CHARS or not text.isprintable():
        raise ValueError(
            f"{name} must be printable and at most {MAX_WORD_NAME_CHARS} characters"
        )
    return text


@dataclass(frozen=True)
class _WordFormat:
    """Validated paragraph formatting; None leaves a property unchanged."""

    style: str | None
    bold: bool | None
    italic: bool | None
    underline: bool | None
    font_name: str | None
    font_size: float | None
    alignment: str | None

    @classmethod
    def parse(
        cls,
        *,
        style: Any,
        bold: Any,
        italic: Any,
        underline: Any,
        font_name: Any,
        font_size: Any,
        alignment: Any,
    ) -> _WordFormat:
        """Validate raw arguments, or raise ``ValueError``."""
        size: float | None = None
        if font_size is not None:
            size = _bounded_float(font_size, MIN_WORD_FONT_SIZE, MAX_WORD_FONT_SIZE)
            if size is None:
                raise ValueError(
                    f"font_size must be a finite number between {MIN_WORD_FONT_SIZE} "
                    f"and {MAX_WORD_FONT_SIZE} (got {font_size!r})"
                )
        align: str | None = None
        if alignment is not None:
            align = str(alignment).strip().lower()
            if align not in _WORD_ALIGNMENTS:
                raise ValueError(
                    f"alignment must be one of {sorted(_WORD_ALIGNMENTS)} (got {alignment!r})"
                )
        return cls(
            style=_optional_word_name("style", style),
            bold=_optional_bool("bold", bold),
            italic=_optional_bool("italic", italic),
            underline=_optional_bool("underline", underline),
            font_name=_optional_word_name("font_name", font_name),
            font_size=size,
            alignment=align,
        )

    def requested(self) -> dict[str, Any]:
        """Return only the properties the caller asked for."""
        return {name: value for name, value in asdict(self).items() if value is not None}

    def apply_direct(self, paragraph: Any, text_range: Any) -> None:
        """Set everything but the style, which must be applied first."""
        font = text_range.Font
        if self.bold is not None:
            font.Bold = self.bold
        if self.italic is not None:
            font.Italic = self.italic
        if self.underline is not None:
            font.Underline = _WD_UNDERLINE_SINGLE if self.underline else _WD_UNDERLINE_NONE
        if self.font_name is not None:
            font.Name = self.font_name
        if self.font_size is not None:
            font.Size = self.font_size
        if self.alignment is not None:
            paragraph.Alignment = _WORD_ALIGNMENTS[self.alignment]


def _clean_word_text(text: str) -> str:
    """Drop control characters and unify line breaks to ``\\n``."""
    return _WORD_CONTROL_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _parse_word_paragraphs(text: Any, paragraphs: Any) -> list[str]:
    """Return one entry per paragraph; a line break starts a new paragraph."""
    if (text is None) == (paragraphs is None):
        raise ValueError("pass either text or paragraphs")
    entries = [text] if paragraphs is None else paragraphs
    if not isinstance(entries, (list, tuple)) or not all(isinstance(e, str) for e in entries):
        raise ValueError("text must be a string and paragraphs a list of strings")
    lines: list[str] = []
    for entry in entries:
        lines.extend(_clean_word_text(entry).removesuffix("\n").split("\n"))
    if not any(line.strip() for line in lines):
        raise ValueError("there is no text to append")
    if len(lines) > MAX_WORD_PARAGRAPHS:
        raise ValueError(f"{len(lines)} paragraphs exceed max {MAX_WORD_PARAGRAPHS}")
    return lines


def _word_cell_text(value: Any) -> str:
    """Return cell text without the tabs and line breaks that separate cells and rows."""
    if isinstance(value, (list, tuple, dict, set)):
        raise ValueError("table cells must be single values")
    if value is None:
        return ""
    text = _clean_word_text(str(_json_scalar(value))).strip("\n")
    # A vertical tab is Word's line break inside a paragraph.
    return text.replace("\t", " ").replace("\n", "\v")


def _parse_word_table(rows: Any) -> list[list[str]]:
    """Return a bounded rectangular grid of clean cell texts, or raise ``ValueError``."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a non-empty 2D list")
    if not all(isinstance(row, (list, tuple)) for row in rows):
        raise ValueError("each row must be a list")
    columns = max(len(row) for row in rows)
    if columns == 0:
        raise ValueError("rows must contain at least one column")
    if len(rows) > MAX_WORD_TABLE_ROWS or columns > MAX_WORD_TABLE_COLUMNS:
        raise ValueError(
            f"table of {len(rows)} x {columns} exceeds max "
            f"{MAX_WORD_TABLE_ROWS} rows x {MAX_WORD_TABLE_COLUMNS} columns"
        )
    grid = [
        [_word_cell_text(cell) for cell in row] + [""] * (columns - len(row)) for row in rows
    ]
    total_chars = sum(len(cell) for row in grid for cell in row)
    if total_chars > MAX_WORD_TABLE_CHARS:
        raise ValueError(f"table text of {total_chars} chars exceeds max {MAX_WORD_TABLE_CHARS}")
    return grid


def _word_search_literal(name: str, text: Any) -> str:
    """Escape text for Word's Find so that it matches or inserts exactly that text.

    Unescaped, ``^c`` in a replacement pastes the clipboard and ``^?`` matches any
    character.
    """
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string")
    if _WORD_CONTROL_RE.search(text):
        raise ValueError(f"{name} contains control characters")
    escaped = _clean_word_text(text).replace("^", "^^").replace("\n", "^p").replace("\t", "^t")
    if len(escaped) > MAX_WORD_FIND_CHARS:
        raise ValueError(f"{name} exceeds Word's limit of {MAX_WORD_FIND_CHARS} characters")
    return escaped


def _resolve_pdf_path(path: Any, overwrite: bool) -> Path:
    """Return a writable local ``.pdf`` path, or raise ``ValueError``.

    Every check on the text runs before the file system is touched, because even
    probing a UNC path sends the user's credentials to that server.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    if not path.isprintable():
        raise ValueError("path contains control or invisible characters")
    windows_path = PureWindowsPath(path.strip())
    if not re.fullmatch(r"[A-Za-z]:", windows_path.drive) or not windows_path.root:
        raise ValueError(
            f"path must be absolute on a local drive, not relative, a URL or UNC: {path!r}"
        )
    folders_and_name = windows_path.parts[1:]
    if ".." in folders_and_name:
        raise ValueError("path traversal is not allowed")
    if any(re.search(r'[<>:"|?*]', part) for part in folders_and_name):
        raise ValueError(f"path contains characters Windows does not allow: {path!r}")
    if windows_path.suffix.casefold() != ".pdf":
        raise ValueError(f"path must have a .pdf extension: {path!r}")

    pdf_path = Path(windows_path)
    # Mapped drives and links resolve to the UNC path behind them.
    if str(pdf_path.resolve()).startswith("\\\\"):
        raise ValueError(f"path must not lead to a network location: {path!r}")
    if not pdf_path.parent.is_dir():
        raise ValueError(f"folder does not exist: {pdf_path.parent}")
    if pdf_path.exists() and not overwrite:
        raise ValueError(f"file already exists, pass overwrite=True to replace it: {pdf_path}")
    return pdf_path


def _resolve_word_style(
    doc: Any,
    style: str,
    op: str,
    *,
    for_table: bool = False,
) -> tuple[str | None, dict[str, Any] | None]:
    """Return the localized style name, checked before the document is changed."""
    try:
        style_obj = doc.Styles(style)
    except Exception as exc:
        builtin_id = _WORD_BUILTIN_STYLES.get(style.casefold().translate(_UMLAUT_SPELLINGS))
        if builtin_id is None:
            return None, _error(
                "style_not_found",
                f"Word style {style!r} not found, use its name in this Word language: {exc}",
                op=op,
            )
        style_obj = doc.Styles(builtin_id)
    if (style_obj.Type == _WD_STYLE_TYPE_TABLE) != for_table:
        expected = "table" if for_table else "paragraph"
        return None, _error("invalid_style", f"{style!r} is not a {expected} style", op=op)
    return str(style_obj.NameLocal), None


def _is_last_word_paragraph_empty(doc: Any) -> bool:
    return str(doc.Paragraphs.Last.Range.Text) in ("", "\r")


def _start_word_paragraph(doc: Any, style: str | int, *, reuse_empty: bool) -> None:
    """Make the last paragraph an empty one that has only ``style`` as formatting.

    Word copies style, fonts and list numbering of the previous paragraph into a new
    one. An inherited number would collide with text such as "2. Paint".
    """
    if not (reuse_empty and _is_last_word_paragraph_empty(doc)):
        doc.Content.InsertParagraphAfter()
    paragraph = doc.Paragraphs.Last
    paragraph.Range.ListFormat.RemoveNumbers()
    paragraph.Style = style
    # Also lifts the "no number" that RemoveNumbers sets, so a numbered style counts on.
    paragraph.Reset()
    paragraph.Range.Font.Reset()


def _remove_duplicate_numbering(paragraph: Any) -> bool:
    """Drop a style's automatic number when the text brings its own ("2. 2. Paint")."""
    text_range = paragraph.Range
    list_format = text_range.ListFormat
    if list_format.ListType == _WD_LIST_NO_NUMBERING:
        return False
    if not _WORD_LIST_MARKER_RE.match(str(text_range.Text)):
        return False
    list_format.RemoveNumbers()
    return True


@dataclass
class _BatchContext:
    """Thread-local COM attach cache scoped strictly to a single ``office_batch`` call."""

    owner: OfficeComAdapter
    apps: dict[str, Any] = field(default_factory=dict)
    acquisitions: int = 0
    current_op_mutating: bool = False
    screen_updating_checked: set[str] = field(default_factory=set)
    saved_screen_updating: dict[str, tuple[Any, Any]] = field(default_factory=dict)


def _op_prog_id(op: str) -> str | None:
    if op.startswith("excel_"):
        return _EXCEL_PROG_ID
    if op.startswith("word_"):
        return _WORD_PROG_ID
    return None


def _suppress_screen_updating(batch_ctx: _BatchContext, prog_id: str, app: Any) -> None:
    if prog_id in batch_ctx.screen_updating_checked:
        return
    batch_ctx.screen_updating_checked.add(prog_id)
    try:
        original = app.ScreenUpdating
    except Exception:
        return
    try:
        app.ScreenUpdating = False
    except Exception:
        return
    batch_ctx.saved_screen_updating[prog_id] = (app, original)


def _validate_range_sheet_conflict(
    op: str, call_kwargs: Mapping[str, Any]
) -> dict[str, Any] | None:
    range_key = _RANGE_PARAM_BY_OP.get(op)
    if range_key is None or range_key not in call_kwargs:
        return None
    raw_range = call_kwargs[range_key]
    if not isinstance(raw_range, str):
        return _error("invalid_range", f"{range_key} must be a string", op=op)
    range_sheet, _ = _split_sheet_prefix(raw_range)
    try:
        _resolve_range_sheet(call_kwargs.get("sheet"), range_sheet)
    except ValueError as exc:
        return _error("invalid_args", str(exc), op=op)
    return None


class OfficeComAdapter:
    """Scoped, allowlisted Windows COM adapter for Excel and Word."""

    def __init__(self, com_factory: Callable[[str], Any] | None = None) -> None:
        self._com_factory = com_factory

    def _active_batch_context(self) -> _BatchContext | None:
        ctx = getattr(_BATCH_STATE, "context", None)
        if ctx is not None and ctx.owner is self:
            return ctx
        return None

    def _get_app(self, prog_id: str, op: str) -> tuple[Any | None, dict[str, Any] | None]:
        batch_ctx = self._active_batch_context()
        if batch_ctx is not None and prog_id in batch_ctx.apps:
            return batch_ctx.apps[prog_id], None
        factory = self._com_factory or _default_com_factory
        try:
            app = factory(prog_id)
        except ImportError as exc:
            return None, _error("com_unavailable", f"win32com.client unavailable: {exc}", op=op)
        except _OfficeNotRunningError as exc:
            return None, _error("office_not_running", str(exc), op=op)
        except Exception as exc:
            return None, _error("com_error", f"failed to acquire {prog_id}: {exc}", op=op)
        if app is None:
            return None, _error("com_unavailable", f"no COM instance for {prog_id}", op=op)
        if batch_ctx is not None:
            batch_ctx.apps[prog_id] = app
            batch_ctx.acquisitions += 1
            if batch_ctx.current_op_mutating:
                _suppress_screen_updating(batch_ctx, prog_id, app)
        return app, None

    def _get_word_document(self, op: str) -> tuple[Any | None, dict[str, Any] | None]:
        app, err = self._get_app(_WORD_PROG_ID, op)
        if err is not None:
            return None, err
        # Word raises instead of returning None for ActiveDocument without a document.
        documents = getattr(app, "Documents", None)
        has_no_documents = documents is not None and documents.Count == 0
        doc = None if has_no_documents else getattr(app, "ActiveDocument", None)
        if doc is None:
            return None, _error("no_active_document", "No active Word document", op=op)
        return doc, None

    def _prepare_call(
        self,
        op: str,
        kwargs: Mapping[str, Any],
        *,
        allowed_ops: frozenset[str] = ALLOWLIST_OPS,
        default_sheet: str | None = None,
    ) -> tuple[Callable[..., dict[str, Any]] | None, dict[str, Any] | None, dict[str, Any] | None]:
        if not isinstance(op, str) or op not in allowed_ops:
            if allowed_ops is BATCHABLE_OFFICE_OPS and op == "office_batch":
                msg = "nested office_batch is not allowed"
            elif allowed_ops is BATCHABLE_OFFICE_OPS and op == "excel_copy_range":
                msg = "excel_copy_range is not allowed inside office_batch"
            else:
                msg = f"Operation {op!r} is not allowed; permitted ops: {sorted(allowed_ops)}"
            return None, None, _error("unsupported_op", msg, op=op)
        call_kwargs = dict(kwargs)
        if "range" in call_kwargs:
            if op in {
                "excel_read_range",
                "excel_auto_fit",
                "excel_format_table",
                "excel_set_layout",
                "excel_copy_range",
            } and "cell_range" not in call_kwargs:
                call_kwargs["cell_range"] = call_kwargs.pop("range")
            elif op == "excel_add_formula" and "cell_ref" not in call_kwargs:
                call_kwargs["cell_ref"] = call_kwargs.pop("range")
            elif op == "excel_write_range" and "start_cell" not in call_kwargs:
                raw_range = str(call_kwargs.pop("range") or "").strip()
                call_kwargs["start_cell"] = raw_range.split(":", 1)[0]
        if op == "excel_write_range" and "rows" not in call_kwargs:
            if "values" in call_kwargs:
                call_kwargs["rows"] = call_kwargs.pop("values")
            elif "data" in call_kwargs:
                call_kwargs["rows"] = call_kwargs.pop("data")
        if op == "excel_format_table" and "style" in call_kwargs and "style_name" not in call_kwargs:
            call_kwargs["style_name"] = call_kwargs.pop("style")
        if op == "excel_apply_theme" and "theme" in call_kwargs and "theme_path_or_name" not in call_kwargs:
            call_kwargs["theme_path_or_name"] = call_kwargs.pop("theme")
        handler = getattr(self, op)
        sig = inspect.signature(handler)
        if default_sheet is not None and "sheet" in sig.parameters and "sheet" not in call_kwargs:
            call_kwargs["sheet"] = default_sheet
        try:
            sig.bind(**call_kwargs)
        except TypeError as exc:
            return None, None, _error("invalid_args", str(exc), op=op)
        return handler, call_kwargs, None

    def execute(self, op: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch an allowlisted Office COM operation."""
        handler, call_kwargs, err = self._prepare_call(op, kwargs)
        if err is not None:
            return err
        assert handler is not None and call_kwargs is not None
        try:
            return handler(**call_kwargs)
        except Exception as exc:
            return _error("com_error", str(exc), op=op)

    def _batch_validation_error(
        self,
        code: str,
        message: str,
        *,
        ops_total: int,
        failed_index: int | None,
        started: float,
    ) -> dict[str, Any]:
        return _error(
            code,
            message,
            op="office_batch",
            ops_total=ops_total,
            completed=0,
            failed_index=failed_index,
            not_run=ops_total,
            acquisitions=0,
            ms=round((time.perf_counter() - started) * 1000.0, 3),
            results=[],
        )

    def office_batch(
        self,
        ops: Sequence[Mapping[str, Any]],
        sheet: str | None = None,
        stop_on_error: bool = True,
    ) -> dict[str, Any]:
        """Run up to ``MAX_BATCH_OPS`` allowlisted Office ops reusing one COM attach per app.

        Validates every item upfront before acquiring any COM object. Reuses a
        thread-local app handle strictly for the duration of this call (never cached
        across calls) and suppresses/restores ``ScreenUpdating`` around mutations.

        There is no rollback: if an item fails mid-batch, changes made by earlier
        items remain in the open document or workbook (still unsaved).
        """
        started = time.perf_counter()
        if not isinstance(ops, (list, tuple)):
            return self._batch_validation_error(
                "invalid_args",
                "ops must be a non-empty list of operation objects",
                ops_total=0,
                failed_index=None,
                started=started,
            )
        ops_total = len(ops)
        if ops_total < 1 or ops_total > MAX_BATCH_OPS:
            return self._batch_validation_error(
                "invalid_args",
                f"office_batch accepts between 1 and {MAX_BATCH_OPS} ops (got {ops_total})",
                ops_total=ops_total,
                failed_index=None,
                started=started,
            )
        if sheet is not None and not isinstance(sheet, str):
            return self._batch_validation_error(
                "invalid_args",
                "sheet must be a string",
                ops_total=ops_total,
                failed_index=None,
                started=started,
            )
        try:
            halt_on_error = _required_bool("stop_on_error", stop_on_error)
        except ValueError as exc:
            return self._batch_validation_error(
                "invalid_args",
                str(exc),
                ops_total=ops_total,
                failed_index=None,
                started=started,
            )

        prepared: list[tuple[str, Callable[..., dict[str, Any]], dict[str, Any]]] = []
        for idx, item in enumerate(ops):
            if not isinstance(item, dict):
                return self._batch_validation_error(
                    "invalid_args",
                    f"item {idx}: each batch op must be a dict",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            has_op = "op" in item
            has_subop = "subop" in item
            if not has_op and not has_subop:
                return self._batch_validation_error(
                    "invalid_args",
                    f"item {idx}: batch op must specify 'op' or 'subop'",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            if has_op and has_subop and item["op"] != item["subop"]:
                return self._batch_validation_error(
                    "invalid_args",
                    f"item {idx}: conflicting 'op' ({item['op']!r}) and 'subop' ({item['subop']!r})",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            raw_op = item["op"] if has_op else item["subop"]
            if not isinstance(raw_op, str) or not raw_op.strip():
                return self._batch_validation_error(
                    "invalid_args",
                    f"item {idx}: op must be a non-empty string",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            item_op = raw_op.strip()
            item_kwargs = {
                k: v for k, v in item.items() if k not in ("op", "subop") and v is not None
            }
            handler, call_kwargs, err = self._prepare_call(
                item_op,
                item_kwargs,
                allowed_ops=BATCHABLE_OFFICE_OPS,
                default_sheet=sheet,
            )
            if err is not None:
                return self._batch_validation_error(
                    str(err["code"]),
                    f"item {idx} ({item_op}): {err['error']}",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            assert handler is not None and call_kwargs is not None
            conflict_err = _validate_range_sheet_conflict(item_op, call_kwargs)
            if conflict_err is not None:
                return self._batch_validation_error(
                    str(conflict_err["code"]),
                    f"item {idx} ({item_op}): {conflict_err['error']}",
                    ops_total=ops_total,
                    failed_index=idx,
                    started=started,
                )
            prepared.append((item_op, handler, call_kwargs))

        prev_ctx = getattr(_BATCH_STATE, "context", None)
        batch_ctx = _BatchContext(owner=self)
        _BATCH_STATE.context = batch_ctx
        results: list[dict[str, Any]] = []
        completed = 0
        failed_index: int | None = None
        first_error: dict[str, Any] | None = None
        try:
            for idx, (item_op, handler, call_kwargs) in enumerate(prepared):
                is_mutating = item_op in MUTATING_OFFICE_OPS
                batch_ctx.current_op_mutating = is_mutating
                prog_id = _op_prog_id(item_op)
                if is_mutating and prog_id is not None and prog_id in batch_ctx.apps:
                    _suppress_screen_updating(batch_ctx, prog_id, batch_ctx.apps[prog_id])
                try:
                    payload = handler(**call_kwargs)
                except Exception as exc:
                    payload = _error("com_error", str(exc), op=item_op)
                if isinstance(payload, dict) and payload.get("ok") is True:
                    completed += 1
                    results.append(
                        {"index": idx, "op": item_op, "ok": True, "payload": payload}
                    )
                else:
                    code = (
                        str(payload.get("code") or "com_error")
                        if isinstance(payload, dict)
                        else "com_error"
                    )
                    error_msg = (
                        str(payload.get("error") or "operation failed")
                        if isinstance(payload, dict)
                        else "operation failed"
                    )
                    entry = {
                        "index": idx,
                        "op": item_op,
                        "ok": False,
                        "code": code,
                        "error": error_msg,
                        "payload": payload,
                    }
                    results.append(entry)
                    if failed_index is None:
                        failed_index = idx
                        first_error = entry
                    if halt_on_error:
                        break
        finally:
            acquisitions = batch_ctx.acquisitions
            for _prog_id, (app, original) in list(batch_ctx.saved_screen_updating.items()):
                try:
                    app.ScreenUpdating = original
                except Exception:
                    pass
            batch_ctx.saved_screen_updating.clear()
            batch_ctx.apps.clear()
            _BATCH_STATE.context = prev_ctx

        not_run = ops_total - len(results) if halt_on_error else 0
        out: dict[str, Any] = {
            "ok": failed_index is None,
            "op": "office_batch",
            "ops_total": ops_total,
            "completed": completed,
            "failed_index": failed_index,
            "not_run": not_run,
            "acquisitions": acquisitions,
            "ms": round((time.perf_counter() - started) * 1000.0, 3),
            "saved": False,
            "results": results,
        }
        if first_error is not None:
            out["code"] = first_error["code"]
            out["error"] = (
                f"item {failed_index} ({first_error['op']}): {first_error['error']}"
            )
        return out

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

    def excel_read_range(
        self,
        cell_range: str,
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Read 2D values from a bounded A1 range (max ``MAX_CELLS`` cells)."""
        op = "excel_read_range"
        range_sheet, a1_range = _split_sheet_prefix(cell_range)
        try:
            count = _range_cell_count(a1_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        rng = ws.Range(a1_range)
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
            "sheet": str(getattr(ws, "Name", "")),
            "range": str(getattr(rng, "Address", a1_range)),
            "rows": rows,
            "row_count": len(rows),
            "col_count": max((len(r) for r in rows), default=0),
        }

    def excel_write_range(
        self,
        start_cell: str,
        rows: Sequence[Sequence[Any]],
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Write 2D table values atomically in one COM call (max ``MAX_CELLS`` cells)."""
        op = "excel_write_range"
        range_sheet, a1_cell = _split_sheet_prefix(start_cell)
        try:
            start_row, start_col = _parse_cell(a1_cell)
        except ValueError as exc:
            return _error("invalid_cell", str(exc), op=op)
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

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

        for row in parsed_rows:
            for cell in row:
                cell_err = _validate_write_cell(cell)
                if cell_err is not None:
                    cell_err["op"] = op
                    return cell_err

        # Pad short rows so Excel receives a rectangular 2D tuple.
        rect_rows = tuple(
            tuple(r + [None] * (num_cols - len(r))) for r in parsed_rows
        )

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        end_row = start_row + num_rows - 1
        end_col = start_col + num_cols - 1
        target_range = f"{_index_to_col(start_col)}{start_row}:{_index_to_col(end_col)}{end_row}"

        rng = ws.Range(target_range)
        rng.Value = rect_rows
        readback = _readback_range(rng, start_row, start_col, total_cells)
        return {
            "ok": True,
            "op": op,
            "sheet": str(getattr(ws, "Name", "")),
            "range": str(getattr(rng, "Address", target_range)),
            "rows_written": num_rows,
            "cols_written": num_cols,
            "cells_written": total_cells,
            **readback,
        }

    def excel_format_table(
        self,
        cell_range: str,
        style_name: str,
        has_headers: bool = True,
        table_name: str | None = None,
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Create or restyle a ListObject table and ensure autofilter.

        Excel refuses a second table on the same cells, so an existing table with
        this range or ``table_name`` is reused instead of added again. A named table
        is resized when it starts at the same cell; elsewhere it is an error.
        """
        op = "excel_format_table"
        range_sheet, a1_range = _split_sheet_prefix(cell_range)
        try:
            count = _range_cell_count(a1_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        style_clean = str(style_name or "").strip()
        if not _STYLE_RE.fullmatch(style_clean):
            return _error("invalid_style", f"invalid table style {style_name!r}", op=op)
        if table_name is not None and not isinstance(table_name, str):
            return _error("invalid_args", "table_name must be a string", op=op)
        table_name_clean = str(table_name or "").strip()

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        # The table lookup ignores any prefix, so it must search the resolved sheet.
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        list_obj = _find_list_object(ws, a1_range, table_name_clean)
        reused_existing = list_obj is not None
        if list_obj is None:
            xl_src_range = 1
            xl_yes = 1
            xl_no = 2
            list_obj = ws.ListObjects.Add(
                xl_src_range,
                ws.Range(a1_range),
                None,
                xl_yes if has_headers else xl_no,
            )
        else:
            err = _fit_table_to_range(ws, list_obj, a1_range, op)
            if err is not None:
                return err
        list_obj.TableStyle = style_clean
        list_obj.ShowAutoFilter = True
        if table_name_clean:
            try:
                list_obj.Name = table_name_clean
            except Exception as exc:
                return _error(
                    "com_error",
                    f"failed to set table name {table_name_clean!r}: {exc}",
                    op=op,
                )

        return {
            "ok": True,
            "op": op,
            "sheet": str(getattr(ws, "Name", "")),
            "table_name": str(getattr(list_obj, "Name", "")),
            "range": str(getattr(getattr(list_obj, "Range", None), "Address", a1_range)),
            "style": style_clean,
            "has_headers": bool(has_headers),
            "autofilter": bool(getattr(list_obj, "ShowAutoFilter", True)),
            "reused_existing": reused_existing,
        }

    def excel_set_layout(
        self,
        cell_range: str,
        column_width: float | None = None,
        column_widths: dict[str, float] | list[float] | None = None,
        wrap_text: bool | None = None,
        auto_fit_rows: bool = True,
        font_size: float | None = None,
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Apply bounded layout formatting to a range without saving."""
        op = "excel_set_layout"
        range_sheet, a1_range = _split_sheet_prefix(cell_range)
        try:
            count = _range_cell_count(a1_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )

        column_width_value: float | None = None
        if column_width is not None:
            column_width_value = _bounded_float(column_width, 1.0, 255.0)
            if column_width_value is None:
                return _error(
                    "invalid_args",
                    f"column_width must be a finite number between 1.0 and 255.0 (got {column_width!r})",
                    op=op,
                )

        font_size_value: float | None = None
        if font_size is not None:
            font_size_value = _bounded_float(font_size, 6.0, 72.0)
            if font_size_value is None:
                return _error(
                    "invalid_args",
                    f"font_size must be a finite number between 6.0 and 72.0 (got {font_size!r})",
                    op=op,
                )

        normalized_widths: dict[str, float] | list[float] | None = None
        if column_widths is not None:
            if isinstance(column_widths, dict):
                width_map: dict[str, float] = {}
                for raw_key, raw_width in column_widths.items():
                    col_key = _column_key_label(raw_key)
                    if col_key is None:
                        return _error(
                            "invalid_args",
                            f"invalid column key {raw_key!r}; expected A..XFD or 1..{MAX_COLUMNS}",
                            op=op,
                        )
                    width = _bounded_float(raw_width, 1.0, 255.0)
                    if width is None:
                        return _error(
                            "invalid_args",
                            f"column_widths[{raw_key!r}] must be a finite number between 1.0 and 255.0",
                            op=op,
                        )
                    width_map[col_key] = width
                normalized_widths = width_map
            elif isinstance(column_widths, list):
                (_, first_column), (_, last_column) = _parse_range(a1_range)
                column_count = last_column - first_column + 1
                if len(column_widths) > column_count:
                    return _error(
                        "invalid_args",
                        f"column_widths has {len(column_widths)} entries but range "
                        f"{cell_range!r} has only {column_count} column(s)",
                        op=op,
                    )
                width_list: list[float] = []
                for index, raw_width in enumerate(column_widths, start=1):
                    width = _bounded_float(raw_width, 1.0, 255.0)
                    if width is None:
                        return _error(
                            "invalid_args",
                            f"column_widths[{index}] must be a finite number between 1.0 and 255.0",
                            op=op,
                        )
                    width_list.append(width)
                normalized_widths = width_list
            else:
                return _error(
                    "invalid_args",
                    "column_widths must be a dict of column letters or a list of numbers",
                    op=op,
                )

        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        rng = ws.Range(a1_range)
        if wrap_text is not None:
            rng.WrapText = bool(wrap_text)
        if font_size_value is not None:
            rng.Font.Size = font_size_value
        if column_width_value is not None:
            rng.ColumnWidth = column_width_value
        if isinstance(normalized_widths, list):
            for index, width in enumerate(normalized_widths, start=1):
                rng.Columns(index).ColumnWidth = width
        elif isinstance(normalized_widths, dict):
            for col_key, width in normalized_widths.items():
                ws.Columns(col_key).ColumnWidth = width
        if auto_fit_rows:
            entire_row = getattr(rng, "EntireRow", None)
            auto_fit = getattr(entire_row, "AutoFit", None)
            if not callable(auto_fit):
                return _error("com_error", "Range.EntireRow.AutoFit is unavailable", op=op)
            auto_fit()

        return {
            "ok": True,
            "op": op,
            "workbook": str(getattr(wb, "Name", "")),
            "sheet": str(getattr(ws, "Name", "")),
            "range": str(getattr(rng, "Address", a1_range)),
            "wrap_text": bool(wrap_text) if wrap_text is not None else None,
            "font_size": font_size_value,
            "column_width": column_width_value,
            "column_widths": normalized_widths,
            "auto_fit_rows": bool(auto_fit_rows),
            "saved": False,
        }

    def excel_copy_range(
        self,
        cell_range: str,
        as_picture: bool = True,
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Copy a range to the clipboard as a crisp bitmap (default) or cells."""
        op = "excel_copy_range"
        range_sheet, a1_range = _split_sheet_prefix(cell_range)
        try:
            count = _range_cell_count(a1_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        rng = ws.Range(a1_range)
        picture = bool(as_picture)
        copied_as: str
        if picture:
            copied_as = ""
            copy_picture = getattr(rng, "CopyPicture", None)
            if callable(copy_picture):
                try:
                    copy_picture(1, 2)
                    copied_as = "bitmap"
                except (AttributeError, TypeError):
                    copied_as = ""
            if not copied_as:
                copy_method = getattr(rng, "Copy", None)
                if not callable(copy_method):
                    return _error("com_error", "Range.Copy is unavailable", op=op)
                copy_method()
                copied_as = "cells_fallback"
        else:
            copy_method = getattr(rng, "Copy", None)
            if not callable(copy_method):
                return _error("com_error", "Range.Copy is unavailable", op=op)
            copy_method()
            copied_as = "cells"

        return {
            "ok": True,
            "op": op,
            "workbook": str(getattr(wb, "Name", "")),
            "sheet": str(getattr(ws, "Name", "")),
            "range": str(getattr(rng, "Address", a1_range)),
            "as_picture": picture,
            "copied_as": copied_as,
            # Copied cells are unchecked workbook text; a picture carries none.
            "clipboard_trusted": copied_as == "bitmap",
            "saved": False,
        }

    def excel_list_sheets(self) -> dict[str, Any]:
        """Read-only list of workbook worksheets with used-range dimensions."""
        op = "excel_list_sheets"
        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err

        wb = getattr(app, "ActiveWorkbook", None)
        if wb is None:
            return _error("no_active_workbook", "No active Excel workbook", op=op)

        collection = getattr(wb, "Worksheets", None)
        if collection is None:
            collection = getattr(wb, "Sheets", None)
        if collection is None:
            return _error("no_active_sheet", "No worksheets collection", op=op)

        active_ws = getattr(wb, "ActiveSheet", None) or getattr(app, "ActiveSheet", None)
        active_name = str(getattr(active_ws, "Name", "") or "") if active_ws is not None else ""

        sheets: list[dict[str, Any]] = []
        for fallback_index, ws in enumerate(_iter_collection(collection), start=1):
            name = str(getattr(ws, "Name", "") or "")
            try:
                index = int(getattr(ws, "Index", fallback_index))
            except (TypeError, ValueError):
                index = fallback_index
            used_rows, used_cols = _worksheet_used_dims(ws)
            active = ws is active_ws or (bool(active_name) and name == active_name)
            sheets.append(
                {
                    "name": name,
                    "index": index,
                    "used_rows": used_rows,
                    "used_cols": used_cols,
                    "active": bool(active),
                }
            )

        return {
            "ok": True,
            "op": op,
            "workbook": str(getattr(wb, "Name", "")),
            "sheet_count": len(sheets),
            "sheets": sheets,
        }

    def excel_auto_fit(self, cell_range: str, sheet: str | None = None) -> dict[str, Any]:
        """Auto-fit columns for a bounded A1 range (max ``MAX_CELLS`` cells)."""
        op = "excel_auto_fit"
        range_sheet, a1_range = _split_sheet_prefix(cell_range)
        try:
            count = _range_cell_count(a1_range)
        except ValueError as exc:
            return _error("invalid_range", str(exc), op=op)
        if count > MAX_CELLS:
            return _error(
                "range_too_large",
                f"Range {cell_range!r} has {count} cells (max {MAX_CELLS})",
                op=op,
            )
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        rng = ws.Range(a1_range)
        columns = getattr(rng, "Columns", None)
        if columns is None or not callable(getattr(columns, "AutoFit", None)):
            return _error("com_error", "Range.Columns.AutoFit is unavailable", op=op)
        columns.AutoFit()

        return {
            "ok": True,
            "op": op,
            "sheet": str(getattr(ws, "Name", "")),
            "range": str(getattr(rng, "Address", a1_range)),
            "cells": count,
            "saved": False,
        }

    def excel_add_formula(
        self,
        cell_ref: str,
        formula: str,
        sheet: str | None = None,
    ) -> dict[str, Any]:
        """Write a formula to a single cell or bounded single-column range."""
        op = "excel_add_formula"
        range_sheet, a1_range = _split_sheet_prefix(cell_ref)
        try:
            (r1, c1), (r2, c2) = _parse_range(a1_range)
        except ValueError as exc:
            return _error("invalid_cell", str(exc), op=op)

        if c1 != c2:
            return _error(
                "invalid_range",
                f"Formula range must be a single cell or single column: {cell_ref!r}",
                op=op,
            )
        count = (r2 - r1 + 1) * (c2 - c1 + 1)
        if count > MAX_FORMULA_CELLS:
            return _error(
                "range_too_large",
                f"Formula range {cell_ref!r} has {count} cells (max {MAX_FORMULA_CELLS})",
                op=op,
            )
        effective_sheet = _resolve_range_sheet(sheet, range_sheet)

        formula_text, err = _validate_formula(formula)
        if err is not None:
            err["op"] = op
            return err
        assert formula_text is not None

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        ws, err = _resolve_worksheet(app, wb, effective_sheet, op)
        if err is not None:
            return err

        if r1 == r2 and c1 == c2:
            target_range = f"{_index_to_col(c1)}{r1}"
        else:
            target_range = f"{_index_to_col(c1)}{r1}:{_index_to_col(c2)}{r2}"
        rng = ws.Range(target_range)
        rng.Formula = formula_text
        readback = _readback_range(rng, r1, c1, count)

        return {
            "ok": True,
            "op": op,
            "sheet": str(getattr(ws, "Name", "")),
            "cell": target_range,
            "range": str(getattr(rng, "Address", target_range)),
            "formula": formula_text,
            "cells_written": count,
            "saved": False,
            **readback,
        }

    def excel_apply_theme(self, theme_path_or_name: str) -> dict[str, Any]:
        """Apply an allowlisted built-in or local ``.thmx`` theme (never saves)."""
        op = "excel_apply_theme"
        theme_path, err = _resolve_theme_path(theme_path_or_name)
        if err is not None:
            err["op"] = op
            return err
        assert theme_path is not None

        app, err = self._get_app(_EXCEL_PROG_ID, op)
        if err is not None:
            return err
        wb = getattr(app, "ActiveWorkbook", None)
        if wb is None:
            return _error("no_active_workbook", "No active Excel workbook", op=op)
        apply_theme = getattr(wb, "ApplyTheme", None)
        if not callable(apply_theme):
            return _error("com_error", "Workbook.ApplyTheme is unavailable", op=op)
        apply_theme(str(theme_path))

        return {
            "ok": True,
            "op": op,
            "workbook": str(getattr(wb, "Name", "")),
            "theme": str(theme_path),
            "theme_name": theme_path.name,
            "saved": False,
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

    def word_read_paragraphs(
        self, max_paragraphs: int = DEFAULT_WORD_PARAGRAPHS
    ) -> dict[str, Any]:
        """Read non-empty Word paragraphs, bounded by count and total chars."""
        op = "word_read_paragraphs"
        try:
            limit = int(max_paragraphs)
        except (TypeError, ValueError):
            return _error("invalid_args", "max_paragraphs must be an integer", op=op)
        if limit < 0:
            return _error("invalid_args", "max_paragraphs must be >= 0", op=op)
        limit = min(limit, MAX_WORD_PARAGRAPHS)

        app, err = self._get_app(_WORD_PROG_ID, op)
        if err is not None:
            return err
        doc = getattr(app, "ActiveDocument", None)
        if doc is None:
            return _error("no_active_document", "No active Word document", op=op)

        paragraphs = getattr(doc, "Paragraphs", None)
        paragraph_count = int(getattr(paragraphs, "Count", 0) or 0) if paragraphs is not None else 0
        collected: list[str] = []
        total_chars = 0
        truncated = False

        for paragraph in _iter_paragraphs(paragraphs, paragraph_count):
            if len(collected) >= limit:
                break
            range_obj = getattr(paragraph, "Range", None)
            text = str(getattr(range_obj, "Text", "") or "").strip()
            if not text:
                continue
            separator = 1 if collected else 0
            remaining = MAX_WORD_PARAGRAPH_CHARS - total_chars - separator
            if remaining <= 0:
                truncated = True
                break
            if len(text) > remaining:
                text = text[:remaining]
                truncated = True
            collected.append(text)
            total_chars += separator + len(text)
            if truncated:
                break

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "paragraph_count": paragraph_count,
            "returned_count": len(collected),
            "paragraphs": collected,
            "char_count": total_chars,
            "truncated": truncated,
        }

    def word_insert_text(self, text: str, at: str = "end") -> dict[str, Any]:
        """Insert plain text at the end or selection of the active Word document."""
        op = "word_insert_text"
        if not isinstance(text, str):
            return _error("invalid_text", "text must be a string", op=op)
        if len(text) > MAX_WORD_INSERT_CHARS:
            return _error(
                "text_too_long",
                f"Inserted text length {len(text)} exceeds max {MAX_WORD_INSERT_CHARS}",
                op=op,
            )
        if "\x00" in text:
            return _error("invalid_text", "text contains NUL byte", op=op)
        position = str(at or "").strip().lower()
        if position not in {"end", "selection"}:
            return _error("invalid_args", "at must be 'end' or 'selection'", op=op)

        app, err = self._get_app(_WORD_PROG_ID, op)
        if err is not None:
            return err
        doc = getattr(app, "ActiveDocument", None)
        if doc is None:
            return _error("no_active_document", "No active Word document", op=op)

        if position == "end":
            content = getattr(doc, "Content", None)
            insert_after = getattr(content, "InsertAfter", None)
            if not callable(insert_after):
                return _error("com_error", "Document Content.InsertAfter is unavailable", op=op)
            insert_after(text)
        else:
            selection = getattr(app, "Selection", None)
            type_text = getattr(selection, "TypeText", None)
            if not callable(type_text):
                return _error("com_error", "Application Selection.TypeText is unavailable", op=op)
            type_text(text)

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "at": position,
            "chars_inserted": len(text),
            "saved": False,
        }

    def word_append_paragraph(
        self,
        text: str | None = None,
        paragraphs: list[str] | None = None,
        insert_newline: bool = True,
        style: str | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        underline: bool | None = None,
        font_name: str | None = None,
        font_size: float | None = None,
        alignment: str | None = None,
    ) -> dict[str, Any]:
        """Append formatted paragraphs at the end of the active Word document.

        New paragraphs start from the Normal style, not from the formatting or list
        numbering of the text before them. ``insert_newline=False`` continues the last
        paragraph instead; ``style`` and ``alignment`` then apply to all of it.
        """
        op = "word_append_paragraph"
        try:
            lines = _parse_word_paragraphs(text, paragraphs)
            starts_new = _required_bool("insert_newline", insert_newline)
            word_format = _WordFormat.parse(
                style=style,
                bold=bold,
                italic=italic,
                underline=underline,
                font_name=font_name,
                font_size=font_size,
                alignment=alignment,
            )
        except ValueError as exc:
            return _error("invalid_args", str(exc), op=op)
        total_chars = sum(len(line) for line in lines)
        if total_chars > MAX_WORD_INSERT_CHARS:
            return _error(
                "text_too_long",
                f"Appended text length {total_chars} exceeds max {MAX_WORD_INSERT_CHARS}",
                op=op,
            )

        doc, err = self._get_word_document(op)
        if err is not None:
            return err
        style_name: str | None = None
        if word_format.style is not None:
            style_name, err = _resolve_word_style(doc, word_format.style, op)
            if err is not None:
                return err

        continues_last = not starts_new and not _is_last_word_paragraph_empty(doc)
        numbering_removed = False
        for index, line in enumerate(lines):
            if index == 0 and continues_last:
                start = doc.Content.End - 1  # Before the final paragraph mark.
                doc.Content.InsertAfter(line)
                text_range = doc.Range(start, doc.Content.End - 1)
                if style_name is not None:
                    doc.Paragraphs.Last.Style = style_name
            else:
                _start_word_paragraph(
                    doc,
                    _WD_STYLE_NORMAL if style_name is None else style_name,
                    reuse_empty=index == 0,
                )
                doc.Paragraphs.Last.Range.InsertBefore(line)
                text_range = doc.Paragraphs.Last.Range
            paragraph = doc.Paragraphs.Last
            if style_name is not None and _remove_duplicate_numbering(paragraph):
                numbering_removed = True
            word_format.apply_direct(paragraph, text_range)

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "paragraphs_added": len(lines) - (1 if continues_last else 0),
            "chars_inserted": total_chars,
            "formatting": word_format.requested(),
            "numbering_removed": numbering_removed,
            "saved": False,
        }

    def word_format_paragraph(
        self,
        paragraph_index: int,
        style: str | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        underline: bool | None = None,
        font_name: str | None = None,
        font_size: float | None = None,
        alignment: str | None = None,
    ) -> dict[str, Any]:
        """Format one paragraph by 1-based index; ``-1`` is the last paragraph."""
        op = "word_format_paragraph"
        if isinstance(paragraph_index, bool) or not isinstance(paragraph_index, int):
            return _error("invalid_args", "paragraph_index must be an integer", op=op)
        try:
            word_format = _WordFormat.parse(
                style=style,
                bold=bold,
                italic=italic,
                underline=underline,
                font_name=font_name,
                font_size=font_size,
                alignment=alignment,
            )
        except ValueError as exc:
            return _error("invalid_args", str(exc), op=op)
        if not word_format.requested():
            return _error("invalid_args", "pass at least one formatting argument", op=op)

        doc, err = self._get_word_document(op)
        if err is not None:
            return err
        count = int(doc.Paragraphs.Count)
        position = paragraph_index if paragraph_index >= 0 else count + 1 + paragraph_index
        if not 1 <= position <= count:
            return _error(
                "paragraph_out_of_range",
                f"paragraph_index {paragraph_index} is outside the {count} paragraphs "
                "(1-based, negative counts from the end)",
                op=op,
                paragraph_count=count,
            )
        style_name: str | None = None
        if word_format.style is not None:
            style_name, err = _resolve_word_style(doc, word_format.style, op)
            if err is not None:
                return err

        paragraph = doc.Paragraphs(position)
        numbering_removed = False
        if style_name is not None:
            paragraph.Style = style_name
            numbering_removed = _remove_duplicate_numbering(paragraph)
        word_format.apply_direct(paragraph, paragraph.Range)

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "paragraph_index": position,
            "paragraph_count": count,
            "formatting": word_format.requested(),
            "numbering_removed": numbering_removed,
            "saved": False,
        }

    def word_insert_table(
        self,
        rows: Sequence[Sequence[Any]],
        header_row: bool = False,
        style: str | None = None,
    ) -> dict[str, Any]:
        """Insert a bordered table at the end of the active Word document.

        ``header_row=True`` makes the first row bold and repeats it on every page.
        """
        op = "word_insert_table"
        try:
            grid = _parse_word_table(rows)
            has_header = _required_bool("header_row", header_row)
            requested_style = _optional_word_name("style", style)
        except ValueError as exc:
            return _error("invalid_args", str(exc), op=op)

        doc, err = self._get_word_document(op)
        if err is not None:
            return err
        style_name: str | None = None
        if requested_style is not None:
            style_name, err = _resolve_word_style(doc, requested_style, op, for_table=True)
            if err is not None:
                return err

        # Word merges two tables that have no paragraph between them.
        count = int(doc.Paragraphs.Count)
        follows_table = count > 1 and bool(
            doc.Paragraphs(count - 1).Range.Information(_WD_WITH_IN_TABLE)
        )
        _start_word_paragraph(doc, _WD_STYLE_NORMAL, reuse_empty=not follows_table)

        # Converting text needs one COM call instead of one per cell.
        start = doc.Paragraphs.Last.Range.Start
        doc.Paragraphs.Last.Range.InsertBefore("\r".join("\t".join(row) for row in grid))
        doc.Content.InsertParagraphAfter()  # Keeps a paragraph after the table.
        table = doc.Range(start, doc.Content.End - 1).ConvertToTable(
            Separator=_WD_SEPARATE_BY_TABS,
            NumRows=len(grid),
            NumColumns=len(grid[0]),
            AutoFitBehavior=_WD_AUTO_FIT_WINDOW,
            DefaultTableBehavior=_WD_WORD9_TABLE_BEHAVIOR,
        )
        if style_name is not None:
            table.Style = style_name
            table.ApplyStyleHeadingRows = has_header
        if has_header:
            first_row = table.Rows(1)
            first_row.HeadingFormat = True
            first_row.Range.Font.Bold = True

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "rows_written": len(grid),
            "cols_written": len(grid[0]),
            "header_row": has_header,
            "style": style_name,
            "saved": False,
        }

    def word_find_replace(
        self,
        find: str,
        replace: str,
        match_case: bool = False,
        replace_all: bool = True,
    ) -> dict[str, Any]:
        """Replace literal text in the main text (not headers, footers or text boxes)."""
        op = "word_find_replace"
        try:
            find_text = _word_search_literal("find", find)
            if not find_text:
                raise ValueError("find must not be empty")
            replace_text = _word_search_literal("replace", replace)
            every_match = _required_bool("replace_all", replace_all)
            # Word keeps unset options from the previous search, so set all of them.
            search_options = {
                "FindText": find_text,
                "MatchCase": _required_bool("match_case", match_case),
                "MatchWholeWord": False,
                "MatchWildcards": False,
                "MatchSoundsLike": False,
                "MatchAllWordForms": False,
                "Forward": True,
                "Wrap": _WD_FIND_STOP,
                "Format": False,
            }
        except ValueError as exc:
            return _error("invalid_args", str(exc), op=op)

        doc, err = self._get_word_document(op)
        if err is not None:
            return err

        # Word reports no replacement count, so count the matches before changing any.
        count_limit = MAX_WORD_REPLACEMENTS + 1 if every_match else 1
        matches = 0
        search_range = doc.Content
        while matches < count_limit and search_range.Find.Execute(
            **search_options, Replace=_WD_REPLACE_NONE
        ):
            matches += 1
            search_range.Collapse(_WD_COLLAPSE_END)
        if matches > MAX_WORD_REPLACEMENTS:
            return _error(
                "too_many_matches",
                f"More than {MAX_WORD_REPLACEMENTS} matches for {find!r}; nothing was replaced",
                op=op,
            )
        if matches:
            doc.Content.Find.Execute(
                **search_options,
                ReplaceWith=replace_text,
                Replace=_WD_REPLACE_ALL if every_match else _WD_REPLACE_ONE,
            )

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "found": matches > 0,
            "replacements": matches,
            "saved": False,
        }

    def word_export_pdf(self, path: str, overwrite: bool = False) -> dict[str, Any]:
        """Export the active Word document to a local ``.pdf`` without opening it."""
        op = "word_export_pdf"
        try:
            pdf_path = _resolve_pdf_path(path, _required_bool("overwrite", overwrite))
        except ValueError as exc:
            return _error("invalid_path", str(exc), op=op)

        doc, err = self._get_word_document(op)
        if err is not None:
            return err
        replaced_existing = pdf_path.exists()
        doc.ExportAsFixedFormat(
            OutputFileName=str(pdf_path),
            ExportFormat=_WD_EXPORT_FORMAT_PDF,
            OpenAfterExport=False,
        )

        return {
            "ok": True,
            "op": op,
            "title": str(getattr(doc, "Name", "")),
            "path": str(pdf_path),
            "replaced_existing": replaced_existing,
            "saved": False,
        }
