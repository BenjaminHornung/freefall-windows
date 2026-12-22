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

import math
import os
import re
from collections.abc import Callable, Sequence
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
    }
)

# Operations that change the open Office document/workbook state (never save).
MUTATING_OFFICE_OPS: frozenset[str] = frozenset(
    {
        "excel_write_range",
        "excel_format_table",
        "excel_auto_fit",
        "excel_set_layout",
        "excel_add_formula",
        "excel_apply_theme",
        "word_insert_text",
    }
)

MAX_CELLS = 5000
MAX_COLUMNS = 16384  # XFD
MAX_FORMULA_CELLS = 500
MAX_FORMULA_CHARS = 8192
MAX_WORD_PARAGRAPHS = 200
DEFAULT_WORD_PARAGRAPHS = 50
MAX_WORD_PARAGRAPH_CHARS = 32000
MAX_WORD_INSERT_CHARS = 16000
DEFAULT_WORD_PREVIEW_CHARS = 2000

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


def _excel_app_from_window() -> Any | None:
    """Attach to a running Excel instance via AccessibleObjectFromWindow (EXCEL7).

    Windows Excel may not register in the Running Object Table (ROT) until it
    loses focus once. Querying OBJID_NATIVEOM on an existing EXCEL7 child window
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

    def _collect_excel7(hwnd: int, _lparam: int) -> bool:
        buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, buf, 64) and buf.value == "EXCEL7":
            found_hwnds.append(int(hwnd))
            return False
        return True

    def _collect_main(hwnd: int, _lparam: int) -> bool:
        buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, buf, 64) and buf.value == "XLMAIN":
            user32.EnumChildWindows(hwnd, enum_proc_t(_collect_excel7), 0)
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
        if prog_id == _EXCEL_PROG_ID:
            app = _excel_app_from_window()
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
    if (
        "://" in raw
        or normalized.startswith("\\")
        or windows_path.drive.startswith("\\\\")
    ):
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
        except _OfficeNotRunningError as exc:
            return None, _error("office_not_running", str(exc), op=op)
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
        try:
            return handler(**call_kwargs)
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
        table_name: str | None = None,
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
        # The table lookup ignores the prefix, so it must search the named sheet.
        ws, err = _resolve_worksheet(app, wb, range_sheet, op)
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

        return {
            "ok": True,
            "op": op,
            "sheet": str(getattr(ws, "Name", "")),
            "cell": target_range,
            "range": str(getattr(rng, "Address", target_range)),
            "formula": formula_text,
            "cells_written": count,
            "saved": False,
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
