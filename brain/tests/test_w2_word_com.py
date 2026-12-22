"""Headless tests for the Word COM operations (no Microsoft Word required)."""

from __future__ import annotations

import copy
import ctypes
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from freefall.server.office_com import (
    ALLOWLIST_OPS,
    MAX_WORD_REPLACEMENTS,
    MAX_WORD_TABLE_COLUMNS,
    MAX_WORD_TABLE_ROWS,
    MUTATING_OFFICE_OPS,
    OfficeComAdapter,
)

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows paths or windll")

SIMPLE_NUMBERING = 3


# ---------------------------------------------------------------------------
# Stateful Word double: like Word, a new paragraph inherits style, font and
# list numbering from the paragraph before it, and adjacent tables merge.
# ---------------------------------------------------------------------------


class _Font:
    def __init__(self) -> None:
        self.Reset()

    def Reset(self) -> None:
        self.Bold = self.Italic = False
        self.Underline = 0
        self.Name = "Aptos"
        self.Size = 11.0


# A German Word: built-in styles are found by local name or WdBuiltinStyle only.
_STYLES = {
    "Standard": SimpleNamespace(NameLocal="Standard", Type=1, builtin=-1, numbered=False),
    "Überschrift 1": SimpleNamespace(NameLocal="Überschrift 1", Type=1, builtin=-2, numbered=False),
    "Listennummer": SimpleNamespace(NameLocal="Listennummer", Type=1, builtin=-50, numbered=True),
    "Tabelle Blau": SimpleNamespace(NameLocal="Tabelle Blau", Type=3, builtin=None, numbered=False),
}


def _find_style(name_or_id):
    for style in _STYLES.values():
        if name_or_id in (style.NameLocal, style.builtin):
            return style
    raise RuntimeError(f"style {name_or_id!r} does not exist")


class _Paragraph:
    def __init__(self, doc: _Document, text: str = "", style: str = "Standard") -> None:
        self.doc = doc
        self.text = text
        self.font = _Font()
        self.table: _Table | None = None
        self.Alignment = 0
        # Numbering set on the paragraph itself (Word's list button) beats its style.
        self.direct_list_type: int | None = None
        self.Style = style

    @property
    def Style(self) -> str:
        return self._style

    @Style.setter
    def Style(self, name_or_id) -> None:
        self._style = _find_style(name_or_id).NameLocal

    @property
    def ListType(self) -> int:
        if self.direct_list_type is not None:
            return self.direct_list_type
        return SIMPLE_NUMBERING if _find_style(self._style).numbered else 0

    def Reset(self) -> None:
        self.Alignment = 0
        self.direct_list_type = None

    def RemoveNumbers(self) -> None:
        self.direct_list_type = 0

    @property
    def Range(self) -> _Range:
        index = self.doc.paragraphs.index(self)
        start = sum(len(p.text) + 1 for p in self.doc.paragraphs[:index])
        return _Range(self.doc, start, start + len(self.text) + 1)


class _Range:
    def __init__(self, doc: _Document, start: int, end: int) -> None:
        self.doc = doc
        self.Start = start
        self.End = end

    @property
    def Text(self) -> str:
        return self.doc.text[self.Start : self.End]

    def _paragraphs(self) -> list[_Paragraph]:
        return [
            p
            for p in self.doc.paragraphs
            if p.Range.Start >= self.Start and p.Range.End <= self.End
        ]

    @property
    def ListFormat(self) -> _Paragraph:
        return self._paragraphs()[0]

    @property
    def Font(self) -> _Font:
        covered = self._paragraphs()
        if covered:
            return covered[0].font
        return self.doc.span_fonts.setdefault(self.Text, _Font())

    def Information(self, kind: int) -> bool:
        assert kind == 12
        return self._paragraphs()[0].table is not None

    def InsertAfter(self, text: str) -> None:
        self.doc.paragraphs[-1].text += text

    def InsertParagraphAfter(self) -> None:
        last = self.doc.paragraphs[-1]
        inherited = copy.copy(last)
        inherited.text = ""
        inherited.font = copy.copy(last.font)
        inherited.table = None
        self.doc.paragraphs.append(inherited)

    def InsertBefore(self, text: str) -> None:
        first, *others = text.split("\r")
        self._paragraphs()[0].text = first + self._paragraphs()[0].text
        for line in others:
            self.InsertParagraphAfter()
            self.doc.paragraphs[-1].text = line

    def ConvertToTable(self, *, Separator, NumRows, NumColumns, **_layout) -> _Table:
        assert Separator == 1
        converted = self._paragraphs()
        cells = [p.text.split("\t") for p in converted]
        assert len(cells) == NumRows
        assert {len(row) for row in cells} == {NumColumns}
        before = self.doc.paragraphs[: self.doc.paragraphs.index(converted[0])]
        table = before[-1].table if before and before[-1].table else None
        if table is None:
            table = _Table()
            self.doc.tables.append(table)
        table.cells.extend(cells)
        for paragraph in converted:
            paragraph.table = table
        return table

    def Collapse(self, direction: int) -> None:
        assert direction == 0
        self.Start = self.End

    @property
    def Find(self) -> _Find:
        return _Find(self)


class _Find:
    _CODES = {"^^": "^", "^p": "\r", "^t": "\t", "^c": "<CLIPBOARD>"}

    def __init__(self, search_range: _Range) -> None:
        self._range = search_range

    def _decode(self, text: str) -> str:
        return re.sub(r"\^.", lambda code: self._CODES[code.group(0)], text)

    def Execute(self, *, FindText, MatchCase, Wrap, Replace, ReplaceWith="", **_options) -> bool:
        assert Wrap == 0
        doc = self._range.doc
        pattern = re.compile(
            re.escape(self._decode(FindText)), 0 if MatchCase else re.IGNORECASE
        )
        match = pattern.search(doc.text, self._range.Start)
        if match is None:
            return False
        if Replace == 0:
            self._range.Start, self._range.End = match.span()
            return True
        changed = pattern.sub(
            lambda _match: self._decode(ReplaceWith), doc.text, count={1: 1, 2: 0}[Replace]
        )
        doc.paragraphs = [_Paragraph(doc, text) for text in changed.split("\r")[:-1]]
        return True


class _Table:
    def __init__(self) -> None:
        self.cells: list[list[str]] = []
        self.Style = "Tabellenraster"
        self.ApplyStyleHeadingRows = True
        self.first_row = SimpleNamespace(HeadingFormat=False, Range=SimpleNamespace(Font=_Font()))

    def Rows(self, index: int) -> SimpleNamespace:
        assert index == 1
        return self.first_row


class _Paragraphs:
    def __init__(self, items: list[_Paragraph]) -> None:
        self._items = items
        self.Count = len(items)
        self.Last = items[-1]

    def __call__(self, index: int) -> _Paragraph:
        assert 1 <= index <= self.Count
        return self._items[index - 1]


class _Document:
    Name = "Bericht.docx"

    def __init__(self, *texts: str) -> None:
        self.paragraphs = [_Paragraph(self, text) for text in texts]
        self.tables: list[_Table] = []
        self.span_fonts: dict[str, _Font] = {}
        self.exports: list[dict] = []

    @property
    def text(self) -> str:
        return "".join(p.text + "\r" for p in self.paragraphs)

    @property
    def Paragraphs(self) -> _Paragraphs:
        return _Paragraphs(self.paragraphs)

    @property
    def Content(self) -> _Range:
        return _Range(self, 0, len(self.text))

    def Range(self, start: int, end: int) -> _Range:
        return _Range(self, start, end)

    def Styles(self, name_or_id):
        return _find_style(name_or_id)

    def ExportAsFixedFormat(self, **kwargs) -> None:
        self.exports.append(kwargs)
        Path(kwargs["OutputFileName"]).write_bytes(b"%PDF-new")

    def Save(self) -> None:
        raise AssertionError("Save must never be called")

    def printed_lines(self) -> list[str]:
        """Paragraphs as the reader sees them, with their automatic list numbers."""
        lines: list[str] = []
        number = 0
        for paragraph in self.paragraphs:
            number = number + 1 if paragraph.ListType == SIMPLE_NUMBERING else 0
            lines.append(f"{number}. {paragraph.text}" if number else paragraph.text)
        return lines


def _adapter(doc: _Document) -> OfficeComAdapter:
    app = SimpleNamespace(ActiveDocument=doc, Documents=SimpleNamespace(Count=1))
    return OfficeComAdapter(com_factory=lambda _prog_id: app)


# ---------------------------------------------------------------------------
# Registration and attaching to a running Word
# ---------------------------------------------------------------------------


def test_new_word_ops_are_allowlisted_and_blocked_in_dry_run():
    new_ops = {
        "word_append_paragraph",
        "word_format_paragraph",
        "word_insert_table",
        "word_find_replace",
        "word_export_pdf",
    }
    assert new_ops <= ALLOWLIST_OPS
    # `Session` refuses exactly the MUTATING_OFFICE_OPS in dry-run mode.
    assert new_ops <= MUTATING_OFFICE_OPS


@windows_only
def test_word_missing_from_rot_is_found_through_its_document_window(monkeypatch):
    # Outlook's mail editor has the same `_WwG` window class as a Word document.
    main_windows = {10: "rctrl_renwnd32", 20: "XLMAIN", 30: "OpusApp"}
    child_windows = {10: {11: "_WwG"}, 20: {21: "EXCEL7"}, 30: {31: "_WwF", 32: "_WwG"}}
    class_names = {**main_windows, **{h: c for kids in child_windows.values() for h, c in kids.items()}}

    def enum_windows(windows, callback):
        for hwnd in windows:
            if not callback(hwnd, 0):
                return

    def get_class_name(hwnd, buffer, _size):
        buffer.value = class_names[hwnd]
        return len(buffer.value)

    def accessible_object_from_window(hwnd, _object_id, _iid, result):
        result._obj.value = hwnd.value
        return 0

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(
            user32=SimpleNamespace(
                EnumWindows=lambda callback, _lparam: enum_windows(main_windows, callback),
                EnumChildWindows=lambda hwnd, callback, _lparam: enum_windows(
                    child_windows[hwnd], callback
                ),
                GetClassNameW=get_class_name,
            ),
            oleacc=SimpleNamespace(AccessibleObjectFromWindow=accessible_object_from_window),
        ),
    )

    def not_in_rot(_prog_id):
        raise RuntimeError("MK_E_UNAVAILABLE")

    def window_object(hwnd):
        document = SimpleNamespace(Name=f"window-{hwnd}")
        return SimpleNamespace(Application=SimpleNamespace(ActiveDocument=document))

    client = SimpleNamespace(GetActiveObject=not_in_rot, Dispatch=window_object)
    monkeypatch.setitem(sys.modules, "win32com", SimpleNamespace(client=client))
    monkeypatch.setitem(sys.modules, "win32com.client", client)
    monkeypatch.setitem(
        sys.modules,
        "pythoncom",
        SimpleNamespace(
            CoInitialize=lambda: None,
            IID_IDispatch=bytes(16),
            ObjectFromAddress=lambda address, _iid: address,
        ),
    )

    assert OfficeComAdapter().execute("word_inspect")["title"] == "window-32"

    del main_windows[30]
    assert OfficeComAdapter().execute("word_inspect")["code"] == "office_not_running"


# ---------------------------------------------------------------------------
# Paragraphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("style", "text", "expected"),
    [
        (None, "2. Paint:", "2. Paint:"),
        ("List Number", "2. Paint:", "2. Paint:"),
        ("List Number", "Paint:", "2. Paint:"),
    ],
)
def test_append_after_numbered_list_never_prints_two_numbers(style, text, expected):
    doc = _Document("Excel:")
    doc.paragraphs[0].direct_list_type = SIMPLE_NUMBERING
    res = _adapter(doc).execute("word_append_paragraph", text=text, style=style)
    assert res["ok"] is True
    assert doc.printed_lines() == ["1. Excel:", expected]


def test_append_paragraphs_applies_format_to_new_paragraphs_only():
    doc = _Document("Alt")
    doc.paragraphs[0].font.Italic = True
    res = _adapter(doc).execute(
        "word_append_paragraph",
        paragraphs=["Titel", "Zeile 1\r\nZeile\x07 2"],
        style="Ueberschrift 1",
        bold=True,
        underline=True,
        font_name="Calibri",
        font_size=144,
        alignment="center",
    )
    assert res["ok"] is True
    assert res["paragraphs_added"] == 3
    assert res["saved"] is False
    assert [p.text for p in doc.paragraphs] == ["Alt", "Titel", "Zeile 1", "Zeile 2"]
    old, *new = doc.paragraphs
    assert (old.Style, old.font.Bold, old.font.Size, old.Alignment) == ("Standard", False, 11.0, 0)
    for paragraph in new:
        assert (paragraph.Style, paragraph.Alignment) == ("Überschrift 1", 1)
        assert vars(paragraph.font) == {
            "Bold": True,
            "Italic": False,  # Not inherited from "Alt".
            "Underline": 1,
            "Name": "Calibri",
            "Size": 144.0,
        }


def test_append_reuses_empty_last_paragraph_or_continues_the_last_line():
    doc = _Document("")
    adapter = _adapter(doc)
    adapter.execute("word_append_paragraph", text="Hallo")
    res = adapter.execute("word_append_paragraph", text=" Welt", insert_newline=False, bold=True)
    assert res["paragraphs_added"] == 0
    assert [p.text for p in doc.paragraphs] == ["Hallo Welt"]
    assert doc.span_fonts[" Welt"].Bold is True
    assert doc.paragraphs[0].font.Bold is False


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"font_size": 5.9}, "invalid_args"),
        ({"font_size": 144.5}, "invalid_args"),
        ({"alignment": "middle"}, "invalid_args"),
        ({"bold": "false"}, "invalid_args"),
        ({"style": "Unbekannt"}, "style_not_found"),
        ({"style": "Tabelle Blau"}, "invalid_style"),
    ],
)
def test_invalid_format_is_refused_before_the_document_changes(arguments, code):
    doc = _Document("Alt")
    adapter = _adapter(doc)
    appended = adapter.execute("word_append_paragraph", text="Neu", **arguments)
    formatted = adapter.execute("word_format_paragraph", paragraph_index=1, **arguments)
    assert (appended["code"], formatted["code"]) == (code, code)
    assert doc.text == "Alt\r"
    assert doc.paragraphs[0].Style == "Standard"


def test_format_paragraph_resolves_index_and_checks_bounds():
    doc = _Document("eins", "zwei", "drei")
    adapter = _adapter(doc)
    last = adapter.execute("word_format_paragraph", paragraph_index=-1, alignment="right")
    first = adapter.execute(
        "word_format_paragraph", paragraph_index=1, alignment="justify", style="Heading 1"
    )
    assert (last["paragraph_index"], first["paragraph_index"]) == (3, 1)
    assert [p.Alignment for p in doc.paragraphs] == [3, 0, 2]
    assert [p.Style for p in doc.paragraphs] == ["Überschrift 1", "Standard", "Standard"]
    for index in (0, 4, -4):
        res = adapter.execute("word_format_paragraph", paragraph_index=index, bold=True)
        assert res["code"] == "paragraph_out_of_range", index
    assert not any(p.font.Bold for p in doc.paragraphs)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def test_insert_table_keeps_cell_borders_header_and_separate_tables():
    doc = _Document("Preise")
    adapter = _adapter(doc)
    res = adapter.execute(
        "word_insert_table",
        rows=[["Artikel", "Preis"], ["Tab\tund\nZeile", 12.5], ["nur eine Zelle"]],
        header_row=True,
        style="Tabelle Blau",
    )
    assert res["ok"] is True
    assert (res["rows_written"], res["cols_written"], res["saved"]) == (3, 2, False)
    table = doc.tables[0]
    assert table.cells == [
        ["Artikel", "Preis"],
        ["Tab und\vZeile", "12.5"],
        ["nur eine Zelle", ""],
    ]
    assert table.Style == "Tabelle Blau"
    assert table.first_row.HeadingFormat is True
    assert table.first_row.Range.Font.Bold is True

    adapter.execute("word_insert_table", rows=[["zweite"]])
    assert [len(t.cells) for t in doc.tables] == [3, 1]
    assert doc.tables[1].first_row.HeadingFormat is False
    assert doc.paragraphs[-1].table is None  # Later text lands below the table.


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[]],
        ["ab"],
        [[["verschachtelt"]]],
        [["x"]] * (MAX_WORD_TABLE_ROWS + 1),
        [["x"] * (MAX_WORD_TABLE_COLUMNS + 1)],
    ],
)
def test_insert_table_refuses_malformed_or_oversized_rows(rows):
    doc = _Document("Alt")
    assert _adapter(doc).execute("word_insert_table", rows=rows)["code"] == "invalid_args"
    assert doc.text == "Alt\r"


# ---------------------------------------------------------------------------
# Find and replace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "replacements", "expected"),
    [
        ({"find": "foo", "replace": "foofoo"}, 3, "foofoo foofoo\rfoofoo\r"),
        ({"find": "foo", "replace": "x", "match_case": True}, 2, "x Foo\rx\r"),
        ({"find": "foo", "replace": "x", "replace_all": False}, 1, "x Foo\rfoo\r"),
        ({"find": "bar", "replace": "x"}, 0, "foo Foo\rfoo\r"),
        # `^c` is Word's code for the clipboard content.
        ({"find": "foo", "replace": "^c", "replace_all": False}, 1, "^c Foo\rfoo\r"),
    ],
)
def test_find_replace_counts_and_replaces_literal_text(arguments, replacements, expected):
    doc = _Document("foo Foo", "foo")
    res = _adapter(doc).execute("word_find_replace", **arguments)
    assert res["ok"] is True
    assert (res["found"], res["replacements"]) == (replacements > 0, replacements)
    assert doc.text == expected


def test_find_replace_refuses_empty_find_and_too_many_matches():
    text = "x" * (MAX_WORD_REPLACEMENTS + 1)
    doc = _Document(text)
    adapter = _adapter(doc)
    assert adapter.execute("word_find_replace", find="", replace="y")["code"] == "invalid_args"
    res = adapter.execute("word_find_replace", find="x", replace="y")
    assert res["code"] == "too_many_matches"
    assert doc.text == text + "\r"


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------


@windows_only
def test_export_pdf_replaces_an_existing_file_only_on_request(tmp_path):
    doc = _Document("Inhalt")
    adapter = _adapter(doc)
    target = tmp_path / "bericht.pdf"

    created = adapter.execute("word_export_pdf", path=str(target))
    assert (created["ok"], created["path"], created["saved"]) == (True, str(target), False)
    assert doc.exports == [
        {"OutputFileName": str(target), "ExportFormat": 17, "OpenAfterExport": False}
    ]

    target.write_bytes(b"alt")
    for overwrite in (False, "false"):
        refused = adapter.execute("word_export_pdf", path=str(target), overwrite=overwrite)
        assert target.read_bytes() == b"alt"
        assert refused["code"] == "invalid_path"

    replaced = adapter.execute("word_export_pdf", path=str(target), overwrite=True)
    assert (replaced["ok"], replaced["replaced_existing"]) == (True, True)
    assert target.read_bytes() == b"%PDF-new"


@pytest.mark.parametrize(
    "path",
    [
        r"\\server\share\a.pdf",
        "//server/share/a.pdf",
        "/\\server\\share\\a.pdf",
        r"\\?\C:\temp\a.pdf",
        "https://example.com/a.pdf",
        "a.pdf",
        "C:a.pdf",
        r"C:\temp\..\a.pdf",
        "C:\\temp\\a\n.pdf",
        r"C:\temp\a.docx",
        r"C:\temp\a.docx:b.pdf",
    ],
)
def test_export_pdf_refuses_unsafe_paths_without_touching_them(monkeypatch, path):
    def no_file_access(self, *_args, **_kwargs):
        raise AssertionError(f"file system was accessed for {self}")

    for method in ("resolve", "is_dir", "exists"):
        monkeypatch.setattr(Path, method, no_file_access)
    doc = _Document("Inhalt")
    res = _adapter(doc).execute("word_export_pdf", path=path, overwrite=True)
    assert res["code"] == "invalid_path"
    assert doc.exports == []


@windows_only
def test_export_pdf_refuses_a_drive_that_leads_to_a_network_share(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "resolve", lambda _self: Path(r"\\server\share\a.pdf"))
    doc = _Document("Inhalt")
    res = _adapter(doc).execute("word_export_pdf", path=str(tmp_path / "a.pdf"))
    assert res["code"] == "invalid_path"
    assert doc.exports == []
