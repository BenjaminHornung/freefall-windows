"""Parity tests keeping MCP tool descriptions and SKILL.md aligned with code."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from freefall.act.keys import WIN_VK_CODES
from freefall.mcp import build
from freefall.server.office_com import ALLOWLIST_OPS

_OFFICE_TOKEN_RE = re.compile(r"\b(?:excel|word|office)_[a-z0-9_]+\b")
_SKILL_PATH = Path(__file__).resolve().parents[2] / "skills" / "freefall-computer-use" / "SKILL.md"
_NUMPAD_KEYS = frozenset(key for key in WIN_VK_CODES if key.startswith("numpad_"))


class _DummyBridge:
    async def register_voice_host_from_env(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def call(self, op: str, **args):
        raise AssertionError(f"unexpected live bridge call during metadata check: {op}")


def _list_mcp_tools() -> dict[str, str]:
    server = build(bridge=_DummyBridge())
    tools = asyncio.run(server.list_tools())
    return {tool.name: (tool.description or "") for tool in tools}


def test_mcp_freefall_ui_office_subops_match_allowlist():
    tools = _list_mcp_tools()
    ui_desc = tools["freefall_ui"]
    mentioned_ops = set(_OFFICE_TOKEN_RE.findall(ui_desc))

    assert mentioned_ops == ALLOWLIST_OPS, (
        f"missing={sorted(ALLOWLIST_OPS - mentioned_ops)}, "
        f"unknown={sorted(mentioned_ops - ALLOWLIST_OPS)}"
    )
    assert "word_read_paragraphs" in ui_desc
    for name, desc in tools.items():
        assert "word_read_text" not in desc, f"stale non-existent op word_read_text in {name}"


def test_mcp_tool_descriptions_document_batch_bare_point_and_numpad_keys():
    tools = _list_mcp_tools()

    assert "office_batch" in tools["freefall_run"]

    point_desc = tools["freefall_point"]
    assert "lane=auto" in point_desc
    assert "UIA-first" in point_desc
    assert "Speichern" in point_desc

    act_desc = tools["freefall_act"]
    missing_numpad = sorted(k for k in _NUMPAD_KEYS if not re.search(rf"\b{re.escape(k)}\b", act_desc))
    assert not missing_numpad, f"freefall_act missing numpad keys: {missing_numpad}"


def test_skill_md_office_ops_and_numpad_keys_match_code():
    skill_text = _SKILL_PATH.read_text(encoding="utf-8")
    mentioned_ops = set(_OFFICE_TOKEN_RE.findall(skill_text))

    assert mentioned_ops == ALLOWLIST_OPS, (
        f"missing={sorted(ALLOWLIST_OPS - mentioned_ops)}, "
        f"unknown={sorted(mentioned_ops - ALLOWLIST_OPS)}"
    )
    assert "word_read_text" not in skill_text

    missing_numpad = sorted(k for k in _NUMPAD_KEYS if not re.search(rf"\b{re.escape(k)}\b", skill_text))
    assert not missing_numpad, f"SKILL.md missing numpad keys: {missing_numpad}"


def test_skill_md_documents_excel_readback_office_batch_and_bare_point():
    skill_text = _SKILL_PATH.read_text(encoding="utf-8")

    # Anchor on the Office Excel documentation line and its immediate sub-bullets.
    excel_match = re.search(
        r"^\s*- Excel:.*?(?=^\s*- Word\b)",
        skill_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert excel_match is not None, "could not locate Excel Office documentation section in SKILL.md"
    excel_section = excel_match.group(0)
    assert "excel_write_range" in excel_section
    for token in ("sheet=", "values", "errors", "readback_error"):
        assert token in excel_section, f"Excel section near excel_write_range missing {token!r}"

    # Anchor on the dedicated office_batch subsection.
    batch_match = re.search(
        r"^\s*#### `office_batch`.*?(?=^\d+\. \*\*)",
        skill_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert batch_match is not None, "could not locate office_batch subsection in SKILL.md"
    batch_section = batch_match.group(0)
    for token in ("ops", "sheet", "stop_on_error", "acquisitions", "failed_index", "not_run"):
        assert token in batch_section, f"office_batch subsection missing {token!r}"
    assert "no automatic rollback" in batch_section.lower()

    # Anchor on the freefall_point priority-ladder entry.
    point_match = re.search(
        r"^9\. \*\*.*?freefall_point.*$",
        skill_text,
        flags=re.MULTILINE,
    )
    assert point_match is not None, "could not locate freefall_point entry in SKILL.md"
    point_line = point_match.group(0)
    for token in ('lane="auto"', "Speichern", "UIA-first"):
        assert token in point_line, f"freefall_point entry missing {token!r}"
