"""Tests for Colab Notebook #2 (micro-planner), Freefall GBNF batch grammar, and README."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from freefall.commands import Command, parse_line

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "freefall_microplanner_sft_dpo.ipynb"
GRAMMAR_PATH = REPO_ROOT / "brain" / "src" / "freefall" / "server" / "batch_grammar.gbnf"
README_PATH = REPO_ROOT / "colab" / "README.md"

_RULE_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_-]*)\s*::=\s*(.+)$")
_QUOTED_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_CHAR_CLASS_RE = re.compile(r"\[(?:\\.|[^\]\\])*\]")
_IDENT_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_-]*)\b")


def _strip_magics(source: str) -> str:
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
    )


def _parse_gbnf_rules(text: str) -> dict[str, str]:
    rules: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _RULE_RE.match(line)
        assert m, f"Invalid GBNF rule line: {raw_line!r}"
        lhs, rhs = m.group(1), m.group(2)
        assert lhs not in rules, f"Duplicate GBNF rule: {lhs}"
        rules[lhs] = rhs
    return rules


def test_notebook_valid_nbformat_and_ast() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 6

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(_strip_magics(src), filename=f"cell_{idx}")


def test_notebook_required_stages_and_guards() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])

    for token in (
        '"T4"',
        "LiquidAI/LFM3-1.7B",
        "Qwen/Qwen3.5-0.8B",
        "Q6_K",
        "Q8_0",
        "enable_thinking=False",
        "DataCollatorForCompletionOnlyLM",
        "SFTTrainer",
        "DPOTrainer",
        "beta=0.1",
        "escalate_cloud",
        "json_dsl_validity",
        "ui_id_hallucination_rate",
        "escalate_cloud_f1",
        "llama-cli",
        "--grammar-file",
        "batch_grammar.gbnf",
        "runtime.unassign()",
        "pyarrow.parquet",
        "HfFileSystem",
        "cua-lite/OpenCUA",
        "cua-lite/ScaleCUA",
        "browser.use",
        "MIN_REAL_PUBLIC_ROWS",
        "unique_ratio >= 0.85",
        "batch_recall",
        "CANARY_CASES",
        "errors=\"replace\"",
    ):
        assert token in full_text, f"Missing expected notebook token: {token}"

    # Universal multilingual & multi-app coverage
    for sample_marker in ("Speichern", "こんにちは", "Appliquer", "Visual Studio Code", "LibreOffice"):
        assert sample_marker in full_text, f"Missing universal multilingual/app marker: {sample_marker}"


def test_gbnf_grammar_structural_validity() -> None:
    text = GRAMMAR_PATH.read_text(encoding="utf-8")
    rules = _parse_gbnf_rules(text)
    assert "root" in rules, "GBNF grammar must define a 'root' rule"

    undefined: set[str] = set()
    for rhs in rules.values():
        cleaned = _QUOTED_RE.sub(" ", rhs)
        cleaned = _CHAR_CLASS_RE.sub(" ", cleaned)
        for ident in _IDENT_RE.findall(cleaned):
            if ident not in rules:
                undefined.add(ident)
    assert not undefined, f"Undefined GBNF non-terminals: {sorted(undefined)}"

    for required_token in (
        "click",
        "double_click",
        "right_click",
        "type",
        "key",
        "scroll",
        "wait",
        "focus",
        "clipboard",
        "expect",
        "ui:",
        "visual:",
        "window:",
        "escalate_cloud",
    ):
        assert required_token in text, f"Missing DSL/grammar token in batch_grammar.gbnf: {required_token}"


def _gbnf_rule_regex(rules: dict[str, str], name: str) -> str:
    """Translate one non-recursive GBNF rule into an equivalent Python regex."""

    def convert(match: re.Match[str]) -> str:
        token = match.group(0)
        if token[0] == '"':
            return re.escape(re.sub(r"\\(.)", r"\1", token[1:-1]))
        if token[0] == "[" or token in "()|?*+":
            return token
        return f"(?:{_gbnf_rule_regex(rules, token)})"

    token_re = rf"{_QUOTED_RE.pattern}|{_CHAR_CLASS_RE.pattern}|[a-zA-Z][a-zA-Z0-9_-]*|[()|?*+]"
    return re.sub(rf"\s+|({token_re})", lambda m: convert(m) if m.group(1) else "", rules[name])


@pytest.mark.parametrize(
    ("line", "supported"),
    [
        ("click ui#e5", True),
        ('click text:"OK"', True),
        ("double_click 10 20", True),
        ("scroll down 400", True),
        ("scroll left", True),
        ('expect visual:"Saved badge" 500', True),
        ('type ui:"Name" "Ada"', True),
        ('click ocr:"OK"', False),
        ('click pt:"10,20"', False),
        ('double_click ui:"Save"', False),
        ("double_click ui#e5", False),
        ("expect ui#e5", False),
        ('expect ocr:"OK"', False),
        ('type ""', False),
    ],
)
def test_grammar_emits_a_command_form_only_when_the_parser_accepts_it(
    line: str, supported: bool
) -> None:
    rules = _parse_gbnf_rules(GRAMMAR_PATH.read_text(encoding="utf-8"))
    dsl_command = re.compile(_gbnf_rule_regex(rules, "dsl-command"))
    json_escaped = json.dumps(line)[1:-1]
    assert (dsl_command.fullmatch(json_escaped) is not None) is supported
    assert isinstance(parse_line(line, width=1000, height=600), Command) is supported


def test_readme_documents_microplanner_and_vulkan_launch() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    for token in (
        "freefall_grounder_v3_native_crop.ipynb",
        "freefall_microplanner_v5_sft_dpo.ipynb",
        "freefall_microplanner_sft_dpo.ipynb",
        "LiquidAI/LFM3-1.7B",
        "Qwen/Qwen3.5-0.8B",
        "llama-server",
        "--grammar-file",
        "batch_grammar.gbnf",
        "Vulkan1",
        r"models\microplanner",
    ):
        assert token in readme, f"Missing README documentation token: {token}"
