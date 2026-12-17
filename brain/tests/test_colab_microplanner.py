"""Tests for Colab Notebook #2 (micro-planner), Freefall GBNF batch grammar, and README."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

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
        "ocr:",
        "pt:",
        "visual:",
        "window:",
        "escalate_cloud",
    ):
        assert required_token in text, f"Missing DSL/grammar token in batch_grammar.gbnf: {required_token}"


def test_readme_documents_microplanner_and_vulkan_launch() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    for token in (
        "freefall_microplanner_sft_dpo.ipynb",
        "LiquidAI/LFM3-1.7B",
        "Qwen/Qwen3.5-0.8B",
        "llama-server",
        "--grammar-file",
        "batch_grammar.gbnf",
        "Vulkan1",
        r"C:\IFI_SourceCode\models\microplanner",
    ):
        assert token in readme, f"Missing README documentation token: {token}"
