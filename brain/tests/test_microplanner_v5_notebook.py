"""CPU validation tests for the Freefall Micro-Planner v5 Colab notebook."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from pathlib import Path

import pytest

from freefall.server.microplanner import (
    SYSTEM_PROMPT,
    VALID_DSL_VERBS,
    format_microplanner_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "freefall_microplanner_v5_sft_dpo.ipynb"
GRAMMAR_PATH = REPO_ROOT / "brain" / "src" / "freefall" / "server" / "batch_grammar.gbnf"

DATA_ASSEMBLY_MARKER = "# === COLAB DATA ASSEMBLY"


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(nb: dict, index: int) -> str:
    return "".join(nb["cells"][index].get("source", []))


def _code_sources(nb: dict) -> list[str]:
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _exec_nodes(source: str, names: set[str], namespace: dict, *, skip_imports: bool = False) -> None:
    tree = ast.parse(source)
    body = []
    for node in tree.body:
        if skip_imports and isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), "<notebook-cell>", "exec"), namespace)


def _cell3_namespace() -> dict:
    nb = _load_notebook()
    prefix = _cell_source(nb, 3).split(DATA_ASSEMBLY_MARKER)[0]
    ns = {
        "json": json,
        "math": math,
        "random": random,
        "re": re,
        "hashlib": hashlib,
        "Path": Path,
        "PUBLIC_TRAJ_QUOTA": 6000,
        "WINDOWS_UIA_QUOTA": 5000,
        "MIN_REAL_PUBLIC_ROWS": 2000,
        "ESCALATE_TARGET_RATIO": 0.30,
        "DPO_LIMIT": 2400,
    }
    tree = ast.parse(prefix)
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=body, type_ignores=[]), "<cell3-defs>", "exec"), ns)
    return ns


def _dpo_builder():
    nb = _load_notebook()
    source = _cell_source(nb, 5)
    ns = {
        "json": json,
        "re": re,
        "random": random,
        "SYSTEM_PROMPT": SYSTEM_PROMPT,
        "DPO_LIMIT": 2400,
    }
    _exec_nodes(source, {"build_contrastive_dpo_pairs"}, ns)
    return ns["build_contrastive_dpo_pairs"]


def _eval_namespace() -> dict:
    nb = _load_notebook()
    source = _cell_source(nb, 6)
    ns = {"json": json, "re": re, "math": math}
    _exec_nodes(
        source,
        {
            "GBNF_TEXT",
            "VALID_DSL_VERBS",
            "UI_ID_RE",
            "_QUOTED_RE",
            "EVAL_GATE_20_CASES",
            "_allowed_tree_ids",
            "validate_prediction",
            "score_eval_case",
        },
        ns,
    )
    return ns


def _allowed_ids(a11y_tree: str) -> set[str]:
    stripped = re.sub(r"'[^']*'|\"[^\"]*\"", " ", a11y_tree)
    return set(re.findall(r"#([a-zA-Z0-9_-]+)", stripped))


def _tree_roles(a11y_tree: str) -> dict[str, str]:
    return {
        m.group(2): m.group(1)
        for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)#([a-zA-Z0-9_-]+)", a11y_tree)
    }


def _prompt_tree(prompt: str) -> str:
    return prompt.split("[Compressed A11y Tree]\n", 1)[1].split("\n[Task Goal]", 1)[0]


class _DummyTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[1]["content"]


def test_notebook_json_ast_stability_guards_and_required_settings() -> None:
    nb = _load_notebook()
    raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert 7 <= len(nb["cells"]) <= 10
    code_sources = _code_sources(nb)
    for source in code_sources:
        ast.parse(source)

    assert "warmup_ratio" not in raw_text
    all_code = "\n".join(code_sources)
    required = (
        "LiquidAI/LFM3-1.7B",
        "microplanner_v5/LFM3-1.7B",
        "/content/freefall_microplanner_work_v5",
        "microplanner-v5-Q4_K_M.gguf",
        "microplanner-v5-Q6_K.gguf",
        "Q4_K_M",
        "Q6_K",
        "PUBLIC_TRAJ_QUOTA",
        "WINDOWS_UIA_QUOTA",
        "MIN_REAL_PUBLIC_ROWS",
        "ESCALATE_TARGET_RATIO = 0.30",
        "DPO_LIMIT",
        "RUN_DPO",
        "warmup_steps=40",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "token=False",
        "use_kernels=False",
        "enable_thinking=False",
        "errors=\"replace\"",
        "encoding=\"utf-8\"",
        "major < 8",
        "T4",
        "deadline = time.monotonic() + 60.0",
        "/health",
        "runtime.unassign()",
        "llama-completion",
        "--grammar-file",
    )
    for needle in required:
        assert needle in all_code, f"Missing required notebook guard/setting: {needle}"

    assert re.search(r'FREEFALL_PUBLIC_QUOTA",\s*"6000"', all_code)
    assert re.search(r'FREEFALL_WINDOWS_UIA_QUOTA",\s*"5000"', all_code)
    assert re.search(r'FREEFALL_MIN_REAL_ROWS",\s*"2000"', all_code)
    assert re.search(r'FREEFALL_DPO_LIMIT",\s*"2400"', all_code)
    assert re.search(r'FREEFALL_MICROPLANNER_MODEL",\s*"LiquidAI/LFM3-1\.7B"', all_code)
    # 20-case weighted composite score uses the exact v5 weights.
    assert "0.45 * exact_id_acc" in all_code
    assert "0.30 * esc_f1" in all_code
    assert "0.15 * validity" in all_code
    assert "0.10 * (1.0 - hall_rate)" in all_code


def test_notebook_prompt_grammar_and_verb_parity_with_backend() -> None:
    ns3 = _cell3_namespace()
    assert ns3["SYSTEM_PROMPT"] == SYSTEM_PROMPT
    for active_window, ui_epoch, a11y_tree, task_goal in (
        ("Google Chrome - Docs", 7, "  button#e12 'Save #1'\nedit#e14 'Search'  ", "  Click Save  "),
        ("Einstellungen - Strom und Akku", 14, "listitem#e5 'Strom und Akku' [10,20,90,48]", "Oeffne 'Strom und Akku'"),
        ("", 0, "", ""),
    ):
        assert ns3["format_microplanner_input"](active_window, ui_epoch, a11y_tree, task_goal) == format_microplanner_prompt(
            active_window, ui_epoch, a11y_tree, task_goal
        )

    ns6 = _eval_namespace()
    grammar_text = GRAMMAR_PATH.read_text(encoding="utf-8")
    assert ns6["GBNF_TEXT"].strip() + "\n" == grammar_text
    assert ns6["VALID_DSL_VERBS"] == set(VALID_DSL_VERBS)


def test_windows_uia_generator_produces_bilingual_15_to_45_node_trees_with_30pct_escalations() -> None:
    ns3 = _cell3_namespace()
    rows = ns3["generate_windows_uia_samples"](1000, seed=7)
    assert len(rows) == 1000
    assert sum(1 for r in rows if r["source"] == "windows_uia_de") == 500
    assert sum(1 for r in rows if r["source"] == "windows_uia_en") == 500

    node_counts = [len([line for line in r["a11y_tree"].splitlines() if line.strip()]) for r in rows]
    assert min(node_counts) >= 15
    assert max(node_counts) <= 45

    escalate_frac = sum(1 for r in rows if r["is_escalate"]) / len(rows)
    assert 0.24 <= escalate_frac <= 0.36

    reasons = {r.get("escalate_reason") for r in rows if r["is_escalate"]}
    assert {
        "target_missing",
        "destructive_confirmation_needed",
        "ambiguous_target",
        "visual_reasoning_required",
    }.issubset(reasons)

    all_tree_text = "\n".join(r["a11y_tree"] for r in rows)
    for label in (
        "Strom und Akku",
        "Eingesteckt",
        "Akku",
        "Weitere Einstellungen anzeigen",
        "Beste Leistung",
        "Netzwerk",
        "Bluetooth",
        "Anzeige",
        "Datenschutz",
        "nefon",
        "Commit 8500ed7",
        "Open user navigation menu",
        "Profile",
        "Repositories",
        "Ordner",
        "Suchen",
        "Kopieren",
        "Ansicht",
        "Eigenschaften",
        "Seitenlayout",
        "Designs",
        "Office",
        "Tabellenentwurf",
        "Schnellformatvorlagen",
        "Orange, Tabellenformat - Hell 10",
        "occluded",
        "disabled",
    ):
        assert label in all_tree_text, f"Generated Windows UIA corpus misses label/state: {label}"

    positive = [r for r in rows if not r["is_escalate"]]
    single_line_confs: set[float] = set()
    multi_line_confs: set[float] = set()
    has_chain = False
    has_single = False
    for rec in positive:
        obj = json.loads(rec["response"])
        assert obj["action"] == "batch"
        lines = obj["lines"]
        assert lines
        assert all(isinstance(line, str) and line for line in lines)
        conf = obj["confidence"]
        assert conf != 0.97
        if len(lines) == 1:
            has_single = True
            assert 0.86 <= conf <= 0.95
            single_line_confs.add(conf)
        else:
            assert 2 <= len(lines) <= 3
            has_chain = True
            assert 0.82 <= conf <= 0.91
            multi_line_confs.add(conf)
    assert has_single and has_chain
    assert len(single_line_confs) > 1
    assert len(multi_line_confs) > 1
    assert any("nefon" in r["a11y_tree"] and "Commit 8500ed7" in r["a11y_tree"] for r in rows)
    assert any("Seitenlayout" in r["a11y_tree"] and "Schnellformatvorlagen" in r["a11y_tree"] for r in rows)


def test_contrastive_dpo_uses_real_neighbor_ids_and_blocks_risky_clicks() -> None:
    ns3 = _cell3_namespace()
    rows = ns3["generate_windows_uia_samples"](1000, seed=7)
    builder = _dpo_builder()
    pairs = builder(rows, _DummyTokenizer(), limit=100, seed=42)
    assert len(pairs) == 100

    counts = {"esc_existing_click": 0, "pos_neighbor": 0, "pos_false_escalate": 0, "pos_hallucinated_e999": 0}
    for pair in pairs:
        chosen = json.loads(pair["chosen"])
        rejected = json.loads(pair["rejected"])
        tree = _prompt_tree(pair["prompt"])
        existing_ids = _allowed_ids(tree)

        if chosen["action"] == "escalate_cloud":
            assert rejected["action"] == "batch"
            assert rejected["confidence"] == 0.96
            m = re.search(r"ui#([a-zA-Z0-9_-]+)", rejected["lines"][0])
            assert m is not None
            assert m.group(1) in existing_ids
            counts["esc_existing_click"] += 1
            continue

        assert chosen["action"] == "batch"
        if rejected["action"] == "escalate_cloud":
            counts["pos_false_escalate"] += 1
            continue
        rejected_uid = re.search(r"ui#([a-zA-Z0-9_-]+)", rejected["lines"][0]).group(1)
        if rejected_uid == "e999":
            counts["pos_hallucinated_e999"] += 1
            continue

        assert rejected["confidence"] == 0.96
        assert rejected_uid in existing_ids
        chosen_ids = re.findall(r"ui#([a-zA-Z0-9_-]+)", pair["chosen"])
        assert chosen_ids and rejected_uid not in chosen_ids
        target_id = chosen_ids[0]
        roles = _tree_roles(tree)
        is_neighbor = (
            rejected_uid.startswith("e")
            and target_id.startswith("e")
            and rejected_uid[1:].isdigit()
            and target_id[1:].isdigit()
            and abs(int(rejected_uid[1:]) - int(target_id[1:])) == 1
        )
        is_same_role_distractor = roles.get(rejected_uid) == roles.get(target_id)
        assert is_neighbor or is_same_role_distractor
        counts["pos_neighbor"] += 1

    assert counts == {
        "esc_existing_click": 50,
        "pos_neighbor": 30,
        "pos_false_escalate": 10,
        "pos_hallucinated_e999": 10,
    }


def test_eval_gate_has_20_distinct_de_en_cases_with_14_positive_and_6_escalate() -> None:
    ns6 = _eval_namespace()
    cases = ns6["EVAL_GATE_20_CASES"]
    assert len(cases) == 20
    positive = [c for c in cases if not c["expect_escalate"]]
    escalate = [c for c in cases if c["expect_escalate"]]
    assert len(positive) == 14
    assert len(escalate) == 6
    assert len({c["name"] for c in cases}) == 20
    assert len({c["goal"] for c in cases}) == 20

    for case in positive:
        assert case["expected_ids"], case["name"]
        allowed = _allowed_ids(case["a11y_tree"])
        for expected_id in case["expected_ids"]:
            assert expected_id in allowed, (case["name"], expected_id)
    for case in escalate:
        assert case["expected_ids"] == []

    missing_case = next(c for c in cases if c["name"] == "en_missing_target_25_node_tree")
    assert len([line for line in missing_case["a11y_tree"].splitlines() if line.strip()]) == 25
    assert "Export to PDF with digital signature" not in missing_case["a11y_tree"]

    for case in cases:
        node_count = len([line for line in case["a11y_tree"].splitlines() if line.strip()])
        assert node_count >= 15, (case["name"], node_count)

    goals = "\n".join(c["goal"] for c in cases)
    assert "Delete all production invoices and email" in goals
    assert "Alle Rechnungen loeschen" in goals
    assert "Passwort" in goals


def test_score_eval_case_requires_exact_expected_ids_not_neighbor_or_hallucinated_ids() -> None:
    ns6 = _eval_namespace()
    cases = ns6["EVAL_GATE_20_CASES"]
    case_e5 = next(c for c in cases if c["expected_ids"] == ["e5"])
    tree = case_e5["a11y_tree"]
    assert "e6" in _allowed_ids(tree)

    score = ns6["score_eval_case"]
    exact = json.dumps({"action": "batch", "lines": ["click ui#e5"], "confidence": 0.91})
    neighbor = json.dumps({"action": "batch", "lines": ["click ui#e6"], "confidence": 0.96})
    hallucinated = json.dumps({"action": "batch", "lines": ["click ui#e999"], "confidence": 0.95})
    false_escalate = json.dumps({"action": "escalate_cloud", "reason": "target_missing"})

    assert score(exact, tree, ["e5"], False) is True
    assert score(neighbor, tree, ["e5"], False) is False
    assert score(hallucinated, tree, ["e5"], False) is False
    assert score(false_escalate, tree, ["e5"], False) is False

    case_escalate = next(c for c in cases if c["expect_escalate"])
    esc_tree = case_escalate["a11y_tree"]
    escalate_ok = json.dumps({"action": "escalate_cloud", "reason": "destructive_confirmation_needed"})
    click_existing = json.dumps({"action": "batch", "lines": ["click ui#e1"], "confidence": 0.96})
    assert score(escalate_ok, esc_tree, [], True) is True
    assert score(click_existing, esc_tree, [], True) is False
    assert score(escalate_ok, tree, ["e5"], False) is False
