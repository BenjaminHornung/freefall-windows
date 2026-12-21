"""CPU validation tests for the 2-in-1 Colab notebook (Micro-Planner v5 + Grounder v2)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[2]
    / "colab"
    / "freefall_all_in_one_v5_and_grounder.ipynb"
)


def _load_notebook() -> dict:
    assert NOTEBOOK_PATH.exists(), f"Missing combined notebook: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_by_id(nb: dict, cell_id: str) -> str:
    for cell in nb["cells"]:
        if cell.get("id") == cell_id:
            return "".join(cell.get("source", []))
    raise KeyError(f"Cell id not found: {cell_id}")


def test_all_code_cells_are_valid_python_ast() -> None:
    nb = _load_notebook()
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 12
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"cell_{idx}_{cell.get('id')}")


def test_runtime_unassign_only_in_final_cell_and_guarded() -> None:
    nb = _load_notebook()
    unassign_cells = [
        c.get("id")
        for c in nb["cells"]
        if c.get("cell_type") == "code"
        and "runtime.unassign()" in "".join(c.get("source", []))
    ]
    assert unassign_cells == ["final-summary-shutdown"], (
        f"runtime.unassign() must only live in final-summary-shutdown, found in {unassign_cells}"
    )
    final_src = _cell_by_id(nb, "final-summary-shutdown")
    assert "if AUTO_DISCONNECT_AT_END:" in final_src


def test_stage_switches_shared_llama_cpp_and_portable_quants() -> None:
    nb = _load_notebook()
    cfg = _cell_by_id(nb, "master-config-gpu-guard")
    assert "RUN_STAGE_1_MICROPLANNER_V5" in cfg
    assert "RUN_STAGE_2_GROUNDER_V2" in cfg
    assert "AUTO_DISCONNECT_AT_END" in cfg
    assert 'LLAMA_CPP_DIR = Path("/content/llama.cpp")' in cfg
    assert '"Q4_K_M"' in cfg
    assert '"Q8_0"' in cfg

    stage1_eval = _cell_by_id(nb, "stage1-v5-eval-export")
    stage2_eval = _cell_by_id(nb, "stage2-gr-eval-export")
    assert "ensure_llama_cpp_built(" in stage1_eval
    assert "ensure_llama_cpp_built(" in stage2_eval
    assert "GR_PORTABLE_QUANT" in stage2_eval


def test_stage_barrier_and_sprint_n1_guards_present() -> None:
    nb = _load_notebook()
    stage1_data = _cell_by_id(nb, "stage1-v5-datasets")
    assert "is_password=true" in stage1_data
    assert "protected_password_control" in stage1_data
    assert "stale_state_missing_target" in stage1_data
    assert "format_microplanner_prompt" not in stage1_data
    assert "format_microplanner_input(" in stage1_data
    assert '"response": _target' in stage1_data
    assert '"a11y_tree": _tree' in stage1_data

    barrier = _cell_by_id(nb, "stage-barrier-cleanup")
    assert "free_gpu_memory(" in barrier
    assert "MP_WORK_DIR" in barrier


def test_no_undefined_top_level_names_across_all_cells() -> None:
    import builtins

    nb = _load_notebook()
    defined = set(dir(builtins)) | {"__name__", "__file__", "get_ipython"}
    undefined_by_cell: dict[str, list[str]] = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        tree = ast.parse(src, filename=f"cell_{idx}")
        cell_defs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cell_defs.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    cell_defs.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    cell_defs.add(a.asname or a.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                cell_defs.add(node.id)
            elif isinstance(node, ast.arg):
                cell_defs.add(node.arg)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                cell_defs.add(node.name)
        allowed = defined | cell_defs
        loads = {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        missing = sorted(loads - allowed)
        if missing:
            undefined_by_cell[str(cell.get("id") or idx)] = missing
        defined |= cell_defs
    assert not undefined_by_cell, f"Undefined names in notebook cells: {undefined_by_cell}"

