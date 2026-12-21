"""CPU validation tests for colab/freefall_grounder_v2_resume.ipynb (AST, resume hooks, anti-crash guards)."""
from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parents[2] / "colab" / "freefall_grounder_v2_resume.ipynb"


def _load_code_cells() -> list[tuple[int, str]]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    return [
        (idx, "".join(cell["source"]))
        for idx, cell in enumerate(nb["cells"])
        if cell.get("cell_type") == "code"
    ]


def test_grounder_v2_resume_notebook_syntax_and_zero_undefined_cross_cell_names() -> None:
    cells = _load_code_cells()
    assert len(cells) >= 6

    defined: set[str] = set(dir(builtins)) | {"__name__", "__file__", "get_ipython"}
    # Collect top-level defs/imports across cells in execution order and verify no undefined names.
    for idx, src in cells:
        tree = ast.parse(src, filename=f"cell_{idx}")
        # Check free references in module-level expressions/assignments against prior + current cell defs
        local_defs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local_defs.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local_defs.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        local_defs.add(alias.asname or alias.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                local_defs.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local_defs.add(node.name)
            elif isinstance(node, ast.arg):
                local_defs.add(node.arg)

        known = defined | local_defs
        missing = sorted(
            {
                node.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id not in known
            }
        )
        assert not missing, f"Cell {idx} has undefined names: {missing}"
        defined |= local_defs


def test_grounder_v2_resume_notebook_enforces_crash_proof_checkpoints_and_dual_gguf() -> None:
    full_src = "\n".join(src for _, src in _load_code_cells())
    assert 'dataloader_num_workers=0' in full_src
    assert 'resume_from_checkpoint=resume_ckpt' in full_src
    assert 'SFT_SAVE_STEPS = int(os.environ.get("FREEFALL_SFT_SAVE_STEPS", "50"))' in full_src
    assert 'GRPO_SAVE_EVERY = int(os.environ.get("FREEFALL_GRPO_SAVE_EVERY", "25"))' in full_src
    assert 'TOTAL_SAMPLES = int(os.environ.get("FREEFALL_TOTAL_SAMPLES", "4800"))' in full_src
    assert 'grpo_progress.json' in full_src
    assert 'sft_final_adapter' in full_src
    assert 'GR_PORTABLE_QUANT' in full_src
    assert '"Q4_K_M"' in full_src and '"Q8_0"' in full_src
