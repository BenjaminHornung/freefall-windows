"""Tests for universal GUI trace harvester and Colab training notebook."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import harvest_gui_traces as hgt


def _make_screenshot(
    path: Path,
    *,
    bg: tuple[int, int, int] = (240, 244, 248),
    boxes: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] | None = None,
    size: tuple[int, int] = (1920, 1200),
) -> Path:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    for box, color in boxes or []:
        draw.rectangle(box, fill=color)
    img.save(path, format="PNG")
    return path


def test_multilingual_multiapp_harvest_and_secret_redaction(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    out_dir = tmp_path / "out"

    img_browser = _make_screenshot(
        session_dir / "browser.png",
        boxes=[((100, 80, 140, 110), (20, 90, 220))],
    )
    img_ide = _make_screenshot(
        session_dir / "ide.png",
        boxes=[((200, 100, 240, 130), (30, 160, 80))],
    )
    img_settings = _make_screenshot(
        session_dir / "settings.png",
        boxes=[((300, 200, 340, 230), (200, 50, 50))],
    )
    img_office = _make_screenshot(
        session_dir / "office.png",
        boxes=[((400, 300, 440, 330), (15, 110, 190))],
    )

    frames = [
        {
            "process_name": "msedge.exe",
            "window_title": "Docs - Bearer super_secret_token_12345",
            "screenshot": str(img_browser),
            "ui_elements": [
                {"name": "Reload page", "role": "Button", "bbox": [100, 80, 140, 110]},
            ],
            "ocr_lines": [
                {"text": "api_key=sk-proj-abcdef1234567890", "bbox": [500, 100, 700, 140]},
            ],
        },
        {
            "process_name": "Code.exe",
            "window_title": "main.py - Visual Studio Code",
            "screenshot": str(img_ide),
            "ui_elements": [
                {"name": "設定を開く", "role": "Button", "bbox": [200, 100, 240, 130]},
            ],
            "ocr_lines": [],
        },
        {
            "process_name": "SystemSettings.exe",
            "window_title": "Einstellungen",
            "screenshot": str(img_settings),
            "ui_elements": [
                {"name": "Netzwerk & Internet", "role": "ListItem", "bbox": [300, 200, 340, 230]},
            ],
            "ocr_lines": [],
        },
        {
            "process_name": "WINWORD.EXE",
            "window_title": "Bericht.docx",
            "screenshot": str(img_office),
            "ui_elements": [
                {"name": "Speichern unter", "role": "MenuItem", "bbox": [400, 300, 440, 330]},
            ],
            "ocr_lines": [],
        },
    ]
    (session_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(f, ensure_ascii=False) for f in frames),
        encoding="utf-8",
    )

    loaded = hgt.load_offline_frames(session_dir)
    manifest = hgt.harvest_frames(loaded, out_dir, val_ratio=0.2, neg_ratio=0.0, seed=7)

    assert manifest["resolution"] == "960x600"
    assert manifest["positive_records"] == 5
    assert manifest["processes"] == ["Code.exe", "SystemSettings.exe", "WINWORD.EXE", "msedge.exe"]

    all_rows = [
        json.loads(line)
        for fname in ("train.jsonl", "val.jsonl")
        for line in (out_dir / fname).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = {r["label"] for r in all_rows}
    assert "Reload page" in labels
    assert "設定を開く" in labels
    assert "Netzwerk & Internet" in labels
    assert "Speichern unter" in labels

    # Secret redaction check
    joined = json.dumps(all_rows, ensure_ascii=False)
    assert "super_secret_token_12345" not in joined
    assert "sk-proj-abcdef1234567890" not in joined
    assert "[REDACTED]" in joined

    # Normalized 0..1000 coords & 960x600 saved images
    for row in all_rows:
        assert 0 <= row["target"]["x"] <= 1000
        assert 0 <= row["target"]["y"] <= 1000
        saved_img = Image.open(out_dir / row["image"])
        assert saved_img.size == (960, 600)


def test_three_stage_hard_negatives_and_inpainting_pixels(tmp_path: Path) -> None:
    # Verify pure-Pillow erased-box inpainting actually erases the icon & changes pixels
    img = Image.new("RGB", (960, 600), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    box = (100, 100, 130, 130)  # 30x30 <= 48px
    draw.rectangle(box, fill=(220, 20, 20))
    assert img.getpixel((115, 115)) == (220, 20, 20)

    erased = hgt.inpaint_erased_box(img, box)
    assert erased.getpixel((115, 115)) == (240, 240, 240)

    # Verify modal occlusion changes pixels over target box
    occluded = hgt.synthesize_modal_occlusion(img, box)
    assert occluded.getpixel((115, 115)) != (220, 20, 20)

    # End-to-end 3-stage negative generation across 2 states of same app
    s_dir = tmp_path / "s"
    s_dir.mkdir()
    img_a = _make_screenshot(
        s_dir / "a.png",
        size=(960, 600),
        boxes=[((50, 50, 80, 80), (200, 10, 10)), ((120, 50, 150, 80), (10, 200, 10))],
    )
    img_b = _make_screenshot(
        s_dir / "b.png",
        size=(960, 600),
        boxes=[((200, 50, 230, 80), (10, 10, 200)), ((260, 50, 290, 80), (200, 200, 10))],
    )
    frames = [
        {
            "process_name": "app.exe",
            "window_title": "Tab A",
            "screenshot": str(img_a),
            "ui_elements": [
                {"name": "Alpha", "role": "Button", "bbox": [50, 50, 80, 80]},
                {"name": "Beta", "role": "Button", "bbox": [120, 50, 150, 80]},
            ],
        },
        {
            "process_name": "app.exe",
            "window_title": "Tab B",
            "screenshot": str(img_b),
            "ui_elements": [
                {"name": "Gamma", "role": "Button", "bbox": [200, 50, 230, 80]},
                {"name": "Delta", "role": "Button", "bbox": [260, 50, 290, 80]},
            ],
        },
    ]
    out_dir = tmp_path / "out_neg"
    manifest = hgt.harvest_frames(frames, out_dir, neg_ratio=2.5, val_ratio=0.0, seed=123)
    breakdown = manifest["negative_breakdown"]
    assert breakdown.get("tab_swap", 0) > 0
    assert breakdown.get("erased_inpaint", 0) > 0
    assert breakdown.get("modal_occlusion", 0) > 0


def test_eval_hash_deduplication(tmp_path: Path) -> None:
    s_dir = tmp_path / "s"
    s_dir.mkdir()
    eval_img_p = _make_screenshot(s_dir / "eval.png", size=(960, 600), boxes=[((10, 10, 40, 40), (0, 0, 255))])
    keep_img_p = _make_screenshot(
        s_dir / "keep.png",
        size=(960, 600),
        bg=(20, 30, 45),
        boxes=[
            ((0, 0, 480, 600), (220, 220, 220)),
            ((500, 400, 540, 440), (0, 255, 0)),
        ],
    )

    with Image.open(eval_img_p) as im:
        sha, dhash = hgt.compute_image_hashes(im)
    eval_hash_file = tmp_path / "eval_hashes.json"
    eval_hash_file.write_text(json.dumps([{"sha256": sha, "dhash": dhash}]), encoding="utf-8")

    frames = [
        {
            "process_name": "eval.exe",
            "window_title": "Eval",
            "screenshot": str(eval_img_p),
            "ui_elements": [{"name": "SkipMe", "role": "Button", "bbox": [10, 10, 40, 40]}],
        },
        {
            "process_name": "keep.exe",
            "window_title": "Keep",
            "screenshot": str(keep_img_p),
            "ui_elements": [{"name": "KeepMe", "role": "Button", "bbox": [500, 400, 540, 440]}],
        },
    ]
    out_dir = tmp_path / "out_dedup"
    manifest = hgt.harvest_frames(frames, out_dir, eval_hashes_path=eval_hash_file, neg_ratio=0.0, val_ratio=0.0)
    assert manifest["eval_duplicates_skipped"] == 1
    assert manifest["positive_records"] == 1
    assert manifest["processes"] == ["keep.exe"]


def test_colab_notebook_valid_nbformat4_and_ast_parse() -> None:
    nb_path = Path(__file__).resolve().parents[2] / "colab" / "freefall_grounder_sft_grpo.ipynb"
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 6

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        assert src.strip(), f"Empty code cell at index {idx}"
        ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")

    full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for marker in (
        "cua-lite/ScaleCUA",
        "mlfoundations-cua-dev/agentnet-clicks",
        "HongxinLi/ScreenSpot_v2",
        "VisualLocalizerOutput",
        "resize_aspect_preserving",
        "assert len(train_records) >= 200",
        "synthesize_hard_negatives",
        "mm_token_type_ids",
        "--no-mtp",
        "run_streamed",
        "-DGGML_CUDA=OFF",
        "llama-quantize",
        "llama-mtmd-cli",
        "runtime.unassign()",
    ):
        assert marker in full_text, f"Missing hardened v2 marker in Notebook 1: {marker}"

    # Also validate the 5-minute TruthRL-GRPO Resume notebook (resumes from Drive checkpoint-1430)
    grpo_nb_path = Path(__file__).resolve().parents[2] / "colab" / "freefall_grounder_v2_grpo_resume.ipynb"
    assert grpo_nb_path.exists(), f"Missing GRPO resume notebook: {grpo_nb_path}"
    grpo_nb = json.loads(grpo_nb_path.read_text(encoding="utf-8"))
    assert grpo_nb["nbformat"] == 4
    for idx, cell in enumerate(c for c in grpo_nb["cells"] if c.get("cell_type") == "code"):
        ast.parse("".join(cell.get("source", [])), filename=f"{grpo_nb_path.name}:cell_{idx}")
    grpo_text = "\n".join("".join(c.get("source", [])) for c in grpo_nb["cells"])
    for marker in (
        "checkpoint-1430",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "use_kernels=False",
        "guided_injects",
        "BEFORE_GRPO_SFT1430",
        "AFTER_GRPO",
        "--no-mtp",
        "errors=\"replace\"",
        "runtime.unassign()",
    ):
        assert marker in grpo_text, f"Missing marker in GRPO resume notebook: {marker}"
