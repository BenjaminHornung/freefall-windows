"""Tests for universal GUI trace harvester and Colab training notebook."""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import freefall.mcp
from freefall.capture.annotate import format_ui_tree_compact
from freefall.config import Config
from freefall.server import Hub
from freefall.server.ipc import start_control_server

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
    assert manifest["positive_records"] == 9  # 4 controls x (descriptive + short) + 1 redacted OCR line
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
    assert manifest["positive_records"] == 2  # "KeepMe (Button)" and "KeepMe"
    assert manifest["processes"] == ["keep.exe"]


# ------------------------------------------------- Freefall elements, short prompts, same-app negatives
PENCIL = {"id": "e17", "role": "Button", "title": "Bleistift", "box": [214, 65, 28, 28]}


def _rows(out_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (out_dir / name).read_text(encoding="utf-8").splitlines()
    ]


def _screen_b64(seed: int, size: tuple[int, int] = (1366, 854)) -> str:
    img = Image.new("RGB", size, (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for i in range(8):  # different per seed, so that no two frames share a hash
        draw.rectangle((i * 150, 100 + 37 * seed, i * 150 + 20 + 9 * seed, 400), fill=(20 * i, 60, 25 * seed))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def _app_frame(seed: int, process: str, title: str, names: list[str], **extra) -> dict:
    elements = [
        {"id": f"e{i}", "role": "Button", "title": name, "box": [20 + 60 * (i % 20), 65 + 40 * (i // 20), 28, 28]}
        for i, name in enumerate(names)
    ]
    return {"process_name": process, "window_title": title, "screenshot_b64": _screen_b64(seed), "ui_elements": elements, **extra}


def test_freefall_box_is_read_as_x_y_width_height() -> None:
    def corners(**elem) -> list[int]:
        frame = {"ui_elements": [{"role": "Button", "title": "Bleistift", **elem}]}
        return [cand["box_px"] for cand in hgt.extract_candidates(frame, 1366, 854)]

    assert corners(**PENCIL) == [[214, 65, 242, 93]]
    assert corners(bbox=[214, 65, 242, 93]) == corners(rect=[214, 65, 242, 93]) == [[214, 65, 242, 93]]  # corners stay corners
    assert corners(box=[214, 65, 0, 0]) == corners(box=[None, 65, 28, 28]) == corners() == []
    assert corners(box=[214, 65, 28, 28], occluded=True) == []

    # The hub may ship a smaller image than the frame its boxes refer to.
    (half,) = hgt.extract_candidates({"ui_elements": [PENCIL], "coord_frame": [1366, 854]}, 683, 427)
    assert half["box_px"] == [107, 32, 121, 46]


def test_prompts_are_descriptive_and_short_unless_the_name_is_ambiguous(tmp_path: Path) -> None:
    for label, short in (
        ("Fett (Strg+Umschalt+F)", "Fett"),
        ("Speichern Strg+S", "Speichern"),
        ("Speichern unter\u2026", "Speichern unter"),
        ("Format (Text)", "Format (Text)"),
        ("x", None),
        ("eins zwei drei vier fünf sechs sieben", None),
        ("api_key=[REDACTED]", None),
    ):
        assert hgt.short_prompt(label) == short

    frame = _app_frame(1, "mspaint.exe", "Unbenannt - Paint", ["Pinsel", "Schließen", "Radierer", "Schließen"])
    frame["ui_elements"].append(PENCIL | {"box": [400, 65, 28, 28]})
    hgt.harvest_frames([frame], tmp_path, neg_ratio=0.0)
    unique = {row["instruction"]: row["name_is_unique"] for row in _rows(tmp_path)}
    assert {name for name, is_unique in unique.items() if is_unique} == {
        *("Bleistift", "Pinsel", "Radierer"), *("Bleistift (Button)", "Pinsel (Button)", "Radierer (Button)"),
    }
    assert unique["Schließen (Button)"] is False and "Schließen" not in unique, "two separate buttons share this name"


def test_same_app_negatives_never_name_something_on_the_screenshot(tmp_path: Path) -> None:
    assert len(format_ui_tree_compact([{}] * 500)) == hgt.UI_TREE_LIMIT
    filler = [f"Zelle {i:03d}" for i in range(hgt.UI_TREE_LIMIT)]
    frames = [
        _app_frame(1, "WINWORD.EXE", "Start - Word", ["Fett", "Zentriert", "Speichern unter"]),
        _app_frame(2, "WINWORD.EXE", "Layout - Word", ["Ränder", "Spalten", "Speichern"], visible_text=["Zentriert drucken"]),
        _app_frame(3, "WINWORD.EXE", "Tabelle - Word", filler),
        _app_frame(4, "mspaint.exe", "Unbenannt - Paint", ["Bleistift", "Pinsel"]),
    ]
    frames[1]["ui_elements"].append({"role": "Button", "title": "Fett", "box": [900, 65, 28, 28], "occluded": True})
    hgt.harvest_frames(frames, tmp_path, neg_ratio=20.0)
    negatives = [row for row in _rows(tmp_path) if row["negative_type"] == "tab_swap"]

    absent = {title: {r["label"] for r in negatives if r["window_title"] == title} for title in {r["window_title"] for r in negatives}}
    # "Speichern" is part of "Speichern unter"; "Zentriert" is on screen as text and "Fett" is only half covered.
    assert absent == {"Start - Word": {"Ränder", "Spalten", *filler}, "Layout - Word": {*filler}}
    assert {row["view"] for row in negatives} == {"full", "native_crop"}
    assert {row["prompt_style"] for row in negatives} == {"descriptive", "short"}, "a short prompt must not reveal the answer"
    for row in negatives:
        with Image.open(tmp_path / row["image"]) as image:
            assert image.size == (row["width"], row["height"]) == ((960, 600) if row["view"] == "full" else (480, 300))


def test_a_window_is_never_in_train_and_val(tmp_path: Path) -> None:
    frames = [_app_frame(i, "mspaint.exe", f"Fenster {i % 4}", [f"Knopf {i}", f"Regler {i}"]) for i in range(8)]
    manifest = hgt.harvest_frames(frames, tmp_path, val_ratio=0.25, neg_ratio=1.0)
    sides = [
        {json.loads(line)["window_title"] for line in (tmp_path / name).read_text(encoding="utf-8").splitlines()}
        for name in ("train.jsonl", "val.jsonl")
    ]
    assert sides[0] and sides[1] and not sides[0] & sides[1]
    assert manifest["val_records"] < manifest["train_records"]


# ------------------------------------------------------------------------------------ live capture
class _FakePaintSession:
    """Answers like Session.call with a connected Windows app. `moved` lists the frames whose screen changes."""

    def __init__(self, moved: tuple[int, ...] = ()) -> None:
        self.calls: list[tuple] = []
        self.moved, self.frame = moved, 0

    async def call(self, op, **args):
        self.calls.append((op, args.get("subop") or args.get("mode")))
        match op, args:
            case "observe", {"mode": "image", "detail": "normal"}:
                self.frame += 1
                return {"jpeg": _screen_b64(self.frame, (683, 427)), "frame_size": [1366, 854], "ocr": [{"text": "Farben"}]}
            case "observe", {"mode": "diff"}:
                rect = [0, 0, 1366, 700] if self.frame in self.moved else [500, 300, 240, 240]
                return {"unchanged": False, "crop_rect": rect, "frame_size": [1366, 854]}
            case "ui", {"subop": "tree", "fresh": True}:
                return {"elements": [PENCIL], "frame": [1366, 854], "root_hwnd": 7}
            case "window", {"subop": "list"}:
                windows = [
                    {"id": 3, "exe": "Code.exe", "title": "main.py", "focused": True},
                    {"id": 7, "exe": "mspaint.exe", "title": "Unbenannt - Paint", "focused": False},
                ]
                return {"ok": True, "data": {"windows": windows}}
        raise AssertionError(f"a harvest must not call {op} {args}")


@pytest.fixture
def hub(tmp_path, monkeypatch) -> Hub:
    """A real Hub whose control file is private to the test. No in-process session may ever start."""

    def no_local_session(*_args):
        raise AssertionError("a harvest must not fall back to an in-process session")

    monkeypatch.setattr(freefall.mcp, "socket_path", lambda port: tmp_path / "control.json")
    monkeypatch.setattr(freefall.mcp, "Session", no_local_session)
    monkeypatch.setenv("PASEO_AGENT_ID", "11111111-2222-3333-4444-555555555555")
    return Hub(Config(provider="fake", decider="fake"))


def _capture(hub: Hub, tmp_path: Path, **kwargs) -> list[dict]:
    async def run() -> list[dict]:
        async with start_control_server(hub.control, tmp_path / "control.json"):
            return await asyncio.to_thread(hgt.capture_from_bridge, interval_s=0, **kwargs)

    return asyncio.run(run())


def test_live_capture_reads_image_tree_and_window_from_the_hub(hub, tmp_path, capsys) -> None:
    session = _FakePaintSession(moved=(2,))
    hub.sessions.add(session)
    frames = _capture(hub, tmp_path, num_frames=3)

    assert len(frames) == 2 and "Frame 2/3 skipped: the screen changed" in capsys.readouterr().err
    assert {op for op, _ in session.calls} == {"observe", "ui", "window"}
    assert hub.voice_host_registry == {}, "a harvest must not take over the agent's voice routing"

    manifest = hgt.harvest_frames(frames, tmp_path / "out", preserve_native=True, neg_ratio=0.0)
    assert manifest["processes"] == ["mspaint.exe"], "the window of the UIA tree counts, not the focused one"
    rows = _rows(tmp_path / "out")
    assert {row["instruction"] for row in rows} == {"Bleistift", "Bleistift (Button)"}
    assert all(row["box_px"] == [107, 32, 121, 46] and row["window_title"] == "Unbenannt - Paint" for row in rows)
    (first, _) = (tmp_path / "out" / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(first)["visible_labels"] == ["Bleistift", "Farben", "Unbenannt - Paint"]


def test_live_capture_stops_cleanly_without_a_hub_or_a_connected_app(hub, tmp_path, monkeypatch, capsys) -> None:
    with pytest.raises(hgt.HubOfflineError, match="start Freefall first"):
        hgt.capture_from_bridge(num_frames=1)  # no control file
    with pytest.raises(hgt.HubOfflineError):
        _capture(hub, tmp_path, num_frames=1)  # hub is up, but no app is connected

    monkeypatch.setenv("FREEFALL_PORT", "8765")  # restored after main() overwrites it
    out_dir = tmp_path / "out"
    assert hgt.main(["--bridge-url", "http://127.0.0.1:9123", "--output-dir", str(out_dir)]) == 2
    assert "port 9123" in capsys.readouterr().err and not out_dir.exists()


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


@pytest.mark.parametrize(
    ("size", "instruction"),
    [
        ((1920, 1080), "Fett"),
        ((1920, 1080), "icon"),
        ((1366, 768), "Fett"),
        ((1366, 768), "icon"),
    ],
)
def test_zoom_crop_around_matches_runtime_grounder(size: tuple[int, int], instruction: str) -> None:
    from freefall.point.grounder import _zoom_crop_box

    width, height = size
    img = Image.new("RGB", size, (240, 240, 240))
    bbox_norm = [400, 300, 440, 340]
    cx = (bbox_norm[0] + bbox_norm[2]) * width / 2000.0
    cy = (bbox_norm[1] + bbox_norm[3]) * height / 2000.0
    left, top, crop_w, crop_h = _zoom_crop_box(width, height, cx, cy, instruction)
    assert hgt._zoom_crop_around(img, bbox_norm, instruction) == (left, top, left + crop_w, top + crop_h)


def test_load_eval_hashes_computes_dhash_from_relative_image_and_catches_raw_frame(tmp_path: Path) -> None:
    import hashlib

    eval_dir = tmp_path / "eval"
    img_dir = eval_dir / "images"
    img_dir.mkdir(parents=True)
    eval_png = _make_screenshot(
        img_dir / "sample.png",
        size=(1366, 854),
        bg=(25, 35, 50),
        boxes=[((100, 80, 160, 120), (220, 60, 40)), ((700, 400, 900, 520), (40, 180, 220))],
    )
    file_sha = hashlib.sha256(eval_png.read_bytes()).hexdigest()
    manifest = eval_dir / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "legacy_0", "image": "images/sample.png", "image_sha256": file_sha}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "harvest"
    frames = [
        {
            "process_name": "app.exe",
            "window_title": "Eval Shot",
            "screenshot": str(eval_png),
            "ui_elements": [{"name": "Run", "role": "Button", "bbox": [100, 80, 160, 120]}],
        }
    ]
    result = hgt.harvest_frames(frames, out_dir, eval_hashes_path=manifest, neg_ratio=0.0, val_ratio=0.0)
    assert result["eval_duplicates_skipped"] == 1
    assert result["positive_records"] == 0


def test_duplicate_ok_buttons_and_pairwise_overlap_skip_inpaint_and_modal_negatives(tmp_path: Path) -> None:
    # A overlaps B and C, while B and C are disjoint: pairwise check must mark all non-unique.
    candidates = [
        {"label": "OK", "bbox": [100, 100, 300, 140]},
        {"label": "OK", "bbox": [110, 100, 140, 140]},
        {"label": "OK", "bbox": [260, 100, 290, 140]},
    ]
    hgt._add_short_instructions(candidates)
    assert all(c["name_is_unique"] is False and c["short_instruction"] is None for c in candidates)

    # Frame with two disjoint "OK" buttons must never emit erased_inpaint/modal_occlusion labeled "OK".
    shot = _make_screenshot(
        tmp_path / "dupes.png",
        size=(960, 600),
        boxes=[
            ((100, 100, 136, 130), (200, 30, 30)),
            ((400, 100, 436, 130), (200, 30, 30)),
            ((650, 100, 686, 130), (30, 160, 60)),
        ],
    )
    frames = [
        {
            "process_name": "dialog.exe",
            "window_title": "Confirm",
            "screenshot": str(shot),
            "ui_elements": [
                {"name": "OK", "role": "Button", "bbox": [100, 100, 136, 130]},
                {"name": "OK", "role": "Button", "bbox": [400, 100, 436, 130]},
                {"name": "Cancel", "role": "Button", "bbox": [650, 100, 686, 130]},
            ],
        }
    ]
    out_dir = tmp_path / "out_dupes"
    hgt.harvest_frames(frames, out_dir, neg_ratio=5.0, val_ratio=0.0, seed=9)
    rows = _rows(out_dir)
    ok_false_negs = [
        r for r in rows if r["negative_type"] in ("erased_inpaint", "modal_occlusion") and r["label"] == "OK"
    ]
    assert ok_false_negs == []
    assert any(r["negative_type"] == "erased_inpaint" and r["label"] == "Cancel" for r in rows)
    assert any(r["negative_type"] == "modal_occlusion" and r["label"] == "Cancel" for r in rows)


def test_modal_occlusion_fully_covers_right_edge_target() -> None:
    target_color = (220, 20, 20)
    box = (930, 200, 960, 230)
    img = Image.new("RGB", (960, 600), (240, 240, 240))
    ImageDraw.Draw(img).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=target_color)

    occluded = hgt.synthesize_modal_occlusion(img, box)
    for y in range(box[1], box[3]):
        for x in range(box[0], box[2]):
            assert occluded.getpixel((x, y)) != target_color, f"right-edge pixel ({x}, {y}) stayed uncovered"


def test_split_group_strips_document_name(tmp_path: Path) -> None:
    frames = [
        _app_frame(1, "WINWORD.EXE", "Bericht.docx - Word", ["Fett"]),
        _app_frame(2, "winword.exe", "Dokument1 - Word", ["Kursiv"]),
        _app_frame(3, "WINWORD.EXE", "Speichern unter", ["Abbrechen"]),
    ]
    hgt.harvest_frames(frames, tmp_path, val_ratio=0.0, neg_ratio=0.0)
    groups = {row["window_title"]: row["split_group"] for row in _rows(tmp_path)}
    assert groups["Bericht.docx - Word"] == groups["Dokument1 - Word"]
    assert groups["Speichern unter"] != groups["Bericht.docx - Word"]
