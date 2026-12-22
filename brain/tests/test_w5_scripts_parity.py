"""Offline parity tests for Wave 5 Grounder v4 notebook and script review fixes (M1, L4, L5, L6)."""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "freefall_grounder_v4_clean.ipynb"
_SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import eval_grounder_gguf as ege  # noqa: E402
import harvest_gui_traces as hgt  # noqa: E402
from freefall.point.grounder import _zoom_crop_box  # noqa: E402


def _load_v4_pure_module() -> ModuleType:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    module = ModuleType("grounder_v4_w5_pure")
    sys.modules[module.__name__] = module
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"<{cell['id']}>", "exec")
        if "pure" in cell["metadata"].get("tags", []) and cell["id"] != "grpo-math":
            exec(compile(source, f"<{cell['id']}>", "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def nb() -> ModuleType:
    return _load_v4_pure_module()


# ---------------------------------------------------------------------------
# M1: notebook callers pass instruction= to native_crop_size / build_native_crop_pair
# ---------------------------------------------------------------------------


def test_notebook_all_three_crop_callers_match_runtime_crop_size(nb: ModuleType, tmp_path: Path) -> None:
    size = (1920, 1080)
    width, height = size
    small_expected = _zoom_crop_box(width, height, width // 2, height // 2, "swatch")[2:]
    general_expected = _zoom_crop_box(width, height, width // 2, height // 2, "Save Changes")[2:]
    assert small_expected == (768, 432)
    assert general_expected == (960, 540)

    def make_scene(label: str, instructions: tuple[str, ...], scene_id: str):
        img = Image.new("RGB", size, (240, 240, 240))
        phrase = nb.TargetPhrase(label=label, instructions=instructions, aliases=(label,))
        neighbor_box = (800, 300, 840, 330)
        elem = nb.UiElement(phrase=phrase, box=(100, 100, 118, 118), hard_neighbors=(neighbor_box,))
        absent_phrase = nb.TargetPhrase(label=f"Missing {label}", instructions=(f"Missing {label}",), aliases=(f"Missing {label}",))
        return nb.Scene(
            scene_id=scene_id,
            source="synthetic",
            kind="swatch" if "Farbfeld" in label or "swatch" in label else "button",
            lang="de" if "Farbfeld" in label else "en",
            image=img,
            elements=[elem],
            visible_labels=[label],
            absent_pool=[absent_phrase],
        )

    # 1. scene_to_records positive native_crop caller (build_native_crop_pair)
    for idx, (label, expected) in enumerate(
        (
            ("Rotes Farbfeld", small_expected),
            ("Red color swatch", small_expected),
            ("Select brush", small_expected),
            ("Save Changes", general_expected),
        )
    ):
        scene = make_scene(label, (label, f'Click "{label}"'), f"m1_{idx}")
        records = nb.scene_to_records(scene, tmp_path, random.Random(idx), crop_prob=1.0, negative_share=0.0)
        crop_recs = [r for r in records if r["view"] == "native_crop"]
        assert len(crop_recs) == 1, label
        with Image.open(tmp_path / crop_recs[0]["image"]) as crop_img:
            assert crop_img.size == expected, f"{label}: got {crop_img.size}, expected {expected}"

    # 2. random_native_crop caller
    canvas = Image.new("RGB", size, (240, 240, 240))
    assert nb.random_native_crop(canvas, random.Random(0), instruction="Rotes Farbfeld").size == small_expected
    assert nb.random_native_crop(canvas, random.Random(0), instruction="brush").size == small_expected
    assert nb.random_native_crop(canvas, random.Random(0), instruction="Save Changes").size == general_expected

    # 3. neighbor_crop_negative caller
    swatch_scene = make_scene("Rotes Farbfeld", ("Rotes Farbfeld",), "m1_neigh_swatch")
    swatch_neg = nb.neighbor_crop_negative(swatch_scene, random.Random(0))
    assert swatch_neg is not None
    assert swatch_neg[0].size == small_expected

    button_scene = make_scene("Save Changes", ("Save Changes",), "m1_neigh_btn")
    button_neg = nb.neighbor_crop_negative(button_scene, random.Random(0))
    assert button_neg is not None
    assert button_neg[0].size == general_expected


# ---------------------------------------------------------------------------
# L4: modal-occlusion clamp covers all 4 edges + top-left corner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "box"),
    [
        ("left", (2, 200, 32, 230)),
        ("top", (200, 2, 230, 32)),
        ("right", (928, 200, 958, 230)),
        ("bottom", (200, 568, 230, 598)),
        ("top_left_corner", (2, 2, 24, 24)),
        ("bottom_right_corner", (936, 576, 958, 598)),
    ],
)
def test_modal_occlusion_covers_all_four_edges(name: str, box: tuple[int, int, int, int]) -> None:
    target_color = (220, 20, 20)
    img = Image.new("RGB", (960, 600), (240, 240, 240))
    ImageDraw.Draw(img).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=target_color)

    occluded = hgt.synthesize_modal_occlusion(img, box, rng=random.Random(1))
    uncovered = [
        (x, y)
        for y in range(box[1], box[3])
        for x in range(box[0], box[2])
        if occluded.getpixel((x, y)) == target_color
    ]
    assert not uncovered, f"{name} target left uncovered pixels: {uncovered[:5]}"


# ---------------------------------------------------------------------------
# L5: unified pixel_sha256 leakage guard + warning on unreadable manifest images
# ---------------------------------------------------------------------------


def test_eval_manifest_pixel_sha256_matches_reencoded_image_in_harvester(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    records = ege.generate_synthetic_benchmark(eval_dir, n_positive=1, n_negative=0, seed=23)
    rec = records[0]
    src_path = eval_dir / rec["image"]

    # Re-encode the exact same RGB pixels with different PNG compression (different file bytes).
    reencoded_path = tmp_path / "reencoded.png"
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        expected_pixel_sha, _ = hgt.compute_image_hashes(rgb)
        rgb.save(reencoded_path, format="PNG", compress_level=0)
    assert reencoded_path.read_bytes() != src_path.read_bytes()
    assert rec["image_sha256"] == ege._sha256_file(src_path)
    assert rec["pixel_sha256"] == expected_pixel_sha
    assert rec["pixel_sha256"] != rec["image_sha256"]

    # Put a bogus dhash on the manifest row so only exact pixel_sha256 can catch the leak.
    pixel_only_manifest = tmp_path / "pixel_only_manifest.jsonl"
    row = dict(rec)
    row["image_dhash"] = "0000000000000000"
    pixel_only_manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    eval_shas, _ = hgt.load_eval_hashes(pixel_only_manifest)
    with Image.open(reencoded_path) as im:
        reenc_pixel_sha, _ = hgt.compute_image_hashes(im)
    assert reenc_pixel_sha in eval_shas
    assert hgt.is_eval_duplicate(reenc_pixel_sha, "ffffffffffffffff", eval_shas, set()) is True

    # Explicit file_sha256 must stay separate from pixel_sha256.
    file_only_manifest = tmp_path / "file_only_manifest.jsonl"
    file_only_manifest.write_text(
        json.dumps({"id": "f0", "file_sha256": expected_pixel_sha, "dhash": "0000000000000000"}) + "\n",
        encoding="utf-8",
    )
    file_only_shas, _ = hgt.load_eval_hashes(file_only_manifest)
    assert expected_pixel_sha not in file_only_shas


def test_load_eval_hashes_warns_with_count_for_missing_or_corrupt_images(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a valid png")
    manifest = tmp_path / "legacy_manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"id": "missing_0", "image": "does_not_exist.png", "image_sha256": "11" * 32}),
                json.dumps({"id": "corrupt_1", "image": "corrupt.png", "image_sha256": "22" * 32}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with caplog.at_level("WARNING", logger=hgt.__name__):
        hgt.load_eval_hashes(manifest)

    assert any("2 missing or unreadable image(s)" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# L6: default bbox_format per dataset in SCREENSPOT_DATASETS
# ---------------------------------------------------------------------------


def _png_bytes(width: int = 1000, height: int = 1000) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 210, 220)).save(buf, format="PNG")
    return buf.getvalue()


def test_screenspot_default_bbox_formats_and_fail_closed_custom_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    png_data = _png_bytes(1000, 1000)
    monkeypatch.setattr(ege, "_http_get_bytes", lambda _url, _timeout: png_data)

    # 1. Primary OS-Copilot/ScreenSpot-v2: no bbox_format -> px_xywh; explicit norm_xywh honored.
    def fake_primary_json(url: str, _timeout: float):
        assert "OS-Copilot/ScreenSpot-v2" in url
        return {
            "rows": [
                {
                    "row": {
                        "image": "https://example.invalid/ss2_a.png",
                        "instruction": "Pixel Button",
                        "bbox": [620, 550, 80, 50],
                    }
                },
                {
                    "row": {
                        "image": "https://example.invalid/ss2_b.png",
                        "instruction": "Explicit Norm Button",
                        "bbox": [0.62, 0.55, 0.08, 0.05],
                        "bbox_format": "norm_xywh",
                    }
                },
            ]
        }

    monkeypatch.setattr(ege, "_http_get_json", fake_primary_json)
    primary_groups = ege._download_screenspot_groups(tmp_path / "cache_primary", timeout_s=5.0)
    primary_by_label = {
        ann["label"]: ann["bbox"] for g in primary_groups for ann in g["annotations"]
    }
    assert primary_by_label["Pixel Button"] == [620, 550, 80, 50]
    assert primary_by_label["Explicit Norm Button"] == [620, 550, 80, 50]
    assert all(len(g["pixel_sha256"]) == 64 for g in primary_groups)

    # 2. Fallback rootsautomation/ScreenSpot (no bbox_format column) -> norm_xyxy.
    def fake_fallback_json(url: str, _timeout: float):
        if "OS-Copilot/ScreenSpot-v2" in url:
            raise OSError("primary unavailable")
        assert "rootsautomation/ScreenSpot" in url
        return {
            "rows": [
                {
                    "row": {
                        "image": "https://example.invalid/ss1.png",
                        "instruction": "Fallback Button",
                        "bbox": [0.62, 0.55, 0.70, 0.60],
                    }
                }
            ]
        }

    monkeypatch.setattr(ege, "_http_get_json", fake_fallback_json)
    fallback_groups = ege._download_screenspot_groups(tmp_path / "cache_fallback", timeout_s=5.0)
    assert fallback_groups[0]["annotations"][0]["bbox"] == [620, 550, 80, 50]

    # 3. Unrecognized custom dataset without bbox_format still fails closed.
    monkeypatch.setattr(
        ege,
        "SCREENSPOT_DATASETS",
        (("custom/ambiguous-ds", "default", "test", None),),
    )
    monkeypatch.setattr(
        ege,
        "_http_get_json",
        lambda _url, _timeout: {
            "rows": [
                {
                    "row": {
                        "image": "https://example.invalid/custom.png",
                        "instruction": "Ambiguous Button",
                        "bbox": [0.62, 0.55, 0.70, 0.60],
                    }
                }
            ]
        },
    )
    with caplog.at_level("WARNING", logger=ege.__name__):
        with pytest.raises(RuntimeError, match="no valid image\\+bbox groups"):
            ege._download_screenspot_groups(tmp_path / "cache_custom", timeout_s=5.0)
    assert any("missing or unknown bbox_format" in rec.message for rec in caplog.records)
