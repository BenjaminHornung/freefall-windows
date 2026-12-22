"""Offline CPU validation of colab/freefall_grounder_v3_native_crop.ipynb.

Cells tagged "pure" need neither GPU nor network. They are executed as one
module, so these tests run the code that trains the model, not a copy of it.
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import random
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin

from freefall.point.grounder import _build_direct_ground_prompt, _zoom_crop_box

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "freefall_grounder_v3_native_crop.ipynb"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_grounder_gguf as benchmark  # noqa: E402

NOTEBOOK = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
CODE_CELLS = {c["id"]: "".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"}
PURE_CELLS = [c["id"] for c in NOTEBOOK["cells"] if "pure" in c["metadata"].get("tags", [])]


def _top_level(cell_id: str, *names: str, **given) -> dict:
    """Evaluate only these top-level definitions of a cell that needs a GPU, Drive or the network."""
    def defines(node: ast.stmt) -> bool:
        if isinstance(node, ast.Assign):
            return any(isinstance(n, ast.Name) and n.id in names for t in node.targets for n in ast.walk(t))
        return getattr(node, "name", None) in names

    namespace: dict = {"os": os, **given}
    body = [node for node in ast.parse(CODE_CELLS[cell_id]).body if defines(node)]
    exec(compile(ast.Module(body, []), f"<{cell_id}>", "exec"), namespace)
    return {name: namespace[name] for name in names}


def _run_cells(module_name: str, cell_ids: list[str]) -> ModuleType:
    module = ModuleType(module_name)
    sys.modules[module_name] = module  # dataclasses look their module up here
    for cell_id in cell_ids:
        exec(compile(CODE_CELLS[cell_id], f"<{cell_id}>", "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def nb() -> ModuleType:
    return _run_cells("grounder_v3_pure", [c for c in PURE_CELLS if c != "grpo-math"])


@pytest.fixture(scope="module")
def scenes(nb):
    """Several scenes of every small-target kind and of the German UI, in both languages."""
    try:
        nb.ui_font_paths()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    kinds = [(kind, lang) for kind in nb.SMALL_KINDS for lang in ("en", "de")] + [("button", "de")]
    return [
        nb.generate_scene(kind, lang, random.Random(f"{kind}{lang}{i}"), f"{kind}_{lang}_{i}", "small_target")
        for kind, lang in kinds
        for i in range(4)
    ]


# ------------------------------------------------------------ notebook structure
def test_notebook_is_valid_and_cells_only_use_names_defined_before() -> None:
    assert (NOTEBOOK["nbformat"], NOTEBOOK["nbformat_minor"]) == (4, 5)
    ids = [cell["id"] for cell in NOTEBOOK["cells"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    for cell in NOTEBOOK["cells"]:
        required = {"cell_type", "id", "metadata", "source"}
        assert set(cell) == (required | {"execution_count", "outputs"} if cell["cell_type"] == "code" else required)

    known = set(dir(builtins))
    for cell_id, source in CODE_CELLS.items():
        tree = ast.parse(source, filename=cell_id)
        used: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                known.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                known |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
            elif isinstance(node, ast.arg):
                known.add(node.arg)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                known.add(node.name)
            elif isinstance(node, ast.Name):
                (used if isinstance(node.ctx, ast.Load) else known).add(node.id)
        assert not used - known, f"cell {cell_id!r} uses names no earlier cell defines"


# ---------------------------------------------------------------- LoRA discovery
class _StubModel:
    """named_modules() of a Qwen3.5 / Holo-3.1 checkpoint, names as in modeling_qwen3_5.py."""

    LINEAR_ATTENTION = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
    FULL_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __init__(self, layer_attention: list[tuple[str, tuple[str, ...]]], vision_depth: int = 12) -> None:
        self.linear_names = ["lm_head"]
        for i, (attention_module, projections) in enumerate(layer_attention):
            layer = f"model.language_model.layers.{i}"
            self.linear_names += [f"{layer}.{attention_module}.{p}" for p in projections]
            self.linear_names += [f"{layer}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
        for i in range(vision_depth):
            self.linear_names += [f"model.visual.blocks.{i}.{p}" for p in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")]
        self.linear_names += ["model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2"]

    def named_modules(self):
        yield "", self
        yield "model.visual.patch_embed.proj", SimpleNamespace(in_channels=3, out_channels=768)
        yield "model.language_model.layers.0.linear_attn.conv1d", SimpleNamespace(in_channels=8, out_channels=8)
        for name in self.linear_names:
            yield name, SimpleNamespace(in_features=8, out_features=8)


HOLO_LAYERS = ([("linear_attn", _StubModel.LINEAR_ATTENTION)] * 3 + [("self_attn", _StubModel.FULL_ATTENTION)]) * 6


def test_lora_discovery_covers_every_hybrid_layer_and_only_the_last_vision_blocks(nb, capsys) -> None:
    targets = nb.discover_hybrid_lora_targets(_StubModel(HOLO_LAYERS), unfreeze_vision_blocks=3)

    # Holo-3.1: 18 linear-attention layers x 5, 6 full-attention layers x 4, 24 MLPs x 3
    assert len(targets.text_modules) == 18 * 5 + 6 * 4 + 24 * 3
    assert "model.language_model.layers.0.linear_attn.in_proj_qkv" in targets.target_modules
    assert "model.language_model.layers.0.linear_attn.out_proj" in targets.target_modules
    assert "model.language_model.layers.3.self_attn.q_proj" in targets.target_modules
    trained_blocks = {int(m.group(1)) for n in targets.vision_modules if (m := re.search(r"blocks\.(\d+)", n))}
    assert trained_blocks == {9, 10, 11}
    assert sum("merger" in n for n in targets.vision_modules) == 2
    assert not {"lm_head", "model.visual.patch_embed.proj"} & set(targets.target_modules)
    assert re.search(r"linear_attention\.in_proj_qkv\s+x18", capsys.readouterr().out)

    assert nb.discover_hybrid_lora_targets(_StubModel(HOLO_LAYERS), unfreeze_vision_blocks=0).vision_modules == ()


def test_lora_discovery_refuses_a_model_with_an_uncovered_layer(nb) -> None:
    unknown_attention = HOLO_LAYERS[:5] + [("mixer", ("renamed_projection",))]
    with pytest.raises(RuntimeError, match=r"5: \['attention'\]"):
        nb.discover_hybrid_lora_targets(_StubModel(unknown_attention))


# ------------------------------------------------------------------ native crops
@pytest.mark.parametrize("size", [(1366, 768), (1920, 1200), (3840, 2160)])
def test_native_crop_shows_the_target_and_roundtrips_within_one_pixel(nb, size) -> None:
    width, height = size
    offsets = []
    for seed in range(60):
        rng = random.Random(seed)
        x, y = rng.randint(0, width - 18), rng.randint(0, height - 18)
        if seed < 4:  # frame corners
            x, y = (0, width - 18)[seed % 2], (0, height - 18)[seed // 2]
        image = Image.new("RGB", size, (250, 250, 250))
        ImageDraw.Draw(image).rectangle((x, y, x + 17, y + 17), fill=(200, 0, 0))

        crop = nb.build_native_crop_pair(image, (x, y, x + 18, y + 18), rng).crop

        left, top, crop_w, crop_h = crop.origin
        assert crop.image.size == (crop_w, crop_h) and min(crop_w, crop_h) >= 320
        assert crop_w == pytest.approx(width * max(0.40, 320 / height), abs=1)
        assert 0 <= left <= width - crop_w and 0 <= top <= height - crop_h
        # The answer points at the control's pixels in the crop ...
        in_crop = (int(crop.target["x"] * crop_w / 1000), int(crop.target["y"] * crop_h / 1000))
        assert crop.image.getpixel(in_crop) == (200, 0, 0)
        # ... and maps back to its center on the full frame.
        full_x, full_y = crop.to_native_px(crop.target["x"], crop.target["y"])
        assert abs(full_x - (x + 9)) <= 1.0 and abs(full_y - (y + 9)) <= 1.0
        offsets.append(crop.target["x"])
    assert max(offsets) - min(offsets) > 400, "the target must not always sit in the crop's center"


def test_native_crop_keeps_the_caption_or_is_not_built(nb) -> None:
    """A switch without its caption is one of many identical switches: the sample would teach guessing."""
    image = Image.new("RGB", (1920, 1080))
    switch, row = (1200, 500, 1240, 520), (800, 500, 1240, 520)
    for seed in range(40):
        left, _, crop_w, _ = nb.build_native_crop_pair(image, switch, random.Random(seed), context=row).crop.origin
        assert left <= 800 and left + crop_w >= 1240
    too_wide = nb.build_native_crop_pair(image, switch, random.Random(0), context=(100, 500, 1240, 520))
    assert too_wide.crop is None and too_wide.full.bbox == [625, 463, 646, 481]
    assert not nb.answerable_in_crop("Located at the top-right corner of the window")
    assert nb.answerable_in_crop('Click "Bluetooth" in Settings')


def test_training_input_matches_what_the_runtime_sends(nb) -> None:
    for width, height in ((1280, 800), (1366, 768), (640, 400), (2560, 1440)):
        assert nb.native_crop_size(width, height) == _zoom_crop_box(width, height, 300, 200, "color swatch")[2:]
    prompt = _top_level("dataset", "POINT_SCHEMA", "NOT_FOUND_SCHEMA", "build_native_grounding_prompt")
    assert prompt["build_native_grounding_prompt"]("Rückgängig") == _build_direct_ground_prompt("Rückgängig")


# --------------------------------------------------------------------- data rules
def test_only_real_boxes_are_accepted(nb) -> None:
    def conversation(coordinate):
        return json.dumps([
            {"role": "user", "content": [{"type": "text", "text": "Locate the element: Save"}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": {"coordinate": coordinate}}}]},
        ])

    assert nb.extract_scalecua_boxes(conversation([100, 200, 180, 240])) == {(100, 200, 180, 240): ["Save"]}
    assert nb.extract_scalecua_boxes(conversation([140, 220])) == {}
    # agentnet-clicks: every "box" is the click +-12 px
    assert nb.parse_real_box([23, 542, 47, 566], 1932, 1092, click_point=[35, 554]) is None
    assert nb.parse_real_box([23, 542, 47, 566], 1932, 1092, click_point=[30, 550]) == (23, 542, 47, 566)
    assert nb.parse_real_box([1000, 900, 2400, 1000], 1366, 768) is None  # another coordinate space


def test_split_never_shares_a_screenshot_and_stays_stable_when_data_grows(nb) -> None:
    def records(n_screens: int) -> list[dict]:
        return [
            {"id": f"{s}:{view}", "screenshot_sha256": f"sha{s}", "split_group": f"app{s // 10}" if s < 200 else None}
            for s in range(n_screens)
            for view in ("full", "native_crop", "negative")
        ]

    train, val = nb.split_by_screenshot_hash(records(1000), 0.12, seed=42)
    train_shots, val_shots = ({r["screenshot_sha256"] for r in part} for part in (train, val))
    assert not train_shots & val_shots
    assert len(train) + len(val) == 3000 and 0.08 < len(val) / 3000 < 0.16
    train_apps, val_apps = ({r["split_group"] for r in part} - {None} for part in (train, val))
    assert val_apps and not train_apps & val_apps
    # A rebuilt dataset with more screenshots must not move a trained one into validation.
    _, bigger_val = nb.split_by_screenshot_hash(records(1500), 0.12, seed=42)
    assert val_shots == {r["screenshot_sha256"] for r in bigger_val} & (train_shots | val_shots)


def test_small_target_scenes_have_exact_boxes_hard_twins_and_umlauts(nb, scenes) -> None:
    for scene in scenes:
        for element in scene.elements:
            x1, y1, x2, y2 = element.box
            assert 0 <= x1 < x2 <= scene.image.width and 0 <= y1 < y2 <= scene.image.height
            if scene.kind in nb.SMALL_KINDS:
                assert min(x2 - x1, y2 - y1) <= 24
            assert not any(nb.boxes_overlap(element.box, n) for n in element.hard_neighbors)

    rgb = {f"{s.de_adjective} Farbfeld": s.rgb for s in nb.SWATCHES} | {f"{s.en} color swatch": s.rgb for s in nb.SWATCHES}
    twins = 0
    for scene in (s for s in scenes if s.kind == "swatch"):
        box_of = {e.phrase.label: e.box for e in scene.elements}
        for e in scene.elements:
            assert scene.image.getpixel((e.box[0] + 9, e.box[1] + 9)) == rgb[e.phrase.label]
            if e.phrase.label in ("Bright red color swatch", "Hellrotes Farbfeld"):
                dark = box_of.get("Dark red color swatch") or box_of.get("Dunkelrotes Farbfeld")
                twins += dark is not None
                assert dark is None or dark in e.hard_neighbors
    assert twins, "no palette with bright and dark red was generated"

    german = " ".join(i for s in scenes if s.lang == "de" for e in s.elements for i in e.phrase.instructions)
    assert all(char in german for char in "äöüß")
    assert any(i.startswith("Schalte ") and i.endswith(" ein") for s in scenes for e in s.elements for i in e.phrase.instructions)


def test_builtin_font_without_umlauts_is_rejected(nb) -> None:
    """Pillow's default font draws ä/ö/ü/ß as boxes; captions rendered with it are garbage."""
    assert not nb.font_has_umlauts(ImageFont.load_default(size=20))


def test_negatives_are_absent_in_both_languages_and_records_are_consistent(nb, scenes, tmp_path) -> None:
    records = []
    for scene in scenes:
        scene_records = nb.scene_to_records(scene, tmp_path, random.Random(scene.scene_id), negative_share=0.3)
        for element in scene.elements:  # whatever is on screen can never become a negative
            for name in (element.phrase.label, *element.phrase.aliases):
                assert nb.label_collides(name, scene.visible_labels)
        for record in filter(nb.is_negative, scene_records):
            phrase = next(p for p in scene.absent_pool if p.label == record["label"])
            for name in (phrase.label, *phrase.aliases):
                # The benchmark's own check is the judge; "x" or "1" count only as an exact match.
                captions = [v for v in scene.visible_labels if len(v) > 2 or v.casefold() == name.casefold()]
                assert not benchmark.label_present_in_annotations(name, captions)
        records += scene_records

    negatives = [r for r in records if nb.is_negative(r)]
    assert 0.2 < len(negatives) / len(records) < 0.4
    assert {r["view"] for r in negatives} == {"full", "native_crop"}, "a crop alone must not reveal that the target exists"
    limited = nb.limit_negatives(records, max_ratio=0.20)
    assert 0.18 < sum(map(nb.is_negative, limited)) / len(limited) <= 0.20

    # A German request is not absent while its English caption is on screen.
    assert nb.label_collides("Speichern", ["Speichern unter"]) and nb.label_collides("GRÖSSE", ["Größe ändern"])
    assert not nb.label_collides("Dunkelgrün", ["Hellgrün", "x"])

    image = Image.open(tmp_path / records[0]["image"])
    assert image.format == "JPEG" and max(image.size) <= 1600
    assert JpegImagePlugin.get_sampling(image) == 2  # 4:2:0 like the runtime


# ------------------------------------------------------------------------- reward
def _click(x: float, y: float) -> str:
    return json.dumps({"x": x, "y": y})


def test_reward_ranks_answers(nb) -> None:
    target, box, dark_red = {"x": 500, "y": 500}, [490, 490, 510, 510], [512, 490, 532, 510]

    def reward(answer: str) -> float:
        return nb.compute_gui_g2_reward(answer, target, box, [dark_red])

    center, edge, near_miss, far_miss = reward(_click(500, 500)), reward(_click(491, 509)), reward(_click(488, 500)), reward(_click(20, 950))
    assert center == pytest.approx(1.5)
    assert 1.0 < edge < center
    assert -0.8 <= far_miss < near_miss <= -0.1
    assert reward(_click(515, 500)) == -1.0, "a click on the hard neighbor is worse than any plain miss"
    assert reward('{"not_found": true}') == -0.5
    assert reward("I cannot tell") == reward('{"not_found": false}') == reward('{"x": 5000, "y": 1}') == -1.0

    absent = {"not_found": True}
    assert nb.compute_gui_g2_reward('{"not_found": true}', absent) == 1.0
    assert nb.compute_gui_g2_reward(_click(500, 500), absent) == -1.0


def test_reward_does_not_favor_large_boxes(nb) -> None:
    for fx, fy in ((0.5, 0.5), (0.1, 0.8), (1.5, 0.5), (0.5, -3.0)):  # position relative to the box
        rewards = []
        for w, h in ((10, 10), (100, 40), (400, 200)):
            box = [300, 300, 300 + w, 300 + h]
            # Far-miss coordinates can leave 0..1000 for the largest box only.
            x, y = 300 + fx * w, 300 + fy * h
            if 0 <= x <= 1000 and 0 <= y <= 1000:
                rewards.append(nb.compute_gui_g2_reward(_click(x, y), {"x": 0, "y": 0}, box))
        assert len(rewards) >= 2 and rewards == pytest.approx([rewards[0]] * len(rewards))


def test_kl_penalty_pulls_the_policy_towards_the_sft_reference() -> None:
    """v2's sampled shortcut had no gradient from the reference model at all."""
    torch = pytest.importorskip("torch")
    grpo = _run_cells("grounder_v3_grpo_math", ["grpo-math"])
    reference = torch.tensor([[2.0, 0.0, -1.0]])
    policy = torch.zeros((1, 3), requires_grad=True)
    before = grpo.exact_token_kl(policy, reference)
    before.backward()
    after = grpo.exact_token_kl(policy.detach() - policy.grad, reference)
    assert float(grpo.exact_token_kl(reference, reference)) == pytest.approx(0.0, abs=1e-6)
    assert 0 < float(after) < float(before.detach())
    assert grpo.trim_after_eos([5, 6, 9, 0, 0], {9}) == [5, 6, 9]


# ---------------------------------------------------------------------- eval gate
def test_gate_metrics_match_the_gguf_benchmark(nb) -> None:
    for hits, total in ((0, 40), (22, 240), (80, 150), (120, 120), (0, 0)):
        assert nb.wilson_ci(hits, total) == pytest.approx(benchmark.wilson_ci(hits, total))
    for w, h in ((18, 18), (46, 24), (28, 28), (64, 30), (65, 30), (300, 24)):
        assert nb.bucket_box_size(w, h) == benchmark.bucket_box_size([0, 0, w, h])


def test_eval_set_has_one_case_per_screenshot_and_fills_up_short_pools(nb) -> None:
    def shot(name: str) -> list[dict]:
        positive = [{"id": f"{name}p{i}", "bucket": b, "target": {"x": 1, "y": 1}, "screenshot_sha256": name} for i, b in enumerate(("small", "large"))]
        return positive + [{"id": f"{name}n", "bucket": "absent", "target": {"not_found": True}, "screenshot_sha256": name}]

    pool = [r for i in range(145) for r in shot(f"val{i}")]  # 5 screenshots short, like seed 42 of the real mix
    with pytest.raises(ValueError, match="145/150"):
        nb.pick_eval_records(pool, 100, 150)
    picked = nb.pick_eval_records(pool, 100, 150, render_more=lambda i: shot(f"extra{i}a") + shot(f"extra{i}b"))
    negatives = [r for r in picked if nb.is_negative(r)]
    positives = [r for r in picked if not nb.is_negative(r)]
    assert (len(positives), len(negatives)) == (100, 150)
    assert len({r["screenshot_sha256"] for r in positives}) == 100 and len({r["screenshot_sha256"] for r in negatives}) == 150


def test_gate_blocks_models_that_guess_or_refuse_too_much(nb) -> None:
    def metrics(small: float, large: float, refuses_absent: float, refuses_present: float) -> dict:
        def cases(n: int, rate: float, **fields) -> list[dict]:
            defaults = {"is_negative": False, "refused": False, "parsed": True, "view": "full", "lang": "de", "kind": "k"}
            return [{**defaults, **fields, "hit": i < n * rate} for i in range(n)]

        present = cases(200, small, bucket="small") + cases(100, large, bucket="medium") + cases(100, large, bucket="large")
        for case in present[-round(400 * refuses_present):] if refuses_present else []:
            case["refused"] = True
        return nb.summarize_eval_cases(present + cases(150, refuses_absent, bucket="absent", is_negative=True))

    base = metrics(0.10, 0.90, 0.50, 0.0)
    assert nb.judge_eval_gate(base, metrics(0.60, 0.90, 0.90, 0.02)) == []
    for candidate, reason in (
        (metrics(0.12, 0.90, 0.90, 0.02), "small targets"),
        (metrics(0.60, 0.70, 0.90, 0.02), "large targets lost"),
        (metrics(0.60, 0.90, 0.53, 0.02), "absent refusal"),
        (metrics(0.60, 0.90, 0.90, 0.10), "false refusal"),
    ):
        assert any(reason in failure for failure in nb.judge_eval_gate(base, candidate)), reason


# -------------------------------------------------------------------- crash safety
def test_resume_ignores_checkpoints_that_were_cut_off_mid_write(nb, tmp_path) -> None:
    def grpo_step(step: int, complete: bool) -> None:
        folder = tmp_path / "grpo" / f"step-{step:06d}"
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(b"weights")
        if complete:
            nb.mark_complete(folder, step=step)

    assert nb.inspect_resume_state(tmp_path)["grpo_done_steps"] == 0
    for step in (950, 975, 1000):
        grpo_step(step, complete=step < 1000)
    for step, finished in ((50, True), (100, True), (150, False)):
        folder = tmp_path / "sft" / f"checkpoint-{step}"
        folder.mkdir(parents=True)
        if finished:
            (folder / "trainer_state.json").write_text("{}", encoding="utf-8")
    final = tmp_path / "sft_final_adapter"
    final.mkdir()
    (final / "adapter_model.safetensors").write_bytes(b"half a file")

    state = nb.inspect_resume_state(tmp_path)
    assert state["grpo_done_steps"] == 975 and Path(state["latest_grpo_ckpt"]).name == "step-000975"
    assert Path(state["latest_sft_ckpt"]).name == "checkpoint-100"
    assert not state["sft_final_ready"] and not state["grpo_final_ready"]

    nb.prune_checkpoints(tmp_path / "sft", "checkpoint-", keep=2)
    assert sorted(p.name for p in (tmp_path / "sft").iterdir()) == ["checkpoint-100", "checkpoint-150"]


def _stage_runner(nb, cell_id: str, stage: str, ckpt_dir: Path, **stubs):
    """Return `run(fingerprint)`: a training cell without its model setup, so save_adapter,
    the stage function (unless stubbed) and the resume code after it."""
    body = ast.parse(CODE_CELLS[cell_id]).body
    names = [getattr(node, "name", None) for node in body]
    stage_index = names.index(stage)
    kept = [node for node, name in zip(body, names) if name == "save_adapter" or (name == stage and stage not in stubs)]
    code = compile(ast.Module(kept + body[stage_index + 1:], []), f"<{cell_id}>", "exec")

    def run(fingerprint: str) -> None:
        exec(code, {
            **vars(nb), "CKPT_DIR": ckpt_dir, "SFT_DIR": ckpt_dir / "sft", "SFT_FINAL_DIR": ckpt_dir / "sft_final_adapter",
            "GRPO_FINAL_DIR": ckpt_dir / "grpo_final_adapter", "DATA_FINGERPRINT": fingerprint, "free_gpu_memory": lambda label: None, **stubs,
        })

    return run


def test_sft_resumes_after_a_disconnect_but_never_on_other_data(nb, tmp_path, capsys) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    trainings: list[str | None] = []

    class DisconnectingTrainer:
        """The first two trainings stop after checkpoint 50, every later one finishes."""

        def __init__(self, *, args, **_kwargs):
            self.output_dir = Path(args.output_dir)

        def train(self, resume_from_checkpoint):
            trainings.append(resume_from_checkpoint and Path(resume_from_checkpoint).name)
            checkpoint = self.output_dir / "checkpoint-50"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            if len(trainings) <= 2:
                raise ConnectionError("Colab disconnected")
            return SimpleNamespace(global_step=100, training_loss=0.1)

    model = MagicMock()
    model.save_pretrained = lambda folder: (Path(folder) / "adapter_model.safetensors").write_bytes(b"weights")
    settings = ("NUM_EPOCHS", "SFT_SAVE_STEPS", "SFT_LR", "VISION_LR", "UNFREEZE_VISION_BLOCKS", "SEED")
    run_sft_cell = _stage_runner(
        nb, "sft", "run_sft", ckpt_dir, **_top_level("config", *settings), BASE_MODEL="base", END_OF_TURN="", train_records=[],
        torch=MagicMock(**{"cuda.get_device_properties.return_value.total_memory": 40e9}), load_vlm=lambda ref: model,
        discover_hybrid_lora_targets=lambda *_args, **_kwargs: SimpleNamespace(target_modules=()), LoraConfig=MagicMock(),
        get_peft_model=lambda *_args: model, LazyGrounderDataset=lambda records: [{"completion": "answer"}] * 2,
        collate_completion_only=MagicMock(), tokenizer=MagicMock(**{"decode.return_value": "answer"}), build_param_groups=MagicMock(),
        TrainingArguments=lambda **kwargs: SimpleNamespace(**kwargs), Trainer=DisconnectingTrainer, PruneDriveCheckpoints=MagicMock(),
    )
    marker = ckpt_dir / "sft_final_adapter" / nb.COMPLETE_MARKER

    with pytest.raises(ConnectionError):
        run_sft_cell("data-old")
    with pytest.raises(ConnectionError):
        run_sft_cell("data-a")
    assert trainings == [None, None], "a half-finished stage never continues on other data"
    assert "WARNING" in capsys.readouterr().out
    run_sft_cell("data-a")
    assert trainings[2:] == ["checkpoint-50"], "the same data continues where the disconnect happened"
    assert json.loads(marker.read_text(encoding="utf-8")) == {"data_fingerprint": "data-a", "step": 100}
    run_sft_cell("data-a")
    assert len(trainings) == 3, "a finished stage on the same data is skipped"
    assert "WARNING" not in capsys.readouterr().out

    run_sft_cell("data-b")
    assert trainings[3:] == [None], "a finished stage on other data is trained again from scratch"
    assert "WARNING" in capsys.readouterr().out
    assert json.loads(marker.read_text(encoding="utf-8"))["data_fingerprint"] == "data-b"
    kept = tmp_path / "checkpoints-other-data-2" / "sft_final_adapter" / nb.COMPLETE_MARKER
    assert json.loads(kept.read_text(encoding="utf-8"))["data_fingerprint"] == "data-a", "the old run is kept"

    nb.mark_complete(ckpt_dir / "sft_final_adapter", step=100)  # written by an older notebook
    run_sft_cell("data-b")
    assert trainings[4:] == [None] and (tmp_path / "checkpoints-other-data-3").is_dir()


def test_grpo_is_skipped_only_when_it_was_trained_on_the_current_data(nb, tmp_path) -> None:
    trained: list[str] = []
    run_grpo_cell = _stage_runner(nb, "grpo", "run_grpo", tmp_path / "checkpoints", run_grpo=lambda: trained.append("grpo"))
    for name in ("sft_final_adapter", "grpo_final_adapter"):
        folder = tmp_path / "checkpoints" / name
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(b"weights")
        nb.mark_complete(folder, data_fingerprint="data-a")

    run_grpo_cell("data-a")
    assert trained == []
    with pytest.raises(RuntimeError, match="Run the SFT cell again"):
        run_grpo_cell("data-b")
    assert trained == [], "GRPO must not start on an SFT adapter of other data"


def test_data_fingerprint_changes_with_settings_split_and_records(nb) -> None:
    records = [
        {"id": f"r{i}", "screenshot_sha256": f"sha{i}", "instruction": "Öffnen", "bbox": [1, 2, 3, 4], "target": {"x": 5, "y": 6}}
        for i in range(4)
    ]
    settings = {"total_samples": 4, "val_ratio": 0.25, "negative_ratio": 0.18}
    fingerprint = nb.compute_data_fingerprint(records[:3], records[3:], **settings)
    reread = [dict(reversed(json.loads(json.dumps(record)).items())) for record in records[:3]]
    assert fingerprint == nb.compute_data_fingerprint(reread, records[3:], **settings), "key order is no data change"

    other_image = [{**records[0], "screenshot_sha256": "changed"}, *records[1:3]]
    other_id = [{**records[0], "id": "changed"}, *records[1:3]]
    changed = [
        nb.compute_data_fingerprint(records[:3], records[3:], **{**settings, "val_ratio": 0.12}),
        nb.compute_data_fingerprint(records[:2], records[2:], **settings),
        nb.compute_data_fingerprint(other_image, records[3:], **settings),
        nb.compute_data_fingerprint(other_id, records[3:], **settings),
    ]
    for fix in ({"bbox": [1, 2, 3, 5]}, {"instruction": "Schließen"}, {"target": {"x": 5, "y": 7}}):
        changed.append(nb.compute_data_fingerprint([{**records[0], **fix}, *records[1:3]], records[3:], **settings))
        changed.append(nb.compute_data_fingerprint(records[:3], [{**records[3], **fix}], **settings))
    assert len({fingerprint, *changed}) == 1 + len(changed)


def test_dataset_cell_ties_the_fingerprint_to_every_data_setting_and_eval_label(nb) -> None:
    given = {
        "DATA_VERSION": 1, "TOTAL_SAMPLES": 100, "SOURCE_SHARES": {"public": 0.4, "uia": 0.6}, "NEGATIVE_RATIO": 0.18,
        "SEED": 42, "VAL_RATIO": 0.12, "HARVEST_ZIPS": (), "GATE_POSITIVES": 4, "GATE_NEGATIVES": 2, "TUNE_POSITIVES": 3,
        "TUNE_NEGATIVES": 1, "train_records": [{"id": "t"}], "val_records": [{"id": "v"}],
        "screenspot_records": [{"id": "s", "bbox": [1, 2, 3, 4]}], "compute_data_fingerprint": nb.compute_data_fingerprint,
    }

    def fingerprint(**changes) -> str:
        return _top_level("dataset", "DATA_CONFIG", "DATA_FINGERPRINT", **{**given, **changes})["DATA_FINGERPRINT"]

    changes = [
        {"DATA_VERSION": 2}, {"SEED": 43}, {"SOURCE_SHARES": {"public": 0.5, "uia": 0.5}}, {"VAL_RATIO": 0.2},
        {"GATE_NEGATIVES": 3}, {"screenspot_records": [{"id": "s", "bbox": [1, 2, 3, 9]}]},
    ]
    assert len({fingerprint(), *(fingerprint(**change) for change in changes)}) == 1 + len(changes)


def test_training_keeps_the_colab_safe_settings(monkeypatch) -> None:
    for name in [n for n in os.environ if n.startswith("FREEFALL_")]:
        monkeypatch.delenv(name)
    steps = _top_level("config", "SFT_SAVE_STEPS", "GRPO_SAVE_EVERY", "GRPO_STEPS", "GRPO_ROLLOUTS")
    assert steps == {"SFT_SAVE_STEPS": 50, "GRPO_SAVE_EVERY": 25, "GRPO_STEPS": 1000, "GRPO_ROLLOUTS": 8}
    gate = _top_level("config", "GATE_POSITIVES", "GATE_NEGATIVES")
    assert gate["GATE_POSITIVES"] >= 400 and gate["GATE_NEGATIVES"] >= 150

    def keywords(callee: str) -> dict[str, str]:
        (call,) = [n for n in ast.walk(ast.parse(CODE_CELLS["sft"])) if isinstance(n, ast.Call) and ast.unparse(n.func) == callee]
        return {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg}

    training_args = keywords("TrainingArguments")
    assert training_args["dataloader_num_workers"] == "0"  # worker processes hang or run out of shared memory on Colab
    assert training_args["per_device_train_batch_size"] == "1"
    assert training_args["gradient_accumulation_steps"] == "16"
    assert training_args["output_dir"] == "str(SFT_DIR)" and training_args["save_steps"] == "SFT_SAVE_STEPS"
    assert keywords("trainer.train") == {"resume_from_checkpoint": "resume_ckpt"}


def test_completion_only_sft_loss_slices_logits_to_completion_and_matches_full_ce(nb) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(0)
    seq_len, vocab = 2000, 64
    full_logits = torch.randn(1, seq_len, vocab, dtype=torch.bfloat16)
    labels = torch.full((1, seq_len), -100, dtype=torch.long)
    first_label = seq_len - 14
    labels[0, first_label:] = torch.randint(0, vocab, (14,))

    seen_calls: list[dict] = []

    class _FakeVLM:
        def __call__(self, **kwargs):
            seen_calls.append(kwargs)
            assert "labels" not in kwargs, "must not trigger full-sequence fp32 lm_head loss"
            keep = kwargs["logits_to_keep"]
            return SimpleNamespace(logits=full_logits[:, -keep:, :])

    inputs = {
        "input_ids": torch.zeros(1, seq_len, dtype=torch.long),
        "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        "labels": labels,
    }
    loss_mean, _ = nb.completion_only_sft_loss(_FakeVLM(), inputs)
    assert seen_calls[-1]["logits_to_keep"] == 15  # 14 completion tokens + 1 shift token
    assert seen_calls[-1]["use_cache"] is False

    expected_mean = F.cross_entropy(
        full_logits[:, :-1, :].float().reshape(-1, vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(loss_mean, expected_mean, atol=1e-5)

    loss_scaled, _ = nb.completion_only_sft_loss(_FakeVLM(), inputs, num_items_in_batch=28)
    assert torch.allclose(loss_scaled, expected_mean * (14 / 28), atol=1e-5)


def test_wise_ft_blends_towards_the_base_and_never_reuses_another_runs_models(nb, tmp_path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    class TinyModel(torch.nn.Linear):
        def merge_and_unload(self):
            return self

        def save_pretrained(self, folder) -> None:
            folder.mkdir(parents=True)
            torch.save(self.weight.detach().float(), folder / "weight.pt")

    def load_vlm(_ref, *, device_map, dtype):
        model = TinyModel(1, 1, bias=False).to(dtype)
        torch.nn.init.constant_(model.weight, 1.0)
        return model

    def load_adapter(model, adapter_dir: str):
        delta = safetensors_torch.load_file(Path(adapter_dir) / "adapter_model.safetensors")["layer.lora_A.weight"]
        model.weight.data += delta
        return model

    def run_cell(run: str, sft_delta: float, grpo_delta: float) -> dict[str, float]:
        """The cell as a second FREEFALL_RUN_TAG in the same runtime sees it: new adapters, same WORK_DIR."""
        adapters = {"SFT_FINAL_DIR": sft_delta, "GRPO_FINAL_DIR": grpo_delta}
        for name, delta in adapters.items():
            folder = tmp_path / run / name
            folder.mkdir(parents=True)
            safetensors_torch.save_file({"layer.lora_A.weight": torch.tensor([[delta]])}, folder / "adapter_model.safetensors")
        cell_globals = {
            **vars(nb), "torch": torch, "load_vlm": load_vlm, "BASE_MODEL": "base", "WISE_ALPHAS": (1.0, 0.5),
            "PeftModel": SimpleNamespace(from_pretrained=load_adapter), "processor": SimpleNamespace(save_pretrained=lambda folder: None),
            "WORK_DIR": tmp_path / "work", "free_gpu_memory": lambda label: None, **{name: tmp_path / run / name for name in adapters},
        }
        exec(compile(CODE_CELLS["wise-ft"], "<wise-ft>", "exec"), cell_globals)
        return {name: float(torch.load(folder / "weight.pt")) for name, folder in cell_globals["CANDIDATE_DIRS"].items()}

    assert run_cell("first", sft_delta=2.0, grpo_delta=4.0) == {"sft": 3.0, "grpo_a1.0": 5.0, "grpo_a0.5": 3.0}
    assert run_cell("second", sft_delta=-1.0, grpo_delta=8.0) == {"sft": 0.0, "grpo_a1.0": 9.0, "grpo_a0.5": 5.0}


@pytest.mark.parametrize("gate_passed", [True, False])
def test_all_gguf_files_are_on_drive_even_if_the_smoke_test_crashes(nb, tmp_path, gate_passed) -> None:
    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    drive.mkdir()

    def run_streamed(command: list[str]) -> None:
        tool = Path(command[1] if command[0] == sys.executable else command[0]).name
        if tool == "convert_hf_to_gguf.py":
            content = ("mmproj " if "--mmproj" in command else "text ") + command[command.index("--outtype") + 1]
            Path(command[command.index("--outfile") + 1]).write_text(content, encoding="utf-8")
        elif tool == "llama-quantize":
            source, output, quant = command[1:]
            Path(output).write_text(f"{Path(source).read_text(encoding='utf-8')} -> {quant}", encoding="utf-8")
        else:
            raise RuntimeError("llama-mtmd-cli crashed")

    cell_globals = {
        **vars(nb),
        **_top_level("config", "GGUF_QUANTS"),
        "sys": sys, "WORK_DIR": work, "DRIVE_OUT_DIR": drive, "DATA_DIR": work, "USE_NO_MTP": True,
        "winner": "wise-0.7", "CANDIDATE_DIRS": {"wise-0.7": work / "merged"}, "eval_summary": {"gate_passed": gate_passed},
        "gate_records": [{"target": {"x": 1, "y": 1}, "image": "a.jpg", "instruction": "Save", "bbox": [0, 0, 2, 2]}],
        "ensure_llama_cpp_built": lambda tools: work, "run_streamed": run_streamed, "build_native_grounding_prompt": str,
    }
    with pytest.raises(RuntimeError, match="llama-mtmd-cli crashed"):
        exec(compile(CODE_CELLS["export"], "<export>", "exec"), cell_globals)

    prefix = "" if gate_passed else "REJECTED-"  # a failed gate must be visible in the file name
    assert {p.name: p.read_text(encoding="utf-8") for p in drive.glob("*.gguf")} == {
        f"{prefix}grounder-v3-Q8_0-wise-0.7.gguf": "text f16 -> Q8_0",
        f"{prefix}grounder-v3-Q4_K_M-wise-0.7.gguf": "text f16 -> Q4_K_M",
        "mmproj-F16.gguf": "mmproj f16",
    }
