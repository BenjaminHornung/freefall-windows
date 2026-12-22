"""Offline CPU validation of colab/freefall_grounder_v4_clean.ipynb.

The tests run the notebook's own cells. Only the network, the parquet reader and the model are
faked. What v4 took over unchanged from v3 (geometry, LoRA discovery, reward, resume) is covered
by test_grounder_v3_notebook.py.
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "freefall_grounder_v4_clean.ipynb"
HARVESTER_PATH = REPO_ROOT / "scripts" / "harvest_gui_traces.py"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_gui_traces as harvester  # noqa: E402

NOTEBOOK = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
CODE_CELLS = {c["id"]: "".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"}
PURE_CELLS = [c["id"] for c in NOTEBOOK["cells"] if "pure" in c["metadata"].get("tags", [])]


def _top_level(cell_id: str, *names: str, **given) -> dict:
    """Evaluate only these top-level definitions of a cell that needs a GPU, Drive or the network."""
    def defines(node: ast.stmt) -> bool:
        if isinstance(node, (ast.Assign, ast.If)):
            return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in names for n in ast.walk(node))
        return getattr(node, "name", None) in names

    namespace: dict = {"os": os, **given}
    body = [node for node in ast.parse(CODE_CELLS[cell_id]).body if defines(node)]
    exec(compile(ast.Module(body, []), f"<{cell_id}>", "exec"), namespace)
    return {name: namespace[name] for name in names}


def _run(cell_id: str, namespace: dict) -> None:
    exec(compile(CODE_CELLS[cell_id], f"<{cell_id}>", "exec"), namespace)


@pytest.fixture(scope="module")
def nb() -> ModuleType:
    module = ModuleType("grounder_v4_pure")
    sys.modules[module.__name__] = module  # dataclasses look their module up here
    for cell_id in PURE_CELLS:
        if cell_id != "grpo-math":
            _run(cell_id, module.__dict__)
    try:
        module.ui_font_paths()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return module


# ------------------------------------------------------------ notebook structure
def test_notebook_is_valid_and_cells_only_use_names_defined_before() -> None:
    assert (NOTEBOOK["nbformat"], NOTEBOOK["nbformat_minor"]) == (4, 5)
    ids = [cell["id"] for cell in NOTEBOOK["cells"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)

    known = set(dir(builtins))
    for cell_id, source in CODE_CELLS.items():
        used: set[str] = set()
        for node in ast.walk(ast.parse(source, filename=cell_id)):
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


def test_nothing_calls_the_snapshot_endpoint_that_never_existed() -> None:
    for text in (NOTEBOOK_PATH.read_text(encoding="utf-8"), HARVESTER_PATH.read_text(encoding="utf-8")):
        assert "/snapshot" not in text


@pytest.mark.parametrize(
    ("size", "instruction"),
    [
        ((1920, 1080), "Fett"),
        ((1920, 1080), "icon"),
        ((1366, 768), "Fett"),
        ((1366, 768), "icon"),
        ((500, 400), "Fett"),
        ((500, 400), "icon"),
    ],
)
def test_native_crop_size_matches_runtime_grounder(nb, size: tuple[int, int], instruction: str) -> None:
    from freefall.point import grounder

    assert nb._SMALL_VISUAL_TARGET_RE.pattern == grounder._SMALL_VISUAL_TARGET_RE.pattern
    width, height = size
    _, _, crop_w, crop_h = grounder._zoom_crop_box(width, height, width // 2, height // 2, instruction)
    assert nb.native_crop_size(width, height, instruction=instruction) == (crop_w, crop_h)


# --------------------------------------------------------------------- data rules
def test_only_the_broken_scalecua_sources_are_excluded(nb, monkeypatch) -> None:
    def excluded(crop_human: str | None) -> tuple[str, ...]:
        monkeypatch.delenv("FREEFALL_USE_SCALECUA_CROP_HUMAN", raising=False)
        if crop_human is not None:
            monkeypatch.setenv("FREEFALL_USE_SCALECUA_CROP_HUMAN", crop_human)
        return _top_level("config", "EXCLUDE_SCALECUA_SUBSOURCES")["EXCLUDE_SCALECUA_SUBSOURCES"]

    def is_clean(source_id: str | None, resolution=(1920, 1080), names=excluded(None)) -> bool:
        return nb.scalecua_row_is_clean({"source_id": source_id, "resolution": list(resolution)}, (1920, 1080), names)

    # source_id values of the published dataset
    assert not is_clean("windows_cropping_internvl_grounding_20250407")
    assert not is_clean("windows_aug_internvl_grounding_20250623_2")
    assert is_clean("windows_crop_internvl_grounding_20250526_4"), "a good source whose name starts like windows_cropping"
    assert is_clean("windows_internvl_grounding_20250407") and is_clean("web_internvl_grounding_20250421")
    assert not is_clean("windows_crop_hover_internvl_grounding_20250523", resolution=(1664, 614)), "boxes of another image"
    assert not is_clean(None), "a row of unknown origin cannot be checked"

    human = "windows_crop_human_internvl_grounding_20250630"
    assert is_clean(human) and not is_clean(human, names=excluded("0"))
    assert {"windows_cropping", "windows_aug"} <= set(excluded("0"))


def test_long_descriptions_become_names_or_are_dropped(nb) -> None:
    long_tail = " It appears as part of the top ribbon interface, between two other controls of the same size and color."
    for text, expected in (
        ("A menu option item showing 'Circle Tangent to Line' text in a light gray color." + long_tail, ["Circle Tangent to Line"]),
        ("The Offset button is located in the main horizontal toolbar of AutoCAD 2019." + long_tail, ["Offset"]),
        ("Locate 'Pyramid' in the vertical menu.", ["Pyramid", "Locate 'Pyramid' in the vertical menu."]),
        # The quoted name belongs to the neighbor.
        ("Located at the bottom of the dialog, next to the button labeled 'Cancel'." + long_tail, []),
        ("Positioned below the item labeled 'Applications'.", ["Positioned below the item labeled 'Applications'."]),
        ("A button labeled 'Annotation' in Chinese characters ('注释')." + long_tail, []),
    ):
        assert nb.natural_instructions([text]) == expected


def test_a_short_name_does_not_reveal_whether_the_target_is_visible(nb, tmp_path) -> None:
    records = []
    for i in range(60):
        scene = nb.generate_scene("ribbon", "de", random.Random(i), f"ribbon{i}", "synthetic")
        records += nb.scene_to_records(scene, tmp_path, random.Random(i), negative_share=0.4)
    short = {flag: [r["instruction"] == r["label"] for r in records if nb.is_negative(r) is flag] for flag in (True, False)}
    for flags in short.values():
        assert 0.45 < sum(flags) / len(flags) < 0.80
    visible = {r["instruction"] for r in records if not nb.is_negative(r)}
    assert {"Fett", "Kursiv", "Zentriert"} <= visible


def test_neighbor_crops_show_the_neighbor_but_not_the_target(nb) -> None:
    rgb = {f"{s.de_adjective} Farbfeld": s.rgb for s in nb.SWATCHES}
    found = 0
    for seed in range(40):
        scene = nb.generate_scene("swatch", "de", random.Random(seed), f"s{seed}", "synthetic")
        result = nb.neighbor_crop_negative(scene, random.Random(seed))
        if result is None or len(set(rgb[result[1].phrase.label])) == 1:
            continue  # text edges and panels are gray too, so a missing gray swatch cannot be seen in the pixels
        crop, element = result
        colors = {color for _, color in crop.getcolors(maxcolors=1 << 24)}
        found += 1
        assert rgb[element.phrase.label] not in colors
        assert colors & {rgb[e.phrase.label] for e in scene.elements}
    assert found >= 25

    scene.labels_complete = False  # a control may be missing from the list, so nothing is provably absent
    assert nb.neighbor_crop_negative(scene, random.Random(0)) is None and nb.verified_absent_phrases(scene) == []


def test_split_keeps_windows_together_and_never_holds_out_the_main_app(nb) -> None:
    assert nb.window_group("WINWORD.EXE", "Bericht.docx - Word") == nb.window_group("winword.exe", "Dokument1 - Word")
    assert nb.window_group("WINWORD.EXE", "Speichern unter") != nb.window_group("WINWORD.EXE", "Dokument1 - Word")

    records = [
        {"id": f"{g}:{i}", "source": "own_traces", "kind": "k", "screenshot_sha256": f"{g}:{i // 2}", "split_group": f"window{g}"}
        for g, size in enumerate([400, *[25] * 24])
        for i in range(size)
    ]
    for seed in range(20):
        train, val = nb.split_by_screenshot_hash(records, 0.3, seed)
        groups = [{r["split_group"] for r in part} for part in (train, val)]
        assert not groups[0] & groups[1] and len(train) + len(val) == len(records)
        assert "window0" in groups[0], "with 40 % of the source it must stay in training"
        assert val


def test_eval_screens_are_removed_from_training_even_across_groups(nb) -> None:
    def record(name: str, dhash: int, *, group: str | None = None, source="scalecua", text="Save") -> dict:
        return {"id": name, "source": source, "kind": "desktop", "instruction": text, "split_group": group or name,
                "screenshot_sha256": f"sha-{name}", "screenshot_dhash": f"{dhash:016x}"}

    sentence = "The third icon from the left in the main toolbar"
    evaluation = [record("eval", 0xFF00FF00, group="shard1", text=sentence), record("drawn", 0x1234567890, source="synthetic")]
    train = [
        record("same_shard", 0x0F0F << 40, group="shard1"),
        record("almost_same_pixels", 0xFF00FF01),
        record("other_cutout", 0xABCDEF << 30, text=sentence.upper()),
        record("unrelated", 0x5A5A5A << 36),
        record("other_drawing", 0x1234567890, source="synthetic", text="Fett"),  # flat drawings look alike
    ]
    assert [r["id"] for r in nb.drop_eval_leaks(train, evaluation)] == ["unrelated", "other_drawing"]


def test_missing_own_traces_scale_the_other_sources_to_the_full_mix(nb) -> None:
    shares = _top_level("config", "SOURCE_SHARES")["SOURCE_SHARES"]
    assert shares == {"own_traces": 0.40, "groundcua": 0.25, "scalecua": 0.20, "synthetic": 0.15}
    for own, expected in (
        (50_000, {"own_traces": 12_000, "groundcua": 7_500, "scalecua": 6_000, "synthetic": 4_500}),
        (0, {"own_traces": 0, "groundcua": 12_500, "scalecua": 10_000, "synthetic": 7_500}),
        (6_000, {"own_traces": 6_000, "groundcua": 10_000, "scalecua": 8_000, "synthetic": 6_000}),
    ):
        assert nb.plan_source_quotas(30_000, shares, own) == expected


# ------------------------------------------------------------------ the whole dataset cell
def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


class _FakeHub:
    """Serves tiny versions of ScaleCUA, GroundCUA and ScreenSpot-v2 in their real layout."""

    SOURCES = ("windows_cropping_internvl_grounding_20250407", "windows_crop_internvl_grounding_20250526_4", "windows_aug_internvl_grounding_20250630_2")

    def __init__(self, nb: ModuleType) -> None:
        self.nb = nb

    def scene(self, seed: str):
        return self.nb.generate_scene("button", "en", random.Random(seed), seed, "synthetic")

    def http_get(self, url: str, **_kwargs) -> bytes:
        if url.endswith("/data"):
            return json.dumps([{"type": "directory", "path": f"data/App{i}"} for i in range(12)]).encode()
        if match := re.search(r"/data/(App\d+)$", url):
            return json.dumps([{"path": f"data/{match[1]}/{match[1]}x{i}.json"} for i in range(8)]).encode()
        if match := re.search(r"/(App\d+)/(App\d+x\d+)\.(json|png)$", url):
            platform, stem, kind = match.groups()
            scene = self.scene(stem)
            if kind == "png":
                return _png(scene.image)
            targets = [{"text": e.phrase.label, "bbox": list(e.box), "category": "Button"} for e in scene.elements]
            return json.dumps(targets + [{"text": f"{platform} panel {i}", "category": "Information Display"} for i in range(20)]).encode()
        if "/parquet/" in url:
            return json.dumps([f"https://cdn/{i}.parquet" for i in range(30)]).encode()
        return b""

    def iter_parquet_rows(self, path: Path, _columns):
        kind, config, shard = re.fullmatch(r"(screenspot|scalecua)_(?:(.+)_)?(\d+)", path.stem).groups()
        if kind == "screenspot":
            scene = self.scene(f"screenspot{shard}")
            (x1, y1, x2, y2), (w, h) = scene.elements[0].box, scene.image.size
            yield {"image": {"bytes": _png(scene.image)}, "bbox": [x1 / w, y1 / h, x2 / w, y2 / h],
                   "instruction": scene.elements[0].phrase.label, "data_source": "windows"}
            return
        source_id = self.SOURCES[int(shard) % 3] if config.startswith("desktop") else "web_internvl_grounding_20250421"
        for row in range(6):
            scene = self.scene(f"{config}{shard}:{row}")
            element = scene.elements[0]
            name = element.phrase.label if "_crop_" in source_id or "web" in source_id else "BROKEN BOX"
            (w, h), box = scene.image.size, element.box
            messages = [
                {"role": "user", "content": [{"type": "text", "text": f"Locate the element: A flat button labeled '{name}' in the dialog."}]},
                {"role": "assistant", "tool_calls": [{"function": {"arguments": {"coordinate": self.nb.box_to_1000(box, w, h)}}}]},
            ]
            others = {"source_id": source_id, "resolution": [w, h], "os": "windows"}
            yield {"images": [{"bytes": _png(scene.image)}], "messages": json.dumps(messages), "metadata": json.dumps({"others": others})}


def _write_own_traces(nb: ModuleType, folder: Path, zip_path: Path) -> list:
    """Scenes recorded the way Freefall reports them, packed by the real harvester."""
    folder.mkdir()
    scenes, frames = [], []
    windows = ("Dokument{} - Word", "Schriftart", "Absatz", "Seite einrichten", "Optionen", "Tabelle{} - Word-Vorlage")
    for i in range(36):
        scene = nb.generate_scene(("ribbon", "button")[i % 2], "de", random.Random(f"own{i}"), f"own{i}", "own_traces")
        scene.image.save(folder / f"{i:03d}.png", compress_level=1)
        elements = [
            {"id": f"e{n}", "role": "Button", "title": e.phrase.label, "box": [e.box[0], e.box[1], e.box[2] - e.box[0], e.box[3] - e.box[1]]}
            for n, e in enumerate(scene.elements)
        ]
        frames.append({"process_name": "WINWORD.EXE", "window_title": windows[i % 6].format(i), "screenshot": str(folder / f"{i:03d}.png"), "ui_elements": elements})
        scenes.append(scene)
    harvester.harvest_frames(frames, folder / "out", neg_ratio=0.0, preserve_native=True)
    harvester.create_zip_archive(folder / "out", zip_path)
    return scenes


@pytest.fixture(scope="module", params=[True, False], ids=["own-traces", "no-own-traces"])
def built(request, nb, tmp_path_factory) -> SimpleNamespace:
    """The sources and dataset cells, run end to end on the fake hub."""
    pytest.importorskip("torch")
    tmp = tmp_path_factory.mktemp("dataset")
    (tmp / "downloads").mkdir()
    own_zip = tmp / "harvested_traces.zip"
    own_scenes = _write_own_traces(nb, tmp / "own", own_zip) if request.param else []
    config = _top_level("config", "SOURCE_SHARES", "EXCLUDE_SCALECUA_SUBSOURCES")
    module = ModuleType("grounder_v4_dataset")
    module.__dict__.update({
        **vars(nb), **config, "TOTAL_SAMPLES": 400, "NEGATIVE_RATIO": 0.18, "VAL_RATIO": 0.35, "SEED": 42, "HF_AUTH_TOKEN": False,
        "GATE_QUOTAS": {"real_desktop": (40, 20), "real_web": (5, 0), "synthetic": (12, 6)}, "TUNE_QUOTAS": {"real_desktop": (10, 4)},
        "HARVEST_ZIPS": (own_zip,), "WORK_DIR": tmp, "DATA_DIR": tmp / "dataset", "DOWNLOAD_DIR": tmp / "downloads",
        "DRIVE_OUT_DIR": tmp / "drive", "CACHE_DATASET_ON_DRIVE": False,
    })
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "pyarrow", MagicMock())
        patch.setitem(sys.modules, "pyarrow.parquet", MagicMock())
        _run("sources", module.__dict__)
    hub = _FakeHub(nb)
    module.http_get, module.iter_parquet_rows = hub.http_get, hub.iter_parquet_rows
    _run("dataset", module.__dict__)
    return SimpleNamespace(cell=module, own_scenes=own_scenes)


def test_dataset_has_the_clean_mix_and_no_broken_scalecua_row(nb, built) -> None:
    records = built.cell.all_records
    counts = Counter(r["source"] for r in records)
    expected = {"own_traces": 160, "groundcua": 100, "scalecua": 80, "synthetic": 60} if built.own_scenes else {"groundcua": 167, "scalecua": 133, "synthetic": 100}
    assert counts.keys() == expected.keys()
    for source, wanted in expected.items():
        assert counts[source] == pytest.approx(wanted, abs=15), source
    assert 0.12 < sum(map(nb.is_negative, records)) / len(records) <= 0.20

    everything = [*records, *built.cell.gate_records, *built.cell.tune_records]
    assert not [r["id"] for r in everything if "BROKEN" in r["label"]], "windows_cropping / windows_aug reached train or eval"


def test_gate_and_tune_share_no_window_with_training(nb, built) -> None:
    parts = [built.cell.train_records, built.cell.gate_records, built.cell.tune_records]
    assert all(parts)
    for i, part in enumerate(parts):
        for other in parts[i + 1:]:
            assert not {nb.split_group(r) for r in part} & {nb.split_group(r) for r in other}
    domains = Counter((nb.eval_domain(r), nb.is_negative(r)) for r in built.cell.gate_records)
    assert domains["synthetic", False] == 12 and domains["synthetic", True] == 6
    assert {nb.eval_domain(r) for r in built.cell.tune_records} == {"real_desktop"}


def test_own_traces_give_visible_german_targets_at_the_right_place(nb, built) -> None:
    own = [r for r in built.cell.all_records if r["source"] == "own_traces"]
    if not built.own_scenes:
        assert own == []
        return
    assert {r["lang"] for r in own} == {"de"} and {nb.eval_domain(r) for r in own} == {"real_desktop"}
    visible_requests = {r["instruction"] for r in own if not nb.is_negative(r)}
    assert {"Fett", "Zentriert"} <= visible_requests
    for record in own:
        scene = built.own_scenes[int(re.match(r"harvest0_(\d+)", record["id"])[1])]
        boxes = {e.phrase.label: e.box for e in scene.elements}
        if record["negative_type"] == "absent":
            assert record["label"] not in boxes
        elif record["view"] == "full":
            assert record["bbox"] == nb.box_to_1000(boxes[record["label"]], *scene.image.size)


# ---------------------------------------------------------------------- eval gate
def _cases(source: str, n: int, hits: int, *, refused: int = 0, lang: str = "en", **fields) -> list[dict]:
    """`hits` right answers first; the last `refused` cases of a visible target are refusals."""
    defaults = {"source": source, "kind": "desktop", "lang": lang, "view": "full", "prompt": "short", "bucket": "small", "is_negative": False, "parsed": True}
    return [{**defaults, **fields, "id": f"{source}{lang}{sorted(fields.items())}{i}", "hit": i < hits, "refused": i >= n - refused} for i in range(n)]


def _model(small: int, large: int, absent: int, *, refused: int = 0, source: str = "groundcua") -> list[dict]:
    """150 small, 150 large and 120 absent cases."""
    return (
        _cases(source, 150, small, refused=refused) + _cases(source, 150, large, bucket="large")
        + _cases(source, 120, absent, bucket="absent", is_negative=True)
    )


def test_only_real_desktop_cases_decide_the_gate(nb) -> None:
    def verdict(base: list[dict], candidate: list[dict]) -> list[str]:
        return nb.judge_eval_gate(nb.summarize_by_domain(base), nb.summarize_by_domain(candidate))

    base, good = _model(15, 135, 60), _model(90, 135, 110)
    assert verdict(base, good) == []

    perfect_drawings = _model(150, 150, 120, source="synthetic")
    no_progress = _model(18, 135, 110)
    assert verdict(base, no_progress) == verdict(base + _model(0, 0, 0, source="synthetic"), no_progress + perfect_drawings) != []
    summary = nb.summarize_by_domain(no_progress + perfect_drawings)
    assert summary["real_desktop"]["by_bucket"]["small"]["hits"] == 18 and summary["synthetic"]["by_bucket"]["small"]["rate"] == 1.0

    for candidate, reason in (
        (perfect_drawings, "only 0 real-desktop cases (small)"),
        (_model(90, 110, 110), "large targets lost"),
        (_model(90, 135, 80), "absent refusal"),
        (_model(90, 135, 110, refused=30), "false refusal"),
        # 8 of 28 visible German targets refused, hidden in a fine overall rate
        (good + _cases("own_traces", 28, 20, refused=8, lang="de", bucket="large"), "German screens"),
    ):
        assert any(reason in failure for failure in verdict(base, candidate)), reason

    with pytest.raises(KeyError):
        nb.eval_domain({"source": "a_new_source", "kind": "desktop"})


def test_a_short_real_pool_is_never_filled_with_drawn_scenes(nb) -> None:
    def shots(source: str, names) -> list[dict]:
        return [
            {"id": f"{source}{n}{flag}", "source": source, "kind": "desktop", "screenshot_sha256": f"{source}{n}",
             "bucket": "absent" if flag else "small", "target": {"not_found": True} if flag else {"x": 1, "y": 1}}
            for n in names for flag in (True, False)
        ]

    picked = nb.pick_eval_split(
        shots("groundcua", range(7)), {"real_desktop": (50, 20), "synthetic": (10, 5)}, 42, lambda i: shots("synthetic", [f"r{i}", f"s{i}"]),
    )
    counts = Counter((nb.eval_domain(r), nb.is_negative(r)) for r in picked)
    assert counts == {("real_desktop", False): 7, ("real_desktop", True): 7, ("synthetic", False): 10, ("synthetic", True): 5}


def test_grpo_only_wins_with_a_measurable_lead_on_paired_real_cases(nb) -> None:
    sft = _model(75, 100, 90)

    def winner(*blends: list[dict]) -> str:
        return nb.choose_winner({"sft": sft, **{f"grpo{i}": blend for i, blend in enumerate(blends)}})[0]

    assert nb.choose_winner({"sft": sft}) == ("sft", None)
    assert winner(_model(95, 105, 95)) == "grpo0"
    assert winner(_model(78, 100, 90)) == "sft", "3 more hits can be luck"
    assert winner(_model(75, 85, 118)) == "sft", "28 more refusals must not pay for 15 lost visible targets"
    drawn = _model(150, 150, 120, source="synthetic")
    assert nb.choose_winner({"sft": sft + _model(0, 0, 0, source="synthetic"), "grpo": sft + drawn})[0] == "sft"
    # 6 of 6 changed cases: p = 0.016 is enough for one blend, not when the best of three was picked
    assert winner(_model(81, 100, 90)) == "grpo0" and winner(*[_model(81, 100, 90)] * 3) == "grpo0"
    assert winner(_model(80, 100, 90)) == "grpo0" and winner(*[_model(80, 100, 90)] * 3) == "sft"


# ------------------------------------------------------------- training, eval flow, export
def test_completion_only_sft_loss_keeps_only_the_answer_logits(nb) -> None:
    """The full-sequence lm_head pass needed 12 GiB and crashed an A100 40GB."""
    torch = pytest.importorskip("torch")
    seq_len, vocab, answer = 1000, 32, 14
    torch.manual_seed(0)
    logits = torch.randn(1, seq_len, vocab)
    labels = torch.full((1, seq_len), -100)
    labels[0, -answer:] = torch.randint(0, vocab, (answer,))
    seen: dict = {}

    def model(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(logits=logits[:, -kwargs["logits_to_keep"]:, :])

    loss, _ = nb.completion_only_sft_loss(model, {"input_ids": torch.zeros(1, seq_len), "labels": labels})
    assert seen["logits_to_keep"] == answer + 1 and "labels" not in seen
    expected = torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
    assert torch.allclose(loss, expected, atol=1e-5)


def test_sft_uses_the_memory_safe_settings_and_the_runtime_image_size() -> None:
    calls = {ast.unparse(n.func): n for n in ast.walk(ast.parse(CODE_CELLS["sft"])) if isinstance(n, ast.Call)}
    settings = {k.arg: ast.unparse(k.value) for k in calls["TrainingArguments"].keywords}
    assert settings["per_device_train_batch_size"] == "1" and settings["gradient_accumulation_steps"] == "16"
    assert settings["dataloader_num_workers"] == "0" and settings["save_steps"] == "SFT_SAVE_STEPS"
    assert "completion_only_sft_loss" in calls, "the trainer has to use the sliced loss"

    # Run the processor setup up to load_vlm: 1366x1024 at most, 256 image tokens at least.
    body = ast.parse(CODE_CELLS["sft"]).body
    stop = next(i for i, node in enumerate(body) if getattr(node, "name", None) == "load_vlm")
    image_processor = SimpleNamespace(patch_size=16, merge_size=2, size={"shortest_edge": 65_536, "longest_edge": 16_777_216})
    processor = SimpleNamespace(image_processor=image_processor, tokenizer=MagicMock())
    exec(compile(ast.Module(body[2:stop], []), "<sft>", "exec"), {
        "os": os, "AutoProcessor": SimpleNamespace(from_pretrained=lambda *_a, **_k: processor), "BASE_MODEL": "base", "HF_AUTH_TOKEN": False,
        "torch": MagicMock(), **_top_level("config", "IMAGE_MIN_TOKENS"),
    })
    assert image_processor.size == {"shortest_edge": 256 * 32 * 32, "longest_edge": 1366 * 1024}


def test_grpo_is_opt_in(nb, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("FREEFALL_RUN_GRPO", raising=False)
    assert _top_level("config", "RUN_GRPO") == {"RUN_GRPO": False}
    body = ast.parse(CODE_CELLS["grpo"]).body
    after_definition = body[[getattr(n, "name", None) for n in body].index("run_grpo") + 1:]
    started: list[bool] = []
    for run_grpo in (False, True):
        exec(compile(ast.Module(after_definition, []), "<grpo>", "exec"), {
            **vars(nb), "RUN_GRPO": run_grpo, "run_grpo": lambda: started.append(True), "CKPT_DIR": tmp_path, "GRPO_FINAL_DIR": tmp_path,
            "DATA_FINGERPRINT": "data", "free_gpu_memory": lambda label: None,
        })
        assert len(started) == run_grpo


def test_eval_flow_from_sft_merge_to_the_winner(nb, tmp_path) -> None:
    """Runs sft-eval, grpo-blend and eval-gate with one-weight models. Weight 3 (SFT) finds every second
    target, the pure GRPO model (5) all of them, the base (1) and the blends (4.0, 2.5) none."""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    load_file = sys.modules["safetensors.torch"].load_file
    records = [
        {"id": f"{source}{i}", "source": source, "kind": "desktop", "bucket": "absent" if i % 4 == 3 else "small", "view": "full", "lang": "de",
         "negative_type": "absent" if i % 4 == 3 else None, "instruction": "Fett", "screenshot_sha256": f"{source}{i}", "number": i,
         "target": {"not_found": True} if i % 4 == 3 else {"x": 500, "y": 500}, "bbox": None if i % 4 == 3 else [490, 490, 510, 510]}
        for source in ("groundcua", "synthetic") for i in range(40)
    ]

    class TinyModel(torch.nn.Linear):
        device = "cpu"

        def merge_and_unload(self):
            return self

        def save_pretrained(self, folder) -> None:
            folder.mkdir(parents=True)
            torch.save(self.weight.detach().float(), folder / "weight.pt")

        def generate(self, input_ids, **_kwargs):
            knows = {3.0: input_ids[0, 0] % 2 == 0, 5.0: True}.get(round(float(self.weight), 2), False)
            return torch.tensor([[int(input_ids[0, 0]), int(knows)]])

    def load_vlm(ref, *, device_map=None, dtype=torch.float32):
        model = TinyModel(1, 1, bias=False).to(torch.float32)
        weight = Path(ref) / "weight.pt"
        torch.nn.init.constant_(model.weight, float(torch.load(weight)) if weight.exists() else 1.0)
        return model

    def load_adapter(model, adapter_dir: str):
        model.weight.data += load_file(Path(adapter_dir) / "adapter_model.safetensors")["layer.lora_A.weight"]
        return model

    class Batch(dict):
        def to(self, _device):
            return self

    class Dataset(list):
        def __getitem__(self, index):
            record = super().__getitem__(index)
            return {"record": record, "image": record, "prompt": record}

    def answer(record: dict, knows: int) -> str:
        return json.dumps(record["target"] if knows else {"x": 1, "y": 1})

    current: dict = {}

    def processor(*, text, images, return_tensors):
        current["record"] = images[0]
        return Batch(input_ids=torch.tensor([[images[0]["number"]]]))

    processor.save_pretrained = lambda folder: None

    def run(tag: str, sft: float, grpo: float | None) -> dict:
        adapters = {"SFT_FINAL_DIR": sft, "GRPO_FINAL_DIR": grpo}
        for name, delta in adapters.items():
            if delta is not None:
                (tmp_path / tag / name).mkdir(parents=True)
                save_file({"layer.lora_A.weight": torch.tensor([[delta]])}, tmp_path / tag / name / "adapter_model.safetensors")
        cell = {
            **vars(nb), "torch": torch, "load_vlm": load_vlm, "PeftModel": SimpleNamespace(from_pretrained=load_adapter), "processor": processor,
            "tokenizer": SimpleNamespace(decode=lambda ids, **_: answer(current["record"], int(ids[0]))), "render_prompt": str,
            "GENERATE_KWARGS": {}, "LazyGrounderDataset": Dataset, "free_gpu_memory": lambda label: None, "BASE_MODEL": "org/base",
            "WISE_ALPHAS": (1.0, 0.75), "RUN_GRPO": grpo is not None, "WORK_DIR": tmp_path / "work", "DRIVE_OUT_DIR": tmp_path / tag / "drive",
            "DATA_FINGERPRINT": "f" * 64, "DATA_CONFIG": {}, "gate_records": records, "tune_records": records, "screenspot_records": records[:4],
            **{name: tmp_path / tag / name for name in adapters},
        }
        for cell_id in ("sft-eval", "grpo-blend", "eval-gate"):
            _run(cell_id, cell)
        return cell

    only_sft = run("first", 2.0, None)
    assert only_sft["winner"] == "sft" and list(only_sft["CANDIDATE_DIRS"]) == ["sft"]
    summary = json.loads((tmp_path / "first" / "drive" / "eval_metrics.json").read_text(encoding="utf-8"))
    assert summary["gate"]["sft"]["real_desktop"]["click_in_box"] == {"hits": 20, "n": 30, "rate": 0.6667, "ci95": [0.4878, 0.8077]}
    assert summary["gate"]["base"]["real_desktop"]["click_in_box"]["hits"] == 0
    assert not summary["gate_passed"] and any("only 30 real-desktop cases" in f for f in summary["gate_failures"])

    with_grpo = run("second", 2.0, 4.0)
    assert with_grpo["winner"] == "grpo_a1.0" and with_grpo["grpo_vs_sft"]["losses"] == 0
    # Same runtime, same names, other adapters: neither merged models nor cached numbers may be reused.
    other = run("third", 3.0, 2.0)
    weights = {name: float(torch.load(path / "weight.pt")) for name, path in other["CANDIDATE_DIRS"].items()}
    assert weights == pytest.approx({"sft": 4.0, "grpo_a1.0": 3.0, "grpo_a0.8": 2.5}, abs=1e-6)
    assert other["winner"] == "grpo_a1.0"


@pytest.mark.parametrize("gate_passed", [True, False])
def test_export_survives_a_smoke_test_crash_and_uses_the_runtime_image_floor(nb, tmp_path, gate_passed) -> None:
    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    drive.mkdir()
    smoke_commands: list[list[str]] = []

    def run_streamed(command: list[str]) -> None:
        tool = Path(command[1] if command[0] == sys.executable else command[0]).name
        if tool == "convert_hf_to_gguf.py":
            content = ("mmproj " if "--mmproj" in command else "text ") + command[command.index("--outtype") + 1]
            Path(command[command.index("--outfile") + 1]).write_text(content, encoding="utf-8")
        elif tool == "llama-quantize":
            source, output, quant = command[1:]
            Path(output).write_text(f"{Path(source).read_text(encoding='utf-8')} -> {quant}", encoding="utf-8")
        else:
            smoke_commands.append(command)
            raise RuntimeError("llama-mtmd-cli crashed")

    with pytest.raises(RuntimeError, match="llama-mtmd-cli crashed"):
        _run("export", {
            **vars(nb), **_top_level("config", "GGUF_QUANTS", "IMAGE_MIN_TOKENS"),
            "sys": sys, "WORK_DIR": work, "DRIVE_OUT_DIR": drive, "DATA_DIR": work, "USE_NO_MTP": True,
            "winner": "sft", "CANDIDATE_DIRS": {"sft": work / "merged"}, "eval_summary": {"gate_passed": gate_passed},
            "gate_records": [{"target": {"x": 1, "y": 1}, "image": "a.jpg", "instruction": "Speichern", "bbox": [0, 0, 2, 2]}],
            "ensure_llama_cpp_built": lambda tools: work, "run_streamed": run_streamed, "build_native_grounding_prompt": str,
        })

    (smoke,) = smoke_commands
    assert smoke[smoke.index("--image-min-tokens") + 1] == "256"
    prefix = "" if gate_passed else "REJECTED-"  # a failed gate must be visible in the file name
    assert {p.name: p.read_text(encoding="utf-8") for p in drive.glob("*.gguf")} == {
        f"{prefix}grounder-v4-Q8_0-sft.gguf": "text f16 -> Q8_0",
        f"{prefix}grounder-v4-Q4_K_M-sft.gguf": "text f16 -> Q4_K_M",
        "mmproj-F16.gguf": "mmproj f16",
    }
