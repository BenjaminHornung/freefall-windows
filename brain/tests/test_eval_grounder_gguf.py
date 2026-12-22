"""High-value tests for the honest Grounder GGUF eval suite and native trace harvester."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import eval_grounder_gguf as ege
import harvest_gui_traces as hgt
from freefall.point.dexter import PointResult
from freefall.point.grounder import GroundPointResult


def test_deduplicate_by_image_hash_prevents_screenshot_leakage(tmp_path: Path) -> None:
    samples = [
        {"id": "first", "image_sha256": "aa" * 32},
        {"id": "same_screenshot_again", "image_sha256": "AA" * 32},
        {"id": "other", "image_sha256": "bb" * 32},
    ]
    kept = ege.deduplicate_by_image_hash(samples)
    assert [row["id"] for row in kept] == ["first", "other"]
    assert kept[0]["image_sha256"] == "aa" * 32

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    img_c = tmp_path / "c.png"
    img_a.write_bytes(b"identical screenshot bytes")
    img_b.write_bytes(b"identical screenshot bytes")
    img_c.write_bytes(b"different screenshot bytes")
    kept_files = ege.deduplicate_by_image_hash(
        [
            {"id": "file_a", "image": str(img_a)},
            {"id": "file_b", "image": str(img_b)},
            {"id": "file_c", "image": str(img_c)},
        ]
    )
    assert [row["id"] for row in kept_files] == ["file_a", "file_c"]


def test_screenspot_cached_groups_dedup_and_verified_absent_negatives(tmp_path: Path) -> None:
    cache_dir = tmp_path / "screenspot_cache"
    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True)
    labels = ["Save As", "Open File", "Einstellungen", "Hilfe"]
    groups = []
    for idx, label in enumerate(labels):
        img = Image.new("RGB", (400, 300), (idx * 20, 50, 100))
        img_path = images_dir / f"img{idx}.png"
        img.save(img_path)
        groups.append(
            {
                "image": f"screenspot_cache/images/img{idx}.png",
                "image_sha256": ege._sha256_file(img_path),
                "width": 400,
                "height": 300,
                "annotations": [
                    {
                        "label": label,
                        "bbox": [10 + idx * 10, 20, 30, 20],
                        "category": "screenspot",
                        "lang": ege._detect_lang(label),
                    }
                ],
            }
        )
    # Same screenshot hash with another annotation must be dropped (max 1 sample/screenshot).
    duplicate = dict(groups[0])
    duplicate["annotations"] = [
        {"label": "Save As", "bbox": [10, 20, 30, 20], "category": "screenspot", "lang": "en"},
        {"label": "Redo", "bbox": [50, 20, 30, 20], "category": "screenspot", "lang": "en"},
    ]
    groups.append(duplicate)
    (cache_dir / "samples.json").write_text(json.dumps(groups), encoding="utf-8")

    records, counts = ege.build_screenspot_records(
        tmp_path, n_positive=3, n_negative=1, seed=5
    )
    assert counts == {"positive": 3, "negative": 1}
    assert len(records) == 4
    assert len({r["image_sha256"] for r in records}) == 4
    positives = [r for r in records if not r["is_negative"]]
    negatives = [r for r in records if r["is_negative"]]
    assert len(positives) == 3
    assert len(negatives) == 1
    negative = negatives[0]
    assert negative["bbox"] is None
    assert negative["target"] == {"not_found": True}
    assert not ege.label_present_in_annotations(
        negative["label"], negative["present_labels"]
    )


def test_wilson_ci_two_proportion_z_and_size_buckets() -> None:
    lo, hi = ege.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert ege.wilson_ci(0, 10)[0] == 0.0
    assert ege.wilson_ci(10, 10)[1] == 1.0
    assert ege.wilson_ci(0, 0) == (0.0, 1.0)

    z = ege.two_proportion_z_test(90, 100, 50, 100)
    assert z > 5.0
    assert ege.two_proportion_z_test(50, 100, 90, 100) == pytest.approx(-z)
    assert ege.two_proportion_z_test(5, 10, 5, 10) == 0.0
    assert ege.two_proportion_z_test(0, 0, 5, 10) == 0.0

    assert ege.bucket_box_size([0, 0, 18, 18]) == "small"
    assert ege.bucket_box_size([0, 0, 24, 60]) == "small"
    assert ege.bucket_box_size([0, 0, 28, 28]) == "small"
    assert ege.bucket_box_size([0, 0, 30, 30]) == "medium"
    assert ege.bucket_box_size([0, 0, 64, 32]) == "medium"
    assert ege.bucket_box_size([0, 0, 65, 65]) == "large"


def test_point_in_bbox_is_strict_without_fallback_radius() -> None:
    box = [10, 20, 30, 40]
    assert ege.point_in_bbox(10, 20, box) is True
    assert ege.point_in_bbox(39, 59, box) is True
    assert ege.point_in_bbox(25, 40, box) is True
    # Bottom-right edge is exclusive.
    assert ege.point_in_bbox(40, 59, box) is False
    assert ege.point_in_bbox(39, 60, box) is False
    assert ege.point_in_bbox(40, 60, box) is False
    # Strict edges: no +10px or any generous radius.
    assert ege.point_in_bbox(9, 20, box) is False
    assert ege.point_in_bbox(0, 20, box) is False
    assert ege.point_in_bbox(10, 19, box) is False
    assert ege.point_in_bbox(45, 40, box) is False
    assert ege.point_in_bbox(20, 65, box) is False
    assert ege.point_in_bbox(10, 20, [10, 20, 0, 40]) is False
    assert ege.point_in_bbox(10, 20, [10, 20, -5, 40]) is False


def test_synthetic_manifest_generator_counts_negatives_and_bounds(tmp_path: Path) -> None:
    records = ege.generate_synthetic_benchmark(
        tmp_path, n_positive=40, n_negative=15, seed=11
    )
    positives = [r for r in records if not r["is_negative"]]
    negatives = [r for r in records if r["is_negative"]]
    assert len(records) == 55
    assert len(positives) == 40
    assert len(negatives) == 15

    manifest_path = tmp_path / "manifest.jsonl"
    assert manifest_path.is_file()
    on_disk = ege.load_manifest(tmp_path)
    assert len(on_disk) == 55
    assert [r["id"] for r in on_disk] == [r["id"] for r in records]

    hashes = {r["image_sha256"] for r in records}
    assert len(hashes) == 55
    assert len({r["image"] for r in records}) == 55
    assert ege.deduplicate_by_image_hash(records) == records

    assert {f"{r['width']}x{r['height']}" for r in records} == {"1366x854", "1920x1200"}
    assert {r["category"] for r in records} == {
        "paint_swatch",
        "office_ribbon",
        "settings_toggle",
        "settings_slider",
        "browser_tab",
    }
    assert {r["lang"] for r in records} == {"de", "en"}
    assert any(any(ch in r["label"] for ch in "äöüß") for r in records)
    assert any(any(ch in r["instruction"] for ch in "äöüß") for r in records)

    for record in positives:
        image_path = tmp_path / record["image"]
        assert image_path.is_file()
        with Image.open(image_path) as img:
            assert img.size == (record["width"], record["height"])
        bx, by, bw, bh = record["bbox"]
        assert bx >= 0 and by >= 0 and bw > 0 and bh > 0
        assert bx + bw <= record["width"]
        assert by + bh <= record["height"]
        assert record["size_bucket"] == ege.bucket_box_size(record["bbox"])
        assert record["target"] == {"x": bx + bw // 2, "y": by + bh // 2}
        assert record["label"] in record["present_labels"]

    assert any(r["bbox"][2:] == [18, 18] for r in positives)
    assert {r["size_bucket"] for r in positives} >= {"small", "medium", "large"}

    for record in negatives:
        assert record["bbox"] is None
        assert record["is_negative"] is True
        assert record["target"] == {"not_found": True}
        assert record["present_labels"]
        assert not ege.label_present_in_annotations(
            record["label"], record["present_labels"]
        )
        assert all(
            record["label"].casefold() != label.casefold()
            for label in record["present_labels"]
        )


class _FakeGrounderPointer:
    def __init__(self) -> None:
        self.cascade_enabled = False
        self.probe_count = 0

    async def point(self, instruction: str, *, frames, dispatch) -> object:
        frame = frames.newest()
        assert (frame.width, frame.height) == (400, 300)
        cascade = bool(self.cascade_enabled)
        if instruction == "small hit":
            self.probe_count = 1
            await dispatch("click 109 109")
            return GroundPointResult("done", x=109, y=109)
        if instruction == "medium win":
            self.probe_count = 2 if cascade else 1
            if cascade:
                await dispatch("click 120 120")
                return GroundPointResult("done", x=120, y=120)
            return GroundPointResult("done", x=10, y=10)
        if instruction == "large loss":
            self.probe_count = 2 if cascade else 1
            if cascade:
                return GroundPointResult("done", x=10, y=10)
            return GroundPointResult("done", x=140, y=140)
        if instruction == "small refuse":
            self.probe_count = 1
            return PointResult("error", "not_found")
        if instruction == "neg refused":
            self.probe_count = 1
            return PointResult("error", "not_found")
        if instruction == "neg false accept":
            self.probe_count = 2 if cascade else 1
            if cascade:
                return PointResult("error", "not_found")
            return GroundPointResult("done", x=200, y=200)
        raise AssertionError(f"unexpected instruction {instruction!r}")


def _write_eval_fixture(tmp_path: Path) -> list[dict]:
    Image.new("RGB", (400, 300), (240, 240, 240)).save(tmp_path / "scene.png")
    return [
        {
            "id": "pos_small_hit",
            "image": "scene.png",
            "instruction": "small hit",
            "label": "Red color swatch",
            "category": "paint_swatch",
            "lang": "en",
            "is_negative": False,
            "bbox": [100, 100, 18, 18],
            "size_bucket": "small",
        },
        {
            "id": "pos_medium_win",
            "image": "scene.png",
            "instruction": "medium win",
            "label": "Save As",
            "category": "office_ribbon",
            "lang": "en",
            "is_negative": False,
            "bbox": [100, 100, 40, 40],
            "size_bucket": "medium",
        },
        {
            "id": "pos_large_loss",
            "image": "scene.png",
            "instruction": "large loss",
            "label": "Datei öffnen",
            "category": "browser_tab",
            "lang": "de",
            "is_negative": False,
            "bbox": [100, 100, 80, 80],
            "size_bucket": "large",
        },
        {
            "id": "pos_small_refuse",
            "image": "scene.png",
            "instruction": "small refuse",
            "label": "Rotes Farbfeld",
            "category": "paint_swatch",
            "lang": "de",
            "is_negative": False,
            "bbox": [100, 100, 20, 20],
            "size_bucket": "small",
        },
        {
            "id": "neg_refused",
            "image": "scene.png",
            "instruction": "neg refused",
            "label": "Not Present",
            "category": "settings_toggle",
            "lang": "en",
            "is_negative": True,
            "bbox": None,
            "size_bucket": None,
        },
        {
            "id": "neg_false_accept",
            "image": "scene.png",
            "instruction": "neg false accept",
            "label": "Nicht vorhanden",
            "category": "settings_toggle",
            "lang": "de",
            "is_negative": True,
            "bbox": None,
            "size_bucket": None,
        },
    ]


def test_evaluate_manifest_fake_pointer_metrics_and_zoom_delta(tmp_path: Path) -> None:
    records = _write_eval_fixture(tmp_path)
    pointer = _FakeGrounderPointer()

    single = asyncio.run(
        ege.evaluate_manifest(records, pointer, dataset_dir=tmp_path, cascade=False)
    )
    assert single["positive_total"] == 4
    assert single["positive_hits"] == 2
    assert single["click_in_box_accuracy"] == pytest.approx(0.5)
    assert single["click_in_box_wilson_ci"][0] <= 0.5 <= single["click_in_box_wilson_ci"][1]
    assert single["by_size_bucket"]["small"]["accuracy"] == pytest.approx(0.5)
    assert single["by_size_bucket"]["medium"]["accuracy"] == pytest.approx(0.0)
    assert single["by_size_bucket"]["large"]["accuracy"] == pytest.approx(1.0)
    assert single["by_lang"]["en"]["accuracy"] == pytest.approx(0.5)
    assert single["by_lang"]["de"]["accuracy"] == pytest.approx(0.5)
    assert single["false_refusals"] == 1
    assert single["false_refusal_rate"] == pytest.approx(0.25)
    assert single["true_negatives"] == 1
    assert single["absent_refusal_rate"] == pytest.approx(0.5)
    assert single["json_parse_rate"] == pytest.approx(1.0)
    assert single["zoom_trigger_rate"] == pytest.approx(0.0)

    cascade = asyncio.run(
        ege.evaluate_manifest(records, pointer, dataset_dir=tmp_path, cascade=True)
    )
    assert cascade["positive_hits"] == 2
    assert cascade["click_in_box_accuracy"] == pytest.approx(0.5)
    assert cascade["by_size_bucket"]["small"]["accuracy"] == pytest.approx(0.5)
    assert cascade["by_size_bucket"]["medium"]["accuracy"] == pytest.approx(1.0)
    assert cascade["by_size_bucket"]["large"]["accuracy"] == pytest.approx(0.0)
    assert cascade["true_negatives"] == 2
    assert cascade["absent_refusal_rate"] == pytest.approx(1.0)
    assert cascade["false_refusal_rate"] == pytest.approx(0.25)
    assert cascade["zoom_triggers"] == 3
    assert cascade["zoom_trigger_rate"] == pytest.approx(0.5)

    delta = ege.compute_zoom_delta(single["cases"], cascade["cases"])
    assert delta["wins"] == 2
    assert delta["losses"] == 1
    assert delta["net"] == 1
    assert delta["positive_miss_to_hit"] == 1
    assert delta["positive_hit_to_miss"] == 1
    assert delta["negative_miss_to_refuse"] == 1
    assert delta["negative_refuse_to_miss"] == 0

    pair = asyncio.run(
        ege.evaluate_manifest(records, pointer, dataset_dir=tmp_path, compare_cascade=True)
    )
    assert pair["zoom_delta"] == delta
    assert pair["single"]["click_in_box_accuracy"] == pytest.approx(0.5)
    assert pair["cascade"]["absent_refusal_rate"] == pytest.approx(1.0)


def test_harvest_gui_traces_preserves_native_pixel_size_and_box_px(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    img_office = Image.new("RGB", (1920, 1200), (240, 244, 248))
    ImageDraw.Draw(img_office).rectangle((100, 80, 139, 109), fill=(30, 90, 220))
    office_path = session_dir / "office.png"
    img_office.save(office_path)

    img_settings = Image.new("RGB", (1366, 854), (248, 250, 252))
    ImageDraw.Draw(img_settings).rectangle((50, 60, 67, 77), fill=(200, 50, 50))
    settings_path = session_dir / "settings.png"
    img_settings.save(settings_path)

    frames = [
        {
            "process_name": "WINWORD.EXE",
            "window_title": "Bericht.docx",
            "screenshot": str(office_path),
            "ui_elements": [
                {"name": "Speichern unter", "role": "Button", "bbox": [100, 80, 140, 110]},
            ],
        },
        {
            "process_name": "SystemSettings.exe",
            "window_title": "Einstellungen",
            "screenshot": str(settings_path),
            "ui_elements": [
                {"name": "Rotes Farbfeld", "role": "Button", "bbox": [50, 60, 68, 78]},
            ],
        },
    ]

    out_native = tmp_path / "out_native"
    manifest = hgt.harvest_frames(
        frames,
        out_native,
        val_ratio=0.0,
        neg_ratio=0.0,
        seed=3,
        preserve_native=True,
    )
    assert manifest["preserve_native"] is True
    assert manifest["resolution"] == "native"
    assert manifest["native_resolutions"] == ["1366x854", "1920x1200"]

    rows = [
        json.loads(line)
        for line in (out_native / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_label = {row["label"]: row for row in rows}
    office = by_label["Speichern unter"]
    assert (office["native_width"], office["native_height"]) == (1920, 1200)
    assert (office["width"], office["height"]) == (1920, 1200)
    assert office["box_px"] == [100, 80, 140, 110]
    assert office["norm_box"] == office["bbox"]
    assert office["norm_box"] == hgt.normalize_bbox([100, 80, 140, 110], 1920, 1200)
    with Image.open(out_native / office["image"]) as saved:
        assert saved.size == (1920, 1200)

    settings = by_label["Rotes Farbfeld"]
    assert (settings["native_width"], settings["native_height"]) == (1366, 854)
    assert (settings["width"], settings["height"]) == (1366, 854)
    assert settings["box_px"] == [50, 60, 68, 78]
    with Image.open(out_native / settings["image"]) as saved:
        assert saved.size == (1366, 854)

    # Legacy 960x600 image output still carries exact native metadata.
    out_legacy = tmp_path / "out_legacy"
    legacy_manifest = hgt.harvest_frames(
        frames, out_legacy, val_ratio=0.0, neg_ratio=0.0, seed=3
    )
    assert legacy_manifest["resolution"] == "960x600"
    assert legacy_manifest["preserve_native"] is False
    legacy_rows = [
        json.loads(line)
        for line in (out_legacy / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    legacy_office = {row["label"]: row for row in legacy_rows}["Speichern unter"]
    assert (legacy_office["width"], legacy_office["height"]) == (960, 600)
    assert (legacy_office["native_width"], legacy_office["native_height"]) == (1920, 1200)
    assert legacy_office["box_px"] == [100, 80, 140, 110]
    with Image.open(out_legacy / legacy_office["image"]) as saved:
        assert saved.size == (960, 600)


def _mock_grounder(monkeypatch, answer) -> None:
    """Let the real runtime talk to `answer(request_body) -> httpx.Response`."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        return answer(json.loads(request.content))

    def build_pointer(url, *, cascade, timeout_s, min_confidence, key):
        return ege.RecordingGroundPointer(
            url,
            client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            min_confidence=min_confidence,
            cache_enabled=False,
            cascade_enabled=cascade,
        )

    monkeypatch.setattr(ege, "_build_pointer", build_pointer)


_REFUSAL = httpx.Response(200, json={"found": False, "reason": "not_found"})
_CLICK = httpx.Response(200, json={"found": True, "x": 5, "y": 5, "confidence": 0.9})
_BROKEN = httpx.Response(500)


@pytest.mark.parametrize(
    ("replies", "extra_args", "exit_code"),
    [
        ([_REFUSAL, _CLICK, _REFUSAL], [], 0),
        ([_REFUSAL, _CLICK, _BROKEN], [], 1),
        ([_REFUSAL, _CLICK, _BROKEN], ["--allow-errors"], 0),
        # The baseline server broke: its half of the comparison is worthless.
        ([_REFUSAL] * 3 + [_BROKEN] * 3, ["--compare-url", "http://127.0.0.1:8772"], 1),
    ],
    ids=["answered", "broken", "allow-errors", "broken-baseline"],
)
def test_cli_reports_server_errors_instead_of_false_accepts(
    monkeypatch, tmp_path: Path, replies, extra_args, exit_code
) -> None:
    pending = iter(replies)
    _mock_grounder(monkeypatch, lambda _body: next(pending))
    out = tmp_path / "report.json"
    argv = ["--source", "synthetic", "--n-positive", "0", "--n-negative", "3"]
    argv += ["--dataset-dir", str(tmp_path / "data"), "--out", str(out), *extra_args]

    assert ege.main(argv) == exit_code

    metrics = json.loads(out.read_text(encoding="utf-8"))["primary"]["metrics"]
    primary = replies[:3]
    assert metrics["true_negatives"] == primary.count(_REFUSAL)
    assert metrics["false_accepts"] == primary.count(_CLICK)
    assert metrics["error_count"] == primary.count(_BROKEN)


@pytest.mark.parametrize(
    ("wire", "stage1_size"), [(False, (1920, 1200)), (True, (1366, 854))], ids=["native", "wire"]
)
def test_wire_native_crop_feeds_the_stages_like_the_runtime(
    monkeypatch, tmp_path: Path, wire, stage1_size
) -> None:
    left, top = 1500, 900
    screenshot = Image.new("RGB", (1920, 1200), (245, 245, 245))
    ImageDraw.Draw(screenshot).rectangle((left, top, left + 17, top + 17), fill=(220, 0, 0))
    screenshot.save(tmp_path / "scene.png")
    record = {
        "id": "swatch",
        "image": "scene.png",
        "instruction": "Red Paint color",
        "is_negative": False,
        "bbox": [left, top, 18, 18],
    }
    seen: list[tuple[int, int]] = []

    def answer(body: dict) -> httpx.Response:
        image = Image.open(io.BytesIO(base64.b64decode(body["image_jpeg_b64"]))).convert("RGB")
        seen.append(image.size)
        red = image.getchannel("G").point(lambda value: 255 if value < 100 else 0).getbbox()
        x, y = (red[0] + red[2]) // 2, (red[1] + red[3]) // 2
        if len(seen) == 1:  # Stage 1 is unsure and misses the swatch.
            return httpx.Response(
                200, json={"found": True, "x": x + 20, "y": y, "confidence": 0.5, "pace_decision": "zoom"}
            )
        return httpx.Response(200, json={"found": True, "x": x, "y": y, "confidence": 0.95})

    _mock_grounder(monkeypatch, answer)
    pointer = ege._build_pointer("http://127.0.0.1:8771", cascade=True, timeout_s=5, min_confidence=0.0, key=None)
    result = asyncio.run(
        ege.evaluate_manifest([record], pointer, dataset_dir=tmp_path, cascade=True, wire_native_crop=wire)
    )

    assert seen[0] == stage1_size
    # 40 % of the screen in native pixels, however small the wire frame is.
    assert seen[1] == (pytest.approx(768, abs=2), pytest.approx(480, abs=2))
    (case,) = result["cases"]
    assert case["hit"] is True, (case["x"], case["y"])
    assert (case["x"], case["y"]) == (pytest.approx(left + 9, abs=2), pytest.approx(top + 9, abs=2))


def test_generated_benchmark_manifest_deduplicates_in_harvester(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    records = ege.generate_synthetic_benchmark(eval_dir, n_positive=2, n_negative=1, seed=19)
    pos = next(r for r in records if not r["is_negative"])
    eval_img_path = eval_dir / pos["image"]
    with Image.open(eval_img_path) as im:
        _, expected_dhash = hgt.compute_image_hashes(im)
    assert all(isinstance(r.get("image_dhash"), str) and len(r["image_dhash"]) == 16 for r in records)
    assert pos["image_dhash"] == expected_dhash

    frames = [
        {
            "process_name": "leak.exe",
            "window_title": "Leak",
            "screenshot": str(eval_img_path),
            "ui_elements": [{"name": "Leaked", "role": "Button", "bbox": [10, 10, 50, 40]}],
        }
    ]
    manifest = hgt.harvest_frames(
        frames,
        tmp_path / "harvest",
        eval_hashes_path=eval_dir / ege.MANIFEST_FILENAME,
        neg_ratio=0.0,
        val_ratio=0.0,
    )
    assert manifest["eval_duplicates_skipped"] == 1
    assert manifest["positive_records"] == 0


def test_normalize_bbox_xywh_fails_closed_on_ambiguous_normalized_coords(caplog) -> None:
    stats = {"skipped_bbox_format": 0}
    with caplog.at_level("WARNING"):
        assert ege._normalize_bbox_xywh([0.62, 0.55, 0.70, 0.60], 1000, 1000, stats=stats) is None
    assert stats["skipped_bbox_format"] == 1
    assert caplog.records

    assert (
        ege._normalize_bbox_xywh(
            [0.62, 0.55, 0.70, 0.60], 1000, 1000, bbox_format="norm_xyxy", stats=stats
        )
        == [620, 550, 80, 50]
    )
    assert (
        ege._normalize_bbox_xywh(
            [0.62, 0.55, 0.08, 0.05], 1000, 1000, bbox_format="norm_xywh", stats=stats
        )
        == [620, 550, 80, 50]
    )
    assert (
        ege._normalize_bbox_xywh(
            [0.0, 0.0, 1.0, 1.0], 1000, 1000, bbox_format="px_xywh", stats=stats
        )
        == [0, 0, 1, 1]
    )
    assert (
        ege._normalize_bbox_xywh(
            [0.62, 0.55, 0.70, 0.60], 1000, 1000, bbox_format="unknown", stats=stats
        )
        is None
    )
    assert stats["skipped_bbox_format"] == 2
