"""CLI benchmark for the one-shot grounding lane (dexter-server ground-bench).

Runs the 9 synthetic UI grounding targets plus negative "target not present"
cases, logs GPU clocks, and reports stage p50/p95, hit rate, mean center pixel
error, peak CUDA memory reserved, and confidence calibration JSON. The
synthetic screenshots and their target manifests live under
``tests/fixtures/ground`` so the benchmark works from a clean checkout.
"""

from __future__ import annotations

import io
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import click
from PIL import Image

# Synthetic UI fixtures live in the checkout; FREEFALL_GROUND_FIXTURES can
# point at a different screenshot set (for example private real captures).
FIXTURES_VARIABLE = "FREEFALL_GROUND_FIXTURES"
SCREENSHOT_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ground"


def default_fixtures_dir() -> Path:
    """``FREEFALL_GROUND_FIXTURES``, else the fixtures folder of the checkout."""
    named = os.environ.get(FIXTURES_VARIABLE)
    if named and named.strip():
        return Path(named.strip()).expanduser()
    return SCREENSHOT_DIR


IMAGE_SPECS: dict[str, dict[str, Any]] = {
    "paint": {"file": "paint.png", "size": (1280, 800)},
    "dialog": {"file": "dialog.png", "size": (1280, 800)},
    "settings": {"file": "settings.png", "size": (1280, 800)},
}

# Targets and expected boxes mirror the JSON manifests beside the fixtures.
POSITIVE_TASKS: list[dict[str, Any]] = [
    {
        "id": "paint_save",
        "image": "paint",
        "target": "Save",
        "instruction": "Click the Save button",
        "bbox": [216, 82, 304, 120],
    },
    {
        "id": "paint_fill",
        "image": "paint",
        "target": "Fill",
        "instruction": "Click the Fill tool",
        "bbox": [24, 224, 120, 280],
    },
    {
        "id": "paint_text",
        "image": "paint",
        "target": "Text",
        "instruction": "Click the Text tool",
        "bbox": [24, 292, 120, 348],
    },
    {
        "id": "paint_clear",
        "image": "paint",
        "target": "Clear Canvas",
        "instruction": "Click the Clear Canvas button in the Colors panel",
        "bbox": [1000, 650, 1240, 700],
    },
    {
        "id": "dialog_save",
        "image": "dialog",
        "target": "Save",
        "instruction": 'Click the "Save" button',
        "bbox": [690, 490, 820, 546],
    },
    {
        "id": "dialog_cancel",
        "image": "dialog",
        "target": "Cancel",
        "instruction": 'Click the "Cancel" button',
        "bbox": [540, 490, 670, 546],
    },
    {
        "id": "settings_apply",
        "image": "settings",
        "target": "Apply",
        "instruction": 'Click the "Apply" button',
        "bbox": [780, 716, 920, 768],
    },
    {
        "id": "settings_reset",
        "image": "settings",
        "target": "Reset",
        "instruction": 'Click the "Reset" button',
        "bbox": [640, 716, 760, 768],
    },
    {
        "id": "settings_dark",
        "image": "settings",
        "target": "Dark",
        "instruction": 'Select the "Dark" theme',
        "bbox": [772, 332, 912, 376],
    },
]

NEGATIVE_TASKS: list[dict[str, Any]] = [
    {
        "id": "neg_paint_print",
        "image": "paint",
        "instruction": 'Click the "Print" button',
    },
    {
        "id": "neg_dialog_delete",
        "image": "dialog",
        "instruction": 'Click the "Delete" button',
    },
    {
        "id": "neg_settings_bluetooth",
        "image": "settings",
        "instruction": 'Click the "Bluetooth" tab',
    },
]

STAGES = ("prep_ms", "vision_ms", "prefill_ms", "decode_ms", "total_ms")
CALIBRATION_THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 3)


def _bbox_metrics(x: int | None, y: int | None, bbox: list[int]) -> dict[str, Any]:
    if x is None or y is None:
        return {"hit": False, "center_error_px": None}
    x1, y1, x2, y2 = bbox
    hit = x1 <= x <= x2 and y1 <= y <= y2
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    error = math.hypot(x - cx, y - cy)
    return {"hit": bool(hit), "center_error_px": round(error, 3)}


def _encode_jpeg(path: Path, quality: int = 92) -> bytes:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _gpu_clocks() -> dict[str, Any] | None:
    fields = [
        "clocks.sm",
        "clocks.mem",
        "power.draw",
        "temperature.gpu",
        "memory.used",
        "memory.total",
    ]
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=5).strip()
    except Exception:
        return None
    if not output:
        return None
    values = [part.strip() for part in output.splitlines()[0].split(",")]
    result: dict[str, Any] = {}
    for field, raw in zip(fields, values, strict=False):
        name = field.replace(".", "_").replace("-", "_")
        try:
            result[name] = float(raw)
        except ValueError:
            result[name] = raw
    return result


def _calibration(
    positives: list[dict[str, Any]], negatives: list[dict[str, Any]]
) -> dict[str, Any]:
    thresholds: list[dict[str, Any]] = []
    for threshold in CALIBRATION_THRESHOLDS:
        positive_hits = sum(
            1
            for case in positives
            if case["found_raw"]
            and case["confidence"] >= threshold
            and case["hit"]
        )
        positive_accepted = sum(
            1
            for case in positives
            if case["found_raw"] and case["confidence"] >= threshold
        )
        negative_false_accepts = sum(
            1
            for case in negatives
            if case["found_raw"] and case["confidence"] >= threshold
        )
        thresholds.append(
            {
                "threshold": threshold,
                "positive_hits": positive_hits,
                "positive_accepted": positive_accepted,
                "negative_false_accepts": negative_false_accepts,
            }
        )
    best = max(
        thresholds,
        key=lambda row: (
            row["positive_hits"],
            -row["negative_false_accepts"],
            row["threshold"],
        ),
    )
    return {
        "positives": [
            {
                "id": case["id"],
                "found_raw": case["found_raw"],
                "confidence": round(case["confidence"], 6),
                "hit": case["hit"],
            }
            for case in positives
        ],
        "negatives": [
            {
                "id": case["id"],
                "found_raw": case["found_raw"],
                "confidence": round(case["confidence"], 6),
            }
            for case in negatives
        ],
        "thresholds": thresholds,
        "recommended_threshold": best["threshold"],
    }


def run_ground_bench(
    *,
    model: str = "holo-0.8b",
    device: str = "auto",
    quantize: str = "none",
    cuda_graphs: bool = True,
    warmup: int = 3,
    repeats: int = 5,
    max_edge: int = 1280,
    fixtures_dir: Path | str | None = None,
) -> dict[str, Any]:
    from dexter_server.ground_runner import GroundRequest, GroundRunner  # noqa: PLC0415

    fixtures = (
        Path(fixtures_dir) if fixtures_dir is not None else default_fixtures_dir()
    )
    missing = [
        str(fixtures / spec["file"])
        for spec in IMAGE_SPECS.values()
        if not (fixtures / spec["file"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "ground-bench fixtures missing: "
            + ", ".join(missing)
            + f"; point --fixtures-dir or {FIXTURES_VARIABLE} at the screenshots"
        )

    jpegs = {
        key: _encode_jpeg(fixtures / spec["file"])
        for key, spec in IMAGE_SPECS.items()
    }
    clocks_before = _gpu_clocks()
    runner = GroundRunner.load(
        model=model,
        device=device,
        quantize=quantize,
        cuda_graphs=cuda_graphs,
    )
    actual_device = str(runner._grounder.device)
    cuda_active = actual_device.startswith("cuda")
    if cuda_active:
        import torch  # noqa: PLC0415

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    if warmup > 0:
        first = POSITIVE_TASKS[0]
        warm_req = GroundRequest(
            instruction=first["instruction"],
            image_jpeg=jpegs[first["image"]],
        )
        for _ in range(warmup):
            runner.run(warm_req)

    positives: list[dict[str, Any]] = []
    positive_samples: list[dict[str, Any]] = []
    for task in POSITIVE_TASKS:
        samples: list[dict[str, Any]] = []
        for repeat in range(max(1, repeats)):
            req = GroundRequest(
                instruction=task["instruction"],
                image_jpeg=jpegs[task["image"]],
            )
            started = time.perf_counter()
            result = runner.run(req)
            wall_ms = (time.perf_counter() - started) * 1000.0
            metrics = _bbox_metrics(result.x, result.y, task["bbox"])
            sample = {
                "repeat": repeat,
                "found": result.found,
                "x": result.x,
                "y": result.y,
                "norm": list(result.norm) if result.norm is not None else None,
                "confidence": result.confidence,
                "tokens": result.tokens,
                "reason": result.reason,
                "timings": result.timings,
                "wall_ms": round(wall_ms, 3),
                **metrics,
            }
            samples.append(sample)
            positive_samples.append(sample)
        first_sample = samples[0]
        positives.append(
            {
                "id": task["id"],
                "image": task["image"],
                "target": task["target"],
                "instruction": task["instruction"],
                "bbox": task["bbox"],
                "found_raw": bool(first_sample["found"]),
                "confidence": float(first_sample["confidence"]),
                "hit": bool(first_sample["hit"]),
                "center_error_px": first_sample["center_error_px"],
                "x": first_sample["x"],
                "y": first_sample["y"],
                "norm": first_sample["norm"],
                "tokens": first_sample["tokens"],
                "reason": first_sample["reason"],
                "samples": samples,
            }
        )

    negatives: list[dict[str, Any]] = []
    for task in NEGATIVE_TASKS:
        req = GroundRequest(
            instruction=task["instruction"],
            image_jpeg=jpegs[task["image"]],
        )
        result = runner.run(req)
        negatives.append(
            {
                "id": task["id"],
                "image": task["image"],
                "instruction": task["instruction"],
                "found_raw": bool(result.found),
                "confidence": float(result.confidence),
                "x": result.x,
                "y": result.y,
                "norm": list(result.norm) if result.norm is not None else None,
                "tokens": result.tokens,
                "reason": result.reason,
                "timings": result.timings,
            }
        )

    calibration = _calibration(positives, negatives)
    best_threshold = calibration["recommended_threshold"]
    negative_false_accepts_raw = sum(
        1 for case in negatives if case["found_raw"]
    )
    negative_false_accepts_threshold = sum(
        1
        for case in negatives
        if case["found_raw"] and case["confidence"] >= best_threshold
    )

    hits = sum(1 for case in positives if case["hit"])
    center_errors = [
        float(case["center_error_px"])
        for case in positives
        if case["center_error_px"] is not None
    ]
    summary: dict[str, Any] = {
        "hits": hits,
        "positive_total": len(positives),
        "hit_rate": round(hits / max(len(positives), 1), 4),
        "negative_total": len(negatives),
        "negative_false_accepts_raw": negative_false_accepts_raw,
        "recommended_threshold": best_threshold,
        "negative_false_accepts_at_threshold": negative_false_accepts_threshold,
        "mean_center_error_px": (
            round(statistics.fmean(center_errors), 3) if center_errors else None
        ),
        "missing_predictions": sum(
            1 for case in positives if case["center_error_px"] is None
        ),
    }
    for stage in STAGES:
        values = [
            float(sample["timings"].get(stage, 0.0))
            for sample in positive_samples
        ]
        summary[f"{stage}_p50"] = _percentile(values, 0.50)
        summary[f"{stage}_p95"] = _percentile(values, 0.95)

    peak_reserved_mb = None
    peak_allocated_mb = None
    if cuda_active:
        import torch  # noqa: PLC0415

        peak_reserved_mb = round(torch.cuda.max_memory_reserved() / 1048576, 1)
        peak_allocated_mb = round(torch.cuda.max_memory_allocated() / 1048576, 1)
    clocks_after = _gpu_clocks()

    report = {
        "kind": "ground_bench",
        "model": model,
        "device": actual_device,
        "quantize": quantize,
        "cuda_graphs_requested": bool(cuda_graphs),
        "graphs_active": bool(runner.graphs_active),
        "max_edge": int(max_edge),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "gpu_clocks_before": clocks_before,
        "gpu_clocks_after": clocks_after,
        "peak_memory_reserved_mb": peak_reserved_mb,
        "peak_memory_allocated_mb": peak_allocated_mb,
        "summary": summary,
        "positives": positives,
        "negatives": negatives,
        "calibration": calibration,
    }
    runner.sleep()
    return report


@click.command(name="ground-bench")
@click.option("--model", default="holo-0.8b", show_default=True)
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="Target torch device (auto selects cuda:0 when available, else cpu).",
)
@click.option(
    "--quantize",
    type=click.Choice(["none", "int8"], case_sensitive=False),
    default="none",
    show_default=True,
)
@click.option("--cuda-graphs/--no-cuda-graphs", default=True, show_default=True)
@click.option("--warmup", default=3, show_default=True, type=click.IntRange(0, 100))
@click.option("--repeats", default=5, show_default=True, type=click.IntRange(1, 1000))
@click.option("--max-edge", default=1280, show_default=True, type=click.IntRange(64, 8192))
@click.option(
    "--fixtures-dir",
    default=None,
    type=click.Path(path_type=Path),
    help=(
        "Directory of the benchmark screenshots "
        f"(default: ${FIXTURES_VARIABLE}, else {SCREENSHOT_DIR})."
    ),
)
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the full JSON report to this file.",
)
def main(
    model: str,
    device: str,
    quantize: str,
    cuda_graphs: bool,
    warmup: int,
    repeats: int,
    max_edge: int,
    fixtures_dir: Path | None,
    output: Path | None,
) -> None:
    report = run_ground_bench(
        model=model,
        device=device,
        quantize=quantize,
        cuda_graphs=cuda_graphs,
        warmup=warmup,
        repeats=repeats,
        max_edge=max_edge,
        fixtures_dir=fixtures_dir,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    click.echo(rendered)


if __name__ == "__main__":
    main()
