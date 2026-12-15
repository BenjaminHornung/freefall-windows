from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from dexter_model.episode import decode_jpeg_chw
from dexter_model.inference import configure_torch_backends, resolve_weight_dtype
from dexter_server.config import CAPTURE_SIZES
from dexter_server.runner import Fire, ModelRunner, download_model_dir
from dexter_server.session import read_jpeg_hw

STEP_BUDGET_MS = 133.0


@dataclass(frozen=True)
class BenchReport:
    mode: str
    device: str
    dtype: str
    runs: int
    warmup: int
    jpeg_header_ms: float
    jpeg_decode_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    vram_peak_mb: float | None
    budget_ms: float = STEP_BUDGET_MS

    @property
    def within_budget(self) -> bool:
        return self.p95_ms <= self.budget_ms

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["within_budget"] = self.within_budget
        return data


def resolve_bench_device(device: str) -> str:
    if device.strip().lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def _make_synthetic_jpegs(width: int = 1366, height: int = 768) -> list[bytes]:
    rng = np.random.default_rng(7)
    frames: list[bytes] = []
    for _ in range(2):
        arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=85)
        frames.append(buf.getvalue())
    return frames


def _percentiles(samples_ms: list[float]) -> tuple[float, float, float]:
    ordered = sorted(samples_ms)
    if not ordered:
        return 0.0, 0.0, 0.0
    mid = ordered[len(ordered) // 2]
    p95_idx = min(len(ordered) - 1, int(len(ordered) * 0.95))
    return round(mid, 2), round(ordered[p95_idx], 2), round(ordered[-1], 2)


def _measure_jpeg_pipeline(jpeg_bytes: bytes, runs: int) -> tuple[float, float]:
    t0 = time.perf_counter()
    for _ in range(runs):
        read_jpeg_hw(jpeg_bytes)
    header_ms = ((time.perf_counter() - t0) * 1000.0) / max(runs, 1)

    t1 = time.perf_counter()
    for _ in range(runs):
        decode_jpeg_chw(jpeg_bytes)
    decode_ms = ((time.perf_counter() - t1) * 1000.0) / max(runs, 1)
    return round(header_ms, 3), round(decode_ms, 3)


def run_synthetic_bench(
    *,
    device: str = "auto",
    dtype: str = "auto",
    runs: int = 20,
    warmup: int = 5,
) -> BenchReport:
    resolved_device = resolve_bench_device(device)
    target = torch.device(resolved_device)
    weight_dtype = resolve_weight_dtype(dtype, target)
    configure_torch_backends(target)

    jpegs = _make_synthetic_jpegs()
    header_ms, decode_ms = _measure_jpeg_pipeline(jpegs[0], runs=max(runs, 1))

    # Representative Dexter-1 token projection + attention/MLP probe sized for quick CI execution
    seq_len = 512 if target.type == "cuda" else 64
    hidden = 1024 if target.type == "cuda" else 256
    block = torch.nn.Sequential(
        torch.nn.LayerNorm(hidden),
        torch.nn.Linear(hidden, hidden * 2, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(hidden * 2, hidden, bias=False),
    ).to(device=target, dtype=weight_dtype)
    block.eval()

    x = torch.randn(1, seq_len, hidden, device=target, dtype=weight_dtype)
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)

    def _step() -> None:
        with torch.inference_mode():
            _ = block(x)

    for _ in range(warmup):
        _step()
    if target.type == "cuda":
        torch.cuda.synchronize(target)

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _step()
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    vram_peak = (
        round(torch.cuda.max_memory_allocated(target) / (1024 * 1024), 1)
        if target.type == "cuda"
        else None
    )
    p50_ms, p95_ms, max_ms = _percentiles(samples_ms)
    return BenchReport(
        mode="synthetic",
        device=resolved_device,
        dtype=str(weight_dtype).replace("torch.", ""),
        runs=runs,
        warmup=warmup,
        jpeg_header_ms=header_ms,
        jpeg_decode_ms=decode_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        max_ms=max_ms,
        vram_peak_mb=vram_peak,
    )


def run_model_bench(
    *,
    model_dir: Path | None = None,
    device: str = "auto",
    dtype: str = "auto",
    runs: int = 20,
    warmup: int = 5,
    compile_model: bool = False,
    quantize: str | None = None,
) -> BenchReport:
    resolved_device = resolve_bench_device(device)
    target = torch.device(resolved_device)
    weight_dtype = resolve_weight_dtype(dtype, target)
    root = model_dir if model_dir is not None else download_model_dir()
    runner = ModelRunner.load(
        root,
        resolved_device,
        CAPTURE_SIZES,
        dtype=weight_dtype,
        compile_model=compile_model,
        quantize=None if quantize in (None, "none") else quantize,
    )
    jpegs = _make_synthetic_jpegs(1366, 768)
    header_ms, decode_ms = _measure_jpeg_pipeline(jpegs[0], runs=max(runs, 1))
    n_hist = runner.checkpoint.n_history_cursor_states
    dim = runner.checkpoint.action_dim
    states = [[0.5, 0.5] + [0.0] * (dim - 2) for _ in range(n_hist)]
    step_dt = 1.0 / max(runner.checkpoint.control_hz, 1)
    times = [i * step_dt for i in range(n_hist)]
    fire = Fire(
        jpegs=jpegs,
        states=states,
        times=times,
        instruction_start=times[-1],
        task="Click the OK button",
    )

    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)

    for _ in range(warmup):
        runner.run(fire)
    if target.type == "cuda":
        torch.cuda.synchronize(target)

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        runner.run(fire)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    vram_peak = (
        round(torch.cuda.max_memory_allocated(target) / (1024 * 1024), 1)
        if target.type == "cuda"
        else None
    )
    p50_ms, p95_ms, max_ms = _percentiles(samples_ms)
    return BenchReport(
        mode="checkpoint",
        device=resolved_device,
        dtype=str(weight_dtype).replace("torch.", ""),
        runs=runs,
        warmup=warmup,
        jpeg_header_ms=header_ms,
        jpeg_decode_ms=decode_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        max_ms=max_ms,
        vram_peak_mb=vram_peak,
    )


def format_bench_report(report: BenchReport, *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report.to_dict(), indent=2)
    status = "OK" if report.within_budget else "OVER BUDGET"
    vram = f"{report.vram_peak_mb:.1f} MB" if report.vram_peak_mb is not None else "n/a (CPU)"
    return (
        f"dexter-server bench ({report.mode})\n"
        f"  device:       {report.device} (dtype={report.dtype})\n"
        f"  jpeg header:  {report.jpeg_header_ms:.3f} ms\n"
        f"  jpeg decode:  {report.jpeg_decode_ms:.3f} ms\n"
        f"  step p50/p95: {report.p50_ms:.2f} / {report.p95_ms:.2f} ms (max {report.max_ms:.2f} ms)\n"
        f"  budget (7.5Hz): <= {report.budget_ms:.1f} ms [{status}]\n"
        f"  vram peak:    {vram}"
    )
