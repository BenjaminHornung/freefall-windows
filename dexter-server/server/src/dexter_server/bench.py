from __future__ import annotations

import importlib
import importlib.util
import io
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

import dexter_model.episode as episode_module
import dexter_model.quantize as quantize_module
from dexter_model.cache import FrameDecodeCache, jpeg_content_key
from dexter_model.episode import (
    GridSpec,
    ImagePipeline,
    NativeFrameSpec,
    decode_jpeg_chw,
    resize_native,
)
from dexter_model.inference import (
    _capture_cuda_graph,
    configure_torch_backends,
    resolve_weight_dtype,
)
from dexter_model.quantize import (
    estimate_model_memory_mb,
    normalize_quantize_mode,
    quantize_policy,
)
from dexter_server.config import CAPTURE_SIZES, LANES
from dexter_server.gpu_slot import (
    SYSMEM_NOTE,
    ResidentSlot,
    VramBudget,
    lane_peak_estimates_mb,
)
from dexter_server.runner import (
    Fire,
    ModelRunner,
    accepts_keyword_argument,
    download_model_dir,
)
from dexter_server.session import read_jpeg_hw

log = logging.getLogger(__name__)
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
    quantize: str = "none"
    model_mem_before_mb: float | None = None
    model_mem_after_mb: float | None = None
    prep_cold_ms: float | None = None
    prep_stream_ms: float | None = None
    compile_active: bool = False
    nvjpeg_cuda: bool = False
    quantize_backend: str = "none"
    cuda_graphs_active: bool = False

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


def _measure_streaming_prep(
    jpegs: list[bytes],
    *,
    runs: int,
) -> tuple[float, float]:
    spec = NativeFrameSpec(
        factor=32,
        min_pixels=64 * 32 * 32,
        max_pixels=1366 * 768,
        fovea_crop_px=256,
        fovea_render_px=128,
    )
    pipeline = ImagePipeline.build(native=spec)
    state = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]])
    pairs = [(jpegs[i % len(jpegs)], jpegs[(i + 1) % len(jpegs)]) for i in range(max(runs, 1))]

    # Baseline: full-res decode of both frames + stack + full-res resize every step
    t_cold = time.perf_counter()
    for prev_jpg, curr_jpg in pairs:
        frames = [decode_jpeg_chw(prev_jpg), decode_jpeg_chw(curr_jpg)]
        _ = pipeline.build_image_inputs(torch.stack(frames), state)
    cold_ms = ((time.perf_counter() - t_cold) * 1000.0) / max(len(pairs), 1)

    # Optimized: FrameDecodeCache across sliding window + resize-before-stack
    cache = FrameDecodeCache(decode_maxsize=8, native_maxsize=8)
    for prev_jpg, curr_jpg in pairs[: min(2, len(pairs))]:
        keys = [jpeg_content_key(prev_jpg), jpeg_content_key(curr_jpg)]
        frames = [
            cache.get_decoded(prev_jpg, decode_jpeg_chw, key=keys[0]),
            cache.get_decoded(curr_jpg, decode_jpeg_chw, key=keys[1]),
        ]
        _ = pipeline.build_image_inputs_cached(frames, state, frame_keys=keys, cache=cache)

    t_stream = time.perf_counter()
    for prev_jpg, curr_jpg in pairs:
        keys = [jpeg_content_key(prev_jpg), jpeg_content_key(curr_jpg)]
        frames = [
            cache.get_decoded(prev_jpg, decode_jpeg_chw, key=keys[0]),
            cache.get_decoded(curr_jpg, decode_jpeg_chw, key=keys[1]),
        ]
        _ = pipeline.build_image_inputs_cached(frames, state, frame_keys=keys, cache=cache)
    stream_ms = ((time.perf_counter() - t_stream) * 1000.0) / max(len(pairs), 1)
    return round(cold_ms, 2), round(stream_ms, 2)


def run_synthetic_bench(
    *,
    device: str = "auto",
    dtype: str = "auto",
    runs: int = 20,
    warmup: int = 5,
    compile_model: bool = False,
    quantize: str | None = None,
    use_cuda_graphs: bool = False,
) -> BenchReport:
    resolved_device = resolve_bench_device(device)
    target = torch.device(resolved_device)
    weight_dtype = resolve_weight_dtype(dtype, target)
    configure_torch_backends(target)

    jpegs = _make_synthetic_jpegs()
    header_ms, decode_ms = _measure_jpeg_pipeline(jpegs[0], runs=max(runs, 1))
    prep_cold_ms, prep_stream_ms = _measure_streaming_prep(jpegs, runs=min(max(runs, 1), 6))

    # Representative Dexter-1 token projection + attention/MLP probe sized for quick CI execution
    seq_len = 512 if target.type == "cuda" else 64
    hidden = 1024 if target.type == "cuda" else 512
    block = torch.nn.Sequential(
        torch.nn.LayerNorm(hidden),
        torch.nn.Linear(hidden, hidden * 2, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(hidden * 2, hidden, bias=False),
    ).to(device=target, dtype=weight_dtype)
    block.eval()

    q_mode = normalize_quantize_mode(quantize)
    q_summary = quantize_policy(block, q_mode, skip_modules=())
    compile_active = False
    if compile_model:
        try:
            block = torch.compile(block, mode="reduce-overhead")
            compile_active = True
        except Exception as error:  # pragma: no cover - optional runtime compile
            log.warning("torch.compile unavailable, continuing uncompiled: %s", error)

    x = torch.randn(1, seq_len, hidden, device=target, dtype=weight_dtype)
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)

    def _eager_step() -> None:
        with torch.inference_mode():
            _ = block(x)

    for _ in range(warmup):
        _eager_step()
    if target.type == "cuda":
        torch.cuda.synchronize(target)

    cuda_graph = None
    cuda_graphs_active = False
    if use_cuda_graphs and target.type == "cuda":
        try:
            with torch.inference_mode():
                graph, _ = _capture_cuda_graph(
                    lambda: block(x), warmup_runs=2, device=target
                )
            cuda_graph = graph
            cuda_graphs_active = True
        except Exception as error:
            cuda_graph = None
            cuda_graphs_active = False
            try:
                torch.cuda.synchronize(target)
            except Exception:
                pass
            log.warning(
                "CUDA graph capture failed for synthetic bench, continuing eager: %s",
                error,
            )

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        if cuda_graph is not None:
            with torch.inference_mode():
                cuda_graph.replay()
        else:
            _eager_step()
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
        quantize=q_summary.mode,
        quantize_backend=q_summary.backend,
        model_mem_before_mb=round(q_summary.before_mb, 3),
        model_mem_after_mb=round(q_summary.after_mb, 3),
        prep_cold_ms=prep_cold_ms,
        prep_stream_ms=prep_stream_ms,
        compile_active=compile_active,
        nvjpeg_cuda=bool(target.type == "cuda" and _nvjpeg_cuda_available()),
        cuda_graphs_active=cuda_graphs_active,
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
    use_cuda_graphs: bool = False,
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
    if use_cuda_graphs:
        enable = getattr(runner.backend, "enable_cuda_graphs", None)
        if callable(enable):
            enable()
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
    q_sum = runner.backend.quantize_summary
    mem_now = estimate_model_memory_mb(runner.backend.policy.model)["total_mb"]
    cuda_graphs_active = bool(
        getattr(runner.backend, "cuda_graphs_active", False)
    )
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
        quantize=q_sum.mode if q_sum is not None else "none",
        quantize_backend=q_sum.backend if q_sum is not None else "none",
        model_mem_before_mb=round(q_sum.before_mb if q_sum is not None else mem_now, 1),
        model_mem_after_mb=round(q_sum.after_mb if q_sum is not None else mem_now, 1),
        compile_active=bool(getattr(runner.backend, "compile_active", compile_model)),
        nvjpeg_cuda=bool(
            getattr(runner.backend, "nvjpeg_active", False)
            or (target.type == "cuda" and _nvjpeg_cuda_available())
        ),
        cuda_graphs_active=cuda_graphs_active,
    )


def format_bench_report(report: BenchReport, *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report.to_dict(), indent=2)
    status = "OK" if report.within_budget else "OVER BUDGET"
    vram = f"{report.vram_peak_mb:.1f} MB" if report.vram_peak_mb is not None else "n/a (CPU)"
    extra = ""
    if report.model_mem_before_mb is not None and report.model_mem_after_mb is not None:
        extra += (
            f"\n  model weights: {report.model_mem_before_mb:.2f} -> "
            f"{report.model_mem_after_mb:.2f} MB (quantize={report.quantize})"
        )
    if report.prep_cold_ms is not None and report.prep_stream_ms is not None:
        extra += (
            f"\n  prep cold/cached: {report.prep_cold_ms:.2f} -> "
            f"{report.prep_stream_ms:.2f} ms"
        )
    return (
        f"dexter-server bench ({report.mode})\n"
        f"  device:       {report.device} (dtype={report.dtype}, "
        f"quantize={report.quantize}, "
        f"cuda_graphs={'active' if report.cuda_graphs_active else 'off'})\n"
        f"  jpeg header:  {report.jpeg_header_ms:.3f} ms\n"
        f"  jpeg decode:  {report.jpeg_decode_ms:.3f} ms\n"
        f"  step p50/p95: {report.p50_ms:.2f} / {report.p95_ms:.2f} ms (max {report.max_ms:.2f} ms)\n"
        f"  budget (7.5Hz): <= {report.budget_ms:.1f} ms [{status}]\n"
        f"  vram peak:    {vram}{extra}"
    )


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _probe_bool_attribute(obj: object, names: tuple[str, ...]) -> bool | None:
    for name in names:
        value = getattr(obj, name, None)
        if value is None:
            continue
        if isinstance(value, bool):
            return value
        if callable(value):
            try:
                return bool(value())
            except Exception:
                continue
    return None


_NVJPEG_AVAILABILITY_HINTS = ("available", "enabled", "supported", "ready")


def _probe_nvjpeg_module(module: object) -> bool | None:
    preferred = (
        "nvjpeg_cuda_available",
        "nvjpeg_available",
        "cuda_nvjpeg_available",
        "NVJPEG_CUDA_AVAILABLE",
        "_NVJPEG_CUDA_AVAILABLE",
        "HAS_NVJPEG",
        "HAS_NVJPEG_CUDA",
        "_HAS_NVJPEG_CUDA",
        "is_available",
        "cuda_available",
        "available",
    )
    discovered = tuple(
        name
        for name in dir(module)
        if "nvjpeg" in name.lower()
        and any(hint in name.lower() for hint in _NVJPEG_AVAILABILITY_HINTS)
    )
    names = tuple(dict.fromkeys((*preferred, *discovered)))
    return _probe_bool_attribute(module, names)


def _nvjpeg_cuda_available() -> bool:
    modules: list[object] = [episode_module]
    for module_name in (
        "dexter_model.nvjpeg",
        "dexter_model.jpeg",
        "dexter_model.jpeg_decode",
    ):
        try:
            modules.append(importlib.import_module(module_name))
        except Exception:
            continue
    for module in modules:
        probe = _probe_nvjpeg_module(module)
        if probe is not None:
            return bool(probe and torch.cuda.is_available())
    if not torch.cuda.is_available():
        return False
    if accepts_keyword_argument(decode_jpeg_chw, "device"):
        return True
    return any(_module_available(name) for name in ("nvjpeg", "pynvjpeg"))


def _quantize_capabilities(device: str) -> object:
    detector = getattr(quantize_module, "detect_quantize_capabilities", None)
    if not callable(detector):
        return None
    for arguments in ((device,), ()):
        try:
            return detector(*arguments)
        except TypeError:
            continue
        except Exception:
            return None
    return None


def _capabilities_mapping(capabilities: object) -> dict[str, Any]:
    if isinstance(capabilities, dict):
        return capabilities
    if capabilities is None:
        return {}
    to_dict = getattr(capabilities, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:
            data = None
        if isinstance(data, dict):
            return data
    data = getattr(capabilities, "__dict__", None)
    if isinstance(data, dict):
        return {key: value for key, value in data.items() if not key.startswith("_")}
    return {}


def _fallback_quantize_modes() -> list[str]:
    modes = list(quantize_module.QUANTIZE_MODES)
    try:
        normalize_quantize_mode("nvfp4")
    except Exception:
        pass
    else:
        if "nvfp4" not in modes:
            modes.append("nvfp4")
    return list(dict.fromkeys(modes))


def _supported_quantize_modes(capabilities: object) -> list[str]:
    mapping = _capabilities_mapping(capabilities)
    for key in (
        "supported_modes",
        "supported_quantize_modes",
        "available_modes",
        "modes",
    ):
        value = mapping.get(key)
        if isinstance(value, (list, tuple, set, frozenset)):
            modes = [str(mode).strip().lower() for mode in value if str(mode).strip()]
            if modes:
                return list(dict.fromkeys(modes))
    if isinstance(capabilities, (list, tuple, set, frozenset)):
        modes = [
            str(mode).strip().lower()
            for mode in capabilities
            if str(mode).strip()
        ]
        if modes:
            return list(dict.fromkeys(modes))
    if mapping:
        known_modes = (*quantize_module.QUANTIZE_MODES, "nvfp4")
        enabled = [mode for mode in known_modes if mapping.get(mode) is True]
        if enabled:
            return list(dict.fromkeys(enabled))
    return _fallback_quantize_modes()


def collect_doctor_report(
    device: str = "auto", *, run_probe: bool = True
) -> dict[str, Any]:
    resolved_device = resolve_bench_device(device)
    target = torch.device(resolved_device)
    cuda_available = bool(torch.cuda.is_available())
    cuda_version = getattr(torch.version, "cuda", None)

    gpu_name: str | None = None
    compute_capability: str | None = None
    vram_total_mb: float | None = None
    vram_allocated_mb: float | None = None
    vram_free_mb: float | None = None
    if cuda_available:
        device_index: int | None = None
        try:
            device_index = (
                target.index
                if target.type == "cuda" and target.index is not None
                else torch.cuda.current_device()
            )
            properties = torch.cuda.get_device_properties(device_index)
            gpu_name = str(properties.name)
            compute_capability = f"{properties.major}.{properties.minor}"
            vram_total_mb = round(properties.total_memory / (1024 * 1024), 1)
        except Exception:
            device_index = None
        try:
            index = (
                device_index
                if device_index is not None
                else torch.cuda.current_device()
            )
            vram_allocated_mb = round(
                torch.cuda.memory_allocated(index) / (1024 * 1024), 1
            )
        except Exception:
            pass
        try:
            index = (
                device_index
                if device_index is not None
                else torch.cuda.current_device()
            )
            free_bytes, _ = torch.cuda.mem_get_info(index)
            vram_free_mb = round(free_bytes / (1024 * 1024), 1)
        except Exception:
            pass

    bf16_supported = False
    if cuda_available:
        probe = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(probe):
            try:
                bf16_supported = bool(probe())
            except Exception:
                bf16_supported = False

    capabilities = _quantize_capabilities(resolved_device)
    capability_map = _capabilities_mapping(capabilities)
    torchao_available = capability_map.get("torchao_available")
    if not isinstance(torchao_available, bool):
        torchao_available = (
            os.environ.get("DEXTER_DISABLE_TORCHAO", "").lower()
            not in ("1", "true", "yes")
            and _module_available("torchao")
        )
    triton_available = _module_available("triton")
    supported_modes = _supported_quantize_modes(capabilities)

    budget = VramBudget.resolve(vram_total_mb)
    slot = ResidentSlot(cap_mb=budget.cap_mb, lanes=LANES, device=resolved_device)
    health = slot.health()

    report: dict[str, Any] = {
        "device": resolved_device,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "compute_capability": compute_capability,
        "vram_total_mb": vram_total_mb,
        "vram_allocated_mb": vram_allocated_mb,
        "vram_free_mb": vram_free_mb,
        "vram_cap_mb": health["vram"]["cap_mb"],
        "resident_lane": health["resident"],
        "reserved_mb": health["vram"]["reserved_mb"],
        "free_mb": health["vram"]["free_mb"],
        "graphs_active": health["graphs_active"],
        "lane_peak_estimates_mb": lane_peak_estimates_mb(LANES),
        "vram_note": SYSMEM_NOTE,
        "bf16_supported": bf16_supported,
        "torchao_available": torchao_available,
        "triton_available": triton_available,
        "nvjpeg_cuda_available": _nvjpeg_cuda_available(),
        "supported_quantize_modes": supported_modes,
        "p50_ms": None,
        "p95_ms": None,
        "within_budget": None,
    }
    if run_probe:
        try:
            probe_report = run_synthetic_bench(
                device=resolved_device, runs=3, warmup=1
            )
        except Exception as error:
            report["probe_error"] = str(error)
        else:
            report["p50_ms"] = probe_report.p50_ms
            report["p95_ms"] = probe_report.p95_ms
            report["within_budget"] = probe_report.within_budget
    return report


def format_doctor_report(report: dict[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, indent=2)

    def shown(value: Any, unit: str = "") -> str:
        if value is None:
            return "n/a"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.1f}{unit}"
        return f"{value}{unit}"

    torch_line = report["torch_version"]
    if report.get("cuda_version"):
        torch_line += f" (CUDA {report['cuda_version']})"
    gpu = report.get("gpu_name") or "n/a"
    if report.get("compute_capability"):
        gpu += f" (compute capability {report['compute_capability']})"
    vram_line = ", ".join(
        (
            f"total {shown(report.get('vram_total_mb'), ' MB')}",
            f"allocated {shown(report.get('vram_allocated_mb'), ' MB')}",
            f"free {shown(report.get('vram_free_mb'), ' MB')}",
        )
    )
    if report.get("p50_ms") is None:
        probe_line = "skipped"
    else:
        status = "OK" if report.get("within_budget") else "OVER BUDGET"
        probe_line = (
            f"p50 {report['p50_ms']:.2f} ms, p95 {report['p95_ms']:.2f} ms "
            f"[{status}]"
        )
    graphs_line = (
        ", ".join(
            f"{lane}={'on' if active else 'off'}"
            for lane, active in report.get("graphs_active", {}).items()
        )
        or "n/a"
    )
    peaks_line = (
        ", ".join(
            f"{lane}={peak if peak is not None else 'n/a'} MB"
            for lane, peak in report.get("lane_peak_estimates_mb", {}).items()
        )
        or "n/a"
    )
    rows = (
        ("device", report["device"]),
        ("torch", torch_line),
        ("cuda available", shown(report["cuda_available"])),
        ("GPU", gpu),
        ("VRAM", vram_line),
        ("VRAM cap", shown(report.get("vram_cap_mb"), " MB")),
        ("resident lane", report.get("resident_lane") or "none"),
        ("VRAM reserved", shown(report.get("reserved_mb"), " MB")),
        ("VRAM free in cap", shown(report.get("free_mb"), " MB")),
        ("cuda graphs", graphs_line),
        ("lane peaks", peaks_line),
        ("bf16 supported", shown(report["bf16_supported"])),
        ("torchao available", shown(report["torchao_available"])),
        ("triton available", shown(report["triton_available"])),
        ("nvjpeg cuda available", shown(report["nvjpeg_cuda_available"])),
        ("quantize modes", ", ".join(report["supported_quantize_modes"])),
        ("latency probe", probe_line),
        ("vram advice", report.get("vram_note") or "n/a"),
    )
    width = max(len(label) for label, _ in rows)
    lines = ["dexter-server doctor"]
    lines.extend(f"  {label:<{width}}  {value}" for label, value in rows)
    if report.get("probe_error"):
        lines.append(f"  {'probe error':<{width}}  {report['probe_error']}")
    return "\n".join(lines)
