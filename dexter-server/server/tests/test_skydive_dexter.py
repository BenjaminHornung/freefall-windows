import json
import logging

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dexter_model.inference import PyTorchBackend, _CudaGraphPrefix
from dexter_model.policy import PointerHead
from dexter_model.prefix import PrefixBatch
from dexter_model.quantize import (
    QUANTIZE_MODES,
    Fp8W8A8Linear,
    Float8WeightOnlyLinear,
    detect_quantize_capabilities,
    estimate_model_memory_mb,
    normalize_quantize_mode,
    quantize_policy,
)
from dexter_server.bench import BenchReport, format_bench_report, run_synthetic_bench
from tests.test_gpu_turbo import ACTION_STATS, _make_policy_and_preprocessor


class _MiniPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vlm_proj = nn.Linear(256, 256, bias=False)
        self.vlm_mlp = nn.Linear(256, 256, bias=True)
        self.pointer_head = PointerHead(context_size=32, hidden_size=16)
        self.task_status_head = nn.Linear(256, 3)
        self.step_expert = nn.Linear(256, 256)
        self.state_proj = nn.Linear(5, 256)
        self.patch_embed = nn.Linear(16, 256)
        self.embed_tokens = nn.Linear(256, 256)
        self.lm_head = nn.Linear(256, 32)


def _make_graph_prefix(seq_len: int = 8, batch: int = 1, hidden: int = 16):
    return PrefixBatch(
        embs=torch.randn(
            batch, seq_len, hidden, device="cuda", dtype=torch.bfloat16
        ),
        pad_masks=torch.ones(
            batch, seq_len, device="cuda", dtype=torch.bool
        ),
        att_masks=torch.ones(
            batch, seq_len, device="cuda", dtype=torch.bool
        ),
        position_ids=torch.arange(seq_len, device="cuda", dtype=torch.long)
        .view(1, 1, seq_len)
        .expand(3, batch, seq_len)
        .contiguous(),
        is_unpadded_causal=True,
    )


@pytest.mark.parametrize("raw", ["fp8_w8a8", "FP8_W8A8", "w8a8", "fp8_scaled"])
def test_normalize_fp8_w8a8_aliases_and_registration(raw):
    assert normalize_quantize_mode(raw) == "fp8_w8a8"
    assert "fp8_w8a8" in QUANTIZE_MODES


def test_fp8_w8a8_cpu_falls_back_to_fp8_weight_only_and_keeps_heads():
    torch.manual_seed(0)
    policy = _MiniPolicy().to(dtype=torch.bfloat16)
    policy.pointer_head.use_fp32()
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_proj = policy.vlm_proj(x)
        ref_mlp = policy.vlm_mlp(x)

    summary = quantize_policy(policy, "fp8_w8a8")
    assert summary.mode == "fp8_w8a8"
    assert summary.backend == "pytorch"
    assert summary.quantized_layers == 2
    assert summary.skipped_layers >= 6
    assert summary.after_mb < summary.before_mb
    assert isinstance(policy.vlm_proj, Float8WeightOnlyLinear)
    assert isinstance(policy.vlm_mlp, Float8WeightOnlyLinear)
    assert not isinstance(policy.vlm_proj, Fp8W8A8Linear)
    assert isinstance(policy.pointer_head.query, nn.Linear)
    assert policy.pointer_head.query.weight.dtype == torch.float32
    for name in (
        "task_status_head",
        "step_expert",
        "state_proj",
        "patch_embed",
        "embed_tokens",
        "lm_head",
    ):
        assert isinstance(getattr(policy, name), nn.Linear)
    assert estimate_model_memory_mb(policy)["num_quantized_layers"] == 2.0

    with torch.inference_mode():
        y_proj = policy.vlm_proj(x)
        y_mlp = policy.vlm_mlp(x)
    assert y_proj.dtype == torch.bfloat16
    assert ((y_proj.float() - ref_proj.float()).norm() / ref_proj.float().norm()).item() < 0.1
    assert ((y_mlp.float() - ref_mlp.float()).norm() / ref_mlp.float().norm()).item() < 0.1


def test_fp8_w8a8_linear_cpu_fallback_matches_dense():
    torch.manual_seed(1)
    linear = nn.Linear(64, 32, bias=True).to(dtype=torch.bfloat16)
    x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = linear(x)
    quantized = Fp8W8A8Linear.from_linear(linear)
    assert quantized.weight_fp8_t.dtype == torch.float8_e4m3fn
    assert quantized.weight_fp8_t.shape == (64, 32)
    assert quantized.weight_fp8_t.stride(0) == 1
    assert quantized.weight_fp8_t.stride(1) == 64
    with torch.inference_mode():
        out = quantized(x)
    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.08


def test_detect_quantize_capabilities_reports_fp8_scaled_mm_available():
    cpu_caps = detect_quantize_capabilities("cpu")
    assert cpu_caps["fp8_scaled_mm_available"] is False
    if not torch.cuda.is_available():
        return
    caps = detect_quantize_capabilities("cuda:0")
    assert isinstance(caps["fp8_scaled_mm_available"], bool)
    capability = caps.get("compute_capability")
    if capability:
        major, minor = (int(part) for part in capability.split("."))
        if (major, minor) >= (8, 9):
            assert caps["fp8_scaled_mm_available"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_w8a8_linear_cuda_matches_bf16_with_scaled_mm():
    torch.manual_seed(2)
    linear = nn.Linear(256, 128, bias=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = linear(x)
    quantized = Fp8W8A8Linear.from_linear(linear)
    assert quantized.weight_fp8_t.dtype == torch.float8_e4m3fn
    assert quantized.weight_fp8_t.shape == (256, 128)
    assert quantized.weight_fp8_t.stride() == (1, 256)
    with torch.inference_mode():
        out = quantized(x)
    assert quantized._scaled_mm_ok is True
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.08
    assert (out.float() - ref.float()).abs().max().item() < 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_policy_fp8_w8a8_cuda_uses_scaled_mm_and_keeps_pointer_fp32():
    torch.manual_seed(3)
    policy = _MiniPolicy().to(device="cuda", dtype=torch.bfloat16)
    policy.pointer_head.use_fp32()
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_proj = policy.vlm_proj(x)
        ref_mlp = policy.vlm_mlp(x)

    summary = quantize_policy(policy, "fp8_w8a8")
    assert summary.backend == "pytorch"
    assert summary.quantized_layers == 2
    assert isinstance(policy.vlm_proj, Fp8W8A8Linear)
    assert isinstance(policy.vlm_mlp, Fp8W8A8Linear)
    assert policy.pointer_head.query.weight.dtype == torch.float32
    assert policy.pointer_head.query.weight.device.type == "cuda"
    assert isinstance(policy.task_status_head, nn.Linear)
    with torch.inference_mode():
        y_proj = policy.vlm_proj(x)
        y_mlp = policy.vlm_mlp(x)
    assert policy.vlm_proj._scaled_mm_ok is True
    assert ((y_proj.float() - ref_proj.float()).norm() / ref_proj.float().norm()).item() < 0.08
    assert ((y_mlp.float() - ref_mlp.float()).norm() / ref_mlp.float().norm()).item() < 0.08


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_prefix_replay_is_bit_exact_and_shape_keyed():
    torch.manual_seed(4)
    weight = nn.Parameter(
        torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    )

    def encode(prefix):
        out = F.linear(prefix.embs, weight).relu()
        out = out + prefix.position_ids.to(out.dtype).mean(dim=0).unsqueeze(-1)
        return out

    captures = []
    wrapped = _CudaGraphPrefix(
        encode, on_capture=lambda: captures.append(True)
    )
    p1 = _make_graph_prefix()
    with torch.inference_mode():
        expected1 = encode(p1)
        got1 = wrapped(p1)
    assert wrapped.is_active
    assert torch.equal(got1, expected1)
    assert len(captures) == 1

    p2 = _make_graph_prefix()
    p2.embs = torch.randn_like(p2.embs)
    with torch.inference_mode():
        expected2 = encode(p2)
        got2 = wrapped(p2)
    assert torch.equal(got2, expected2)
    assert torch.equal(got1, expected1)
    assert len(captures) == 1

    p3 = _make_graph_prefix(seq_len=12)
    with torch.inference_mode():
        expected3 = encode(p3)
        got3 = wrapped(p3)
    assert torch.equal(got3, expected3)
    assert len(captures) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_shape_mismatch_falls_back_eager_with_single_warning(caplog):
    torch.manual_seed(5)
    weight = nn.Parameter(
        torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    )

    def encode(prefix):
        return F.linear(prefix.embs, weight)

    wrapped = _CudaGraphPrefix(encode, max_entries=1)
    p1 = _make_graph_prefix(seq_len=8)
    with torch.inference_mode():
        assert torch.equal(wrapped(p1), encode(p1))
    p2 = _make_graph_prefix(seq_len=12)
    with caplog.at_level(logging.WARNING, logger="dexter_model.inference"):
        with torch.inference_mode():
            got_a = wrapped(p2)
            got_b = wrapped(p2)
    expected = encode(p2)
    assert torch.equal(got_a, expected)
    assert torch.equal(got_b, expected)
    assert wrapped.is_active
    warnings = [
        record
        for record in caplog.records
        if "CUDA graph cache is full" in record.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_prefix_falls_back_on_unsupported_op_logs_once(caplog):
    torch.manual_seed(6)
    weight = nn.Parameter(
        torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    )

    def guarded(prefix):
        out = F.linear(prefix.embs, weight)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("unsupported op during capture")
        return out

    failures = []
    wrapped = _CudaGraphPrefix(
        guarded, on_failure=lambda: failures.append(True)
    )
    prefix = _make_graph_prefix()
    with caplog.at_level(logging.WARNING, logger="dexter_model.inference"):
        with torch.inference_mode():
            expected = guarded(prefix)
            first = wrapped(prefix)
            second = wrapped(prefix)
    assert torch.equal(first, expected)
    assert torch.equal(second, expected)
    assert wrapped.is_active is False
    assert failures == [True]
    warnings = [
        record
        for record in caplog.records
        if "CUDA graph capture/replay failed" in record.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_backend_cuda_graphs_active_flag_capture_sleep_wake():
    policy, preprocessor = _make_policy_and_preprocessor("cuda")
    proj = policy.model.proj

    def prefix_encode(prefix):
        return F.linear(prefix.embs, proj.weight, proj.bias)

    policy.model.encode_prefix = prefix_encode
    backend = PyTorchBackend(policy, preprocessor, ACTION_STATS)
    assert backend.cuda_graphs_active is False
    assert backend.enable_cuda_graphs() is True
    prefix = _make_graph_prefix(batch=2, seq_len=4, hidden=4)
    prefix.embs = prefix.embs.float()
    with torch.inference_mode():
        expected = prefix_encode(prefix)
        got = backend.policy.model.encode_prefix(prefix)
    assert torch.equal(got, expected)
    assert backend.cuda_graphs_active is True

    assert backend.sleep() is True
    assert backend.cuda_graphs_active is False
    assert backend.wake() is True
    with torch.inference_mode():
        again = backend.policy.model.encode_prefix(prefix)
    assert torch.equal(again, expected)
    assert backend.cuda_graphs_active is True


def test_bench_report_exposes_cuda_graphs_active_field():
    report = BenchReport(
        mode="synthetic",
        device="cpu",
        dtype="float32",
        runs=1,
        warmup=0,
        jpeg_header_ms=0.0,
        jpeg_decode_ms=0.0,
        p50_ms=1.0,
        p95_ms=1.0,
        max_ms=1.0,
        vram_peak_mb=None,
    )
    assert report.cuda_graphs_active is False
    assert report.to_dict()["cuda_graphs_active"] is False
    cpu_report = run_synthetic_bench(
        device="cpu", dtype="fp32", runs=1, warmup=0, use_cuda_graphs=True
    )
    assert cpu_report.cuda_graphs_active is False
    payload = json.loads(format_bench_report(cpu_report, as_json=True))
    assert payload["cuda_graphs_active"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_synthetic_bench_captures_cuda_graph():
    report = run_synthetic_bench(
        device="cuda:0",
        dtype="bf16",
        runs=2,
        warmup=1,
        use_cuda_graphs=True,
    )
    assert report.cuda_graphs_active is True
    assert str(report.device).startswith("cuda")
    assert report.vram_peak_mb is not None

