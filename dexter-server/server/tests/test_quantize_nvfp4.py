import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dexter_model import quantize as quantize_mod
from dexter_model.quantize import (
    DEFAULT_SKIP_MODULES,
    QUANTIZE_MODES,
    Nvfp4WeightOnlyLinear,
    detect_quantize_capabilities,
    estimate_model_memory_mb,
    normalize_quantize_mode,
    quantize_policy,
)


@pytest.mark.parametrize("raw", ["nvfp4", "NVFP4", " fp4 ", "w4a4", "mxfp4"])
def test_normalize_quantize_mode_nvfp4_aliases(raw):
    assert normalize_quantize_mode(raw) == "nvfp4"


def test_nvfp4_weight_only_linear_reconstructs_gaussian_linear():
    torch.manual_seed(0)
    linear = nn.Linear(256, 128, bias=True)
    x = torch.randn(4, 256)
    with torch.inference_mode():
        y_ref = linear(x)

    quantized = Nvfp4WeightOnlyLinear.from_linear(linear)
    assert quantized.in_features == 256
    assert quantized.out_features == 128
    assert quantized.padded_in_features == 256
    assert quantized.block_size == 16
    assert quantized.weight_packed.dtype == torch.uint8
    assert quantized.weight_packed.shape == (128, 128)
    assert quantized.block_scale.shape == (128, 16)
    assert quantized.block_scale.dtype in (
        torch.float8_e4m3fn,
        torch.float16,
        torch.bfloat16,
    )
    assert quantized.tensor_scale.dtype == torch.float32
    assert quantized.tensor_scale.numel() == 1

    weight_ref = linear.weight.detach().to(torch.float32)
    weight_dq = quantized.dequantize_weight(torch.float32)
    weight_rel_err = ((weight_dq - weight_ref).norm() / weight_ref.norm()).item()
    assert weight_rel_err < 0.15

    with torch.inference_mode():
        y_quantized = quantized(x)
    assert y_quantized.shape == y_ref.shape
    output_rel_err = ((y_quantized - y_ref).norm() / y_ref.norm()).item()
    assert output_rel_err < 0.15


def test_nvfp4_pads_non_multiple_of_16_and_preserves_bias():
    torch.manual_seed(1)
    linear = nn.Linear(50, 32, bias=True)
    x = torch.randn(3, 5, 50)
    with torch.inference_mode():
        y_ref = linear(x)

    quantized = Nvfp4WeightOnlyLinear.from_linear(linear)
    assert quantized.in_features == 50
    assert quantized.out_features == 32
    assert quantized.padded_in_features == 64
    assert quantized.block_size == 16
    assert quantized.weight_packed.shape == (32, 32)
    assert quantized.block_scale.shape == (32, 4)
    assert quantized.bias is not None
    assert torch.equal(quantized.bias, linear.bias.detach())

    with torch.inference_mode():
        y_quantized = quantized(x)
        expected = torch.nn.functional.linear(
            x, quantized.dequantize_weight(x.dtype), quantized.bias
        )
    assert y_quantized.shape == (3, 5, 32)
    assert y_quantized.shape == y_ref.shape
    assert torch.equal(y_quantized, expected)
    rel_err = ((y_quantized - y_ref).norm() / y_ref.norm()).item()
    assert rel_err < 0.15


@pytest.mark.parametrize(
    ("dtype", "min_reduction"),
    [(torch.float32, 0.50), (torch.bfloat16, 0.35)],
)
def test_nvfp4_weight_memory_reduction(dtype, min_reduction):
    torch.manual_seed(2)
    linear = nn.Linear(1024, 512, bias=False).to(dtype=dtype)
    before_mb = estimate_model_memory_mb(linear)["total_mb"]
    quantized = Nvfp4WeightOnlyLinear.from_linear(linear)
    model = nn.Sequential(quantized)
    memory = estimate_model_memory_mb(model)
    assert memory["total_mb"] < before_mb * (1.0 - min_reduction)
    assert memory["num_quantized_layers"] == 1.0


class _MiniPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vlm_proj = nn.Linear(64, 64, bias=True)
        self.vlm_mlp = nn.Linear(64, 64, bias=True)
        self.pointer_head = nn.Linear(64, 64)
        self.task_status_head = nn.Linear(64, 3)
        self.step_expert = nn.Linear(64, 64)
        self.state_proj = nn.Linear(5, 64)
        self.patch_embed = nn.Linear(16, 64)
        self.embed_tokens = nn.Linear(64, 64)
        self.lm_head = nn.Linear(64, 32)


def test_quantize_policy_nvfp4_on_cpu_skips_sensitive_layers():
    torch.manual_seed(3)
    policy = _MiniPolicy()
    x = torch.randn(2, 64)
    with torch.inference_mode():
        y_ref = policy.vlm_proj(x)

    summary = quantize_policy(policy, "nvfp4")
    assert summary.mode == "nvfp4"
    assert summary.backend == "pytorch"
    assert summary.quantized_layers == 2
    assert summary.skipped_layers == len(DEFAULT_SKIP_MODULES)
    assert summary.after_mb < summary.before_mb
    assert isinstance(policy.vlm_proj, Nvfp4WeightOnlyLinear)
    assert isinstance(policy.vlm_mlp, Nvfp4WeightOnlyLinear)
    for name in DEFAULT_SKIP_MODULES:
        assert isinstance(getattr(policy, name), nn.Linear)

    with torch.inference_mode():
        y_quantized = policy.vlm_proj(x)
    assert y_quantized.shape == y_ref.shape
    rel_err = ((y_quantized - y_ref).norm() / y_ref.norm()).item()
    assert rel_err < 0.15
    assert estimate_model_memory_mb(policy)["num_quantized_layers"] == 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_quantize_policy_nvfp4_on_cuda_bf16_fallbacks(monkeypatch):
    torch.manual_seed(4)
    monkeypatch.delenv("DEXTER_DISABLE_TORCHAO", raising=False)
    monkeypatch.setattr(quantize_mod, "_find_torchao_nvfp4_config", lambda: None)
    model = nn.Sequential(nn.Linear(128, 64, bias=True)).to(
        device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(2, 7, 128, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        y_ref = model(x)

    summary = quantize_policy(model, "nvfp4", skip_modules=())
    assert summary.mode == "nvfp4"
    assert summary.backend == "pytorch"
    assert summary.quantized_layers == 1
    assert summary.after_mb < summary.before_mb
    assert isinstance(model[0], Nvfp4WeightOnlyLinear)
    with torch.inference_mode():
        y_quantized = model(x)
    assert y_quantized.shape == y_ref.shape
    assert y_quantized.dtype == torch.bfloat16
    rel_err = (
        (y_quantized.float() - y_ref.float()).norm() / y_ref.float().norm()
    ).item()
    assert rel_err < 0.15

    monkeypatch.setenv("DEXTER_DISABLE_TORCHAO", "1")
    model_disabled = nn.Sequential(nn.Linear(128, 64, bias=True)).to(
        device="cuda", dtype=torch.bfloat16
    )
    summary_disabled = quantize_policy(model_disabled, "nvfp4", skip_modules=())
    assert summary_disabled.backend == "pytorch"
    assert isinstance(model_disabled[0], Nvfp4WeightOnlyLinear)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_quantize_policy_nvfp4_falls_back_if_torchao_quantize_raises(monkeypatch):
    calls = []

    def _partial_then_fail(policy, config, *, filter_fn=None):
        calls.append(filter_fn)
        policy[0] = nn.Identity()
        raise RuntimeError("torchao NVFP4 kernel unavailable")

    monkeypatch.setattr(
        quantize_mod, "_try_torchao_config", lambda mode, group_size: (_partial_then_fail, object())
    )
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(64, 32, bias=True)).to(
        device="cuda", dtype=torch.bfloat16
    )
    summary = quantize_policy(model, "nvfp4", skip_modules=())
    assert calls
    assert summary.backend == "pytorch"
    assert summary.quantized_layers == 1
    assert isinstance(model[0], Nvfp4WeightOnlyLinear)
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert model(x).shape == (2, 32)


def test_try_torchao_nvfp4_gated_by_blackwell_and_probes_config(monkeypatch):
    fake_root = types.ModuleType("torchao")
    fake_quantization = types.ModuleType("torchao.quantization")

    class _FakeConfig:
        pass

    fake_quantization.NVFP4WeightOnlyConfig = _FakeConfig
    fake_quantization.quantize_ = lambda *args, **kwargs: None
    fake_root.quantization = fake_quantization
    monkeypatch.setitem(sys.modules, "torchao", fake_root)
    monkeypatch.setitem(sys.modules, "torchao.quantization", fake_quantization)
    monkeypatch.delenv("DEXTER_DISABLE_TORCHAO", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    assert quantize_mod._try_torchao_config("nvfp4", 16) is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 0))
    pair = quantize_mod._try_torchao_config("nvfp4", 16)
    assert pair is not None
    quantize_fn, config = pair
    assert quantize_fn is fake_quantization.quantize_
    assert isinstance(config, _FakeConfig)

    monkeypatch.delattr(fake_quantization, "NVFP4WeightOnlyConfig")
    assert quantize_mod._try_torchao_config("nvfp4", 16) is None

    monkeypatch.setattr(
        fake_quantization, "NVFP4WeightOnlyConfig", _FakeConfig, raising=False
    )
    monkeypatch.setenv("DEXTER_DISABLE_TORCHAO", "1")
    assert quantize_mod._try_torchao_config("nvfp4", 16) is None


def test_detect_quantize_capabilities_cpu_and_current_device():
    cpu_caps = detect_quantize_capabilities("cpu")
    assert cpu_caps["device"] == "cpu"
    assert isinstance(cpu_caps["cuda_available"], bool)
    assert cpu_caps["compute_capability"] is None
    assert isinstance(cpu_caps["torchao_available"], bool)
    assert cpu_caps["nvfp4_hw_capable"] is False
    assert cpu_caps["nvfp4_torchao_available"] is False
    assert cpu_caps["supported_modes"] == list(QUANTIZE_MODES)
    assert "nvfp4" in cpu_caps["supported_modes"]
    assert cpu_caps["recommended_mode"] == "none"

    caps = detect_quantize_capabilities()
    assert isinstance(caps["device"], str)
    assert isinstance(caps["cuda_available"], bool)
    assert isinstance(caps["torchao_available"], bool)
    assert isinstance(caps["nvfp4_hw_capable"], bool)
    assert isinstance(caps["nvfp4_torchao_available"], bool)
    assert caps["supported_modes"] == list(QUANTIZE_MODES)
    assert caps["recommended_mode"] in ("nvfp4", "int8", "none")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        assert caps["compute_capability"] == f"{major}.{minor}"
        assert caps["nvfp4_hw_capable"] is ((major, minor) >= (10, 0))
    else:
        assert caps["compute_capability"] is None
        assert caps["nvfp4_hw_capable"] is False
    if caps["nvfp4_torchao_available"]:
        assert caps["recommended_mode"] == "nvfp4"


def test_detect_quantize_capabilities_recommendations(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(quantize_mod, "_cuda_compute_capability", lambda device=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=6 * 1024**3),
    )
    monkeypatch.setattr(quantize_mod, "_torchao_available", lambda: False)
    caps = detect_quantize_capabilities("cuda:0")
    assert caps["compute_capability"] == "12.0"
    assert caps["nvfp4_hw_capable"] is True
    assert caps["nvfp4_torchao_available"] is False
    assert caps["recommended_mode"] == "int8"

    monkeypatch.setattr(quantize_mod, "_torchao_available", lambda: True)
    monkeypatch.setattr(
        quantize_mod,
        "_find_torchao_nvfp4_config",
        lambda: (lambda *args, **kwargs: None, object()),
    )
    caps = detect_quantize_capabilities("cuda:0")
    assert caps["nvfp4_torchao_available"] is True
    assert caps["recommended_mode"] == "nvfp4"

    monkeypatch.setattr(quantize_mod, "_torchao_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=24 * 1024**3),
    )
    caps = detect_quantize_capabilities("cuda:0")
    assert caps["nvfp4_torchao_available"] is False
    assert caps["recommended_mode"] == "none"
