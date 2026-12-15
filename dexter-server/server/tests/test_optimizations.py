import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from PIL import Image

import torch.nn as nn

from dexter_model import prefix as prefix_mod
from dexter_model.cache import (
    FrameDecodeCache,
    PromptTokenCache,
    VisionEmbedCache,
    jpeg_content_key,
)
from dexter_model.episode import IMAGE_KEY, ImagePipeline, NativeFrameSpec, decode_jpeg_chw
from dexter_model.inference import (
    action_stats_tensors,
    resolve_weight_dtype,
    unnormalize_action,
)
from dexter_model.policy import PointerHead
from dexter_model.quantize import (
    Float8WeightOnlyLinear,
    Int4WeightOnlyLinear,
    Int8WeightOnlyLinear,
    estimate_model_memory_mb,
    quantize_policy,
)
from dexter_server import server as cli
from dexter_server.session import read_jpeg_hw


def _encode_jpeg(width: int, height: int, *, mode: str = "RGB", progressive: bool = False, seed: int = 123) -> bytes:
    rng = np.random.default_rng(seed)
    if mode == "L":
        arr = rng.integers(0, 256, (height, width), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="JPEG", quality=92, progressive=progressive)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("wh", "mode", "progressive"),
    [
        ((1366, 768), "RGB", False),
        ((1280, 800), "RGB", True),
        ((320, 240), "L", False),
    ],
)
def test_read_jpeg_hw_matches_pil_without_full_decode(wh, mode, progressive):
    w, h = wh
    raw = _encode_jpeg(w, h, mode=mode, progressive=progressive)
    assert read_jpeg_hw(raw) == (h, w)


def test_read_jpeg_hw_rejects_non_jpeg():
    with pytest.raises(ValueError, match="no JPEG"):
        read_jpeg_hw(b"PNG\r\n\x1a\nnot-a-jpeg")


def test_decode_jpeg_chw_matches_pil_and_handles_invalid():
    raw = _encode_jpeg(96, 64)
    fast = decode_jpeg_chw(raw)
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as img:
        pil = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).contiguous()
    assert fast.shape == (3, 64, 96)
    assert fast.dtype == torch.uint8
    assert fast.is_contiguous()
    assert int((fast.to(torch.int16) - pil.to(torch.int16)).abs().max().item()) <= 2

    with pytest.raises(ValueError, match="no JPEG"):
        decode_jpeg_chw(b"")
    with pytest.raises(ValueError, match="no JPEG"):
        decode_jpeg_chw(b"definitely-not-jpeg")


def test_resolve_weight_dtype_cpu_and_cuda(monkeypatch):
    assert resolve_weight_dtype("auto", "cpu") == torch.float32
    assert resolve_weight_dtype("bf16", "cpu") == torch.bfloat16
    assert resolve_weight_dtype("fp16", "cpu") == torch.float16
    assert resolve_weight_dtype("fp32", "cpu") == torch.float32

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_weight_dtype("auto", "cuda:0") == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_weight_dtype("auto", "cuda:0") == torch.float16

    with pytest.raises(ValueError, match="unsupported dtype"):
        resolve_weight_dtype("int4", "cpu")


def test_supports_flash_attention_guards_cpu_and_rocm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda: (_ for _ in ()).throw(AssertionError("should not query CUDA when unavailable")),
    )
    assert prefix_mod.supports_flash_attention() is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prefix_mod, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.version, "hip", "6.2.41134", raising=False)
    assert prefix_mod.supports_flash_attention() is False

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert prefix_mod.supports_flash_attention() is True


def test_pointer_head_stays_fp32_after_bf16_cast():
    head = PointerHead(context_size=32, hidden_size=16)
    head.to(dtype=torch.bfloat16)
    assert head.query.weight.dtype == torch.bfloat16
    head.use_fp32()
    assert head.fp32 is True
    assert head.query.weight.dtype == torch.float32
    assert head.key.weight.dtype == torch.float32
    assert head.prompt_query.weight.dtype == torch.float32


def test_action_stats_tensors_cached_and_invalidated():
    stats = {"mean": [0.5, 0.5, 0.0, 0.0, 0.0], "std": [0.5, 0.5, 1.0, 1.0, 1.0]}
    m1, s1 = action_stats_tensors(stats, "cpu", torch.float32)
    m2, s2 = action_stats_tensors(stats, "cpu", torch.float32)
    assert m1 is m2
    assert s1 is s2

    x = torch.tensor([[0.2, -0.4, 0.1, 0.0, 0.5]])
    y = unnormalize_action(x, stats)
    assert torch.allclose(y, torch.tensor([[0.6, 0.3, 0.1, 0.0, 0.5]]))

    stats["mean"] = [0.5, 0.5, 1.0, 0.0, 0.0]
    m3, _ = action_stats_tensors(stats, "cpu", torch.float32)
    assert m3 is not m1
    assert float(m3[2].item()) == 1.0


def test_bench_synthetic_cli_outputs_valid_metrics():
    result = CliRunner().invoke(
        cli.main,
        ["bench", "--synthetic", "--device", "cpu", "--runs", "3", "--warmup", "1", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "synthetic"
    assert payload["device"] == "cpu"
    assert payload["dtype"] == "float32"
    assert payload["runs"] == 3
    assert payload["p50_ms"] >= 0.0
    assert payload["jpeg_header_ms"] >= 0.0
    assert payload["jpeg_decode_ms"] >= 0.0
    assert payload["prep_cold_ms"] >= 0.0
    assert payload["prep_stream_ms"] >= 0.0


def test_caches_track_hits_eviction_and_detachment():
    j0 = _encode_jpeg(96, 64)
    j1 = _encode_jpeg(96, 64, progressive=True)
    j2 = _encode_jpeg(80, 60)
    calls = 0

    def _decode(raw: bytes) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return decode_jpeg_chw(raw)

    fcache = FrameDecodeCache(decode_maxsize=2, native_maxsize=2)
    t0 = fcache.get_decoded(j0, _decode)
    t0_again = fcache.get_decoded(j0, _decode)
    assert calls == 1
    assert t0 is t0_again

    fcache.get_decoded(j1, _decode)
    fcache.get_decoded(j2, _decode)  # evicts j0
    fcache.get_decoded(j0, _decode)
    assert calls == 4
    assert fcache.stats()["decoded"].hits == 1
    assert fcache.stats()["decoded"].size == 2

    vcache = VisionEmbedCache(maxsize=2)
    img = torch.zeros(2, 3, 32, 32)
    row = torch.ones(4, 16, requires_grad=True)
    grid = torch.tensor([[1, 2, 2]])
    vcache.put(("a", "b"), img, (row, grid))
    cached_row, cached_grid = vcache.get(("a", "b"), img)
    assert not cached_row.requires_grad
    assert torch.equal(cached_row, row.detach())
    assert torch.equal(cached_grid, grid)

    pcache = PromptTokenCache(maxsize=2)
    tok_calls = 0

    def _tok():
        nonlocal tok_calls
        tok_calls += 1
        return {"ids": [1, 2, 3]}

    assert pcache.get_or_compute(("click ok",), _tok) == {"ids": [1, 2, 3]}
    assert pcache.get_or_compute(("click ok",), _tok) == {"ids": [1, 2, 3]}
    assert tok_calls == 1


def test_image_pipeline_cached_matches_uncached_exactly():
    j0 = _encode_jpeg(256, 192, seed=123)
    j1 = _encode_jpeg(256, 192, seed=124)
    k0, k1 = jpeg_content_key(j0), jpeg_content_key(j1)
    f0, f1 = decode_jpeg_chw(j0), decode_jpeg_chw(j1)
    spec = NativeFrameSpec(
        factor=32,
        min_pixels=64 * 64,
        max_pixels=256 * 192,
        fovea_crop_px=64,
        fovea_render_px=64,
    )
    pipeline = ImagePipeline.build(native=spec)
    state = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0], [0.25, 0.75, 0.0, 0.0, 0.0]])

    ref = pipeline.build_image_inputs(torch.stack([f0, f1]), state)
    cache = FrameDecodeCache(decode_maxsize=4, native_maxsize=4)
    got1 = pipeline.build_image_inputs_cached(
        [f0, f1], state, frame_keys=[k0, k1], cache=cache
    )
    got2 = pipeline.build_image_inputs_cached(
        [f0, f1], state, frame_keys=[k0, k1], cache=cache
    )
    assert torch.equal(ref[IMAGE_KEY], got1[IMAGE_KEY])
    assert torch.equal(ref[IMAGE_KEY], got2[IMAGE_KEY])
    assert cache.stats()["native"].hits == 2
    assert cache.stats()["native"].misses == 2


@pytest.mark.parametrize(
    ("mode", "cls", "atol"),
    [
        ("int8", Int8WeightOnlyLinear, 0.12),
        ("int4", Int4WeightOnlyLinear, 0.55),
        ("fp8", Float8WeightOnlyLinear, 0.25),
    ],
)
def test_quantized_linear_wrappers_match_dense_and_shrink_memory(mode, cls, atol):
    torch.manual_seed(0)
    # Odd in_features not divisible by 128 exercises Int4 padding/unpacking
    layer = nn.Sequential(nn.Linear(195, 256, bias=True)).to(dtype=torch.bfloat16)
    x = torch.randn(4, 195, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_ref = layer(x)

    summary = quantize_policy(layer, mode, skip_modules=())
    assert summary.after_mb < summary.before_mb
    assert isinstance(layer[0], cls)
    with torch.inference_mode():
        err = (y_ref.float() - layer(x).float()).abs().max().item()
    assert err < atol
    assert y_ref.shape == layer(x).shape


def test_quantize_policy_preserves_sensitive_heads_and_clears_vision_cache():
    class MiniPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm_proj = nn.Linear(256, 512, bias=False)
            self.vlm_mlp = nn.Linear(512, 256, bias=False)
            self.pointer_head = PointerHead(context_size=32, hidden_size=256)
            self.task_status_head = nn.Linear(256, 3)
            self.step_expert = nn.Linear(256, 256)
            self.state_proj = nn.Linear(5, 256)
            self.patch_embed = nn.Linear(16, 256)
            self.embed_tokens = nn.Linear(256, 256)
            self.lm_head = nn.Linear(256, 32)
            self._vision_cache = VisionEmbedCache(maxsize=4)
            self._vision_cache.put("k", torch.zeros(1, 3, 4, 4), torch.ones(2, 2))

    model = MiniPolicy().to(dtype=torch.bfloat16)
    model.pointer_head.use_fp32()

    int8_sum = quantize_policy(model, "int8")
    assert int8_sum.quantized_layers == 2
    assert int8_sum.skipped_layers >= 6
    assert int8_sum.after_mb < int8_sum.before_mb
    assert isinstance(model.vlm_proj, Int8WeightOnlyLinear)
    assert isinstance(model.vlm_mlp, Int8WeightOnlyLinear)
    assert isinstance(model.step_expert, nn.Linear)
    assert isinstance(model.task_status_head, nn.Linear)
    assert model.pointer_head.query.weight.dtype == torch.float32
    assert model._vision_cache.stats().size == 0

    model2 = MiniPolicy().to(dtype=torch.bfloat16)
    int4_sum = quantize_policy(model2, "int4")
    assert isinstance(model2.vlm_proj, Int4WeightOnlyLinear)
    assert int4_sum.after_mb < int4_sum.before_mb
    assert estimate_model_memory_mb(model2)["num_quantized_layers"] == 2.0


@pytest.mark.parametrize("qmode", ["int8", "int4", "fp8"])
def test_bench_synthetic_quantize_cli(qmode):
    result = CliRunner().invoke(
        cli.main,
        [
            "bench",
            "--synthetic",
            "--device",
            "cpu",
            "--dtype",
            "bf16",
            "--quantize",
            qmode,
            "--runs",
            "2",
            "--warmup",
            "1",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["quantize"] == qmode
    assert payload["model_mem_after_mb"] < payload["model_mem_before_mb"]

