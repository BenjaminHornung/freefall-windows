import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from PIL import Image

from dexter_model import prefix as prefix_mod
from dexter_model.episode import decode_jpeg_chw
from dexter_model.inference import (
    action_stats_tensors,
    resolve_weight_dtype,
    unnormalize_action,
)
from dexter_model.policy import PointerHead
from dexter_server import server as cli
from dexter_server.session import read_jpeg_hw


def _encode_jpeg(width: int, height: int, *, mode: str = "RGB", progressive: bool = False) -> bytes:
    rng = np.random.default_rng(123)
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
