import io
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from PIL import Image
from torchvision.io import ImageReadMode, decode_jpeg as real_decode_jpeg

from dexter_model import episode, prefix
from dexter_model.cache import FrameDecodeCache, VisionEmbedCache
from dexter_model.episode import ImagePipeline, NativeFrameSpec, decode_jpeg_chw
from dexter_model.inference import PyTorchBackend, _CompiledFallback, setup_backend
from dexter_model.policy import PointerHead
from dexter_model.prefix import (
    LayoutInputs,
    LayoutSpec,
    Segment,
    PixelStats,
    build_patch_geometry,
    build_prefix_layout,
    cursor_unit_xy,
    patch_under,
)

ACTION_STATS = {
    "mean": [0.5, 0.5, 0.0, 0.0, 0.0],
    "std": [0.5, 0.5, 1.0, 1.0, 1.0],
}
PIXEL_STATS = PixelStats(
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    factor=32,
    min_pixels=64 * 64,
    max_pixels=256 * 192,
)


def _encode_jpeg(width: int = 96, height: int = 64, *, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class _ModelStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.pointer_head = PointerHead(context_size=4, hidden_size=4)
        self.config = SimpleNamespace(head_token_count=4)
        self.timestamp_id_cache: dict = {}
        self.vlm_with_expert = SimpleNamespace(
            pixel_stats=PIXEL_STATS,
            processor=SimpleNamespace(tokenizer=object()),
            vlm=SimpleNamespace(
                config=SimpleNamespace(
                    vision_start_token_id=1,
                    vision_end_token_id=2,
                )
            ),
            _vision_cache=VisionEmbedCache(maxsize=4),
        )

    def encode_prefix(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.proj(tensor)


class _PolicyStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _ModelStub()
        self.config = SimpleNamespace(
            effective_max_image_pixels=256 * 192,
            fovea_crop_px=None,
            fovea_render_px=None,
            enable_pointer_head=True,
            device="cpu",
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.model.proj(tensor)


def _make_preprocessor() -> SimpleNamespace:
    features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(5,)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(5,)),
    }
    mean = torch.tensor(ACTION_STATS["mean"])
    std = torch.tensor(ACTION_STATS["std"])
    stats = {name: {"mean": mean, "std": std} for name in features}
    normalizer = NormalizerProcessorStep(
        features=features,
        norm_map={
            FeatureType.ACTION: NormalizationMode.MEAN_STD,
            FeatureType.STATE: NormalizationMode.MEAN_STD,
            FeatureType.VISUAL: NormalizationMode.IDENTITY,
        },
        stats=stats,
    )
    return SimpleNamespace(steps=[normalizer])


def _make_policy_and_preprocessor(device: str = "cpu"):
    torch.manual_seed(0)
    policy = _PolicyStub()
    if device != "cpu":
        policy = policy.to(device)
    return policy, _make_preprocessor()


def _make_layout_inputs(*, shift: float = 0.0, box=(0.1, 0.2, 0.25, 0.5)):
    state = torch.tensor(
        [
            [0.5, 0.5, 0.0, 0.0, 0.0],
            [0.25, 0.75, 0.0, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0, 0.0],
            [0.3, 0.3, 0.0, 0.0, 0.0],
        ]
    )
    state[..., 0] = (state[..., 0] + shift).clamp(0.0, 1.0)
    return LayoutInputs(
        lang_tokens=torch.tensor([[5, 6, 7, 8, 0]]),
        lang_masks=torch.tensor([[True, True, True, False, False]]),
        state=state[None],
        obs_dt=torch.tensor([[0.0, 0.03, 0.06, 0.09, 0.12]]),
        frame_grids=[(8, 12)],
        fovea_grids=[(2, 2)],
        fovea_boxes=torch.tensor([box]),
    )


def _make_layout_spec() -> LayoutSpec:
    config = SimpleNamespace(
        n_history_cursor_states=5,
        action_offset=2,
        chunk_size=4,
        enable_pointer_head=True,
        fovea_crop_px=32,
        fovea_render_px=64,
        effective_max_image_pixels=1920 * 1080,
        image_features={"observation.images.front": object()},
        head_token_count=4,
    )

    class _TokenizerStub:
        def __call__(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(input_ids=[1] * (len(text) % 3 + 1))

    return LayoutSpec(
        config=config,
        tokenizer=_TokenizerStub(),
        timestamp_ids={},
        vision_start_id=150,
        vision_end_id=151,
        head_tokens=4,
    )


def test_decode_jpeg_chw_cpu_default_and_invalid_payloads():
    raw = _encode_jpeg()
    frame = decode_jpeg_chw(raw)
    assert frame.shape == (3, 64, 96)
    assert frame.dtype == torch.uint8
    assert frame.device.type == "cpu"
    assert frame.is_contiguous()
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
        pil = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
    assert int((frame.to(torch.int16) - pil.to(torch.int16)).abs().max()) <= 2
    with pytest.raises(ValueError, match="no JPEG"):
        decode_jpeg_chw(b"")
    with pytest.raises(ValueError, match="no JPEG"):
        decode_jpeg_chw(b"definitely-not-jpeg")


def test_decode_jpeg_chw_cuda_and_env_disable_forces_cpu(monkeypatch):
    raw = _encode_jpeg()
    cpu_frame = decode_jpeg_chw(raw)
    monkeypatch.setattr(episode, "_NVJPEG_CUDA_OK", None)
    assert isinstance(episode.nvjpeg_cuda_available(), bool)
    monkeypatch.setenv("DEXTER_DISABLE_NVJPEG", "1")
    monkeypatch.setattr(episode, "_NVJPEG_CUDA_OK", True)
    assert episode.nvjpeg_cuda_available() is False
    if not torch.cuda.is_available():
        return
    monkeypatch.delenv("DEXTER_DISABLE_NVJPEG")
    cuda_frame = decode_jpeg_chw(raw, device="cuda")
    assert cuda_frame.is_cuda
    assert cuda_frame.shape == cpu_frame.shape
    assert cuda_frame.dtype == torch.uint8

    monkeypatch.setenv("DEXTER_DISABLE_NVJPEG", "1")
    monkeypatch.setattr(episode, "_NVJPEG_CUDA_OK", True)
    assert episode.nvjpeg_cuda_available() is False
    seen_devices = []

    def spy_decode(buf, mode=ImageReadMode.RGB, device="cpu", **kwargs):
        seen_devices.append(torch.device(device).type)
        return real_decode_jpeg(buf, mode=mode, device=device, **kwargs)

    monkeypatch.setattr(episode, "_tv_decode_jpeg", spy_decode)
    disabled_frame = decode_jpeg_chw(raw, device="cuda")
    assert disabled_frame.is_cuda
    assert seen_devices and set(seen_devices) == {"cpu"}
    assert torch.equal(disabled_frame.cpu(), cpu_frame)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_jpeg_chw_falls_back_when_cuda_decode_raises(monkeypatch):
    raw = _encode_jpeg()
    cuda_attempts = []

    def raising_decode(buf, mode=ImageReadMode.RGB, device="cpu", **kwargs):
        if torch.device(device).type == "cuda":
            cuda_attempts.append(device)
            raise RuntimeError("nvJPEG is unavailable on this build")
        return real_decode_jpeg(buf, mode=mode, device=device, **kwargs)

    monkeypatch.setattr(episode, "_tv_decode_jpeg", raising_decode)
    monkeypatch.setattr(episode, "_NVJPEG_CUDA_OK", None)
    frame = decode_jpeg_chw(raw, device="cuda")
    assert frame.is_cuda
    assert episode._NVJPEG_CUDA_OK is False
    assert len(cuda_attempts) == 1
    assert episode.nvjpeg_cuda_available() is False
    again = decode_jpeg_chw(raw, device="cuda")
    assert torch.equal(frame.cpu(), again.cpu())
    assert len(cuda_attempts) == 1

    cuda_attempts.clear()
    monkeypatch.setattr(episode, "_NVJPEG_CUDA_OK", True)
    direct = decode_jpeg_chw(raw, device="cuda")
    assert direct.is_cuda
    assert len(cuda_attempts) == 1
    assert episode._NVJPEG_CUDA_OK is False


def test_resize_native_handles_cuda_and_float_frames():
    spec = NativeFrameSpec(
        factor=32,
        min_pixels=64 * 64,
        max_pixels=256 * 192,
        fovea_crop_px=64,
        fovea_render_px=64,
    )
    pipeline = ImagePipeline.build(native=spec)
    state = torch.tensor(
        [[0.5, 0.5, 0.0, 0.0, 0.0], [0.25, 0.75, 0.0, 0.0, 0.0]]
    )
    generator = torch.Generator().manual_seed(11)
    frames = torch.randint(
        0, 256, (2, 3, 180, 240), dtype=torch.uint8, generator=generator
    )
    reference = pipeline.build_image_inputs(frames, state)
    float_frames = frames.float() / 255.0
    float_reference = pipeline.build_image_inputs(float_frames, state)
    assert float_reference["observation.images.front"].dtype == torch.float32
    if not torch.cuda.is_available():
        return
    cuda_result = pipeline.build_image_inputs(frames.cuda(), state)
    assert cuda_result["observation.images.front"].is_cuda
    assert cuda_result["fovea"].is_cuda
    assert (
        cuda_result["observation.images.front"].shape
        == reference["observation.images.front"].shape
    )
    assert int(
        (
            cuda_result["observation.images.front"].cpu().to(torch.int16)
            - reference["observation.images.front"].to(torch.int16)
        )
        .abs()
        .max()
    ) <= 2
    cache = FrameDecodeCache(decode_maxsize=4, native_maxsize=4)
    cuda_frames = [frames.cuda()[0], frames.cuda()[1]]
    cached = pipeline.build_image_inputs_cached(
        cuda_frames, state, frame_keys=[b"frame-0", b"frame-1"], cache=cache
    )
    assert cached["observation.images.front"].is_cuda
    assert torch.equal(
        cached["observation.images.front"],
        cuda_result["observation.images.front"],
    )
    again = pipeline.build_image_inputs_cached(
        cuda_frames, state, frame_keys=[b"frame-0", b"frame-1"], cache=cache
    )
    assert torch.equal(
        again["observation.images.front"], cached["observation.images.front"]
    )
    assert cache.stats()["native"].hits == 2
    cuda_float = pipeline.build_image_inputs(float_frames.cuda(), state)
    assert cuda_float["observation.images.front"].is_cuda
    assert cuda_float["observation.images.front"].dtype == torch.float32
    assert torch.allclose(
        cuda_float["observation.images.front"].cpu(),
        float_reference["observation.images.front"],
        atol=1e-5,
    )


def test_compiled_fallback_tries_compiled_once_and_logs_one_warning(caplog):
    calls = []

    def eager(tensor: torch.Tensor) -> torch.Tensor:
        calls.append("eager")
        return tensor * 3

    def broken(tensor: torch.Tensor) -> torch.Tensor:
        calls.append("compiled")
        raise RuntimeError("Triton is not installed")

    state = {"active": True}
    wrapped = _CompiledFallback(
        eager, broken, on_fallback=lambda: state.update(active=False)
    )
    x = torch.randn(4)
    with caplog.at_level(logging.WARNING, logger="dexter_model.inference"):
        first = wrapped(x)
        second = wrapped(x)
    assert torch.equal(first, x * 3)
    assert torch.equal(second, x * 3)
    assert calls == ["compiled", "eager", "eager"]
    assert wrapped.is_active is False
    assert state["active"] is False
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "torch.compile failed" in record.getMessage()
    ]
    assert len(warnings) == 1
def test_setup_backend_compile_falls_back_to_eager_on_runtime_failure(
    monkeypatch, caplog
):
    policy, preprocessor = _make_policy_and_preprocessor()
    compile_calls = []

    def fake_compile(fn, **kwargs):
        compile_calls.append(kwargs)

        def broken(*args, **inner_kwargs):
            compile_calls.append("runtime")
            raise RuntimeError("Inductor compiler failed")

        return broken

    monkeypatch.setattr(torch, "compile", fake_compile)
    backend = setup_backend(
        policy, preprocessor, ACTION_STATS, compile_model=True
    )
    assert compile_calls == [{"mode": "reduce-overhead"}]
    assert backend.compile_active is True
    assert isinstance(policy.model.encode_prefix, _CompiledFallback)
    x = torch.randn(2, 4)
    with caplog.at_level(logging.WARNING, logger="dexter_model.inference"):
        got = policy.model.encode_prefix(x)
        again = policy.model.encode_prefix(x)
    expected = policy.model.proj(x)
    assert torch.equal(got, expected)
    assert torch.equal(again, expected)
    assert backend.compile_active is False
    assert compile_calls.count("runtime") == 1
    assert sum("torch.compile failed" in r.getMessage() for r in caplog.records) == 1


def test_setup_backend_compile_wrap_failure_stays_eager(monkeypatch, caplog):
    policy, preprocessor = _make_policy_and_preprocessor()

    def broken_compile(fn, **kwargs):
        raise RuntimeError("torch.compile is unavailable")

    monkeypatch.setattr(torch, "compile", broken_compile)
    with caplog.at_level(logging.WARNING, logger="dexter_model.inference"):
        backend = setup_backend(
            policy, preprocessor, ACTION_STATS, compile_model=True
        )
    assert backend.compile_active is False
    x = torch.randn(2, 4)
    assert torch.equal(policy.model.encode_prefix(x), policy.model.proj(x))
    assert any("torch.compile unavailable" in r.getMessage() for r in caplog.records)


def test_backend_sleep_wake_cpu_noop():
    policy, preprocessor = _make_policy_and_preprocessor("cpu")
    backend = PyTorchBackend(policy, preprocessor, ACTION_STATS)
    assert backend.target_device == torch.device("cpu")
    assert backend.is_asleep is False
    assert backend.nvjpeg_active is False
    before = {
        name: param.detach().clone() for name, param in policy.named_parameters()
    }
    assert backend.sleep() is False
    assert backend.is_asleep is False
    assert backend.wake() is False
    assert backend.is_asleep is False
    for name, param in policy.named_parameters():
        assert torch.equal(param.cpu(), before[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_backend_sleep_wake_cuda_roundtrip_preserves_outputs_and_dtypes():
    policy, preprocessor = _make_policy_and_preprocessor("cuda")
    policy.model.pointer_head.use_fp32()
    policy.model.register_buffer(
        "quantized_weight",
        torch.randint(0, 255, (4, 4), dtype=torch.uint8, device="cuda"),
    )
    backend = PyTorchBackend(policy, preprocessor, ACTION_STATS)
    assert backend.target_device.type == "cuda"
    assert backend.is_asleep is False
    assert isinstance(backend.nvjpeg_active, bool)

    backend.policy.model.vlm_with_expert._vision_cache.put(
        "frame", torch.zeros(1, 3, 4, 4), torch.ones(1, 4)
    )
    prefix.normalize_pixels(torch.zeros(1, 3, 4, 4), PIXEL_STATS)
    assert backend.policy.model.vlm_with_expert._vision_cache.stats().size == 1
    assert prefix._PIXEL_NORM_CACHE

    x = torch.randn(2, 4, device="cuda")
    with torch.inference_mode():
        expected = backend.policy(x)

    assert backend.sleep() is True
    assert backend.is_asleep is True
    assert next(backend.policy.parameters()).device.type == "cpu"
    assert backend.policy.model.quantized_weight.device.type == "cpu"
    assert backend.policy.model.quantized_weight.dtype == torch.uint8
    assert backend.policy.model.vlm_with_expert._vision_cache.stats().size == 0
    assert prefix._PIXEL_NORM_CACHE == {}
    assert backend.sleep() is False

    assert backend.wake() is True
    assert backend.is_asleep is False
    assert next(backend.policy.parameters()).device.type == "cuda"
    assert backend.policy.model.quantized_weight.device.type == "cuda"
    assert backend.policy.model.quantized_weight.dtype == torch.uint8
    assert backend.policy.model.pointer_head.query.weight.dtype == torch.float32
    assert backend.policy.model.pointer_head.query.weight.device.type == "cuda"
    assert backend.wake() is False
    with torch.inference_mode():
        restored = backend.policy(x)
    assert torch.equal(expected, restored)


def test_prefix_layout_template_refreshes_dynamic_positions_and_isolates_cache():
    spec = _make_layout_spec()
    inputs_a = _make_layout_inputs(shift=0.0, box=(0.1, 0.2, 0.25, 0.5))
    inputs_b = _make_layout_inputs(shift=0.1, box=(0.6, 0.1, 0.3, 0.2))
    layout_a = build_prefix_layout(spec, inputs_a)
    layout_b = build_prefix_layout(spec, inputs_b)
    assert layout_a.token_ids.shape == layout_b.token_ids.shape
    assert not torch.equal(layout_a.positions, layout_b.positions)

    frame_grid = inputs_a.frame_grids[0]
    fovea_grid = inputs_a.fovea_grids[0]
    prompt_length = int(inputs_a.lang_masks[0].sum())
    frame_start = prompt_length + 1
    fovea_index = torch.nonzero(layout_b.segment[0] == Segment.FOVEA).flatten()
    state_index = torch.nonzero(layout_b.segment[0] == Segment.STATE).flatten()
    centres, sizes = build_patch_geometry(fovea_grid, inputs_b.fovea_boxes[0])
    assert torch.equal(layout_b.image_positions[0, fovea_index], centres)
    assert torch.equal(layout_b.image_sizes[0, fovea_index], sizes)
    fovea_row_col = patch_under(centres, frame_grid)
    expected_fovea_positions = torch.stack(
        [
            torch.full((len(fovea_row_col),), frame_start),
            frame_start + fovea_row_col[:, 0],
            frame_start + fovea_row_col[:, 1],
        ]
    )
    assert torch.equal(
        layout_b.positions[0, fovea_index].T, expected_fovea_positions
    )
    state_row_col = patch_under(cursor_unit_xy(inputs_b.state[0]), frame_grid)
    expected_state_positions = torch.stack(
        [
            torch.full((len(state_row_col),), frame_start),
            frame_start + state_row_col[:, 0],
            frame_start + state_row_col[:, 1],
        ]
    )
    assert torch.equal(
        layout_b.positions[0, state_index].T, expected_state_positions
    )

    snapshot = {
        name: value.clone()
        for name, value in vars(layout_b).items()
        if isinstance(value, torch.Tensor)
    }
    layout_b.positions.zero_()
    layout_b.segment.fill_(0)
    layout_b.pad_masks.fill_(False)
    frozen = build_prefix_layout(spec, inputs_b)
    for name, value in frozen.__dict__.items():
        if name in snapshot:
            assert torch.equal(value, snapshot[name])
