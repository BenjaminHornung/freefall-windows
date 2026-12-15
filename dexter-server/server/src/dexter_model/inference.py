from __future__ import annotations

import copy
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import numpy as np

log = logging.getLogger(__name__)
from lerobot.configs.types import NormalizationMode
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from torch import Tensor
from safetensors.torch import load_file
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from transformers import AutoConfig

from dexter_model.config import (
    FOVEA_BOX_KEY,
    IDENTITY_ACTION_NORM,
    NATIVE_FRAMES_TCHW_NDIM,
    PREPROCESSOR_FILENAME,
    PROMPT_TENSORS,
    STAT_SUFFIXES,
)
from dexter_model.episode import (
    CURSOR_DIM,
    VISION_TEMPORAL_PATCH_FRAMES,
    SOURCE_SCREEN_WH,
    FOVEA_KEYS,
    IMAGE_KEY,
    ImagePipeline,
    NativeFrameSpec,
    find_stackable_input_frames,
    validate_source_screen_wh,
    ActionDim,
    upload,
    obs_frame_dt,
    require_prompt_tokenizer_processor,
    nvjpeg_cuda_available,
)
from dexter_model.prefix import (
    PixelStats,
    PrefixLayout,
    clear_pixel_norm_cache,
    read_layout_spec,
    build_batch_layout,
    build_layout_spec,
    LayoutSpec,
    load_processor,
    read_pixel_stats,
)
from dexter_model.cache import FrameDecodeCache, PromptTokenCache
from dexter_model.policy import GuiVLAConfig, GuiVLAPolicy
from dexter_model.quantize import QuantizeSummary, quantize_policy


def validate_cursor_normalization(preprocessor, features: tuple[str, ...]) -> None:
    if not features:
        return
    normalizer = next(
        (
            step
            for step in preprocessor.steps
            if isinstance(step, NormalizerProcessorStep)
        ),
        None,
    )
    if (
        normalizer is None
        or any(
            feature not in normalizer.features
            or normalizer.norm_map.get(normalizer.features[feature].type)
            is not NormalizationMode.MEAN_STD
            for feature in features
        )
        or (
            "observation.state" in features
            and normalizer.normalize_observation_keys is not None
            and "observation.state" not in normalizer.normalize_observation_keys
        )
    ):
        raise ValueError(
            "cursor normalization requires MEAN_STD normalization of "
            + ", ".join(features)
        )
    stats = normalizer.state_dict()
    for feature in features:
        for stat in ("mean", "std"):
            values = stats.get(f"{feature}.{stat}")
            if (
                values is None
                or values.numel() < CURSOR_DIM
                or not values[:CURSOR_DIM].eq(IDENTITY_ACTION_NORM).all()
            ):
                raise ValueError(
                    f"cursor normalization requires {feature} XY {stat} of 0.5"
                )


def load_checkpoint_stats(
    checkpoint_dir: Path,
) -> dict[str, dict[str, list[float]]]:
    safetensors_path = checkpoint_dir / PREPROCESSOR_FILENAME
    if not safetensors_path.is_file():
        raise FileNotFoundError(
            f"Preprocessor safetensors not found at {safetensors_path}. "
            f"Stats can only be loaded from a saved checkpoint."
        )
    flat = load_file(str(safetensors_path))
    return regroup_flat_stats(flat)


def regroup_flat_stats(
    flat: dict[str, "object"],
) -> dict[str, dict[str, list[float]]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for key, tensor in flat.items():
        feature, stat = split_stat_key(key)
        if stat is None:
            continue
        grouped.setdefault(feature, {})[stat] = to_python(tensor)
    return grouped


def stats_as_tensors(
    stats: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, torch.Tensor]]:
    return {
        feature: {
            stat: torch.tensor(vals, dtype=torch.float32)
            for stat, vals in by_stat.items()
        }
        for feature, by_stat in stats.items()
    }


def split_stat_key(key: str) -> tuple[str, str | None]:
    last_dot = key.rfind(".")
    if last_dot < 0:
        return key, None
    suffix = key[last_dot + 1 :]
    if suffix not in STAT_SUFFIXES:
        return key, None
    return key[:last_dot], suffix


def to_python(vals):
    if hasattr(vals, "detach"):
        return vals.detach().cpu().tolist()
    if hasattr(vals, "tolist"):
        return vals.tolist()
    if isinstance(vals, (int, float)):
        return vals
    return list(vals)


class RowPreparer:

    def __init__(
        self,
        config,
        preprocessor,
        stats: PixelStats,
        *,
        frame_cache: FrameDecodeCache | None = None,
    ):
        self.config = config
        self.preprocessor = preprocessor
        self.stats = stats
        self.frame_cache = frame_cache if frame_cache is not None else FrameDecodeCache()
        _install_prompt_token_cache(preprocessor)
        self.image_pipeline = ImagePipeline.build(
            native=NativeFrameSpec.from_policy(config, stats)
        )

    def prepare(
        self,
        frames: list[Tensor],
        states: list[Tensor],
        task: str,
        *,
        frame_keys: list[bytes] | None = None,
    ) -> dict:
        sample = build_sample(
            frames,
            states,
            task,
            self.image_pipeline,
            frame_keys=frame_keys,
            frame_cache=self.frame_cache,
        )
        return preprocess_sample(
            sample, self.preprocessor, self.config.n_history_cursor_states
        )


def build_sample(
    frames: list[torch.Tensor],
    states: list[torch.Tensor],
    task: str,
    image_pipeline: ImagePipeline,
    *,
    frame_keys: list[bytes] | None = None,
    frame_cache: FrameDecodeCache | None = None,
) -> dict:
    if len(frames) != VISION_TEMPORAL_PATCH_FRAMES:
        raise ValueError(
            f"a row has {VISION_TEMPORAL_PATCH_FRAMES} input frames, got {len(frames)}"
        )
    state = torch.stack(states)
    return {
        **image_pipeline.build_image_inputs_cached(
            frames, state, frame_keys=frame_keys, cache=frame_cache
        ),
        "observation.state": state,
        "task": task,
    }


def preprocess_sample(sample: dict, preprocessor, n_history_cursor_states: int) -> dict:
    validate_source_screen_wh(sample.get(SOURCE_SCREEN_WH))
    processed = preprocessor(sample)
    device = processed["observation.state"].device
    for key in (*FOVEA_KEYS, SOURCE_SCREEN_WH):
        if key in sample:
            processed[key] = sample[key].to(device).unsqueeze(0)
    return fix_batch_dim_for_multiframe(processed, n_history_cursor_states)


def fix_batch_dim_for_multiframe(batch: dict, n_history_cursor_states: int) -> dict:
    result = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            result[key] = value
            continue
        needs_batch = (
            (n_history_cursor_states > 1 and value.shape[0] == n_history_cursor_states)
            or value.ndim == 1
            or (key == IMAGE_KEY and value.ndim == NATIVE_FRAMES_TCHW_NDIM)
        )
        result[key] = value.unsqueeze(0) if needs_batch else value
    return result


_ACTION_STATS_CACHE: OrderedDict[
    tuple[int, str, torch.dtype],
    tuple[tuple[float, ...], tuple[float, ...], Tensor, Tensor],
] = OrderedDict()
_ACTION_STATS_CACHE_LIMIT = 64


def resolve_weight_dtype(
    dtype_spec: str | torch.dtype | None, device: str | torch.device
) -> torch.dtype:
    target = torch.device(device)
    if isinstance(dtype_spec, torch.dtype):
        return dtype_spec
    spec = "auto" if dtype_spec is None else str(dtype_spec).strip().lower()
    if spec in ("", "auto"):
        if target.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if spec in ("bf16", "bfloat16"):
        return torch.bfloat16
    if spec in ("fp16", "float16"):
        return torch.float16
    if spec in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"unsupported dtype {dtype_spec!r}; choose auto, bf16, fp16, or fp32")


def configure_torch_backends(device: str | torch.device) -> None:
    if torch.device(device).type != "cuda":
        return
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def action_stats_tensors(
    action_stats: dict, device: torch.device | str, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    target = torch.device(device)
    mean_vals = tuple(float(x) for x in action_stats["mean"])
    std_vals = tuple(float(x) for x in action_stats["std"])
    key = (id(action_stats), str(target), dtype)
    cached = _ACTION_STATS_CACHE.get(key)
    if cached is not None and cached[0] == mean_vals and cached[1] == std_vals:
        _ACTION_STATS_CACHE.move_to_end(key)
        return cached[2], cached[3]
    mean_t = upload(torch.tensor(mean_vals, dtype=dtype), target)
    std_t = upload(torch.tensor(std_vals, dtype=dtype), target)
    _ACTION_STATS_CACHE[key] = (mean_vals, std_vals, mean_t, std_t)
    _ACTION_STATS_CACHE.move_to_end(key)
    if len(_ACTION_STATS_CACHE) > _ACTION_STATS_CACHE_LIMIT:
        _ACTION_STATS_CACHE.popitem(last=False)
    return mean_t, std_t


def unnormalize_action(action: torch.Tensor, action_stats: dict) -> torch.Tensor:
    mean, std = action_stats_tensors(action_stats, action.device, action.dtype)
    return action * std + mean


def clamp_actions(actions: torch.Tensor, action_dim: int) -> torch.Tensor:
    clamped = actions.clamp(0.0, 1.0)
    if action_dim > ActionDim.SCROLL_V:
        clamped[..., ActionDim.SCROLL_V] = actions[..., ActionDim.SCROLL_V].clamp(
            -1.0, 1.0
        )
    return clamped


class TimingRecorder:

    def __init__(self, device: torch.device | str):
        self.is_cuda = torch.device(device).type == "cuda"
        self.cuda_pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.cpu_timings: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Generator[None]:
        if self.is_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.cuda_pairs.append((name, start, end))
        else:
            t0 = time.perf_counter()
            yield
            self.cpu_timings[name] = (time.perf_counter() - t0) * 1000.0

    def finalize(self) -> dict[str, float]:
        if self.is_cuda:
            self.cuda_pairs[-1][2].synchronize()
            return {
                name: start.elapsed_time(end) for name, start, end in self.cuda_pairs
            }
        return dict(self.cpu_timings)


def validate_pointer_normalization(config, action_stats: dict) -> None:
    if config.enable_pointer_head and any(
        not np.array_equal(action_stats[key][:2], [IDENTITY_ACTION_NORM] * 2)
        for key in ("mean", "std")
    ):
        raise ValueError(
            "pointer coordinate normalization requires mean and std of 0.5"
        )


def require_step_pointer(auxiliary) -> None:
    if auxiliary.pointer is None:
        raise ValueError(
            "a step expert decodes its cursor target from the pointer head"
        )


def _require_finite(*predictions: torch.Tensor) -> None:
    for prediction in predictions:
        if not torch.isfinite(prediction).all():
            raise ValueError("inference produced nonfinite auxiliary predictions")


def _resolve_autocast(model, device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type != "cuda":
        return torch.float32, False
    first_param = next(model.parameters(), None)
    param_dtype = first_param.dtype if first_param is not None else torch.float32
    if param_dtype in (torch.float16, torch.bfloat16):
        return param_dtype, True
    return (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    ), True


class _CompiledFallback:
    """Resilient wrapper around a torch.compile'd function."""

    def __init__(
        self,
        orig_fn,
        compiled_fn,
        backend=None,
        *,
        on_fallback=None,
    ) -> None:
        self.orig_fn = orig_fn
        self.compiled_fn = compiled_fn
        if on_fallback is None and backend is not None:
            def _mark_inactive() -> None:
                backend.compile_active = False

            on_fallback = _mark_inactive
        self._on_fallback = on_fallback
        self._active = True
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active

    def __call__(self, *args, **kwargs):
        if self._active and self.compiled_fn is not None:
            with self._lock:
                if self._active and self.compiled_fn is not None:
                    try:
                        return self.compiled_fn(*args, **kwargs)
                    except Exception as exc:
                        self._active = False
                        self.compiled_fn = None
                        log.warning(
                            "torch.compile failed on first invocation, falling back to eager: %s",
                            exc,
                        )
                        if self._on_fallback is not None:
                            self._on_fallback()
        return self.orig_fn(*args, **kwargs)


def _autocast_signature() -> tuple[bool, torch.dtype | None]:
    try:
        enabled = bool(torch.is_autocast_enabled("cuda"))
        dtype = torch.get_autocast_dtype("cuda") if enabled else None
        return enabled, dtype
    except Exception:
        try:
            enabled = bool(torch.is_autocast_enabled())
            dtype = torch.get_autocast_gpu_dtype() if enabled else None
            return enabled, dtype
        except Exception:
            return False, None


def _tensor_graph_signature(tensor) -> tuple | None:
    if not isinstance(tensor, Tensor):
        return None
    return (
        tuple(tensor.shape),
        tensor.dtype,
        tensor.device.type,
        tensor.device.index,
    )


def _prefix_graph_signature(prefix) -> tuple:
    return (
        _tensor_graph_signature(getattr(prefix, "embs", None)),
        _tensor_graph_signature(getattr(prefix, "position_ids", None)),
        _tensor_graph_signature(getattr(prefix, "pad_masks", None)),
        _tensor_graph_signature(getattr(prefix, "att_masks", None)),
        bool(getattr(prefix, "is_unpadded_causal", False)),
        _autocast_signature(),
    )


@dataclass
class _CudaGraphEntry:
    graph: object
    output: Tensor
    static_embs: Tensor
    static_position_ids: Tensor | None
    static_pad_masks: Tensor | None
    static_att_masks: Tensor | None
    static_prefix: object

    def copy_inputs(self, prefix) -> None:
        self.static_embs.copy_(prefix.embs)
        position_ids = getattr(prefix, "position_ids", None)
        if self.static_position_ids is not None and isinstance(
            position_ids, Tensor
        ):
            self.static_position_ids.copy_(position_ids)
        pad_masks = getattr(prefix, "pad_masks", None)
        if self.static_pad_masks is not None and isinstance(pad_masks, Tensor):
            self.static_pad_masks.copy_(pad_masks)
        att_masks = getattr(prefix, "att_masks", None)
        if self.static_att_masks is not None and isinstance(att_masks, Tensor):
            self.static_att_masks.copy_(att_masks)


def _capture_cuda_graph(fn, *, warmup_runs: int = 3, device=None):
    """Capture fn() into a CUDA Graph, cleaning up safely on capture failure."""
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(max(1, warmup_runs)):
            fn()
    current.wait_stream(stream)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            graph.capture_begin()
            try:
                output = fn()
            except Exception:
                try:
                    graph.capture_end()
                except Exception:
                    pass
                raise
            graph.capture_end()
    except Exception:
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        cleanup_device = device
        if cleanup_device is None:
            try:
                cleanup_device = torch.device("cuda", torch.cuda.current_device())
            except Exception:
                cleanup_device = None
        if cleanup_device is not None:
            for _ in range(2):
                try:
                    probe = torch.empty(1, device=cleanup_device)
                    probe.zero_()
                    torch.cuda.synchronize(cleanup_device)
                    break
                except Exception:
                    continue
        raise
    graph.replay()
    return graph, output


class _CudaGraphPrefix:
    """Shape-keyed CUDA Graph capture/replay wrapper around encode_prefix."""

    def __init__(
        self,
        orig_fn,
        *,
        max_entries: int = 4,
        warmup_runs: int = 3,
        on_capture=None,
        on_failure=None,
    ) -> None:
        self.orig_fn = orig_fn
        self._max_entries = max(1, max_entries)
        self._warmup_runs = max(1, warmup_runs)
        self._on_capture = on_capture
        self._on_failure = on_failure
        self._entries: OrderedDict[tuple, _CudaGraphEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._disabled = False
        self._captured_once = False
        self._warned = False

    @property
    def is_active(self) -> bool:
        return self._captured_once and not self._disabled

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._captured_once = False

    def _warn_once(self, message: str) -> None:
        if self._warned:
            return
        self._warned = True
        log.warning(message)

    def _mark_failed(self, exc: Exception) -> None:
        self._disabled = True
        self._captured_once = False
        self._warn_once(
            "CUDA graph capture/replay failed, falling back to eager execution: "
            f"{exc}"
        )
        if self._on_failure is not None:
            self._on_failure()

    @staticmethod
    def _copy_or_none(tensor):
        return tensor.detach().clone() if isinstance(tensor, Tensor) else None

    def _capture(self, prefix) -> _CudaGraphEntry:
        static_embs = self._copy_or_none(prefix.embs)
        assert static_embs is not None
        static_position_ids = self._copy_or_none(
            getattr(prefix, "position_ids", None)
        )
        static_pad_masks = self._copy_or_none(getattr(prefix, "pad_masks", None))
        static_att_masks = self._copy_or_none(getattr(prefix, "att_masks", None))
        static_prefix = copy.copy(prefix)
        static_prefix.embs = static_embs
        if static_position_ids is not None:
            static_prefix.position_ids = static_position_ids
        if static_pad_masks is not None:
            static_prefix.pad_masks = static_pad_masks
        if static_att_masks is not None:
            static_prefix.att_masks = static_att_masks

        graph, output = _capture_cuda_graph(
            lambda: self.orig_fn(static_prefix),
            warmup_runs=self._warmup_runs,
            device=static_embs.device,
        )
        return _CudaGraphEntry(
            graph,
            output,
            static_embs,
            static_position_ids,
            static_pad_masks,
            static_att_masks,
            static_prefix,
        )

    def __call__(self, prefix):
        embs = getattr(prefix, "embs", None)
        if (
            self._disabled
            or torch.is_grad_enabled()
            or not torch.cuda.is_available()
            or not isinstance(embs, Tensor)
            or not embs.is_cuda
        ):
            return self.orig_fn(prefix)
        key = _prefix_graph_signature(prefix)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            else:
                if len(self._entries) >= self._max_entries:
                    self._warn_once(
                        "CUDA graph cache is full; falling back to eager for "
                        "a new input shape"
                    )
                    return self.orig_fn(prefix)
                try:
                    entry = self._capture(prefix)
                except Exception as exc:
                    try:
                        torch.cuda.synchronize(embs.device)
                    except Exception:
                        pass
                    self._mark_failed(exc)
                    return self.orig_fn(prefix)
                self._entries[key] = entry
                self._captured_once = True
                if self._on_capture is not None:
                    self._on_capture()
        try:
            entry.copy_inputs(prefix)
            entry.graph.replay()
            return entry.output.clone()
        except Exception as exc:
            self._mark_failed(exc)
            return self.orig_fn(prefix)


def run_inference(
    policy,
    batch: dict,
    action_stats: dict,
    layout: PrefixLayout,
    *,
    frame_cache_keys=None,
    fovea_cache_keys=None,
):
    model = policy.model
    config = policy.config
    device = next(model.parameters()).device
    validate_pointer_normalization(config, action_stats)
    source_wh = batch.get(SOURCE_SCREEN_WH)
    recorder = TimingRecorder(device)
    autocast_dtype, autocast_enabled = _resolve_autocast(model, device)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, autocast_dtype, enabled=autocast_enabled),
    ):
        images = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        projection_state = config.action_coordinates.encode(state, source_wh)
        with recorder.phase("embed"):
            prefix = model.embed_prefix(
                images,
                projection_state,
                layout,
                fovea_images=policy.prepare_fovea_native(batch),
                frame_cache_keys=frame_cache_keys,
                fovea_cache_keys=fovea_cache_keys,
            )
        with recorder.phase("prefix"):
            prefix_hidden = model.encode_prefix(prefix)
            auxiliary = model.predict_heads(prefix_hidden, prefix)
            require_step_pointer(auxiliary)
        with recorder.phase("decode"):
            x_t = decode_steps(model, auxiliary, state, source_wh)
        with recorder.phase("transfer"):
            copy = HostCopy.start(
                select_outputs(config, x_t, batch, action_stats, auxiliary)
            )
    actions, raw, pointer, status = read_outputs(copy.wait())
    timings = {f"{name}_ms": elapsed for name, elapsed in recorder.finalize().items()}
    return actions, timings, raw, pointer, status


def select_outputs(
    config, x_t: torch.Tensor, batch: dict, action_stats: dict, auxiliary
) -> dict[str, torch.Tensor]:
    raw = (
        config.action_coordinates.decode(
            x_t[:, :, : config.action_dim], batch.get(SOURCE_SCREEN_WH)
        )
        .float()
        .detach()
    )
    actions = unnormalize_action(raw, action_stats)
    return {
        "actions": clamp_actions(actions, config.action_dim),
        "raw": raw,
        "pointer": auxiliary.pointer.xy,
        "status": auxiliary.status,
        "gesture": auxiliary.gesture,
    }


def read_outputs(
    host: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _require_finite(host["pointer"], host["status"], host["gesture"])
    pointer = host["pointer"].clamp(0, 1).numpy()
    status = host["status"].softmax(-1).numpy()
    return host["actions"].numpy(), host["raw"].numpy(), pointer, status


@dataclass(frozen=True)
class HostCopy:

    flat: torch.Tensor
    shapes: dict[str, torch.Size]
    done: torch.cuda.Event | None

    @classmethod
    def start(cls, outputs: dict[str, torch.Tensor]) -> "HostCopy":
        shapes = {name: value.shape for name, value in outputs.items()}
        flat = torch.cat(
            [value.float().flatten(1) for value in outputs.values()], dim=1
        ).detach()
        if not flat.is_cuda:
            return cls(flat.cpu(), shapes, None)
        host = torch.empty(flat.shape, dtype=flat.dtype, pin_memory=True)
        host.copy_(flat, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        return cls(host, shapes, done)

    def wait(self) -> dict[str, torch.Tensor]:
        if self.done is not None:
            self.done.synchronize()
        parts = self.flat.split(
            [shape[1:].numel() for shape in self.shapes.values()], dim=1
        )
        return {
            name: part.reshape(shape)
            for (name, shape), part in zip(self.shapes.items(), parts, strict=True)
        }


def decode_steps(
    model, auxiliary, state: torch.Tensor, source_wh: torch.Tensor | None
) -> torch.Tensor:
    return model.step_expert.decode(
        auxiliary.pointer.xy,
        auxiliary.gesture,
        state,
        model.config.chunk_size,
        coordinates=model.config.action_coordinates,
        source_wh=source_wh,
    )


@dataclass(frozen=True)
class PreparedBatch:
    batch: dict
    layout: PrefixLayout
    prep_ms: float
    frame_cache_keys: tuple | None = None
    fovea_cache_keys: tuple | None = None


def _policy_device(policy) -> torch.device:
    return next(policy.model.parameters()).device


class PyTorchBackend:
    def __init__(
        self,
        policy,
        preprocessor,
        action_stats: dict,
        *,
        frame_cache: FrameDecodeCache | None = None,
        use_cuda_graphs: bool = False,
    ):
        validate_cursor_normalization(preprocessor, ("action", "observation.state"))
        self.policy = policy
        self.action_stats = action_stats
        self._layout_spec = read_layout_spec(policy.model)
        self.rows = RowPreparer(
            policy.config,
            preprocessor,
            policy.model.vlm_with_expert.pixel_stats,
            frame_cache=frame_cache,
        )
        self.image_pipeline = self.rows.image_pipeline
        self.quantize_summary: QuantizeSummary | None = None
        self.target_device: torch.device = _policy_device(policy)
        self.is_asleep: bool = False
        self.compile_active: bool = False
        self.nvjpeg_active: bool = (
            self.target_device.type == "cuda" and nvjpeg_cuda_available()
        )
        self.cuda_graphs_active: bool = False
        self._graph_prefix: _CudaGraphPrefix | None = None
        if use_cuda_graphs:
            self.enable_cuda_graphs()

    def enable_cuda_graphs(self) -> bool:
        if self.target_device.type != "cuda" or not torch.cuda.is_available():
            return False
        if not (
            hasattr(torch.cuda, "CUDAGraph") and hasattr(torch.cuda, "graph")
        ):
            return False
        if self._graph_prefix is None:
            model = getattr(self.policy, "model", None)
            orig = getattr(model, "encode_prefix", None)
            if not callable(orig):
                return False
            if isinstance(orig, _CudaGraphPrefix):
                self._graph_prefix = orig
            else:
                wrapper = _CudaGraphPrefix(
                    orig,
                    on_capture=self._mark_cuda_graphs_captured,
                    on_failure=self._mark_cuda_graphs_inactive,
                )
                model.encode_prefix = wrapper
                self._graph_prefix = wrapper
        return True

    def _mark_cuda_graphs_captured(self) -> None:
        self.cuda_graphs_active = True

    def _mark_cuda_graphs_inactive(self) -> None:
        self.cuda_graphs_active = False

    def sleep(self) -> bool:
        if self.target_device.type != "cuda" or self.is_asleep:
            return False
        if self._graph_prefix is not None:
            self._graph_prefix.clear()
        self.cuda_graphs_active = False
        self.policy.to("cpu")
        for owner in (
            self.policy,
            getattr(self.policy, "model", None),
            getattr(self.policy, "vlm_with_expert", None),
            getattr(getattr(self.policy, "model", None), "vlm_with_expert", None),
        ):
            vision_cache = getattr(owner, "_vision_cache", None)
            if vision_cache is not None and hasattr(vision_cache, "clear"):
                vision_cache.clear()
        clear_pixel_norm_cache()
        torch.cuda.empty_cache()
        self.is_asleep = True
        return True

    def wake(self) -> bool:
        if not self.is_asleep:
            return False
        self.policy.to(self.target_device)
        pointer_head = getattr(self.policy.model, "pointer_head", None)
        if pointer_head is not None and (
            getattr(self.policy.config, "enable_pointer_head", False)
            or getattr(pointer_head, "fp32", False)
        ):
            pointer_head.use_fp32()
        self.is_asleep = False
        return True

    def prepare_batch(
        self,
        frames_B: list[list],
        states_B: list[list],
        tasks: list[str],
        *,
        obs_times_B: list[list[float]],
        frame_keys_B: list[list[bytes]] | None = None,
    ) -> PreparedBatch:
        if not len(frames_B) == len(states_B) == len(tasks) == len(obs_times_B) == 1:
            raise ValueError("the backend serves exactly one row per call")
        frame_keys = frame_keys_B[0] if frame_keys_B is not None else None
        started = time.perf_counter()
        batch = self.rows.prepare(
            frames_B[0], states_B[0], tasks[0], frame_keys=frame_keys
        )
        prep_ms = round((time.perf_counter() - started) * 1000.0, 1)
        obs_dt = torch.from_numpy(obs_frame_dt(obs_times_B))
        layout = build_batch_layout(self._layout_spec, self.rows.stats, batch, obs_dt)
        frame_cache_keys = None
        fovea_cache_keys = None
        if frame_keys is not None and len(frame_keys) == len(frames_B[0]):
            order = find_stackable_input_frames(frames_B[0])
            frame_cache_keys = ((frame_keys[order[0]], frame_keys[order[1]]),)
            if FOVEA_BOX_KEY in batch:
                box_tuple = tuple(
                    round(float(x), 6)
                    for x in batch[FOVEA_BOX_KEY].reshape(-1).tolist()
                )
                fovea_cache_keys = ((frame_keys[order[-1]], box_tuple),)
        return PreparedBatch(
            batch, layout, prep_ms, frame_cache_keys, fovea_cache_keys
        )

    def run_prepared(self, prepared: PreparedBatch):
        device = _policy_device(self.policy)
        batch = {
            key: move_to_device(value, device) for key, value in prepared.batch.items()
        }
        actions, timings, raw, pointer, status = run_inference(
            self.policy,
            batch,
            self.action_stats,
            prepared.layout,
            frame_cache_keys=prepared.frame_cache_keys,
            fovea_cache_keys=prepared.fovea_cache_keys,
        )
        timings = {
            "prep_ms": prepared.prep_ms,
            **{k: round(v, 1) for k, v in timings.items()},
        }
        return list(actions), timings, list(raw), pointer, status


def move_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return upload(value, device)
    if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
        return [upload(tensor, device) for tensor in value]
    return value


def _install_prompt_token_cache(preprocessor) -> None:
    try:
        processor = require_prompt_tokenizer_processor(preprocessor)
    except Exception:
        return
    if getattr(processor, "_dexter_prompt_cache", None) is not None:
        return
    cache = PromptTokenCache(maxsize=128)
    orig_tokenize = processor._tokenize_text

    def _cached_tokenize_text(text):
        norm_text = tuple(text) if isinstance(text, list) else text
        key = (
            norm_text,
            processor.max_length,
            processor.truncation,
            processor.padding,
            processor.padding_side,
        )
        cached = cache.get_or_compute(key, lambda: orig_tokenize(text))
        return {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in cached.items()
        }

    processor._tokenize_text = _cached_tokenize_text
    processor._dexter_prompt_cache = cache


def configure_prompt_tokenizer(preprocessor, *, max_length: int) -> None:
    processor = require_prompt_tokenizer_processor(preprocessor)
    processor.max_length = max_length
    processor.truncation = False
    processor.input_tokenizer.model_input_names = PROMPT_TENSORS
    _install_prompt_token_cache(preprocessor)


def load_policy_and_preprocessor_for_inference(
    checkpoint_dir: Path,
    device: str,
    *,
    dtype: str | torch.dtype | None = None,
):
    configure_torch_backends(device)
    pretrained_dir = checkpoint_dir / "pretrained_model"
    policy = GuiVLAPolicy.from_pretrained(pretrained_dir)
    policy.eval()
    target = torch.device(device)
    is_auto = dtype is None or (
        isinstance(dtype, str) and dtype.strip().lower() in ("", "auto")
    )
    if is_auto and target.type != "cuda":
        policy.to(device)
    else:
        weight_dtype = resolve_weight_dtype(dtype, target)
        policy.to(device=device, dtype=weight_dtype)
    if (
        (not is_auto or target.type == "cuda")
        and getattr(policy.config, "enable_pointer_head", False)
        and hasattr(policy.model, "pointer_head")
    ):
        policy.model.pointer_head.use_fp32()
    policy.config.device = device
    policy.config.pad_language_to = "max_length"
    stats = load_checkpoint_stats(pretrained_dir)
    preprocessor = load_preprocessor(policy.config, stats)
    return policy, preprocessor, stats


def load_preprocessor(config, stats: dict):
    on_cpu = copy.copy(config)
    on_cpu.device = "cpu"
    preprocessor, _ = make_smolvla_pre_post_processors(
        config=on_cpu,
        dataset_stats=stats_as_tensors(stats),
    )
    configure_prompt_tokenizer(
        preprocessor,
        max_length=config.tokenizer_max_length,
    )
    return preprocessor


@dataclass(frozen=True)
class RowPreparation:

    rows: RowPreparer
    layout_spec: LayoutSpec


def load_row_preparation(checkpoint_dir: Path) -> RowPreparation:
    pretrained_dir = checkpoint_dir / "pretrained_model"
    config = GuiVLAConfig.from_pretrained(pretrained_dir)
    config.pad_language_to = "max_length"
    processor = load_processor(config.vlm_model_name)
    vlm = AutoConfig.from_pretrained(config.vlm_model_name)
    return RowPreparation(
        RowPreparer(
            config,
            load_preprocessor(config, load_checkpoint_stats(pretrained_dir)),
            read_pixel_stats(processor.image_processor),
        ),
        build_layout_spec(
            config,
            processor.tokenizer,
            vlm,
            timestamp_ids={},
        ),
    )


def _apply_quantization(policy, quantize: str) -> QuantizeSummary:
    summary = quantize_policy(policy.model, quantize)
    log.info(
        "quantized policy.model (%s via %s): %d layers, %d skipped, %.1f MB -> %.1f MB (-%.1f%%)",
        summary.mode,
        summary.backend,
        summary.quantized_layers,
        summary.skipped_layers,
        summary.before_mb,
        summary.after_mb,
        summary.savings_pct,
    )
    return summary


def setup_backend(
    policy,
    preprocessor,
    action_stats: dict,
    *,
    pointer_fp32: bool = False,
    compile_model: bool = False,
    quantize: str | None = None,
    use_cuda_graphs: bool = False,
) -> PyTorchBackend:
    summary: QuantizeSummary | None = None
    if quantize and quantize.strip().lower() != "none":
        summary = _apply_quantization(policy, quantize)
    backend = PyTorchBackend(policy, preprocessor, action_stats)
    backend.quantize_summary = summary
    if pointer_fp32:
        policy.model.pointer_head.use_fp32()
    if compile_model:
        eager_encode = policy.model.encode_prefix
        if isinstance(eager_encode, _CompiledFallback):
            eager_encode = eager_encode.orig_fn
        try:
            compiled = torch.compile(eager_encode, mode="reduce-overhead")
        except Exception as exc:  # pragma: no cover - optional wrap-time failure
            log.warning(
                "torch.compile unavailable, continuing uncompiled: %s", exc
            )
        else:
            policy.model.encode_prefix = _CompiledFallback(
                eager_encode,
                compiled,
                backend,
            )
            backend.compile_active = True
    if use_cuda_graphs:
        backend.enable_cuda_graphs()
    return backend
