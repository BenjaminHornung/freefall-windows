import asyncio
import functools
import inspect
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from dexter_model.cache import FrameDecodeCache, jpeg_content_key
from dexter_model.episode import (
    VISION_TEMPORAL_PATCH_FRAMES,
    GridSpec,
    ImagePipeline,
    PixelSize,
    ServedGrids,
    decode_jpeg_chw,
    native_grid,
)
from dexter_model.inference import (
    PyTorchBackend,
    load_checkpoint_stats,
    load_policy_and_preprocessor_for_inference,
    setup_backend,
)
from dexter_model.policy import GuiVLAConfig
from dexter_server.config import (
    CONFIG_FILE,
    DEXTER_LANE,
    MODEL_REPO,
    PRETRAINED_DIR,
    PRETRAINED_FILES,
    PROCESSOR_DIR,
    PROCESSOR_FILES,
)
from dexter_server.gpu_slot import ResidentSlot
from vla_protocol.messages import ROW_WIDTH

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServerConfig:
    n_history_cursor_states: int
    input_frame_stride_ms: int
    chunk_size: int
    history_stride: int
    action_offset: int
    control_hz: int
    action_dim: int
    click_hold_ms: int


@dataclass(frozen=True)
class Fire:
    jpegs: list[bytes]
    states: list[list[float]]
    times: list[float]
    instruction_start: float
    task: str


@dataclass(frozen=True)
class FireResult:
    actions: np.ndarray
    pointer_xy: tuple[float, float]
    task_status: tuple[float, float, float]


class ModelDirError(Exception):
    pass


def require_model_dir(model_dir: Path) -> Path:
    required = (
        *(Path(PRETRAINED_DIR) / name for name in PRETRAINED_FILES),
        *(Path(PROCESSOR_DIR) / name for name in PROCESSOR_FILES),
    )
    missing = [str(name) for name in required if not (model_dir / name).is_file()]
    if missing:
        raise ModelDirError(
            f"{model_dir} is not a model directory, it lacks {', '.join(missing)}"
        )
    return model_dir


def download_model_dir() -> Path:
    return require_model_dir(Path(snapshot_download(repo_id=MODEL_REPO)))


def place(target: Path, link: Path) -> None:
    """Makes `link` stand for `target`.

    Windows lets an account create symlinks only in Developer Mode or elevated, and
    hard links only within one volume, so the last resort is a copy.
    """
    for make in (link.symlink_to, link.hardlink_to):
        try:
            make(target)
        except OSError:
            continue
        return
    shutil.copyfile(target, link)


@contextmanager
def loadable_checkpoint(model_dir: Path) -> Iterator[Path]:
    source = model_dir / PRETRAINED_DIR
    config = json.loads((source / CONFIG_FILE).read_text())
    config["vlm_model_name"] = str((model_dir / PROCESSOR_DIR).resolve())
    config["load_vlm_weights"] = False
    with tempfile.TemporaryDirectory(prefix="dexter_checkpoint_") as scratch:
        pretrained = Path(scratch) / PRETRAINED_DIR
        pretrained.mkdir()
        for file in PRETRAINED_FILES:
            if file != CONFIG_FILE:
                place((source / file).resolve(), pretrained / file)
        (pretrained / CONFIG_FILE).write_text(json.dumps(config))
        yield Path(scratch)


class ServedSizes:
    def __init__(self, pipeline: ImagePipeline, capture_sizes: tuple[PixelSize, ...]):
        native = pipeline.native
        if native is None:
            raise ValueError("the checkpoint has no native image grid to serve")
        self.spec = GridSpec(native.factor, native.min_pixels, native.max_pixels)
        self.compiled = {self.grid_of(size) for size in capture_sizes}
        self.served = ServedGrids(
            self.spec,
            tuple(sorted((grid.width, grid.height) for grid in self.compiled)),
        )

    def grid_of(self, size: PixelSize) -> PixelSize:
        width, height = native_grid(size.width, size.height, self.spec)
        return PixelSize(width=width, height=height)

    def require(self, size: PixelSize) -> None:
        grid = self.grid_of(size)
        if grid not in self.compiled:
            served = " ".join(sorted(str(compiled) for compiled in self.compiled))
            raise ValueError(f"grid {grid} of {size} is not served; have {served}")


def require_dexter_config(config: GuiVLAConfig) -> None:
    wrong = {
        "input_frame_stride_ms": config.input_frame_stride_ms > 0,
        "enable_pointer_head": config.enable_pointer_head,
        "enable_task_status_head": config.enable_task_status_head,
        "fovea_crop_px": config.fovea_crop_px is not None,
        "action_dim": config.action_dim == ROW_WIDTH,
        "action_offset": config.action_offset >= 1,
    }
    named = sorted(name for name, fits in wrong.items() if not fits)
    if named:
        raise ValueError(
            f"this is not the Dexter-1 checkpoint, it differs in {', '.join(named)}"
        )


def describe_checkpoint(config: GuiVLAConfig) -> ServerConfig:
    return ServerConfig(
        n_history_cursor_states=config.n_history_cursor_states,
        input_frame_stride_ms=config.input_frame_stride_ms,
        chunk_size=config.chunk_size,
        history_stride=config.history_stride,
        action_offset=config.action_offset,
        control_hz=config.control_hz,
        action_dim=config.action_dim,
        click_hold_ms=config.click_hold_ms,
    )


def bind_thread(device: torch.device) -> None:
    raw_threads = os.environ.get("DEXTER_CPU_THREADS")
    if raw_threads is not None:
        torch.set_num_threads(max(1, int(raw_threads)))
    elif device.type == "cuda":
        torch.set_num_threads(1)
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device.type == "cuda":
        torch.cuda.set_device(device)


def require_fire_shapes(fire: Fire, config: GuiVLAConfig) -> None:
    if len(fire.jpegs) != VISION_TEMPORAL_PATCH_FRAMES:
        raise ValueError(f"{len(fire.jpegs)} frames, the model reads {VISION_TEMPORAL_PATCH_FRAMES}")
    expected = (config.n_history_cursor_states, config.action_dim)
    if np.shape(fire.states) != expected:
        raise ValueError(f"states {np.shape(fire.states)}, the model reads {expected}")


def accepts_keyword_argument(function: object, name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    parameter = parameters.get(name)
    if parameter is None:
        return any(
            candidate.kind is inspect.Parameter.VAR_KEYWORD
            for candidate in parameters.values()
        )
    return parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


class Runner:
    slot: ResidentSlot | None = None
    lane: str = DEXTER_LANE

    def __init__(
        self,
        config: GuiVLAConfig,
        pipeline: ImagePipeline,
        capture_sizes: tuple[PixelSize, ...],
        executor: Executor,
        *,
        decode_cache: FrameDecodeCache | None = None,
    ):
        self.model_config = config
        self.checkpoint = describe_checkpoint(config)
        self.pipeline = pipeline
        self.sizes = ServedSizes(pipeline, capture_sizes)
        self.served = self.sizes.served
        self.executor = executor
        self.decode_cache = decode_cache if decode_cache is not None else FrameDecodeCache()
        self._decode_jpeg_frame = decode_jpeg_chw
        self.last_activity_monotonic = time.monotonic()

    def bind_slot(self, slot: ResidentSlot, lane: str = DEXTER_LANE) -> None:
        """Makes every fire take the GPU slot before it touches the model."""
        self.slot = slot
        self.lane = lane

    @property
    def is_asleep(self) -> bool:
        return False

    @property
    def graphs_active(self) -> bool:
        return False

    def sleep(self) -> bool:
        return False

    def wake(self) -> bool:
        return False

    async def fire(self, fire: Fire) -> FireResult:
        self.last_activity_monotonic = time.monotonic()
        try:
            if self.slot is None:
                return await self._run_in_executor(fire)
            _, result = await self.slot.run_in_executor(
                self.lane, self.executor, self.run, fire
            )
            return result
        finally:
            self.last_activity_monotonic = time.monotonic()

    async def _run_in_executor(self, fire: Fire) -> FireResult:
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self.run, fire
        )

    async def sleep_if_idle(self, idle_unload_s: float) -> bool:
        if idle_unload_s <= 0.0:
            return False
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.executor, self._sleep_if_idle, idle_unload_s
        )

    def _sleep_if_idle(self, idle_unload_s: float) -> bool:
        if self.is_asleep:
            return False
        if time.monotonic() - self.last_activity_monotonic < idle_unload_s:
            return False
        return self.sleep()

    def run(self, fire: Fire) -> FireResult:
        raise NotImplementedError

    def read_fire_with_keys(
        self, fire: Fire
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[bytes]]:
        require_fire_shapes(fire, self.model_config)
        keys = [jpeg_content_key(jpeg) for jpeg in fire.jpegs]
        frames = [
            self.decode_cache.get_decoded(jpeg, self._decode_jpeg_frame, key=key)
            for jpeg, key in zip(fire.jpegs, keys, strict=True)
        ]
        for frame in frames:
            self.sizes.require(PixelSize(width=frame.shape[2], height=frame.shape[1]))
        return frames, [
            torch.tensor(state, dtype=torch.float32) for state in fire.states
        ], keys

    def read_fire(self, fire: Fire) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        frames, states, _ = self.read_fire_with_keys(fire)
        return frames, states


class ModelRunner(Runner):
    def __init__(
        self,
        backend: PyTorchBackend,
        config: GuiVLAConfig,
        capture_sizes: tuple[PixelSize, ...],
        device: str,
    ):
        self.target_device = torch.device(device)
        self._asleep = False
        executor = ThreadPoolExecutor(
            max_workers=1, initializer=bind_thread, initargs=(self.target_device,)
        )
        super().__init__(
            config,
            backend.image_pipeline,
            capture_sizes,
            executor,
            decode_cache=backend.rows.frame_cache,
        )
        self.backend = backend
        if accepts_keyword_argument(decode_jpeg_chw, "device"):
            self._decode_jpeg_frame = functools.partial(
                decode_jpeg_chw, device=self.target_device
            )

    @classmethod
    def load(
        cls,
        model_dir: Path,
        device: str,
        capture_sizes: tuple[PixelSize, ...],
        *,
        dtype: str | torch.dtype | None = "auto",
        compile_model: bool = False,
        quantize: str | None = None,
        use_cuda_graphs: bool = False,
    ) -> "ModelRunner":
        bind_thread(torch.device(device))
        with loadable_checkpoint(model_dir) as checkpoint_dir:
            policy, preprocessor, _ = load_policy_and_preprocessor_for_inference(
                checkpoint_dir, device, dtype=dtype
            )
            stats = load_checkpoint_stats(checkpoint_dir / PRETRAINED_DIR)
        require_dexter_config(policy.config)
        backend = setup_backend(
            policy,
            preprocessor,
            stats["action"],
            pointer_fp32=True,
            compile_model=compile_model,
            quantize=quantize,
            use_cuda_graphs=use_cuda_graphs,
        )
        return cls(backend, policy.config, capture_sizes, device)

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    @property
    def graphs_active(self) -> bool:
        return bool(getattr(self.backend, "cuda_graphs_active", False))

    def _vram_allocated_mb(self) -> float | None:
        try:
            allocated = torch.cuda.memory_allocated(self.target_device)
        except Exception:
            return None
        return allocated / (1024 * 1024)

    def _keep_pointer_head_fp32(self) -> None:
        pointer_head = getattr(
            getattr(self.backend.policy, "model", None), "pointer_head", None
        )
        use_fp32 = getattr(pointer_head, "use_fp32", None)
        if callable(use_fp32):
            use_fp32()

    def sleep(self) -> bool:
        if self.target_device.type != "cuda" or self._asleep:
            return False
        allocated_before_mb = self._vram_allocated_mb()
        backend_sleep = getattr(self.backend, "sleep", None)
        if callable(backend_sleep):
            backend_sleep()
        else:
            self.backend.policy.to("cpu")
            torch.cuda.empty_cache()
        self._asleep = True
        allocated_after_mb = self._vram_allocated_mb()
        if allocated_before_mb is not None and allocated_after_mb is not None:
            freed_mb = max(0.0, allocated_before_mb - allocated_after_mb)
            log.info(
                "auto-sleep: unloaded the model from %s; VRAM allocated "
                "%.1f MB -> %.1f MB (%.1f MB freed)",
                self.target_device,
                allocated_before_mb,
                allocated_after_mb,
                freed_mb,
            )
        else:
            log.info("auto-sleep: unloaded the model from %s", self.target_device)
        return True

    def wake(self) -> bool:
        if not self._asleep:
            return False
        started = time.perf_counter()
        backend_wake = getattr(self.backend, "wake", None)
        if callable(backend_wake):
            backend_wake()
        else:
            self.backend.policy.to(self.target_device)
        self._keep_pointer_head_fp32()
        self._asleep = False
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        log.info(
            "auto-sleep: woke the model on %s in %.1f ms",
            self.target_device,
            elapsed_ms,
        )
        return True

    def run(self, fire: Fire) -> FireResult:
        if self._asleep:
            self.wake()
        self.last_activity_monotonic = time.monotonic()
        try:
            frames, states, keys = self.read_fire_with_keys(fire)
            batch = self.backend.prepare_batch(
                [frames],
                [states],
                [fire.task],
                obs_times_B=[fire.times],
                frame_keys_B=[keys],
            )
            actions, _, raw, pointer, status = self.backend.run_prepared(batch)
            if not np.isfinite(raw).all():
                raise ValueError("the model returned a non-finite chunk")
            return FireResult(
                actions[0], tuple(pointer[0].tolist()), tuple(status[0].tolist())
            )
        finally:
            self.last_activity_monotonic = time.monotonic()
