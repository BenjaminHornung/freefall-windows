import asyncio
import json
import os
import shutil
import tempfile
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
    MODEL_REPO,
    PRETRAINED_DIR,
    PRETRAINED_FILES,
    PROCESSOR_DIR,
    PROCESSOR_FILES,
)
from vla_protocol.messages import ROW_WIDTH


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


class Runner:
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

    async def fire(self, fire: Fire) -> FireResult:
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self.run, fire
        )

    def run(self, fire: Fire) -> FireResult:
        raise NotImplementedError

    def read_fire_with_keys(
        self, fire: Fire
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[bytes]]:
        require_fire_shapes(fire, self.model_config)
        keys = [jpeg_content_key(jpeg) for jpeg in fire.jpegs]
        frames = [
            self.decode_cache.get_decoded(jpeg, decode_jpeg_chw, key=key)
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
        executor = ThreadPoolExecutor(
            max_workers=1, initializer=bind_thread, initargs=(torch.device(device),)
        )
        super().__init__(
            config,
            backend.image_pipeline,
            capture_sizes,
            executor,
            decode_cache=backend.rows.frame_cache,
        )
        self.backend = backend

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
        )
        return cls(backend, policy.config, capture_sizes, device)

    def run(self, fire: Fire) -> FireResult:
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
