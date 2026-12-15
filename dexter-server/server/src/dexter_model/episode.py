from __future__ import annotations

import math
import io
import os
import re
from enum import IntEnum
from collections.abc import Collection, Sequence, Iterator
from dataclasses import dataclass
from bisect import bisect_right, bisect_left
from typing import Any

import torch
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf

try:
    from torchvision.io import ImageReadMode, decode_jpeg as _tv_decode_jpeg
except Exception:  # pragma: no cover - optional fallback when libjpeg op unavailable
    ImageReadMode = None  # type: ignore[assignment]
    _tv_decode_jpeg = None  # type: ignore[assignment]

from dexter_model.cache import FrameDecodeCache
from dexter_model.prompt import (
    format_task_prompt,
    normalize_instruction,
    split_baked_device,
)
from dexter_model.config import (
    ACTION_BATCH_NDIM,
    CURSOR_DIM,
    DEFAULT_CLICK_HOLD_MS,
    FOVEA_BOX_KEY,
    FOVEA_KEY,
    FOVEA_KEYS,
    IMAGE_CHANNELS,
    IMAGE_KEY,
    IMAGE_NDIM,
    MIN_STEP_ROWS,
    SOURCE_SCREEN_WH,
    STEP_ACTION_DIM,
    STEP_GESTURE,
    TASK_STATUS,
    TIME_EPS_S,
    VISION_TEMPORAL_PATCH_FRAMES,
)


class TaskStatus(IntEnum):
    IN_PROGRESS = 0
    COMPLETE = 1
    IMPOSSIBLE = 2

    @classmethod
    def crossed(
        cls,
        probabilities: tuple[float, float, float],
        complete_threshold: float,
        impossible_threshold: float,
    ) -> TaskStatus | None:
        complete = probabilities[cls.COMPLETE]
        impossible = probabilities[cls.IMPOSSIBLE]
        crosses_complete = complete >= complete_threshold
        crosses_impossible = impossible >= impossible_threshold
        if crosses_complete and (not crosses_impossible or complete >= impossible):
            return cls.COMPLETE
        return cls.IMPOSSIBLE if crosses_impossible else None


class StepGesture(IntEnum):

    UP = 0
    HOLD = 1
    CLICK = 2
    DOUBLE_CLICK = 3
    RIGHT_CLICK = 4
    SCROLL_UP = 5
    SCROLL_DOWN = 6


NOT_WHILE_LEFT_HELD = frozenset(
    {StepGesture.RIGHT_CLICK, StepGesture.SCROLL_UP, StepGesture.SCROLL_DOWN}
)


class ActionDim(IntEnum):
    X = 0
    Y = 1
    CLICK_LEFT = 2
    CLICK_RIGHT = 3
    SCROLL_V = 4


ACTION_DIM: int = len(ActionDim)
CLICK_DIMS: tuple[int, ...] = (int(ActionDim.CLICK_LEFT), int(ActionDim.CLICK_RIGHT))


def to_cpu(tensor: Tensor | None) -> Tensor | None:
    return None if tensor is None else tensor.cpu()


def upload(tensor: Tensor, device: torch.device | str) -> Tensor:
    return tensor.to(device, non_blocking=torch.device(device).type == "cuda")


@dataclass(frozen=True)
class GridSpec:

    factor: int
    min_pixels: int
    max_pixels: int


@dataclass(frozen=True)
class ServedGrids:

    spec: GridSpec
    grids: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PixelSize:

    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class PixelRect:

    x: int
    y: int
    w: int
    h: int


class TargetNotServed(RuntimeError):
    pass


@dataclass(frozen=True)
class CaptureFit:

    grid: tuple[int, int] | None
    size: tuple[int, int] | None

    def __post_init__(self) -> None:
        if (self.grid is None) == (self.size is None):
            raise ValueError(
                f"a capture fit sets exactly one of grid and size, got {self}"
            )


def native_grid(width: int, height: int, spec: GridSpec) -> tuple[int, int]:
    grid_h, grid_w = smart_resize(
        height,
        width,
        factor=spec.factor,
        min_pixels=spec.min_pixels,
        max_pixels=spec.max_pixels,
    )
    return grid_w, grid_h


def fit_capture(
    width: int,
    height: int,
    grids: Collection[tuple[int, int]],
    spec: GridSpec,
    room: tuple[int, int],
) -> CaptureFit | None:
    if not grids:
        raise ValueError("no compiled grid to fit a capture to")
    own = native_grid(width, height, spec)
    if own in grids:
        return CaptureFit(grid=own, size=None)
    crops = [
        crop for grid in grids if (crop := largest_crop(width, height, grid, spec))
    ]
    if crops:
        return CaptureFit(grid=None, size=max(crops, key=area))
    grows = [
        grow
        for grid in grids
        if (grow := smallest_grow(width, height, grid, spec, room))
    ]
    if grows:
        return CaptureFit(grid=None, size=min(grows, key=area))
    return None


def largest_crop(
    width: int, height: int, grid: tuple[int, int], spec: GridSpec
) -> tuple[int, int] | None:
    best = None
    for crop_h in range(height, grid[1] - spec.factor // 2 - 1, -1):
        narrowest, widest = landing_widths(crop_h, grid, spec)
        widest = min(width, widest)
        if best is not None and widest * crop_h <= area(best):
            break
        crop_w = next(
            (
                w
                for w in range(widest, narrowest - 1, -1)
                if native_grid(w, crop_h, spec) == grid
            ),
            None,
        )
        if crop_w is not None and (best is None or crop_w * crop_h > area(best)):
            best = (crop_w, crop_h)
    return best


def smallest_grow(
    width: int,
    height: int,
    grid: tuple[int, int],
    spec: GridSpec,
    room: tuple[int, int],
) -> tuple[int, int] | None:
    best = None
    for grow_h in range(height, room[1] + 1):
        narrowest, widest = landing_widths(grow_h, grid, spec)
        narrowest = max(width, narrowest)
        if best is not None and narrowest * grow_h >= area(best):
            break
        grow_w = next(
            (
                w
                for w in range(narrowest, min(widest, room[0]) + 1)
                if native_grid(w, grow_h, spec) == grid
            ),
            None,
        )
        if grow_w is not None and (best is None or grow_w * grow_h < area(best)):
            best = (grow_w, grow_h)
    return best


def landing_widths(
    height: int, grid: tuple[int, int], spec: GridSpec
) -> tuple[int, int]:
    slack = spec.factor / grid[0] + spec.factor / grid[1]
    exact = height * grid[0] / grid[1]
    return max(1, math.floor(exact * (1 - slack))), math.ceil(exact * (1 + slack))


def area(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def fit_target(
    rect: PixelRect,
    frame: PixelSize,
    displays: Sequence[PixelRect],
    served: ServedGrids | None,
) -> PixelRect:
    if served is None:
        return rect
    if native_grid(frame.width, frame.height, served.spec) in served.grids:
        return rect
    display = display_holding(displays, rect)
    fit = fit_capture(
        frame.width, frame.height, served.grids, served.spec, (display.w, display.h)
    )
    if fit is None:
        raise TargetNotServed(
            f"a {frame} capture fits none of the served grids "
            f"{', '.join(f'{w}x{h}' for w, h in served.grids)}, inside a {display.w}x{display.h} display"
        )
    if fit.size is None:
        raise AssertionError(
            f"fit_capture fit the {frame} capture on its own grid, which is not served"
        )
    if frame != PixelSize(rect.w, rect.h):
        raise TargetNotServed(
            f"the {rect.w}x{rect.h} target captures at {frame}; "
            "fitting it needs one frame pixel per screen point"
        )
    return place_centered(PixelSize(*fit.size), rect, display)


def display_holding(displays: Sequence[PixelRect], rect: PixelRect) -> PixelRect:
    center_x, center_y = rect.x + rect.w // 2, rect.y + rect.h // 2
    for display in displays:
        if (
            display.x <= center_x < display.x + display.w
            and display.y <= center_y < display.y + display.h
        ):
            return display
    raise TargetNotServed(f"no display holds the center of the target {rect}")


def place_centered(size: PixelSize, rect: PixelRect, display: PixelRect) -> PixelRect:
    if size.width > display.w or size.height > display.h:
        raise TargetNotServed(
            f"a {size} capture does not fit the {display.w}x{display.h} display"
        )
    x = rect.x + (rect.w - size.width) // 2
    y = rect.y + (rect.h - size.height) // 2
    x = min(max(x, display.x), display.x + display.w - size.width)
    y = min(max(y, display.y), display.y + display.h - size.height)
    return PixelRect(x, y, size.width, size.height)


def validate_source_screen_wh(source_wh: torch.Tensor | None) -> None:
    if source_wh is None:
        return
    if (
        source_wh.ndim not in (1, 2)
        or source_wh.shape[-1:] != (2,)
        or not (torch.isfinite(source_wh) & (source_wh > 0)).all()
    ):
        raise ValueError("source screen dimensions must be positive finite W/H values")


@dataclass(frozen=True)
class Fovea:
    image: torch.Tensor
    box: torch.Tensor

    def build_sample(self) -> dict[str, torch.Tensor]:
        return {FOVEA_KEY: self.image, FOVEA_BOX_KEY: self.box}


@dataclass(frozen=True)
class NativeFrameSpec:

    factor: int
    min_pixels: int
    max_pixels: int
    fovea_crop_px: int | None
    fovea_render_px: int | None

    @property
    def grid(self) -> GridSpec:
        return GridSpec(self.factor, self.min_pixels, self.max_pixels)

    @classmethod
    def from_policy(cls, policy_cfg, stats) -> NativeFrameSpec:
        return cls(
            factor=stats.factor,
            min_pixels=stats.min_pixels,
            max_pixels=min(stats.max_pixels, policy_cfg.effective_max_image_pixels),
            fovea_crop_px=policy_cfg.fovea_crop_px,
            fovea_render_px=policy_cfg.fovea_render_px,
        )


def find_stackable_input_frames(frames: list[torch.Tensor]) -> tuple[int, int]:
    earlier, newest = frames
    return (0, 1) if earlier.shape == newest.shape else (1, 1)


def resize_native(frames: torch.Tensor, spec: NativeFrameSpec) -> torch.Tensor:
    if frames.dtype != torch.uint8:
        assert_native_frame(frames, "resize_native")
    if frames.shape[-3] != IMAGE_CHANNELS:
        raise ValueError(f"resize_native: expected {IMAGE_CHANNELS} channels")
    height, width = frames.shape[-2:]
    grid_w, grid_h = native_grid(width, height, spec.grid)
    if (width, height) == (grid_w, grid_h):
        return frames
    return _resize_bilinear(frames, grid_h, grid_w)


def _resize_bilinear(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize native CHW frames, keeping CUDA tensors on the GPU."""
    if not frames.is_cuda:
        return tvf.resize(
            frames, [height, width], InterpolationMode.BILINEAR, antialias=True
        )
    shape = frames.shape
    channels, old_height, old_width = shape[-3:]
    image = frames.reshape(-1, channels, old_height, old_width)
    original_dtype = image.dtype
    if original_dtype not in (torch.float32, torch.float64):
        image = image.to(torch.float32)
    image = F.interpolate(
        image,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    if original_dtype == torch.uint8:
        image = image.round_().to(torch.uint8)
    elif image.dtype != original_dtype:
        image = image.to(original_dtype)
    return image.reshape(*shape[:-2], height, width)


def compute_fovea_origin(
    center_px: torch.Tensor, window: int, frame_hw: tuple[int, int]
) -> torch.Tensor:
    height, width = frame_hw
    slack = torch.tensor([width - window, height - window], device=center_px.device)
    zero = torch.zeros_like(slack)
    return (center_px - window // 2).clamp(
        min=torch.minimum(slack, zero), max=torch.maximum(slack, zero)
    )


def crop_clamped(
    frame: torch.Tensor, cursor: torch.Tensor, window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not bool(torch.isfinite(cursor).all()):
        raise ValueError(f"fovea cursor is not finite: {cursor.tolist()}")
    height, width = frame.shape[-2:]
    scale = torch.tensor([width, height], dtype=torch.float32, device=cursor.device)
    center_px = (cursor.to(torch.float32) * scale).round().to(torch.long)
    origin = compute_fovea_origin(center_px, window, (height, width))
    box = torch.cat([origin / scale, window / scale])
    x0, y0 = origin.tolist()
    if window <= min(height, width):
        return frame[..., y0 : y0 + window, x0 : x0 + window], box
    crop = frame.new_zeros((*frame.shape[:-2], window, window))
    src_x, src_y = max(x0, 0), max(y0, 0)
    end_x, end_y = min(x0 + window, width), min(y0 + window, height)
    crop[..., src_y - y0 : end_y - y0, src_x - x0 : end_x - x0] = frame[
        ..., src_y:end_y, src_x:end_x
    ]
    return crop, box


def render_fovea(
    frame: torch.Tensor, cursor: torch.Tensor, spec: NativeFrameSpec
) -> Fovea:
    if spec.fovea_crop_px is None or spec.fovea_render_px is None:
        raise ValueError("render_fovea requires crop and render sizes")
    assert_native_frame(frame, "render_fovea")
    crop, box = crop_clamped(frame, cursor, spec.fovea_crop_px)
    image = _resize_bilinear(crop, spec.fovea_render_px, spec.fovea_render_px)
    return Fovea(image, box)


def jpeg_to_uint8_chw(image: np.ndarray) -> torch.Tensor:
    if (
        image.ndim != IMAGE_NDIM
        or image.shape[2] != IMAGE_CHANNELS
        or image.dtype != np.uint8
    ):
        raise ValueError(f"expected (H, W, 3) uint8, got {image.shape}/{image.dtype}")
    return torch.from_numpy(image.copy()).permute(2, 0, 1).contiguous()


_NVJPEG_CUDA_OK: bool | None = None
_NVJPEG_DISABLE_VALUES = frozenset({"1", "true", "yes"})


def _nvjpeg_disabled() -> bool:
    return (
        os.environ.get("DEXTER_DISABLE_NVJPEG", "").strip().lower()
        in _NVJPEG_DISABLE_VALUES
    )


def _probe_nvjpeg_cuda() -> bool:
    if _tv_decode_jpeg is None or ImageReadMode is None:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        probe = io.BytesIO()
        Image.new("RGB", (2, 2), (0, 0, 0)).save(probe, format="JPEG", quality=75)
        encoded = torch.frombuffer(bytearray(probe.getvalue()), dtype=torch.uint8)
        decoded = _tv_decode_jpeg(
            encoded, mode=ImageReadMode.RGB, device=torch.device("cuda")
        )
        return (
            decoded.is_cuda
            and decoded.ndim == IMAGE_NDIM
            and decoded.shape[0] == IMAGE_CHANNELS
            and decoded.dtype == torch.uint8
        )
    except Exception:
        return False


def nvjpeg_cuda_available() -> bool:
    global _NVJPEG_CUDA_OK
    if _nvjpeg_disabled() or _tv_decode_jpeg is None or ImageReadMode is None:
        return False
    if _NVJPEG_CUDA_OK is False:
        return False
    if not torch.cuda.is_available():
        return False
    if _NVJPEG_CUDA_OK is None:
        _NVJPEG_CUDA_OK = _probe_nvjpeg_cuda()
    return _NVJPEG_CUDA_OK


def _decode_jpeg_cpu(data: bytes) -> torch.Tensor:
    if _tv_decode_jpeg is not None and ImageReadMode is not None:
        try:
            encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            decoded = _tv_decode_jpeg(encoded, mode=ImageReadMode.RGB)
            if (
                decoded.ndim == 3
                and decoded.shape[0] == IMAGE_CHANNELS
                and decoded.dtype == torch.uint8
            ):
                return decoded.contiguous()
        except Exception:
            pass
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            return jpeg_to_uint8_chw(np.array(image.convert("RGB")))
    except Exception as error:
        raise ValueError(f"a frame is no JPEG: {error}") from error


def decode_jpeg_chw(
    data: bytes, *, device: str | torch.device | None = None
) -> torch.Tensor:
    global _NVJPEG_CUDA_OK
    if not data:
        raise ValueError("a frame is no JPEG: empty payload")
    target = None if device is None else torch.device(device)
    if target is not None and target.type == "cuda" and nvjpeg_cuda_available():
        try:
            encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            decoded = _tv_decode_jpeg(encoded, mode=ImageReadMode.RGB, device=target)
            if (
                decoded.is_cuda
                and decoded.ndim == IMAGE_NDIM
                and decoded.shape[0] == IMAGE_CHANNELS
                and decoded.dtype == torch.uint8
            ):
                return decoded.contiguous()
            _NVJPEG_CUDA_OK = False
        except Exception:
            _NVJPEG_CUDA_OK = False
    frame = _decode_jpeg_cpu(data)
    return frame if target is None else upload(frame, target)


def assert_uint8(frames: torch.Tensor, context: str) -> None:
    if frames.dtype != torch.uint8:
        raise ValueError(f"{context}: frames are {frames.dtype} (expected uint8)")


def assert_native_frame(frames: torch.Tensor, context: str) -> None:
    if frames.shape[-3] != IMAGE_CHANNELS:
        raise ValueError(
            f"{context}: native frame has {frames.shape[-3]} channels (expected 3, CHW)"
        )
    if frames.dtype == torch.uint8:
        return
    if frames.dtype in (torch.float32, torch.float16, torch.bfloat16):
        lo, hi = frames.min().item(), frames.max().item()
        if lo < 0.0 or hi > 1.0:
            raise ValueError(
                f"{context}: native float frame has values in [{lo:.3f}, {hi:.3f}] "
                "(expected [0, 1]; the model's prepare_pixels normalizes, so the "
                "loader must not)"
            )
        return
    raise ValueError(
        f"{context}: native frame dtype is {frames.dtype} (expected uint8 or float in [0, 1])"
    )


@dataclass(frozen=True)
class ImagePipeline:

    native: NativeFrameSpec | None

    @classmethod
    def build(cls, native: NativeFrameSpec | None = None) -> ImagePipeline:
        return cls(native)

    def build_image_inputs(self, frames: torch.Tensor, state: torch.Tensor) -> dict:
        inputs = {
            IMAGE_KEY: self.resize_uint8(frames),
            SOURCE_SCREEN_WH: torch.tensor(
                [frames.shape[-1], frames.shape[-2]], dtype=torch.float32
            ),
        }
        fovea = self.prepare_fovea(frames, state)
        if fovea is not None:
            inputs.update(fovea.build_sample())
        return inputs

    def build_image_inputs_cached(
        self,
        frames: list[torch.Tensor],
        state: torch.Tensor,
        *,
        frame_keys: list[bytes] | None = None,
        cache: FrameDecodeCache | None = None,
    ) -> dict:
        order = find_stackable_input_frames(frames)
        newest = frames[order[-1]]

        def _resize_one(idx: int) -> torch.Tensor:
            frame = frames[idx]
            if self.native is None:
                assert_native_frame(frame, "ImagePipeline.resize_uint8")
                return frame
            spec = self.native
            if cache is not None and frame_keys is not None and idx < len(frame_keys):
                spec_key = (spec.grid, str(frame.device), frame.dtype)
                return cache.get_native(
                    frame_keys[idx],
                    spec_key,
                    lambda f=frame, s=spec: resize_native(f, s),
                )
            return resize_native(frame, spec)

        if order[0] == order[1]:
            resized0 = _resize_one(order[0])
            resized_frames = [resized0, resized0]
        else:
            resized_frames = [_resize_one(order[0]), _resize_one(order[1])]

        inputs = {
            IMAGE_KEY: torch.stack(resized_frames),
            SOURCE_SCREEN_WH: torch.tensor(
                [newest.shape[-1], newest.shape[-2]], dtype=torch.float32
            ),
        }
        fovea = self.prepare_fovea(frames, state)
        if fovea is not None:
            inputs.update(fovea.build_sample())
        return inputs

    def resize_uint8(self, frames: torch.Tensor) -> torch.Tensor:
        if self.native is None:
            assert_native_frame(frames, "ImagePipeline.resize_uint8")
            return frames
        return resize_native(frames, self.native)

    def prepare_fovea(self, frames: torch.Tensor | list[torch.Tensor], state: torch.Tensor) -> Fovea | None:
        if self.native is None or self.native.fovea_crop_px is None:
            return None
        return render_fovea(frames[-1], state[-1, :2], self.native)


@dataclass(frozen=True)
class RegularFrameTimes:

    start_s: float
    period_s: float
    count: int

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int | slice) -> float | RegularFrameTimes:
        if isinstance(index, slice):
            start, stop, step = index.indices(self.count)
            if step != 1:
                raise ValueError("RegularFrameTimes only supports unit-step slices")
            return RegularFrameTimes(
                self.start_s + start * self.period_s, self.period_s, stop - start
            )
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        return self.start_s + index * self.period_s


@dataclass(frozen=True)
class PlacedClick:

    button: ActionDim
    press_row: int
    release_row: int | None
    first_step: int
    stop_step: int


def button_is_down(value):
    return value != 0


def press_starts(down: np.ndarray) -> np.ndarray:
    return down & ~np.concatenate(([False], down[:-1]))


def place_clicks(
    src: np.ndarray,
    src_times: np.ndarray,
    grid: RegularFrameTimes,
    src_period_s: float,
    click_hold_ms: int,
) -> list[PlacedClick]:
    placer = _ClickPlacer(src_times, grid, src_period_s, click_hold_ms)
    return [
        click
        for button in map(ActionDim, CLICK_DIMS)
        for click in placer.place_button(button_is_down(src[:, button]), button)
    ]


def place_history_clicks(
    states: np.ndarray,
    times: np.ndarray,
    src_period_s: float,
    control_hz: int,
    click_hold_ms: int,
    origin_s: float | None = None,
) -> np.ndarray:
    placed = states.copy()
    placed[:, CLICK_DIMS] = 0.0
    for click, rows in history_click_rows(
        states, times, src_period_s, control_hz, click_hold_ms, origin_s
    ):
        placed[rows, click.button] = 1.0
    return placed


def history_click_rows(
    states: np.ndarray,
    times: np.ndarray,
    src_period_s: float,
    control_hz: int,
    click_hold_ms: int,
    origin_s: float | None = None,
) -> Iterator[tuple[PlacedClick, slice]]:
    origin = float(times[0]) if origin_s is None else origin_s
    steps = np.rint((times - origin) * control_hz).astype(np.int64)
    if np.any(np.diff(steps) < 0):
        raise ValueError("history times must not go backward")
    grid = RegularFrameTimes(origin, 1.0 / control_hz, int(steps[-1]) + 1)
    for click in place_clicks(states, times, grid, src_period_s, click_hold_ms):
        first, stop = np.searchsorted(steps, [click.first_step, click.stop_step])
        yield click, slice(first, stop)


def history_click_reach_s(click_hold_ms: int, control_hz: int) -> float:
    return click_hold_ms / 1000 + 3 / control_hz


class _ClickPlacer:

    def __init__(
        self,
        src_times: np.ndarray,
        grid: RegularFrameTimes,
        src_period_s: float,
        click_hold_ms: int,
    ) -> None:
        self.src_times = src_times
        self.grid = grid
        self.hold_s = click_hold_ms / 1000
        self.hold_steps = math.floor((self.hold_s + TIME_EPS_S) / grid.period_s)
        if self.hold_steps < 1:
            raise ValueError(
                f"a {click_hold_ms} ms click is shorter than one grid step"
            )
        self.src_period_s = src_period_s

    def place_button(self, down: np.ndarray, button: ActionDim) -> list[PlacedClick]:
        presses = np.flatnonzero(press_starts(down)).tolist()
        ups = np.flatnonzero(~down)
        after = np.searchsorted(ups, presses)
        releases = [int(ups[index]) if index < len(ups) else None for index in after]
        firsts = [self._find_nearest_step(row) for row in presses]
        for index in range(len(firsts) - 2, -1, -1):
            firsts[index] = min(firsts[index], firsts[index + 1] - 2)
        followers = [*firsts[1:], None]
        return [
            self._place_press(button, row, release, first, following)
            for row, release, first, following in zip(
                presses, releases, firsts, followers[: len(firsts)], strict=True
            )
        ]

    def _place_press(
        self,
        button: ActionDim,
        row: int,
        release: int | None,
        first: int,
        following: int | None,
    ) -> PlacedClick:
        up_s = (
            self.src_times[-1] + self.src_period_s
            if release is None
            else self.src_times[release]
        )
        short = up_s - self.src_times[row] < self.hold_s - TIME_EPS_S
        if short:
            stop = first + self.hold_steps
        else:
            stop = self._find_release_step(release)
        if following is not None:
            stop = min(stop, following - 1)
        return PlacedClick(button, row, release, first, max(stop, first + 1))

    def _find_release_step(self, release: int | None) -> int:
        return len(self.grid) if release is None else self._find_nearest_step(release)

    def _find_nearest_step(self, row: int) -> int:
        grid = self.grid
        step = self._snap_to_step(self.src_times[row])
        first_s = self.src_times[0]
        stop_s = self.src_times[-1] + self.src_period_s
        if grid.start_s + step * grid.period_s >= stop_s - TIME_EPS_S:
            step -= 1
        if grid.start_s + step * grid.period_s < first_s - TIME_EPS_S:
            step += 1
        return max(step, 0)

    def _snap_to_step(self, time_s: float) -> int:
        grid = self.grid
        return math.floor((time_s - grid.start_s + TIME_EPS_S) / grid.period_s + 0.5)


def map_control_to_native_frame(
    control_idx: int, native_fps: int, control_hz: int
) -> int:
    return round(control_idx * native_fps / control_hz)


def obs_history_native_offsets(
    obs_history: int, history_stride: int, native_fps: int, control_hz: int
) -> list[int]:
    return [
        map_control_to_native_frame(
            -(obs_history - 1 - h) * history_stride, native_fps, control_hz
        )
        for h in range(obs_history)
    ]


def obs_history_rows(
    origins: np.ndarray, offsets: Sequence[int], n_frames: int
) -> np.ndarray:
    return clamp_rows(origins[:, None] + np.asarray(offsets), n_frames)


def find_input_frame_slots(times: Sequence[float], stride_ms: int) -> tuple[int, int]:
    newest = len(times) - 1
    earlier = bisect_right(times, times[newest] - stride_ms / 1000 + TIME_EPS_S) - 1
    return (earlier if earlier >= 0 else newest, newest)


def clamp_rows(rows: np.ndarray, n_rows: int) -> np.ndarray:
    return np.minimum(np.maximum(rows, 0), n_rows - 1)


@dataclass(frozen=True)
class HistoryWindow[Frame]:

    frames: list[Frame]
    input_frame_ids: list[int]
    states: list[list[float]]
    frame_ids: list[int]
    times: list[float]


class ObservationHistory[Frame]:

    def __init__(
        self,
        offsets: list[int],
        *,
        input_frame_stride_ms: int,
        frames_kept: int,
        control_hz: int,
    ):
        self.offsets = offsets
        self.input_frame_stride_ms = input_frame_stride_ms
        self.frames_kept = frames_kept
        self.control_hz = control_hz
        self._frames: list[Frame | None] = []
        self._states: list[list[float]] = []
        self._frame_ids: list[int] = []
        self._times: list[float] = []
        self._task_switches: list[tuple[int, str]] = []
        self._button_down_rows: list[int] = []

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def frame_ids(self) -> Sequence[int]:
        return self._frame_ids

    @property
    def newest_state(self) -> list[float] | None:
        return self._states[-1] if self._states else None

    def drop_newest(self) -> None:
        for buffer in (self._frames, self._states, self._frame_ids, self._times):
            buffer.pop()
        if self._button_down_rows and self._button_down_rows[-1] == len(self._states):
            self._button_down_rows.pop()

    def append(
        self, frame: Frame | None, state: list[float], frame_id: int, t: float
    ) -> None:
        if self._times and t < self._times[-1]:
            raise ValueError(
                f"observation {frame_id} at t={t} is before the newest one at t={self._times[-1]}"
            )
        self._frames.append(frame)
        if len(self._frames) > self.frames_kept:
            self._frames[-self.frames_kept - 1] = None
        if any(
            press_starts(np.array([self._was_down(dim), _is_down(state, dim)]))[1]
            for dim in CLICK_DIMS
        ):
            self._button_down_rows.append(len(self._states))
        self._states.append(state)
        self._frame_ids.append(frame_id)
        self._times.append(t)

    def _was_down(self, dim: int) -> bool:
        return bool(self._states) and _is_down(self._states[-1], dim)

    def clear(self) -> None:
        for buffer in (
            self._frames,
            self._states,
            self._frame_ids,
            self._times,
            self._button_down_rows,
        ):
            buffer.clear()
        self.forget_task_switches()

    def switch_task(self, task: str, frame_id: int) -> None:
        if self._task_switches and frame_id < self._task_switches[-1][0]:
            raise ValueError(
                f"task switch at frame {frame_id} precedes the one at "
                f"frame {self._task_switches[-1][0]}"
            )
        self._task_switches.append((frame_id, task))

    def forget_task_switches(self) -> None:
        self._task_switches.clear()

    def task_in_force(self, configured: str, frame_id: int) -> str:
        task = configured
        for switch_frame, switched in self._task_switches:
            if frame_id >= switch_frame:
                task = switched
        return task

    def instruction_start(self, frame_id: int) -> float:
        self._require_rows("instruction_start")
        start_frame = max(
            (switch for switch, _ in self._task_switches if switch <= frame_id),
            default=self._frame_ids[0],
        )
        row = bisect_left(self._frame_ids, start_frame)
        if row == len(self._frame_ids):
            raise ValueError(
                f"the instruction in force at frame {frame_id} starts at frame {start_frame}, "
                f"after the newest observation {self._frame_ids[-1]}"
            )
        return self._times[row]

    def _require_rows(self, what: str) -> None:
        if not self._frame_ids:
            raise ValueError(f"{what} needs an observation, and the history is empty")

    def read_window(self, end: int, click_hold_ms: int) -> HistoryWindow[Frame]:
        rows = self._rows(end)
        start = self._placement_start(rows[0], click_hold_ms)
        placed = _place_buttons(
            self._states[start : end + 1],
            self._times[start : end + 1],
            self.control_hz,
            click_hold_ms,
            self._times[0],
        )
        inputs = self._input_rows(end)
        return HistoryWindow(
            frames=[self._require_frame(row) for row in inputs],
            input_frame_ids=[self._frame_ids[row] for row in inputs],
            states=[placed[row - start] for row in rows],
            frame_ids=[self._frame_ids[row] for row in rows],
            times=[self._times[row] for row in rows],
        )

    def _placement_start(self, first_read: int, click_hold_ms: int) -> int:
        period_s = 1.0 / self.control_hz
        last_press = bisect_right(self._button_down_rows, first_read) - 1
        reach_s = self._times[first_read] - history_click_reach_s(
            click_hold_ms, self.control_hz
        )
        if last_press >= 0:
            reach_s = min(
                reach_s, self._times[self._button_down_rows[last_press]] - period_s
            )
        start = bisect_right(self._times, reach_s) - 1
        while start > 0 and any(
            _is_down(self._states[start], dim) for dim in CLICK_DIMS
        ):
            start = (
                self._button_down_rows[bisect_right(self._button_down_rows, start) - 1]
                - 1
            )
        return max(start, 0)

    def _input_rows(self, end: int) -> list[int]:
        rows = self._rows(end)
        slots = find_input_frame_slots(
            [self._times[row] for row in rows], self.input_frame_stride_ms
        )
        return [rows[slot] for slot in slots]

    def _require_frame(self, row: int) -> Frame:
        frame = self._frames[row]
        if frame is None:
            raise ValueError(
                f"observation {self._frame_ids[row]} has no frame, and the model reads it"
            )
        return frame

    def _rows(self, end: int) -> list[int]:
        return obs_history_rows(np.array([end]), self.offsets, end + 1)[0].tolist()


def _is_down(state: list[float], dim: int) -> bool:
    return dim < len(state) and bool(button_is_down(state[dim]))


def _place_buttons(
    states: list[list[float]],
    times: list[float],
    control_hz: int,
    click_hold_ms: int,
    origin_s: float,
) -> list[list[float]]:
    width = len(states[0])
    rows = np.zeros((len(states), ACTION_DIM), dtype=np.float32)
    rows[:, :width] = states
    placed = place_history_clicks(
        rows,
        np.asarray(times, dtype=np.float64),
        1.0 / control_hz,
        control_hz,
        click_hold_ms,
        origin_s,
    )
    return placed[:, :width].tolist()


def require_prompt_tokenizer_processor(preprocessor) -> TokenizerProcessorStep:
    processor = find_prompt_tokenizer_processor(preprocessor)
    if processor is None:
        raise ValueError("preprocessor has no tokenizer processor")
    return processor


def find_prompt_tokenizer_processor(preprocessor) -> TokenizerProcessorStep | None:
    from lerobot.processor.tokenizer_processor import TokenizerProcessorStep

    for processor in getattr(preprocessor, "steps", ()):
        if isinstance(processor, TokenizerProcessorStep):
            return processor
    return None


def obs_frame_dt(row_times: Any) -> np.ndarray:
    times = np.asarray(row_times, dtype=np.float32).astype(np.float64)
    if times.size == 0:
        raise ValueError("obs_frame_dt requires at least one row time")
    return (times - times[..., -1:]).astype(np.float32)
