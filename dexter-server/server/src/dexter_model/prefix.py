import functools
import math
import threading
from dataclasses import dataclass, fields, replace
from enum import Enum, IntEnum
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from lerobot.utils.constants import (
    OBS_STATE,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.masking_utils import create_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionAttention,
    Qwen3_5VisionBlock,
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
    l2norm,
    torch_chunk_gated_delta_rule,
)
from transformers.utils import is_flash_attn_2_available

from dexter_model.cache import VisionEmbedCache
from dexter_model.config import (
    FLAT_POSITION_BL_NDIM,
    HOST_FIELDS,
    MROPE_POSITION_NDIM,
    NATIVE_FRAMES_BTCHW_NDIM,
    PREFIX_LAYOUT,
    STATE_HISTORY_BKD_NDIM,
    STATE_WITHOUT_HISTORY_NDIM,
    TEXT_AND_MROPE_ROWS,
    TIMESTAMP_FORMAT,
    VLM_PREFIX,
)
from dexter_model.episode import (
    GridSpec,
    native_grid,
    upload,
    MIN_STEP_ROWS,
    STEP_ACTION_DIM,
    FOVEA_BOX_KEY,
    FOVEA_KEY,
    to_cpu,
)


def make_patch_positions(grid: tuple[int, int]) -> Tensor:
    grid_h, grid_w = grid
    return torch.stack(
        [
            torch.arange(grid_h).repeat_interleave(grid_w),
            torch.arange(grid_w).repeat(grid_h),
        ],
        dim=1,
    )


def patch_under(points: Tensor, grid: tuple[int, int]) -> Tensor:
    if min(grid) <= 0:
        raise ValueError("patch grid dimensions must be positive")
    rows, columns = grid
    columns_rows = torch.tensor((columns, rows), device=points.device)
    column_row = (points.float().clamp(0.0, 1.0) * columns_rows).floor().long()
    column_row = torch.minimum(column_row, columns_rows - 1)
    row_column = column_row.flip(-1)
    return row_column


def build_patch_geometry(grid: tuple[int, int], box: Tensor) -> tuple[Tensor, Tensor]:
    if min(grid) <= 0 or box.shape != (4,):
        raise ValueError(
            "patch geometry requires a positive grid and a four-value crop box"
        )
    height, width = grid
    xy = _patch_centres(grid).to(device=box.device, dtype=torch.float32)
    size = box[2:] / box.new_tensor([width, height])
    return box[:2] + (xy + 0.5) * size, size.expand(len(xy), -1)


@functools.lru_cache(maxsize=64)
def _patch_centres(grid: tuple[int, int]) -> Tensor:
    return make_patch_positions(grid).flip(-1).to(torch.float32)


@dataclass(frozen=True)
class PixelStats:

    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    factor: int
    min_pixels: int
    max_pixels: int


def compute_native_image_size(
    height: int,
    width: int,
    stats: PixelStats,
    max_image_pixels: int | None = None,
) -> tuple[int, int]:
    max_pixels = (
        stats.max_pixels
        if max_image_pixels is None
        else min(stats.max_pixels, max_image_pixels)
    )
    grid_w, grid_h = native_grid(
        width, height, GridSpec(stats.factor, stats.min_pixels, max_pixels)
    )
    return grid_h, grid_w


def merged_token_grid(
    size: tuple[int, int], stats: PixelStats, max_pixels: int
) -> tuple[int, int]:
    height, width = compute_native_image_size(*size, stats, max_pixels)
    return height // stats.factor, width // stats.factor


def prepare_pixels_native(
    img: Tensor,
    stats: PixelStats,
    max_image_pixels: int | None,
) -> Tensor:
    h, w = img.shape[-2:]
    target = compute_native_image_size(h, w, stats, max_image_pixels)
    if (h, w) != target:
        img = F.interpolate(
            img, size=target, mode="bilinear", align_corners=False, antialias=True
        )
    return normalize_pixels(img, stats)


def prepare_pixels_exact(img: Tensor, stats: PixelStats, size: int) -> Tensor:
    assert_fovea_grid(size, stats)
    img = F.interpolate(
        img, size=(size, size), mode="bilinear", align_corners=False, antialias=True
    )
    return normalize_pixels(img, stats)


_PIXEL_NORM_LOCK = threading.RLock()
_PIXEL_NORM_CACHE: dict[
    tuple[tuple[float, ...], tuple[float, ...], torch.dtype, str], tuple[Tensor, Tensor]
] = {}
_PIXEL_NORM_CACHE_LIMIT = 32


def normalize_pixels(img: Tensor, stats: PixelStats) -> Tensor:
    key = (stats.mean, stats.std, img.dtype, str(img.device))
    with _PIXEL_NORM_LOCK:
        cached = _PIXEL_NORM_CACHE.get(key)
    if cached is None:
        mean = upload(
            torch.tensor(stats.mean, dtype=img.dtype).view(1, -1, 1, 1), img.device
        )
        std = upload(
            torch.tensor(stats.std, dtype=img.dtype).view(1, -1, 1, 1), img.device
        )
        cached = (mean, std)
        with _PIXEL_NORM_LOCK:
            if len(_PIXEL_NORM_CACHE) >= _PIXEL_NORM_CACHE_LIMIT:
                _PIXEL_NORM_CACHE.pop(next(iter(_PIXEL_NORM_CACHE)))
            _PIXEL_NORM_CACHE[key] = cached
    else:
        mean, std = cached
    return (img - mean) / std


def clear_pixel_norm_cache() -> None:
    with _PIXEL_NORM_LOCK:
        _PIXEL_NORM_CACHE.clear()


def assert_fovea_grid(render_px: int, stats: PixelStats) -> None:
    if render_px % stats.factor:
        raise ValueError(
            f"fovea render size {render_px} is not a multiple of the processor "
            f"factor {stats.factor}; the merged grid would not divide evenly into "
            f"{render_px / stats.factor} tokens per side"
        )


def read_native_frames(config, batch) -> list[Tensor]:
    present_img_keys = [key for key in config.image_features if key in batch]
    if len(present_img_keys) != 1:
        raise ValueError(
            f"native image handling expects exactly one image key; got "
            f"{present_img_keys} (image_features: {config.image_features})"
        )
    raw = batch[present_img_keys[0]]
    if isinstance(raw, torch.Tensor):
        if raw.ndim != NATIVE_FRAMES_BTCHW_NDIM:
            raise ValueError(
                f"native image tensor must be (B, T, C, H, W); got {tuple(raw.shape)}"
            )
        raw = [raw[b] for b in range(raw.shape[0])]
    return raw


def pad_token_rows(rows: list[Tensor]) -> tuple[Tensor, Tensor]:
    counts = [row.shape[0] for row in rows]
    n_max = max(counts)
    embeds = rows[0].new_zeros(len(rows), n_max, rows[0].shape[-1])
    mask = torch.zeros(len(rows), n_max, dtype=torch.bool)
    for i, row in enumerate(rows):
        embeds[i, : counts[i]] = row
        mask[i, : counts[i]] = True
    return embeds, mask


def assert_fovea_present(config, fovea_images: list[Tensor] | None) -> None:
    if config.fovea_crop_px is not None and fovea_images is None:
        raise ValueError(
            "fovea_crop_px is configured but no fovea images reached the prefix"
        )


@dataclass(frozen=True)
class TokenCounts:
    prompt: list[int]
    image: list[int]


@dataclass
class PrefixBatch:
    embs: Tensor
    pad_masks: Tensor
    att_masks: Tensor
    position_ids: Tensor | None
    image_mask: Tensor | None = None
    prompt_mask: Tensor | None = None
    image_positions: Tensor | None = None
    image_sizes: Tensor | None = None
    head_tokens: int = 0
    image_is_crop: Tensor | None = None
    token_counts: TokenCounts | None = None
    is_unpadded_causal: bool = False

    def count_prompt_tokens(self) -> list[int]:
        if self.token_counts is not None:
            return self.token_counts.prompt
        return self._count(self.prompt_mask)

    def count_image_tokens(self) -> list[int]:
        if self.token_counts is not None:
            return self.token_counts.image
        return self._count(self.image_mask)

    def _count(self, mask: Tensor | None) -> list[int]:
        if mask is None:
            raise ValueError("token counts require the tokens' mask")
        return (mask & self.pad_masks).sum(-1).tolist()

    def select_head_hidden(
        self, hidden: Tensor, *, from_end: int = 1, count: int = 1
    ) -> Tensor:
        if count < 1 or from_end < count or from_end > self.head_tokens:
            raise ValueError("requested head token is absent from the prefix")
        sample = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        offsets = torch.arange(from_end, from_end - count, -1, device=hidden.device)
        return hidden[sample, self.pad_masks.sum(1)[:, None] - offsets].flatten(1)


def head_token_offsets(
    *,
    status: bool,
    pointer: bool,
    intent: bool,
    status_count: int = 1,
    shared_action_count: int | None = None,
) -> dict[str, int]:
    if shared_action_count is not None and not (pointer and intent):
        raise ValueError(
            "shared action tokens are read by both the pointer and the intent readouts"
        )
    active = ["status"] * (status_count if status else 0)
    active += (
        ["action"] * shared_action_count
        if shared_action_count is not None
        else ["pointer"] * int(pointer) + ["intent"] * int(intent)
    )
    offsets = {name: len(active) - active.index(name) for name in dict.fromkeys(active)}
    if shared_action_count is not None:
        offsets["pointer"] = offsets["intent"] = offsets.pop("action")
    return offsets


class BackboneKind(str, Enum):
    QWEN3_5 = "qwen3_5"


class ActionExpertKind(str, Enum):
    STEP = "step"


@dataclass
class VisionFields:
    fovea_crop_px: int | None = None
    fovea_render_px: int | None = None
    max_lm_image_tokens: int | None = None
    resize_imgs_with_padding: tuple[int, int] | None = None


@dataclass
class AuxiliaryHeadFields:
    enable_pointer_head: bool = False
    pointer_global_first: bool = False
    pointer_head_hidden_size: int = 64
    enable_task_status_head: bool = False
    status_token_count: int = 1
    shared_action_token_count: int | None = None
    enable_intent_token: bool = False

    @property
    def action_token_count(self) -> int:
        return self.shared_action_token_count or 1


def validate_auxiliary_fields(cfg) -> None:
    for name in ("status_token_count", "shared_action_token_count"):
        count = getattr(cfg, name)
        if name == "shared_action_token_count" and count is None:
            continue
        if type(count) is not int or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg.pointer_head_hidden_size <= 0:
        raise ValueError("pointer_head_hidden_size must be positive")
    requirements = [
        (
            not cfg.enable_pointer_head,
            "the step expert needs the pointer head for the step's x,y",
        ),
        (
            not cfg.enable_intent_token,
            "the step expert reads the intent token; set enable_intent_token: true",
        ),
        (
            cfg.action_dim != STEP_ACTION_DIM,
            f"the step expert writes x, y, both buttons and scroll; set action_dim: {STEP_ACTION_DIM}",
        ),
        (cfg.history_stride != 1, "a played step history needs history_stride: 1"),
        (
            cfg.chunk_size < MIN_STEP_ROWS,
            f"a step plays a double click on {MIN_STEP_ROWS} rows; set chunk_size >= {MIN_STEP_ROWS}",
        ),
        (
            cfg.action_offset < 1,
            "a step's labels read the button on the row before it; set action_offset >= 1",
        ),
    ]
    broken = next((fix for is_broken, fix in requirements if is_broken), None)
    if broken is not None:
        raise ValueError(broken)


def state_with_history(batch) -> Tensor:
    state = batch[OBS_STATE]
    if state.ndim == STATE_WITHOUT_HISTORY_NDIM:
        return state.unsqueeze(1)
    return state


def cursor_unit_xy(state: Tensor) -> Tensor:
    return (state[..., :2].float() + 1) / 2


Grid = tuple[int, int]


class Segment(IntEnum):

    TEXT = 0
    STATE = 1
    FOVEA = 2
    HEAD = 4
    FRAME = 5


class LayoutConfig(Protocol):

    n_history_cursor_states: int
    action_offset: int
    chunk_size: int
    enable_pointer_head: bool
    fovea_crop_px: int | None
    fovea_render_px: Any

    @property
    def effective_max_image_pixels(self) -> int: ...

    @property
    def image_features(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class LayoutSpec:

    config: LayoutConfig
    tokenizer: Callable[..., Any]
    timestamp_ids: dict[str, tuple[int, ...]]
    vision_start_id: int
    vision_end_id: int
    head_tokens: int


@dataclass(frozen=True)
class LayoutInputs:
    lang_tokens: Tensor
    lang_masks: Tensor
    state: Tensor
    obs_dt: Tensor
    frame_grids: Sequence[Grid]
    fovea_grids: Sequence[Grid] | None = None
    fovea_boxes: Tensor | None = None


@dataclass(frozen=True)
class PrefixLayout:

    token_ids: Tensor
    segment: Tensor
    index: Tensor
    pad_masks: Tensor
    att_masks: Tensor
    positions: Tensor
    image_positions: Tensor
    image_sizes: Tensor
    prompt_lengths: Tensor

    def to(self, device) -> "PrefixLayout":
        moved = {
            field.name: upload(getattr(self, field.name), device)
            for field in fields(self)
            if field.name not in HOST_FIELDS
        }
        return replace(self, **moved)


@dataclass(frozen=True)
class ImageSpan:

    start: int
    grid: Grid

    def patch_position(self, row_col: Tensor) -> Tensor:
        t = torch.full((row_col.shape[0],), self.start)
        return torch.stack(
            [t, self.start + row_col[:, 0], self.start + row_col[:, 1]], dim=0
        )


class SampleLayout:

    def __init__(self) -> None:
        self.token_ids: list[int] = []
        self.segments: list[Tensor] = []
        self.indices: list[Tensor] = []
        self.positions: list[Tensor] = []
        self.images: list[tuple[int, Tensor, Tensor]] = []
        self.pending: list[tuple[int, Tensor, ImageSpan]] = []
        self.length = 0
        self.pos = 0

    def add_text(self, ids: Sequence[int]) -> None:
        self._add_sequential(Segment.TEXT, len(self.token_ids), len(ids))
        self.token_ids.extend(ids)

    def add_head_tokens(self, count: int) -> None:
        self._add_sequential(Segment.HEAD, 0, count)

    def add_image(
        self, segment: int, grid: Grid, box: Tensor, inside: ImageSpan | None = None
    ) -> ImageSpan:
        span = ImageSpan(self.pos, grid)
        centres, sizes = build_patch_geometry(grid, box)
        self.images.append((self.length, centres, sizes))
        positions = (
            vision_position_block(self.pos, *grid)
            if inside is None
            else inside.patch_position(patch_under(centres, inside.grid))
        )
        self._append(segment, 0, positions)
        self.pos += max(grid)
        return span

    def add_state(self, row: int, *, linked: bool) -> int:
        slot = self.length
        if linked:
            self._append(Segment.STATE, row, torch.zeros(3, 1, dtype=torch.long))
        else:
            self._add_sequential(Segment.STATE, row, 1)
        return slot

    def place_state(self, slot: int, cursor_unit: Tensor, span: ImageSpan) -> None:
        self.pending.append((slot, cursor_unit, span))

    def finish(self) -> "SampleSlots":
        positions = torch.cat(self.positions, dim=1)
        for span in dict.fromkeys(span for _, _, span in self.pending):
            slots = [slot for slot, _, pending in self.pending if pending == span]
            cursors = torch.stack(
                [c for _, c, pending in self.pending if pending == span]
            )
            positions[:, slots] = span.patch_position(patch_under(cursors, span.grid))
        image_positions = torch.zeros(self.length, 2)
        image_sizes = torch.zeros(self.length, 2)
        for offset, centres, sizes in self.images:
            image_positions[offset : offset + centres.shape[0]] = centres
            image_sizes[offset : offset + sizes.shape[0]] = sizes
        return SampleSlots(
            token_ids=self.token_ids,
            segment=torch.cat(self.segments),
            index=torch.cat(self.indices),
            positions=positions,
            image_positions=image_positions,
            image_sizes=image_sizes,
        )

    def _add_sequential(self, segment: int, first: int, n: int) -> None:
        self._append(segment, first, text_position_block(self.pos, n))
        self.pos += n

    def _append(self, segment: int, first: int, positions: Tensor) -> None:
        n = positions.shape[1]
        self.segments.append(torch.full((n,), int(segment), dtype=torch.long))
        self.indices.append(torch.arange(first, first + n))
        self.positions.append(positions)
        self.length += n


@dataclass(frozen=True)
class SampleSlots:

    token_ids: list[int]
    segment: Tensor
    index: Tensor
    positions: Tensor
    image_positions: Tensor
    image_sizes: Tensor


def build_batch_layout(
    spec: LayoutSpec, stats: PixelStats, batch: dict, obs_dt: Tensor
) -> PrefixLayout:
    config = spec.config
    sizes = [tuple(sample.shape[-2:]) for sample in read_native_frames(config, batch)]
    return build_prefix_layout(
        spec,
        LayoutInputs(
            lang_tokens=batch[OBS_LANGUAGE_TOKENS].cpu(),
            lang_masks=batch[OBS_LANGUAGE_ATTENTION_MASK].cpu(),
            state=state_with_history(batch).cpu(),
            obs_dt=obs_dt.cpu(),
            frame_grids=[
                merged_token_grid(size, stats, config.effective_max_image_pixels)
                for size in sizes
            ],
            fovea_grids=(
                [(config.fovea_render_px // stats.factor,) * 2] * len(sizes)
                if FOVEA_KEY in batch
                else None
            ),
            fovea_boxes=to_cpu(batch.get(FOVEA_BOX_KEY)),
        ),
    )


def build_prefix_layout(spec: LayoutSpec, inputs: LayoutInputs) -> PrefixLayout:
    validate_layout_inputs(spec, inputs)
    timestamps = rebase_obs_dt(inputs.obs_dt).tolist()
    layouts = [
        _as_batch_of_one(_lay_out_sample(spec, inputs, b, timestamps[b]), prompt)
        for b, prompt in enumerate(inputs.lang_masks.sum(-1).tolist())
    ]
    return stack_layouts(layouts)


def _as_batch_of_one(sample: "SampleSlots", prompt: int) -> PrefixLayout:
    real = torch.ones(1, len(sample.segment), dtype=torch.bool)
    return PrefixLayout(
        token_ids=torch.tensor(sample.token_ids)[None],
        segment=sample.segment[None],
        index=sample.index[None],
        pad_masks=real,
        att_masks=real,
        positions=sample.positions.T.contiguous()[None],
        image_positions=sample.image_positions[None],
        image_sizes=sample.image_sizes[None],
        prompt_lengths=torch.tensor([prompt]),
    )


def stack_layouts(layouts: Sequence[PrefixLayout]) -> PrefixLayout:
    if len(layouts) == 1:
        return layouts[0]
    return PrefixLayout(
        **{
            field.name: _cat_padded([getattr(layout, field.name) for layout in layouts])
            for field in fields(PrefixLayout)
        }
    )


def _cat_padded(parts: list[Tensor]) -> Tensor:
    if parts[0].ndim == 1:
        return torch.cat(parts)
    return pad_rows([row for part in parts for row in part], None)


def pad_rows(rows: list[Tensor], length: int | None) -> Tensor:
    length = max(row.shape[0] for row in rows) if length is None else length
    padded = rows[0].new_zeros(len(rows), length, *rows[0].shape[1:])
    for b, row in enumerate(rows):
        padded[b, : row.shape[0]] = row
    return padded


def validate_layout_inputs(spec: LayoutSpec, inputs: LayoutInputs) -> None:
    config, state, obs_dt = spec.config, inputs.state, inputs.obs_dt
    if (
        state.ndim != STATE_HISTORY_BKD_NDIM
        or state.shape[1] != config.n_history_cursor_states
    ):
        raise ValueError(
            f"native prefix needs one state row per configured obs step: state "
            f"{tuple(state.shape)}, n_history_cursor_states {config.n_history_cursor_states}"
        )
    if obs_dt.shape[1] != state.shape[1]:
        raise ValueError(
            f"obs_dt {tuple(obs_dt.shape)} does not cover {state.shape[1]} state rows"
        )
    if config.enable_pointer_head and not inputs.lang_masks.any(-1).all():
        raise ValueError("pointer scores require prompt tokens in every sample")
    _validate_grids(inputs)


def _validate_grids(inputs: LayoutInputs) -> None:
    if not all(min(grid) for grid in inputs.frame_grids):
        raise ValueError("a prefix needs image tokens in every sample")


def _lay_out_sample(
    spec: LayoutSpec, inputs: LayoutInputs, b: int, timestamps: list[float]
) -> SampleSlots:
    prompt_ids = inputs.lang_tokens[b][inputs.lang_masks[b].bool()].tolist()
    state_count = len(timestamps)
    timestamp_blocks = []
    for row in range(state_count):
        rows_before_newest = state_count - 1 - row
        if rows_before_newest and row_has_timestamp(spec.config, rows_before_newest):
            timestamp_blocks.append(timestamp_token_ids(spec, timestamps[row]))
    frame_grid = tuple(inputs.frame_grids[b])
    fovea_grid = (
        None if inputs.fovea_grids is None else tuple(inputs.fovea_grids[b])
    )
    fovea_box = None if inputs.fovea_boxes is None else inputs.fovea_boxes[b]
    if fovea_grid is not None and fovea_box is None:
        raise ValueError("the fovea is placed by its crop box, but no boxes arrived")
    template = _cached_layout_template(
        spec,
        prompt_ids,
        frame_grid,
        fovea_grid,
        tuple(timestamp_blocks),
        state_count,
    )
    return _apply_layout_template(
        template, cursor_unit_xy(inputs.state[b]), fovea_box
    )


@dataclass(frozen=True)
class _LayoutTemplate:
    token_ids: tuple[int, ...]
    segment: Tensor
    index: Tensor
    positions: Tensor
    image_positions: Tensor
    image_sizes: Tensor
    state_slots: Tensor
    frame_span: ImageSpan
    fovea_grid: Grid | None
    fovea_slots: tuple[int, int] | None


_LAYOUT_TEMPLATE_LOCK = threading.RLock()
_LAYOUT_TEMPLATE_CACHE: OrderedDict[tuple[Any, ...], _LayoutTemplate] = OrderedDict()
_LAYOUT_TEMPLATE_LIMIT = 32


def _cached_layout_template(
    spec: LayoutSpec,
    prompt_ids: list[int],
    frame_grid: Grid,
    fovea_grid: Grid | None,
    timestamp_blocks: tuple[tuple[int, ...], ...],
    state_count: int,
) -> _LayoutTemplate:
    key = (
        spec.vision_start_id,
        spec.vision_end_id,
        spec.head_tokens,
        spec.config.action_offset,
        spec.config.chunk_size,
        tuple(prompt_ids),
        frame_grid,
        fovea_grid,
        timestamp_blocks,
        state_count,
    )
    with _LAYOUT_TEMPLATE_LOCK:
        cached = _LAYOUT_TEMPLATE_CACHE.get(key)
        if cached is not None:
            _LAYOUT_TEMPLATE_CACHE.move_to_end(key)
            return cached
    template = _build_layout_template(
        spec, prompt_ids, frame_grid, fovea_grid, timestamp_blocks, state_count
    )
    with _LAYOUT_TEMPLATE_LOCK:
        _LAYOUT_TEMPLATE_CACHE[key] = template
        _LAYOUT_TEMPLATE_CACHE.move_to_end(key)
        while len(_LAYOUT_TEMPLATE_CACHE) > _LAYOUT_TEMPLATE_LIMIT:
            _LAYOUT_TEMPLATE_CACHE.popitem(last=False)
    return template


def _build_layout_template(
    spec: LayoutSpec,
    prompt_ids: list[int],
    frame_grid: Grid,
    fovea_grid: Grid | None,
    timestamp_blocks: tuple[tuple[int, ...], ...],
    state_count: int,
) -> _LayoutTemplate:
    sample = SampleLayout()
    sample.add_text(prompt_ids)
    frame_span = _add_frame(sample, frame_grid, spec)
    fovea_slots = _add_fovea_placeholder(sample, fovea_grid, spec)
    state_slots = _add_history_rows(sample, state_count, timestamp_blocks, spec)
    if spec.head_tokens:
        sample.add_head_tokens(spec.head_tokens)
    slots = sample.finish()
    return _LayoutTemplate(
        token_ids=tuple(slots.token_ids),
        segment=slots.segment,
        index=slots.index,
        positions=slots.positions,
        image_positions=slots.image_positions,
        image_sizes=slots.image_sizes,
        state_slots=torch.tensor(state_slots, dtype=torch.long),
        frame_span=frame_span,
        fovea_grid=fovea_grid,
        fovea_slots=fovea_slots,
    )


def _apply_layout_template(
    template: _LayoutTemplate, cursors: Tensor, fovea_box: Tensor | None
) -> SampleSlots:
    positions = template.positions.clone()
    if template.state_slots.numel():
        positions[:, template.state_slots] = template.frame_span.patch_position(
            patch_under(cursors, template.frame_span.grid)
        )
    image_positions = template.image_positions.clone()
    image_sizes = template.image_sizes.clone()
    if template.fovea_grid is not None:
        assert template.fovea_slots is not None
        if fovea_box is None:
            raise ValueError("the fovea is placed by its crop box, but no boxes arrived")
        centres, sizes = build_patch_geometry(template.fovea_grid, fovea_box)
        start, stop = template.fovea_slots
        image_positions[start:stop] = centres
        image_sizes[start:stop] = sizes
        positions[:, start:stop] = template.frame_span.patch_position(
            patch_under(centres, template.frame_span.grid)
        )
    return SampleSlots(
        token_ids=list(template.token_ids),
        segment=template.segment.clone(),
        index=template.index.clone(),
        positions=positions,
        image_positions=image_positions,
        image_sizes=image_sizes,
    )


def _add_history_rows(
    sample: SampleLayout,
    state_count: int,
    timestamp_blocks: tuple[tuple[int, ...], ...],
    spec: LayoutSpec,
) -> list[int]:
    timestamp_index = 0
    slots = []
    for row in range(state_count):
        rows_before_newest = state_count - 1 - row
        if rows_before_newest and row_has_timestamp(spec.config, rows_before_newest):
            sample.add_text(timestamp_blocks[timestamp_index])
            timestamp_index += 1
        slots.append(sample.add_state(row, linked=True))
    return slots


def _add_frame(sample: SampleLayout, grid: Grid, spec: LayoutSpec) -> ImageSpan:
    whole = torch.tensor([0.0, 0.0, 1.0, 1.0])
    return _add_image_group(spec, sample, Segment.FRAME, grid, whole)


def _add_image_group(
    spec: LayoutSpec,
    sample: SampleLayout,
    segment: int,
    grid: Grid,
    box: Tensor,
    inside: ImageSpan | None = None,
) -> ImageSpan:
    sample.add_text([spec.vision_start_id])
    span = sample.add_image(segment, grid, box, inside)
    sample.add_text([spec.vision_end_id])
    return span


def _add_fovea_placeholder(
    sample: SampleLayout, fovea_grid: Grid | None, spec: LayoutSpec
) -> tuple[int, int] | None:
    if fovea_grid is None:
        return None
    sample.add_text([spec.vision_start_id])
    count = fovea_grid[0] * fovea_grid[1]
    offset = sample.length
    placeholder = torch.zeros(count, 2)
    sample.images.append((offset, placeholder, placeholder))
    sample._append(Segment.FOVEA, 0, torch.zeros(3, count, dtype=torch.long))
    sample.pos += max(fovea_grid)
    sample.add_text([spec.vision_end_id])
    return offset, offset + count


def row_has_timestamp(config, rows_before_newest: int) -> bool:
    return (rows_before_newest - config.action_offset) % config.chunk_size == 0


def format_timestamp(seconds: float) -> str:
    return TIMESTAMP_FORMAT.format(seconds)


def rebase_obs_dt(obs_dt: Tensor) -> Tensor:
    return obs_dt - obs_dt[:, :1]


def timestamp_token_ids(spec: LayoutSpec, seconds: float) -> tuple[int, ...]:
    text = format_timestamp(seconds)
    ids = spec.timestamp_ids.get(text)
    if ids is None:
        ids = spec.timestamp_ids[text] = tokenize_timestamp(spec, seconds)
    return ids


def tokenize_timestamp(spec: LayoutSpec, seconds: float) -> tuple[int, ...]:
    text = format_timestamp(seconds)
    ids = tuple(spec.tokenizer(text, add_special_tokens=False).input_ids)
    if not ids:
        raise ValueError(f"tokenizer produced no ids for timestamp {text!r}")
    return ids


def text_position_block(start: int, n: int) -> Tensor:
    return torch.arange(start, start + n).unsqueeze(0).expand(3, n)


@functools.lru_cache(maxsize=64)
def vision_position_block(start: int, h_m: int, w_m: int) -> Tensor:
    t = torch.full((h_m * w_m,), start)
    h = torch.arange(start, start + h_m).repeat_interleave(w_m)
    w = torch.arange(start, start + w_m).repeat(h_m)
    return torch.stack([t, h, w], dim=0)


def build_native_prefix(
    model,
    images: list[Tensor],
    projection_state: Tensor,
    layout: PrefixLayout,
    fovea_images: list[Tensor] | None = None,
    *,
    frame_cache_keys: Sequence[Any] | None = None,
    fovea_cache_keys: Sequence[Any] | None = None,
) -> PrefixBatch:
    assert_fovea_present(model.config, fovea_images)
    factor = merged_patch_pixels(model.vlm_with_expert.vlm.config.vision_config)
    frame_grids = [rendered_grid(sample.shape[-2:], factor) for sample in images]
    fovea_grids = (
        None
        if fovea_images is None
        else [rendered_grid(crop.shape[-2:], factor) for crop in fovea_images]
    )
    require_layout_fits(
        layout,
        frame_grids,
        n_states=projection_state.shape[1],
        fovea_grids=fovea_grids,
        head_tokens=(
            0 if model.head_tokens is None else model.head_tokens.num_embeddings
        ),
    )
    is_unpadded_causal = (not layout.pad_masks.is_cuda) and bool(
        layout.pad_masks.all().item() and layout.att_masks.all().item()
    )
    return fill_prefix(
        model,
        layout.to(model.vlm_with_expert.vlm.device),
        images,
        projection_state,
        fovea_images=fovea_images,
        token_counts=count_layout_tokens(layout),
        head_tokens=count_head_slots(layout),
        frame_cache_keys=frame_cache_keys,
        fovea_cache_keys=fovea_cache_keys,
        is_unpadded_causal=is_unpadded_causal,
    )


def count_layout_tokens(layout: PrefixLayout) -> TokenCounts:
    image_segments = (layout.segment == Segment.FRAME) | (
        layout.segment == Segment.FOVEA
    )
    return TokenCounts(
        prompt=layout.prompt_lengths.tolist(), image=image_segments.sum(-1).tolist()
    )


def count_head_slots(layout: PrefixLayout) -> int:
    return int((layout.segment == Segment.HEAD).sum(-1).max())


def require_layout_fits(
    layout: PrefixLayout,
    token_grids: list[Grid],
    *,
    n_states: int,
    fovea_grids: list[Grid] | None,
    head_tokens: int,
) -> None:
    for b, grid in enumerate(token_grids):
        fovea = 0 if fovea_grids is None else fovea_grids[b][0] * fovea_grids[b][1]
        encoded: dict[int, int] = {
            Segment.STATE: n_states,
            Segment.HEAD: head_tokens,
            Segment.FOVEA: fovea,
            Segment.FRAME: grid[0] * grid[1],
        }
        unique_segments, counts = torch.unique(
            layout.segment[b][layout.pad_masks[b]], return_counts=True
        )
        named = {
            int(segment): int(count)
            for segment, count in zip(
                unique_segments.tolist(), counts.tolist(), strict=True
            )
        }
        read = {segment: named.pop(int(segment), 0) for segment in encoded}
        shapes = {int(Segment.FRAME): grid}
        if fovea_grids is not None:
            shapes[int(Segment.FOVEA)] = fovea_grids[b]
        shapes_fit = all(
            _slots_have_grid(layout, b, segment, shape)
            for segment, shape in shapes.items()
        )
        if not shapes_fit or read != encoded or named.keys() - {Segment.TEXT}:
            raise ValueError(
                f"sample {b}: the prefix layout names {read} tokens per segment and {dict(named)} "
                f"besides, but the model call encodes {encoded} with frames of {grid[0]}x{grid[1]}"
            )


def _slots_have_grid(layout: PrefixLayout, b: int, segment: int, grid: Grid) -> bool:
    rows_cols = layout.image_positions[b][layout.segment[b] == segment]
    return (
        len(rows_cols[:, 0].unique()) == grid[1]
        and len(rows_cols[:, 1].unique()) == grid[0]
    )


def fill_prefix(
    model,
    layout: PrefixLayout,
    images: list[Tensor],
    projection_state: Tensor,
    *,
    fovea_images: list[Tensor] | None,
    token_counts: TokenCounts,
    head_tokens: int,
    frame_cache_keys: Sequence[Any] | None = None,
    fovea_cache_keys: Sequence[Any] | None = None,
    is_unpadded_causal: bool = False,
) -> PrefixBatch:
    backbone = model.vlm_with_expert
    text = backbone.embed_language_tokens(layout.token_ids)
    frames, _, _ = backbone.embed_images_native(images, cache_keys=frame_cache_keys)
    state = model.state_proj(projection_state.to(dtype=model.state_proj.weight.dtype))
    sources: dict[int, Tensor] = {
        Segment.TEXT: text,
        Segment.STATE: state.to(text.dtype),
    }
    if fovea_images is not None:
        fovea, _, _ = backbone.embed_images_native(
            fovea_images, cache_keys=fovea_cache_keys
        )
        sources[Segment.FOVEA] = fovea.to(text.dtype)
    if model.head_tokens is not None:
        sources[Segment.HEAD] = model.head_tokens.weight.to(text.dtype).expand(
            len(images), -1, -1
        )
    sources[Segment.FRAME] = frames.to(text.dtype)
    return assemble_prefix_batch(
        layout,
        gather_slots(layout, sources),
        token_counts,
        head_tokens,
        is_unpadded_causal=is_unpadded_causal,
    )


def assemble_prefix_batch(
    layout: PrefixLayout,
    embs: Tensor,
    token_counts: TokenCounts,
    head_tokens: int,
    *,
    is_unpadded_causal: bool = False,
) -> PrefixBatch:
    return PrefixBatch(
        embs=embs,
        pad_masks=layout.pad_masks,
        att_masks=layout.att_masks,
        position_ids=layout.positions.permute(2, 0, 1),
        head_tokens=head_tokens,
        image_mask=layout.image_sizes.gt(0).all(-1),
        prompt_mask=(
            _cached_position_range(embs.shape[1], embs.device)[None]
            < upload(layout.prompt_lengths, embs.device)[:, None]
        ),
        image_positions=layout.image_positions,
        image_sizes=layout.image_sizes,
        image_is_crop=layout.segment == Segment.FOVEA,
        token_counts=token_counts,
        is_unpadded_causal=is_unpadded_causal,
    )


def gather_slots(layout: PrefixLayout, sources: dict[int, Tensor]) -> Tensor:
    offsets = [0] * (max(sources) + 1)
    total = 0
    for segment, source in sources.items():
        offsets[segment] = total
        total += source.shape[1]
    starts = torch.tensor(offsets, dtype=torch.long, device=layout.segment.device)
    bank = torch.cat(list(sources.values()), dim=1)
    slots = (starts[layout.segment] + layout.index)[..., None].expand(
        -1, -1, bank.shape[-1]
    )
    return bank.gather(1, slots).masked_fill(~layout.pad_masks[..., None], 0)


def read_layout_spec(model) -> LayoutSpec:
    backbone = model.vlm_with_expert
    return build_layout_spec(
        model.config,
        backbone.processor.tokenizer,
        backbone.vlm.config,
        timestamp_ids=model.timestamp_id_cache,
    )


def build_layout_spec(config, tokenizer, vlm_config, *, timestamp_ids) -> LayoutSpec:
    return LayoutSpec(
        config=config,
        tokenizer=tokenizer,
        vision_start_id=vlm_config.vision_start_token_id,
        vision_end_id=vlm_config.vision_end_token_id,
        head_tokens=config.head_token_count,
        timestamp_ids=timestamp_ids,
    )


def merged_patch_pixels(vision_config) -> int:
    return int(vision_config.patch_size) * int(vision_config.spatial_merge_size)


def rendered_grid(size: tuple[int, int], factor: int) -> Grid:
    return size[0] // factor, size[1] // factor


def split_position_rows(
    position_ids: Tensor, batch_size: int, seq_len: int
) -> tuple[Tensor, Tensor | None]:
    if position_ids.ndim == FLAT_POSITION_BL_NDIM:
        position_ids = position_ids[None, ...].expand(
            TEXT_AND_MROPE_ROWS, batch_size, seq_len
        )
    if (
        position_ids.ndim == MROPE_POSITION_NDIM
        and position_ids.shape[0] == TEXT_AND_MROPE_ROWS
    ):
        return position_ids[1:], position_ids[0]
    return position_ids, None


@dataclass(frozen=True)
class GridInputs:

    pos_embeds: Tensor
    cos: Tensor
    sin: Tensor


def build_grid_inputs(visual: nn.Module, grid_thw: Tensor) -> GridInputs:
    rotary = visual.rot_pos_emb(grid_thw)
    emb = torch.cat((rotary, rotary), dim=-1)
    return GridInputs(visual.fast_pos_embed_interpolate(grid_thw), emb.cos(), emb.sin())


def encode_same_size_images(
    visual: nn.Module, flat_patches: Tensor, grid: GridInputs, count: int
) -> Tensor:
    hidden = visual.patch_embed(flat_patches) + grid.pos_embeds.repeat(count, 1)
    for block in cast(nn.ModuleList, visual.blocks):
        hidden = _block(block, hidden, grid, count)
    return visual.merger(hidden)


def _block(
    block: Qwen3_5VisionBlock, hidden: Tensor, grid: GridInputs, count: int
) -> Tensor:
    hidden = hidden + _attend(block.attn, block.norm1(hidden), grid, count)
    return hidden + block.mlp(block.norm2(hidden))


def _attend(
    attn: Qwen3_5VisionAttention, hidden: Tensor, grid: GridInputs, count: int
) -> Tensor:
    total = hidden.shape[0]
    query, key, value = (
        attn.qkv(hidden)
        .reshape(count, total // count, 3, attn.num_heads, -1)
        .permute(2, 0, 1, 3, 4)
        .unbind(0)
    )
    query, key = apply_rotary_pos_emb_vision(query, key, grid.cos, grid.sin)
    query, key, value = (state.transpose(1, 2) for state in (query, key, value))
    attend: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, eager_attention_forward
    )
    out, _ = attend(
        attn,
        query,
        key,
        value,
        attention_mask=None,
        scaling=attn.scaling,
        dropout=0.0,
        is_causal=False,
    )
    return attn.proj(out.reshape(total, -1).contiguous())


def supports_flash_attention() -> bool:
    return (
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and is_flash_attn_2_available()
        and torch.cuda.get_device_capability() >= (8, 0)
    )


@functools.cache
def load_processor(vlm_model_name: str):
    return AutoProcessor.from_pretrained(vlm_model_name)


def read_pixel_stats(image_processor) -> PixelStats:
    return PixelStats(
        mean=tuple(image_processor.image_mean),
        std=tuple(image_processor.image_std),
        factor=image_processor.patch_size * image_processor.merge_size,
        min_pixels=image_processor.size["shortest_edge"],
        max_pixels=image_processor.size["longest_edge"],
    )


def flat_patchify_qwen_vision(
    images: Tensor,
    patch_size: int,
    temporal_patch: int,
    merge_size: int,
) -> tuple[Tensor, Tensor]:
    b, t, c, h, w = images.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"Qwen3.5 vision patchify expects H, W divisible by patch_size={patch_size}; got {(h, w)}"
        )
    if t not in (1, temporal_patch):
        raise ValueError(f"an image is 1 or {temporal_patch} frames, got {t}")

    grid_h = h // patch_size
    grid_w = w // patch_size
    patches = images.expand(b, temporal_patch, c, h, w).reshape(
        b,
        temporal_patch,
        c,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    flat_patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(
        b * grid_h * grid_w,
        c * temporal_patch * patch_size * patch_size,
    )
    grid_thw = torch.tensor([[1, grid_h, grid_w]] * b, dtype=torch.long)
    return flat_patches, grid_thw


_EYE_CACHE_LOCK = threading.RLock()
_EYE_CACHE: dict[tuple[int, torch.dtype, torch.device], Tensor] = {}

_POSITION_CACHE_LOCK = threading.RLock()
_POSITION_CACHE: dict[tuple[int, torch.device], Tensor] = {}
_CAUSAL_SKIP_IMPLEMENTATIONS = frozenset({"sdpa", "flash_attention_2"})


def _cached_position_range(length: int, device: torch.device) -> Tensor:
    key = (length, device)
    with _POSITION_CACHE_LOCK:
        cached = _POSITION_CACHE.get(key)
        if cached is None:
            cached = torch.arange(length, device=device)
            _POSITION_CACHE[key] = cached
        return cached


def _cached_eye(size: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    key = (size, dtype, device)
    with _EYE_CACHE_LOCK:
        cached = _EYE_CACHE.get(key)
    if cached is None:
        eye = torch.eye(size, dtype=dtype, device=device)
        with _EYE_CACHE_LOCK:
            _EYE_CACHE[key] = eye
        return eye
    return cached


def fast_chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Vectorized drop-in replacement for upstream ``torch_chunk_gated_delta_rule``.

    Replaces the 63-iteration sequential Python loop that solves ``(I + L) X = B``
    with a single fused ``torch.linalg.solve_triangular`` call across all batches,
    heads, and chunks, and uses L2-friendly 32-token chunks on CPU.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    # CPU L1/L2 caches strongly prefer 32-token chunks when caller keeps default 64.
    eff_chunk_size = 32 if (chunk_size == 64 and not query.is_cuda) else chunk_size

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (eff_chunk_size - sequence_length % eff_chunk_size) % eff_chunk_size
    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // eff_chunk_size
    query = query * (1.0 / math.sqrt(k_head_dim))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query = query.reshape(
        batch_size, num_heads, num_chunks, eff_chunk_size, k_head_dim
    )
    key = key.reshape(batch_size, num_heads, num_chunks, eff_chunk_size, k_head_dim)
    k_beta = k_beta.reshape(
        batch_size, num_heads, num_chunks, eff_chunk_size, k_head_dim
    )
    v_beta = v_beta.reshape(
        batch_size, num_heads, num_chunks, eff_chunk_size, v_head_dim
    )
    g = g.reshape(batch_size, num_heads, num_chunks, eff_chunk_size).cumsum(dim=-1)

    g_exp = g.exp()
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()

    eye = _cached_eye(eff_chunk_size, query.dtype, query.device)
    unit_lower = (
        torch.tril((k_beta @ key.transpose(-1, -2)) * decay_mask, diagonal=-1) + eye
    )

    rhs = torch.cat((v_beta, k_beta * g_exp.unsqueeze(-1)), dim=-1)
    flat_batches = batch_size * num_heads * num_chunks
    solved = torch.linalg.solve_triangular(
        unit_lower.reshape(flat_batches, eff_chunk_size, eff_chunk_size),
        rhs.reshape(flat_batches, eff_chunk_size, v_head_dim + k_head_dim),
        upper=False,
        unitriangular=True,
    ).reshape(
        batch_size, num_heads, num_chunks, eff_chunk_size, v_head_dim + k_head_dim
    )
    value_solved, k_cumdecay = solved.split((v_head_dim, k_head_dim), dim=-1)

    last_recurrent_state = (
        torch.zeros(
            batch_size,
            num_heads,
            k_head_dim,
            v_head_dim,
            dtype=value_solved.dtype,
            device=value_solved.device,
        )
        if initial_state is None
        else initial_state.to(value_solved)
    )
    core_attn_out = torch.empty_like(value_solved)

    q_k_causal = ((query @ key.transpose(-1, -2)) * decay_mask).tril()
    q_scaled = query * g_exp.unsqueeze(-1)
    g_last = g[..., -1:]
    k_decay_t = (key * (g_last - g).exp().unsqueeze(-1)).transpose(-1, -2)
    g_last_exp = g_last.exp().unsqueeze(-1)

    for i in range(num_chunks):
        v_new = value_solved[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = (
            q_scaled[:, :, i] @ last_recurrent_state + q_k_causal[:, :, i] @ v_new
        )
        last_recurrent_state = (
            last_recurrent_state * g_last_exp[:, :, i] + k_decay_t[:, :, i] @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        batch_size, num_heads, total_sequence_length, v_head_dim
    )
    if pad_size:
        core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def bind_linear_attn_mask_shim(text_model) -> None:

    def shim(attention_mask, _cache_position):
        return attention_mask

    text_model._update_linear_attn_mask = shim


class LinearizedPatchEmbed(nn.Module):

    proj: nn.Conv3d

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self.proj = src.proj
        self.patch_size = src.patch_size
        self.temporal_patch_size = src.temporal_patch_size
        self.in_channels = src.in_channels
        self.embed_dim = src.embed_dim

    def forward(self, hidden_states: Tensor) -> Tensor:
        weight = self.proj.weight
        flat = hidden_states.view(hidden_states.shape[0], -1).to(dtype=weight.dtype)
        return F.linear(flat, weight.view(self.embed_dim, -1), self.proj.bias)


class Qwen3_5Backbone(nn.Module):
    def __init__(self, vlm_model_name: str, max_image_pixels: int | None) -> None:
        super().__init__()
        self.max_image_pixels = max_image_pixels
        config = AutoConfig.from_pretrained(vlm_model_name)
        self.vlm = AutoModelForImageTextToText.from_config(config)
        self.processor = load_processor(vlm_model_name)
        bind_linear_attn_mask_shim(self.language_model)
        for layer in self.language_model.layers:
            linear_attn = getattr(layer, "linear_attn", None)
            if (
                linear_attn is not None
                and getattr(linear_attn, "chunk_gated_delta_rule", None)
                is torch_chunk_gated_delta_rule
            ):
                linear_attn.chunk_gated_delta_rule = fast_chunk_gated_delta_rule
        if hasattr(self.vlm.model, "mtp"):
            del self.vlm.model.mtp
        if supports_flash_attention():
            self.vlm.set_attn_implementation({"vision_config": "flash_attention_2"})
        else:
            try:
                self.vlm.set_attn_implementation({"vision_config": "sdpa"})
            except Exception:
                pass
        self.vlm.model.visual.patch_embed = LinearizedPatchEmbed(
            self.vlm.model.visual.patch_embed
        )
        self.vlm_hidden_size = self.vlm.config.text_config.hidden_size
        self.grid_inputs: dict[tuple[int, int], GridInputs] = {}
        self._vision_cache = VisionEmbedCache(maxsize=16)

    @property
    def pixel_stats(self) -> PixelStats:
        return read_pixel_stats(self.processor.image_processor)

    def assert_fixed_size_renderable(self, size: int) -> None:
        assert_fovea_grid(size, self.pixel_stats)

    def embed_images_native(
        self,
        images: list[Tensor],
        *,
        cache_keys: Sequence[Any] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        use_cache = (
            cache_keys is not None
            and len(cache_keys) == len(images)
            and not torch.is_grad_enabled()
        )
        rows: dict[int, Tensor] = {}
        grids: dict[int, Tensor] = {}
        groups: dict[torch.Size, list[int]] = {}
        for index, image in enumerate(images):
            if use_cache and cache_keys is not None and cache_keys[index] is not None:
                cached = self._vision_cache.get(cache_keys[index], image)
                if cached is not None:
                    rows[index], grids[index] = cached
                    continue
            groups.setdefault(image.shape, []).append(index)
        for indices in groups.values():
            prepared = [self.prepare_one_image(images[index]) for index in indices]
            _, grid_thw, grid = prepared[0]
            tokens = encode_same_size_images(
                self.vision_tower(),
                torch.cat([flat for flat, _, _ in prepared]),
                grid,
                len(indices),
            )
            for index, row, (_, grid_thw, _) in zip(
                indices, tokens.chunk(len(indices)), prepared, strict=True
            ):
                if use_cache and cache_keys is not None and cache_keys[index] is not None:
                    cached = self._vision_cache.put(
                        cache_keys[index], images[index], (row, grid_thw)
                    )
                    rows[index], grids[index] = cached
                else:
                    rows[index], grids[index] = row, grid_thw
        embeds, token_mask = pad_token_rows(
            [rows[index] for index in range(len(images))]
        )
        return (
            embeds,
            token_mask,
            torch.cat([grids[index] for index in range(len(images))]),
        )

    def prepare_one_image(self, image: Tensor) -> tuple[Tensor, Tensor, GridInputs]:
        vc = self.vlm.config.vision_config
        visual = self.vlm.model.visual
        flat, grid_thw = flat_patchify_qwen_vision(
            image.unsqueeze(0).to(dtype=next(visual.parameters()).dtype),
            vc.patch_size,
            vc.temporal_patch_size,
            int(vc.spatial_merge_size),
        )
        size = (image.shape[-2], image.shape[-1])
        if size not in self.grid_inputs:
            with torch.no_grad():
                self.grid_inputs[size] = build_grid_inputs(
                    visual, grid_thw.to(flat.device)
                )
        return flat, grid_thw, self.grid_inputs[size]

    def embed_language_tokens(self, tokens: Tensor) -> Tensor:
        return cast(nn.Embedding, self.language_model.embed_tokens)(tokens)

    @property
    def language_model(self) -> nn.Module:
        return cast(nn.Module, self.vlm.model.language_model)

    def vision_tower(self) -> nn.Module:
        return cast(nn.Module, self.vlm.model.visual)

    def forward(
        self,
        *,
        inputs_embeds: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        text_model = self.language_model
        prefix_len = inputs_embeds.shape[1]
        if attention_mask is None:
            position_ids, cache_position, causal_mask, position_embeddings = (
                self.prepare_decoder_pass(
                    inputs_embeds, position_ids[..., :prefix_len], None
                )
            )
            linear_attn_mask = text_model._update_linear_attn_mask(
                None, cache_position
            )
            hidden = inputs_embeds
            for layer in text_model.layers:
                full = layer.layer_type == "full_attention"
                hidden = layer(
                    hidden,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask if full else linear_attn_mask,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_position,
                )
            return text_model.norm(hidden)

        prefix_attn_2d = attention_mask[:, :prefix_len, :prefix_len]
        attn_4d = additive_mask(prefix_attn_2d.unsqueeze(1), inputs_embeds.dtype)
        position_ids, cache_position, causal_mask, position_embeddings = (
            self.prepare_decoder_pass(
                inputs_embeds, position_ids[..., :prefix_len], attn_4d
            )
        )
        linear_attn_mask = text_model._update_linear_attn_mask(attn_4d, cache_position)
        token_mask = prefix_attn_2d.any(-1, keepdim=True)
        hidden = inputs_embeds
        for layer in text_model.layers:
            full = layer.layer_type == "full_attention"
            hidden = layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask if full else linear_attn_mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
                cache_position=cache_position,
            )
            hidden = hidden.where(token_mask, 0)
        return text_model.norm(hidden)

    def prepare_decoder_pass(
        self, embeds: Tensor, position_ids: Tensor, attention_mask: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor | None, tuple[Tensor, Tensor]]:
        text_model = self.language_model
        batch_size, seq_len = embeds.shape[0], embeds.shape[1]
        positions, text_positions = split_position_rows(
            position_ids, batch_size, seq_len
        )
        cache_position = _cached_position_range(seq_len, embeds.device)
        if attention_mask is not None and attention_mask.ndim == 4:
            mask = attention_mask
        elif (
            attention_mask is None
            and text_positions is None
            and getattr(text_model.config, "is_causal", True)
            and getattr(text_model.config, "_attn_implementation", None)
            in _CAUSAL_SKIP_IMPLEMENTATIONS
        ):
            mask = None
        else:
            mask = create_causal_mask(
                config=text_model.config,
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=text_positions,
            )
        return positions, cache_position, mask, text_model.rotary_emb(embeds, positions)


def additive_mask(mask: Tensor, dtype: torch.dtype) -> Tensor:
    if mask.dtype == torch.bool:
        return torch.zeros_like(mask, dtype=dtype).masked_fill(
            ~mask, torch.finfo(dtype).min
        )
    return mask.to(dtype=dtype)

