from __future__ import annotations

import math
import json
import tempfile
from enum import IntEnum, Enum
from dataclasses import dataclass, field, fields
from collections.abc import Mapping
from types import MappingProxyType
from pathlib import Path

import torch
import draccus
from torch import Tensor, nn
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pretrained import PreTrainedPolicy
from transformers.initialization import no_init_weights
from lerobot.utils.constants import ACTION, OBS_STATE
from safetensors.torch import load_file as load_safetensors

from dexter_model.config import (
    BATCH_NDIM,
    DEFAULT_MAX_IMAGE_PIXELS,
    HEATMAP_NEIGHBOURHOOD_PATCHES,
    POINTER_DIM,
    SECOND_PRESS_ROW,
)
from dexter_model.episode import (
    TaskStatus,
    ACTION_BATCH_NDIM,
    CURSOR_DIM,
    upload,
    MIN_STEP_ROWS,
    NOT_WHILE_LEFT_HELD,
    STEP_ACTION_DIM,
    ActionDim,
    StepGesture,
    DEFAULT_CLICK_HOLD_MS,
    ACTION_DIM,
    FOVEA_KEY,
    IMAGE_KEY,
)
from dexter_model.prefix import (
    PrefixBatch,
    PREFIX_LAYOUT,
    ActionExpertKind,
    AuxiliaryHeadFields,
    BackboneKind,
    VisionFields,
    head_token_offsets,
    state_with_history,
    validate_auxiliary_fields,
    build_native_prefix,
    PrefixLayout,
    Qwen3_5Backbone,
    PixelStats,
    prepare_pixels_exact,
    prepare_pixels_native,
    read_native_frames,
)


class ClassHead(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        classes: type[IntEnum],
        name: str,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, len(classes))
        self.name = name

    def project(self, vector: Tensor) -> Tensor:
        return self.projection(vector.to(self.projection.weight.dtype))


class TaskStatusHead(ClassHead):
    def __init__(self, hidden_size: int) -> None:
        super().__init__(hidden_size, TaskStatus, "task_status")


@dataclass
class PointerReadout:
    xy: Tensor
    heatmap: Tensor | None = None
    positions: Tensor | None = None
    sizes: Tensor | None = None
    image_mask: Tensor | None = None
    crop_mask: Tensor | None = None


@dataclass(frozen=True)
class HeadReadout:
    pointer: PointerReadout
    status: Tensor
    gesture: Tensor


class CoordinateSpace(str, Enum):
    PIXELS = "pixels"


@dataclass(frozen=True)
class ActionCoordinates:

    coordinate_space: CoordinateSpace = CoordinateSpace.PIXELS
    pixel_mean_xy: tuple[float, float] | None = None
    pixel_scale_px: float | None = None

    def __post_init__(self):
        self.validate_contract()

    def validate_contract(self) -> None:
        if self.coordinate_space != CoordinateSpace.PIXELS:
            raise ValueError(f"unknown coordinate space: {self.coordinate_space}")
        if (
            self.pixel_mean_xy is None
            or len(self.pixel_mean_xy) != CURSOR_DIM
            or not all(math.isfinite(value) for value in self.pixel_mean_xy)
            or self.pixel_scale_px is None
            or not math.isfinite(self.pixel_scale_px)
            or self.pixel_scale_px <= 0
        ):
            raise ValueError(
                "pixels require fixed finite pixel_mean_xy and positive pixel_scale_px"
            )

    def encode(self, values: Tensor, source_wh: Tensor | None) -> Tensor:
        wh, mean = self._prepare_parameters(values, source_wh)
        result = values.float().clone()
        result[..., :CURSOR_DIM] = (
            (values[..., :CURSOR_DIM].float() + 1) * 0.5 * wh - mean
        ) / self.pixel_scale_px
        return result

    def decode(self, values: Tensor, source_wh: Tensor | None) -> Tensor:
        wh, mean = self._prepare_parameters(values, source_wh)
        result = values.float().clone()
        result[..., :CURSOR_DIM] = (
            values[..., :CURSOR_DIM].float() * self.pixel_scale_px + mean
        ) / wh * 2 - 1
        return result

    def _prepare_parameters(
        self, values: Tensor, source_wh: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if (
            values.ndim not in (BATCH_NDIM, ACTION_BATCH_NDIM)
            or values.shape[-1] < CURSOR_DIM
        ):
            raise ValueError("expected batched XY values, optionally with a time axis")
        wh = upload(_require_screen_size(source_wh), values.device).to(torch.float32)
        if wh.shape[0] != values.shape[0]:
            raise ValueError("source screen dimensions must match the value batch")
        if values.ndim == ACTION_BATCH_NDIM:
            wh = wh[:, None]
        return wh, upload(
            torch.tensor(self.pixel_mean_xy, dtype=torch.float32), values.device
        )


def _require_screen_size(source_wh: Tensor | None) -> Tensor:
    if source_wh is None:
        raise ValueError("pixel coordinates require original source screen dimensions")
    if source_wh.ndim != BATCH_NDIM or source_wh.shape[1] != CURSOR_DIM:
        raise ValueError("source screen dimensions must have shape (batch, 2)")
    return source_wh


def encode_identity_norm[V: (float, Tensor)](raw: V) -> V:
    return 2 * raw - 1


PRESSED = encode_identity_norm(1.0)
RELEASED = encode_identity_norm(0.0)
SCROLL_UP_MODEL = encode_identity_norm(1.0)
SCROLL_DOWN_MODEL = encode_identity_norm(-1.0)


def flag_not_while_left_held(gesture: Tensor) -> Tensor:
    return torch.stack([gesture == step for step in NOT_WHILE_LEFT_HELD]).any(0)


def decode_predicted_step_rows(
    xy: Tensor, gesture: Tensor, current: Tensor, n_rows: int
) -> Tensor:
    batch = len(xy)
    if n_rows < MIN_STEP_ROWS:
        raise ValueError(f"a step needs at least {MIN_STEP_ROWS} rows, got {n_rows}")
    if (
        xy.shape != (batch, 2)
        or gesture.shape != (batch,)
        or current.shape != (batch, STEP_ACTION_DIM)
    ):
        raise ValueError(
            f"step shapes must be xy (B, 2), gesture (B,), current (B, {STEP_ACTION_DIM}), "
            f"got {tuple(xy.shape)}, {tuple(gesture.shape)}, {tuple(current.shape)}"
        )
    if gesture.dtype != torch.long:
        raise ValueError(
            f"step gestures must be long StepGesture values, got {gesture.dtype}"
        )
    cursor = (
        encode_identity_norm(xy)[:, None, :].expand(batch, n_rows, 2).to(current.dtype)
    )
    switches = decode_step_buttons(
        gesture, current[:, ActionDim.CLICK_LEFT] > 0, n_rows
    )
    return torch.cat([cursor, switches.to(current.dtype)], dim=-1)


def decode_step_buttons(gesture: Tensor, held: Tensor, n_rows: int) -> Tensor:
    batch = len(gesture)
    row = torch.arange(n_rows, device=gesture.device)[None, :]
    first_row = row == 0
    is_step = {step: (gesture == step)[:, None] for step in StepGesture}
    left_free = flag_not_while_left_held(gesture)[:, None]
    left = (
        is_step[StepGesture.HOLD]
        | (first_row & (~is_step[StepGesture.UP] | held[:, None]))
        | (is_step[StepGesture.DOUBLE_CLICK] & (row == SECOND_PRESS_ROW))
    ) & ~left_free
    right = is_step[StepGesture.RIGHT_CLICK] & first_row
    scroll = torch.full((batch, n_rows), RELEASED, device=gesture.device)
    scroll = torch.where(
        is_step[StepGesture.SCROLL_UP] & first_row, SCROLL_UP_MODEL, scroll
    )
    scroll = torch.where(
        is_step[StepGesture.SCROLL_DOWN] & first_row, SCROLL_DOWN_MODEL, scroll
    )
    buttons = torch.stack([left, right], dim=-1)
    pressed = torch.where(buttons, PRESSED, RELEASED)
    return torch.cat([pressed, scroll[..., None]], dim=-1)


class PointerHead(nn.Module):
    def __init__(
        self,
        context_size: int,
        hidden_size: int,
        *,
        query_size: int | None = None,
    ) -> None:
        super().__init__()
        query_size = context_size if query_size is None else query_size
        self.image_norm = nn.LayerNorm(context_size, elementwise_affine=False)
        self.query_norm = nn.LayerNorm(query_size, elementwise_affine=False)
        self.query = nn.Linear(query_size, hidden_size)
        self.key = nn.Linear(context_size + POINTER_DIM, hidden_size)
        self.prompt_query = nn.Linear(context_size, hidden_size)
        self.fp32 = False

    def use_fp32(self) -> None:
        self.float()
        self.fp32 = True

    def forward(
        self,
        pointer_vector: Tensor,
        prefix_hidden: Tensor | None = None,
        prefix: PrefixBatch | None = None,
    ) -> PointerReadout:
        if not self.fp32:
            return self._read_out(pointer_vector, prefix_hidden, prefix)
        with torch.autocast(pointer_vector.device.type, enabled=False):
            return self._read_out(pointer_vector.float(), prefix_hidden, prefix)

    def _read_out(
        self,
        pointer_vector: Tensor,
        prefix_hidden: Tensor | None,
        prefix: PrefixBatch | None,
    ) -> PointerReadout:
        if pointer_vector.shape[1:] != self.query_norm.normalized_shape:
            raise ValueError("pointer head requires one vector per sample")
        if prefix_hidden is None or prefix is None:
            raise ValueError("patch decode requires prefix hidden states and metadata")
        if (
            prefix.image_mask is None
            or prefix.image_positions is None
            or prefix.image_sizes is None
        ):
            raise ValueError("patch decode requires image masks, positions and sizes")
        image_mask = prefix.image_mask & prefix.pad_masks
        if not all(prefix.count_image_tokens()):
            raise ValueError("patch decode requires image tokens in every sample")
        hidden = prefix_hidden.to(self.query.weight.dtype)
        query = self.query(self.query_norm(pointer_vector.to(hidden.dtype)))
        images = self.image_norm(hidden.masked_fill(~image_mask[..., None], 0))
        positions = prefix.image_positions.float().masked_fill(
            ~image_mask[..., None], 0
        )
        key = self.key(torch.cat((images, positions.to(hidden.dtype)), dim=-1))
        scores = self.compute_scores(query, key, hidden, prefix)
        heatmap = scores.masked_fill(~image_mask, float("-inf"))
        sizes = prefix.image_sizes.float()
        xy = compute_global_first_pointer(
            heatmap, positions, sizes, image_mask, prefix.image_is_crop
        )
        return PointerReadout(
            xy, heatmap, positions, sizes, image_mask, prefix.image_is_crop
        )

    def compute_scores(
        self, query: Tensor, key: Tensor, hidden: Tensor, prefix: PrefixBatch
    ) -> Tensor:
        if prefix.prompt_mask is None:
            raise ValueError("pointer scores require a prompt mask")
        prompt_lengths = prefix.count_prompt_tokens()
        if not all(prompt_lengths):
            raise ValueError("pointer scores require prompt tokens in every sample")
        if prefix.is_unpadded_causal and hidden.shape[0] == 1:
            prompt = hidden[:, : prompt_lengths[0]]
            queries = torch.cat(
                (query[:, None], self.prompt_query(self.image_norm(prompt))), 1
            )
            return (
                torch.einsum("bqh,blh->bql", queries, key)
                / math.sqrt(key.shape[-1])
            ).logsumexp(1)
        mask = prefix.prompt_mask & prefix.pad_masks
        order = torch.argsort(mask.int(), dim=1, descending=True, stable=True)
        order = order[:, : max(prompt_lengths)]
        prompt = hidden.gather(1, order[..., None].expand(-1, -1, hidden.shape[-1]))
        queries = torch.cat(
            (query[:, None], self.prompt_query(self.image_norm(prompt))), 1
        )
        valid = torch.cat((torch.ones_like(mask[:, :1]), mask.gather(1, order)), 1)
        scores = torch.einsum("bqh,blh->bql", queries, key) / math.sqrt(key.shape[-1])
        return scores.masked_fill(~valid[..., None], float("-inf")).logsumexp(1)


def mark_neighbourhood(positions: Tensor, sizes: Tensor, centre: Tensor) -> Tensor:
    offset = (positions - centre.float()[:, None]).abs()
    return (offset <= HEATMAP_NEIGHBOURHOOD_PATCHES * sizes).all(-1)


def compute_local_soft_argmax(
    heatmap: Tensor, positions: Tensor, sizes: Tensor, image_mask: Tensor
) -> Tensor:
    best = heatmap.argmax(-1)
    index = torch.arange(heatmap.shape[0], device=heatmap.device)
    centre, size = positions[index, best], sizes[index, best][:, None]
    near = mark_neighbourhood(positions, size, centre)
    same_scale = (sizes == size).all(-1)
    weights = (
        heatmap.float()
        .masked_fill(~(near & same_scale & image_mask), float("-inf"))
        .softmax(-1)
    )
    return (weights[..., None] * positions.float()).sum(1)


def compute_global_first_pointer(
    heatmap: Tensor,
    positions: Tensor,
    sizes: Tensor,
    image_mask: Tensor,
    crop_mask: Tensor,
) -> Tensor:
    full = image_mask & ~crop_mask
    if not full.any(-1).all():
        raise ValueError("global pointer requires a full frame in every sample")
    best = heatmap.masked_fill(~full, float("-inf")).argmax(-1)
    batch = torch.arange(len(best), device=best.device)
    centre = positions[batch, best].float()
    size = sizes[batch, best].float()[:, None]
    crop = image_mask & crop_mask
    covered = locate_inside_crop(positions, sizes, crop, centre)
    nearby = crop & mark_neighbourhood(positions.float(), size, centre)
    mask = torch.where((covered & nearby.any(-1))[:, None], nearby, full)
    return compute_local_soft_argmax(
        heatmap.masked_fill(~mask, float("-inf")),
        positions.float(),
        sizes.float(),
        mask,
    )


def locate_inside_crop(
    positions: Tensor, sizes: Tensor, crop: Tensor, target: Tensor
) -> Tensor:
    half = sizes.float() / 2
    low = (positions.float() - half).masked_fill(~crop[..., None], float("inf")).amin(1)
    high = (
        (positions.float() + half).masked_fill(~crop[..., None], float("-inf")).amax(1)
    )
    return ((target >= low) & (target < high)).all(-1)


class StepExpert(ClassHead):

    def __init__(self, hidden_size: int) -> None:
        super().__init__(hidden_size, StepGesture, "gesture")

    def decode(
        self,
        xy: Tensor,
        logits: Tensor,
        state: Tensor,
        n_rows: int,
        *,
        coordinates: ActionCoordinates,
        source_wh: Tensor | None,
    ) -> Tensor:
        current = state[:, -1, :STEP_ACTION_DIM].float()
        left_held = current[:, ActionDim.CLICK_LEFT] > 0
        masked = logits.masked_fill(
            left_held[:, None]
            & flag_not_while_left_held(
                torch.arange(logits.shape[-1], device=logits.device)
            ),
            -torch.inf,
        )
        relative = decode_predicted_step_rows(
            xy.float().clamp(0, 1), masked.argmax(-1), current, n_rows
        )
        return coordinates.encode(relative, source_wh)


class PredictionHeads(nn.Module):
    head_token_offset: Mapping[str, int] = MappingProxyType({})

    def init_prediction_heads(self, config, size: int) -> None:
        self.config = config
        action_size = size * config.action_token_count
        self.pointer_head = PointerHead(
            size, config.pointer_head_hidden_size, query_size=action_size
        )
        self.task_status_head = TaskStatusHead(size * config.status_token_count)
        self.step_expert = StepExpert(action_size)
        self.head_token_offset = config.head_token_offset
        count = config.head_token_count
        self.head_tokens = nn.Embedding(count, size) if count else None

    def select_head_hidden(
        self, name: str, hidden: Tensor, prefix: PrefixBatch
    ) -> Tensor:
        count = (
            self.config.status_token_count
            if name == "status"
            else self.config.action_token_count
        )
        return prefix.select_head_hidden(
            hidden, from_end=self.head_token_offset[name], count=count
        )

    def predict_heads(self, hidden, prefix) -> HeadReadout:
        pointer = self.pointer_head(
            self.select_head_hidden("pointer", hidden, prefix), hidden, prefix
        )
        status = self.task_status_head.project(
            self.select_head_hidden("status", hidden, prefix)
        )
        gesture = self.step_expert.project(
            self.select_head_hidden("intent", hidden, prefix)
        )
        return HeadReadout(pointer, status, gesture)


class HeadsOnly(PredictionHeads):
    def __init__(self, config, size: int) -> None:
        super().__init__()
        self.init_prediction_heads(config, size)


def mean_std_normalization() -> dict[str, NormalizationMode]:
    return {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": NormalizationMode.MEAN_STD,
        "ACTION": NormalizationMode.MEAN_STD,
    }


@PreTrainedConfig.register_subclass("gui_vla")
@dataclass
class GuiVLAConfig(AuxiliaryHeadFields, VisionFields, PreTrainedConfig):
    num_vlm_layers: int = -1
    history_stride: int = field(kw_only=True)
    action_offset: int = field(kw_only=True)
    control_hz: int = field(kw_only=True)
    chunk_size: int = field(kw_only=True)
    vlm_model_name: str = field(kw_only=True)
    click_hold_ms: int = DEFAULT_CLICK_HOLD_MS
    coordinate_space: CoordinateSpace = CoordinateSpace.PIXELS
    pixel_mean_xy: tuple[float, float] | None = None
    pixel_scale_px: float | None = None
    n_history_cursor_states: int = 1
    action_expert: ActionExpertKind = ActionExpertKind.STEP
    prefix_layout: int = PREFIX_LAYOUT
    history_pos_embed: bool = True
    include_instruction_age: bool = False
    input_frame_stride_ms: int = 0
    action_dim: int = ACTION_DIM
    vlm_backbone: BackboneKind = BackboneKind.QWEN3_5
    load_vlm_weights: bool = False
    max_image_pixels: int | None = None
    tokenizer_max_length: int = 48
    pad_language_to: str = "longest"
    add_image_special_tokens: bool = False
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=mean_std_normalization
    )
    n_action_steps: int = 1

    @property
    def effective_max_image_pixels(self) -> int:
        if self.max_image_pixels is not None:
            return self.max_image_pixels
        return DEFAULT_MAX_IMAGE_PIXELS

    @property
    def action_coordinates(self) -> ActionCoordinates:
        return ActionCoordinates(
            self.coordinate_space, self.pixel_mean_xy, self.pixel_scale_px
        )

    @property
    def head_token_count(self) -> int:
        return max(self.head_token_offset.values(), default=0)

    @property
    def head_token_offset(self) -> dict[str, int]:
        return head_token_offsets(
            status=self.enable_task_status_head,
            pointer=self.enable_pointer_head,
            intent=self.enable_intent_token,
            status_count=self.status_token_count,
            shared_action_count=self.shared_action_token_count,
        )

    def __post_init__(self):
        self.n_obs_steps = self.n_history_cursor_states
        self.n_action_steps = self.chunk_size
        self.input_features = {
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3,)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(ACTION_DIM,)),
        }
        self.output_features = {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        }
        super().__post_init__()
        self.use_amp = False
        self.use_peft = False
        self.push_to_hub = False
        self.vlm_backbone = BackboneKind(self.vlm_backbone)
        self.action_expert = ActionExpertKind(self.action_expert)
        self.coordinate_space = CoordinateSpace(self.coordinate_space)
        self.require_shipped_values()
        _ = self.action_coordinates
        self.validate_image_handling()
        if self.control_hz < 1:
            raise ValueError("control_hz must be >= 1")
        validate_auxiliary_fields(self)

    def require_shipped_values(self) -> None:
        pinned = {
            "action_expert": ActionExpertKind.STEP,
            "vlm_backbone": BackboneKind.QWEN3_5,
            "max_lm_image_tokens": None,
            "coordinate_space": CoordinateSpace.PIXELS,
            "history_pos_embed": True,
            "include_instruction_age": False,
            "pointer_global_first": True,
            "enable_task_status_head": True,
            "load_vlm_weights": False,
            "num_vlm_layers": -1,
            "prefix_layout": PREFIX_LAYOUT,
        }
        wrong = [
            f"{name}: {getattr(self, name)!r}, expected {want!r}"
            for name, want in pinned.items()
            if getattr(self, name) != want
        ]
        if wrong:
            raise ValueError(
                "this model serves only the shipped values, got " + "; ".join(wrong)
            )

    def validate_image_handling(self) -> None:
        if self.add_image_special_tokens:
            raise ValueError("add_image_special_tokens=True is unsupported")
        if self.resize_imgs_with_padding is not None:
            raise ValueError(
                "the backbone takes frames at source resolution; set resize_imgs_with_padding: null"
            )
        if (self.fovea_crop_px is None) != (self.fovea_render_px is None):
            raise ValueError(
                f"fovea_crop_px ({self.fovea_crop_px}) and fovea_render_px "
                f"({self.fovea_render_px}) must both be set or both be null"
            )

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        raw = json.loads((Path(pretrained_name_or_path) / "config.json").read_text())
        known = {item.name for item in fields(cls)}
        kept = {key: value for key, value in raw.items() if key in known}
        # Windows opens a temporary file a second time only when it is not
        # deleted on close.
        with tempfile.NamedTemporaryFile(
            "w+", suffix=".json", delete_on_close=False
        ) as f:
            json.dump(kept, f)
            f.flush()
            with draccus.config_type("json"):
                config = draccus.parse(cls, f.name, args=[])
        config.use_amp = False
        config.use_peft = False
        config.push_to_hub = False
        return config

    def get_optimizer_preset(self):
        raise RuntimeError("this build does not train")

    def get_scheduler_preset(self):
        raise RuntimeError("this build does not train")

    def validate_features(self) -> None:
        return None

    @property
    def observation_delta_indices(self) -> list:
        s = self.history_stride
        return [
            -(self.n_history_cursor_states - 1 - i) * s
            for i in range(self.n_history_cursor_states)
        ]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


def make_att_2d_masks(pad_masks, att_masks):
    if att_masks.ndim != 2 or pad_masks.ndim != 2:
        raise ValueError((att_masks.ndim, pad_masks.ndim))
    cumsum = torch.cumsum(att_masks, dim=1)
    attend = cumsum[:, None, :] <= cumsum[:, :, None]
    padding = pad_masks[:, None, :] * pad_masks[:, :, None]
    return attend & padding


class GuiVLAModel(PredictionHeads):
    def __init__(self, config: GuiVLAConfig) -> None:
        super().__init__()
        self.config = config
        self.vlm_with_expert = Qwen3_5Backbone(
            config.vlm_model_name, config.effective_max_image_pixels
        )
        hidden = self.vlm_with_expert.vlm_hidden_size
        self.state_proj = nn.Linear(config.action_dim, hidden)
        self.state_proj.to(dtype=next(self.vlm_with_expert.vlm.parameters()).dtype)
        self.init_prediction_heads(config, hidden)
        self.timestamp_id_cache: dict[str, tuple[int, ...]] = {}

    def embed_prefix(
        self,
        images,
        projection_state: Tensor,
        layout: PrefixLayout,
        fovea_images: list[Tensor] | None = None,
        *,
        frame_cache_keys=None,
        fovea_cache_keys=None,
    ) -> PrefixBatch:
        return build_native_prefix(
            self,
            images,
            projection_state,
            layout,
            fovea_images,
            frame_cache_keys=frame_cache_keys,
            fovea_cache_keys=fovea_cache_keys,
        )

    def encode_prefix(self, prefix: PrefixBatch) -> Tensor:
        attention_mask = (
            None
            if prefix.is_unpadded_causal
            else make_att_2d_masks(prefix.pad_masks, prefix.att_masks)
        )
        return self.vlm_with_expert(
            inputs_embeds=prefix.embs,
            position_ids=prefix.position_ids,
            attention_mask=attention_mask,
        )


def to_unit_float(frames: Tensor) -> Tensor:
    if frames.dtype == torch.uint8:
        return frames.to(torch.float32).div_(255.0)
    if frames.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return frames
    raise TypeError(f"native frames must be uint8 or float; got {frames.dtype}")


def history_state(config, batch) -> Tensor:
    state = state_with_history(batch)
    if state.shape[1] != config.n_history_cursor_states:
        raise ValueError(
            f"batch has {state.shape[1]} state rows, "
            f"n_history_cursor_states is {config.n_history_cursor_states}"
        )
    return state


def frame_pixels(
    config, batch, stats: PixelStats, max_image_pixels: int | None
) -> list[Tensor]:
    return [
        prepare_pixels_native(to_unit_float(sample), stats, max_image_pixels)
        for sample in read_native_frames(config, batch)
    ]


def fovea_pixels(config, batch, stats: PixelStats) -> list[Tensor] | None:
    if config.fovea_crop_px is None:
        return None
    if FOVEA_KEY not in batch:
        raise KeyError(f"fovea is configured but batch has no {FOVEA_KEY}")
    crops = batch[FOVEA_KEY]
    if isinstance(crops, torch.Tensor):
        crops = list(crops)
    return [
        prepare_pixels_exact(to_unit_float(crop)[None], stats, config.fovea_render_px)
        for crop in crops
    ]


class GuiVLAPolicy(PreTrainedPolicy):
    config_class = GuiVLAConfig
    name = "gui_vla"

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, config=None, **kwargs):
        if config is None:
            config = GuiVLAConfig.from_pretrained(Path(pretrained_name_or_path))
        # Building the model draws every weight at random, which takes over a
        # minute for 0.8B on one thread. _load_as_safetensor then overwrites
        # all of them, and refuses a checkpoint that lacks any.
        with no_init_weights():
            return super().from_pretrained(
                pretrained_name_or_path, config=config, **kwargs
            )

    @classmethod
    def _load_as_safetensor(
        cls, model, model_file, map_location, strict=False
    ):  # noqa: FBT002
        state_dict = load_safetensors(model_file, device="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"Checkpoint {model_file} does not match the model: "
                f"missing keys {sorted(missing)}, unexpected keys {sorted(unexpected)}"
            )
        if map_location != "cpu":
            model.to(map_location)
        return model

    def __init__(self, config: GuiVLAConfig):
        if not isinstance(config, GuiVLAConfig):
            raise TypeError(
                f"GuiVLAPolicy requires a GuiVLAConfig, got {type(config).__name__}"
            )
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self.model: GuiVLAModel = GuiVLAModel(config)
        if config.fovea_render_px is not None:
            self.model.vlm_with_expert.assert_fixed_size_renderable(
                config.fovea_render_px
            )
        self.reset()

    def reset(self) -> None:
        return None

    def get_optim_params(self) -> dict:
        raise RuntimeError("this build does not train")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise RuntimeError("this build does not train")

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise RuntimeError("this build does not denoise")

    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise RuntimeError("this build does not denoise")

    def prepare_state(self, batch):
        return history_state(self.config, batch)

    def prepare_images(self, batch):
        backbone = self.model.vlm_with_expert
        return frame_pixels(
            self.config, batch, backbone.pixel_stats, backbone.max_image_pixels
        )

    def prepare_fovea_native(self, batch) -> list[Tensor] | None:
        return fovea_pixels(self.config, batch, self.model.vlm_with_expert.pixel_stats)
