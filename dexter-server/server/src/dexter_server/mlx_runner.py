import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from dexter_mlx.backbone import Image, MlxBackbone, PrefixInputs, load_backbone_weights
from dexter_mlx.decoder import TextShape
from dexter_mlx.vision import VisionShape
from safetensors.torch import load_file
from transformers import AutoConfig

from dexter_model.episode import SOURCE_SCREEN_WH, PixelSize, obs_frame_dt
from dexter_model.inference import (
    HostCopy,
    decode_steps,
    load_checkpoint_stats,
    load_row_preparation,
    read_outputs,
    require_step_pointer,
    select_outputs,
    validate_pointer_normalization,
)
from dexter_model.policy import (
    GuiVLAConfig,
    HeadsOnly,
    fovea_pixels,
    frame_pixels,
    history_state,
)
from dexter_model.prefix import (
    PrefixLayout,
    assemble_prefix_batch,
    build_batch_layout,
    count_head_slots,
    count_layout_tokens,
    flat_patchify_qwen_vision,
    require_layout_fits,
)
from dexter_server.config import (
    HEAD_MODULES,
    HEAD_PREFIX,
    PRETRAINED_DIR,
    SEGMENTS,
    WEIGHTS_FILE,
)
from dexter_server.runner import (
    Fire,
    FireResult,
    Runner,
    loadable_checkpoint,
    require_dexter_config,
)

log = logging.getLogger(__name__)


def load_heads(config: GuiVLAConfig, hidden: int, weights_file: Path) -> HeadsOnly:
    state = {
        key.removeprefix(HEAD_PREFIX): value
        for key, value in load_file(str(weights_file)).items()
        if key.removeprefix(HEAD_PREFIX).startswith(HEAD_MODULES)
    }
    heads = HeadsOnly(config, hidden)
    heads.load_state_dict(state, strict=True)
    heads.float().eval()
    heads.pointer_head.use_fp32()
    return heads


def require_causal_layout(layout: PrefixLayout) -> None:
    if not (layout.pad_masks.all() and layout.att_masks.all()):
        raise ValueError(
            "the MLX decoder runs a plain causal prefix; this layout pads or shares attention blocks"
        )


@dataclass(frozen=True)
class PreparedFire:
    batch: dict
    layout: PrefixLayout
    inputs: PrefixInputs
    state: torch.Tensor


class MlxRunner(Runner):
    def __init__(
        self,
        preparation,
        backbone: MlxBackbone,
        heads: HeadsOnly,
        config: GuiVLAConfig,
        vision_config,
        action_stats: dict,
        capture_sizes: tuple[PixelSize, ...],
    ):
        super().__init__(
            config,
            preparation.rows.image_pipeline,
            capture_sizes,
            ThreadPoolExecutor(max_workers=1),
        )
        self.rows = preparation.rows
        self.layout_spec = preparation.layout_spec
        self.backbone = backbone
        self.heads = heads
        self.stats = self.rows.stats
        self.vision_config = vision_config
        self.action_stats = action_stats
        self.max_image_pixels = config.effective_max_image_pixels

    @classmethod
    def load(
        cls, model_dir: Path, dtype: mx.Dtype, capture_sizes: tuple[PixelSize, ...]
    ) -> "MlxRunner":
        with loadable_checkpoint(model_dir) as checkpoint_dir:
            pretrained = checkpoint_dir / PRETRAINED_DIR
            config = GuiVLAConfig.from_pretrained(pretrained)
            require_dexter_config(config)
            preparation = load_row_preparation(checkpoint_dir)
            vlm = AutoConfig.from_pretrained(config.vlm_model_name)
            action_stats = load_checkpoint_stats(pretrained)["action"]
            validate_pointer_normalization(config, action_stats)
            backbone = MlxBackbone(
                TextShape.read(vlm.text_config, config.num_vlm_layers),
                VisionShape.read(vlm.vision_config),
                config.action_dim,
                config.head_token_count,
            )
            load_backbone_weights(backbone, pretrained / WEIGHTS_FILE, dtype)
            heads = load_heads(
                config, vlm.text_config.hidden_size, pretrained / WEIGHTS_FILE
            )
        log.info("loaded the MLX backbone in %s", dtype)
        return cls(
            preparation,
            backbone,
            heads,
            config,
            vlm.vision_config,
            action_stats,
            capture_sizes,
        )

    def run(self, fire: Fire) -> FireResult:
        prepared = self.prepare(fire)
        outputs = self.backbone.encode_prefix(prepared.inputs)
        actions, raw, pointer, status = self.read_heads(
            prepared, outputs.embeds, outputs.hidden
        )
        if not np.isfinite(raw).all():
            raise ValueError("the model returned a non-finite chunk")
        return FireResult(
            actions[0], tuple(pointer[0].tolist()), tuple(status[0].tolist())
        )

    def prepare(self, fire: Fire) -> PreparedFire:
        frames, states = self.read_fire(fire)
        batch = self.rows.prepare(frames, states, fire.task)
        obs_dt = torch.from_numpy(obs_frame_dt([fire.times]))
        layout = build_batch_layout(self.layout_spec, self.stats, batch, obs_dt)
        require_causal_layout(layout)
        state = history_state(self.model_config, batch)
        [frame_image] = frame_pixels(
            self.model_config, batch, self.stats, self.max_image_pixels
        )
        [fovea_image] = fovea_pixels(self.model_config, batch, self.stats)
        frame, fovea = self.patchify(frame_image), self.patchify(fovea_image)
        require_layout_fits(
            layout,
            [
                (
                    frame.height // self.vision_config.spatial_merge_size,
                    frame.width // self.vision_config.spatial_merge_size,
                )
            ],
            n_states=state.shape[1],
            fovea_grids=[
                (
                    fovea.height // self.vision_config.spatial_merge_size,
                    fovea.width // self.vision_config.spatial_merge_size,
                )
            ],
            head_tokens=self.model_config.head_token_count,
        )
        projection = self.model_config.action_coordinates.encode(
            state, batch.get(SOURCE_SCREEN_WH)
        )
        inputs = PrefixInputs(
            token_ids=layout.token_ids.numpy(),
            projection_state=projection.float().numpy(),
            frame=frame,
            fovea=fovea,
            segment=layout.segment.numpy(),
            index=layout.index.numpy(),
            pad_masks=layout.pad_masks.numpy(),
            positions=layout.positions.permute(2, 0, 1).numpy(),
            segments=SEGMENTS,
        )
        return PreparedFire(batch, layout, inputs, state)

    def patchify(self, pixels: torch.Tensor) -> Image:
        vision = self.vision_config
        flat, grid = flat_patchify_qwen_vision(
            pixels.unsqueeze(0),
            vision.patch_size,
            vision.temporal_patch_size,
            vision.spatial_merge_size,
        )
        return Image(flat.float().numpy(), int(grid[0, 1]), int(grid[0, 2]))

    def read_heads(
        self, prepared: PreparedFire, embeds: np.ndarray, hidden: np.ndarray
    ):
        layout = prepared.layout
        prefix = assemble_prefix_batch(
            layout,
            torch.from_numpy(embeds),
            count_layout_tokens(layout),
            count_head_slots(layout),
        )
        batch = prepared.batch
        with torch.inference_mode():
            auxiliary = self.heads.predict_heads(torch.from_numpy(hidden), prefix)
            require_step_pointer(auxiliary)
            x_t = decode_steps(
                self.heads, auxiliary, prepared.state, batch.get(SOURCE_SCREEN_WH)
            )
            outputs = select_outputs(
                self.model_config, x_t, batch, self.action_stats, auxiliary
            )
        return read_outputs(HostCopy.start(outputs).wait())
