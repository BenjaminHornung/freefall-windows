import atexit
import functools
import os
import shutil
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from transformers import AutoProcessor, AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

from dexter_model.episode import IMAGE_KEY
from dexter_model.policy import GuiVLAConfig, GuiVLAPolicy

STATE_DIM = 5
CHUNK = 8
HALF_STATS = {"mean": [0.5] * 5, "std": [0.5] * 5}
HISTORY = 3
PROCESSOR_REPO = "Qwen/Qwen3.5-0.8B"


def minimal_gui_vla_config(**overrides) -> GuiVLAConfig:
    kwargs = dict(
        history_stride=1,
        action_offset=1,
        control_hz=30,
        action_dim=STATE_DIM,
        chunk_size=4,
        enable_pointer_head=True,
        enable_intent_token=True,
        pointer_global_first=True,
        enable_task_status_head=True,
        pixel_mean_xy=(100.0, 50.0),
        pixel_scale_px=100.0,
    )
    kwargs.update(overrides)
    return GuiVLAConfig(**kwargs)


def _vision_config() -> dict:
    return dict(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=64,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=256,
    )


@functools.cache
def _tokenizer() -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(PROCESSOR_REPO)


@functools.cache
def _processor() -> AutoProcessor:
    return AutoProcessor.from_pretrained(PROCESSOR_REPO)


@functools.cache
def _scratch_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="tiny_qwen35_"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return root


@functools.cache
def tiny_qwen_model_dir(layer_types: tuple[str, ...]) -> str:
    tokenizer = _tokenizer()
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=len(tokenizer),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=len(layer_types),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=list(layer_types),
        ),
        vision_config=_vision_config(),
    )
    directory = Path(tempfile.mkdtemp(prefix="config_", dir=_scratch_root()))
    config.save_pretrained(directory)
    _processor().save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return str(directory)


def attach_policy_features(config: GuiVLAConfig, vision_shape: tuple[int, int, int]) -> None:
    config.input_features = {
        IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=vision_shape),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(config.action_dim,)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(config.action_dim,)),
    }


def build_tiny_native_config(**overrides) -> GuiVLAConfig:
    layer_types = tuple(overrides.pop("layer_types", ("linear_attention", "full_attention") * 2))
    defaults = dict(
        vlm_model_name=tiny_qwen_model_dir(layer_types),
        resize_imgs_with_padding=None,
        device="cpu",
        n_history_cursor_states=2,
        chunk_size=CHUNK,
        action_dim=STATE_DIM,
    )
    defaults.update(overrides)
    config = minimal_gui_vla_config(**defaults)
    attach_policy_features(config, vision_shape=(3, 256, 256))
    return config


def build_tiny_native_policy(**overrides) -> GuiVLAPolicy:
    torch.manual_seed(0)
    policy = GuiVLAPolicy(build_tiny_native_config(**overrides))
    policy.eval()
    return policy


def build_policy(**overrides):
    fields = dict(
        n_history_cursor_states=HISTORY,
        pixel_mean_xy=(120.0, 90.0),
        pixel_scale_px=80.0,
        fovea_crop_px=32,
        fovea_render_px=64,
    )
    fields.update(overrides)
    policy = build_tiny_native_policy(**fields)
    stats = {
        key: {name: torch.tensor(values) for name, values in HALF_STATS.items()}
        for key in ("observation.state", "action")
    }
    preprocessor, _ = make_smolvla_pre_post_processors(config=policy.config, dataset_stats=stats)
    return policy, preprocessor
