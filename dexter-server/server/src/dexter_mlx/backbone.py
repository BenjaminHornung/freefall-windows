from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from dexter_mlx.config import FP32_SUFFIXES, RENAMED, TORCH_HEAD_PREFIXES, VLM_PREFIX
from dexter_mlx.decoder import TextDecoder, TextShape
from dexter_mlx.vision import VisionShape, VisionTower


@dataclass(frozen=True)
class Image:
    patches: np.ndarray
    height: int
    width: int


@dataclass(frozen=True)
class PrefixInputs:
    token_ids: np.ndarray
    projection_state: np.ndarray
    frame: Image
    fovea: Image | None
    segment: np.ndarray
    index: np.ndarray
    pad_masks: np.ndarray
    positions: np.ndarray
    segments: dict[str, int]


@dataclass(frozen=True)
class PrefixOutputs:
    embeds: np.ndarray
    hidden: np.ndarray


class MlxBackbone(nn.Module):
    def __init__(self, text: TextShape, vision: VisionShape, state_dim: int, head_tokens: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(1, text.hidden)
        self.state_proj = nn.Linear(state_dim, text.hidden)
        self.head_tokens = nn.Embedding(head_tokens, text.hidden)
        self.visual = VisionTower(vision)
        self.language = TextDecoder(text)

    def encode_prefix(self, inputs: PrefixInputs) -> PrefixOutputs:
        dtype = self.embed_tokens.weight.dtype
        sources = {
            inputs.segments["TEXT"]: self.embed_tokens(mx.array(inputs.token_ids)),
            inputs.segments["STATE"]: self.state_proj(mx.array(inputs.projection_state).astype(dtype)),
        }
        if inputs.fovea is not None:
            sources[inputs.segments["FOVEA"]] = self.encode_image(inputs.fovea)[None]
        sources[inputs.segments["HEAD"]] = self.head_tokens.weight[None]
        sources[inputs.segments["FRAME"]] = self.encode_image(inputs.frame)[None]
        embeds = gather_slots(inputs, sources)
        hidden = self.language(embeds, inputs.positions)
        mx.eval(embeds, hidden)
        return PrefixOutputs(embeds=np.asarray(embeds.astype(mx.float32)), hidden=np.asarray(hidden.astype(mx.float32)))

    def encode_image(self, image: Image) -> mx.array:
        dtype = self.embed_tokens.weight.dtype
        return self.visual(mx.array(image.patches).astype(dtype), image.height, image.width)


def gather_slots(inputs: PrefixInputs, sources: dict[int, mx.array]) -> mx.array:
    starts = np.zeros(max(sources) + 1, dtype=np.int64)
    total = 0
    for segment, source in sources.items():
        starts[segment] = total
        total += source.shape[1]
    dtype = sources[inputs.segments["TEXT"]].dtype
    bank = mx.concatenate([source.astype(dtype) for source in sources.values()], axis=1)
    slots = mx.array(starts[inputs.segment] + inputs.index)
    gathered = mx.take_along_axis(bank, slots[..., None], axis=1)
    return mx.where(mx.array(inputs.pad_masks)[..., None], gathered, mx.zeros_like(gathered))


def map_checkpoint_key(key: str) -> str | None:
    if key.startswith(TORCH_HEAD_PREFIXES):
        return None
    if key in RENAMED:
        return RENAMED[key]
    if key.startswith(VLM_PREFIX + "language_model."):
        name = "language." + key.removeprefix(VLM_PREFIX + "language_model.")
        return name.replace("linear_attn.conv1d.weight", "linear_attn.conv_weight")
    if key.startswith(VLM_PREFIX + "visual."):
        return "visual." + key.removeprefix(VLM_PREFIX + "visual.")
    raise ValueError(f"checkpoint tensor {key} has no place in the MLX backbone")


def convert_tensor(name: str, value: mx.array, dtype: mx.Dtype) -> mx.array:
    if name == "visual.patch_embed.weight":
        value = value.reshape(value.shape[0], -1)
    if name.endswith("linear_attn.conv_weight"):
        value = value.transpose(0, 2, 1)
    return value.astype(mx.float32 if name.endswith(FP32_SUFFIXES) else dtype)


def load_backbone_weights(model: MlxBackbone, weights_file: Path, dtype: mx.Dtype) -> None:
    loaded = {}
    for key, value in mx.load(str(weights_file)).items():
        name = map_checkpoint_key(key)
        if name is not None:
            loaded[name] = convert_tensor(name, value, dtype)
    expected = {name: value.shape for name, value in tree_flatten(model.parameters())}
    expected["embed_tokens.weight"] = loaded["embed_tokens.weight"].shape
    missing, unknown = expected.keys() - loaded.keys(), loaded.keys() - expected.keys()
    if missing or unknown:
        raise ValueError(f"MLX backbone weights: missing {sorted(missing)}, unknown {sorted(unknown)}")
    wrong = {
        name: (loaded[name].shape, shape) for name, shape in expected.items() if loaded[name].shape != tuple(shape)
    }
    if wrong:
        raise ValueError(f"MLX backbone weights of the wrong shape, loaded vs expected: {wrong}")
    model.update(tree_unflatten(list(loaded.items())))
    mx.eval(model.parameters())
