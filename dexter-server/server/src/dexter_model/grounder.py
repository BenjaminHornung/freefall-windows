"""Fast one-shot GUI grounding engine for Holo-3.1-0.8B and UI-Venus-2B.

The engine loads a single vision-language model on CPU first (so INT8 weight
quantization happens before the CUDA transfer), runs one image+instruction
prefill, and then a manual greedy decode with a static hybrid KV/GDN cache and
an optional CUDA graph for the one-token decode step.

No CUDA calls are made unless the selected device is a CUDA device.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
from PIL import Image

log = logging.getLogger(__name__)


MODEL_ALIASES: dict[str, str] = {
    "holo-0.8b": "holo-0.8b",
    "holo": "holo-0.8b",
    "holo-3.1-0.8b": "holo-0.8b",
    "holo-3.1-0.8b-v1": "holo-0.8b",
    "solfanbtc/holo-3.1-0.8b-v1": "holo-0.8b",
    "hcompany/holo-3.1-0.8b": "holo-0.8b",
    "ui-venus-2b": "ui-venus-2b",
    "ui-venus": "ui-venus-2b",
    "ui-venus-1.5-2b": "ui-venus-2b",
    "inclusionai/ui-venus-1.5-2b": "ui-venus-2b",
}

MODEL_REPOS: dict[str, tuple[str, ...]] = {
    "holo-0.8b": ("Solfanbtc/Holo-3.1-0.8B-v1", "Hcompany/Holo-3.1-0.8B"),
    "ui-venus-2b": ("inclusionAI/UI-Venus-1.5-2B",),
}

MODEL_TYPES: dict[str, str] = {
    "holo-0.8b": "holo",
    "ui-venus-2b": "ui-venus",
}

MODEL_LABELS: dict[str, str] = {
    "holo-0.8b": "holo-3.1-0.8b",
    "ui-venus-2b": "ui-venus-1.5-2b",
}

# Measured peak reserved memory on an RTX PRO 500, in MiB, for every model a lane
# can load. `none` keeps the checkpoint's own precision (bf16/fp16), so it is the
# expensive row. `dexter_server.gpu_slot` imports this table, so the lane budget
# and the grounder agree on one set of numbers.
PEAK_ESTIMATES_MB: dict[tuple[str, str], int] = {
    ("holo-0.8b", "none"): 2740,
    ("holo-0.8b", "int8"): 2120,
    ("ui-venus-2b", "int8"): 3780,
    ("ui-venus-2b", "none"): 5504,
    ("dexter", "fp8_w8a8"): 3400,
    ("dexter", "int8"): 3200,
    ("dexter", "none"): 3800,
    # Deixis runs in a supervised llama-server child, so the row is the whole
    # VRAM the lane costs: Q4_K_M weights plus the Q8_0 vision projector. The
    # parent process never allocates it, which is why every quantize mode of the
    # same GGUF reports one number; `q4_k_m` is the file the lane actually loads.
    ("deixis-0.8b", "none"): 1150,
    ("deixis-0.8b", "int8"): 1150,
    ("deixis-0.8b", "q4_k_m"): 1150,
    ("deixis", "none"): 1150,
    ("deixis", "int8"): 1150,
    ("deixis", "q4_k_m"): 1150,
    # GUI-Owl-1.5-2B-Instruct (MIT) runs in the same supervised llama-server
    # child (Q4_K_M + mmproj-Q8_0, measured +2583 MB VRAM delta on RTX PRO 500).
    ("gui-owl-1.5-2b", "none"): 2700,
    ("gui-owl-1.5-2b", "int8"): 2700,
    ("gui-owl-1.5-2b", "q4_k_m"): 2700,
    ("gui-owl", "none"): 2700,
    ("gui-owl", "int8"): 2700,
    ("gui-owl", "q4_k_m"): 2700,
}

HOLO_FORCED_PREFIX = '{"x":'
HOLO_SYSTEM_PROMPT = (
    "You are Holo, a GUI grounding agent for computer-use automation. "
    "Given a screenshot and an instruction, locate the exact UI element to click. "
    'Return ONLY a JSON object {"x": int, "y": int} where x and y are integers '
    "in [0, 1000] normalized to the image with (0, 0) at the top-left corner."
)
UI_VENUS_PROMPT_TEMPLATE = (
    "Output the center point of the position corresponding to the following "
    "instruction: \n{instruction}. \n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. "
    "Additionally, if the task is infeasible (e.g., the task is not related to "
    "the image), the output should be [-1,-1]."
)

HF_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer*",
    "chat_template*",
    "processor_config*",
    "preprocessor_config*",
    "merges.txt",
    "vocab.json",
    "generation_config.json",
]


def normalize_model_alias(model: str) -> str:
    key = str(model).strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(
        f"Unsupported grounding model {model!r}; expected one of "
        f"{sorted({v for v in MODEL_ALIASES.values()})}"
    )


def normalize_ground_quantize(quantize: str | None) -> str:
    raw = (quantize or "none").strip().lower()
    if raw in ("", "none", "bf16", "fp16", "fp32", "off"):
        return "none"
    if raw in ("int8", "w8a16"):
        return "int8"
    if raw in ("int4", "w4a16"):
        raise ValueError(
            "int4 quantization is disabled for grounding: measured 8/9 hits "
            "with a 52 px error; use 'none' or 'int8'"
        )
    raise ValueError(
        f"Unsupported grounding quantization {quantize!r}; expected 'none' or 'int8'"
    )


def model_label(model: str, quantize: str) -> str:
    alias = normalize_model_alias(model)
    quant = normalize_ground_quantize(quantize)
    dtype = "bf16" if quant == "none" else quant
    return f"{MODEL_LABELS[alias]}-{dtype}"


def peak_estimate_mb(model: str, quantize: str) -> int:
    alias = normalize_model_alias(model)
    quant = normalize_ground_quantize(quantize)
    try:
        return PEAK_ESTIMATES_MB[(alias, quant)]
    except KeyError as exc:
        raise ValueError(
            f"No peak estimate for {alias!r} with quantization {quant!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Output parsing and coordinate mapping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedPoint:
    found: bool
    norm: tuple[int, int] | None
    method: str
    reason: str | None = None


@dataclass(frozen=True)
class ImageGeometry:
    """Mapping from model-normalized [0, 1000] coordinates to original pixels.

    The image pipeline is: crop ``crop_box`` (left, top, width, height in
    original pixels) -> resize the crop to ``resized_size`` -> pad the result
    onto ``padded_size`` at (``pad_left``, ``pad_top``). The model output is
    normalized against the final padded canvas. ``None`` crop/resized/padded
    values mean the whole original image / crop size.
    """

    original_size: tuple[int, int]
    crop_box: tuple[int, int, int, int] | None = None
    resized_size: tuple[int, int] | None = None
    padded_size: tuple[int, int] | None = None
    pad_left: int = 0
    pad_top: int = 0

    def __post_init__(self) -> None:
        ow, oh = self.original_size
        if ow <= 0 or oh <= 0:
            raise ValueError("original_size must be positive")
        x0, y0, cw, ch = self.crop
        if cw <= 0 or ch <= 0 or x0 < 0 or y0 < 0 or x0 + cw > ow or y0 + ch > oh:
            raise ValueError("crop_box must lie inside the original image")
        for size in (self.resized_size, self.padded_size):
            if size is not None and (size[0] <= 0 or size[1] <= 0):
                raise ValueError("resized/padded sizes must be positive")
        if self.pad_left < 0 or self.pad_top < 0:
            raise ValueError("padding offsets must be non-negative")
        if self.padded_size is not None:
            if self.pad_left >= self.padded_size[0] or self.pad_top >= self.padded_size[1]:
                raise ValueError("padding offset must be smaller than padded size")

    @property
    def crop(self) -> tuple[int, int, int, int]:
        if self.crop_box is not None:
            return self.crop_box
        ow, oh = self.original_size
        return (0, 0, ow, oh)

    @property
    def content_size(self) -> tuple[int, int]:
        if self.resized_size is not None:
            return self.resized_size
        _, _, cw, ch = self.crop
        return (cw, ch)

    @property
    def canvas_size(self) -> tuple[int, int]:
        if self.padded_size is not None:
            return self.padded_size
        return self.content_size

    @classmethod
    def identity(cls, original_size: tuple[int, int]) -> "ImageGeometry":
        return cls(original_size=original_size)

    @classmethod
    def resized(
        cls, original_size: tuple[int, int], max_edge: int
    ) -> "ImageGeometry":
        ow, oh = original_size
        if max_edge <= 0 or max(ow, oh) <= max_edge:
            resized = (ow, oh)
        else:
            scale = max_edge / float(max(ow, oh))
            resized = (max(1, round(ow * scale)), max(1, round(oh * scale)))
        return cls(original_size=original_size, resized_size=resized)

    def map_norm(self, norm: tuple[int, int]) -> tuple[int, int]:
        nx, ny = norm
        canvas_w, canvas_h = self.canvas_size
        content_w, content_h = self.content_size
        x0, y0, crop_w, crop_h = self.crop
        canvas_x = nx / 1000.0 * canvas_w
        canvas_y = ny / 1000.0 * canvas_h
        content_x = (canvas_x - self.pad_left) * crop_w / content_w
        content_y = (canvas_y - self.pad_top) * crop_h / content_h
        ow, oh = self.original_size
        px = min(max(round(x0 + content_x), 0), ow - 1)
        py = min(max(round(y0 + content_y), 0), oh - 1)
        return px, py


def _normalize_parsed_point(
    x: float,
    y: float,
    method: str,
    input_size: tuple[int, int] | None,
) -> ParsedPoint:
    if not math.isfinite(x) or not math.isfinite(y):
        return ParsedPoint(False, None, method, "parse")
    if x < 0.0 or y < 0.0:
        return ParsedPoint(False, None, method + "_negative", "not_found")
    if (
        0.0 <= x <= 1.0
        and 0.0 <= y <= 1.0
        and (not float(x).is_integer() or not float(y).is_integer())
    ):
        nx = round(x * 1000.0)
        ny = round(y * 1000.0)
        return ParsedPoint(
            True,
            (min(max(int(nx), 0), 1000), min(max(int(ny), 0), 1000)),
            method + "_normalized_0_1",
        )
    if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
        return ParsedPoint(
            True,
            (min(max(round(x), 0), 1000), min(max(round(y), 0), 1000)),
            method + "_normalized_0_1000",
        )
    if input_size is not None and input_size[0] > 0 and input_size[1] > 0:
        iw, ih = input_size
        if 0.0 <= x <= iw and 0.0 <= y <= ih:
            nx = round(x / iw * 1000.0)
            ny = round(y / ih * 1000.0)
            return ParsedPoint(
                True,
                (min(max(int(nx), 0), 1000), min(max(int(ny), 0), 1000)),
                method + "_pixels",
            )
    return ParsedPoint(False, None, method + "_out_of_range", "parse")


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_holo_output(
    text: str, input_size: tuple[int, int] | None = None
) -> ParsedPoint:
    if not text or not text.strip():
        return ParsedPoint(False, None, "empty", "parse")
    raw: tuple[float, float] | None = None
    method = ""
    for match in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(match.group(0))
        except Exception:
            continue
        if isinstance(obj, dict) and "x" in obj and "y" in obj:
            try:
                x = float(obj["x"])
                y = float(obj["y"])
            except (TypeError, ValueError):
                continue
            raw = (x, y)
            method = "json"
            break
    if raw is None:
        match = re.search(
            r"x\s*[=:]\s*(-?\d+(?:\.\d+)?)\s*[,;\s]+y\s*[=:]\s*(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if match:
            raw = (float(match.group(1)), float(match.group(2)))
            method = "xy_regex"
    if raw is None:
        numbers = [float(v) for v in _NUMBER_RE.findall(text)]
        if len(numbers) >= 2:
            raw = (numbers[0], numbers[1])
            method = "numbers"
    if raw is None:
        return ParsedPoint(False, None, "parse_fail", "parse")
    return _normalize_parsed_point(raw[0], raw[1], method, input_size)


def parse_ui_venus_output(
    text: str, input_size: tuple[int, int] | None = None
) -> ParsedPoint:
    if not text or not text.strip():
        return ParsedPoint(False, None, "empty", "parse")
    raw: tuple[float, float] | None = None
    method = ""
    match = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
        r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if match:
        x1, y1, x2, y2 = (float(match.group(i)) for i in range(1, 5))
        if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
            return ParsedPoint(False, None, "bbox4_center", "not_found")
        raw = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        method = "bbox4_center"
    if raw is None:
        match = re.search(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            text,
        )
        if match:
            raw = (float(match.group(1)), float(match.group(2)))
            method = "point2d"
    if raw is None:
        numbers = [float(v) for v in _NUMBER_RE.findall(text)]
        if len(numbers) >= 4:
            raw = ((numbers[0] + numbers[2]) / 2.0, (numbers[1] + numbers[3]) / 2.0)
            method = "fallback_4nums"
        elif len(numbers) >= 2:
            raw = (numbers[0], numbers[1])
            method = "fallback_2nums"
    if raw is None:
        return ParsedPoint(False, None, "parse_fail", "parse")
    if raw[0] == -1 and raw[1] == -1:
        return ParsedPoint(False, None, method, "not_found")
    return _normalize_parsed_point(raw[0], raw[1], method, input_size)


def parse_model_output(
    model_type: str, text: str, input_size: tuple[int, int] | None = None
) -> ParsedPoint:
    if model_type == "holo":
        return parse_holo_output(text, input_size)
    if model_type in ("ui-venus", "ui_venus", "ui-venus-2b"):
        return parse_ui_venus_output(text, input_size)
    raise ValueError(f"Unsupported model type {model_type!r}")


def filter_result_by_confidence(
    found: bool,
    reason: str | None,
    confidence: float,
    min_confidence: float,
) -> tuple[bool, str | None]:
    if not found:
        return False, reason
    if min_confidence > 0.0 and confidence < min_confidence:
        return False, "low_confidence"
    return True, reason


# ---------------------------------------------------------------------------
# Prompting and token masks
# ---------------------------------------------------------------------------


def build_grounding_messages(
    model_type: str, image: Image.Image, instruction: str
) -> list[dict[str, Any]]:
    if model_type == "holo":
        return [
            {"role": "system", "content": [{"type": "text", "text": HOLO_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Locate the UI element for: {instruction}"},
                ],
            },
        ]
    prompt_text = UI_VENUS_PROMPT_TEMPLATE.format(instruction=instruction)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def _tokenizer_decode(tokenizer: Any, ids: list[int], skip_special_tokens: bool = True) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    except TypeError:
        return tokenizer.decode(ids)


def _tokenizer_encode(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        try:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        except TypeError:
            ids = tokenizer(text, add_special_tokens=False).input_ids
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    return [int(v) for v in ids]


def build_forced_prefix(tokenizer: Any, prefix: str) -> list[int] | None:
    """Return prefix token ids only when the tokenizer round-trips the prefix."""
    if not prefix:
        return None
    try:
        ids = _tokenizer_encode(tokenizer, prefix)
    except Exception:
        return None
    if not ids:
        return None
    try:
        decoded = _tokenizer_decode(tokenizer, ids, skip_special_tokens=True)
    except Exception:
        return None
    if decoded != prefix and decoded.strip() != prefix.strip():
        return None
    return ids


def coordinate_charset(model_type: str) -> frozenset[str]:
    if model_type == "holo":
        return frozenset('0123456789.-,:"{}xy ')
    if model_type in ("ui-venus", "ui_venus"):
        return frozenset("0123456789.-,[] ")
    raise ValueError(f"Unsupported model type {model_type!r}")


def _tokenizer_vocab_size(tokenizer: Any) -> int:
    size = 0
    try:
        vocab = tokenizer.get_vocab()
        if vocab:
            size = max(int(i) for i in vocab.values()) + 1
    except Exception:
        pass
    try:
        size = max(size, int(tokenizer.vocab_size))
    except Exception:
        pass
    try:
        size = max(size, len(tokenizer))
    except Exception:
        pass
    return size


def build_coordinate_token_mask(
    tokenizer: Any,
    model_type: str,
    *,
    extra_ids: Sequence[int] = (),
    vocab_size: int | None = None,
    allowed_chars: Sequence[str] | None = None,
) -> torch.Tensor:
    """Boolean mask of vocabulary entries that decode to coordinate characters."""
    chars = frozenset(allowed_chars) if allowed_chars is not None else coordinate_charset(model_type)
    size = int(vocab_size) if vocab_size and vocab_size > 0 else _tokenizer_vocab_size(tokenizer)
    mask = torch.zeros(size, dtype=torch.bool)
    allowed_raw = set(chars) | {"\u0120", "\u010a", "\u0109"}
    vocab: dict[str, int] = {}
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        vocab = {}

    candidates: list[tuple[int, str]] = []
    if vocab:
        for token, idx in vocab.items():
            idx_int = int(idx)
            if not (0 <= idx_int < size):
                continue
            if isinstance(token, bytes):
                try:
                    token = token.decode("utf-8")
                except Exception:
                    continue
            if not token:
                continue
            if all(ch in allowed_raw for ch in token):
                candidates.append((idx_int, token))
    else:
        for idx in range(size):
            candidates.append((idx, str(idx)))

    for idx, _token in candidates:
        try:
            piece = _tokenizer_decode(tokenizer, [idx], skip_special_tokens=True)
        except Exception:
            try:
                piece = _tokenizer_decode(tokenizer, [idx], skip_special_tokens=False)
            except Exception:
                continue
        if not piece:
            continue
        if all(ch in chars for ch in piece):
            mask[idx] = True
    for idx in extra_ids:
        idx_int = int(idx)
        if 0 <= idx_int < size:
            mask[idx_int] = True
    return mask


_DIGIT_PIECE_CHARS = frozenset('0123456789.,-+[]{}:"xy \t')


def is_coordinate_digit_piece(piece: str) -> bool:
    """True when a decoded token contributes coordinate digits (not separators)."""
    return bool(piece) and any(ch.isdigit() for ch in piece) and all(
        ch in _DIGIT_PIECE_CHARS for ch in piece
    )


def eos_token_ids(tokenizer: Any, model: Any | None = None) -> set[int]:
    ids: set[int] = set()

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                add(item)
            return
        try:
            ids.add(int(value))
        except (TypeError, ValueError):
            pass

    add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        gen = getattr(model, "generation_config", None)
        if gen is not None:
            add(getattr(gen, "eos_token_id", None))
        config = getattr(model, "config", None)
        text_config = getattr(config, "text_config", config)
        if text_config is not None:
            add(getattr(text_config, "eos_token_id", None))
    return ids


# ---------------------------------------------------------------------------
# Static hybrid cache and manual greedy decode
# ---------------------------------------------------------------------------


class StaticHybridCache:
    """Preallocated KV cache for full-attention layers plus fixed GDN state."""

    is_compileable = False

    def __init__(
        self,
        config: Any,
        *,
        max_len: int = 4096,
        batch_size: int = 1,
    ) -> None:
        text_config = getattr(config, "text_config", config)
        self.config = text_config
        num_layers = int(getattr(text_config, "num_hidden_layers", 0))
        layer_types = getattr(text_config, "layer_types", None)
        if not layer_types:
            layer_types = ["full_attention"] * num_layers
        self.layer_types = list(layer_types)
        self.num_layers = len(self.layer_types)
        self.transformer_layers = [
            i for i, kind in enumerate(self.layer_types) if kind == "full_attention"
        ]
        if "linear_attention" in self.layer_types:
            self.last_linear_layer = (
                len(self.layer_types) - 1 - self.layer_types[::-1].index("linear_attention")
            )
        else:
            self.last_linear_layer = -1
        self.is_sliding = [False] * self.num_layers
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.key_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.conv_states: list[torch.Tensor | None] = [None] * self.num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * self.num_layers
        self._conv_buffers: list[torch.Tensor | None] = [None] * self.num_layers
        self._recurrent_buffers: list[torch.Tensor | None] = [None] * self.num_layers
        self.seen_tokens = 0
        self.decode_ready = False
        self._prefill_start: int | None = None

    def __len__(self) -> int:
        return self.num_layers

    @property
    def has_previous_state(self) -> bool:
        if self.last_linear_layer < 0:
            return False
        return self.conv_states[self.last_linear_layer] is not None

    def begin_prefill(self) -> None:
        self.seen_tokens = 0
        self.decode_ready = False
        # Grounder prefills from position 0; keeping it on the host avoids
        # reading the CUDA cache_position tensor in update().
        self._prefill_start = 0

    def _ensure_kv_buffers(
        self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        buf = self.key_cache[layer_idx]
        expected_shape = (
            key_states.shape[0],
            key_states.shape[1],
            self.max_len,
            key_states.shape[3],
        )
        if buf is not None:
            if tuple(buf.shape) != expected_shape or buf.dtype != key_states.dtype:
                raise RuntimeError(
                    f"static KV buffer mismatch at layer {layer_idx}: "
                    f"{tuple(buf.shape)}/{buf.dtype} vs {expected_shape}/{key_states.dtype}"
                )
            return
        self.key_cache[layer_idx] = torch.zeros(
            expected_shape, dtype=key_states.dtype, device=key_states.device
        )
        self.value_cache[layer_idx] = torch.zeros(
            expected_shape, dtype=value_states.dtype, device=value_states.device
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_kv_buffers(layer_idx, key_states, value_states)
        key_buf = self.key_cache[layer_idx]
        value_buf = self.value_cache[layer_idx]
        assert key_buf is not None and value_buf is not None
        cache_position = None
        if isinstance(cache_kwargs, dict):
            cache_position = cache_kwargs.get("cache_position")
        seq_len = key_states.shape[2]
        if self.decode_ready and seq_len == 1:
            if cache_position is None:
                pos = torch.tensor(
                    [self.seen_tokens], dtype=torch.long, device=key_states.device
                )
            else:
                pos = cache_position
            key_buf.index_copy_(2, pos, key_states)
            value_buf.index_copy_(2, pos, value_states)
            return key_buf, value_buf
        if self._prefill_start is not None and not self.decode_ready:
            start = self._prefill_start
        elif cache_position is not None:
            start = int(cache_position[0].item())
        else:
            start = int(self.seen_tokens)
        end = start + seq_len
        if end > self.max_len:
            raise ValueError(
                f"sequence length {end} exceeds static cache max_len {self.max_len}"
            )
        key_buf[:, :, start:end, :].copy_(key_states)
        value_buf[:, :, start:end, :].copy_(value_states)
        return key_buf[:, :, :end], value_buf[:, :, :end]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.seen_tokens)

    def get_mask_sizes(
        self, cache_position: torch.Tensor, layer_idx: int = 0
    ) -> tuple[int, int]:
        if self.decode_ready:
            return self.max_len, 0
        return int(cache_position.shape[0]) + int(self.seen_tokens), 0

    def finish_prefill(self) -> None:
        for idx, kind in enumerate(self.layer_types):
            if kind != "linear_attention":
                continue
            conv = self.conv_states[idx]
            if conv is not None:
                buf = self._conv_buffers[idx]
                if (
                    buf is None
                    or buf.shape != conv.shape
                    or buf.dtype != conv.dtype
                    or buf.device != conv.device
                ):
                    buf = torch.empty_like(conv, memory_format=torch.contiguous_format)
                    self._conv_buffers[idx] = buf
                with torch.no_grad():
                    buf.copy_(conv)
                self.conv_states[idx] = buf
            rec = self.recurrent_states[idx]
            if rec is not None:
                buf = self._recurrent_buffers[idx]
                if (
                    buf is None
                    or buf.shape != rec.shape
                    or buf.dtype != rec.dtype
                    or buf.device != rec.device
                ):
                    buf = torch.empty_like(rec, memory_format=torch.contiguous_format)
                    self._recurrent_buffers[idx] = buf
                with torch.no_grad():
                    buf.copy_(rec)
                self.recurrent_states[idx] = buf
        self._prefill_start = None
        self.decode_ready = True

    def snapshot_decode_states(self, position: int) -> dict[str, Any]:
        kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in self.transformer_layers:
            key_buf = self.key_cache[idx]
            value_buf = self.value_cache[idx]
            if key_buf is None or value_buf is None:
                continue
            kv_slots[idx] = (
                key_buf[:, :, position : position + 1, :].clone(),
                value_buf[:, :, position : position + 1, :].clone(),
            )
        conv_snapshot = {
            idx: buf.clone()
            for idx, buf in enumerate(self._conv_buffers)
            if buf is not None
        }
        rec_snapshot = {
            idx: buf.clone()
            for idx, buf in enumerate(self._recurrent_buffers)
            if buf is not None
        }
        return {"position": int(position), "kv": kv_slots, "conv": conv_snapshot, "rec": rec_snapshot}

    def restore_decode_states(self, snapshot: dict[str, Any]) -> None:
        position = int(snapshot["position"])
        with torch.no_grad():
            for idx, (key_slot, value_slot) in snapshot["kv"].items():
                key_buf = self.key_cache[idx]
                value_buf = self.value_cache[idx]
                if key_buf is None or value_buf is None:
                    continue
                key_buf[:, :, position : position + 1, :].copy_(key_slot)
                value_buf[:, :, position : position + 1, :].copy_(value_slot)
            for idx, conv in snapshot["conv"].items():
                buf = self._conv_buffers[idx]
                if buf is not None:
                    buf.copy_(conv)
            for idx, rec in snapshot["rec"].items():
                buf = self._recurrent_buffers[idx]
                if buf is not None:
                    buf.copy_(rec)

    def release_device_buffers(self) -> None:
        self.key_cache = [None] * self.num_layers
        self.value_cache = [None] * self.num_layers
        self.conv_states = [None] * self.num_layers
        self.recurrent_states = [None] * self.num_layers
        self._conv_buffers = [None] * self.num_layers
        self._recurrent_buffers = [None] * self.num_layers
        self.seen_tokens = 0
        self.decode_ready = False
        self._prefill_start = None


@dataclass
class GreedyDecodeResult:
    text: str
    tokens: list[int] = field(default_factory=list)
    digit_confidences: list[float] = field(default_factory=list)
    steps: int = 0


class StaticDecodeSession:
    """Fixed-shape decode inputs + one-token CUDA graph capture/replay."""

    def __init__(
        self,
        model: Any,
        cache: StaticHybridCache,
        *,
        tokenizer: Any,
        allowed_mask: torch.Tensor,
        eos_ids: set[int],
        stop_chars: Sequence[str],
        device: torch.device | str,
        dtype: torch.dtype,
        use_cuda_graphs: bool = False,
    ) -> None:
        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        self.stop_chars = tuple(stop_chars)
        self.eos_ids = set(int(v) for v in eos_ids)
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.allowed_mask = allowed_mask.to(device=self.device, dtype=torch.bool)
        self.input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.cache_position = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.position_ids = torch.zeros((3, 1, 1), dtype=torch.long, device=self.device)
        self.attention_mask = torch.zeros(
            (1, 1, 1, cache.max_len), dtype=torch.bool, device=self.device
        )
        self.graph: Any | None = None
        self.graph_output: torch.Tensor | None = None
        self.graphs_active = False
        self._graph_failed = False

    def prepare_for_prompt(self, prompt_len: int) -> None:
        if prompt_len + 1 > self.cache.max_len:
            raise ValueError(
                f"prompt length {prompt_len} exceeds static cache max_len {self.cache.max_len}"
            )
        self.attention_mask.fill_(False)
        self.attention_mask[..., : prompt_len + 1] = True

    def _fill_step(self, next_id: int, pos: int, delta: int) -> None:
        if pos >= self.cache.max_len:
            raise ValueError(f"decode position {pos} exceeds cache max_len {self.cache.max_len}")
        self.input_ids.fill_(int(next_id))
        self.cache_position.fill_(int(pos))
        self.position_ids.fill_(int(pos + delta))
        self.attention_mask[..., int(pos)] = True

    def _forward_step(self) -> torch.Tensor:
        outputs = self.model(
            input_ids=self.input_ids,
            past_key_values=self.cache,
            cache_position=self.cache_position,
            position_ids=self.position_ids,
            attention_mask=self.attention_mask,
            use_cache=True,
            return_dict=True,
        )
        logits = outputs.logits
        if logits.ndim == 3:
            logits = logits[:, -1, :]
        return logits.reshape(-1)

    def _ensure_graph(self, current_pos: int) -> None:
        if (
            not self.use_cuda_graphs
            or self.device.type != "cuda"
            or self.graph is not None
            or self._graph_failed
        ):
            return
        from dexter_model.inference import _capture_cuda_graph  # noqa: PLC0415

        snapshot = self.cache.snapshot_decode_states(current_pos)
        try:
            try:
                graph, output = _capture_cuda_graph(
                    self._forward_step, device=self.device
                )
            finally:
                self.cache.restore_decode_states(snapshot)
            self.graph = graph
            self.graph_output = output
            self.graphs_active = True
        except Exception as exc:  # pragma: no cover - depends on CUDA runtime
            log.warning(
                "Grounder CUDA graph capture failed; falling back to eager decode: %s",
                exc,
            )
            self.graph = None
            self.graph_output = None
            self.graphs_active = False
            self._graph_failed = True
            if self.device.type == "cuda":
                try:
                    torch.cuda.synchronize(self.device)
                except Exception:
                    pass

    def run_step(self, next_id: int, pos: int, delta: int) -> torch.Tensor:
        self._fill_step(next_id, pos, delta)
        self._ensure_graph(pos)
        if self.graph is not None:
            self.graph.replay()
            assert self.graph_output is not None
            return self.graph_output.reshape(-1)
        return self._forward_step()

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.allowed_mask.numel() != logits.numel():
            resized = torch.zeros(
                logits.numel(), dtype=torch.bool, device=self.allowed_mask.device
            )
            count = min(self.allowed_mask.numel(), logits.numel())
            resized[:count] = self.allowed_mask[:count]
            for eid in self.eos_ids:
                if 0 <= eid < resized.numel():
                    resized[eid] = True
            self.allowed_mask = resized
        return logits.masked_fill(~self.allowed_mask, float("-inf"))

    def decode_token(self, token_id: int) -> str:
        try:
            return _tokenizer_decode(self.tokenizer, [int(token_id)], skip_special_tokens=True)
        except Exception:
            return ""

    def release(self) -> None:
        graph = self.graph
        self.graph = None
        self.graph_output = None
        self.graphs_active = False
        self._graph_failed = False
        if graph is not None and hasattr(graph, "reset"):
            try:
                graph.reset()
            except Exception:
                pass


def decode_greedy_static(
    session: StaticDecodeSession,
    first_logits: torch.Tensor,
    *,
    prompt_len: int,
    rope_delta: int | float | torch.Tensor = 0,
    max_new_tokens: int = 24,
    initial_text: str = "",
) -> GreedyDecodeResult:
    if max_new_tokens <= 0:
        return GreedyDecodeResult(text=initial_text)
    if isinstance(rope_delta, torch.Tensor):
        delta = int(rope_delta.reshape(-1)[0].item())
    else:
        delta = int(rope_delta)
    if prompt_len + max_new_tokens - 1 > session.cache.max_len:
        raise ValueError(
            f"prompt_len {prompt_len} + max_new_tokens {max_new_tokens} exceeds "
            f"static cache max_len {session.cache.max_len}"
        )
    session.prepare_for_prompt(prompt_len)
    logits = first_logits.reshape(-1)
    text = initial_text
    result = GreedyDecodeResult(text=text)
    for step in range(max_new_tokens):
        logits_f = logits.float()
        probs = torch.softmax(logits_f, dim=-1)
        masked = session.mask_logits(logits_f)
        next_id = int(torch.argmax(masked).item())
        prob = float(probs[next_id].item())
        if next_id in session.eos_ids:
            break
        result.tokens.append(next_id)
        piece = session.decode_token(next_id)
        text += piece
        result.text = text
        if is_coordinate_digit_piece(piece):
            result.digit_confidences.append(prob)
        result.steps += 1
        if any(ch in text for ch in session.stop_chars):
            break
        if step + 1 >= max_new_tokens:
            break
        pos = prompt_len + step
        logits = session.run_step(next_id, pos, delta)
    return result


# ---------------------------------------------------------------------------
# Model loading and patches
# ---------------------------------------------------------------------------


def _resolve_model_path(alias: str, *, local_files_only: bool | None = None) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if local_files_only is None:
        local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes")
    errors: list[str] = []
    for repo_id in MODEL_REPOS[alias]:
        try:
            return str(
                snapshot_download(
                    repo_id,
                    allow_patterns=HF_ALLOW_PATTERNS,
                    local_files_only=local_files_only,
                )
            )
        except Exception as exc:
            errors.append(f"{repo_id}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        f"Could not locate grounding model for alias {alias!r} (" + "; ".join(errors) + ")"
    )


def _replace_module_child(model: nn.Module, module_name: str, replacement: nn.Module) -> None:
    parent_name, _, child_name = module_name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, replacement)


def _quantize_hf_model_cpu_int8(model: nn.Module) -> int:
    """Quantize nn.Linear layers to INT8 weight-only on CPU; keeps lm_head bf16."""
    from dexter_model.quantize import Int8WeightOnlyLinear  # noqa: PLC0415

    targets: list[tuple[str, nn.Linear]] = []
    for name, module in list(model.named_modules()):
        if name and type(module) is nn.Linear and name != "lm_head":
            targets.append((name, module))
    for name, linear in targets:
        _replace_module_child(model, name, Int8WeightOnlyLinear.from_linear(linear))
    gc.collect()
    return len(targets)


def fast_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-device, CUDA-graph-safe replacement for ``torch_recurrent_gated_delta_rule``.

    Upstream allocates ``torch.zeros(...)`` on CPU and calls ``.to(value)``, which
    triggers a host-to-device copy forbidden during CUDA graph capture. This version
    allocates directly on ``value.device`` and updates ``initial_state`` in place so
    captured single-token decode graphs retain updated recurrent state across replays.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (1.0 / (k_head_dim**0.5))

    if initial_state is None:
        state = torch.zeros(
            (batch_size, num_heads, k_head_dim, v_head_dim),
            dtype=value.dtype,
            device=value.device,
        )
    elif initial_state.dtype == value.dtype and initial_state.device == value.device:
        state = initial_state
    else:
        state = initial_state.to(dtype=value.dtype, device=value.device)

    if sequence_length == 1:
        q_t = query[:, :, 0]
        k_t = key[:, :, 0]
        v_t = value[:, :, 0]
        g_t = g[:, :, 0].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, 0].unsqueeze(-1)

        next_state = state * g_t
        kv_mem = (next_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        next_state = next_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out_t = (next_state * q_t.unsqueeze(-1)).sum(dim=-2)
        core_attn_out = out_t.unsqueeze(2)
        if output_final_state:
            if (
                initial_state is not None
                and initial_state.shape == next_state.shape
                and initial_state.device == next_state.device
            ):
                initial_state.copy_(next_state)
                last_recurrent_state: torch.Tensor | None = initial_state
            else:
                last_recurrent_state = next_state
        else:
            last_recurrent_state = None
        return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state

    core_attn_out = torch.zeros(
        (batch_size, num_heads, sequence_length, v_head_dim),
        dtype=value.dtype,
        device=value.device,
    )
    curr_state = state
    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        curr_state = curr_state * g_t
        kv_mem = (curr_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        curr_state = curr_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (curr_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if output_final_state:
        if (
            initial_state is not None
            and initial_state.shape == curr_state.shape
            and initial_state.device == curr_state.device
        ):
            initial_state.copy_(curr_state)
            last_recurrent_state = initial_state
        else:
            last_recurrent_state = curr_state
    else:
        last_recurrent_state = None
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


def _patch_recurrent_inplace(linear_attn: nn.Module) -> None:
    orig = getattr(linear_attn, "recurrent_gated_delta_rule", None)
    if orig is None or getattr(orig, "_grounder_inplace", False):
        return
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: PLC0415
            torch_recurrent_gated_delta_rule,
        )
    except Exception:
        torch_recurrent_gated_delta_rule = None

    if torch_recurrent_gated_delta_rule is not None and orig is torch_recurrent_gated_delta_rule:
        fast_recurrent_gated_delta_rule._grounder_inplace = True  # type: ignore[attr-defined]
        linear_attn.recurrent_gated_delta_rule = fast_recurrent_gated_delta_rule
        return

    def wrapped(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
        initial_state = kwargs.get("initial_state")
        if initial_state is None and len(args) >= 6:
            initial_state = args[5]
        out, new_state = orig(*args, **kwargs)
        if (
            initial_state is not None
            and new_state is not None
            and new_state is not initial_state
            and new_state.shape == initial_state.shape
        ):
            with torch.no_grad():
                initial_state.copy_(new_state)
            return out, initial_state
        return out, new_state

    wrapped._grounder_inplace = True  # type: ignore[attr-defined]
    linear_attn.recurrent_gated_delta_rule = wrapped


def patch_grounder_model(model: nn.Module) -> None:
    """Apply fast GDN prefill, in-place recurrence, and sdpa vision attention."""
    inner = getattr(model, "model", model)
    text_model = getattr(inner, "language_model", inner)
    layers = getattr(text_model, "layers", None)
    try:
        from dexter_model.prefix import (  # noqa: PLC0415
            bind_linear_attn_mask_shim,
            fast_chunk_gated_delta_rule,
        )
        from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: PLC0415
            torch_chunk_gated_delta_rule,
        )
    except Exception:
        fast_chunk_gated_delta_rule = None
        bind_linear_attn_mask_shim = None
        torch_chunk_gated_delta_rule = None

    if layers is not None:
        if bind_linear_attn_mask_shim is not None:
            try:
                bind_linear_attn_mask_shim(text_model)
            except Exception:
                pass
        for layer in layers:
            linear_attn = getattr(layer, "linear_attn", None)
            if linear_attn is None:
                continue
            if (
                fast_chunk_gated_delta_rule is not None
                and torch_chunk_gated_delta_rule is not None
                and getattr(linear_attn, "chunk_gated_delta_rule", None)
                is torch_chunk_gated_delta_rule
            ):
                linear_attn.chunk_gated_delta_rule = fast_chunk_gated_delta_rule
            _patch_recurrent_inplace(linear_attn)

    try:
        model.set_attn_implementation({"vision_config": "sdpa"})
    except Exception:
        try:
            visual = getattr(inner, "visual", None)
            vision_config = getattr(visual, "config", None)
            if vision_config is not None:
                vision_config._attn_implementation = "sdpa"
        except Exception:
            pass
    if inner is not model and hasattr(inner, "mtp"):
        try:
            del inner.mtp
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Grounder
# ---------------------------------------------------------------------------


@dataclass
class GroundingOutput:
    found: bool
    x: int | None
    y: int | None
    norm: tuple[int, int] | None
    confidence: float
    model: str
    timings: dict[str, float]
    tokens: int = 0
    reason: str | None = None


class Grounder:
    """One-shot grounding engine with sleep/wake lifecycle."""

    def __init__(
        self,
        *,
        model: nn.Module,
        processor: Any,
        model_alias: str,
        model_type: str,
        quantize: str,
        device: torch.device,
        cuda_graphs: bool,
        cache: StaticHybridCache,
        allowed_mask: torch.Tensor,
        eos_ids: set[int],
        prompt_kwargs: dict[str, Any],
        model_label: str,
        max_edge: int = 1280,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.model_alias = model_alias
        self.model_type = model_type
        self.quantize = quantize
        self.device = device
        self.cuda_graphs = bool(cuda_graphs)
        self.cache = cache
        self.allowed_mask = allowed_mask
        self.eos_ids = set(eos_ids)
        self.prompt_kwargs = dict(prompt_kwargs)
        self.model_label = model_label
        self.max_edge = int(max_edge)
        self._dtype = torch.bfloat16
        for param in model.parameters():
            if param.is_floating_point():
                self._dtype = param.dtype
                break
        self._session: StaticDecodeSession | None = None
        self._is_asleep = False
        self._pending_wake_ms = 0.0
        self._last_geometry: ImageGeometry | None = None
        self._last_input_size: tuple[int, int] | None = None

    @classmethod
    def load(
        cls,
        model: str = "holo-0.8b",
        device: str = "cuda:0",
        quantize: str = "none",
        cuda_graphs: bool = True,
    ) -> "Grounder":
        alias = normalize_model_alias(model)
        quant = normalize_ground_quantize(quantize)
        model_type = MODEL_TYPES[alias]
        label = model_label(alias, quant)
        if str(device).strip().lower() == "auto":
            target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            target_device = torch.device(device)

        model_path = _resolve_model_path(alias)
        from transformers import (  # noqa: PLC0415
            AutoModelForImageTextToText,
            AutoProcessor,
        )

        processor = AutoProcessor.from_pretrained(model_path)
        tokenizer = getattr(processor, "tokenizer", processor)
        dtype = torch.bfloat16
        hf_model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            low_cpu_mem_usage=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        patch_grounder_model(hf_model)
        if quant == "int8":
            _quantize_hf_model_cpu_int8(hf_model)
        hf_model = hf_model.to(target_device).eval()

        prompt_kwargs: dict[str, Any] = {}
        if model_type == "holo":
            template = getattr(processor, "chat_template", None)
            if isinstance(template, str) and "enable_thinking" in template:
                prompt_kwargs["chat_template"] = (
                    "{%- set enable_thinking = false -%}\n" + template
                )

        eos_ids = eos_token_ids(tokenizer, hf_model)
        text_config = getattr(hf_model.config, "text_config", hf_model.config)
        vocab_size = int(getattr(text_config, "vocab_size", 0) or 0)
        allowed_mask = build_coordinate_token_mask(
            tokenizer,
            model_type,
            extra_ids=tuple(eos_ids),
            vocab_size=vocab_size or None,
        )
        max_len = 4096 if model_type == "holo" else 2048
        cache = StaticHybridCache(hf_model.config, max_len=max_len)
        return cls(
            model=hf_model,
            processor=processor,
            model_alias=alias,
            model_type=model_type,
            quantize=quant,
            device=target_device,
            cuda_graphs=cuda_graphs,
            cache=cache,
            allowed_mask=allowed_mask,
            eos_ids=eos_ids,
            prompt_kwargs=prompt_kwargs,
            model_label=label,
        )

    @property
    def is_asleep(self) -> bool:
        return self._is_asleep

    @property
    def graphs_active(self) -> bool:
        return self._session is not None and self._session.graphs_active

    def _ensure_session(self) -> StaticDecodeSession:
        if self._session is None:
            stop_chars = ("}",) if self.model_type == "holo" else ("]",)
            self._session = StaticDecodeSession(
                self.model,
                self.cache,
                tokenizer=self.tokenizer,
                allowed_mask=self.allowed_mask.clone(),
                eos_ids=self.eos_ids,
                stop_chars=stop_chars,
                device=self.device,
                dtype=self._dtype,
                use_cuda_graphs=self.cuda_graphs,
            )
        return self._session

    def _append_prefix_inputs(
        self, inputs: dict[str, Any], prefix_ids: Sequence[int]
    ) -> dict[str, Any]:
        input_ids = inputs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            return inputs
        count = len(prefix_ids)
        if count == 0:
            return inputs
        prefix = torch.tensor(
            [list(prefix_ids)], dtype=input_ids.dtype, device=input_ids.device
        )
        inputs["input_ids"] = torch.cat([input_ids, prefix], dim=1)
        for key in ("attention_mask", "token_type_ids"):
            tensor = inputs.get(key)
            if isinstance(tensor, torch.Tensor) and tensor.shape == input_ids.shape:
                ext = torch.ones(
                    (tensor.shape[0], count), dtype=tensor.dtype, device=tensor.device
                )
                inputs[key] = torch.cat([tensor, ext], dim=1)
        for key in ("mm_token_type_ids",):
            tensor = inputs.get(key)
            if isinstance(tensor, torch.Tensor) and tensor.shape == input_ids.shape:
                ext = torch.zeros(
                    (tensor.shape[0], count), dtype=tensor.dtype, device=tensor.device
                )
                inputs[key] = torch.cat([tensor, ext], dim=1)
        return inputs

    def _prepare_inputs(
        self, image_jpeg: bytes, instruction: str
    ) -> tuple[dict[str, Any], ImageGeometry, tuple[int, int], float, str | None, int]:
        started = time.perf_counter()
        if not image_jpeg:
            raise ValueError("image_jpeg is empty")
        with Image.open(io.BytesIO(image_jpeg)) as raw_image:
            image = raw_image.convert("RGB")
        original_size = image.size
        if max(original_size) > self.max_edge:
            scale = self.max_edge / float(max(original_size))
            resized_size = (
                max(1, round(original_size[0] * scale)),
                max(1, round(original_size[1] * scale)),
            )
            image = image.resize(resized_size, Image.Resampling.LANCZOS)
        else:
            resized_size = original_size
        geometry = ImageGeometry(original_size=original_size, resized_size=resized_size)
        messages = build_grounding_messages(self.model_type, image, instruction)
        raw_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **self.prompt_kwargs,
        )
        inputs = dict(raw_inputs)
        forced_prefix: str | None = None
        if self.model_type == "holo":
            prefix_ids = build_forced_prefix(self.tokenizer, HOLO_FORCED_PREFIX)
            if prefix_ids is not None:
                inputs = self._append_prefix_inputs(inputs, prefix_ids)
                forced_prefix = HOLO_FORCED_PREFIX
        device_inputs: dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                device_inputs[key] = value.to(self.device)
            else:
                device_inputs[key] = value
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prep_ms = (time.perf_counter() - started) * 1000.0
        input_ids = device_inputs.get("input_ids")
        prompt_len = int(input_ids.shape[-1]) if isinstance(input_ids, torch.Tensor) else 0
        return device_inputs, geometry, resized_size, prep_ms, forced_prefix, prompt_len

    def _prefill(
        self, inputs: dict[str, Any], prompt_len: int
    ) -> tuple[torch.Tensor, float, float, int]:
        cache = self.cache
        cache.begin_prefill()
        cache_position = torch.arange(prompt_len, dtype=torch.long, device=self.device)
        inner = getattr(self.model, "model", None)
        visual = getattr(inner, "visual", None) if inner is not None else None
        handles: list[Any] = []
        hook_state: dict[str, Any] = {}
        cuda = self.device.type == "cuda"
        if visual is not None:
            if cuda:
                def pre_hook(_mod: Any, _args: Any) -> None:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    hook_state["start"] = event

                def post_hook(_mod: Any, _args: Any, _out: Any) -> None:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    hook_state["end"] = event
            else:
                def pre_hook(_mod: Any, _args: Any) -> None:
                    hook_state["start"] = time.perf_counter()

                def post_hook(_mod: Any, _args: Any, _out: Any) -> None:
                    hook_state["end"] = time.perf_counter()
            handles.append(visual.register_forward_pre_hook(pre_hook))
            handles.append(visual.register_forward_hook(post_hook))
        try:
            if cuda:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                with torch.inference_mode():
                    outputs = self.model(
                        **inputs,
                        past_key_values=cache,
                        use_cache=True,
                        cache_position=cache_position,
                        return_dict=True,
                    )
                end_event.record()
                torch.cuda.synchronize(self.device)
                total_prefill_ms = float(start_event.elapsed_time(end_event))
                vision_ms = 0.0
                if "start" in hook_state and "end" in hook_state:
                    vision_ms = float(
                        hook_state["start"].elapsed_time(hook_state["end"])
                    )
            else:
                started = time.perf_counter()
                with torch.inference_mode():
                    outputs = self.model(
                        **inputs,
                        past_key_values=cache,
                        use_cache=True,
                        cache_position=cache_position,
                        return_dict=True,
                    )
                total_prefill_ms = (time.perf_counter() - started) * 1000.0
                vision_ms = 0.0
                if "start" in hook_state and "end" in hook_state:
                    vision_ms = (hook_state["end"] - hook_state["start"]) * 1000.0
        finally:
            for handle in handles:
                handle.remove()
        logits = getattr(outputs, "logits", None)
        if logits is None:
            logits = outputs[0]
        logits = logits[:, -1, :]
        cache.seen_tokens = prompt_len
        cache.finish_prefill()
        rope_deltas = getattr(inner, "rope_deltas", None) if inner is not None else None
        delta = 0
        if rope_deltas is not None:
            try:
                delta = int(rope_deltas.reshape(-1)[0].item())
            except Exception:
                delta = 0
        prefill_ms = max(0.0, total_prefill_ms - vision_ms)
        return logits, vision_ms, prefill_ms, delta

    def ground(
        self,
        instruction: str,
        image_jpeg: bytes,
        *,
        min_confidence: float = 0.0,
        max_new_tokens: int = 24,
    ) -> GroundingOutput:
        pending_wake_ms = self._pending_wake_ms
        self._pending_wake_ms = 0.0
        wall_start = time.perf_counter()
        if self._is_asleep:
            self.wake()
            wake_local_ms = self._pending_wake_ms
            self._pending_wake_ms = 0.0
        else:
            wake_local_ms = 0.0
        wake_ms = pending_wake_ms + wake_local_ms

        with torch.inference_mode():
            (
                inputs,
                geometry,
                input_size,
                prep_ms,
                forced_prefix,
                prompt_len,
            ) = self._prepare_inputs(image_jpeg, instruction)
            self._last_geometry = geometry
            self._last_input_size = input_size
            logits, vision_ms, prefill_ms, rope_delta = self._prefill(inputs, prompt_len)
            session = self._ensure_session()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                decode_start_event = torch.cuda.Event(enable_timing=True)
                decode_end_event = torch.cuda.Event(enable_timing=True)
                decode_start_event.record()
                trace = decode_greedy_static(
                    session,
                    logits,
                    prompt_len=prompt_len,
                    rope_delta=rope_delta,
                    max_new_tokens=max_new_tokens,
                    initial_text=forced_prefix or "",
                )
                decode_end_event.record()
                torch.cuda.synchronize(self.device)
                decode_ms = float(
                    decode_start_event.elapsed_time(decode_end_event)
                )
            else:
                decode_started = time.perf_counter()
                trace = decode_greedy_static(
                    session,
                    logits,
                    prompt_len=prompt_len,
                    rope_delta=rope_delta,
                    max_new_tokens=max_new_tokens,
                    initial_text=forced_prefix or "",
                )
                decode_ms = (time.perf_counter() - decode_started) * 1000.0

        confidence = min(trace.digit_confidences) if trace.digit_confidences else 0.0
        parsed = parse_model_output(
            self.model_type, trace.text, input_size=self._last_input_size
        )
        found = parsed.found
        reason = parsed.reason
        norm = parsed.norm
        x: int | None = None
        y: int | None = None
        if found and norm is not None:
            x, y = geometry.map_norm(norm)
        found, reason = filter_result_by_confidence(
            found, reason, confidence, float(min_confidence)
        )
        if not found:
            x = None
            y = None
            norm = None

        wall_elapsed_ms = (time.perf_counter() - wall_start) * 1000.0
        total_ms = wall_elapsed_ms + (pending_wake_ms if wake_local_ms > 0.0 else 0.0)
        timings = {
            "prep_ms": round(prep_ms, 3),
            "vision_ms": round(vision_ms, 3),
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "total_ms": round(total_ms, 3),
            "wake_ms": round(wake_ms, 3),
        }
        return GroundingOutput(
            found=found,
            x=x,
            y=y,
            norm=norm,
            confidence=float(confidence),
            model=self.model_label,
            timings=timings,
            tokens=len(trace.tokens),
            reason=reason,
        )

    def sleep(self) -> None:
        if self._is_asleep:
            return
        cuda = self.device.type == "cuda"
        if cuda:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        if self._session is not None:
            self._session.release()
            self._session = None
        self.cache.release_device_buffers()
        self.model.to("cpu")
        gc.collect()
        if cuda:
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        self._is_asleep = True

    def wake(self) -> None:
        if not self._is_asleep:
            return
        started = time.perf_counter()
        self.model.to(self.device)
        if self.device.type == "cuda":
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        self._is_asleep = False
        self._pending_wake_ms = (time.perf_counter() - started) * 1000.0
