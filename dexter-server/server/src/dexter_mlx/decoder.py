from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from dexter_mlx.config import (
    DEFAULT_MROPE_SECTION,
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    MROPE_OFFSETS,
    MROPE_ROWS,
    POSITION_AXES,
)
from dexter_mlx.gated_delta import gated_delta_rule


@dataclass(frozen=True)
class TextShape:
    hidden: int
    intermediate: int
    layer_types: tuple[str, ...]
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    mrope_section: tuple[int, int, int]
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    conv_kernel: int
    eps: float

    @classmethod
    def read(cls, text_config, num_layers: int) -> "TextShape":
        rope = text_config.rope_parameters
        return cls(
            hidden=text_config.hidden_size,
            intermediate=text_config.intermediate_size,
            layer_types=tuple(text_config.layer_types)[: num_layers if num_layers > 0 else None],
            heads=text_config.num_attention_heads,
            kv_heads=text_config.num_key_value_heads,
            head_dim=text_config.head_dim,
            rotary_dim=int(text_config.head_dim * rope.get("partial_rotary_factor", 1.0)),
            rope_theta=float(rope["rope_theta"]),
            mrope_section=tuple(rope.get("mrope_section", DEFAULT_MROPE_SECTION)),
            linear_key_heads=text_config.linear_num_key_heads,
            linear_value_heads=text_config.linear_num_value_heads,
            linear_key_dim=text_config.linear_key_head_dim,
            linear_value_dim=text_config.linear_value_head_dim,
            conv_kernel=text_config.linear_conv_kernel_dim,
            eps=text_config.rms_norm_eps,
        )


def centred_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), 1.0 + weight.astype(mx.float32), eps).astype(x.dtype)


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def text_rotary_tables(shape: TextShape, positions: np.ndarray) -> tuple[mx.array, mx.array]:
    if positions.ndim != POSITION_AXES or positions.shape[0] != MROPE_ROWS:
        raise ValueError(f"m-RoPE positions are (3, B, L), got {positions.shape}")
    exponents = np.arange(0, shape.rotary_dim, 2, dtype=np.int64).astype(np.float32) / shape.rotary_dim
    inverse = (1.0 / (np.float32(shape.rope_theta) ** exponents)).astype(np.float32)
    freqs = positions.astype(np.float32)[..., None] * inverse
    interleaved = freqs[0].copy()
    for row, offset in enumerate(MROPE_OFFSETS, start=1):
        span = slice(offset, shape.mrope_section[row] * 3, 3)
        interleaved[..., span] = freqs[row][..., span]
    emb = np.concatenate([interleaved, interleaved], axis=-1)
    return mx.array(np.cos(emb)), mx.array(np.sin(emb))


class FullAttention(nn.Module):
    def __init__(self, shape: TextShape):
        super().__init__()
        self.shape = shape
        self.q_proj = nn.Linear(shape.hidden, shape.heads * shape.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(shape.hidden, shape.kv_heads * shape.head_dim, bias=False)
        self.v_proj = nn.Linear(shape.hidden, shape.kv_heads * shape.head_dim, bias=False)
        self.o_proj = nn.Linear(shape.heads * shape.head_dim, shape.hidden, bias=False)
        self.q_norm = nn.RMSNorm(shape.head_dim)
        self.k_norm = nn.RMSNorm(shape.head_dim)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        shape = self.shape
        batch, length, _ = x.shape
        projected = self.q_proj(x).reshape(batch, length, shape.heads, 2 * shape.head_dim)
        query, gate = projected[..., : shape.head_dim], projected[..., shape.head_dim :]
        query = centred_rms_norm(query, self.q_norm.weight, shape.eps).transpose(0, 2, 1, 3)
        key = self.k_proj(x).reshape(batch, length, shape.kv_heads, shape.head_dim)
        key = centred_rms_norm(key, self.k_norm.weight, shape.eps).transpose(0, 2, 1, 3)
        value = self.v_proj(x).reshape(batch, length, shape.kv_heads, shape.head_dim).transpose(0, 2, 1, 3)
        query, key = self.rotate(query, cos, sin), self.rotate(key, cos, sin)
        out = mx.fast.scaled_dot_product_attention(query, key, value, scale=shape.head_dim**-0.5, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate.reshape(batch, length, -1)))

    def rotate(self, states: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        rotary = self.shape.rotary_dim
        turned, kept = states[..., :rotary], states[..., rotary:]
        cos, sin = cos[:, None].astype(states.dtype), sin[:, None].astype(states.dtype)
        return mx.concatenate([turned * cos + rotate_half(turned) * sin, kept], axis=-1)


class GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        normed = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps).astype(x.dtype)
        scaled = self.weight.astype(mx.float32) * normed.astype(mx.float32)
        return (scaled * nn.silu(gate.astype(mx.float32))).astype(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, shape: TextShape):
        super().__init__()
        self.shape = shape
        self.key_width = shape.linear_key_heads * shape.linear_key_dim
        self.value_width = shape.linear_value_heads * shape.linear_value_dim
        conv_width = 2 * self.key_width + self.value_width
        self.in_proj_qkv = nn.Linear(shape.hidden, conv_width, bias=False)
        self.in_proj_z = nn.Linear(shape.hidden, self.value_width, bias=False)
        self.in_proj_b = nn.Linear(shape.hidden, shape.linear_value_heads, bias=False)
        self.in_proj_a = nn.Linear(shape.hidden, shape.linear_value_heads, bias=False)
        self.conv_weight = mx.zeros((conv_width, shape.conv_kernel, 1))
        self.A_log = mx.zeros((shape.linear_value_heads,))
        self.dt_bias = mx.ones((shape.linear_value_heads,))
        self.norm = GatedNorm(shape.linear_value_dim, shape.eps)
        self.out_proj = nn.Linear(self.value_width, shape.hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        shape = self.shape
        batch, length, _ = x.shape
        mixed = self.in_proj_qkv(x)
        padded = mx.pad(mixed, [(0, 0), (shape.conv_kernel - 1, 0), (0, 0)])
        mixed = nn.silu(mx.conv1d(padded, self.conv_weight.astype(mixed.dtype), groups=mixed.shape[-1]))
        query = mixed[..., : self.key_width].reshape(batch, length, shape.linear_key_heads, shape.linear_key_dim)
        key = mixed[..., self.key_width : 2 * self.key_width].reshape(
            batch, length, shape.linear_key_heads, shape.linear_key_dim
        )
        value = mixed[..., 2 * self.key_width :].reshape(
            batch, length, shape.linear_value_heads, shape.linear_value_dim
        )
        beta = mx.sigmoid(self.in_proj_b(x).astype(mx.float32))
        softplus = nn.softplus(self.in_proj_a(x).astype(mx.float32) + self.dt_bias.astype(mx.float32))
        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * softplus
        state = mx.zeros((batch, shape.linear_value_heads, shape.linear_value_dim, shape.linear_key_dim))
        out, _ = gated_delta_rule(query, key, value, log_decay, beta, state)
        z = self.in_proj_z(x).reshape(batch, length, shape.linear_value_heads, shape.linear_value_dim)
        out = self.norm(out.astype(x.dtype), z).reshape(batch, length, self.value_width)
        return self.out_proj(out)


class Mlp(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, shape: TextShape, layer_type: str):
        super().__init__()
        self.shape = shape
        self.layer_type = layer_type
        if layer_type == FULL_ATTENTION:
            self.self_attn = FullAttention(shape)
        elif layer_type == LINEAR_ATTENTION:
            self.linear_attn = GatedDeltaNet(shape)
        else:
            raise ValueError(f"unknown Qwen3.5 layer type {layer_type!r}")
        self.input_layernorm = nn.RMSNorm(shape.hidden)
        self.post_attention_layernorm = nn.RMSNorm(shape.hidden)
        self.mlp = Mlp(shape.hidden, shape.intermediate)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        normed = centred_rms_norm(x, self.input_layernorm.weight, self.shape.eps)
        if self.layer_type == FULL_ATTENTION:
            mixed = x + self.self_attn(normed, cos, sin)
        else:
            mixed = x + self.linear_attn(normed)
        return mixed + self.mlp(centred_rms_norm(mixed, self.post_attention_layernorm.weight, self.shape.eps))


class TextDecoder(nn.Module):
    def __init__(self, shape: TextShape):
        super().__init__()
        self.shape = shape
        self.layers = [DecoderLayer(shape, layer_type) for layer_type in shape.layer_types]
        self.norm = nn.RMSNorm(shape.hidden)

    def __call__(self, embeds: mx.array, positions: np.ndarray) -> mx.array:
        cos, sin = text_rotary_tables(self.shape, positions)
        hidden = embeds
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        return centred_rms_norm(hidden, self.norm.weight, self.shape.eps)
