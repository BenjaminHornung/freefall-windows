from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from dexter_mlx.config import LAYER_NORM_EPS, ROTARY_THETA


@dataclass(frozen=True)
class VisionShape:
    depth: int
    hidden: int
    intermediate: int
    heads: int
    patch: int
    temporal_patch: int
    merge: int
    out_hidden: int
    position_side: int
    in_channels: int

    @classmethod
    def read(cls, vision_config) -> "VisionShape":
        side = int(vision_config.num_position_embeddings**0.5)
        return cls(
            depth=vision_config.depth,
            hidden=vision_config.hidden_size,
            intermediate=vision_config.intermediate_size,
            heads=vision_config.num_heads,
            patch=vision_config.patch_size,
            temporal_patch=vision_config.temporal_patch_size,
            merge=vision_config.spatial_merge_size,
            out_hidden=vision_config.out_hidden_size,
            position_side=side,
            in_channels=vision_config.in_channels,
        )


@dataclass(frozen=True)
class GridTables:
    indices: mx.array
    weights: mx.array
    cos: mx.array
    sin: mx.array


def interpolation_table(shape: VisionShape, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    side = shape.position_side
    rows = torch.linspace(0, side - 1, height)
    cols = torch.linspace(0, side - 1, width)
    rows_floor, cols_floor = rows.int(), cols.int()
    rows_ceil = (rows_floor + 1).clip(max=side - 1)
    cols_ceil = (cols_floor + 1).clip(max=side - 1)
    dh, dw = rows - rows_floor, cols - cols_floor
    base, base_ceil = rows_floor * side, rows_ceil * side
    indices = [
        (base[:, None] + cols_floor[None]).flatten(),
        (base[:, None] + cols_ceil[None]).flatten(),
        (base_ceil[:, None] + cols_floor[None]).flatten(),
        (base_ceil[:, None] + cols_ceil[None]).flatten(),
    ]
    weights = [
        ((1 - dh)[:, None] * (1 - dw)[None]).flatten(),
        ((1 - dh)[:, None] * dw[None]).flatten(),
        (dh[:, None] * (1 - dw)[None]).flatten(),
        (dh[:, None] * dw[None]).flatten(),
    ]
    return torch.stack(indices).numpy(), torch.stack(weights).numpy()


def merge_order(shape: VisionShape, height: int, width: int, values: np.ndarray) -> np.ndarray:
    m = shape.merge
    grid = values.reshape(*values.shape[:-1], height // m, m, width // m, m)
    axes = tuple(range(values.ndim - 1))
    return grid.transpose(*axes, -4, -2, -3, -1).reshape(*values.shape[:-1], -1)


def rotary_positions(shape: VisionShape, height: int, width: int) -> np.ndarray:
    rows = np.repeat(np.arange(height)[:, None], width, axis=1)
    cols = np.repeat(np.arange(width)[None], height, axis=0)
    coords = np.stack([rows, cols]).reshape(2, -1)
    return merge_order(shape, height, width, coords).T


def build_grid_tables(shape: VisionShape, height: int, width: int) -> GridTables:
    indices, weights = interpolation_table(shape, height, width)
    head_dim = shape.hidden // shape.heads
    rotary_dim = head_dim // 2
    inverse = 1.0 / (ROTARY_THETA ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    table = np.outer(np.arange(max(height, width), dtype=np.float32), inverse.astype(np.float32))
    positions = rotary_positions(shape, height, width)
    rotary = table[positions].reshape(len(positions), -1)
    emb = np.concatenate([rotary, rotary], axis=-1).astype(np.float32)
    return GridTables(
        indices=mx.array(merge_order(shape, height, width, indices)),
        weights=mx.array(merge_order(shape, height, width, weights)),
        cos=mx.array(np.cos(emb)),
        sin=mx.array(np.sin(emb)),
    )


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class VisionAttention(nn.Module):
    def __init__(self, shape: VisionShape):
        super().__init__()
        self.heads = shape.heads
        self.qkv = nn.Linear(shape.hidden, 3 * shape.hidden)
        self.proj = nn.Linear(shape.hidden, shape.hidden)

    def __call__(self, x: mx.array, tables: GridTables) -> mx.array:
        length = x.shape[0]
        qkv = self.qkv(x).reshape(length, 3, self.heads, -1)
        query, key, value = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        cos, sin = tables.cos[:, None], tables.sin[:, None]
        query = (query.astype(mx.float32) * cos + rotate_half(query.astype(mx.float32)) * sin).astype(x.dtype)
        key = (key.astype(mx.float32) * cos + rotate_half(key.astype(mx.float32)) * sin).astype(x.dtype)
        query, key, value = (state.transpose(1, 0, 2)[None] for state in (query, key, value))
        out = mx.fast.scaled_dot_product_attention(query, key, value, scale=query.shape[-1] ** -0.5)
        return self.proj(out[0].transpose(1, 0, 2).reshape(length, -1))


class VisionMlp(nn.Module):
    def __init__(self, shape: VisionShape):
        super().__init__()
        self.linear_fc1 = nn.Linear(shape.hidden, shape.intermediate)
        self.linear_fc2 = nn.Linear(shape.intermediate, shape.hidden)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, shape: VisionShape):
        super().__init__()
        self.norm1 = nn.LayerNorm(shape.hidden, eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(shape.hidden, eps=LAYER_NORM_EPS)
        self.attn = VisionAttention(shape)
        self.mlp = VisionMlp(shape)

    def __call__(self, x: mx.array, tables: GridTables) -> mx.array:
        x = x + self.attn(self.norm1(x), tables)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    def __init__(self, shape: VisionShape):
        super().__init__()
        merged = shape.hidden * shape.merge**2
        self.norm = nn.LayerNorm(shape.hidden, eps=LAYER_NORM_EPS)
        self.linear_fc1 = nn.Linear(merged, merged)
        self.linear_fc2 = nn.Linear(merged, shape.out_hidden)
        self.merged = merged

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(-1, self.merged)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    def __init__(self, shape: VisionShape):
        super().__init__()
        self.shape = shape
        patch_values = shape.in_channels * shape.temporal_patch * shape.patch**2
        self.patch_embed = nn.Linear(patch_values, shape.hidden)
        self.pos_embed = nn.Embedding(shape.position_side**2, shape.hidden)
        self.blocks = [VisionBlock(shape) for _ in range(shape.depth)]
        self.merger = PatchMerger(shape)
        self.tables: dict[tuple[int, int], GridTables] = {}

    def __call__(self, flat_patches: mx.array, height: int, width: int) -> mx.array:
        if flat_patches.shape[0] != height * width:
            raise ValueError(f"{flat_patches.shape[0]} patches do not fill a {height}x{width} grid")
        tables = self.grid_tables(height, width)
        hidden = self.patch_embed(flat_patches.astype(self.patch_embed.weight.dtype))
        table = self.pos_embed.weight
        positions = (table[tables.indices] * tables.weights[..., None].astype(table.dtype)).sum(axis=0)
        hidden = hidden + positions
        for block in self.blocks:
            hidden = block(hidden, tables)
        return self.merger(hidden)

    def grid_tables(self, height: int, width: int) -> GridTables:
        if (height, width) not in self.tables:
            self.tables[(height, width)] = build_grid_tables(self.shape, height, width)
        return self.tables[(height, width)]
