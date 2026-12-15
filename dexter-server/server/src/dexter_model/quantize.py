"""Weight and activation quantization for Dexter-1 PyTorch policies.

Provides both zero-dependency PyTorch quantized linear layers (``int8``,
``int4``, ``fp8``) that work across NVIDIA CUDA/Blackwell/Pascal, AMD ROCm,
and CPU backends, and optional ``torchao`` native kernel dispatch when
``torchao`` is installed on CUDA.

Sensitive spatial/control heads (``pointer_head``, ``task_status_head``,
``step_expert``, ``state_proj``, ``patch_embed``, ``embed_tokens``,
``lm_head``) are excluded by default to preserve coordinate accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

DEFAULT_SKIP_MODULES: tuple[str, ...] = (
    "pointer_head",
    "task_status_head",
    "step_expert",
    "state_proj",
    "patch_embed",
    "embed_tokens",
    "lm_head",
)

QUANTIZE_MODES: tuple[str, ...] = (
    "none",
    "int8",
    "int8-dynamic",
    "fp8",
    "fp8-dynamic",
    "int4",
)

_QUANTIZE_ALIASES: dict[str, str] = {
    "off": "none",
    "bf16": "none",
    "fp16": "none",
    "fp32": "none",
    "w8a16": "int8",
    "w8a8": "int8-dynamic",
    "w4a16": "int4",
    "float8": "fp8",
    "float8-dynamic": "fp8-dynamic",
}


def normalize_quantize_mode(mode: str | None) -> str:
    """Validate and canonicalize a quantization mode string."""
    if mode is None:
        return "none"
    raw = mode.strip().lower()
    if not raw:
        return "none"
    canonical = _QUANTIZE_ALIASES.get(raw, raw)
    if canonical not in QUANTIZE_MODES:
        raise ValueError(
            f"Unsupported quantize mode {mode!r}; expected one of {QUANTIZE_MODES}"
        )
    return canonical


class Int8WeightOnlyLinear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_int8: Tensor,
        weight_scale: Tensor,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", weight_int8.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_parameter("bias", None)
        self._can_cpu_int8pack = (
            hasattr(torch, "_weight_int8pack_mm")
            and (in_features % 32 == 0)
            and (out_features % 32 == 0)
        )

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8WeightOnlyLinear:
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32)
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            w_q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            bias = linear.bias.detach().clone() if linear.bias is not None else None
            # Keep scale on same device; store in fp16/bf16 when weight is low-prec else fp32
            scale_dtype = (
                linear.weight.dtype
                if linear.weight.dtype in (torch.float16, torch.bfloat16)
                else torch.float32
            )
            scale_buf = scale.to(dtype=scale_dtype, device=linear.weight.device)
            return cls(
                linear.in_features,
                linear.out_features,
                w_q.to(device=linear.weight.device),
                scale_buf,
                bias,
            )

    def dequantize_weight(self, dtype: torch.dtype) -> Tensor:
        return self.weight_int8.to(dtype) * self.weight_scale.to(dtype)

    def forward(self, x: Tensor) -> Tensor:
        if (
            self._can_cpu_int8pack
            and x.device.type == "cpu"
            and x.dtype == torch.bfloat16
            and self.weight_int8.device.type == "cpu"
            and self.weight_scale.dtype == torch.bfloat16
            and x.numel() > 0
        ):
            x2d = x.reshape(-1, self.in_features).contiguous()
            out = torch._weight_int8pack_mm(
                x2d, self.weight_int8, self.weight_scale.view(-1)
            )
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out.reshape(*x.shape[:-1], self.out_features)
        # Post-scaling avoids N*K elementwise multiplications while remaining algebraically equivalent.
        out = F.linear(x, self.weight_int8.to(x.dtype)) * self.weight_scale.to(
            x.dtype
        ).view(-1)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits=8"
        )


class Int4WeightOnlyLinear(nn.Module):
    """Group-wise symmetric packed INT4 weight-only linear layer (2 weights/byte)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        padded_in_features: int,
        weight_packed: Tensor | None,
        weight_scale: Tensor | None,
        bias: Tensor | None = None,
        *,
        weight_packed_cpu: Tensor | None = None,
        weight_scale_and_zeros: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.padded_in_features = padded_in_features
        if weight_packed is not None:
            self.register_buffer("weight_packed", weight_packed)
        else:
            self.register_buffer("weight_packed", None)
        if weight_scale is not None:
            self.register_buffer("weight_scale", weight_scale)
        else:
            self.register_buffer("weight_scale", None)
        if weight_packed_cpu is not None:
            self.register_buffer("weight_packed_cpu", weight_packed_cpu)
        else:
            self.register_buffer("weight_packed_cpu", None)
        if weight_scale_and_zeros is not None:
            self.register_buffer("weight_scale_and_zeros", weight_scale_and_zeros)
        else:
            self.register_buffer("weight_scale_and_zeros", None)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 128,
    ) -> Int4WeightOnlyLinear:
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be even >= 2, got {group_size}")
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32)
            out_features, in_features = w.shape
            eff_group_size = (
                group_size
                if in_features >= group_size
                else max(2, in_features + (in_features % 2))
            )
            n_groups = max(1, math.ceil(in_features / eff_group_size))
            padded_in = n_groups * eff_group_size
            if padded_in > in_features:
                w = F.pad(w, (0, padded_in - in_features))
            w_g = w.view(out_features, n_groups, eff_group_size)
            scale = w_g.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0
            # Signed symmetric [-7, 7] shifted by +8 -> [1, 15] fits in 4 unsigned bits
            q = torch.round(w_g / scale).clamp(-7, 7).to(torch.int32) + 8
            q_flat = q.view(out_features, padded_in)
            bias = linear.bias.detach().clone() if linear.bias is not None else None

            use_cpu_int4pack = (
                linear.weight.device.type == "cpu"
                and linear.weight.dtype == torch.bfloat16
                and hasattr(torch, "_convert_weight_to_int4pack_for_cpu")
                and hasattr(torch, "_weight_int4pack_mm_for_cpu")
                and in_features >= 32
                and out_features % 32 == 0
                and in_features % eff_group_size == 0
                and padded_in == in_features
                and os.environ.get("DEXTER_DISABLE_CPU_INT4PACK", "").lower()
                not in ("1", "true", "yes")
            )
            if use_cpu_int4pack:
                packed_cpu = torch._convert_weight_to_int4pack_for_cpu(q_flat, 1)
                scale_2d = scale.squeeze(-1).to(torch.bfloat16)
                sz = (
                    torch.stack((scale_2d, torch.zeros_like(scale_2d)), dim=-1)
                    .transpose(0, 1)
                    .contiguous()
                )
                return cls(
                    in_features,
                    out_features,
                    eff_group_size,
                    padded_in,
                    None,
                    None,
                    bias,
                    weight_packed_cpu=packed_cpu,
                    weight_scale_and_zeros=sz,
                )

            low = q_flat[:, 0::2] & 0x0F
            high = q_flat[:, 1::2] & 0x0F
            packed = (low | (high << 4)).to(torch.uint8)

            scale_dtype = (
                linear.weight.dtype
                if linear.weight.dtype in (torch.float16, torch.bfloat16)
                else torch.float32
            )
            scale_buf = scale.squeeze(-1).to(
                dtype=scale_dtype, device=linear.weight.device
            )
            return cls(
                in_features,
                out_features,
                eff_group_size,
                padded_in,
                packed.to(device=linear.weight.device),
                scale_buf,
                bias,
            )

    def dequantize_weight(self, dtype: torch.dtype) -> Tensor:
        if self.weight_packed_cpu is not None and self.weight_scale_and_zeros is not None:
            eye = torch.eye(
                self.in_features, dtype=torch.bfloat16, device=self.weight_packed_cpu.device
            )
            return (
                torch._weight_int4pack_mm_for_cpu(
                    eye,
                    self.weight_packed_cpu,
                    self.group_size,
                    self.weight_scale_and_zeros,
                )
                .t()
                .to(dtype)
            )
        assert self.weight_packed is not None and self.weight_scale is not None
        packed = self.weight_packed
        low = (packed & 0x0F).to(torch.int8) - 8
        high = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((low, high), dim=-1).view(
            self.out_features, self.padded_in_features
        )
        n_groups = self.weight_scale.shape[1]
        grouped = unpacked.view(self.out_features, n_groups, self.group_size).to(dtype)
        w = grouped * self.weight_scale.to(dtype).unsqueeze(-1)
        return w.view(self.out_features, self.padded_in_features)[:, : self.in_features]

    def forward(self, x: Tensor) -> Tensor:
        if (
            self.weight_packed_cpu is not None
            and self.weight_scale_and_zeros is not None
            and x.device.type == "cpu"
            and self.weight_packed_cpu.device.type == "cpu"
            and x.numel() > 0
        ):
            x2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
            out = torch._weight_int4pack_mm_for_cpu(
                x2d,
                self.weight_packed_cpu,
                self.group_size,
                self.weight_scale_and_zeros,
            )
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            if out.dtype != x.dtype:
                out = out.to(x.dtype)
            return out.reshape(*x.shape[:-1], self.out_features)
        w = self.dequantize_weight(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.bias is not None}, bits=4"
        )


class Float8WeightOnlyLinear(nn.Module):
    """Per-output-channel FP8 E4M3 linear layer with post-scale and optional CUDA _scaled_mm."""

    _FP8_MAX: float = 448.0

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_fp8: Tensor,
        weight_scale: Tensor,
        bias: Tensor | None = None,
        *,
        dynamic: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dynamic = dynamic
        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_parameter("bias", None)
        self._scaled_mm_ok: bool | None = (
            None
            if (
                dynamic
                and hasattr(torch, "_scaled_mm")
                and (in_features % 16 == 0)
                and (out_features % 16 == 0)
            )
            else False
        )

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, *, dynamic: bool = False
    ) -> Float8WeightOnlyLinear:
        fp8_max = cls._FP8_MAX
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32)
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / fp8_max
            w_fp8 = (w / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            scale_dtype = (
                linear.weight.dtype
                if linear.weight.dtype in (torch.float16, torch.bfloat16)
                else torch.float32
            )
            scale_buf = scale.to(dtype=scale_dtype, device=linear.weight.device)
            bias = linear.bias.detach().clone() if linear.bias is not None else None
            return cls(
                linear.in_features,
                linear.out_features,
                w_fp8.to(device=linear.weight.device),
                scale_buf,
                bias,
                dynamic=dynamic,
            )

    def dequantize_weight(self, dtype: torch.dtype) -> Tensor:
        return self.weight_fp8.to(dtype) * self.weight_scale.to(dtype)

    def forward(self, x: Tensor) -> Tensor:
        if (
            self._scaled_mm_ok is not False
            and x.is_cuda
            and self.weight_fp8.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.numel() > 0
        ):
            try:
                x2d = x.reshape(-1, self.in_features).contiguous()
                x_scale = (
                    x2d.abs().amax().to(torch.float32).clamp(min=1e-8)
                    / self._FP8_MAX
                )
                x_fp8 = (x2d / x_scale).clamp(-self._FP8_MAX, self._FP8_MAX).to(
                    torch.float8_e4m3fn
                )
                w_scale = self.weight_scale.to(torch.float32).view(1, -1)
                bias = self.bias.to(x.dtype) if self.bias is not None else None
                out = torch._scaled_mm(
                    x_fp8,
                    self.weight_fp8.t(),
                    scale_a=x_scale,
                    scale_b=w_scale,
                    bias=bias,
                    out_dtype=x.dtype,
                )
                self._scaled_mm_ok = True
                return out.reshape(*x.shape[:-1], self.out_features)
            except Exception:
                self._scaled_mm_ok = False
        out = F.linear(x, self.weight_fp8.to(x.dtype)) * self.weight_scale.to(
            x.dtype
        ).view(-1)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype=float8_e4m3fn, dynamic={self.dynamic}"
        )


@dataclass(frozen=True)
class QuantizeSummary:
    mode: str
    backend: str
    quantized_layers: int
    skipped_layers: int
    before_mb: float
    after_mb: float

    @property
    def savings_mb(self) -> float:
        return max(0.0, self.before_mb - self.after_mb)

    @property
    def savings_pct(self) -> float:
        return (self.savings_mb / self.before_mb * 100.0) if self.before_mb > 0 else 0.0


def estimate_model_memory_mb(model: nn.Module) -> dict[str, float]:
    """Measure live parameter and buffer byte footprint in MiB."""
    seen_ptrs: set[tuple[int, int]] = set()
    param_bytes = 0
    buffer_bytes = 0
    num_params = 0
    num_quantized = 0

    for p in model.parameters():
        key = (p.data_ptr(), p.numel() * p.element_size())
        num_params += p.numel()
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            param_bytes += key[1]

    for b in model.buffers():
        key = (b.data_ptr(), b.numel() * b.element_size())
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            buffer_bytes += key[1]

    for m in model.modules():
        if isinstance(
            m, (Int8WeightOnlyLinear, Int4WeightOnlyLinear, Float8WeightOnlyLinear)
        ):
            num_quantized += 1

    mib = float(1024 * 1024)
    total_bytes = param_bytes + buffer_bytes
    return {
        "param_mb": param_bytes / mib,
        "buffer_mb": buffer_bytes / mib,
        "total_mb": total_bytes / mib,
        "num_params": float(num_params),
        "num_quantized_layers": float(num_quantized),
    }


def _should_skip(module_name: str, skip_modules: Iterable[str]) -> bool:
    if not module_name:
        return False
    parts = set(module_name.split("."))
    for pattern in skip_modules:
        if pattern in parts or pattern in module_name:
            return True
    return False


def _replace_child(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parent_path, _, child_name = dotted_name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, child_name, new_module)


def _try_torchao_config(mode: str, group_size: int):
    if os.environ.get("DEXTER_DISABLE_TORCHAO", "").lower() in ("1", "true", "yes"):
        return None
    try:
        from torchao.quantization import (  # type: ignore[import-not-found]
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            Int4WeightOnlyConfig,
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )
    except Exception:
        return None

    cfg_map = {
        "int8": lambda: Int8WeightOnlyConfig(),
        "int8-dynamic": lambda: Int8DynamicActivationInt8WeightConfig(),
        "fp8": lambda: Float8WeightOnlyConfig(),
        "fp8-dynamic": lambda: Float8DynamicActivationFloat8WeightConfig(),
        "int4": lambda: Int4WeightOnlyConfig(group_size=group_size),
    }
    factory = cfg_map.get(mode)
    if factory is None:
        return None
    try:
        return quantize_, factory()
    except Exception:
        return None


def quantize_policy(
    policy: nn.Module,
    mode: str | None,
    *,
    skip_modules: tuple[str, ...] = DEFAULT_SKIP_MODULES,
    group_size: int = 128,
    use_torchao: bool = True,
) -> QuantizeSummary:
    """Quantize eligible ``nn.Linear`` layers on ``policy`` in-place.

    Uses ``torchao`` native quantized kernels when available on CUDA; otherwise
    falls back cleanly to pure-PyTorch quantized weight wrappers.
    """
    canonical = normalize_quantize_mode(mode)
    before_mb = estimate_model_memory_mb(policy)["total_mb"]
    if canonical == "none":
        return QuantizeSummary(
            mode="none",
            backend="none",
            quantized_layers=0,
            skipped_layers=0,
            before_mb=before_mb,
            after_mb=before_mb,
        )

    targets: list[tuple[str, nn.Linear]] = []
    skipped = 0
    for name, mod in list(policy.named_modules()):
        if name and type(mod) is nn.Linear:
            if _should_skip(name, skip_modules):
                skipped += 1
            else:
                targets.append((name, mod))

    if not targets:
        return QuantizeSummary(
            mode=canonical,
            backend="none",
            quantized_layers=0,
            skipped_layers=skipped,
            before_mb=before_mb,
            after_mb=before_mb,
        )

    on_cuda = any(p.is_cuda for p in policy.parameters())
    ao_pair = _try_torchao_config(canonical, group_size) if (use_torchao and on_cuda) else None
    if ao_pair is not None:
        quantize_fn, ao_cfg = ao_pair
        try:
            def _filter(mod: nn.Module, fqn: str) -> bool:
                return type(mod) is nn.Linear and not _should_skip(fqn, skip_modules)

            quantize_fn(policy, ao_cfg, filter_fn=_filter)
            after_mb = estimate_model_memory_mb(policy)["total_mb"]
            return QuantizeSummary(
                mode=canonical,
                backend="torchao",
                quantized_layers=len(targets),
                skipped_layers=skipped,
                before_mb=before_mb,
                after_mb=after_mb,
            )
        except Exception:
            # Fall through cleanly to pure-PyTorch wrappers if torchao refuses device/arch
            pass

    for name, linear in targets:
        if canonical in ("int8", "int8-dynamic"):
            qmod: nn.Module = Int8WeightOnlyLinear.from_linear(linear)
        elif canonical == "int4":
            qmod = Int4WeightOnlyLinear.from_linear(linear, group_size=group_size)
        elif canonical in ("fp8", "fp8-dynamic"):
            qmod = Float8WeightOnlyLinear.from_linear(
                linear, dynamic=(canonical == "fp8-dynamic")
            )
        else:  # pragma: no cover - guarded by normalize_quantize_mode
            raise ValueError(f"Unsupported quantize mode {canonical!r}")
        _replace_child(policy, name, qmod)

    for owner in (
        policy,
        getattr(policy, "model", None),
        getattr(policy, "vlm_with_expert", None),
        getattr(getattr(policy, "model", None), "vlm_with_expert", None),
    ):
        vc = getattr(owner, "_vision_cache", None)
        if vc is not None and hasattr(vc, "clear"):
            vc.clear()

    after_mb = estimate_model_memory_mb(policy)["total_mb"]
    return QuantizeSummary(
        mode=canonical,
        backend="pytorch",
        quantized_layers=len(targets),
        skipped_layers=skipped,
        before_mb=before_mb,
        after_mb=after_mb,
    )
