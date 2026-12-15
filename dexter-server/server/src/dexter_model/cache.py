"""Thread-safe bounded LRU caches for cross-step Dexter-1 acceleration.

Dexter-1 runs single-pass prefix prefill with ``use_cache=False`` and no
token-by-token autoregressive KV cache, so cross-step speedup comes from
eliminating redundant work across consecutive GUI agent steps:

- ``FrameDecodeCache``: caches JPEG decodes and native-resolution resizes by
  content digest (so sliding-window history frames and static screens are only
  decoded and resized once).
- ``VisionEmbedCache``: caches backbone visual patch embeddings per image key.
- ``PromptTokenCache``: caches tokenized task instruction outputs across steps.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import threading
from typing import Any, Generic, TypeVar

import torch
from torch import Tensor

K = TypeVar("K")
V = TypeVar("V")


def jpeg_content_key(data: bytes) -> bytes:
    """Return a compact collision-resistant key for raw encoded image bytes."""
    digest = hashlib.blake2b(data, digest_size=16).digest()
    return digest + len(data).to_bytes(8, "little")


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    size: int
    maxsize: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class _BoundedLRU(Generic[K, V]):
    """Thread-safe bounded OrderedDict LRU store."""

    def __init__(self, maxsize: int) -> None:
        if maxsize < 0:
            raise ValueError(f"maxsize must be >= 0, got {maxsize}")
        self.maxsize = maxsize
        self._items: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: K) -> V | None:
        if self.maxsize == 0:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            val = self._items.get(key)
            if val is None:
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return val

    def put(self, key: K, value: V) -> V:
        if self.maxsize == 0:
            return value
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            self._items[key] = value
            while len(self._items) > self.maxsize:
                self._items.popitem(last=False)
        return value

    def get_or_compute(self, key: K, fn: Callable[[], V]) -> V:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = fn()
        return self.put(key, value)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                size=len(self._items),
                maxsize=self.maxsize,
            )


class FrameDecodeCache:
    """LRU cache for decoded CHW frames and resized native uint8 frames."""

    def __init__(
        self,
        *,
        decode_maxsize: int = 16,
        native_maxsize: int = 32,
    ) -> None:
        self._decoded: _BoundedLRU[bytes, Tensor] = _BoundedLRU(decode_maxsize)
        self._native: _BoundedLRU[tuple[bytes, Any], Tensor] = _BoundedLRU(native_maxsize)

    def get_decoded(
        self,
        jpeg_bytes: bytes,
        decode_fn: Callable[[bytes], Tensor],
        *,
        key: bytes | None = None,
    ) -> Tensor:
        content_key = key if key is not None else jpeg_content_key(jpeg_bytes)
        return self._decoded.get_or_compute(content_key, lambda: decode_fn(jpeg_bytes))

    def get_native(
        self,
        jpeg_key: bytes,
        spec_key: Any,
        compute_fn: Callable[[], Tensor],
    ) -> Tensor:
        return self._native.get_or_compute((jpeg_key, spec_key), compute_fn)

    def clear(self) -> None:
        self._decoded.clear()
        self._native.clear()

    def stats(self) -> dict[str, CacheStats]:
        return {
            "decoded": self._decoded.stats(),
            "native": self._native.stats(),
        }


class VisionEmbedCache:
    """LRU cache for per-image backbone visual embeddings (and optional grid metadata)."""

    def __init__(self, maxsize: int = 16) -> None:
        self._lru: _BoundedLRU[tuple[Any, ...], Any] = _BoundedLRU(maxsize)

    @staticmethod
    def _make_key(frame_key: Any, image: Tensor) -> tuple[Any, ...]:
        return (
            frame_key,
            tuple(image.shape),
            str(image.dtype),
            str(image.device),
        )

    def get(self, frame_key: Any, image: Tensor) -> Any:
        return self._lru.get(self._make_key(frame_key, image))

    def put(self, frame_key: Any, image: Tensor, value: Any) -> Any:
        if isinstance(value, Tensor):
            stored: Any = value.detach()
        elif isinstance(value, tuple):
            stored = tuple(v.detach() if isinstance(v, Tensor) else v for v in value)
        else:
            stored = value
        self._lru.put(self._make_key(frame_key, image), stored)
        return stored

    def clear(self) -> None:
        self._lru.clear()

    def stats(self) -> CacheStats:
        return self._lru.stats()


class PromptTokenCache:
    """LRU cache for prompt tokenization and template formatting outputs."""

    def __init__(self, maxsize: int = 128) -> None:
        self._lru: _BoundedLRU[tuple[Any, ...], Any] = _BoundedLRU(maxsize)

    def get_or_compute(self, key: tuple[Any, ...], fn: Callable[[], Any]) -> Any:
        return self._lru.get_or_compute(key, fn)

    def clear(self) -> None:
        self._lru.clear()

    def stats(self) -> CacheStats:
        return self._lru.stats()
