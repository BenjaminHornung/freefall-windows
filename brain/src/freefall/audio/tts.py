"""Provider-agnostic, pluggable text-to-speech (TTS) interface.

Every adapter produces mono signed 16-bit little-endian PCM at
`TTS_SAMPLE_RATE_HZ` (24 kHz), matching Freefall's audio pipeline. Audio helpers
are pure Python stdlib (wave/struct/array; no audioop, numpy or scipy needed).

Supported specs:

  "" | off | none | disabled        disabled (``make_tts`` returns None)
  local:fake                        deterministic offline test double
  local:supertonic[:<voice>]        Supertonic ONNX runtime on CPU
  local:pocket[:<voice>]            Kyutai Pocket TTS on CPU (voice cloning)
  local:kittentts[:<model-or-voice>] KittenTTS 2 small ONNX voices
  local:kokoro[:<voice>]            Kokoro ONNX voices
  local:piper[:<model-or-voice>]    Piper ONNX (Python package or CLI)
  local:http:<base_url>             OpenAI-compatible /v1/audio/speech server
  http://... | https://...          shorthand for local:http:<url>
  local:cmd:<template>              external CLI command (shell=False)
  local:windows[:<voice>]           built-in Windows SAPI fallback

Third-party packages can plug in any backend with
``register_tts_adapter(name, factory)``; factories receive the optional
argument after ``name:`` plus the active ``Config`` (or None).
"""
from __future__ import annotations

import array
import io
import math
import operator
import struct
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..config import split_spec

TTS_SAMPLE_RATE_HZ = 24_000
_SAMPLE_WIDTH_BYTES = 2
# More zero crossings filter more sharply but cost time per output sample; the
# rolloff leaves the filter room to fade out below the Nyquist frequency.
_RESAMPLE_ZERO_CROSSINGS = 8
_RESAMPLE_ROLLOFF = 0.9
_DISABLED_SPECS = frozenset({"off", "none", "disabled"})


@dataclass(frozen=True)
class TTSResult:
    """Synthesized mono PCM16LE audio at 24 kHz."""

    pcm24k: bytes
    sample_rate: int = TTS_SAMPLE_RATE_HZ
    duration_ms: float = 0.0
    backend: str = ""
    voice: str = ""
    latency_ms: float = 0.0


@runtime_checkable
class TTSAdapter(Protocol):
    backend: str

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> TTSResult: ...


class TTSUnavailable(RuntimeError):
    """The optional local TTS runtime, model, or HTTP server is unavailable."""


def _windowed_sinc_weights(fraction: float, cutoff: float, half_width: float) -> list[float]:
    """Return low-pass weights for an output sample `fraction` past an input sample.

    `cutoff` is relative to the input's Nyquist frequency. The weights sum to 1,
    so the filter keeps the signal level exactly.
    """
    reach = math.ceil(half_width)
    weights: list[float] = []
    for offset in range(1 - reach, reach + 1):
        distance = offset - fraction
        if abs(distance) >= half_width:
            weights.append(0.0)
            continue
        angle = math.pi * cutoff * distance
        sinc = math.sin(angle) / angle if angle else 1.0
        hann = 0.5 + 0.5 * math.cos(math.pi * distance / half_width)
        weights.append(sinc * hann)
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def _resample_pcm16_mono(samples: Sequence[int], src_rate: int) -> list[int]:
    """Resample mono PCM16 samples to `TTS_SAMPLE_RATE_HZ` with a low-pass filter.

    A Hann-windowed sinc interpolates between input samples and removes what
    24 kHz audio cannot carry, so 44.1/48 kHz voices do not alias and 22.05 kHz
    voices keep their treble.
    """
    if src_rate <= 0:
        raise ValueError("sample rate must be positive")
    if not samples:
        return []
    if src_rate == TTS_SAMPLE_RATE_HZ:
        return [int(sample) for sample in samples]

    out_count = len(samples) * TTS_SAMPLE_RATE_HZ // src_rate
    if out_count == 0:
        return []
    cutoff = _RESAMPLE_ROLLOFF * min(1.0, TTS_SAMPLE_RATE_HZ / src_rate)
    half_width = _RESAMPLE_ZERO_CROSSINGS / cutoff
    reach = math.ceil(half_width)
    # Repeating the edge samples keeps the first and last output at full level.
    padded = [float(samples[0])] * reach
    padded.extend(map(float, samples))
    padded.extend([float(samples[-1])] * reach)

    # Output i lies at input position i * src_rate / 24000. Reduced to
    # i * input_step / phases, only `phases` different fractions ever occur.
    divisor = math.gcd(src_rate, TTS_SAMPLE_RATE_HZ)
    phases = TTS_SAMPLE_RATE_HZ // divisor
    input_step = src_rate // divisor
    weights_by_phase: dict[int, list[float]] = {}
    out: list[int] = []
    for i in range(out_count):
        position, phase = divmod(i * input_step, phases)
        weights = weights_by_phase.get(phase)
        if weights is None:
            weights = _windowed_sinc_weights(phase / phases, cutoff, half_width)
            weights_by_phase[phase] = weights
        window = padded[position + 1 : position + 1 + 2 * reach]
        value = round(sum(map(operator.mul, weights, window)))
        out.append(max(-32768, min(32767, value)))
    return out


def _import_numpy() -> Any | None:
    try:
        import numpy as np
    except ImportError:
        return None
    return np


_RESAMPLE_FILTER_CACHE: dict[tuple[int, int], tuple[int, int, int, Any]] = {}


def _polyphase_filter_bank(src_rate: int, dst_rate: int, np: Any) -> tuple[int, int, int, Any]:
    key = (src_rate, dst_rate)
    cached = _RESAMPLE_FILTER_CACHE.get(key)
    if cached is not None:
        return cached

    cutoff = _RESAMPLE_ROLLOFF * min(1.0, dst_rate / src_rate)
    half_width = _RESAMPLE_ZERO_CROSSINGS / cutoff
    reach = math.ceil(half_width)
    window_len = 2 * reach

    divisor = math.gcd(src_rate, dst_rate)
    phases = dst_rate // divisor
    input_step = src_rate // divisor

    starts = np.arange(phases, dtype=np.int64)
    phase_frac = (((starts * input_step) % phases) / phases)[:, None]
    offsets = np.arange(1 - reach, reach + 1, dtype=np.float64)[None, :]
    distance = offsets - phase_frac
    mask = np.abs(distance) < half_width
    angle = math.pi * cutoff * distance
    safe_angle = np.where(angle == 0.0, 1.0, angle)
    sinc = np.where(angle == 0.0, 1.0, np.sin(angle) / safe_angle)
    hann = 0.5 + 0.5 * np.cos(math.pi * distance / half_width)
    weights = np.where(mask, sinc * hann, 0.0)
    weights /= np.sum(weights, axis=1, keepdims=True)
    result = (reach, phases, input_step, np.ascontiguousarray(weights, dtype=np.float64))
    _RESAMPLE_FILTER_CACHE[key] = result
    return result


def _resample_pcm16_mono_numpy(samples: Any, src_rate: int, np: Any) -> Any:
    """Vectorized Hann-windowed sinc resampler returning int16 numpy samples."""
    if src_rate <= 0:
        raise ValueError("sample rate must be positive")
    arr = np.asarray(samples, dtype=np.float64).ravel()
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int16)
    if src_rate == TTS_SAMPLE_RATE_HZ:
        return np.clip(np.rint(arr), -32768, 32767).astype(np.int16)

    out_count = n * TTS_SAMPLE_RATE_HZ // src_rate
    if out_count == 0:
        return np.empty(0, dtype=np.int16)
    reach, phases, input_step, phase_weights = _polyphase_filter_bank(
        src_rate, TTS_SAMPLE_RATE_HZ, np
    )
    window_len = 2 * reach

    padded = np.pad(arr, (reach, reach), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_len)

    out = np.empty(out_count, dtype=np.float64)
    for start in range(min(phases, out_count)):
        base = (start * input_step) // phases + 1
        count = (out_count - 1 - start) // phases + 1
        out[start::phases] = windows[base::input_step][:count] @ phase_weights[start]

    return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


def _pack_pcm16_mono(samples: Sequence[int]) -> bytes:
    pcm = array.array("h", samples)
    if sys.byteorder != "little":  # pragma: no cover - Windows/macOS are little-endian
        pcm.byteswap()
    return pcm.tobytes()


def _decode_pcm16_mono(raw: bytes, channels: int) -> list[int]:
    """Decode 16-bit PCM frames and downmix all channels to mono."""
    frame_size = channels * _SAMPLE_WIDTH_BYTES
    if frame_size <= 0 or not raw:
        return []
    usable = len(raw) // frame_size * frame_size
    if usable == 0:
        return []
    samples = [value for (value,) in struct.iter_unpack("<h", raw[:usable])]
    if channels == 1:
        return samples

    mono: list[int] = []
    if channels == 2:
        for i in range(0, len(samples), 2):
            mono.append((samples[i] + samples[i + 1]) // 2)
        return mono
    for i in range(0, len(samples), channels):
        total = 0
        for channel in range(channels):
            total += samples[i + channel]
        mono.append(total // channels)
    return mono


def wav_bytes_to_pcm24k(wav_data: bytes) -> bytes:
    """Decode a 16-bit PCM WAV (mono/stereo, any rate) to 24 kHz mono PCM16LE.

    Stereo/multichannel audio is averaged to mono, then low-pass filtered and
    resampled to 24,000 Hz with only Python's standard library.
    """
    if not wav_data:
        raise ValueError("empty WAV audio")
    try:
        with wave.open(io.BytesIO(bytes(wav_data)), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            src_rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV audio: {exc}") from exc
    if sample_width != _SAMPLE_WIDTH_BYTES:
        raise ValueError(
            f"only 16-bit PCM WAV is supported (got {sample_width * 8}-bit)"
        )
    if channels < 1:
        raise ValueError("WAV must have at least one channel")
    if src_rate <= 0:
        raise ValueError("WAV sample rate must be positive")
    mono = _decode_pcm16_mono(raw, channels)
    if not mono:
        return b""
    np = _import_numpy()
    if np is not None:
        arr = np.asarray(mono, dtype=np.int16)
        return _resample_pcm16_mono_numpy(arr, src_rate, np).astype("<i2", copy=False).tobytes()
    return _pack_pcm16_mono(_resample_pcm16_mono(mono, src_rate))


def _flatten_float_samples(samples: Any) -> list[float]:
    if hasattr(samples, "tolist"):
        samples = samples.tolist()
    flat: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            flat.append(float(item))

    visit(samples)
    return flat


def float32_to_pcm24k(samples: Sequence[float], src_rate: int) -> bytes:
    """Convert a mono float waveform in [-1.0, 1.0] to 24 kHz mono PCM16LE.

    Accepts Python sequences, `array('f')`, and array-like objects such as
    numpy arrays or torch tensors (via `tolist()`). Samples are clamped and
    resampled to 24 kHz.
    """
    if src_rate <= 0:
        raise ValueError("sample rate must be positive")
    array_source: Any = samples
    if hasattr(array_source, "__array__"):
        np = _import_numpy()
        if np is not None:
            if hasattr(array_source, "detach"):
                try:
                    array_source = array_source.detach()
                except Exception:
                    pass
            if hasattr(array_source, "cpu"):
                try:
                    array_source = array_source.cpu()
                except Exception:
                    pass
            try:
                arr = np.asarray(array_source, dtype=np.float64).ravel()
            except (TypeError, RuntimeError):
                arr = None
            if arr is not None:
                if arr.size == 0:
                    return b""
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
                pcm16_arr = np.clip(
                    np.rint(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767
                ).astype(np.int16)
                return (
                    _resample_pcm16_mono_numpy(pcm16_arr, src_rate, np)
                    .astype("<i2", copy=False)
                    .tobytes()
                )
    values = _flatten_float_samples(array_source)
    if not values:
        return b""
    pcm16 = [
        0
        if math.isnan(value)
        else max(-32768, min(32767, int(round(max(-1.0, min(1.0, value)) * 32767.0))))
        for value in values
    ]
    np = _import_numpy()
    if np is not None:
        pcm16_arr = np.asarray(pcm16, dtype=np.int16)
        return (
            _resample_pcm16_mono_numpy(pcm16_arr, src_rate, np)
            .astype("<i2", copy=False)
            .tobytes()
        )
    return _pack_pcm16_mono(_resample_pcm16_mono(pcm16, src_rate))


_TTS_REGISTRY: dict[str, Callable[[str, Any], TTSAdapter]] = {}


def register_tts_adapter(
    name: str,
    factory: Callable[[str, Any], TTSAdapter],
) -> None:
    """Register a custom TTS backend name (case-insensitive)."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("TTS adapter name must not be empty")
    if not callable(factory):
        raise TypeError("TTS adapter factory must be callable")
    _TTS_REGISTRY[key] = factory


def list_tts_backends() -> list[str]:
    """Return available TTS backend identifiers and registered plugin names."""
    from .tts_local import LOCAL_TTS_BACKENDS

    names: set[str] = set()
    for name in LOCAL_TTS_BACKENDS:
        names.add(name)
        names.add(f"local:{name}")
    names.update(_TTS_REGISTRY)
    return sorted(names)


def make_tts(spec: str | None, cfg: Any = None) -> TTSAdapter | None:
    """Create a TTS adapter from a spec, or None when TTS is disabled."""
    if spec is None:
        return None
    raw = str(spec).strip()
    if not raw or raw.lower() in _DISABLED_SPECS:
        return None

    from .tts_local import LOCAL_TTS_BACKENDS, make_local_tts

    lowered = raw.lower()
    if lowered.startswith(("http://", "https://")):
        return make_local_tts(f"local:http:{raw}", cfg)
    if lowered in _TTS_REGISTRY:
        return _TTS_REGISTRY[lowered]("", cfg)

    vendor, rest = split_spec(raw)
    if vendor in _TTS_REGISTRY:
        return _TTS_REGISTRY[vendor](rest, cfg)
    if vendor == "local":
        return make_local_tts(raw, cfg)
    if lowered in LOCAL_TTS_BACKENDS:
        return make_local_tts(f"local:{raw}", cfg)

    supported = ", ".join(f"local:{name}" for name in LOCAL_TTS_BACKENDS)
    raise ValueError(
        f"unknown TTS spec {spec!r}; use 'off', a registered adapter, or {supported}"
    )


__all__ = [
    "TTSAdapter",
    "TTSResult",
    "TTSUnavailable",
    "TTS_SAMPLE_RATE_HZ",
    "float32_to_pcm24k",
    "list_tts_backends",
    "make_tts",
    "register_tts_adapter",
    "wav_bytes_to_pcm24k",
]
