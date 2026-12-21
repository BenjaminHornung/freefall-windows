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
import struct
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..config import split_spec

TTS_SAMPLE_RATE_HZ = 24_000
_SAMPLE_WIDTH_BYTES = 2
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


def _resample_pcm16_mono(samples: Sequence[int], src_rate: int) -> list[int]:
    """Linearly resample mono PCM16 samples to `TTS_SAMPLE_RATE_HZ`."""
    if src_rate <= 0:
        raise ValueError("sample rate must be positive")
    if not samples:
        return []
    if src_rate == TTS_SAMPLE_RATE_HZ:
        return [int(sample) for sample in samples]

    count = len(samples)
    out_count = int(count * TTS_SAMPLE_RATE_HZ / src_rate)
    out = [0] * out_count
    step = src_rate / TTS_SAMPLE_RATE_HZ
    last = count - 1
    for i in range(out_count):
        pos = i * step
        j = int(pos)
        if j >= last:
            out[i] = int(samples[last])
            continue
        frac = pos - j
        a = int(samples[j])
        b = int(samples[j + 1])
        value = int(round(a + (b - a) * frac))
        if value > 32767:
            value = 32767
        elif value < -32768:
            value = -32768
        out[i] = value
    return out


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

    Stereo/multichannel audio is averaged to mono, then linearly resampled to
    24,000 Hz with only Python's standard library.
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
    linearly resampled to 24 kHz.
    """
    if src_rate <= 0:
        raise ValueError("sample rate must be positive")
    values = _flatten_float_samples(samples)
    if not values:
        return b""
    pcm16 = [
        max(-32768, min(32767, int(round(max(-1.0, min(1.0, value)) * 32767.0))))
        for value in values
    ]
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
