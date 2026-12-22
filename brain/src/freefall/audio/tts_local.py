"""Local, CPU-friendly TTS backends plugged into `freefall.audio.tts`.

Every adapter runs blocking synthesis in a worker thread (asyncio.to_thread)
or asynchronously (HTTP), cleans/caps text, and returns 24 kHz mono PCM16LE via
the shared facade. Optional engines are imported lazily so Freefall keeps zero
mandatory TTS dependencies; missing runtimes raise TTSUnavailable with a clear
install hint.
"""
from __future__ import annotations

import array
import asyncio
import io
import math
import numbers
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from ..config import split_spec
from ..point.dexter import is_loopback
from .tts import (
    TTS_SAMPLE_RATE_HZ,
    TTSResult,
    TTSUnavailable,
    float32_to_pcm24k,
    wav_bytes_to_pcm24k,
)

MAX_TTS_TEXT_CHARS = 400
DEFAULT_TTS_TIMEOUT_S = 60.0

LOCAL_TTS_BACKENDS: tuple[str, ...] = (
    "fake",
    "supertonic",
    "pocket",
    "kittentts",
    "kokoro",
    "piper",
    "http",
    "cmd",
    "windows",
)


def normalize_tts_language(language: str | None) -> str | None:
    """Normalize common language names/culture codes to short ISO codes."""
    if language is None:
        return None
    value = str(language).strip().lower()
    if not value:
        return None
    return {
        "de": "de",
        "de-de": "de",
        "de_de": "de",
        "deutsch": "de",
        "german": "de",
        "en": "en",
        "en-us": "en",
        "en_us": "en",
        "en-gb": "en",
        "en_gb": "en",
        "englisch": "en",
        "english": "en",
    }.get(value, value)


def clean_tts_text(text: str, *, max_chars: int = MAX_TTS_TEXT_CHARS) -> str:
    """Strip control characters/markdown backticks and cap spoken text length."""
    chars: list[str] = []
    for ch in str(text or ""):
        if ch in "\r\n\t":
            chars.append(" ")
        elif ch == "`":
            continue
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            continue
        else:
            chars.append(ch)
    cleaned = re.sub(r"\s+", " ", "".join(chars)).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|file://)[^)]+\)")
_URL_RE = re.compile(r"https?://([^\s)\]>]+)")
_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\[^\s,;()\[\]\"']+")
_CELL_RANGE_RE = re.compile(
    r"(?:[\(\[])?\s*(?:[A-Za-z0-9_.-]+!)?[A-Z]{1,3}\d+:[A-Z]{1,3}\d+\s*(?:[\)\]])?"
)
_ARROW_RE = re.compile(r"\s*(?:->|=>|<-|<=|[→⇒←])\s*")
_SEP_RE = re.compile(r"\s*[—–|·•▪▸]+\s*")
_UNDERSCORE_WORD_RE = re.compile(r"(?<=\w)_(?=\w)")


def has_speakable_tts_content(text: str) -> bool:
    """Return True when `text` contains at least one spoken letter or digit."""
    return any(ch.isalnum() for ch in str(text or ""))


def sanitize_spoken_tts_text(
    text: str, *, max_chars: int = MAX_TTS_TEXT_CHARS
) -> str:
    """Normalize text for neural/espeak-ng TTS so symbols/paths never produce spoken artifacts.

    KittenTTS 2 applies no text normalization for non-English languages (such as German),
    so raw emojis (`✅` -> "weißes Häkchen"), Windows paths (`\\` -> "Backslash"),
    cell ranges (`(A1:C11)`), markdown, URLs, and punctuation-only strings (`...` -> "Danke.")
    turn into audible artifacts unless cleaned before synthesis.
    """
    raw = clean_tts_text(text, max_chars=max(max_chars * 2, MAX_TTS_TEXT_CHARS))
    if not raw:
        return ""
    s = _MD_LINK_RE.sub(r"\1", raw)

    def _url_to_host(match: re.Match[str]) -> str:
        raw_url = match.group(0).rstrip(".,;:!?")
        tail = match.group(0)[len(raw_url) :]
        host = urlparse(raw_url).netloc or ""
        host = host.split("@")[-1].split(":")[0]
        if host.startswith("www."):
            host = host[4:]
        return f"{host}{tail}" if host else tail

    s = _URL_RE.sub(_url_to_host, s)

    def _win_path_to_leaf(match: re.Match[str]) -> str:
        raw_path = match.group(0)
        stripped = raw_path.rstrip(".,;:!?")
        tail = raw_path[len(stripped) :]
        parts = [p for p in stripped.split("\\") if p]
        leaf = parts[-1] if parts else ""
        return f"{leaf}{tail}"

    s = _WIN_PATH_RE.sub(_win_path_to_leaf, s)
    s = _CELL_RANGE_RE.sub(" ", s)
    s = re.sub(r"(^|\s)#{1,6}\s+", r"\1", s)
    s = re.sub(r"\*\*|__|~~", "", s)
    s = _ARROW_RE.sub(", ", s)
    s = _SEP_RE.sub(", ", s)
    s = re.sub(r"\.{2,}|…", ".", s)
    s = _UNDERSCORE_WORD_RE.sub(" ", s)
    s = s.replace("\\", " ").replace("[", " ").replace("]", " ")

    filtered: list[str] = []
    for ch in s:
        if ch in ("\ufe0e", "\ufe0f", "\u200d"):
            continue
        cat = unicodedata.category(ch)
        if cat in ("So", "Sk", "Cf"):
            filtered.append(" ")
        else:
            filtered.append(ch)
    s = "".join(filtered)
    s = re.sub(r"\(\s*\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r"([:;!?])\s*,", r"\1", s)
    s = re.sub(r",\s*\.", ".", s)
    s = s.strip(" ,;:-")
    if not has_speakable_tts_content(s):
        return ""
    if len(s) > max_chars:
        s = s[:max_chars].rstrip()
    return s


def trim_tts_silence_pcm24k(
    pcm: bytes,
    *,
    threshold: int = 120,
    pad_ms: int = 50,
    min_trim_ms: int = 120,
) -> bytes:
    """Trim excess leading/trailing dead silence (> `min_trim_ms`) from 24 kHz PCM16LE.

    Leaves short clips untouched and keeps a `pad_ms` margin with a 5 ms fade
    so speech starts crisply without clipping plosives.
    """
    usable = len(pcm) // 2 * 2
    if usable == 0:
        return b""
    samples = array.array("h")
    samples.frombytes(pcm[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    min_trim_samples = (TTS_SAMPLE_RATE_HZ * min_trim_ms) // 1000
    if n <= min_trim_samples * 2:
        return bytes(pcm[:usable])

    first = -1
    for i, val in enumerate(samples):
        if abs(val) > threshold:
            first = i
            break
    if first < 0:
        return bytes(pcm[:usable])
    last = n - 1
    for i in range(n - 1, first - 1, -1):
        if abs(samples[i]) > threshold:
            last = i
            break

    pad_samples = (TTS_SAMPLE_RATE_HZ * pad_ms) // 1000
    start = max(0, first - pad_samples) if first > min_trim_samples else 0
    end = min(n, last + 1 + pad_samples) if (n - 1 - last) > min_trim_samples else n
    if start == 0 and end == n:
        return bytes(pcm[:usable])
    trimmed = samples[start:end]
    fade = min(120, len(trimmed) // 8)
    for i in range(fade):
        trimmed[i] = int(trimmed[i] * i / fade)
        trimmed[-1 - i] = int(trimmed[-1 - i] * i / fade)
    if sys.byteorder != "little":
        trimmed.byteswap()
    return trimmed.tobytes()


def _pcm24k_duration_ms(pcm: bytes) -> float:
    return (len(pcm) / 2.0 / TTS_SAMPLE_RATE_HZ) * 1000.0


def _raw_pcm16_to_pcm24k(pcm: bytes, sample_rate: int) -> bytes:
    usable = len(pcm) // 2 * 2
    if usable == 0:
        return b""
    data = bytes(pcm[:usable])
    if sample_rate == TTS_SAMPLE_RATE_HZ:
        return data
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)
    return wav_bytes_to_pcm24k(buf.getvalue())


def _parse_sample_rate(candidate: Any) -> int | None:
    if not isinstance(candidate, numbers.Real) or isinstance(candidate, bool):
        return None
    if not math.isfinite(candidate):
        return None
    if 4_000 <= candidate <= 192_000:
        return int(candidate)
    return None


def _audio_to_pcm24k(audio: Any, sample_rate: int = TTS_SAMPLE_RATE_HZ) -> bytes:
    """Normalize WAV bytes, raw PCM16 bytes, or float waveforms to 24k PCM16."""
    if audio is None:
        raise TTSUnavailable("TTS backend returned no audio")
    if isinstance(audio, (bytes, bytearray, memoryview)):
        data = bytes(audio)
        if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return wav_bytes_to_pcm24k(data)
        return _raw_pcm16_to_pcm24k(data, int(sample_rate))
    if isinstance(audio, dict):
        nested = None
        for key in ("audio", "wav", "samples"):
            candidate = audio.get(key)
            if candidate is not None:
                nested = candidate
                break
        rate = int(sample_rate)
        for key in ("sample_rate", "sampling_rate", "sr"):
            parsed = _parse_sample_rate(audio.get(key))
            if parsed is not None:
                rate = parsed
                break
        return _audio_to_pcm24k(nested, rate)
    if hasattr(audio, "detach"):
        try:
            audio = audio.detach()
        except Exception:
            pass
    if hasattr(audio, "cpu"):
        try:
            audio = audio.cpu()
        except Exception:
            pass
    if hasattr(audio, "numpy"):
        try:
            audio = audio.numpy()
        except Exception:
            pass
    if not hasattr(audio, "__array__") and hasattr(audio, "tolist"):
        audio = audio.tolist()
    return float32_to_pcm24k(audio, int(sample_rate))


def _extract_audio_rate(result: Any, default_rate: int) -> tuple[Any, int]:
    if isinstance(result, tuple) and len(result) == 2:
        audio, maybe_rate = result
        parsed = _parse_sample_rate(maybe_rate)
        if parsed is not None:
            return audio, parsed
        return audio, default_rate
    return result, default_rate


def _cfg_value(cfg: Any, name: str) -> str:
    if cfg is None:
        return ""
    if isinstance(cfg, dict):
        value = cfg.get(name, "")
    else:
        value = getattr(cfg, name, "")
    return str(value or "").strip()


class _LocalTTSBase:
    """Shared async wrapper: clean text, offload blocking work, build result."""

    backend: str = "local"
    default_voice: str = ""
    default_sample_rate: int = TTS_SAMPLE_RATE_HZ
    # False for backends that run a server or command and have no model to load here.
    loads_engine: bool = True

    def __init__(
        self,
        *,
        language: str | None = None,
        voice: str = "",
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        self.language = normalize_tts_language(language) or "de"
        self.voice = (voice or "").strip()
        self._loader = loader
        self._synth = synth
        self._engine: Any = None
        self._loaded = False
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self.last_text = ""

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> TTSResult:
        cleaned = clean_tts_text(text)
        if not cleaned:
            raise ValueError("TTS text is empty")
        chosen_language = normalize_tts_language(language) or self.language
        chosen_voice = (voice if voice is not None else self.voice).strip()
        self.last_text = cleaned
        started = time.perf_counter()
        pcm = await self._synthesize_async(cleaned, chosen_language, chosen_voice)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if not pcm:
            raise TTSUnavailable(f"{self.backend} produced empty audio")
        return TTSResult(
            pcm24k=pcm,
            sample_rate=TTS_SAMPLE_RATE_HZ,
            duration_ms=_pcm24k_duration_ms(pcm),
            backend=self.backend,
            voice=chosen_voice or self.default_voice,
            latency_ms=latency_ms,
        )

    async def _synthesize_async(self, text: str, language: str, voice: str) -> bytes:
        """Synthesize in a worker thread, one phrase at a time.

        Cancelling does not stop a thread that already runs. The next phrase waits
        for it, because the engines are not safe for parallel use, and a cancelled
        phrase that is still waiting is skipped.
        """
        cancelled = threading.Event()

        def synthesize_in_turn() -> bytes:
            with self._synth_lock:
                if cancelled.is_set():
                    return b""
                return self._synthesize_sync(text, language, voice)

        try:
            return await asyncio.to_thread(synthesize_in_turn)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def _synthesize_sync(self, text: str, language: str, voice: str) -> bytes:
        if self._synth is not None:
            result = self._synth(text, language, voice)
            return _audio_to_pcm24k(result, self.default_sample_rate)
        engine = self._ensure_loaded()
        return self._synthesize_engine(engine, text, language, voice)

    def _load_backend(self) -> Any:
        raise NotImplementedError

    def _ensure_loaded(self) -> Any:
        if self._loaded:
            return self._engine
        with self._load_lock:
            if not self._loaded:
                self._engine = (
                    self._loader() if self._loader is not None else self._load_backend()
                )
                self._loaded = True
        return self._engine

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        raise NotImplementedError

    async def warm(self) -> None:
        """Load the engine, or run a short synthesis where a server or command holds it."""
        if self._synth is not None:
            return
        if self.loads_engine:
            await asyncio.to_thread(self._ensure_loaded)
        else:
            await self.synthesize(".")

    async def close(self) -> None:
        self._engine = None
        self._loaded = False


class LocalFakeTTS(_LocalTTSBase):
    """Deterministic 24 kHz PCM16 test double; duration grows with text length."""

    backend = "local:fake"
    default_voice = "fake"
    loads_engine = False
    MS_PER_CHAR = 10.0

    def __init__(
        self,
        *,
        language: str | None = None,
        voice: str = "",
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        super().__init__(language=language, voice=voice, loader=loader, synth=synth)

    def _synthesize_sync(self, text: str, language: str, voice: str) -> bytes:
        frames = max(1, int(round(len(text) * self.MS_PER_CHAR * TTS_SAMPLE_RATE_HZ / 1000.0)))
        samples = array.array(
            "h", (4800 if (i // 24) % 2 == 0 else -4800 for i in range(frames))
        )
        if sys.byteorder != "little":  # pragma: no cover
            samples.byteswap()
        return samples.tobytes()


class SupertonicTTS(_LocalTTSBase):
    """Lazy Supertonic ONNX adapter (natural multilingual German on CPU)."""

    backend = "local:supertonic"
    default_voice = "M1"
    default_sample_rate = 44_100

    def __init__(
        self,
        voice: str = "",
        *,
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        super().__init__(language=language, voice=voice, loader=loader, synth=synth)

    def _load_backend(self) -> Any:
        try:
            import supertonic
        except ImportError as exc:
            raise TTSUnavailable(
                "local:supertonic requires the optional 'supertonic' package "
                "(ONNX runtime on CPU, natural German plus ~30 languages). "
                "Install it with: pip install supertonic"
            ) from exc
        factory = getattr(supertonic, "TTS", None) or getattr(
            supertonic, "Supertonic", None
        )
        if factory is None and callable(supertonic):
            factory = supertonic
        if factory is None:
            raise TTSUnavailable(
                "The installed 'supertonic' package does not expose a TTS runtime. "
                "Update it with: pip install --upgrade supertonic"
            )
        try:
            try:
                return factory()
            except TypeError:
                return factory(auto_download=True)
        except Exception as exc:
            raise TTSUnavailable(
                f"Could not initialize local supertonic TTS: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        chosen_voice = voice or self.default_voice
        style_obj: Any = chosen_voice
        getter = getattr(engine, "get_voice_style", None)
        if callable(getter):
            try:
                try:
                    style_obj = getter(voice_name=chosen_voice)
                except TypeError:
                    style_obj = getter(chosen_voice)
            except Exception as exc:
                raise TTSUnavailable(
                    f"local:supertonic could not load voice {chosen_voice!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        synth = getattr(engine, "synthesize", None)
        if synth is None and callable(engine):
            synth = engine
        if not callable(synth):
            raise TTSUnavailable(
                "The supertonic runtime does not expose a synthesize() method."
            )
        try:
            try:
                result = synth(text, style_obj, lang=language)
            except TypeError:
                try:
                    result = synth(text, style_obj)
                except TypeError:
                    result = synth(text, voice=chosen_voice, lang=language)
        except TTSUnavailable:
            raise
        except Exception as exc:
            raise TTSUnavailable(
                f"local:supertonic synthesis failed: {type(exc).__name__}: {exc}"
            ) from exc

        rate = int(getattr(engine, "sample_rate", 0) or 0)
        if isinstance(result, tuple) and len(result) == 2:
            audio, second = result
            if (
                not isinstance(audio, (bytes, bytearray, memoryview))
                and isinstance(second, (int, float))
                and second > 0
            ):
                try:
                    inferred = len(audio) / float(second)
                    if rate <= 0 and 4_000 <= inferred <= 192_000:
                        rate = int(round(inferred))
                except Exception:
                    pass
        else:
            audio = result
        if rate <= 0:
            rate = self.default_sample_rate
        return _audio_to_pcm24k(audio, rate)


class PocketTTS(_LocalTTSBase):
    """Lazy Kyutai Pocket TTS adapter (CPU, German, voice cloning)."""

    backend = "local:pocket"

    def __init__(
        self,
        voice: str = "",
        *,
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        super().__init__(language=language, voice=voice, loader=loader, synth=synth)

    def _load_backend(self) -> Any:
        try:
            import pocket_tts
        except ImportError as exc:
            raise TTSUnavailable(
                "local:pocket requires the optional 'pocket-tts' package "
                "(Kyutai Pocket TTS v2: natural German and voice cloning on CPU). "
                "Install it with: pip install pocket-tts"
            ) from exc
        model_cls = getattr(pocket_tts, "TTSModel", None)
        if model_cls is not None and hasattr(model_cls, "load_model"):
            try:
                return model_cls.load_model()
            except Exception as exc:
                raise TTSUnavailable(
                    f"Could not load the Pocket TTS model: {type(exc).__name__}: {exc}"
                ) from exc
        loader = getattr(pocket_tts, "load_model", None)
        if callable(loader):
            try:
                return loader()
            except Exception as exc:
                raise TTSUnavailable(
                    f"Could not load the Pocket TTS model: {type(exc).__name__}: {exc}"
                ) from exc
        factory = getattr(pocket_tts, "TTS", None)
        if callable(factory):
            try:
                return factory()
            except Exception as exc:
                raise TTSUnavailable(
                    f"Could not initialize Pocket TTS: {type(exc).__name__}: {exc}"
                ) from exc
        raise TTSUnavailable(
            "The installed 'pocket_tts' package does not expose TTSModel.load_model "
            "or load_model(); update it with: pip install --upgrade pocket-tts"
        )

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        voice_state: Any = None
        if voice:
            getter = getattr(engine, "get_state_for_audio_prompt", None) or getattr(
                engine, "get_voice_state", None
            )
            if callable(getter):
                try:
                    try:
                        voice_state = getter(voice)
                    except TypeError:
                        voice_state = getter(audio_prompt=voice)
                except Exception as exc:
                    raise TTSUnavailable(
                        f"local:pocket could not load voice {voice!r}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

        generate = getattr(engine, "generate_audio", None) or getattr(
            engine, "generate", None
        )
        if generate is None and callable(engine):
            generate = engine
        if not callable(generate):
            raise TTSUnavailable(
                "The pocket_tts runtime does not expose generate_audio()/generate()."
            )

        attempts: list[Callable[[], Any]] = []
        if voice_state is not None:
            attempts.append(lambda: generate(voice_state, text))
            attempts.append(lambda: generate(text, voice_state=voice_state))
            attempts.append(
                lambda: generate(text, voice_state=voice_state, language=language)
            )
        elif voice:
            attempts.append(lambda: generate(text, voice=voice, language=language))
            attempts.append(lambda: generate(text, voice=voice))
        else:
            attempts.append(lambda: generate(text))
            attempts.append(lambda: generate(text=text))

        last_type_error: TypeError | None = None
        result: Any = None
        for attempt in attempts:
            try:
                result = attempt()
                last_type_error = None
                break
            except TypeError as exc:
                last_type_error = exc
            except TTSUnavailable:
                raise
            except Exception as exc:
                raise TTSUnavailable(
                    f"local:pocket synthesis failed: {type(exc).__name__}: {exc}"
                ) from exc
        if last_type_error is not None:
            raise TTSUnavailable(
                f"local:pocket synthesis call did not match the installed package API: "
                f"{last_type_error}"
            )
        rate = int(getattr(engine, "sample_rate", TTS_SAMPLE_RATE_HZ) or TTS_SAMPLE_RATE_HZ)
        result, rate = _extract_audio_rate(result, rate)
        return _audio_to_pcm24k(result, rate)


def _looks_like_kitten_model(value: str) -> bool:
    low = value.lower()
    return (
        "/" in value
        or "\\" in value
        or low.endswith((".onnx", ".onnx.json", ".bin"))
        or low.startswith("kitten")
    )


_KITTENTTS_MODEL_ALIASES: dict[str, str] = {
    "pico": "KittenML/kitten-tts-2-pico",
    "nano": "KittenML/kitten-tts-2-nano",
    "mini": "KittenML/kitten-tts-2-mini",
}


class KittenTTS(_LocalTTSBase):
    """Lazy KittenTTS 2 adapter (`pip install kittenml`, native German + English)."""

    backend = "local:kittentts"
    default_voice = "Iris"
    default_sample_rate = TTS_SAMPLE_RATE_HZ

    def __init__(
        self,
        model_or_voice: str = "",
        *,
        voice: str = "",
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        arg = (model_or_voice or "").strip()
        model = os.environ.get("FREEFALL_KITTENTTS_MODEL", "").strip()
        chosen_voice = (voice or "").strip()
        if arg:
            tier, sep, rest = arg.partition("/")
            if sep and tier.lower() in _KITTENTTS_MODEL_ALIASES:
                model = _KITTENTTS_MODEL_ALIASES[tier.lower()]
                if rest.strip():
                    chosen_voice = rest.strip()
            elif arg.lower() in _KITTENTTS_MODEL_ALIASES:
                model = _KITTENTTS_MODEL_ALIASES[arg.lower()]
            elif _looks_like_kitten_model(arg):
                model = arg
            else:
                chosen_voice = arg
        if not model:
            model = _KITTENTTS_MODEL_ALIASES["mini"]
        super().__init__(language=language, voice=chosen_voice, loader=loader, synth=synth)
        self.model = model

    def _load_backend(self) -> Any:
        mod = None
        try:
            import kittenml as mod  # type: ignore[no-redef]
        except ImportError:
            try:
                import kittentts as mod  # type: ignore[no-redef]
            except ImportError as exc:
                raise TTSUnavailable(
                    "local:kittentts requires the optional 'kittenml' package "
                    "(KittenTTS 2 Pico/Nano/Mini ONNX voices, native German). "
                    "Install it with: pip install kittenml"
                ) from exc
        factory = getattr(mod, "KittenTTS", None) or getattr(mod, "TTS", None)
        if factory is None:
            raise TTSUnavailable(
                "The installed 'kittenml' package does not expose KittenTTS(). "
                "Update it with: pip install --upgrade kittenml"
            )
        try:
            try:
                return factory(self.model) if self.model else factory()
            except TypeError:
                if not self.model:
                    raise TTSUnavailable(
                        "local:kittentts needs a model id: pass "
                        "local:kittentts:mini/Iris or set FREEFALL_KITTENTTS_MODEL."
                    ) from None
                raise
        except TTSUnavailable:
            raise
        except Exception as exc:
            raise TTSUnavailable(
                f"Could not load kittentts model {self.model!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        spoken = sanitize_spoken_tts_text(text)
        if not spoken:
            raise ValueError("TTS text has no speakable content")
        generate = getattr(engine, "generate", None)
        if generate is None and callable(engine):
            generate = engine
        if not callable(generate):
            raise TTSUnavailable(
                "The kittentts runtime does not expose a generate() method."
            )
        try:
            kwargs: dict[str, Any] = {}
            if voice:
                kwargs["voice"] = voice
            if language:
                kwargs["language"] = language
            if kwargs:
                try:
                    result = generate(spoken, **kwargs)
                except TypeError:
                    if voice:
                        try:
                            result = generate(spoken, voice=voice)
                        except TypeError:
                            result = generate(spoken)
                    else:
                        result = generate(spoken)
            else:
                result = generate(spoken)
        except TTSUnavailable:
            raise
        except Exception as exc:
            raise TTSUnavailable(
                f"local:kittentts synthesis failed: {type(exc).__name__}: {exc}"
            ) from exc
        rate = int(
            getattr(engine, "sample_rate", self.default_sample_rate)
            or self.default_sample_rate
        )
        result, rate = _extract_audio_rate(result, rate)
        return trim_tts_silence_pcm24k(_audio_to_pcm24k(result, rate))


class KokoroTTS(_LocalTTSBase):
    """Lazy kokoro-onnx adapter; model/voices paths come from env or argv."""

    backend = "local:kokoro"
    default_voice = "af_heart"
    default_sample_rate = TTS_SAMPLE_RATE_HZ

    def __init__(
        self,
        voice: str = "",
        *,
        language: str | None = None,
        model_path: str = "",
        voices_path: str = "",
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        super().__init__(language=language, voice=voice, loader=loader, synth=synth)
        self.model_path = (
            model_path or os.environ.get("FREEFALL_KOKORO_MODEL", "")
        ).strip()
        self.voices_path = (
            voices_path or os.environ.get("FREEFALL_KOKORO_VOICES", "")
        ).strip()

    def _load_backend(self) -> Any:
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise TTSUnavailable(
                "local:kokoro requires the optional 'kokoro-onnx' package. "
                "Install it with: pip install kokoro-onnx, then download "
                "kokoro-v1.0.onnx + voices-v1.0.bin and set FREEFALL_KOKORO_MODEL "
                "and FREEFALL_KOKORO_VOICES to those files."
            ) from exc
        if not self.model_path or not self.voices_path:
            raise TTSUnavailable(
                "local:kokoro needs local model files: set FREEFALL_KOKORO_MODEL "
                "and FREEFALL_KOKORO_VOICES to downloaded Kokoro files."
            )
        if not Path(self.model_path).is_file() or not Path(self.voices_path).is_file():
            raise TTSUnavailable(
                f"local:kokoro model files were not found: "
                f"{self.model_path!r}, {self.voices_path!r}."
            )
        try:
            return Kokoro(self.model_path, self.voices_path)
        except Exception as exc:
            raise TTSUnavailable(
                f"Could not initialize kokoro-onnx: {type(exc).__name__}: {exc}"
            ) from exc

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        chosen_voice = voice or self.default_voice
        create = getattr(engine, "create", None)
        if not callable(create):
            raise TTSUnavailable("The kokoro_onnx runtime does not expose create().")
        try:
            try:
                result = create(text, voice=chosen_voice, speed=1.0, lang=language)
            except TypeError:
                result = create(text, voice=chosen_voice, lang=language)
        except TTSUnavailable:
            raise
        except Exception as exc:
            raise TTSUnavailable(
                f"local:kokoro synthesis failed: {type(exc).__name__}: {exc}"
            ) from exc
        audio, rate = _extract_audio_rate(result, self.default_sample_rate)
        return _audio_to_pcm24k(audio, rate)


def _find_piper_voice(name: str) -> str:
    candidates: list[Path] = [Path(name), Path(f"{name}.onnx")]
    for env_name in ("FREEFALL_PIPER_VOICE_DIR", "FREEFALL_PIPER_DIR"):
        value = os.environ.get(env_name, "").strip()
        if not value:
            continue
        base = Path(value)
        candidates.extend([base / name, base / f"{name}.onnx"])
        if base.is_dir():
            candidates.extend(sorted(base.glob(f"*{name}*.onnx")))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


def _resolve_piper_paths(arg: str) -> tuple[str, str]:
    env_model = os.environ.get("FREEFALL_PIPER_MODEL", "").strip()
    value = (arg or "").strip()
    model = env_model
    speaker = ""
    if value:
        if value.lower().endswith(".onnx") or Path(value).is_file():
            model = value
        elif not env_model:
            found = _find_piper_voice(value)
            if found:
                model = found
            else:
                speaker = value
        else:
            speaker = value
    return model, speaker


class PiperTTS(_LocalTTSBase):
    """Optional Piper ONNX adapter (piper CLI or Python piper package)."""

    backend = "local:piper"
    default_sample_rate = 22_050

    def __init__(
        self,
        model_or_voice: str = "",
        *,
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
        synth: Callable[[str, str, str], Any] | None = None,
        timeout_s: float = DEFAULT_TTS_TIMEOUT_S,
    ) -> None:
        super().__init__(language=language, loader=loader, synth=synth)
        self.model_path, self.speaker = _resolve_piper_paths(model_or_voice)
        self.timeout_s = float(timeout_s)

    def _load_backend(self) -> Any:
        exe = shutil.which("piper")
        py_module: Any = None
        if exe is None:
            try:
                import piper as py_module
            except ImportError:
                try:
                    import piper_tts as py_module
                except ImportError:
                    py_module = None
        if exe is None and py_module is None:
            raise TTSUnavailable(
                "local:piper requires Piper (CLI or Python package). Install it "
                "with: pip install piper-tts (or download the piper CLI), then set "
                "FREEFALL_PIPER_MODEL to a German .onnx voice (for example "
                "de_DE-thorsten-medium.onnx) or pass local:piper:<model.onnx>."
            )
        if not self.model_path:
            raise TTSUnavailable(
                "local:piper needs a Piper ONNX voice model: pass "
                "local:piper:<model.onnx> or set FREEFALL_PIPER_MODEL."
            )
        if not Path(self.model_path).is_file():
            raise TTSUnavailable(
                f"local:piper model file not found: {self.model_path!r}. "
                "Pass local:piper:<model.onnx> or set FREEFALL_PIPER_MODEL."
            )
        if exe is not None:
            return ("cli", exe)
        voice_cls = getattr(py_module, "PiperVoice", None)
        if voice_cls is None or not hasattr(voice_cls, "load"):
            raise TTSUnavailable(
                "The installed piper package does not expose PiperVoice.load(); "
                "install the piper CLI or update piper-tts."
            )
        try:
            return ("py", voice_cls.load(self.model_path))
        except Exception as exc:
            raise TTSUnavailable(
                f"Could not load Piper voice {self.model_path!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _synthesize_engine(
        self, engine: Any, text: str, language: str, voice: str
    ) -> bytes:
        kind, runtime = engine
        if kind == "cli":
            with tempfile.TemporaryDirectory(prefix="freefall-tts-") as tmp_dir:
                out_wav = str(Path(tmp_dir) / "speech.wav")
                argv = [
                    runtime,
                    "--model",
                    self.model_path,
                    "--output_file",
                    out_wav,
                ]
                if self.speaker:
                    argv.extend(["--speaker", self.speaker])
                try:
                    proc = subprocess.run(
                        argv,
                        input=text.encode("utf-8"),
                        shell=False,
                        capture_output=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TTSUnavailable(
                        f"local:piper timed out after {self.timeout_s:g}s"
                    ) from exc
                except OSError as exc:
                    raise TTSUnavailable(
                        f"local:piper could not start Piper: {exc}"
                    ) from exc
                stderr = _stderr_text(proc)
                if proc.returncode != 0:
                    detail = f": {stderr}" if stderr else ""
                    raise TTSUnavailable(
                        f"local:piper exited with status {proc.returncode}{detail}"
                    )
                out_path = Path(out_wav)
                if not out_path.is_file():
                    raise TTSUnavailable("local:piper did not write the WAV output")
                wav_data = out_path.read_bytes()
            try:
                return wav_bytes_to_pcm24k(wav_data)
            except ValueError as exc:
                raise TTSUnavailable(
                    f"local:piper produced invalid WAV: {exc}"
                ) from exc

        voice_obj = runtime
        with tempfile.TemporaryDirectory(prefix="freefall-tts-") as tmp_dir:
            out_wav = Path(tmp_dir) / "speech.wav"
            try:
                with wave.open(str(out_wav), "wb") as wav_file:
                    if hasattr(voice_obj, "synthesize_wav"):
                        voice_obj.synthesize_wav(text, wav_file)
                    elif hasattr(voice_obj, "synthesize"):
                        voice_obj.synthesize(text, wav_file)
                    else:
                        raise TTSUnavailable(
                            "PiperVoice does not expose synthesize_wav() or synthesize()."
                        )
            except TTSUnavailable:
                raise
            except Exception as exc:
                raise TTSUnavailable(
                    f"local:piper synthesis failed: {type(exc).__name__}: {exc}"
                ) from exc
            if not out_wav.is_file() or out_wav.stat().st_size == 0:
                raise TTSUnavailable("local:piper produced no audio")
            wav_data = out_wav.read_bytes()
        try:
            return wav_bytes_to_pcm24k(wav_data)
        except ValueError as exc:
            raise TTSUnavailable(f"local:piper produced invalid WAV: {exc}") from exc


def check_tts_http_url(url: str) -> str:
    """Validate a TTS HTTP base URL; cleartext http:// is loopback-only."""
    raw = str(url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("empty TTS http url")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(
            "TTS http url must not contain whitespace or control characters"
        )
    try:
        parsed = urlparse(raw)
    except ValueError:
        raise ValueError("invalid TTS http url") from None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("TTS http url must not carry a user or password")
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid TTS http url scheme {parsed.scheme or 'none'!r}")
    if parsed.query or parsed.fragment:
        raise ValueError("TTS http base url must not carry a query or fragment")
    if scheme == "http" and not is_loopback(parsed.hostname.lower()):
        raise ValueError("non-loopback TTS http url must use https://")
    return raw


def _speech_endpoint(base_url: str) -> str:
    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/audio/speech"):
        endpoint_path = path
    elif path.endswith("/v1"):
        endpoint_path = path + "/audio/speech"
    else:
        endpoint_path = path + "/v1/audio/speech"
    return urlunparse((parsed.scheme, parsed.netloc, endpoint_path, "", "", ""))


class LocalHTTPTTS(_LocalTTSBase):
    """Any local OpenAI-compatible /v1/audio/speech HTTP TTS server."""

    backend = "local:http"
    default_voice = "alloy"
    loads_engine = False

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "tts-1",
        voice: str = "",
        language: str | None = None,
        timeout_s: float = DEFAULT_TTS_TIMEOUT_S,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(language=language, voice=voice)
        self.base_url = check_tts_http_url(base_url)
        self.endpoint = _speech_endpoint(self.base_url)
        self.model = (model or "tts-1").strip()
        self.timeout_s = float(timeout_s)
        self._client = client

    async def _synthesize_async(self, text: str, language: str, voice: str) -> bytes:
        chosen_voice = voice or self.default_voice
        payload = {
            "model": self.model,
            "input": text,
            "voice": chosen_voice,
            "response_format": "wav",
        }
        try:
            if self._client is not None:
                resp = await self._client.post(
                    self.endpoint, json=payload, timeout=self.timeout_s
                )
            else:
                client = httpx.AsyncClient(timeout=self.timeout_s, trust_env=False)
                if hasattr(client, "__aenter__"):
                    async with client as active_client:
                        resp = await active_client.post(self.endpoint, json=payload)
                else:
                    try:
                        resp = await client.post(self.endpoint, json=payload)
                    finally:
                        aclose = getattr(client, "aclose", None)
                        if callable(aclose):
                            await aclose()
        except httpx.HTTPError as exc:
            raise TTSUnavailable(
                f"local:http TTS request to {self.base_url} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if resp.status_code >= 400:
            body = str(getattr(resp, "text", "") or "")[:300]
            detail = f": {body}" if body else ""
            raise TTSUnavailable(
                f"local:http TTS HTTP {resp.status_code} from {self.base_url}{detail}"
            )
        try:
            return wav_bytes_to_pcm24k(resp.content)
        except ValueError as exc:
            raise TTSUnavailable(
                f"local:http TTS returned invalid WAV: {exc}"
            ) from exc


def _preserve_windows_backslashes(template: str) -> str:
    """Escape only unquoted backslashes before POSIX-mode shlex parsing."""
    out: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(template):
        ch = template[i]
        if quote is None:
            if ch in ("'", '"'):
                quote = ch
                out.append(ch)
            elif ch == "\\":
                out.append("\\\\")
            else:
                out.append(ch)
            i += 1
            continue
        out.append(ch)
        if quote == '"' and ch == "\\" and i + 1 < len(template):
            out.append(template[i + 1])
            i += 2
            continue
        if ch == quote:
            quote = None
        i += 1
    return "".join(out)


def _split_cmd_template(template: str) -> list[str]:
    text = _preserve_windows_backslashes(template) if os.name == "nt" else template
    try:
        argv = shlex.split(text, posix=True)
    except ValueError as exc:
        raise ValueError(f"malformed TTS command template: {exc}") from exc
    return argv


def _validate_cmd_template(template: str) -> list[str]:
    if not template or not template.strip():
        raise ValueError(
            "TTS command template must not be empty "
            "(use local:cmd:<template> or FREEFALL_TTS_CMD)"
        )
    if "\x00" in template:
        raise ValueError("TTS command template must not contain NUL bytes")
    if "{out_wav}" not in template:
        raise ValueError("TTS command template must include {out_wav}")
    argv = _split_cmd_template(template)
    if not argv or not argv[0]:
        raise ValueError("TTS command template has no executable token")
    if not any("{out_wav}" in token for token in argv):
        raise ValueError("TTS command template must include {out_wav}")
    return argv


def _stderr_text(proc: Any) -> str:
    stderr = getattr(proc, "stderr", b"")
    if isinstance(stderr, (bytes, bytearray)):
        return stderr.decode("utf-8", "replace").strip()[:300]
    return str(stderr or "").strip()[:300]


class LocalCmdTTS(_LocalTTSBase):
    """External CLI TTS via shlex template + subprocess.run(shell=False)."""

    backend = "local:cmd"
    loads_engine = False

    def __init__(
        self,
        template: str,
        *,
        language: str | None = None,
        voice: str = "",
        timeout_s: float = DEFAULT_TTS_TIMEOUT_S,
    ) -> None:
        super().__init__(language=language, voice=voice)
        self.template = (template or "").strip()
        self.argv_template = _validate_cmd_template(self.template)
        self.timeout_s = float(timeout_s)

    def _render_argv(
        self, text: str, language: str, voice: str, out_wav: str
    ) -> list[str]:
        rendered: list[str] = []
        for token in self.argv_template:
            value = token
            if "{text}" in value:
                value = value.replace("{text}", text)
            if "{lang}" in value:
                value = value.replace("{lang}", language)
            if "{voice}" in value:
                value = value.replace("{voice}", voice)
            if "{out_wav}" in value:
                value = value.replace("{out_wav}", out_wav)
            rendered.append(value)
        return rendered

    def _synthesize_sync(self, text: str, language: str, voice: str) -> bytes:
        with tempfile.TemporaryDirectory(prefix="freefall-tts-") as tmp_dir:
            out_wav = str(Path(tmp_dir) / "speech.wav")
            argv = self._render_argv(text, language, voice, out_wav)
            try:
                proc = subprocess.run(
                    argv,
                    shell=False,
                    capture_output=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise TTSUnavailable(
                    f"local:cmd executable not found: {argv[0]!r}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise TTSUnavailable(
                    f"local:cmd timed out after {self.timeout_s:g}s"
                ) from exc
            except OSError as exc:
                raise TTSUnavailable(
                    f"local:cmd could not start {argv[0]!r}: {exc}"
                ) from exc
            if proc.returncode != 0:
                stderr = _stderr_text(proc)
                detail = f": {stderr}" if stderr else ""
                raise TTSUnavailable(
                    f"local:cmd exited with status {proc.returncode}{detail}"
                )
            out_path = Path(out_wav)
            if not out_path.is_file():
                raise TTSUnavailable("local:cmd did not write the {out_wav} file")
            wav_data = out_path.read_bytes()
        try:
            return wav_bytes_to_pcm24k(wav_data)
        except ValueError as exc:
            raise TTSUnavailable(f"local:cmd produced invalid WAV: {exc}") from exc


_WINDOWS_SAPI_SCRIPT = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $requested = $env:FREEFALL_TTS_VOICE
    if ([string]::IsNullOrWhiteSpace($requested) -and ($env:FREEFALL_TTS_LANG -like 'de*')) {
        $german = $synth.GetInstalledVoices() |
            Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'de-*' } |
            Select-Object -First 1
        if ($null -ne $german) { $requested = $german.VoiceInfo.Name }
    }
    if (-not [string]::IsNullOrWhiteSpace($requested)) {
        $synth.SelectVoice($requested)
    }
    $synth.SetOutputToWaveFile($env:FREEFALL_TTS_OUT_WAV)
    $synth.Speak($env:FREEFALL_TTS_TEXT)
} finally {
    $synth.Dispose()
}
"""


class WindowsSapiTTS(_LocalTTSBase):
    """Zero-MB Windows SAPI fallback (System.Speech -> WAV -> PCM24k)."""

    backend = "local:windows"
    default_voice = "sapi"
    loads_engine = False

    def __init__(
        self,
        voice: str = "",
        *,
        language: str | None = None,
        timeout_s: float = DEFAULT_TTS_TIMEOUT_S,
    ) -> None:
        super().__init__(language=language, voice=voice)
        self.timeout_s = float(timeout_s)

    def _synthesize_sync(self, text: str, language: str, voice: str) -> bytes:
        if os.name != "nt":
            raise TTSUnavailable(
                "local:windows requires Windows PowerShell System.Speech. "
                "On this platform use local:http, local:cmd, or a Python TTS backend."
            )
        exe = (
            shutil.which("powershell.exe")
            or shutil.which("powershell")
            or shutil.which("pwsh")
        )
        if not exe:
            raise TTSUnavailable(
                "local:windows requires powershell.exe with System.Speech support."
            )
        with tempfile.TemporaryDirectory(prefix="freefall-tts-") as tmp_dir:
            out_wav = str(Path(tmp_dir) / "speech.wav")
            env = os.environ.copy()
            env["FREEFALL_TTS_TEXT"] = text
            env["FREEFALL_TTS_LANG"] = language
            env["FREEFALL_TTS_VOICE"] = voice
            env["FREEFALL_TTS_OUT_WAV"] = out_wav
            argv = [
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                _WINDOWS_SAPI_SCRIPT,
            ]
            kwargs: dict[str, Any] = {
                "shell": False,
                "capture_output": True,
                "timeout": self.timeout_s,
                "check": False,
                "env": env,
            }
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            try:
                proc = subprocess.run(argv, **kwargs)
            except subprocess.TimeoutExpired as exc:
                raise TTSUnavailable(
                    f"local:windows SAPI synthesis timed out after {self.timeout_s:g}s"
                ) from exc
            except OSError as exc:
                raise TTSUnavailable(
                    f"local:windows could not start PowerShell: {exc}"
                ) from exc
            if proc.returncode != 0:
                stderr = _stderr_text(proc)
                detail = f": {stderr}" if stderr else ""
                raise TTSUnavailable(
                    f"local:windows SAPI exited with status {proc.returncode}{detail}"
                )
            out_path = Path(out_wav)
            if not out_path.is_file():
                raise TTSUnavailable("local:windows SAPI did not write a WAV file")
            wav_data = out_path.read_bytes()
        try:
            return wav_bytes_to_pcm24k(wav_data)
        except ValueError as exc:
            raise TTSUnavailable(
                f"local:windows SAPI produced invalid WAV: {exc}"
            ) from exc


def make_local_tts(spec: str, cfg: Any = None) -> _LocalTTSBase:
    """Create a local TTS adapter from local:<backend>[:<arg>]."""
    vendor, rest = split_spec(spec)
    if vendor != "local":
        raise ValueError(f"not a local TTS spec: {spec!r}")
    kind, _separator, tail = rest.partition(":")
    kind = kind.strip().lower()
    arg = tail.strip()
    language = _cfg_value(cfg, "voice_lang") or "de"
    cfg_voice = _cfg_value(cfg, "voice_tts_voice")

    if kind == "fake":
        return LocalFakeTTS(voice=arg or cfg_voice, language=language)
    if kind == "supertonic":
        return SupertonicTTS(voice=arg or cfg_voice, language=language)
    if kind == "pocket":
        return PocketTTS(voice=arg or cfg_voice, language=language)
    if kind == "kittentts":
        return KittenTTS(arg, voice=cfg_voice, language=language)
    if kind == "kokoro":
        return KokoroTTS(voice=arg or cfg_voice, language=language)
    if kind == "piper":
        return PiperTTS(arg or cfg_voice, language=language)
    if kind == "http":
        if not arg:
            raise ValueError(
                "local:http requires a base URL, e.g. "
                "local:http:http://127.0.0.1:8000/v1"
            )
        return LocalHTTPTTS(arg, voice=cfg_voice, language=language)
    if kind == "cmd":
        template = arg or _cfg_value(cfg, "voice_tts_cmd")
        return LocalCmdTTS(template, voice=cfg_voice, language=language)
    if kind == "windows":
        return WindowsSapiTTS(voice=arg or cfg_voice, language=language)
    supported = ", ".join(f"local:{name}" for name in LOCAL_TTS_BACKENDS)
    raise ValueError(f"unknown local TTS {spec!r}; supported specs: {supported}")


__all__ = [
    "DEFAULT_TTS_TIMEOUT_S",
    "KittenTTS",
    "KokoroTTS",
    "LOCAL_TTS_BACKENDS",
    "LocalCmdTTS",
    "LocalFakeTTS",
    "LocalHTTPTTS",
    "MAX_TTS_TEXT_CHARS",
    "PiperTTS",
    "PocketTTS",
    "SupertonicTTS",
    "WindowsSapiTTS",
    "check_tts_http_url",
    "clean_tts_text",
    "make_local_tts",
    "normalize_tts_language",
]
