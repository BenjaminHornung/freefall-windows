"""100% local, 0-MB-VRAM CPU speech-to-text adapters.

Specs:

  local:cohere-nano                    Cohere Transcribe 2 Nano (450M), CPU
  local:faster-whisper[:<model>]       faster-whisper on CPU int8 (e.g. small,
                                       distil-large-v3)
  local:fake[:<text>]                  deterministic offline test double

All adapters speak Freefall's STT protocol (`await transcribe(pcm, rate)`)
and the Skyfall signature with `sample_rate=` / `language=` keywords. Blocking
CPU work always runs in a worker thread (`asyncio.to_thread`), so the event
loop never stalls.

`# MERGE_HOOK`: route specs starting with ``local:`` in
``freefall.audio.stt.make_stt`` to :func:`make_local_stt`.
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..config import split_spec
from .sources import resample

COHERE_NANO_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_FASTER_WHISPER_MODEL = "small"
LOCAL_FAKE_SPEC = "local:fake"


class LocalSTTUnavailable(RuntimeError):
    """Optional local runtime or model weights are not available yet."""


def normalize_language(language: str | None) -> str | None:
    """Normalize common German/English language names to ISO codes."""
    if language is None:
        return None
    value = language.strip().lower()
    if not value:
        return None
    return {
        "de": "de",
        "deutsch": "de",
        "german": "de",
        "en": "en",
        "englisch": "en",
        "english": "en",
    }.get(value, value)


def _pcm16_to_float32(pcm_bytes: bytes, sample_rate: int, target_rate: int = 16000):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise LocalSTTUnavailable(
            "Local STT needs numpy for audio preprocessing. "
            "Install it with: pip install numpy"
        ) from exc
    pcm = pcm_bytes[: len(pcm_bytes) // 2 * 2]
    if sample_rate != target_rate:
        pcm = resample(pcm, sample_rate, target_rate)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class _LocalSTTBase:
    """Shared timing and async offload for local CPU adapters."""

    name: str = "local"

    def __init__(self) -> None:
        self.last_transcribe_ms: float = 0.0
        self._load_lock = threading.Lock()
        self._loaded = False

    async def transcribe(
        self,
        pcm_bytes: bytes,
        rate: int | None = None,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> str:
        """Transcribe mono PCM16LE audio without blocking the event loop.

        Accepts Freefall's existing positional ``rate`` argument as well as the
        Skyfall ``sample_rate=`` keyword; with neither, 16 kHz is assumed.
        """
        effective_rate = rate if rate is not None else sample_rate
        if effective_rate <= 0:
            raise ValueError("sample_rate must be positive")
        started = time.perf_counter()
        try:
            return await asyncio.to_thread(
                self._transcribe_sync, bytes(pcm_bytes), effective_rate, language
            )
        finally:
            self.last_transcribe_ms = (time.perf_counter() - started) * 1000.0

    def _transcribe_sync(self, pcm_bytes: bytes, sample_rate: int, language: str | None) -> str:
        raise NotImplementedError

    async def warm(self) -> None:
        """Load the local model weights (in a worker thread)."""
        await asyncio.to_thread(self._ensure_loaded)

    async def close(self) -> None:
        """Release model references (idempotent)."""
        self._release()

    def _ensure_loaded(self) -> None:
        pass

    def _release(self) -> None:
        pass


class LocalFakeSTT(_LocalSTTBase):
    """Deterministic local STT test double with simulated CPU latency.

    ``texts`` is either one transcript (returned on every call) or a sequence
    consumed in order; after the last item the final transcript is repeated.
    ``latency_ms`` is spent in a worker thread to model blocking CPU work.
    """

    def __init__(
        self,
        texts: str | Sequence[str] = "",
        *,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__()
        if isinstance(texts, str):
            self._texts = [texts]
        else:
            self._texts = [str(item) for item in texts]
        self.latency_ms = max(0.0, float(latency_ms))
        self.name = LOCAL_FAKE_SPEC
        self.calls = 0
        self.last_pcm_bytes = 0
        self.last_sample_rate = 0
        self.last_language: str | None = None

    def _transcribe_sync(self, pcm_bytes: bytes, sample_rate: int, language: str | None) -> str:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        index = min(self.calls, len(self._texts) - 1) if self._texts else 0
        self.calls += 1
        self.last_pcm_bytes = len(pcm_bytes)
        self.last_sample_rate = sample_rate
        self.last_language = language
        return self._texts[index] if self._texts else ""


class FasterWhisperSTT(_LocalSTTBase):
    """Local faster-whisper CTranslate2 adapter on CPU int8 (0 MB VRAM)."""

    def __init__(
        self,
        model: str = DEFAULT_FASTER_WHISPER_MODEL,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        download_root: str | Path | None = None,
        local_files_only: bool = True,
        beam_size: int = 1,
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model or DEFAULT_FASTER_WHISPER_MODEL
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = int(cpu_threads)
        self.download_root = str(download_root) if download_root is not None else None
        self.local_files_only = bool(local_files_only)
        self.beam_size = int(beam_size)
        self.language = normalize_language(language)
        self._loader = loader
        self._model: Any | None = None
        self._backend: Callable[[bytes, int, str | None], str] | None = None
        self.name = f"local:faster-whisper:{self.model}"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            loaded = self._loader() if self._loader is not None else self._load_faster_whisper()
            if callable(loaded) and not hasattr(loaded, "transcribe"):
                self._backend = loaded
            else:
                self._model = loaded
            self._loaded = True

    def _load_faster_whisper(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise LocalSTTUnavailable(
                "local:faster-whisper requires the optional 'faster-whisper' package. "
                "Install it locally with: pip install faster-whisper "
                "(CPU int8 by default, no GPU or cloud key needed). "
                "Then retry, or use another model spec like local:faster-whisper:small."
            ) from exc
        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
            "local_files_only": self.local_files_only,
        }
        if self.cpu_threads:
            kwargs["cpu_threads"] = self.cpu_threads
        if self.download_root:
            kwargs["download_root"] = self.download_root
        try:
            return WhisperModel(self.model, **kwargs)
        except Exception as exc:
            raise LocalSTTUnavailable(
                f"Could not load local faster-whisper model {self.model!r} on "
                f"{self.device!r} ({self.compute_type}). Make sure the model is cached "
                "locally (for example: "
                f"python -c \"from faster_whisper import WhisperModel; "
                f"WhisperModel('{self.model}', device='cpu', compute_type='int8')\""
                ") and that the model name is valid. "
                f"Details: {type(exc).__name__}: {exc}"
            ) from exc

    def _transcribe_sync(self, pcm_bytes: bytes, sample_rate: int, language: str | None) -> str:
        if not pcm_bytes:
            return ""
        self._ensure_loaded()
        chosen_language = normalize_language(language) or self.language
        if self._backend is not None:
            return str(self._backend(pcm_bytes, sample_rate, chosen_language) or "").strip()
        audio = _pcm16_to_float32(pcm_bytes, sample_rate, target_rate=16000)
        segments, _info = self._model.transcribe(
            audio,
            language=chosen_language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        parts = [str(getattr(segment, "text", "") or "").strip() for segment in segments]
        return " ".join(part for part in parts if part).strip()

    def _release(self) -> None:
        with self._load_lock:
            self._model = None
            self._backend = None
            self._loaded = False


class CohereNanoSTT(_LocalSTTBase):
    """Local Cohere Transcribe 2 Nano (450M) adapter using a CPU runtime.

    Defaults to ``device='cpu'`` (zero GPU VRAM) and
    ``transcript_mode='clean'``. Weights are loaded only from a local directory
    or the local Hugging Face cache; there is no cloud fallback.

    ``loader`` is an optional dependency-injection hook. It may return a
    callable ``(pcm_bytes, sample_rate, language) -> str`` (e.g. an ONNX
    runtime adapter) or a ``(processor, model)`` pair compatible with
    transformers' speech-seq2seq ``generate`` API.
    """

    def __init__(
        self,
        model_id: str = COHERE_NANO_MODEL,
        *,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        transcript_mode: str = "clean",
        local_files_only: bool = True,
        language: str | None = None,
        loader: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        resolved_dir = model_dir or os.environ.get("FREEFALL_COHERE_MODEL_DIR") or None
        self.model_dir = str(resolved_dir) if resolved_dir is not None else None
        self.device = device
        self.transcript_mode = transcript_mode
        self.local_files_only = bool(local_files_only)
        self.language = normalize_language(language)
        self._loader = loader
        self._processor: Any | None = None
        self._model: Any | None = None
        self._backend: Callable[[bytes, int, str | None], str] | None = None
        self.name = "local:cohere-nano"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            loaded = self._loader() if self._loader is not None else self._load_transformers()
            if isinstance(loaded, tuple) and len(loaded) == 2:
                self._processor, self._model = loaded
            elif callable(loaded):
                self._backend = loaded
            else:
                raise LocalSTTUnavailable(
                    "local:cohere-nano loader must return (processor, model) or a "
                    "callable(pcm_bytes, sample_rate, language) -> str"
                )
            self._loaded = True

    def _load_transformers(self) -> Any:
        if self.model_dir is not None and not Path(self.model_dir).exists():
            raise LocalSTTUnavailable(
                f"Local Cohere Transcribe 2 Nano weights were not found at "
                f"{self.model_dir!r}. Download them once into a local folder: "
                f"huggingface-cli download {self.model_id} --local-dir "
                f"\"{self.model_dir}\" (or set FREEFALL_COHERE_MODEL_DIR to a "
                "valid local directory). No cloud API key is needed."
            )
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise LocalSTTUnavailable(
                "local:cohere-nano requires the optional local CPU runtime "
                "(transformers + torch). Install it with: "
                "pip install transformers torch (no GPU or cloud key needed), "
                "then make the weights available locally: "
                f"huggingface-cli download {self.model_id} --local-dir <dir> "
                "and point FREEFALL_COHERE_MODEL_DIR (or model_dir=...) at it. "
                "Alternatively use local:faster-whisper."
            ) from exc
        source = self.model_dir or self.model_id
        try:
            processor = AutoProcessor.from_pretrained(
                source, local_files_only=self.local_files_only
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                source,
                local_files_only=self.local_files_only,
                torch_dtype=torch.float32,
            )
            if hasattr(model, "to"):
                model = model.to(self.device)
            if hasattr(model, "eval"):
                model.eval()
        except Exception as exc:
            raise LocalSTTUnavailable(
                f"Could not load local Cohere Transcribe 2 Nano model "
                f"{source!r} on {self.device!r}. Make sure the weights are cached "
                "or downloaded locally: "
                f"huggingface-cli download {self.model_id} --local-dir <dir> "
                "(set FREEFALL_COHERE_MODEL_DIR to that directory). "
                f"Details: {type(exc).__name__}: {exc}"
            ) from exc
        return processor, model

    def _transcribe_sync(self, pcm_bytes: bytes, sample_rate: int, language: str | None) -> str:
        if not pcm_bytes:
            return ""
        self._ensure_loaded()
        chosen_language = normalize_language(language) or self.language
        if self._backend is not None:
            return str(self._backend(pcm_bytes, sample_rate, chosen_language) or "").strip()

        audio = _pcm16_to_float32(pcm_bytes, sample_rate, target_rate=16000)
        processor = self._processor
        model = self._model
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        if hasattr(inputs, "to") and self.device:
            inputs = inputs.to(self.device)
        kwargs: dict[str, Any] = {}
        if chosen_language is not None:
            kwargs["language"] = chosen_language
        if self.transcript_mode:
            kwargs["transcript_mode"] = self.transcript_mode
        tokens = model.generate(**inputs, **kwargs)
        if hasattr(processor, "batch_decode"):
            texts = processor.batch_decode(tokens, skip_special_tokens=True)
            if isinstance(texts, str):
                return texts.strip()
            return " ".join(str(text).strip() for text in texts if str(text).strip())
        if hasattr(processor, "decode"):
            first = tokens[0] if hasattr(tokens, "__getitem__") else tokens
            return str(processor.decode(first, skip_special_tokens=True)).strip()
        return str(tokens).strip()

    def _release(self) -> None:
        with self._load_lock:
            self._processor = None
            self._model = None
            self._backend = None
            self._loaded = False


def make_local_stt(spec: str) -> _LocalSTTBase:
    """Create a local STT adapter from a ``local:...`` spec.

    ``# MERGE_HOOK``: call this from ``freefall.audio.stt.make_stt`` when the
    vendor is ``local`` so cloud and local STT stay wired through one factory.
    """
    vendor, rest = split_spec(spec)
    if vendor != "local":
        raise ValueError(f"not a local STT spec: {spec!r}")
    kind, separator, tail = rest.partition(":")
    kind = kind.strip().lower()
    tail = tail.strip()
    if kind == "fake":
        return LocalFakeSTT(tail if separator else "")
    if kind == "cohere-nano":
        if tail:
            raise ValueError(f"local:cohere-nano takes no extra argument (got {tail!r})")
        return CohereNanoSTT()
    if kind == "faster-whisper":
        model = tail or DEFAULT_FASTER_WHISPER_MODEL
        return FasterWhisperSTT(model)
    raise ValueError(
        f"unknown local STT {spec!r}; supported specs: local:cohere-nano, "
        "local:faster-whisper[:<model>], local:fake[:<text>]"
    )


__all__ = [
    "COHERE_NANO_MODEL",
    "CohereNanoSTT",
    "DEFAULT_FASTER_WHISPER_MODEL",
    "FasterWhisperSTT",
    "LOCAL_FAKE_SPEC",
    "LocalFakeSTT",
    "LocalSTTUnavailable",
    "make_local_stt",
    "normalize_language",
]
