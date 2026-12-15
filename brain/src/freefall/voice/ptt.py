"""Push-to-Talk and live-voice state machine (zero-GPU local voice input).

Modes:

  ptt              hold-to-speak; key-up ends immediately with 0 ms hangover
  hands_free       energy/Silero VAD with configurable silence_ms end-of-utterance
  dictate_to_chat  hold-to-speak routed by VoiceRouter into focused chat input
  off              no capture; audio chunks are ignored

States: idle -> armed -> recording -> transcribing -> acting / handed_off.
"""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from ..audio.vad import rms_dbfs
from .fastlane import STOP_WORDS, normalize_utterance

PTT_MODES = ("off", "ptt", "hands_free", "dictate_to_chat")
PTT_STATES = ("idle", "armed", "recording", "transcribing", "acting", "handed_off")


def is_barge_in_stop(transcript: str | None) -> bool:
    """Return True when the transcript is a German/English stop command.

    Matches whole words (after punctuation/case/umlaut normalization) so
    "Stopp!", "Stop now", "Abbrechen" and "Aufhören" stop immediately while
    prose such as "nicht stoppen" does not.
    """
    if not transcript:
        return False
    tokens = normalize_utterance(transcript).split()
    return any(token in STOP_WORDS for token in tokens)


class SileroVAD:
    """Optional Silero voice-activity check (CPU, lazily imported).

    The default `PTTStateMachine` uses pure-Python RMS energy so no optional
    packages are required. Pass ``use_silero=True`` when silero-vad is
    installed, or inject any ``vad(pcm, rate) -> bool`` / object with
    ``is_speech(pcm, rate)``.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self._model: Any | None = None
        self._torch: Any | None = None
        self._np: Any | None = None

    def _load(self) -> None:
        try:
            import numpy as np
            import torch
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "Silero VAD needs the optional silero-vad package: "
                "pip install silero-vad (CPU torch + numpy). "
                "The default energy VAD works without extra dependencies."
            ) from exc
        self._np = np
        self._torch = torch
        self._model = load_silero_vad()

    def is_speech(self, pcm: bytes, sample_rate: int = 16000) -> bool:
        if self._model is None:
            self._load()
        pcm = pcm[: len(pcm) // 2 * 2]
        audio = self._torch.from_numpy(
            self._np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        )
        with self._torch.no_grad():
            score = self._model(audio, sample_rate)
        value = float(score.item() if hasattr(score, "item") else score)
        return value >= self.threshold


class PTTStateMachine:
    """Buffers one mono PCM16 utterance and reports VAD/PTT state changes."""

    def __init__(
        self,
        mode: str = "ptt",
        *,
        sample_rate: int = 16000,
        silence_ms: int = 350,
        onset_ms: int = 90,
        speech_threshold_db: float = -45.0,
        max_utterance_ms: int = 20000,
        preroll_ms: int = 300,
        use_silero: bool = False,
        silero_threshold: float = 0.5,
        vad: Callable[[bytes, int], bool] | Any | None = None,
        on_state_change: Callable[[str], Any] | None = None,
    ) -> None:
        if mode not in PTT_MODES:
            raise ValueError(f"unknown PTT mode {mode!r}; expected one of {PTT_MODES}")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if silence_ms < 0 or onset_ms <= 0 or max_utterance_ms <= 0 or preroll_ms < 0:
            raise ValueError("VAD thresholds must be non-negative (onset must be positive)")
        self._mode = mode
        self.sample_rate = int(sample_rate)
        self.silence_ms = int(silence_ms)
        self.onset_ms = int(onset_ms)
        self.speech_threshold_db = float(speech_threshold_db)
        self.max_utterance_ms = int(max_utterance_ms)
        self.preroll_ms = int(preroll_ms)
        self.use_silero = bool(use_silero)
        self.silero_threshold = float(silero_threshold)
        self.on_state_change = on_state_change
        self._vad = vad
        self._silero: SileroVAD | None = None
        self._state = "armed" if mode == "hands_free" else "idle"
        self._buffer = bytearray()
        self._pre: list[tuple[bytes, float]] = []
        self._voiced_ms = 0.0
        self._silent_ms = 0.0
        self._total_ms = 0.0
        self.last_utterance: bytes | None = None

    # ------------------------------------------------------------- properties
    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, mode: str) -> None:
        self.set_mode(mode)

    @property
    def state(self) -> str:
        return self._state

    @property
    def buffered_pcm(self) -> bytes:
        return bytes(self._buffer)

    @property
    def hangover_ms(self) -> int:
        """VAD hangover used in the current mode (PTT = 0 ms)."""
        return self.silence_ms if self.mode == "hands_free" else 0

    # --------------------------------------------------------------- controls
    def set_state(self, state: str) -> None:
        if state not in PTT_STATES:
            raise ValueError(f"unknown PTT state {state!r}; expected one of {PTT_STATES}")
        self._set_state(state)

    def set_mode(self, mode: str) -> None:
        if mode not in PTT_MODES:
            raise ValueError(f"unknown PTT mode {mode!r}; expected one of {PTT_MODES}")
        if mode == self.mode and self._state != "idle":
            return
        self._reset_capture()
        self._mode = mode
        self._set_state("armed" if mode == "hands_free" else "idle")

    def arm(self) -> None:
        """Arm an active mode (no-op while off)."""
        if self.mode != "off" and self._state == "idle":
            self._set_state("armed")

    def finish(self) -> None:
        """Utterance handled; return to listening/armed (or idle when off)."""
        self._reset_capture()
        self._set_state("armed" if self.mode == "hands_free" else "idle")

    def cancel(self) -> None:
        """Discard the current utterance (Esc / stop / barge-in)."""
        self._reset_capture()
        self._set_state("armed" if self.mode == "hands_free" else "idle")

    def key_down(self) -> bool:
        """Start hold-to-speak recording; returns False when unavailable."""
        if self.mode not in ("ptt", "dictate_to_chat"):
            return False
        if self._state in ("recording", "acting"):
            return False
        self._reset_capture()
        self._set_state("recording")
        return True

    def key_up(self) -> bytes | None:
        """End hold-to-speak immediately (0 ms hangover) and return PCM16."""
        if self.mode not in ("ptt", "dictate_to_chat") or self._state != "recording":
            return None
        pcm = bytes(self._buffer)
        self._reset_capture()
        if not pcm:
            self._set_state("armed" if self.mode == "hands_free" else "idle")
            return None
        self.last_utterance = pcm
        self._set_state("transcribing")
        return pcm

    def push_audio(self, pcm_bytes: bytes) -> bytes | None:
        """Feed mono PCM16 audio; returns a complete utterance when one ends."""
        if not pcm_bytes or self.mode == "off":
            return None
        pcm = pcm_bytes[: len(pcm_bytes) // 2 * 2]
        if not pcm:
            return None
        if self.mode in ("ptt", "dictate_to_chat"):
            if self._state == "recording":
                self._buffer.extend(pcm)
                self._total_ms += self._chunk_ms(pcm)
            return None
        return self._push_hands_free(pcm)

    # ------------------------------------------------------------- internals
    def _push_hands_free(self, pcm: bytes) -> bytes | None:
        if self._state not in ("armed", "recording"):
            return None
        ms = self._chunk_ms(pcm)
        voiced = self.is_speech(pcm)
        if self._state == "armed":
            self._pre.append((pcm, ms))
            pre_total = sum(item_ms for _, item_ms in self._pre)
            while pre_total > self.preroll_ms and len(self._pre) > 1:
                _, removed_ms = self._pre.pop(0)
                pre_total -= removed_ms
            self._voiced_ms = self._voiced_ms + ms if voiced else 0.0
            if self._voiced_ms < self.onset_ms:
                return None
            self._buffer = bytearray(b"".join(item for item, _ in self._pre))
            self._total_ms = pre_total
            self._silent_ms = 0.0
            self._voiced_ms = 0.0
            self._pre.clear()
            self._set_state("recording")
            return None

        self._buffer.extend(pcm)
        self._total_ms += ms
        self._silent_ms = 0.0 if voiced else self._silent_ms + ms
        if self._silent_ms >= self.silence_ms or self._total_ms >= self.max_utterance_ms:
            utterance = bytes(self._buffer)
            self._reset_capture()
            if not utterance:
                self._set_state("armed")
                return None
            self.last_utterance = utterance
            self._set_state("transcribing")
            return utterance
        return None

    def is_speech(self, pcm: bytes) -> bool:
        """Voice-activity check: injected VAD, optional Silero, else RMS energy."""
        if self._vad is not None:
            if hasattr(self._vad, "is_speech"):
                return bool(self._vad.is_speech(pcm, self.sample_rate))
            if callable(self._vad):
                return bool(self._vad(pcm, self.sample_rate))
            raise TypeError("vad must be callable or provide is_speech(pcm, sample_rate)")
        if self.use_silero:
            if self._silero is None:
                self._silero = SileroVAD(self.silero_threshold)
            return self._silero.is_speech(pcm, self.sample_rate)
        return rms_dbfs(pcm) >= self.speech_threshold_db

    def _chunk_ms(self, pcm: bytes) -> float:
        return len(pcm) / 2 / self.sample_rate * 1000.0

    def _reset_capture(self) -> None:
        self._buffer.clear()
        self._pre.clear()
        self._voiced_ms = 0.0
        self._silent_ms = 0.0
        self._total_ms = 0.0

    def _set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        callback = self.on_state_change
        if callback is None:
            return
        result = callback(state)
        if inspect.isawaitable(result):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                if inspect.iscoroutine(result):
                    result.close()
            else:
                if asyncio.iscoroutine(result):
                    loop.create_task(result)
                else:
                    asyncio.ensure_future(result, loop=loop)


__all__ = [
    "PTT_MODES",
    "PTT_STATES",
    "PTTStateMachine",
    "SileroVAD",
    "is_barge_in_stop",
]
