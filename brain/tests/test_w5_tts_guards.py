"""High-value offline tests for W5 TTS guards (NaN/inf, NumPy scalars, CUDA/grad tensors)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from freefall.audio import tts as tts_mod
from freefall.audio import tts_local
from freefall.audio.tts import TTS_SAMPLE_RATE_HZ, float32_to_pcm24k


def _pcm16_list(data: bytes) -> list[int]:
    return np.frombuffer(data, dtype="<i2").astype(int).tolist()


def test_float32_to_pcm24k_nan_and_inf_numpy_path():
    samples = np.array(
        [0.0, float("nan"), float("inf"), float("-inf"), 0.5, -0.5],
        dtype=np.float32,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pcm = float32_to_pcm24k(samples, TTS_SAMPLE_RATE_HZ)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert _pcm16_list(pcm) == [0, 0, 32767, -32767, 16384, -16384]


def test_float32_to_pcm24k_nan_and_inf_python_fallback_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tts_mod, "_import_numpy", lambda: None)
    samples = [0.0, float("nan"), float("inf"), float("-inf"), 0.5, -0.5]
    pcm = float32_to_pcm24k(samples, TTS_SAMPLE_RATE_HZ)
    assert _pcm16_list(pcm) == [0, 0, 32767, -32767, 16384, -16384]


def test_numpy_scalar_rates_recognized_and_booleans_rejected():
    audio = np.zeros(2205, dtype=np.float32)
    expected_22k_bytes = (2205 * TTS_SAMPLE_RATE_HZ // 22_050) * 2

    pcm_int64 = tts_local._audio_to_pcm24k(
        {"audio": audio, "sampling_rate": np.int64(22_050)}, sample_rate=24_000
    )
    assert len(pcm_int64) == expected_22k_bytes

    pcm_float32 = tts_local._audio_to_pcm24k(
        {"audio": audio, "sampling_rate": np.float32(22_050.0)}, sample_rate=24_000
    )
    assert len(pcm_float32) == expected_22k_bytes

    assert tts_local._extract_audio_rate((audio, np.int64(22_050)), 24_000) == (audio, 22_050)
    assert tts_local._extract_audio_rate((audio, True), 24_000) == (audio, 24_000)
    assert tts_local._extract_audio_rate((audio, False), 24_000) == (audio, 24_000)
    assert tts_local._extract_audio_rate((audio, np.float32(float("nan"))), 24_000) == (audio, 24_000)
    assert tts_local._extract_audio_rate((audio, np.float32(float("inf"))), 24_000) == (audio, 24_000)


class _FakeGradTensor:
    """Mimics a torch Tensor on CUDA / with requires_grad=True."""

    def __init__(self, data: list[float]) -> None:
        self._data = list(data)

    def __array__(self, dtype=None):
        raise RuntimeError("Can't call numpy() on Tensor that requires grad")

    def numpy(self):
        raise RuntimeError("Can't call numpy() on Tensor that requires grad")

    def detach(self):
        return _FakeCpuTensor(self._data)

    def tolist(self):
        return list(self._data)


class _FakeCpuTensor:
    def __init__(self, data: list[float]) -> None:
        self._data = list(data)

    def cpu(self):
        return np.asarray(self._data, dtype=np.float32)

    def tolist(self):
        return list(self._data)


class _FakeCudaOnlyArrayTensor:
    """No detach/cpu helpers; __array__ raises TypeError, but tolist() succeeds."""

    def __init__(self, data: list[float]) -> None:
        self._data = list(data)

    def __array__(self, dtype=None):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    def tolist(self):
        return list(self._data)


def test_cuda_and_requires_grad_fake_tensors_convert_cleanly():
    values = [0.0, 0.5, -0.5]
    expected = [0, 16384, -16384]

    grad_tensor = _FakeGradTensor(values)
    assert _pcm16_list(float32_to_pcm24k(grad_tensor, TTS_SAMPLE_RATE_HZ)) == expected
    assert _pcm16_list(tts_local._audio_to_pcm24k(grad_tensor, TTS_SAMPLE_RATE_HZ)) == expected

    cuda_tensor = _FakeCudaOnlyArrayTensor(values)
    assert _pcm16_list(float32_to_pcm24k(cuda_tensor, TTS_SAMPLE_RATE_HZ)) == expected
    assert _pcm16_list(tts_local._audio_to_pcm24k(cuda_tensor, TTS_SAMPLE_RATE_HZ)) == expected
