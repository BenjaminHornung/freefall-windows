"""High-value offline tests for W4-4 Python TTS, resampler, phrase splitter, and voice bridge."""
from __future__ import annotations

import asyncio
import json
import math
import sys
import time

import numpy as np
import pytest

from freefall.audio import tts as tts_mod
from freefall.audio import tts_local
from freefall.audio.tts import (
    TTS_SAMPLE_RATE_HZ,
    _resample_pcm16_mono,
    _resample_pcm16_mono_numpy,
    float32_to_pcm24k,
)
from freefall.server.session import _split_tts_phrases
from freefall.server.voice_bridge import (
    CmdVoiceBridge,
    VoiceSubscriberBus,
    VoiceUtterance,
)


def _decode_pcm16_array(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2")


def test_audio_to_pcm24k_dict_numpy_and_sampling_rate():
    # HF pipeline dict with numpy ndarray + sampling_rate must neither raise
    # ambiguous truth ValueError nor treat 22.05 kHz audio as 24 kHz.
    silence = np.zeros(2400, dtype=np.float32)
    pcm = tts_local._audio_to_pcm24k({"audio": silence, "sampling_rate": 22_050})
    expected_samples = 2400 * TTS_SAMPLE_RATE_HZ // 22_050
    assert len(pcm) == expected_samples * 2

    # Verify pitch/duration matches 22.05 kHz -> 24 kHz resampling on a 1 kHz tone.
    n = 2205
    t_src = np.arange(n, dtype=np.float32) / 22_050.0
    wave_src = (0.5 * np.sin(2.0 * math.pi * 1000.0 * t_src)).astype(np.float32)
    pcm_tone = tts_local._audio_to_pcm24k({"audio": wave_src, "sampling_rate": 22_050})
    got = _decode_pcm16_array(pcm_tone).astype(np.float64)
    t_dst = np.arange(got.size, dtype=np.float64) / TTS_SAMPLE_RATE_HZ
    expected = 0.5 * 32767.0 * np.sin(2.0 * math.pi * 1000.0 * t_dst)
    assert np.max(np.abs(got[80:-80] - expected[80:-80])) < 300.0

    # Invalid sampling_rate falls back to default sample_rate rather than crashing.
    pcm_fallback = tts_local._audio_to_pcm24k(
        {"audio": np.zeros(1600, dtype=np.float32), "sampling_rate": float("nan")},
        sample_rate=16_000,
    )
    assert len(pcm_fallback) == (1600 * TTS_SAMPLE_RATE_HZ // 16_000) * 2

    pcm_invalid_high = tts_local._audio_to_pcm24k(
        {"audio": np.zeros(1600, dtype=np.float32), "sampling_rate": 999_999, "sr": 16_000},
        sample_rate=24_000,
    )
    assert len(pcm_invalid_high) == (1600 * TTS_SAMPLE_RATE_HZ // 16_000) * 2


def test_audio_to_pcm24k_dict_empty_numpy_does_not_fall_through_to_wav():
    # Empty numpy array is not None, so dict lookup must stop at "audio".
    pcm = tts_local._audio_to_pcm24k(
        {"audio": np.zeros(0, dtype=np.float32), "wav": b"should_not_use"}
    )
    assert pcm == b""


@pytest.mark.parametrize("src_rate", [22_050, 44_100, 48_000])
@pytest.mark.parametrize("signal_kind", ["sine", "chirp"])
def test_numpy_resampler_matches_python_reference_within_one_lsb(
    src_rate: int, signal_kind: str, monkeypatch: pytest.MonkeyPatch
):
    count = src_rate // 20  # 50 ms
    t = np.arange(count, dtype=np.float64) / src_rate
    if signal_kind == "sine":
        wave = 0.6 * np.sin(2.0 * math.pi * 1_234.0 * t)
    else:
        # Linear chirp from 200 Hz to 10 kHz over 50 ms.
        f0, f1 = 200.0, 10_000.0
        duration = count / src_rate
        phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / duration)
        wave = 0.6 * np.sin(phase)

    wave_f32 = wave.astype(np.float32)
    pcm16_ref_in = [
        max(-32768, min(32767, int(round(max(-1.0, min(1.0, float(v))) * 32767.0))))
        for v in wave_f32
    ]
    py_out = np.asarray(_resample_pcm16_mono(pcm16_ref_in, src_rate), dtype=np.int32)
    np_out = _resample_pcm16_mono_numpy(
        np.asarray(pcm16_ref_in, dtype=np.int16), src_rate, np
    ).astype(np.int32)
    assert np_out.shape == py_out.shape
    assert int(np.max(np.abs(np_out - py_out))) <= 1

    # Full float32_to_pcm24k fast path matches pure-Python fallback within 1 LSB.
    fast_bytes = float32_to_pcm24k(wave_f32, src_rate)
    monkeypatch.setattr(tts_mod, "_import_numpy", lambda: None)
    slow_bytes = float32_to_pcm24k(wave_f32.tolist(), src_rate)
    fast_arr = _decode_pcm16_array(fast_bytes).astype(np.int32)
    slow_arr = _decode_pcm16_array(slow_bytes).astype(np.int32)
    assert fast_arr.shape == slow_arr.shape
    assert int(np.max(np.abs(fast_arr - slow_arr))) <= 1


def test_numpy_resampler_3s_44k1_under_20ms():
    src_rate = 44_100
    n = src_rate * 3
    t = np.arange(n, dtype=np.float32) / src_rate
    wave = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    # Warm up NumPy dispatch/caches once, then measure median of 5 runs.
    out = float32_to_pcm24k(wave, src_rate)
    assert len(out) == (n * TTS_SAMPLE_RATE_HZ // src_rate) * 2

    timings_ms: list[float] = []
    for _ in range(5):
        start = time.perf_counter()
        float32_to_pcm24k(wave, src_rate)
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    timings_ms.sort()
    median_ms = timings_ms[len(timings_ms) // 2]
    assert median_ms < 20.0, f"expected < 20 ms for 3 s @ 44.1 kHz, got {median_ms:.2f} ms"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Please check the examples e.g. the first sheet. Next step starts now.",
            ["Please check the examples e.g. the first sheet.", "Next step starts now."],
        ),
        (
            "Use the active file i.e. the workbook open right now. Save it afterwards.",
            ["Use the active file i.e. the workbook open right now.", "Save it afterwards."],
        ),
        (
            "Export charts, tables, etc. to the report folder. Done with export.",
            ["Export charts, tables, etc. to the report folder.", "Done with export."],
        ),
        (
            "Bitte pruefen Sie ggf. die letzte Spalte noch einmal. Danach weiter.",
            ["Bitte pruefen Sie ggf. die letzte Spalte noch einmal.", "Danach weiter."],
        ),
        (
            "Good morning Mr. Miller, your report is ready. Please review it.",
            ["Good morning Mr. Miller, your report is ready.", "Please review it."],
        ),
        (
            "The final value is 3.14 euros in total. Thank you for waiting.",
            ["The final value is 3.14 euros in total.", "Thank you for waiting."],
        ),
    ],
)
def test_split_tts_phrases_preserves_abbreviations_and_decimals(
    text: str, expected: list[str]
):
    assert _split_tts_phrases(text) == expected


def test_cmd_voice_bridge_single_pass_placeholder_substitution(tmp_path):
    async def _run():
        out_file = tmp_path / "argv.json"
        helper = tmp_path / "capture_argv.py"
        helper.write_text(
            "import json, sys\n"
            f"open({str(out_file)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        template = (
            f'"{sys.executable}" "{helper}" '
            "--text {text} --target {target} --mode {mode} --id {id}"
        )
        bridge = CmdVoiceBridge(template)
        spoken = "Sag mal {target} und {mode} sowie {id} bitte"
        utterance = VoiceUtterance.create(spoken, mode="interrupt", stop=True)
        res = await bridge.deliver(utterance, target="REAL_TARGET_42")
        assert res.delivered is True
        argv = json.loads(out_file.read_text(encoding="utf-8"))
        assert argv == [
            "--text",
            spoken,
            "--target",
            "REAL_TARGET_42",
            "--mode",
            "interrupt",
            "--id",
            utterance.id,
        ]

    asyncio.run(_run())


def test_voice_subscriber_cancelled_wait_removes_ack_waiter():
    async def _run():
        sent = asyncio.Event()

        class _NeverAckWS:
            async def send(self, _payload: str) -> None:
                sent.set()

        bus = VoiceSubscriberBus()
        sub_id = bus.register_ws(_NeverAckWS(), host="pi", target="t1")
        sub = bus._subscribers[sub_id]
        utterance = VoiceUtterance.create("Warte auf Bestaetigung")

        task = asyncio.create_task(bus.deliver(utterance, target="t1", ack_timeout_s=10.0))
        await asyncio.wait_for(sent.wait(), timeout=2.0)
        assert utterance.id in sub.ack_waiters

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sub.ack_waiters == {}

    asyncio.run(_run())
