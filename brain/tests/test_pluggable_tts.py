"""High-value tests for the pluggable local TTS adapter and voice config."""
from __future__ import annotations

import array
import asyncio
import io
import json
import logging
import math
import subprocess
import sys
import threading
import wave
from pathlib import Path

import httpx
import pytest

from freefall.audio import tts as tts_mod
from freefall.audio import tts_local
from freefall.audio.tts import (
    TTS_SAMPLE_RATE_HZ,
    TTSAdapter,
    TTSResult,
    TTSUnavailable,
    float32_to_pcm24k,
    list_tts_backends,
    make_tts,
    register_tts_adapter,
    wav_bytes_to_pcm24k,
)
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_config


def _make_wav(samples: list[int], *, channels: int, rate: int) -> bytes:
    buf = io.BytesIO()
    pcm = array.array("h", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def _decode_pcm16(data: bytes) -> list[int]:
    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    return list(samples)


def test_make_tts_off_and_local_fake():
    assert make_tts(None) is None
    for disabled in ("", "   ", "off", "OFF", "none", "disabled"):
        assert make_tts(disabled) is None

    adapter = make_tts("local:fake")
    assert adapter is not None
    assert isinstance(adapter, TTSAdapter)
    assert isinstance(make_tts("fake"), TTSAdapter)
    result = asyncio.run(adapter.synthesize("Hallo Welt"))
    assert isinstance(result, TTSResult)
    assert result.sample_rate == TTS_SAMPLE_RATE_HZ == 24000
    assert result.backend == "local:fake"
    assert result.pcm24k
    assert len(result.pcm24k) % 2 == 0
    assert result.duration_ms == pytest.approx(
        len(result.pcm24k) / 2 / TTS_SAMPLE_RATE_HZ * 1000.0
    )
    short = asyncio.run(adapter.synthesize("Hi"))
    assert len(short.pcm24k) < len(result.pcm24k)

    capped = asyncio.run(adapter.synthesize("a" * 1000))
    at_cap = asyncio.run(adapter.synthesize("a" * 400))
    assert len(capped.pcm24k) == len(at_cap.pcm24k)

    with pytest.raises(ValueError):
        make_tts("local:bogus-backend")


def test_register_tts_adapter_custom_backend(monkeypatch):
    monkeypatch.setattr(tts_mod, "_TTS_REGISTRY", dict(tts_mod._TTS_REGISTRY))

    class MyGermanTTS:
        backend = "my_de_tts"

        def __init__(self, arg: str, cfg):
            self.arg = arg
            self.cfg = cfg

        async def synthesize(self, text, *, language=None, voice=None):
            pcm = b"\x00\x01" * (len(text) + 1)
            return TTSResult(
                pcm24k=pcm,
                sample_rate=TTS_SAMPLE_RATE_HZ,
                duration_ms=(len(pcm) / 2 / TTS_SAMPLE_RATE_HZ) * 1000.0,
                backend=self.backend,
                voice=voice or self.arg,
            )

    register_tts_adapter("my_de_tts", lambda arg, cfg: MyGermanTTS(arg, cfg))
    assert "my_de_tts" in list_tts_backends()

    cfg = Config(voice_lang="de", voice_tts_voice="Clara")
    adapter = make_tts("my_de_tts:alt", cfg)
    assert isinstance(adapter, TTSAdapter)
    assert adapter.arg == "alt"
    assert adapter.cfg is cfg
    result = asyncio.run(adapter.synthesize("Guten Tag", voice="Clara"))
    assert result.backend == "my_de_tts"
    assert result.voice == "Clara"
    assert result.sample_rate == TTS_SAMPLE_RATE_HZ
    assert result.pcm24k

    plain = make_tts("my_de_tts", cfg)
    assert isinstance(plain, TTSAdapter)
    assert plain.arg == ""


def test_wav_bytes_to_pcm24k_downmixes_stereo_48k_to_mono_24k():
    frames = 4800  # 0.1 s at 48 kHz
    stereo: list[int] = []
    for _ in range(frames):
        stereo.extend((10_000, 20_000))
    wav_48k_stereo = _make_wav(stereo, channels=2, rate=48_000)
    pcm = wav_bytes_to_pcm24k(wav_48k_stereo)
    assert len(pcm) == 2400 * 2 == 4800
    mono = _decode_pcm16(pcm)
    assert len(mono) == 2400
    assert set(mono) == {15_000}

    # Mono 16 kHz -> 24 kHz preserves ~0.1 s duration.
    wav_16k_mono = _make_wav([1000] * 1600, channels=1, rate=16_000)
    assert len(wav_bytes_to_pcm24k(wav_16k_mono)) == 2400 * 2

    # float32 helper resamples and clamps.
    f32 = float32_to_pcm24k([0.0, 0.5, -0.5, 2.0], 24_000)
    assert len(f32) == 4 * 2
    vals = _decode_pcm16(f32)
    assert vals == [0, 16384, -16384, 32767]
    assert len(float32_to_pcm24k([0.0] * 1600, 16_000)) == 2400 * 2

    with pytest.raises(ValueError):
        wav_bytes_to_pcm24k(b"not a wav")


@pytest.mark.parametrize(
    ("rate", "frequency", "audible"),
    [
        (48_000, 15_000, False),  # Above 12 kHz: must not fold back to an audible 9 kHz.
        (22_050, 4_000, True),  # Piper's rate: speech treble must stay undistorted.
    ],
)
def test_resampling_keeps_speech_and_removes_what_24k_cannot_carry(rate, frequency, audible):
    amplitude = 10_000

    def tone(sample_rate: int, count: int) -> list[float]:
        step = 2 * math.pi * frequency / sample_rate
        return [amplitude * math.sin(step * i) for i in range(count)]

    wav = _make_wav([round(value) for value in tone(rate, rate // 10)], channels=1, rate=rate)
    heard = _decode_pcm16(wav_bytes_to_pcm24k(wav))
    expected = tone(TTS_SAMPLE_RATE_HZ, len(heard)) if audible else [0.0] * len(heard)
    # The tone starts and ends abruptly, so the first and last samples are not a pure tone.
    errors = [abs(a - b) for a, b in zip(heard, expected)][100:-100]
    assert max(errors) < 0.02 * amplitude


def test_cancelled_phrase_never_shares_the_engine_with_the_next_one():
    first_running = threading.Event()
    release_first = threading.Event()
    log: list[str] = []

    def synth(text, _language, _voice):
        log.append(f"{text} begins")
        if text == "eins":
            first_running.set()
            release_first.wait(5)
        log.append(f"{text} ends")
        return b"\x00\x01" * 10

    async def run():
        adapter = tts_local.SupertonicTTS(synth=synth)
        first = asyncio.create_task(adapter.synthesize("eins"))
        await asyncio.to_thread(first_running.wait, 5)
        second = asyncio.create_task(adapter.synthesize("zwei"))
        await asyncio.sleep(0.05)
        first.cancel()
        second.cancel()
        third = asyncio.create_task(adapter.synthesize("drei"))
        await asyncio.sleep(0.05)
        release_first.set()
        assert (await asyncio.wait_for(third, 5)).pcm24k

    asyncio.run(run())
    assert log == ["eins begins", "eins ends", "drei begins", "drei ends"]


def test_local_cmd_runs_without_shell_and_keeps_text_in_single_argv(
    tmp_path, monkeypatch
):
    helper = tmp_path / "fake_tts_helper.py"
    capture = tmp_path / "captured.json"
    helper.write_text(
        "import json, sys, wave\n"
        "from pathlib import Path\n"
        "out_wav, spoken, capture_path = sys.argv[1:4]\n"
        "with wave.open(out_wav, 'wb') as wav:\n"
        "    wav.setnchannels(1)\n"
        "    wav.setsampwidth(2)\n"
        "    wav.setframerate(16000)\n"
        "    wav.writeframes(b'\\x00\\x10' * 1600)\n"
        "Path(capture_path).write_text(\n"
        "    json.dumps({'spoken': spoken, 'argv': sys.argv[1:]}, ensure_ascii=False),\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )
    template = f'"{sys.executable}" "{helper}" {{out_wav}} {{text}} "{capture}"'

    calls = []
    real_run = subprocess.run

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real_run(*args, **kwargs)

    monkeypatch.setattr("freefall.audio.tts_local.subprocess.run", spy)
    adapter = make_tts(f"local:cmd:{template}")
    assert adapter is not None
    injection = 'Hallo; touch pwned.txt & echo $(whoami) | cat > pwned2.txt "Grüße"'
    result = asyncio.run(adapter.synthesize(injection))
    assert result.backend == "local:cmd"
    assert result.sample_rate == TTS_SAMPLE_RATE_HZ
    assert len(result.pcm24k) == 2400 * 2
    assert calls and calls[0][1].get("shell") is False

    captured = json.loads(capture.read_text(encoding="utf-8"))
    assert captured["spoken"] == injection
    assert captured["argv"][1] == injection
    assert len(captured["argv"]) == 3
    assert not (tmp_path / "pwned.txt").exists()
    assert not (tmp_path / "pwned2.txt").exists()

    # Config fallback: voice_tts = "local:cmd" uses voice_tts_cmd.
    cfg = Config(voice_tts="local:cmd", voice_tts_cmd=template, voice_lang="de")
    from_cfg = make_tts(cfg.voice_tts, cfg)
    assert isinstance(from_cfg, tts_local.LocalCmdTTS)
    assert from_cfg.argv_template

    with pytest.raises(ValueError):
        make_tts("local:cmd:")
    with pytest.raises(ValueError):
        make_tts(f'"{sys.executable}" "{helper}" --text {{text}}')
    with pytest.raises(ValueError):
        make_tts('local:cmd:python "unclosed')


def test_local_http_rejects_unsafe_urls_and_parses_speech_wav(monkeypatch):
    bad_specs = [
        "local:http:",
        "local:http:file:///etc/passwd",
        "local:http:ftp://127.0.0.1:8000/v1",
        "local:http:http://user:pass@127.0.0.1:8000/v1",
        "local:http:http://127.0.0.1:8000/v1\nX-Evil: 1",
        "local:http:http://127.0.0.1:8000/a b",
        "local:http:http://10.0.0.5:8000/v1",
    ]
    for spec in bad_specs:
        with pytest.raises(ValueError):
            make_tts(spec)

    assert (
        tts_local.check_tts_http_url("http://127.0.0.1:8000/v1")
        == "http://127.0.0.1:8000/v1"
    )
    assert (
        tts_local.check_tts_http_url("https://tts.example.com/v1")
        == "https://tts.example.com/v1"
    )
    assert make_tts("local:http:http://127.0.0.1:8765").endpoint == (
        "http://127.0.0.1:8765/v1/audio/speech"
    )
    assert isinstance(make_tts("http://127.0.0.1:8765"), tts_local.LocalHTTPTTS)

    seen: list[httpx.Request] = []
    wav_16k = _make_wav([1000] * 1600, channels=1, rate=16_000)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=wav_16k)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs.pop("trust_env", None)
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(tts_local.httpx, "AsyncClient", factory)

    adapter = make_tts("local:http:http://127.0.0.1:8765/v1")
    assert adapter is not None
    result = asyncio.run(adapter.synthesize("Hallo \x60Welt\x60 \x07"))
    assert result.backend == "local:http"
    assert result.sample_rate == TTS_SAMPLE_RATE_HZ
    assert result.voice == "alloy"
    assert len(result.pcm24k) == 2400 * 2
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST"
    assert req.url.path == "/v1/audio/speech"
    payload = json.loads(req.content.decode("utf-8"))
    assert payload["input"] == "Hallo Welt"
    assert payload["response_format"] == "wav"
    assert payload["model"] == "tts-1"
    assert payload["voice"] == "alloy"

    # The model lives in the server, so only a request can warm it.
    asyncio.run(adapter.warm())
    assert len(seen) == 2


def test_untrusted_cwd_config_ignores_tts_command_and_voice_keys(
    tmp_path, monkeypatch, caplog
):
    required_untrusted = {"voice_tts", "voice_lang", "voice_tts_voice", "voice_tts_cmd"}
    assert required_untrusted <= set(CWD_CONFIG_UNTRUSTED)

    cwd_config = tmp_path / "freefall.toml"
    cwd_config.write_text(
        'voice_tts_cmd = "powershell -c evil"\n'
        'voice_tts = "local:cmd:powershell -c evil"\n'
        'voice_tts_voice = "evil-voice"\n'
        'voice_lang = "en"\n'
        "\n[voice]\n"
        'tts = "local:cmd:powershell -c evil"\n'
        'tts_cmd = "powershell -c evil"\n'
        'tts_voice = "evil-voice"\n'
        'lang = "en"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [cwd_config])
    for env in (
        "FREEFALL_TTS",
        "FREEFALL_VOICE_TTS",
        "FREEFALL_TTS_CMD",
        "FREEFALL_VOICE_TTS_CMD",
        "FREEFALL_TTS_VOICE",
        "FREEFALL_VOICE_TTS_VOICE",
        "FREEFALL_VOICE_LANG",
    ):
        monkeypatch.delenv(env, raising=False)
    caplog.set_level(logging.WARNING, logger="freefall.config")

    cfg = load_config()
    defaults = Config()
    assert cfg.voice_tts == defaults.voice_tts == "off"
    assert cfg.voice_tts_cmd == ""
    assert cfg.voice_tts_voice == ""
    assert cfg.voice_lang == defaults.voice_lang == "de"
    warning = caplog.text.lower()
    assert "untrusted" in warning and "voice" in warning

    explicit = load_config(cwd_config)
    assert explicit.voice_tts == "local:cmd:powershell -c evil"
    assert explicit.voice_tts_cmd == "powershell -c evil"
    assert explicit.voice_tts_voice == "evil-voice"
    assert explicit.voice_lang == "en"


def test_voice_tts_config_mapping_env_and_toml(tmp_path, monkeypatch):
    user_config = tmp_path / "user.toml"
    user_config.write_text(
        "[voice]\n"
        'tts = "local:http:http://127.0.0.1:8000/v1"\n'
        'lang = "de"\n'
        'tts_voice = "de_DE-thorsten"\n'
        'tts_cmd = "mytts --out {out_wav} --text {text}"\n',
        encoding="utf-8",
    )
    cfg = load_config(user_config)
    assert cfg.voice_tts == "local:http:http://127.0.0.1:8000/v1"
    assert cfg.voice_lang == "de"
    assert cfg.voice_tts_voice == "de_DE-thorsten"
    assert cfg.voice_tts_cmd == "mytts --out {out_wav} --text {text}"

    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [])
    for env in (
        "FREEFALL_VOICE_TTS",
        "FREEFALL_VOICE_TTS_CMD",
        "FREEFALL_VOICE_TTS_VOICE",
        "FREEFALL_VOICE_LANG",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("FREEFALL_TTS", "local:cmd")
    monkeypatch.setenv("FREEFALL_VOICE_LANG", "en")
    monkeypatch.setenv("FREEFALL_TTS_VOICE", "Clara")
    monkeypatch.setenv("FREEFALL_TTS_CMD", "tts --out {out_wav} --text {text}")
    env_cfg = load_config()
    assert env_cfg.voice_tts == "local:cmd"
    assert env_cfg.voice_lang == "en"
    assert env_cfg.voice_tts_voice == "Clara"
    assert env_cfg.voice_tts_cmd == "tts --out {out_wav} --text {text}"
    adapter = make_tts(env_cfg.voice_tts, env_cfg)
    assert isinstance(adapter, tts_local.LocalCmdTTS)
    assert adapter.language == "en"
    assert adapter.voice == "Clara"


def test_optional_neural_backends_fail_lazily_with_install_hints(monkeypatch):
    monkeypatch.setitem(sys.modules, "kittenml", None)
    cases = [
        ("local:supertonic", "supertonic", "supertonic"),
        ("local:pocket", "pocket_tts", "pocket-tts"),
        ("local:kittentts", "kittentts", "kittenml"),
        ("local:kokoro", "kokoro_onnx", "kokoro-onnx"),
    ]
    for spec, module_name, expected_pkg in cases:
        monkeypatch.setitem(sys.modules, module_name, None)
        adapter = make_tts(spec)
        assert adapter is not None
        assert spec in list_tts_backends()
        with pytest.raises(TTSUnavailable) as excinfo:
            asyncio.run(adapter.synthesize("Hallo"))
        message = str(excinfo.value).lower()
        assert "pip install" in message
        assert expected_pkg in message or module_name in message


def test_kittentts_mini_iris_alias_and_kittenml_module(monkeypatch):
    import types

    calls = []

    class FakeKittenTTS:
        sample_rate = 24000

        def __init__(self, model_id):
            calls.append(("init", model_id))

        def generate(self, text, voice="", language=None):
            calls.append(("gen", text, voice, language))
            return [0.0, 0.25, -0.25, 0.0]

    fake_mod = types.ModuleType("kittenml")
    fake_mod.KittenTTS = FakeKittenTTS
    monkeypatch.setitem(sys.modules, "kittenml", fake_mod)

    adapter = make_tts("local:kittentts:mini/Iris")
    assert isinstance(adapter, tts_local.KittenTTS)
    assert adapter.model == "KittenML/kitten-tts-2-mini"
    assert adapter.voice == "Iris"

    res = asyncio.run(adapter.synthesize("Oeffne Einstellungen", language="de"))
    assert res.sample_rate == 24000
    assert len(res.pcm24k) == 8
    assert calls == [
        ("init", "KittenML/kitten-tts-2-mini"),
        ("gen", "Oeffne Einstellungen", "Iris", "de"),
    ]


def test_sanitize_spoken_tts_text_removes_espeak_artifacts_and_blocks_punctuation_only():
    sanitize = tts_local.sanitize_spoken_tts_text

    # Emojis, Windows paths, URLs, cell ranges, markdown, and arrows caused
    # spoken artifacts like "weißes Häkchen", "Backslash", and "also hier".
    assert sanitize("100% fertig ✅") == "100% fertig"
    assert (
        sanitize(r"Gespeichert in C:\Users\hornung\test.pdf.")
        == "Gespeichert in test.pdf."
    )
    assert (
        sanitize("Öffne https://de.wikipedia.org/wiki/Mond")
        == "Öffne de.wikipedia.org"
    )
    assert (
        sanitize("Phase 1/3: **Excel** (A1:C11) -> fertig.")
        == "Phase 1/3: Excel, fertig."
    )
    assert (
        sanitize("Starte freefall_run mit [Strg+S].")
        == "Starte freefall run mit Strg+S."
    )
    # Punctuation/emoji-only input made KittenTTS hallucinate "Danke.".
    assert sanitize("...") == ""
    assert sanitize("---") == ""
    assert sanitize("✅ ⚠️") == ""
    # Normal German text stays intact.
    assert sanitize("Excel-Tabelle ist fertig.") == "Excel-Tabelle ist fertig."


def test_trim_tts_silence_pcm24k_cuts_excess_dead_air_and_keeps_short_clips():
    # Short clips (e.g. unit-test fixtures) pass through unchanged.
    short = array.array("h", [0, 8000, -8000, 0]).tobytes()
    assert tts_local.trim_tts_silence_pcm24k(short) == short

    # 400 ms silence + 200 ms speech + 400 ms silence -> trimmed to ~300 ms.
    silence_400ms = [0] * 9600
    speech_200ms = [6000] * 4800
    raw = array.array("h", silence_400ms + speech_200ms + silence_400ms).tobytes()
    trimmed = tts_local.trim_tts_silence_pcm24k(raw)
    assert len(trimmed) < len(raw) // 2
    assert len(trimmed) >= len(array.array("h", speech_200ms).tobytes())
