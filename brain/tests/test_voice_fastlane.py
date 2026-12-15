"""Phase 5A voice: local CPU STT, PTT/VAD, fast-lane parser and router."""
from __future__ import annotations

import array
import asyncio
import math
import sys
import time

import pytest

from freefall.audio import stt_local
from freefall.audio.stt_local import (
    COHERE_NANO_MODEL,
    CohereNanoSTT,
    FasterWhisperSTT,
    LocalFakeSTT,
    LocalSTTUnavailable,
    make_local_stt,
)
from freefall.voice import (
    FastLaneMatch,
    PTTStateMachine,
    VoiceRouter,
    is_barge_in_stop,
    is_risky_utterance,
    parse_fastlane,
)


def _tone(ms: int = 100, rate: int = 16000, amp: float = 0.3) -> bytes:
    count = int(rate * ms / 1000)
    samples = array.array(
        "h",
        (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(count)),
    )
    return samples.tobytes()


def _silence(ms: int = 100, rate: int = 16000) -> bytes:
    return b"\0" * (int(rate * ms / 1000) * 2)


def test_fastlane_risky_verbs_never_parse():
    risky = [
        "Klick auf Senden",
        "Lösche die Datei",
        "Delete everything",
        "Herunterfahren",
        "Kauf das",
        "Abschicken",
        "Submit form",
        "Entferne alles",
        "Formatieren",
        "Bestelle eine Pizza",
        "Bezahle die Rechnung",
        "Reboot now",
        "Restart",
        "Sperren",
        "Lock screen",
        "Melde mich ab",
        "Klick auf Melde dich ab",
        "Fahre den PC herunter",
        "Sign out",
        "Uninstall app",
        "Deinstalliere alles",
        "Neustarten",
        "Shutdown",
        "Send it",
        "Remove the file",
        "Purchase now",
        "Pay now",
    ]
    for utterance in risky:
        assert is_risky_utterance(utterance) is True, utterance
        assert parse_fastlane(utterance) is None, utterance


def test_fastlane_benign_german_english_commands():
    clicked = parse_fastlane("Klick auf Speichern.")
    assert isinstance(clicked, FastLaneMatch)
    assert clicked.kind == "act"
    assert clicked.lines == ['click ui:"Speichern"', "wait_settle 120 800"]
    assert clicked.fallback_lines == ['click text:"Speichern"', "wait_settle 120 800"]

    quoted = parse_fastlane('klicke auf "Übernehmen"!')
    assert quoted is not None and quoted.target == "Übernehmen"
    assert quoted.lines == ['click ui:"Übernehmen"', "wait_settle 120 800"]

    typed = parse_fastlane("Schreib Hallo Welt")
    assert typed is not None and typed.lines == ["type Hallo Welt"]
    assert parse_fastlane("Schreibe Hallo Welt").lines == ["type Hallo Welt"]
    assert parse_fastlane("type Hello World").lines == ["type Hello World"]

    assert parse_fastlane("Scroll runter").lines == ["scroll 0 -5"]
    assert parse_fastlane("runter scrollen").lines == ["scroll 0 -5"]
    assert parse_fastlane("scroll down").lines == ["scroll 0 -5"]
    assert parse_fastlane("Scroll hoch").lines == ["scroll 0 5"]
    assert parse_fastlane("hoch scrollen").lines == ["scroll 0 5"]
    assert parse_fastlane("scroll up").lines == ["scroll 0 5"]

    assert parse_fastlane("enter").lines == ["press return"]
    assert parse_fastlane("Bestätigen").lines == ["press return"]
    assert parse_fastlane("escape").lines == ["press escape"]
    assert parse_fastlane("zurück").lines == ["press alt+left"]
    assert parse_fastlane("back").lines == ["press alt+left"]
    assert parse_fastlane("kopieren").lines == ["press ctrl+c"]
    assert parse_fastlane("copy").lines == ["press ctrl+c"]
    assert parse_fastlane("einfügen").lines == ["press ctrl+v"]
    assert parse_fastlane("paste").lines == ["press ctrl+v"]
    assert parse_fastlane("rückgängig").lines == ["press ctrl+z"]
    assert parse_fastlane("undo").lines == ["press ctrl+z"]

    opened = parse_fastlane("Öffne Chrome")
    assert opened is not None
    assert (opened.kind, opened.op, opened.target) == ("window", "launch", "Chrome")
    mach = parse_fastlane("Mach Visual Studio Code auf")
    assert mach is not None and mach.target == "Visual Studio Code"
    assert parse_fastlane("open Notepad").target == "Notepad"

    pip_open = parse_fastlane("In PiP öffnen")
    assert pip_open is not None
    assert (pip_open.kind, pip_open.op) == ("workspace", "pip_open")
    assert parse_fastlane("open pip").op == "pip_open"
    assert parse_fastlane("Pip schließen").op == "pip_close"
    assert parse_fastlane("close pip").op == "pip_close"
    assert parse_fastlane("unpark").op == "unpark"
    assert parse_fastlane("zurückholen").op == "unpark"

    for word in ("Stopp", "Stop!", "halt", "Abbrechen", "Cancel", "Aufhören"):
        stop = parse_fastlane(word)
        assert stop is not None and stop.kind == "stop", word

    complex_utterance = "Öffne Chrome, such nach Wetter und kopier die Temperatur"
    assert parse_fastlane(complex_utterance) is None
    assert parse_fastlane("Klick auf") is None
    assert parse_fastlane("") is None


def test_local_stt_factory_fake_and_offload():
    async def _run():
        fake = make_local_stt("local:fake:Hello")
        assert isinstance(fake, LocalFakeSTT)
        assert fake.name == "local:fake"
        assert await fake.transcribe(b"\0\0" * 160) == "Hello"

        stt = LocalFakeSTT(["eins", "zwei"], latency_ms=12)
        assert await stt.warm() is None
        assert await stt.transcribe(b"\0\0" * 160, sample_rate=8000, language="de") == "eins"
        assert stt.last_sample_rate == 8000 and stt.last_language == "de"
        assert stt.last_transcribe_ms >= 5
        assert await stt.transcribe(b"\0\0" * 160, 24000) == "zwei"
        assert stt.last_sample_rate == 24000
        assert await stt.transcribe(b"\0\0" * 160) == "zwei"
        assert stt.calls == 3
        await stt.close()

        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            for _ in range(6):
                await asyncio.sleep(0.01)
                ticks += 1

        slow = LocalFakeSTT("ok", latency_ms=80)
        tick_task = asyncio.create_task(ticker())
        assert await slow.transcribe(_silence(10), sample_rate=16000) == "ok"
        assert ticks >= 1  # event loop kept running while the worker thread slept
        await tick_task
        assert slow.last_transcribe_ms >= 50

        whisper = make_local_stt("local:faster-whisper")
        assert isinstance(whisper, FasterWhisperSTT)
        assert whisper.model == "small" and whisper.device == "cpu" and whisper.compute_type == "int8"
        assert make_local_stt("local:faster-whisper:distil-large-v3").model == "distil-large-v3"
        cohere = make_local_stt("local:cohere-nano")
        assert isinstance(cohere, CohereNanoSTT)
        assert cohere.device == "cpu" and cohere.transcript_mode == "clean"
        assert cohere.name == "local:cohere-nano"
        with pytest.raises(ValueError):
            make_local_stt("local:unknown")
        with pytest.raises(ValueError):
            make_local_stt("openai:gpt-4o-mini-transcribe")

    asyncio.run(_run())


def test_local_stt_unavailable_runtime_messages(monkeypatch):
    monkeypatch.delenv("FREEFALL_COHERE_MODEL_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)

    async def _run():
        whisper = FasterWhisperSTT()
        assert whisper.device == "cpu" and whisper.compute_type == "int8"
        with pytest.raises(LocalSTTUnavailable) as whisper_error:
            await whisper.warm()
        whisper_message = str(whisper_error.value)
        assert "pip install faster-whisper" in whisper_message
        assert "no GPU or cloud key" in whisper_message

        cohere = CohereNanoSTT()
        assert cohere.device == "cpu" and cohere.transcript_mode == "clean"
        with pytest.raises(LocalSTTUnavailable) as cohere_error:
            await cohere.warm()
        cohere_message = str(cohere_error.value)
        assert "pip install transformers torch" in cohere_message
        assert "huggingface-cli download" in cohere_message
        assert COHERE_NANO_MODEL in cohere_message

    asyncio.run(_run())


def test_local_stt_injected_loaders_and_clean_transcript_mode(monkeypatch):
    async def _run():
        seen: list[tuple[int, int, str | None]] = []

        def backend_loader():
            def backend(pcm: bytes, rate: int, language: str | None) -> str:
                seen.append((len(pcm), rate, language))
                return "  Hallo Welt  "

            return backend

        whisper = FasterWhisperSTT("small", loader=backend_loader, language="english")
        assert await whisper.transcribe(b"\0\0" * 100, sample_rate=24000, language="deutsch") == "Hallo Welt"
        assert seen == [(200, 24000, "de")]
        await whisper.warm()
        assert len(seen) == 1  # warm() loaded once; transcribe reused the cached backend

        class FakeProcessor:
            def __call__(self, audio, sampling_rate, return_tensors):
                assert sampling_rate == 16000 and return_tensors == "pt"
                return {"input_features": [audio]}

            def batch_decode(self, tokens, skip_special_tokens=True):
                return ["Hallo von Cohere"]

        class FakeModel:
            def __init__(self):
                self.kwargs: dict | None = None

            def generate(self, **kwargs):
                self.kwargs = kwargs
                return [[1, 2, 3]]

        fake_model = FakeModel()
        calls = 0

        def cohere_loader():
            nonlocal calls
            calls += 1
            return FakeProcessor(), fake_model

        monkeypatch.setattr(
            stt_local,
            "_pcm16_to_float32",
            lambda pcm, rate, target_rate=16000: [0.0],
        )
        cohere = CohereNanoSTT(loader=cohere_loader, language="de")
        assert await cohere.warm() is None
        text = await cohere.transcribe(b"\0\0" * 160, sample_rate=16000)
        assert text == "Hallo von Cohere"
        assert calls == 1
        assert fake_model.kwargs is not None
        assert fake_model.kwargs["transcript_mode"] == "clean"
        assert fake_model.kwargs["language"] == "de"
        assert cohere.last_transcribe_ms >= 0.0
        await cohere.close()
        assert cohere._loaded is False

    asyncio.run(_run())


def test_ptt_hold_release_zero_hangover_and_barge_in():
    states: list[str] = []
    ptt = PTTStateMachine(mode="ptt", on_state_change=states.append)
    assert ptt.state == "idle"
    assert ptt.hangover_ms == 0

    pcm = _tone(120)
    assert ptt.key_down() is True
    assert ptt.state == "recording"
    assert ptt.push_audio(pcm) is None
    ended = ptt.key_up()  # no silence required: 0 ms VAD hangover
    assert ended == pcm
    assert ptt.state == "transcribing"
    assert states == ["recording", "transcribing"]

    ptt.finish()
    assert ptt.state == "idle"
    assert ptt.key_down() is True
    assert ptt.key_up() is None  # empty hold is discarded
    assert ptt.state == "idle"

    ptt.set_mode("off")
    assert ptt.key_down() is False
    assert ptt.push_audio(pcm) is None
    assert ptt.state == "idle"
    with pytest.raises(ValueError):
        PTTStateMachine(mode="bogus")

    for text in ("Stopp", "stop", "Halt!", "Abbrechen.", "Cancel", "Aufhören"):
        assert is_barge_in_stop(text) is True, text
    for text in ("nicht stoppen", "Open Chrome", ""):
        assert is_barge_in_stop(text) is False, text


def test_ptt_hands_free_vad_speech_to_silence():
    states: list[str] = []
    ptt = PTTStateMachine(
        mode="hands_free",
        silence_ms=350,
        onset_ms=90,
        speech_threshold_db=-45.0,
        on_state_change=states.append,
    )
    assert ptt.state == "armed"
    assert ptt.silence_ms == 350
    assert ptt.hangover_ms == 350

    assert ptt.push_audio(_silence(100)) is None
    assert ptt.state == "armed"

    speech = _tone(100)
    assert ptt.push_audio(speech) is None
    assert ptt.state == "recording"

    for _ in range(3):  # 300 ms of silence is below the 350 ms hangover
        assert ptt.push_audio(_silence(100)) is None
    assert ptt.state == "recording"

    utterance = ptt.push_audio(_silence(100))  # crosses 350 ms
    assert utterance is not None
    assert speech in utterance
    assert ptt.state == "transcribing"
    assert states == ["recording", "transcribing"]
    assert ptt.buffered_pcm == b""
    ptt.finish()
    assert ptt.state == "armed"


class _RecordingExecutor:
    def __init__(self) -> None:
        self.actions: list[tuple] = []
        self.stops = 0

    async def act(self, lines, *, fallback_lines=None):
        self.actions.append(("act", list(lines), list(fallback_lines or [])))
        return {"ok": True}

    async def window(self, op, *, target=None):
        self.actions.append(("window", op, target))
        return {"ok": True}

    async def workspace(self, op, *, target=None):
        self.actions.append(("workspace", op, target))
        return {"ok": True}

    async def stop(self):
        self.stops += 1
        return {"stopped": True}


class _FakeReflex:
    def __init__(self, plan=None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._plan = ["say planned"] if plan is None else plan

    async def plan(self, utterance: str, ctx: dict):
        self.calls.append((utterance, dict(ctx)))
        return self._plan


def test_router_fastlane_zero_llm_reflex_dictate_and_timings():
    async def _run():
        executor = _RecordingExecutor()
        reflex = _FakeReflex()
        states: list[str] = []
        stt = LocalFakeSTT("Klick auf Speichern", latency_ms=15)
        router = VoiceRouter(
            stt,
            reflex_brain=reflex,
            executor=executor,
            context={"window": "Editor"},
            on_state_change=states.append,
        )

        result = await router.process_audio(b"\0\0" * 160, sample_rate=16000)
        assert result.kind == "fastlane"
        assert result.match is not None and result.match.kind == "act"
        assert result.lines == ['click ui:"Speichern"', "wait_settle 120 800"]
        assert result.fallback_lines == ['click text:"Speichern"', "wait_settle 120 800"]
        assert result.executed is True
        assert executor.actions == [("act", result.lines, result.fallback_lines)]
        assert reflex.calls == []  # zero LLM tokens for the fast lane
        assert set(result.timings) == {"stt_ms", "route_ms", "exec_ms", "total_ms"}
        assert all(value >= 0 for value in result.timings.values())
        assert result.timings["stt_ms"] >= 10
        assert result.timings["total_ms"] >= result.timings["stt_ms"]
        assert router.timings == result.timings
        assert states == ["transcribing", "acting", "idle"]
        assert router.ledger[-1]["kind"] == "fastlane"

        complex_text = "Öffne Chrome, such nach Wetter und kopier die Temperatur"
        second = await router.route_transcript(complex_text, ctx={"app": "Chrome"})
        assert second.kind == "reflex"
        assert len(reflex.calls) == 1
        assert reflex.calls[0] == (complex_text, {"window": "Editor", "app": "Chrome"})
        assert second.lines == ["say planned"]
        assert executor.actions[-1] == ("act", ["say planned"], [])
        assert second.timings["stt_ms"] == 0.0
        assert set(second.timings) == {"stt_ms", "route_ms", "exec_ms", "total_ms"}

        opened = await router.route_transcript("Öffne Chrome")
        assert opened.kind == "fastlane" and opened.op == "launch"
        assert executor.actions[-1] == ("window", "launch", "Chrome")

        pip = await router.route_transcript("In PiP öffnen")
        assert pip.kind == "fastlane" and pip.op == "pip_open"
        assert executor.actions[-1] == ("workspace", "pip_open", None)
        assert len(reflex.calls) == 1

        router.set_mode("dictate_to_chat")
        dictated = await router.route_transcript("Klick auf Speichern")
        assert dictated.kind == "dictate"
        assert dictated.lines == ["type Klick auf Speichern"]
        assert executor.actions[-1] == ("act", ["type Klick auf Speichern"], [])
        assert len(reflex.calls) == 1
        await router.close()

    asyncio.run(_run())


def test_router_ptt_audio_flow_handoff_ledger_and_stop_barge_in():
    async def _run_audio_and_handoff():
        executor = _RecordingExecutor()
        ledger: list[dict] = []
        router = VoiceRouter(LocalFakeSTT("Scroll runter"), executor=executor, ledger=ledger)
        assert router.key_down() is True
        assert await router.push_audio(_tone(80)) is None
        result = await router.key_up()
        assert result is not None and result.kind == "fastlane"
        assert result.lines == ["scroll 0 -5"]
        assert executor.actions[-1] == ("act", ["scroll 0 -5"], [])
        assert router.state == "idle"

        text = "Öffne Chrome, such nach Wetter und kopier die Temperatur"
        handoff = await router.route_transcript(text, ctx={"app": "Chrome"})
        assert handoff.kind == "handoff"
        assert handoff.reason == "no_fastlane_match"
        assert router.state == "handed_off"
        assert ledger[-1]["kind"] == "handoff"
        assert ledger[-1]["utterance"] == text
        assert ledger[-1]["context"] == {"app": "Chrome"}
        assert handoff.handoff == ledger[-1]
        assert set(ledger[-1]["timings"]) == {"stt_ms", "route_ms", "exec_ms", "total_ms"}

        stopped = await router.route_transcript("Stopp!")
        assert stopped.kind == "stop" and stopped.barge_in is True
        assert router.state == "idle"
        assert executor.stops == 1
        assert ledger[-1]["kind"] == "stop"
        await router.close()

    asyncio.run(_run_audio_and_handoff())

    async def _run_preempt():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class SlowReflex:
            async def plan(self, utterance: str, ctx: dict):
                started.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                return []

        router = VoiceRouter(LocalFakeSTT(), reflex_brain=SlowReflex())
        task = asyncio.create_task(router.route_transcript("Mach bitte etwas Komplexes"))
        await asyncio.wait_for(started.wait(), 1.0)
        began = time.perf_counter()
        stop = await router.route_transcript("Stopp")
        elapsed = time.perf_counter() - began
        assert stop.kind == "stop" and stop.barge_in is True
        assert elapsed < 0.5
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        assert router.state == "idle"
        await router.close()

    asyncio.run(_run_preempt())
