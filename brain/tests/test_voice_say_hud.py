"""V1-C voice/HUD/TTS regression tests: say tool, narration, PCM24k frames."""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace

import pytest

from freefall.audio.tts_local import SupertonicTTS
from freefall.config import Config
from freefall.mcp import build
from freefall.server.session import (
    CHUNK_BYTES,
    Session,
    _summarize_narration,
    encode_voice_pcm24k_frame,
)


class FakeWS:
    """Capture JSON events and binary media frames without a network socket."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.binary: list[bytes] = []

    async def send(self, data) -> None:
        if isinstance(data, (bytes, bytearray, memoryview)):
            self.binary.append(bytes(data))
            return
        self.events.append(json.loads(str(data)))

    async def send_bytes(self, data: bytes) -> None:
        self.binary.append(bytes(data))


class FakeTTS:
    def __init__(self, pcm: bytes = b"", *, gate: asyncio.Event | None = None) -> None:
        self.pcm = pcm
        self.gate = gate
        self.calls: list[dict] = []

    async def synthesize(self, text: str, *, language=None, voice=None):
        self.calls.append({"text": text, "language": language, "voice": voice})
        if self.gate is not None:
            await self.gate.wait()
        return SimpleNamespace(pcm24k=self.pcm)


class WireWS(FakeWS):
    """Record events and voice frames in wire order; `gate` holds back the first frame."""

    def __init__(self, *, gate: asyncio.Event | None = None) -> None:
        super().__init__()
        self.gate = gate
        self.wire: list[str] = []

    async def send(self, data) -> None:
        await super().send(data)
        self.wire.append(self.events[-1]["type"])

    async def send_bytes(self, data: bytes) -> None:
        self.wire.append(chr(data[13]))
        if self.gate is not None:
            await self.gate.wait()

    def voice(self) -> list[str]:
        """Voice frames, named by the first letter of their phrase, and flushes."""
        return [item for item in self.wire if len(item) == 1 or item == "voice.flush"]

    async def wait_for_voice(self, count: int) -> None:
        async with asyncio.timeout(1.0):
            while len(self.voice()) < count:
                await asyncio.sleep(0)


class PhraseTTS:
    """Speak each phrase as two frames of its first letter; `stuck` never finishes."""

    def __init__(self, *, stuck: str = "") -> None:
        self.stuck = stuck
        self.started: list[str] = []

    async def synthesize(self, text: str, *, language=None, voice=None):
        self.started.append(text)
        if text == self.stuck:
            await asyncio.Event().wait()
        return SimpleNamespace(pcm24k=text[0].encode() * (2 * CHUNK_BYTES))


ALPHA, BRAVO, CHARLIE = "Alpha ist jetzt fertig.", "Bravo kommt gleich dran.", "Charlie folgt danach."
SPEECH = f"{ALPHA} {BRAVO} {CHARLIE}"


def _speaking_session(ws: FakeWS, adapter, **kwargs) -> Session:
    session = Session(Config(provider="fake", decider="fake"), ws, **kwargs)
    session._tts_override = adapter
    return session


def _say_texts(ws: FakeWS) -> list[str]:
    return [
        str(event["data"].get("text") or "")
        for event in ws.events
        if event.get("type") == "say"
    ]


def test_encode_voice_pcm24k_frame_exact_big_endian_header():
    payload = b"\x01\x02\x03\x04"
    frame = encode_voice_pcm24k_frame(payload, ts=12.5, seq=42)
    assert len(frame) == 13 + len(payload)
    assert frame[:13] == struct.pack(">BdI", 3, 12.5, 42)
    assert struct.unpack(">BdI", frame[:13]) == (3, 12.5, 42)
    assert frame[13:] == payload

    clamped = encode_voice_pcm24k_frame(b"", ts=-3.5, seq=2**32 + 7)
    assert len(clamped) == 13
    assert struct.unpack(">BdI", clamped) == (3, 0.0, 7)
    assert CHUNK_BYTES == 9600


def test_say_emits_hud_and_streams_voice_frames_without_blocking():
    async def run():
        ws = FakeWS()
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_tts = "local:test"
        cfg.voice_lang = "de"
        session = Session(cfg, ws)
        gate = asyncio.Event()
        pcm = (bytes(range(256)) * 80)[:20000]
        adapter = FakeTTS(pcm, gate=gate)
        session._tts_override = adapter

        # Synthesis is still blocked on the gate: say must return immediately.
        result = await asyncio.wait_for(
            session.call("say", text="Oeffne Einstellungen", speak=True),
            timeout=0.5,
        )
        assert result["ok"] is True
        assert result["speaking"] is True
        assert not gate.is_set()
        assert _say_texts(ws) == ["Oeffne Einstellungen"]
        assert session._tts_task is not None and not session._tts_task.done()

        gate.set()
        await asyncio.wait_for(session._tts_task, timeout=1.0)
        assert adapter.calls and adapter.calls[0]["text"] == "Oeffne Einstellungen"
        assert adapter.calls[0]["language"] == "de"
        assert len(ws.binary) == 3
        chunks = []
        seqs = []
        for frame in ws.binary:
            kind, ts, seq = struct.unpack(">BdI", frame[:13])
            assert kind == 3
            assert ts >= 0
            chunks.append(frame[13:])
            seqs.append(seq)
        assert [len(chunk) for chunk in chunks] == [9600, 9600, 800]
        assert b"".join(chunks) == pcm
        assert seqs == sorted(seqs) and len(set(seqs)) == 3
        await session.close()

    asyncio.run(run())


def test_act_with_say_forwards_and_emits_narration_before_batch():
    class RecordingBridge:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def call(self, op, **kwargs):
            self.calls.append((op, kwargs))
            return {"ok": True}

        async def close(self) -> None:
            pass

    async def run():
        bridge = RecordingBridge()
        server = build(bridge)
        tools = server._tool_manager._tools
        assert "freefall_say" in tools
        act_fn = tools["freefall_act"].fn
        await act_fn(lines=['click ui:"OK"'], say="Klicke OK")
        op, kwargs = bridge.calls[0]
        assert op == "act" and kwargs["say"] == "Klicke OK"

        await act_fn(lines=["press return"], say="   ")
        assert "say" not in bridge.calls[1][1]

        say_fn = tools["freefall_say"].fn
        assert await say_fn(text="Fertig", speak=False) == {"ok": True}
        assert bridge.calls[2] == ("say", {"text": "Fertig", "speak": False})

        ws = FakeWS()
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_tts = "local:test"
        session = Session(cfg, ws)
        adapter = FakeTTS(b"")
        session._tts_override = adapter
        seen: list[tuple[list[str], int]] = []

        class FakeBrain:
            async def raw(self, lines):
                seen.append((list(lines), len(_say_texts(ws))))
                return ["(ok)" for _ in lines]

        session.brain = lambda **kwargs: FakeBrain()
        results = await session.call(
            "act", lines=['click ui:"OK"'], say="Klicke OK"
        )
        assert results == ["(ok)"]
        assert _say_texts(ws) == ["Klicke OK"]
        assert seen == [(['click ui:"OK"'], 1)]
        await asyncio.wait_for(session._tts_task, timeout=1.0)
        assert adapter.calls and adapter.calls[0]["text"] == "Klicke OK"
        await session.close()

    asyncio.run(run())


def test_speak_false_and_user_hud_echo_never_invoke_tts():
    async def run():
        ws = FakeWS()
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_tts = "local:test"
        session = Session(cfg, ws)
        adapter = FakeTTS(b"\x00\x01" * 200)
        session._tts_override = adapter

        silent = await session.call("say", text="Nur HUD", speak=False)
        assert silent["ok"] is True and silent["speaking"] is False
        user = await session.say_and_speak("Gehoert", speak=True, speaker="user")
        assert user["text"] == "Du: Gehoert"
        assert user["speaking"] is False
        await asyncio.sleep(0)
        assert adapter.calls == []
        assert session._tts_task is None
        assert _say_texts(ws) == ["Nur HUD", "Du: Gehoert"]
        assert ws.binary == []
        await session.close()

    asyncio.run(run())


def test_auto_narration_is_concise_and_hud_only():
    async def run():
        ws = FakeWS()
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_tts = "local:test"
        session = Session(cfg, ws)
        adapter = FakeTTS(b"\x00\x01" * 100)
        session._tts_override = adapter

        assert (
            session._summarize_narration("window", {"subop": "launch", "exe": "calc.exe"})
            == "Oeffne calc.exe"
        )
        assert (
            session._summarize_narration(
                "window", {"subop": "focus", "target": "Einstellungen"}
            )
            == "Fokus: Einstellungen"
        )
        assert (
            session._summarize_narration(
                "act",
                {
                    "lines": [
                        'click ui:"Seitenlayout"',
                        "wait_settle 120 1000",
                        'click ui:"OK"',
                    ]
                },
            )
            == 'Aktion: click ui:"Seitenlayout" (+2)'
        )
        assert (
            session._summarize_narration("plan", {"goal": "Oeffne Einstellungen"})
            == "Plan: Oeffne Einstellungen"
        )
        assert session._summarize_narration("observe", {}) is None
        assert _summarize_narration("window", {"subop": "launch", "exe": "calc.exe"}) == (
            "Oeffne calc.exe"
        )

        await session._emit_narration("window", {"subop": "launch", "exe": "calc.exe"})
        await session._emit_narration(
            "act", {"lines": ['click ui:"Seitenlayout"', "wait_settle 120 1000"]}
        )
        await asyncio.sleep(0)
        assert _say_texts(ws) == [
            "Oeffne calc.exe",
            'Aktion: click ui:"Seitenlayout" (+1)',
        ]
        assert adapter.calls == []
        assert session._tts_task is None
        await session.close()

    asyncio.run(run())


def test_get_tts_adapter_lazy_imports_make_tts_and_honors_off(monkeypatch):
    import sys
    import types

    created = []

    class Adapter:
        async def synthesize(self, text, *, language=None, voice=None):
            return SimpleNamespace(pcm24k=b"")

    adapter = Adapter()

    def make_tts(spec, cfg):
        created.append((spec, cfg))
        return adapter

    fake_module = types.ModuleType("freefall.audio.tts")
    fake_module.make_tts = make_tts
    monkeypatch.setitem(sys.modules, "freefall.audio.tts", fake_module)

    async def run():
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_tts = "local:test"
        session = Session(cfg)
        assert session._get_tts_adapter() is adapter
        assert created and created[0][0] == "local:test" and created[0][1] is cfg

        cfg.voice_tts = "off"
        off_session = Session(cfg)
        assert off_session._get_tts_adapter() is None
        await session.close()
        await off_session.close()

    asyncio.run(run())


def test_voice_ptt_forwards_language_and_emits_du_echo_without_tts():
    async def run():
        ws = FakeWS()
        cfg = Config(provider="fake", decider="fake")
        cfg.voice_stt = "local:fake:Klicke OK"
        cfg.voice_backend = "fastlane-only"
        cfg.voice_lang = "de"
        cfg.voice_tts = "local:test"
        session = Session(cfg, ws)
        adapter = FakeTTS(b"\x00\x01" * 100)
        session._tts_override = adapter

        await session._handle_voice_ptt_audio(b"\x00\x01" * 1600, "ptt")
        assert session._voice_router is not None
        assert session._voice_router.stt.last_language == "de"
        texts = _say_texts(ws)
        assert texts == ["Du: Klicke OK"]
        assert adapter.calls == []
        assert session._tts_task is None
        assert ws.binary == []
        await session.close()

    asyncio.run(run())


def test_next_phrase_is_synthesized_while_the_current_one_streams():
    async def run():
        ws = WireWS(gate=asyncio.Event())
        adapter = PhraseTTS()
        session = _speaking_session(ws, adapter)
        await session.say_and_speak(SPEECH)
        await ws.wait_for_voice(1)
        await asyncio.sleep(0)
        assert adapter.started == [ALPHA, BRAVO]

        ws.gate.set()
        await asyncio.wait_for(session._tts_task, timeout=1.0)
        assert ws.voice() == ["A", "A", "B", "B", "C", "C"]
        await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("moment", ["streaming", "synthesizing"])
def test_new_say_cuts_off_the_old_voice_and_is_spoken(moment):
    async def run():
        gate = asyncio.Event()
        if moment == "synthesizing":
            gate.set()
        ws = WireWS(gate=gate)
        adapter = PhraseTTS(stuck=BRAVO)
        session = _speaking_session(ws, adapter)
        await session.say_and_speak(SPEECH)
        spoken = ["A"] if moment == "streaming" else ["A", "A"]
        await ws.wait_for_voice(len(spoken))

        await session.say_and_speak("Neuer Stand.")
        gate.set()
        await asyncio.wait_for(session._tts_task, timeout=1.0)
        assert ws.voice() == [*spoken, "voice.flush", "N", "N"]
        assert CHARLIE not in adapter.started
        await session.close()

    asyncio.run(run())


def test_connect_loads_the_tts_engine_without_a_dummy_synthesis():
    async def run():
        loads: list[str] = []
        adapter = SupertonicTTS(loader=lambda: loads.append("engine"))
        session = _speaking_session(FakeWS(), adapter)
        await session._warm_tts_background()
        assert loads == ["engine"]
        assert adapter.last_text == ""
        await session.close()

    asyncio.run(run())


class FixedSTT:
    def __init__(self, text: str) -> None:
        self.text = text

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        return self.text


def _record_starts(session: Session) -> list[str]:
    started: list[str] = []

    async def start(text, **_kwargs):
        started.append(text)

    session.start = start
    return started


@pytest.mark.parametrize(
    ("utterance", "silences"), [("Nimm lieber Spalte B", False), ("Stopp, falsch", True)]
)
def test_speech_steers_an_mcp_run_instead_of_starting_a_task(utterance, silences):
    async def run():
        ws = WireWS()
        session = _speaking_session(
            ws, PhraseTTS(stuck=BRAVO), stt_factory=lambda *_: FixedSTT(utterance)
        )
        started = _record_starts(session)
        await session.call("say", text=SPEECH)
        speech = session._tts_task
        await ws.wait_for_voice(2)

        await session.listen(b"\x00\x01" * 4800)
        assert started == []
        assert session.consume_steering() == [utterance]
        assert _say_texts(ws)[-1] == f"Du: {utterance}"
        spoken = session.ledger.read_since(0, sources={"voice"})[0]
        assert [entry["summary"] for entry in spoken] == [utterance]
        assert ws.voice() == (["A", "A", "voice.flush"] if silences else ["A", "A"])
        assert speech.done() is silences
        await session.close()

    asyncio.run(run())


def test_standalone_speech_starts_a_task_until_one_runs():
    async def run():
        cfg = Config(provider="fake", decider="fake", voice_stt="local:fake:unbenutzt")
        session = Session(cfg, FakeWS(), stt_factory=lambda *_: FixedSTT("Oeffne Excel"))
        started = _record_starts(session)
        # Neither `freefall ledger` in a terminal nor a voice command is an MCP host.
        await session.call("ledger", since=0)
        router = await session._get_voice_router()
        await router.executor.window("set_target", target="Excel")
        await session.listen(b"\x00\x01" * 4800)
        assert started == ["Oeffne Excel"]
        assert session.consume_steering() == []

        session.job = asyncio.create_task(asyncio.sleep(30))
        await session.listen(b"\x00\x01" * 4800)
        assert started == ["Oeffne Excel"]
        assert session.consume_steering() == ["Oeffne Excel"]
        await session.close()

    asyncio.run(run())


def test_say_skips_tts_for_punctuation_only_and_keeps_abbreviations_unsplit():
    from freefall.server.session import _split_tts_phrases

    assert _split_tts_phrases("Achtung, Nr. 1 ist fertig. Jetzt kommt Paint.") == [
        "Achtung, Nr. 1 ist fertig.",
        "Jetzt kommt Paint.",
    ]

    async def run():
        ws = FakeWS()
        adapter = FakeTTS(b"\x00\x01" * 100)
        session = _speaking_session(ws, adapter)
        res = await session.say_and_speak("... ✅", speak=True)
        assert res["ok"] is True
        assert res["speaking"] is False
        assert adapter.calls == []
        assert _say_texts(ws) == ["... ✅"]
        await session.close()

    asyncio.run(run())


def test_yielding_flush_never_lets_new_utterance_frames_precede_voice_flush():
    class YieldingFlushWS(WireWS):
        async def send(self, data) -> None:
            parsed = json.loads(str(data))
            if parsed.get("type") == "voice.flush":
                # Simulate real async WebSocket flush yielding several ticks before completing.
                for _ in range(5):
                    await asyncio.sleep(0)
            await super().send(data)

    async def run():
        ws = YieldingFlushWS()
        adapter = PhraseTTS(stuck=BRAVO)
        session = _speaking_session(ws, adapter)
        await session.say_and_speak(SPEECH)
        await ws.wait_for_voice(2)

        await session.say_and_speak("Neuer Stand.")
        await asyncio.wait_for(session._tts_task, timeout=1.0)
        voice = ws.voice()
        assert voice == ["A", "A", "voice.flush", "N", "N"]
        await session.close()

    asyncio.run(run())

