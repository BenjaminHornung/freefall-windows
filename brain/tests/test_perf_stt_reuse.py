"""Perf: one STT adapter per session instead of one build per utterance.

`Session.listen` used to call `make_stt(...)` for every phrase, so a local
adapter reloaded its model weights each time. The adapter is built and warmed
once per session now (lazily, single-flight), and the dictation lane keeps its
own router and adapter.
"""
from __future__ import annotations

import asyncio
import json

from freefall.config import Config
from freefall.server.session import Session


class _CountingStt:
    """Local-adapter double: cheap construction, one expensive weight load."""

    def __init__(self, sink: dict, *, load_ms: float = 5.0, broken: bool = False):
        self.sink = sink
        self.load_ms = load_ms
        self.broken = broken
        self.loaded = False
        self.name = "fake:local"
        sink["builds"] += 1

    async def warm(self) -> None:
        self.sink["warms"] += 1
        if self.broken:
            raise RuntimeError("weights missing")
        await self._load()

    async def _load(self) -> None:
        if self.loaded:
            return
        await asyncio.sleep(self.load_ms / 1000.0)
        self.loaded = True
        self.sink["loads"] += 1

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if self.broken:
            raise RuntimeError("weights missing")
        await self._load()  # a session that never warmed would pay the load here
        self.sink["transcribes"] += 1
        return ""

    async def close(self) -> None:
        self.sink["closes"] += 1


def _sink() -> dict:
    return {"builds": 0, "warms": 0, "loads": 0, "transcribes": 0, "closes": 0}


class _RecordingWs:
    def __init__(self):
        self.events: list[dict] = []

    async def send(self, payload):
        if isinstance(payload, str):
            self.events.append(json.loads(payload))

    def of_type(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]


def test_many_utterances_build_and_warm_one_stt():
    async def _run():
        sink = _sink()
        created: list[_CountingStt] = []

        def factory(spec, cfg):
            adapter = _CountingStt(sink)
            created.append(adapter)
            return adapter

        sess = Session(Config(decider="local", stt="local:cohere-nano"), stt_factory=factory)
        await sess.create({"modes": ["background"], "displays": [], "mode": "background"})
        await asyncio.sleep(0.02)  # the setup warm runs in the background
        assert sink["builds"] == 1 and sink["warms"] == 1
        assert sess.stt_warm_ms >= 0.0

        for _ in range(4):
            await sess.listen(b"\x00\x01" * 4800)

        assert sink["builds"] == 1, "one adapter per session"
        assert sink["warms"] == 1, "warm-up happens once, then never again"
        assert sink["loads"] == 1, "model weights load once per session"
        assert sink["transcribes"] == 4
        await sess.close()
        assert sink["closes"] == 1

    asyncio.run(_run())


def test_concurrent_first_use_builds_one_stt():
    async def _run():
        sink = _sink()
        sess = Session(
            Config(decider="local"), stt_factory=lambda spec, cfg: _CountingStt(sink)
        )
        await asyncio.gather(*(sess.listen(b"\x00\x01" * 4800) for _ in range(6)))
        assert sink["builds"] == 1 and sink["warms"] == 1 and sink["loads"] == 1
        assert sink["transcribes"] == 6
        await sess.close()

    asyncio.run(_run())


def test_warm_failure_keeps_the_listen_error_path():
    async def _run():
        sink = _sink()
        ws = _RecordingWs()
        sess = Session(
            Config(decider="local"),
            ws,
            stt_factory=lambda spec, cfg: _CountingStt(sink, broken=True),
        )
        await sess.create({"modes": ["dry-run"], "displays": []})
        await asyncio.sleep(0.02)
        assert sess.stt_warm_error.startswith("RuntimeError")
        await sess.listen(b"\x00\x01" * 4800)
        errors = [event for event in ws.of_type("error") if event["data"].get("code") == "audio"]
        assert errors, "a failing adapter still reports the same audio error"
        assert sess.last_error.startswith("RuntimeError")
        assert sink["builds"] == 1 and sink["warms"] == 1
        await sess.close()

    asyncio.run(_run())


def test_dictate_lane_keeps_its_own_stt_and_backend_choice(monkeypatch):
    async def _run():
        import freefall.server.session as session_module

        dictate_built: list[str] = []
        session_sink = _sink()

        def factory(spec, cfg):
            return _CountingStt(session_sink)

        def dictate_factory(spec, cfg):
            dictate_built.append(spec)
            return _CountingStt(session_sink)

        monkeypatch.setattr(session_module, "make_stt", dictate_factory)
        sess = Session(
            Config(decider="local", stt="openai:gpt-4o-mini-transcribe"),
            stt_factory=factory,
        )
        await sess.create({"modes": ["dry-run"], "displays": []})
        await asyncio.sleep(0.02)
        session_stt = await sess.stt()

        # voice_stt is empty: the dictate lane prefers local Cohere Nano through
        # transcribe.cpp when it is available, otherwise the session's stt spec.
        for available, expected in ((True, "local:cohere-cpp"), (False, sess.cfg.stt)):
            dictate_built.clear()
            sess.cfg.voice_stt = ""
            sess._voice_router = None
            monkeypatch.setattr(
                "freefall.audio.stt_local.cohere_transcribe_cpp_available",
                lambda value=available: value,
            )
            router = await sess._get_voice_router()
            assert dictate_built == [expected], "dictate fallback order is unchanged"
            assert router.stt is not session_stt, "dictate keeps a separate adapter"

        # An explicit voice_stt always wins.
        dictate_built.clear()
        sess.cfg.voice_stt = "local:fake:hallo"
        sess._voice_router = None
        router = await sess._get_voice_router()
        assert dictate_built == ["local:fake:hallo"]
        assert router.stt is not session_stt
        assert session_sink["builds"] == 4, "the dictate lane never rebuilt the session adapter"

        await sess.close()

    asyncio.run(_run())
