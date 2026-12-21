"""Phase 5A high-value tests: voice lease, shared activity ledger, MCP/CLI return."""
import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from PIL import Image
from mcp.shared.memory import create_connected_server_and_client_session

from ws_test_server import ws_connection

from freefall.cli import _query_ledger, main as cli_main
from freefall.config import Config
from freefall.mcp import Bridge, build, is_shared_hub
from freefall.server import Hub
from freefall.server.lease import ActionLease, BusyVoiceError
from freefall.server.ledger import ActivityLedger, format_markdown
from freefall.server.session import HEADER


def frame(seq=17, color="white"):
    buf = BytesIO()
    Image.new("RGB", (128, 96), color).save(buf, "JPEG")
    return HEADER.pack(1, 0.5, seq) + buf.getvalue()


async def send(ws, kind, **data):
    await ws.send(json.dumps(dict(type=kind, data=data)))


async def until(ws, kind, **fields):
    async with asyncio.timeout(3):
        while True:
            event = json.loads(await ws.recv())
            data = event["data"]
            if event["type"] == kind and fields.items() <= data.items():
                return data


@asynccontextmanager
async def hub_session():
    hub = Hub(Config(provider="fake", decider="fake", stt="fake:search"))
    with TemporaryDirectory() as tmp:
        async with ws_connection(hub.websocket, Path(tmp) / "ws") as ws:
            await send(
                ws,
                "session.create",
                mode="dry-run",
                modes=["dry-run", "background", "drive"],
            )
            await until(ws, "session.created")
            await until(ws, "computer.label.updated", label="Listening")
            await ws.send(frame())
            s = next(iter(hub.sessions))
            await s.ring.wait_first()
            yield ws, s


def test_voice_lease_blocks_mcp_mutations_but_allows_observe():
    async def run():
        async with hub_session() as (ws, s):
            token = s.lease.acquire("voice")
            try:
                for call in (
                    lambda: s.call("ui", subop="act", id="search-button"),
                    lambda: s.call("act", lines=["press enter"]),
                    lambda: s.call("browser", subop="click", ref="@e1"),
                ):
                    with pytest.raises(BusyVoiceError) as exc:
                        await call()
                    assert exc.value.code == "busy_voice"
                    assert "voice" in exc.value.reason

                observed = await s.call("observe", mode="text")
                assert observed["width"] == 128
            finally:
                token.release()

            # A trailing voice cooldown still rejects a racing MCP mutation.
            with pytest.raises(BusyVoiceError):
                await s.call("ui", subop="act", id="search-button")
            # A fresh observation clears the cooldown.
            await s.call("observe", mode="text", fresh=True)
            with s.lease.acquire("mcp"):
                pass

            gate = s.lease.acquire("voice")
            try:
                async with create_connected_server_and_client_session(build(s)) as client:
                    result = await client.call_tool(
                        "freefall_ui", {"op": "act", "id": "search-button"}
                    )
                    assert result.isError
                    assert "busy_voice" in result.content[0].text
            finally:
                gate.release()

    asyncio.run(run())


def test_voice_preempts_inflight_action_and_logs_preempted():
    async def run():
        async with hub_session() as (ws, s):
            started = asyncio.Event()

            class BlockingBrain:
                async def raw(self, lines):
                    if not started.is_set():
                        started.set()
                        await asyncio.Event().wait()
                    return ['type "voice" (ok)']

            s.brain = lambda *a, **kw: BlockingBrain()
            mcp_call = asyncio.create_task(s.call("act", lines=["click 1 1"]))
            await asyncio.wait_for(started.wait(), 2)
            assert s.lease.owner == "mcp"

            out = await s.live_act(['type "voice"'])
            assert out == ['type "voice" (ok)']
            with pytest.raises(ValueError, match="interrupted"):
                await mcp_call

            entries, _ = s.ledger.read_since(0)
            preempted = [e for e in entries if e["kind"] == "preempted"]
            assert preempted
            assert preempted[0]["source"] == "voice"
            assert preempted[0]["detail"]["preempted_owner"] == "mcp"
            assert preempted[0]["detail"]["preempted_by_user_voice"] is True
            voice_actions = [
                e for e in entries if e["source"] == "voice" and e["kind"] == "action"
            ]
            assert voice_actions
            assert 'type "voice"' in voice_actions[-1]["summary"]
            assert s.fresh_after is not None
            assert not mcp_call.cancelled()

    asyncio.run(run())

    # The standalone lease also preempts planner task ownership.
    ledger = ActivityLedger()
    lease = ActionLease(ledger)
    task_token = lease.acquire("task")
    stopped = []
    with lease.acquire("voice", preempt_cb=lambda: stopped.append("stop")):
        assert lease.owner == "voice"
        assert task_token.preempted_by_user_voice is True
    assert stopped == ["stop"]
    entries, _ = ledger.read_since(0)
    assert entries[0]["kind"] == "preempted"
    assert entries[0]["detail"]["preempted_owner"] == "task"


def test_two_readers_see_same_events_without_stealing():
    async def run():
        async with hub_session() as (ws, s):
            s.ledger.append(
                source="voice",
                kind="action",
                summary="first voice command",
                lines=['type "one"'],
                window="Notepad",
            )
            b1, b2 = Bridge(), Bridge()

            async def call(op, **args):
                return await s.call(op, **args)

            b1.call = call
            b2.call = call

            async with create_connected_server_and_client_session(build(b1)) as c1:
                first = json.loads(
                    (await c1.call_tool("freefall_observe", {"mode": "text"})).content[0].text
                )
                assert [e["summary"] for e in first["voice_events"]] == ["first voice command"]
                assert first["ledger_seq"] == 1
                assert b1._voice_ledger_seq == 1

                s.ledger.append(
                    source="voice",
                    kind="action",
                    summary="second voice command",
                    lines=['type "two"'],
                )
                async with create_connected_server_and_client_session(build(b2)) as c2:
                    second = json.loads(
                        (await c2.call_tool("freefall_observe", {"mode": "text"})).content[0].text
                    )
                    assert [e["summary"] for e in second["voice_events"]] == [
                        "first voice command",
                        "second voice command",
                    ]
                    assert b2._voice_ledger_seq == 2

                next_first = json.loads(
                    (await c1.call_tool("freefall_observe", {"mode": "text"})).content[0].text
                )
                assert [e["summary"] for e in next_first["voice_events"]] == [
                    "second voice command"
                ]
                explicitness = json.loads(
                    (
                        await c1.call_tool(
                            "freefall_observe", {"mode": "text", "since": 0}
                        )
                    ).content[0].text
                )
                assert len(explicitness["voice_events"]) == 2

                tools = (await c1.list_tools()).tools
                assert len(tools) == 15

                resource = await c1.read_resource("freefall://activity")
                payload = json.loads(resource.contents[0].text)
                summaries = [e["summary"] for e in payload["entries"]]
                assert "first voice command" in summaries
                assert "second voice command" in summaries

            entries, seq = s.ledger.read_since(0)
            assert len(entries) == 2 and seq == 2

    asyncio.run(run())


def test_ledger_cli_and_format_markdown(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("freefall.server.socket_path", lambda port: tmp_path / "missing")
    assert cli_main(["ledger", "--format", "md"]) == 0
    assert cli_main(["ledger", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"] == []

    entries = [
        {
            "seq": 1,
            "t": 1700000000.0,
            "source": "voice",
            "kind": "action",
            "summary": "click @search",
            "lines": ["click @search"],
            "ok": True,
            "window": "App",
        }
    ]
    markdown = format_markdown(entries)
    assert "voice/action" in markdown and "click @search" in markdown

    async def fake_query(since=0, limit=50):
        return {"entries": entries, "seq": 1}

    monkeypatch.setattr("freefall.cli._query_ledger", fake_query)
    assert cli_main(["ledger", "--format", "md", "--limit", "10"]) == 0
    assert "click @search" in capsys.readouterr().out

    async def run_subscriber():
        ledger = ActivityLedger(capacity=2)
        queue = ledger.subscribe()
        published = []
        ledger.add_publisher(published.append)
        first = ledger.append(source="voice", kind="utterance", summary="hello")
        entry = await asyncio.wait_for(queue.get(), 1)
        assert entry["seq"] == first["seq"] == 1
        assert published == [entry]
        ledger.append(source="mcp", kind="action", summary="two")
        ledger.append(source="voice", kind="handoff", summary="three")
        assert [e["seq"] for e in ledger.entries()] == [2, 3]
        assert ledger.read_since(0)[1] == 3

    asyncio.run(run_subscriber())


def test_ledger_cli_queries_running_hub_control_socket(monkeypatch, tmp_path):
    from freefall.server.ipc import start_control_server

    async def run():
        async with hub_session() as (ws, s):
            s.ledger.append(
                source="voice",
                kind="action",
                summary="spoken save",
                lines=['press "ctrl+s"'],
            )
            path = tmp_path / "control"
            monkeypatch.setattr("freefall.server.socket_path", lambda port: path)

            async def handler(reader, writer):
                try:
                    req = json.loads(await reader.readline())
                    value = await s.call(**req)
                    writer.write(json.dumps({"value": value}).encode() + b"\n")
                    await writer.drain()
                finally:
                    writer.close()

            async with start_control_server(handler, path):
                page = await _query_ledger(0, 50)
                assert [e["summary"] for e in page["entries"]] == ["spoken save"]
                assert page["seq"] == 1
                later = await _query_ledger(1, 50)
                assert later["entries"] == []

    asyncio.run(run())


def test_bridge_exposes_shared_hub_mode(monkeypatch, tmp_path):
    from freefall.server.ipc import start_control_server

    async def run():
        async with hub_session() as (ws, s):
            path = tmp_path / "bridge-control"
            monkeypatch.setattr("freefall.mcp.socket_path", lambda port: path)

            async def handler(reader, writer):
                try:
                    req = json.loads(await reader.readline())
                    value = await s.call(**req)
                    writer.write(json.dumps({"value": value}).encode() + b"\n")
                    await writer.drain()
                finally:
                    writer.close()

            bridge = Bridge()
            assert not bridge.is_shared_hub and not is_shared_hub(bridge)
            async with start_control_server(handler, path):
                s.ledger.append(source="voice", kind="action", summary="shared voice")
                observed = await bridge.call("observe", mode="text")
                assert observed["width"] == 128
                assert bridge.is_shared_hub and is_shared_hub(bridge)
                page = await bridge.call("ledger", since=0)
                assert [e["summary"] for e in page["entries"]] == ["shared voice"]
            await bridge.close()

    asyncio.run(run())


def test_session_voice_ptt_routes_local_stt_and_emits_voice_state():
    from freefall.server.session import HEADER

    async def run():
        async with hub_session() as (ws, s):
            s.cfg.voice_stt = "local:fake:Scroll runter"
            await s.receive(json.dumps({"type": "voice.mode", "data": {"mode": "ptt", "profile": "fastlane-only"}}))
            await s.receive(json.dumps({"type": "voice.ptt", "data": {"active": True, "mode": "ptt"}}))
            pcm_frame = HEADER.pack(2, 0.1, 1) + (b"\x00\x01" * 1600)
            await s.receive(pcm_frame)
            await s.receive(json.dumps({"type": "voice.ptt", "data": {"active": False, "mode": "ptt"}}))
            assert s.transcription is not None
            await asyncio.wait_for(s.transcription, 2)
            assert s.last_error is None
            voice_states = []
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), 0.15)
                except asyncio.TimeoutError:
                    break
                if isinstance(raw, str):
                    msg = json.loads(raw)
                    if msg.get("type") == "voice.state":
                        voice_states.append(msg["data"]["state"])
            assert "recording" in voice_states
            assert "transcribing" in voice_states
            assert voice_states[-1] == "idle"
            entries, seq = s.ledger.read_since(0)
            assert seq >= 1
            assert any("scroll 0 -5" in str(e.get("lines") or "") for e in entries)

    asyncio.run(run())
