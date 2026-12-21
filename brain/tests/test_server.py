"""No TCP, external services or real OS input. Exercise actual WebSocket frames."""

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

from freefall.config import Config
from freefall.mcp import build
from freefall.providers.fake import FakeProvider
from freefall.server import Hub
from freefall.server.session import HEADER, Session
from freefall.server.dispatch import stale
from freefall.commands import parse_line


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
            assert event["session"] and event["id"] and event["ts"] >= 0
            data = event["data"]
            if event["type"] == kind and fields.items() <= data.items():
                return data
            assert event["type"] != "computer.commands", event


@asynccontextmanager
async def client(mode="dry-run"):
    hub = Hub(Config(provider="fake", decider="fake", stt="fake:search"))
    with TemporaryDirectory() as tmp:
        async with ws_connection(hub.websocket, Path(tmp) / "ws") as ws:
            await send(
                ws,
                "session.create",
                mode=mode,
                modes=["dry-run", "background", "drive"],
            )
            await until(ws, "session.created", brain="freefall/0.2")
            await until(ws, "computer.label.updated", label="Listening")
            await ws.send(frame())
            await send(ws, "media.frame.meta", seq=17, display=7)
            s = next(iter(hub.sessions))
            await s.ring.wait_first()
            yield ws, s


async def ack(ws, c, ok=True):
    await send(
        ws,
        "computer.command.results",
        results=[
            dict(cmd_id=c["cmd_id"], at=1, ok=ok, error="" if ok else "stale_target")
        ],
    )


def test_streaming_and_audio(monkeypatch):
    ready = asyncio.Event()

    class Planner(FakeProvider):
        async def stream(self, *a, **kw):
            yield "click 4"
            yield " 6\n"
            await ready.wait()
            yield 'done "ok"'

    monkeypatch.setattr(
        "freefall.server.session.get_provider", lambda *_: Planner()
    )

    async def run():
        async with client() as (ws, s):
            await ws.send(HEADER.pack(2, 0, 1) + bytes(160))
            await send(ws, "input.audio.end")
            await until(ws, "task.updated", title="search")
            await until(ws, "computer.safety.started")
            await until(ws, "computer.safety.finished", outcome="allow")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["seq"] == 17 and c["target"] == dict(x=4, y=6, display=7)
            await ack(ws, c)
            assert (await until(ws, "clock.report"))["disp"] >= 0
            ready.set()
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])
            await until(ws, "task.updated", state="done")

    asyncio.run(run())


def test_nack_stops_pending_and_requires_fresh_frame():
    async def run():
        async with client() as (ws, s):
            await send(ws, "input.text.append", text="test")
            await until(ws, "computer.commands")
            await send(ws, "computer.input.nack", scope="user-input", cmd_ids=[])
            await until(ws, "computer.label.updated", label="Paused")
            await until(ws, "task.updated", state="stopped")
            assert not s.pending and s.job.done()
            await send(ws, "input.text.append", text="retry")
            await until(ws, "computer.label.updated", label="Thinking")
            await asyncio.sleep(0.02)
            await ws.send(frame(18))
            assert (await until(ws, "computer.commands"))["cmds"][0]["seq"] == 18

    asyncio.run(run())


def test_held_modifier_needs_separate_confirmation():
    async def run():
        async with client("background") as (ws, s):
            work = asyncio.create_task(s.call("act", lines=["hold cmd", "press q"]))
            first = await until(ws, "confirm.request")
            await send(ws, "confirm.reply", confirm_id=first["confirm_id"], approved=True)
            command = (await until(ws, "computer.commands"))["cmds"][0]
            assert command["line"] == "hold cmd"
            await ack(ws, command)
            second = await until(ws, "confirm.request")
            assert "held: cmd" in second["summary"]
            await send(ws, "confirm.reply", confirm_id=second["confirm_id"], approved=False)
            assert "denied" in (await work)[-1]
            assert not s.held

    asyncio.run(run())


def test_consent_confirmation_and_revocation():
    async def run():
        async with client() as (ws, s):
            with pytest.raises(ValueError):
                await s.call("set_mode", mode="drive")
            await send(ws, "client.state", drive_consent=True)
            await send(ws, "bad")
            await until(ws, "error")
            await s.call("set_mode", mode="drive")
            work = asyncio.create_task(s.call("act", lines=["press cmd+q"]))
            q = await until(ws, "confirm.request")
            await send(ws, "confirm.reply", confirm_id=q["confirm_id"], approved=False)
            assert "denied" in (await work)[0]
            work = asyncio.create_task(s.call("act", lines=["press cmd+q"]))
            await until(ws, "confirm.request")
            await send(ws, "client.state", drive_consent=False)
            with pytest.raises(ValueError):
                await work
            await until(ws, "computer.label.updated", label="Paused")
            assert not s.pending

    asyncio.run(run())


def test_stale_replans(monkeypatch):
    planner = FakeProvider(script=["click 2 3\npress space\n", 'done "new"'])
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)

    async def run():
        async with client() as (ws, s):
            await send(ws, "input.text.append", text="test")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            await ws.send(frame(18, "red"))
            await ack(ws, c, False)
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["seq"] == 18 and c["line"] == 'done "new"'
            await ack(ws, c)
            await until(ws, "task.updated", state="done")

    asyncio.run(run())


def test_region_freshness():
    s = Session(Config())
    s.media(frame())
    old = s.ring.newest()
    cmd = parse_line("click 5 5")
    s.media(frame(18))
    assert not stale(cmd, old, s.ring.newest(), old.t + 2)
    s.media(frame(19, "red"))
    assert not stale(cmd, old, s.ring.newest(), old.t + 1)
    assert stale(cmd, old, s.ring.newest(), old.t + 2)
    s.tasks.close()


def test_brain_rejects_browser_origins_and_bad_handshakes(monkeypatch):
    from pathlib import Path
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve as listen
    from websockets.exceptions import InvalidStatus, ConnectionClosedError
    from freefall import server

    async def run():
        ready = asyncio.get_running_loop().create_future()

        @asynccontextmanager
        async def capture_port(*args, **kwargs):
            async with listen(*args, **kwargs) as listener:
                ready.set_result(listener.sockets[0].getsockname()[1])
                yield listener

        monkeypatch.setattr(server, "listen", capture_port)
        monkeypatch.setattr(server, "socket_path", lambda port: Path(directory) / "test.sock")
        task = asyncio.create_task(server.serve("127.0.0.1", 0, Config()))
        try:
            uri = f"ws://127.0.0.1:{await asyncio.wait_for(ready, 5)}/v1/session"
            with pytest.raises(InvalidStatus) as error:
                await connect(uri, origin="https://example.invalid", proxy=None)
            assert error.value.response.status_code == 403
            for bad in (b"{}", '{"type":"session.create","data":null}', "[" * 2000):
                async with connect(uri, proxy=None) as ws:
                    await ws.send(bad)
                    with pytest.raises(ConnectionClosedError):
                        await ws.recv()
                    assert ws.close_code == 1008
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with TemporaryDirectory() as directory:
        asyncio.run(run())


def test_http_auth(monkeypatch):
    import httpx
    import secrets

    monkeypatch.delenv("FREEFALL_MCP_TOKEN", raising=False)
    with pytest.raises(ValueError, match="FREEFALL_MCP_TOKEN"):
        build(http=True).streamable_http_app()
    token = secrets.token_hex(32)
    monkeypatch.setenv("FREEFALL_MCP_TOKEN", token)
    async def run():
        app = build(http=True).streamable_http_app()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8766") as c,
        ):
            auth = ("Authorization", "Bearer " + token)
            for headers in ([], [("Authorization", "Bearer wrong")], [auth, auth]):
                assert (await c.post("/mcp", headers=headers)).status_code == 401
            response = await c.post("/mcp", headers=[auth, ("Accept", "application/json, text/event-stream")],
                                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert response.status_code == 200 and "freefall_observe" in response.text

    asyncio.run(run())


def test_sdk_tools():
    async def run():
        async with (
            client() as (ws, s),
            create_connected_server_and_client_session(build(s)) as c,
        ):
            tools = (await c.list_tools()).tools
            names = {t.name for t in tools}
            assert len(tools) == 15 and all(
                t.description and t.inputSchema for t in tools
            )
            assert {
                "freefall_ui",
                "freefall_window",
                "freefall_workspace",
                "freefall_clipboard",
                "freefall_browser",
            }.issubset(names)
            assert (await c.call_tool("freefall_observe", {})).content[
                1
            ].mimeType == "image/jpeg"
            assert (await c.call_tool("freefall_set_mode", {"mode": "drive"})).isError
            q = dict(name="ok", kind="predicate", instructions="Ready?")
            assert (
                "probability"
                in (await c.call_tool("freefall_decide", {"questions": [q]})).content[0].text
            )
            assert (
                "denied"
                in (await c.call_tool("freefall_act", {"lines": ['type "sudo test"']}))
                .content[0]
                .text
            )
            assert (await c.call_tool("freefall_act", {"lines": ["click 500 500"]})).isError
            result = await c.call_tool("freefall_run_task", {"text": "hello"})
            key = json.loads(result.content[0].text)["task_id"]
            await until(ws, "computer.commands")
            assert not (await c.call_tool("freefall_stop", {})).isError
            assert (
                "stopped"
                in (await c.call_tool("freefall_task_status", {"id": key})).content[0].text
            )
            assert "hello" in (await c.call_tool("freefall_tasks", {})).content[0].text

    asyncio.run(run())


def test_fallback_starts_capture_and_simulates(monkeypatch, tmp_path):
    from freefall.mcp import Bridge
    from freefall.capture.capturer import Capturer
    from freefall.types import DisplayGeometry, Frame

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("freefall.mcp.socket_path", lambda _: "unused")
    monkeypatch.setattr(
        "freefall.mcp.load_config", lambda: Config(provider="fake", decider="fake")
    )
    display = DisplayGeometry(1, 0, 0, 128, 96, 1)
    monkeypatch.setattr("freefall.capture.displays.pick_display", lambda _: display)
    monkeypatch.setattr("freefall.capture.backends.make_backend", lambda *_: None)

    def fake_start(self):
        self.ring.push(Frame(frame()[13:], 128, 96, 0, display=display))
        return self

    monkeypatch.setattr(Capturer, "start", fake_start)

    async def run():
        bridge = Bridge()
        try:
            assert (await bridge.call("observe"))["mode"] == "dry-run"
            assert "simulated" in (await bridge.call("act", lines=["click 2 3"]))[0]
            for mode in ("background", "drive"):
                with pytest.raises(ValueError):
                    await bridge.call("set_mode", mode=mode)
        finally:
            await bridge.close()

    asyncio.run(run())


def test_confirmation_approval_and_task_events(monkeypatch):
    # A background task needs a non-scripted planner (fake: runs in dry-run only),
    # so stand one in under a real-looking spec.
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: FakeProvider())

    async def run():
        async with client("background") as (ws, s):
            s.cfg.provider = "openrouter:test/planner"
            work = asyncio.create_task(s.call("act", lines=["press cmd+q"]))
            q = await until(ws, "confirm.request")
            await send(ws, "confirm.reply", confirm_id=q["confirm_id"], approved=True)
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["mode"] == "background" and c["frame_seq"] == 17
            await ack(ws, c)
            assert (await work) == ["press cmd+q (ok)"]
            task = s.tasks.add("one")
            await send(ws, "task.dismiss", task_id=task.id)
            await until(ws, "task.updated", state="stopped")
            await send(ws, "task.activate", task_id=task.id)
            await until(ws, "task.updated", state="active")
            await until(ws, "computer.commands")
            await send(ws, "task.finish", task_id=task.id)
            await until(ws, "task.updated", state="done")

    asyncio.run(run())


def test_malformed_media_does_not_end_session():
    async def run():
        async with client() as (ws, s):
            for bad in (
                b"bad",
                HEADER.pack(1, float("nan"), 18) + frame(18)[HEADER.size:],
                '{"type":"client.state","data":{"held":null}}',
                '{"type":"client.state","data":[]}',
                "[" * 2000 + "]" * 2000,
                frame(16),
                HEADER.pack(2, 1, 2) + b"x",
                HEADER.pack(1, 1, 18) + b"bad",
            ):
                await ws.send(bad)
                await until(ws, "error", code="bad_event")
            await ws.send(frame(18))
            await send(ws, "input.text.append", text="continue")
            assert (await until(ws, "computer.commands"))["cmds"][0]["seq"] == 18

    asyncio.run(run())


def test_inspect_overlay_and_say():
    async def run():
        async with client() as (ws, s):
            result = asyncio.create_task(
                s.call("act", lines=["inspect 1 2 30 40", 'say "look"'])
            )
            ink = await until(ws, "ink.draw", shape="rect")
            assert ink["params"]["w"] == 30
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])
            await until(ws, "say", text="look")
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])
            assert len(await result) == 2

    asyncio.run(run())
