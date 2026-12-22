"""Tests for Sprint V3 open voice-to-host push (Paseo, loopback WS/HTTP bus, Pi, Claude Code)."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest
import websockets
from websockets.asyncio.server import serve as ws_serve

from freefall.config import Config, load_config
from freefall.server import Hub
from freefall.server.session import Session
from freefall.server.voice_bridge import (
    CmdVoiceBridge,
    PaseoVoiceBridge,
    VoiceUtterance,
    is_loopback_host,
    validate_loopback_http_url,
    validate_target_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLAUDE_HOOK_PATH = REPO_ROOT / "integrations" / "claude-code" / "freefall-voice-hook.py"
PI_EXTENSION_PATH = REPO_ROOT / "integrations" / "pi" / "freefall-voice.ts"


def _load_claude_hook_module():
    spec = importlib.util.spec_from_file_location("freefall_voice_hook", CLAUDE_HOOK_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_voice_bridge_security_rejects_non_loopback_http_and_shell_target():
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("::1")
    assert is_loopback_host("::ffff:127.0.0.1")
    assert not is_loopback_host("192.168.1.10")
    assert not is_loopback_host("evil.example")

    assert validate_loopback_http_url("http://127.0.0.1:9191/voice") == "http://127.0.0.1:9191/voice"
    assert validate_loopback_http_url("http://localhost:9191/v") == "http://localhost:9191/v"
    for bad_url in (
        "",
        "https://evil.example/voice",
        "http://10.0.0.5:8000/voice",
        "ftp://127.0.0.1/voice",
        "http://127.0.0.1:8765/voice\r\nX-Inject: 1",
    ):
        with pytest.raises(ValueError):
            validate_loopback_http_url(bad_url)

    assert validate_target_id("855885dd-6396-4e54-b920-5841bef0e095") == "855885dd-6396-4e54-b920-5841bef0e095"
    for bad_target in ("--behavior=interrupt", "id & calc.exe", "bad id", "../etc/passwd"):
        with pytest.raises(ValueError):
            validate_target_id(bad_target)


def test_paseo_voice_bridge_writes_utf8_prompt_file_and_cleans_up(tmp_path):
    async def _run():
        fake_cli = tmp_path / "paseo.exe"
        fake_cli.write_text("stub", encoding="utf-8")
        captured: list[tuple[list[str], str, Path]] = []

        def fake_runner(argv: list[str], env: dict[str, str]):
            idx = argv.index("--prompt-file")
            prompt_path = Path(argv[idx + 1])
            captured.append((list(argv), prompt_path.read_text(encoding="utf-8"), prompt_path))
            return (0, '{"ok": true}', "")

        bridge = PaseoVoiceBridge(
            default_target="agent-1234",
            cli_path=str(fake_cli),
            runner=fake_runner,
        )
        payload_text = "Öffne Tabelle & exportiere | %PATH% > NUL"
        res = await bridge.deliver(VoiceUtterance.create(payload_text, mode="steer", stop=False))
        assert res.delivered is True
        assert res.backend == "paseo"
        assert res.target == "agent-1234"
        assert len(captured) == 1
        argv, file_text, prompt_path = captured[0]
        assert "--behavior" in argv and argv[argv.index("--behavior") + 1] == "steer"
        assert "--no-wait" in argv and "--json" in argv
        assert payload_text not in argv  # user text stays strictly inside --prompt-file
        assert file_text == payload_text
        assert not prompt_path.exists()  # temp file cleaned up

        stop_res = await bridge.deliver(VoiceUtterance.create("Stopp sofort", mode="interrupt", stop=True))
        assert stop_res.delivered is True
        assert captured[1][0][captured[1][0].index("--behavior") + 1] == "interrupt"

    asyncio.run(_run())


def test_hub_ws_voice_subscribe_and_zero_duplicate_session_routing():
    async def _run():
        cfg = Config()
        cfg.voice_bridge = "auto"
        hub = Hub(cfg)

        async with ws_serve(
            hub.websocket,
            "127.0.0.1",
            0,
            process_request=hub.process_request,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            session = Session(
                cfg,
                voice_bus=hub.voice_bus,
                voice_host_registry=hub.voice_host_registry,
            )
            session._mcp_driven = True

            received: list[dict] = []
            ack_mode = {"ok": True}

            async def subscriber_client():
                async with websockets.connect(f"ws://127.0.0.1:{port}/v1/voice/subscribe?host=pi") as ws:
                    hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    assert hello["type"] == "voice.subscribed"
                    assert hello["host"] == "pi"
                    while True:
                        raw = await ws.recv()
                        msg = json.loads(raw)
                        if msg.get("type") == "voice.utterance":
                            received.append(msg)
                            await ws.send(
                                json.dumps(
                                    {"type": "voice.ack", "id": msg["id"], "ok": ack_mode["ok"]}
                                )
                            )

            sub_task = asyncio.create_task(subscriber_client())
            try:
                for _ in range(50):
                    if hub.voice_bus.subscriber_count() == 1:
                        break
                    await asyncio.sleep(0.02)
                assert hub.voice_bus.subscriber_count() == 1

                # 1) Host IDLE: pushed over WS, acked, and removed from _pending_steer (no duplicate!)
                delivery = await session._route_voice_utterance("Mach das Haus groesser", allow_local_start=True)
                assert delivery is not None and delivery.delivered is True
                assert delivery.backend == "subscribe"
                assert delivery.target == "pi"
                assert len(received) == 1
                assert received[0]["text"] == "Mach das Haus groesser"
                assert session._pending_steer == []

                # 2) Tool call IN-FLIGHT: kept in _pending_steer for in-band return, NOT pushed to WS!
                session._active_mcp_calls = 1
                try:
                    in_flight = await session._route_voice_utterance("Noch etwas breiter", allow_local_start=True)
                finally:
                    session._active_mcp_calls = 0
                assert in_flight is None
                assert len(received) == 1
                assert session._pending_steer == ["Noch etwas breiter"]
                assert session.consume_steering() == ["Noch etwas breiter"]

                # 3) Subscriber declines (ack ok=False): kept safely in _pending_steer (no silent loss!)
                ack_mode["ok"] = False
                failed = await session._route_voice_utterance("Bitte nicht verlieren", allow_local_start=True)
                assert failed is not None and failed.delivered is False
                assert session._pending_steer == ["Bitte nicht verlieren"]
            finally:
                sub_task.cancel()
                await asyncio.gather(sub_task, return_exceptions=True)

    asyncio.run(_run())


def test_hub_http_voice_poll_and_claude_hook_end_to_end():
    async def _run():
        hook = _load_claude_hook_module()
        cfg = Config()
        hub = Hub(cfg)

        async with ws_serve(
            hub.websocket,
            "127.0.0.1",
            0,
            process_request=hub.process_request,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            base_url = f"http://127.0.0.1:{port}"

            # Start blocking long-poll in worker thread (like Claude Code asyncRewake hook).
            poll_task = asyncio.create_task(
                asyncio.to_thread(hook.poll_once, base_url, host="claude-code", target="", timeout_s=5.0)
            )
            for _ in range(50):
                if hub.voice_bus.poller_count() == 1:
                    break
                await asyncio.sleep(0.02)
            assert hub.voice_bus.poller_count() == 1

            delivery = await hub.voice_bus.deliver(VoiceUtterance.create("Bitte Commit erstellen"))
            assert delivery.delivered is True
            assert delivery.detail == "poll:claude-code"

            utterances = await asyncio.wait_for(poll_task, timeout=5.0)
            assert len(utterances) == 1
            assert utterances[0]["text"] == "Bitte Commit erstellen"

            # Empty timeout exits 0 cleanly; non-loopback URL raises ValueError.
            rc_empty = await asyncio.to_thread(
                hook.main, ["--once", "--base-url", base_url, "--timeout", "0.05"]
            )
            assert rc_empty == 0
            with pytest.raises(ValueError):
                hook.build_poll_url("https://evil.example", host="claude-code", target="", timeout_s=5.0)

    asyncio.run(_run())


def test_hub_rejects_non_loopback_voice_subscribe_and_poll():
    async def _run():
        hub = Hub(Config())

        class _FakeConn:
            remote_address = ("192.168.1.50", 54321)

        class _FakeReq:
            path = "/v1/voice/poll?host=evil&timeout=1"

        resp = await hub.process_request(_FakeConn(), _FakeReq())
        assert resp is not None
        assert resp.status_code == 403

        closed: list[tuple[int, str]] = []

        class _FakeWs:
            remote_address = ("203.0.113.9", 44444)

            async def close(self, code: int, reason: str):
                closed.append((code, reason))

        await hub._voice_subscribe_ws(_FakeWs(), "host=evil")
        assert closed == [(1008, "loopback only")]
        assert hub.voice_bus.subscriber_count() == 0

    asyncio.run(_run())


def test_hub_register_voice_host_persists_target_and_blocks_cwd_config(monkeypatch, tmp_path):
    hub = Hub(Config())
    reg = hub.register_voice_host(host="paseo", paseo_agent_id="855885dd-6396-4e54-b920-5841bef0e095")
    assert reg["ok"] is True
    session = Session(Config(), voice_bus=hub.voice_bus, voice_host_registry=hub.voice_host_registry)
    assert session._resolve_voice_bridge_target() == "855885dd-6396-4e54-b920-5841bef0e095"

    # Untrusted working-directory freefall.toml must NEVER configure voice_bridge or target.
    cwd_cfg = tmp_path / "freefall.toml"
    cwd_cfg.write_text(
        'voice_bridge = "cmd:calc.exe"\nvoice_bridge_target = "hijacked"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [cwd_cfg])
    monkeypatch.delenv("FREEFALL_VOICE_BRIDGE", raising=False)
    monkeypatch.delenv("FREEFALL_VOICE_BRIDGE_TARGET", raising=False)
    loaded = load_config()
    assert loaded.voice_bridge == "auto"
    assert loaded.voice_bridge_target == ""


def test_cmd_voice_bridge_runs_without_shell_and_passes_env(tmp_path):
    async def _run():
        out_file = tmp_path / "voice_out.json"
        helper = tmp_path / "capture.py"
        helper.write_text(
            "import json, os, sys\n"
            f"open({str(out_file)!r}, 'w', encoding='utf-8').write(json.dumps({{'argv': sys.argv[1:], 'env_text': os.environ.get('FREEFALL_VOICE_TEXT'), 'env_mode': os.environ.get('FREEFALL_VOICE_MODE')}}))\n",
            encoding="utf-8",
        )
        template = f'"{sys.executable}" "{helper}" --mode {{mode}} --text {{text}}'
        bridge = CmdVoiceBridge(template)
        tricky = "Hallo & echo PWNED | dir"
        res = await bridge.deliver(VoiceUtterance.create(tricky, mode="steer"))
        assert res.delivered is True
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["env_text"] == tricky
        assert saved["env_mode"] == "steer"
        assert saved["argv"] == ["--mode", "steer", "--text", tricky]

    asyncio.run(_run())


def test_pi_standalone_extension_live_ws_roundtrip_with_node():
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    async def _run():
        cfg = Config()
        hub = Hub(cfg)

        async with ws_serve(
            hub.websocket,
            "127.0.0.1",
            0,
            process_request=hub.process_request,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            script = f"""
import ext, {{ isLoopbackWsUrl }} from {json.dumps(PI_EXTENSION_PATH.as_uri())};
if (isLoopbackWsUrl("ws://evil.example:8765/v1/voice/subscribe")) {{
  throw new Error("non-loopback accepted");
}}
const sent = [];
const handlers = {{}};
const api = {{
  on(name, fn) {{ handlers[name] = fn; }},
  registerCommand() {{}},
  sendUserMessage(content, opts) {{ sent.push({{ content, opts }}); }}
}};
ext(api);
handlers.session_start({{}}, {{ hasUI: true, ui: {{ setStatus() {{}}, notify() {{}} }} }});
const deadline = Date.now() + 6000;
while (sent.length < 1 && Date.now() < deadline) {{
  await new Promise(r => setTimeout(r, 40));
}}
await new Promise(r => setTimeout(r, 150));
handlers.session_shutdown({{}}, {{}});
console.log(JSON.stringify({{ sent }}));
"""
            env = {
                **dict(__import__("os").environ),
                "FREEFALL_VOICE_WS_URL": f"ws://127.0.0.1:{port}/v1/voice/subscribe?host=pi",
            }
            proc = await asyncio.create_subprocess_exec(
                node_exe,
                "--experimental-strip-types",
                "--input-type=module",
                "-e",
                script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            for _ in range(80):
                if hub.voice_bus.subscriber_count() == 1:
                    break
                await asyncio.sleep(0.05)
            assert hub.voice_bus.subscriber_count() == 1

            utterance = VoiceUtterance.create("Mach den Baum gruen")
            delivery = await hub.voice_bus.deliver(utterance)
            assert delivery.delivered is True
            assert delivery.target == "pi"
            # Re-deliver same ID -> Pi extension deduplicates (acks ok=True without second sendUserMessage).
            dup = await hub.voice_bus.deliver(utterance)
            assert dup.delivered is True

            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=8.0)
            assert proc.returncode == 0, err_b.decode("utf-8", errors="replace")
            parsed = json.loads(out_b.decode("utf-8").strip().splitlines()[-1])
            assert parsed["sent"] == [{"content": "Mach den Baum gruen", "opts": {"deliverAs": "steer"}}]

    asyncio.run(_run())
