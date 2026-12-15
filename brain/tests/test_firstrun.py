"""First-run helpers: doctor fixes in plain words, serve fallbacks, the no-key demo."""

import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import pytest

from ws_test_server import ws_connection

from freefall.cli import build_parser, doctor_fixes, doctor_notes, main, serve_notes
from freefall.commands import Command, parse_all, parse_line
from freefall.config import Config
from freefall.providers import get_provider
from freefall.providers.fake import DEMO_SCRIPT
from freefall.server import Hub
from freefall.server.dispatch import DryRunOnly, WireSink
from freefall.server.session import HEADER, Session

ALL_OK = [("Screen Recording", "ok", ""), ("Input Monitoring", "ok", ""), ("Post events", "ok", ""),
          ("Accessibility", "ok", ""), ("Microphone", "ok", "")]


def _clear_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                 "OPENROUTER_API_KEY", "TYPESAFE_API_KEY", "DEEPSEEK_API_KEY", "OPENCODE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_doctor_all_good(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert doctor_fixes(ALL_OK, {"openrouter", "openai"}, set(), Config()) == []
    assert doctor_notes(Config()) == []


def test_doctor_explains_missing_permissions_and_keys(monkeypatch):
    _clear_keys(monkeypatch)
    perms = [("Screen Recording", "MISSING", ""), ("Accessibility", "ok", ""), ("Microphone", "DENIED", "")]
    fixes = doctor_fixes(perms, set(), set(), Config(), host_app="Terminal")
    text = "\n".join(fixes)
    assert len(fixes) == 3
    assert "Screen Recording is off" in text and "turn on Terminal" in text
    assert "Privacy_ScreenCapture" in text
    assert "Microphone is blocked for Terminal" in text
    assert "No model is reachable" in text and "fake:demo" in text
    assert not any("MISSING" in f for f in fixes)
    assert "offline 'local' checker" in doctor_notes(Config())[0]


def test_doctor_points_to_a_model_you_have_a_key_for(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    fixes = doctor_fixes(ALL_OK, {"gemini"}, set(), Config(provider="anthropic:claude-haiku-5-5"))
    assert any("needs ANTHROPIC_API_KEY" in f and "--provider gemini:" in f for f in fixes)


def test_doctor_local_server_counts_as_a_model(monkeypatch):
    _clear_keys(monkeypatch)
    fixes = doctor_fixes(ALL_OK, set(), {"ollama"}, Config(provider="ollama:llama3", decider="local"))
    assert fixes == []


def test_serve_falls_back_to_local_decider(monkeypatch):
    _clear_keys(monkeypatch)
    cfg = Config(provider="fake:demo", decider="openai:gpt-6-luna")
    notes = serve_notes(cfg)
    assert cfg.decider == "local" and len(notes) == 1 and "offline" in notes[0]
    cfg = Config(provider="openrouter:google/gemini-3.1-flash-lite", decider="local")
    assert "OPENROUTER_API_KEY" in serve_notes(cfg)[0]


def test_serve_parser_accepts_provider_flags():
    args = build_parser().parse_args(["serve", "--port", "9999", "--provider", "fake:demo", "--decider", "local"])
    assert args.port == 9999 and args.provider == "fake:demo"


def test_demo_script_is_valid_and_harmless():
    parsed = parse_all(DEMO_SCRIPT, width=1280, height=800)
    assert all(isinstance(p, Command) for p in parsed), parsed
    assert [p.verb for p in parsed] ==["say", "move", "click", "type", "done"]
    assert get_provider("fake:demo", Config()).scripts == [DEMO_SCRIPT]


def _frame(seq=1):
    buf = BytesIO()
    Image.new("RGB", (1280, 800), "white").save(buf, "JPEG")
    return HEADER.pack(1, 0.5, seq) + buf.getvalue()


async def _send(ws, kind, **data):
    await ws.send(json.dumps(dict(type=kind, data=data)))


def test_demo_runs_end_to_end_in_dry_run():
    """What the app's "Try a dry run" button does, with no key and no network."""

    async def run():
        hub = Hub(Config(provider="fake:demo", decider="local"))
        with TemporaryDirectory() as tmp:
            async with ws_connection(hub.websocket, Path(tmp) / "ws") as ws:
                await _send(ws, "session.create", mode="dry-run", modes=["dry-run"])
                await ws.send(_frame())
                await _send(ws, "input.text.append", text="show me a dry run")
                lines, said = [], []
                async with asyncio.timeout(10):
                    while True:
                        ev = json.loads(await ws.recv())
                        d = ev["data"]
                        if ev["type"] == "computer.commands":
                            for c in d["cmds"]:
                                lines.append(c["line"])
                                await _send(ws, "computer.command.results",
                                            results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)])
                        elif ev["type"] == "say":
                            said.append(d["text"])
                        elif ev["type"] == "error":
                            raise AssertionError(d)
                        elif ev["type"] == "task.updated" and d["state"] in ("done", "stopped"):
                            assert d["state"] == "done", d
                            break
                return lines, said

    lines, said = asyncio.run(run())
    assert any(line.startswith("click") for line in lines)
    assert any(line.startswith("type") for line in lines)


@asynccontextmanager
async def _session(cfg, mode):
    hub = Hub(cfg)
    with TemporaryDirectory() as tmp:
        async with ws_connection(hub.websocket, Path(tmp) / "ws") as ws:
            await _send(ws, "session.create", mode=mode, modes=["dry-run", "background", "drive"],
                        drive_consent=True)
            await ws.send(_frame())
            async with asyncio.timeout(5):
                while not hub.sessions:
                    await asyncio.sleep(0.01)
            yield ws, next(iter(hub.sessions))


@pytest.mark.parametrize("mode", ["background", "drive"])
def test_scripted_model_never_acts_outside_dry_run(mode):
    """Demo picked, Drive allowed: the scripted click and typing must not reach a real app."""

    async def run():
        async with _session(Config(provider="fake:demo", decider="local"), mode) as (ws, s):
            await _send(ws, "input.text.append", text="hi")
            async with asyncio.timeout(5):
                while True:
                    ev = json.loads(await ws.recv())
                    assert ev["type"] != "computer.commands", ev
                    if ev["type"] == "error":
                        assert ev["data"]["code"] == "dry_run_only", ev
                        assert "dry-run only" in ev["data"]["message"]
                        break
            # The MCP/control path and a per-task provider override are refused too.
            with pytest.raises(DryRunOnly):
                await s.call("run_task", text="hi", mode=mode)
            assert s.job is None and s.mode == mode

    asyncio.run(run())


def test_per_task_scripted_provider_refused_outside_dry_run():
    async def run():
        async with _session(Config(provider="openrouter:some/model", decider="local"), "background") as (_, s):
            with pytest.raises(DryRunOnly):
                await s.call("run_task", text="hi", provider="fake:demo")
            assert s.job is None

    asyncio.run(run())


def test_scripted_sink_refuses_each_line_outside_dry_run():
    """Defence in depth: even if the mode changed mid-task, scripted lines stay unsent."""
    s = Session(Config())
    s.mode = "background"
    res = asyncio.run(WireSink(s, scripted=True).execute(parse_line("click 640 360"), None))
    assert res.error == "dry_run_only"
    s.tasks.close()


def test_cli_refuses_live_with_scripted_model(capsys):
    assert main(["run", "--live", "--yes-live", "--provider", "fake:demo", "--text", "hi", "--no-tap"]) == 2
    assert "dry-run only" in capsys.readouterr().out
