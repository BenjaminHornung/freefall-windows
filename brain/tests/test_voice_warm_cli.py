from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_config
from freefall.providers.anthropic import build_payload
from freefall.providers.base import Message
from freefall.voice.prompt import (
    REFLEX_SYSTEM_PROMPT,
    build_reflex_prefix,
    build_reflex_user_turn,
    parse_micro_program_response,
)
from freefall.voice.reflex.base import ReflexPlanResult, ReflexTurnContext, coerce_turn_context
from freefall.voice.reflex.pi_rpc import PiRpcBrain
from freefall.voice.reflex.stream_cli import (
    STREAM_CLI_PRESETS,
    StreamCliBrain,
    StreamCliProfile,
    get_stream_cli_profile,
)


def _wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _pid_alive(pid)


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == still_active)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_reflex_prefix_is_byte_stable_and_static():
    prefix_a = build_reflex_prefix()
    prefix_b = build_reflex_prefix()
    assert prefix_a == prefix_b == REFLEX_SYSTEM_PROMPT
    assert len(prefix_a.encode("utf-8")) >= 2000
    assert len(prefix_a.split()) >= 512

    lower = prefix_a.lower()
    for required in ("click ui:\"", "click text:\"", "type ui:\"", "wait_settle", "expect", "scroll", "press", "ctrl+l"):
        assert required in lower, required
    assert "cmd+" not in lower
    assert "win+l" not in lower
    assert prefix_a.count("DE:") >= 6 and prefix_a.count("EN:") >= 6

    turn_a = build_reflex_user_turn(
        "UTTERANCE-AAA",
        active_window="Notepad - AAA",
        screen_summary="DIFF-AAA: Save button visible",
        ledger_tail="LEDGER-AAA click ui:\"Datei\"",
    )
    turn_b = build_reflex_user_turn(
        "UTTERANCE-BBB",
        active_window="Chrome - BBB",
        screen_summary="DIFF-BBB: dialog opened",
        ledger_tail="LEDGER-BBB press ctrl+s",
    )
    assert build_reflex_prefix() == prefix_a
    for marker in ("AAA", "DIFF-AAA", "LEDGER-AAA", "UTTERANCE-AAA"):
        assert marker in turn_a
        assert marker not in prefix_a
    for marker in ("BBB", "DIFF-BBB", "LEDGER-BBB", "UTTERANCE-BBB"):
        assert marker in turn_b
        assert marker not in prefix_a
    assert turn_a.index("Notepad - AAA") < turn_a.index("DIFF-AAA") < turn_a.index("LEDGER-AAA") < turn_a.index("UTTERANCE-AAA")


def test_parse_micro_program_response_filters_prose_and_fences():
    raw = """
Here is the plan:
```text
- click ui:"Save"
2. type ui:"Search" "hello world"
click text:"OK"
wait_settle
expect text:"Saved" 2000
scroll 640 500 0 600
press ctrl+l
```
This prose line must be ignored.
SAY: "Erledigt."
HANDOFF: "needs login"
"""
    assert parse_micro_program_response(raw) == [
        'click ui:"Save"',
        'type ui:"Search" "hello world"',
        'click text:"OK"',
        "wait_settle",
        'expect text:"Saved" 2000',
        "scroll 640 500 0 600",
        "press ctrl+l",
        "SAY: Erledigt.",
        "HANDOFF: needs login",
    ]


def test_router_dict_context_is_accepted():
    ctx = coerce_turn_context({"window": "Editor", "app": "Chrome"})
    assert ctx.active_window == "Editor"
    assert "Chrome" in ctx.screen_summary
    explicit = coerce_turn_context(
        {"active_window": "Editor", "screen_summary": "DIFF", "ledger_tail": ["a", "b"]}
    )
    assert explicit.active_window == "Editor"
    assert explicit.screen_summary == "DIFF"
    assert explicit.ledger_tail == "a\nb"


def test_stream_cli_presets_use_verified_flags():
    assert set(STREAM_CLI_PRESETS) == {"claude-haiku", "claude-sonnet", "agy-hydrogen", "agy-flash"}
    claude = get_stream_cli_profile("claude-haiku").command_argv(system_prompt_file="C:/tmp/p.txt")
    assert claude[:1] == ["claude"]
    assert "-p" in claude
    assert claude[claude.index("--input-format") + 1] == "stream-json"
    assert claude[claude.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in claude
    assert claude[claude.index("--system-prompt-file") + 1] == "C:/tmp/p.txt"
    assert claude[claude.index("--tools") + 1] == ""
    assert "--exclude-dynamic-system-prompt-sections" in claude
    assert claude[claude.index("--model") + 1] == "haiku"
    sonnet = get_stream_cli_profile("claude-sonnet").command_argv(system_prompt_file="C:/tmp/p.txt")
    assert sonnet[sonnet.index("--model") + 1] == "sonnet"

    for name in ("agy-hydrogen", "agy-flash"):
        agy = get_stream_cli_profile(name).command_argv()
        assert agy[0] == "agy"
        assert "-p" in agy and agy[agy.index("-p") + 1] == ""
        assert agy[agy.index("--input-format") + 1] == "stream-json"
        assert agy[agy.index("--output-format") + 1] == "stream-json"
        assert "--model" in agy
        assert "--effort" not in agy

    custom = StreamCliProfile.from_command("mine", "fake-cli --model x --system-prompt-file {system_prompt_file}")
    assert custom.system_prompt_delivery == "file"
    assert custom.command_argv(system_prompt_file="p.txt")[-1] == "p.txt"


FAKE_STREAM_CLI = r'''
import json, os, pathlib, sys

dialect = sys.argv[1]
prompt_arg = sys.argv[2] if len(sys.argv) > 2 else None
log_path = os.environ.get("FAKE_LOG")
crash_marker = os.environ.get("FAKE_CRASH_MARKER")

def log_event(obj):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

prompt_content = None
if prompt_arg:
    p = pathlib.Path(prompt_arg)
    if p.exists():
        prompt_content = p.read_text(encoding="utf-8")
log_event({"kind": "start", "pid": os.getpid(), "argv": sys.argv[1:], "prompt_file": prompt_arg, "prompt_content": prompt_content})

if dialect == "agy":
    emit({"event": "init", "conversation_id": "fake", "init": {"model": "fake"}})

turn = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if dialect == "claude":
        assert msg.get("type") == "user", msg
        assert msg["message"]["role"] == "user", msg
        text = "".join(b.get("text", "") for b in msg["message"]["content"] if b.get("type") == "text")
    else:
        assert msg.get("event") == "user", msg
        content = msg["message"]["content"]
        text = content if isinstance(content, str) else "".join(b.get("text", "") for b in content if b.get("type") == "text")
    log_event({"kind": "prompt", "pid": os.getpid(), "text": text})
    if crash_marker and "CRASH_ONCE" in text:
        marker = pathlib.Path(crash_marker)
        if not marker.exists():
            marker.write_text("crashed", encoding="utf-8")
            sys.exit(7)
    turn += 1
    reply = f"SAY: pid={os.getpid()} turn={turn}"
    cache_read = 50 if turn > 1 else 0
    if dialect == "claude":
        emit({"type": "system", "subtype": "init", "session_id": "fake"})
        emit({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": reply}], "usage": {"input_tokens": 1, "cache_read_input_tokens": cache_read}}})
        emit({"type": "result", "subtype": "success", "is_error": False, "result": reply, "usage": {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": cache_read}})
    else:
        emit({"event": "step_update", "step_type": "text", "text_delta": reply})
        emit({"event": "result", "result": {"conversation_id": "fake", "status": "SUCCESS", "response": reply, "error": "", "duration_seconds": 0, "num_turns": 1, "usage": {"input_tokens": 1, "output_tokens": 1, "thinking_tokens": 0, "cache_read_tokens": cache_read, "total_tokens": 2}}})
'''


def _read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reply_pid_and_turn(result: ReflexPlanResult) -> tuple[int, int]:
    assert result.say and result.say.startswith("pid="), result.say
    pid_part, turn_part = result.say.split(" ", 1)
    return int(pid_part[4:]), int(turn_part[5:])


@pytest.mark.parametrize("dialect", ["claude", "agy"])
def test_warm_stream_cli_reuse_rollover_crash_and_close(tmp_path, dialect):
    stub = tmp_path / "fake_stream_cli.py"
    stub.write_text(textwrap.dedent(FAKE_STREAM_CLI), encoding="utf-8")
    log_path = tmp_path / "stream.log"
    crash_marker = tmp_path / "crashed.marker"
    env = {
        "FAKE_LOG": str(log_path),
        "FAKE_CRASH_MARKER": str(crash_marker),
    }
    if dialect == "claude":
        profile = StreamCliProfile.from_command(
            "fake-claude",
            [sys.executable, "-u", str(stub), "claude", "{system_prompt_file}"],
            dialect="claude",
            system_prompt_delivery="file",
        )
    else:
        profile = StreamCliProfile.from_command(
            "fake-agy",
            [sys.executable, "-u", str(stub), "agy"],
            dialect="agy",
            system_prompt_delivery="first_turn",
        )

    async def run() -> None:
        brain = StreamCliBrain(profile, timeout_s=5.0, max_turns=3, idle_ttl_s=60.0, env=env)
        assert not brain.is_warm
        await brain.warm()
        assert brain.is_warm
        pid0 = brain.pid
        assert pid0 is not None

        r1 = await brain.plan(
            "Klick Speichern",
            ReflexTurnContext(active_window="AAA", screen_summary="SCREEN-AAA", ledger_tail="LEDGER-AAA"),
        )
        r2 = await brain.plan(
            "Click Save",
            {"active_window": "BBB", "screen_summary": "SCREEN-BBB", "ledger_tail": "LEDGER-BBB"},
        )
        r3 = await brain.plan("Click OK", ReflexTurnContext(active_window="Editor", screen_summary="SCREEN-CCC"))
        assert brain.pid == pid0
        child_pid1, turn1 = _reply_pid_and_turn(r1)
        child_pid2, turn2 = _reply_pid_and_turn(r2)
        child_pid3, turn3 = _reply_pid_and_turn(r3)
        assert child_pid1 == child_pid2 == child_pid3 and (turn1, turn2, turn3) == (1, 2, 3)
        assert r1.lines == [] and r1.handoff is None
        assert r1.backend == profile.name and r1.turn_count == 1 and r2.turn_count == 2 and r3.turn_count == 3
        assert r1.cache_hit is False and r2.cache_hit is True
        assert r1.latency_ms >= 0.0 and r2.latency_ms >= 0.0

        # max_turns=3 rolls over; the first turn on the new process crashes once and is retried on a fresh process.
        r4 = await brain.plan("CRASH_ONCE bitte", ReflexTurnContext())
        assert r4.turn_count == 4
        wrapper_after = brain.pid
        child_pid4, turn4 = _reply_pid_and_turn(r4)
        assert wrapper_after is not None and wrapper_after != pid0
        assert child_pid4 != child_pid1 and turn4 == 1

        r5 = await brain.plan("Click OK", ReflexTurnContext())
        assert brain.pid == wrapper_after
        child_pid5, turn5 = _reply_pid_and_turn(r5)
        assert child_pid5 == child_pid4 and turn5 == 2 and r5.turn_count == 5

        # External crash between turns is detected and recovered transparently.
        os.kill(child_pid5, signal.SIGTERM)
        for _ in range(100):
            if not brain.is_warm:
                break
            await asyncio.sleep(0.02)
        assert not brain.is_warm
        r6 = await brain.plan("After crash", ReflexTurnContext())
        wrapper_final = brain.pid
        child_pid6, turn6 = _reply_pid_and_turn(r6)
        assert wrapper_final is not None and wrapper_final != wrapper_after
        assert child_pid6 != child_pid5 and turn6 == 1 and r6.turn_count == 6

        await brain.close()
        await brain.close()
        assert not brain.is_warm and brain.pid is None
        assert _wait_pid_gone(wrapper_final) and _wait_pid_gone(child_pid6)

    asyncio.run(run())

    entries = _read_log(log_path)
    starts = [e for e in entries if e["kind"] == "start"]
    prompts = [e for e in entries if e["kind"] == "prompt"]
    # pid0 (3 turns), rollover process (crashed), retry process (2 turns), external-crash recovery process
    assert len(starts) == 4
    assert len({e["pid"] for e in starts}) == 4
    assert any("CRASH_ONCE bitte" in e["text"] for e in prompts)
    assert any("SCREEN-AAA" in e["text"] and "LEDGER-AAA" in e["text"] and "AAA" in e["text"] for e in prompts)

    prefix = build_reflex_prefix()
    if dialect == "claude":
        assert all(e["prompt_content"] == prefix for e in starts)
        assert all(prefix not in e["text"] for e in prompts)
        prompt_file = starts[0]["prompt_file"]
        assert prompt_file and not os.path.exists(prompt_file)
    else:
        seen_pids: set[int] = set()
        for entry in prompts:
            if entry["pid"] not in seen_pids:
                seen_pids.add(entry["pid"])
                assert entry["text"].startswith(prefix)
            else:
                assert not entry["text"].startswith(prefix)
                assert "OUTPUT CONTRACT" not in entry["text"]


FAKE_PI_RPC = r'''
import json, os, pathlib, sys

log_path = os.environ.get("FAKE_LOG")
crash_marker = os.environ.get("FAKE_CRASH_MARKER")

def log_event(obj):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

log_event({"kind": "start", "pid": os.getpid(), "argv": sys.argv[1:]})
turn = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    kind = msg.get("type")
    if kind == "prompt":
        text = msg.get("message", "")
        log_event({"kind": "prompt", "pid": os.getpid(), "text": text})
        if crash_marker and "CRASH_ONCE" in text:
            marker = pathlib.Path(crash_marker)
            if not marker.exists():
                marker.write_text("crashed", encoding="utf-8")
                sys.exit(7)
        turn += 1
        reply = f"SAY: pid={os.getpid()} turn={turn}"
        cache_read = 50 if turn > 1 else 0
        emit({"type": "extension_ui_request", "id": "n1", "method": "notify", "message": "working"})
        emit({"id": msg.get("id"), "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
        emit({"type": "turn_start"})
        emit({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "ignored"}, "usage": {}})
        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": reply}], "usage": {"input": 1, "output": 1, "cacheRead": cache_read, "cacheWrite": 0}, "stopReason": "stop"}})
        emit({"type": "agent_settled", "aborted": False})
    elif kind == "get_state":
        emit({"id": msg.get("id"), "type": "response", "command": "get_state", "success": True, "data": {"model": {}}})
'''


def test_warm_pi_rpc_reuse_rollover_crash_and_close(tmp_path):
    stub = tmp_path / "fake_pi_rpc.py"
    stub.write_text(textwrap.dedent(FAKE_PI_RPC), encoding="utf-8")
    log_path = tmp_path / "pi.log"
    crash_marker = tmp_path / "pi-crashed.marker"
    env = {
        "FAKE_LOG": str(log_path),
        "FAKE_CRASH_MARKER": str(crash_marker),
    }
    brain = PiRpcBrain(
        command=[sys.executable, "-u", str(stub)],
        timeout_s=5.0,
        max_turns=3,
        idle_ttl_s=60.0,
        env=env,
    )
    assert brain.command_argv[:3] == [sys.executable, "-u", str(stub)]
    default_argv = PiRpcBrain(provider="openrouter", model="fast-model").command_argv
    assert "--mode" in default_argv and default_argv[default_argv.index("--mode") + 1] == "rpc"
    assert "--no-session" in default_argv
    assert default_argv[default_argv.index("--provider") + 1] == "openrouter"
    assert default_argv[default_argv.index("--model") + 1] == "fast-model"

    async def run() -> None:
        assert not brain.is_warm
        await brain.warm()
        assert brain.is_warm
        pid0 = brain.pid
        assert pid0 is not None

        r1 = await brain.plan("Klick Speichern", ReflexTurnContext(active_window="AAA", screen_summary="SCREEN-AAA", ledger_tail="LEDGER-AAA"))
        r2 = await brain.plan("Click Save", {"active_window": "BBB", "screen_summary": "SCREEN-BBB", "ledger_tail": "LEDGER-BBB"})
        r3 = await brain.plan("Click OK", ReflexTurnContext(active_window="Editor", screen_summary="SCREEN-CCC"))
        assert brain.pid == pid0
        child_pid1, turn1 = _reply_pid_and_turn(r1)
        child_pid2, turn2 = _reply_pid_and_turn(r2)
        child_pid3, turn3 = _reply_pid_and_turn(r3)
        assert child_pid1 == child_pid2 == child_pid3 and (turn1, turn2, turn3) == (1, 2, 3)
        assert r1.lines == [] and r1.handoff is None
        assert r1.backend == "pi-fast" and r1.turn_count == 1 and r2.turn_count == 2 and r3.turn_count == 3
        assert r1.cache_hit is False and r2.cache_hit is True

        r4 = await brain.plan("CRASH_ONCE bitte", ReflexTurnContext())
        assert r4.turn_count == 4
        wrapper_after = brain.pid
        child_pid4, turn4 = _reply_pid_and_turn(r4)
        assert wrapper_after is not None and wrapper_after != pid0
        assert child_pid4 != child_pid1 and turn4 == 1

        r5 = await brain.plan("Click OK", ReflexTurnContext())
        assert brain.pid == wrapper_after
        child_pid5, turn5 = _reply_pid_and_turn(r5)
        assert child_pid5 == child_pid4 and turn5 == 2 and r5.turn_count == 5

        os.kill(child_pid5, signal.SIGTERM)
        for _ in range(100):
            if not brain.is_warm:
                break
            await asyncio.sleep(0.02)
        assert not brain.is_warm
        r6 = await brain.plan("After crash", ReflexTurnContext())
        wrapper_final = brain.pid
        child_pid6, turn6 = _reply_pid_and_turn(r6)
        assert wrapper_final is not None and wrapper_final != wrapper_after
        assert child_pid6 != child_pid5 and turn6 == 1 and r6.turn_count == 6

        await brain.close()
        assert not brain.is_warm and brain.pid is None
        assert _wait_pid_gone(wrapper_final) and _wait_pid_gone(child_pid6)

    asyncio.run(run())

    entries = _read_log(log_path)
    starts = [e for e in entries if e["kind"] == "start"]
    prompts = [e for e in entries if e["kind"] == "prompt"]
    assert len(starts) == 4
    assert len({e["pid"] for e in starts}) == 4
    prefix = build_reflex_prefix()
    seen_pids: set[int] = set()
    for entry in prompts:
        if entry["pid"] not in seen_pids:
            seen_pids.add(entry["pid"])
            assert entry["text"].startswith(prefix)
        else:
            assert not entry["text"].startswith(prefix)
            assert "OUTPUT CONTRACT" not in entry["text"]
    assert any("SCREEN-AAA" in e["text"] and "LEDGER-AAA" in e["text"] for e in prompts)


def test_voice_config_and_cwd_untrusted_keys(monkeypatch, tmp_path, caplog):
    required_untrusted = {
        "voice_cli_command",
        "on_voice_complete",
        "voice_backend",
        "voice_stt",
        "voice",
    }
    assert required_untrusted <= set(CWD_CONFIG_UNTRUSTED)

    cwd_config = tmp_path / "freefall.toml"
    cwd_config.write_text(
        """
voice_mode = "ptt"
voice_stt = "evil:stt"
voice_backend = "evil-backend"
voice_cli_command = "powershell -c evil"
on_voice_complete = "powershell -c evil2"
voice_hotkey = "ctrl+alt+evil"

[voice]
mode = "hands_free"
stt = "evil:table-stt"
backend = "evil-table-backend"
cli_command = "evil-table-command"
on_complete = "evil-table-hook"
""".lstrip(),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [cwd_config])
    monkeypatch.delenv("FREEFALL_VOICE_CLI_COMMAND", raising=False)
    monkeypatch.delenv("FREEFALL_ON_VOICE_COMPLETE", raising=False)

    caplog.set_level(logging.WARNING, logger="freefall.config")
    cfg = load_config()
    defaults = Config()
    assert cfg.voice_mode == defaults.voice_mode
    assert cfg.voice_stt == "local:cohere-nano"
    assert cfg.voice_backend == defaults.voice_backend
    assert cfg.voice_cli_command == ""
    assert cfg.on_voice_complete == ""
    assert cfg.voice_hotkey == defaults.voice_hotkey
    warning = caplog.text.lower()
    assert "untrusted" in warning and "voice" in warning

    explicit = load_config(cwd_config)
    assert explicit.voice_mode == "hands_free"
    assert explicit.voice_stt == "evil:table-stt"
    assert explicit.voice_backend == "evil-table-backend"
    assert explicit.voice_cli_command == "evil-table-command"
    assert explicit.on_voice_complete == "evil-table-hook"
    assert explicit.voice_hotkey == "ctrl+alt+evil"

    user_config = tmp_path / "user.toml"
    user_config.write_text(
        """
[voice]
mode = "ptt"
stt = "local:cohere-nano"
backend = "agy-hydrogen"
cli_command = "custom-cli --flag"
hotkey = "ctrl+shift+space"
on_complete = "notify-send done"
""".lstrip(),
        encoding="utf-8",
    )
    trusted = load_config(user_config)
    assert trusted.voice_mode == "ptt"
    assert trusted.voice_backend == "agy-hydrogen"
    assert trusted.voice_cli_command == "custom-cli --flag"
    assert trusted.on_voice_complete == "notify-send done"


def test_anthropic_system_prompt_has_ephemeral_cache_control():
    prefix = build_reflex_prefix()
    payload = build_payload(
        "claude-haiku-5-5",
        [Message("system", prefix), Message("user", "Klick Speichern")],
        [],
        64,
    )
    assert payload["system"] == [
        {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}
    ]
    no_system = build_payload("claude-haiku-5-5", [Message("user", "hi")], [], 64)
    assert "system" not in no_system
