"""Tests for Headless MCP Mode (--headless / FREEFALL_HEADLESS=1)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from freefall.cli import build_parser
from freefall.mcp import build
from freefall.mcp.headless import (
    CREATE_NO_WINDOW,
    HeadlessManager,
    is_headless_env,
    resolve_headless_mode,
)


class _FakeProc:
    def __init__(self, cmd: list[str], env: dict[str, str], creationflags: int):
        self.cmd = cmd
        self.env = env
        self.creationflags = creationflags
        self.terminated = 0
        self.waited = 0

    def terminate(self):
        self.terminated += 1

    def wait(self, timeout=None):
        self.waited += 1
        return 0


def test_is_headless_env(monkeypatch):
    monkeypatch.delenv("FREEFALL_HEADLESS", raising=False)
    assert is_headless_env() is False

    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("FREEFALL_HEADLESS", val)
        assert is_headless_env() is True

    for val in ("0", "false", "no", ""):
        monkeypatch.setenv("FREEFALL_HEADLESS", val)
        assert is_headless_env() is False


def test_resolve_headless_mode_validation(monkeypatch):
    monkeypatch.delenv("FREEFALL_HEADLESS_MODE", raising=False)
    assert resolve_headless_mode() == "background"
    assert resolve_headless_mode("dry-run") == "dry-run"
    assert resolve_headless_mode("DRIVE") == "drive"

    monkeypatch.setenv("FREEFALL_HEADLESS_MODE", "dry-run")
    assert resolve_headless_mode() == "dry-run"

    with pytest.raises(ValueError):
        resolve_headless_mode("invalid-mode")

    with pytest.raises(ValueError):
        HeadlessManager(mode="bogus")


def test_headless_reuses_existing_hub_without_spawning():
    spawned: list[_FakeProc] = []

    def fake_spawn(cmd, env=None, creationflags=0):
        proc = _FakeProc(cmd, env or {}, creationflags)
        spawned.append(proc)
        return proc

    mgr = HeadlessManager(
        port=8765,
        mode="background",
        spawn_fn=fake_spawn,
        probe_fn=lambda: True,
    )
    status = asyncio.run(mgr.ensure_ready())
    assert status == {
        "reused_hub": True,
        "spawned_brain": False,
        "spawned_client": False,
    }
    assert spawned == []

    # close() must be a safe no-op when reusing an external hub
    mgr.close()
    assert spawned == []


def test_headless_spawns_brain_and_client_drive_consent_and_closes_only_owned(monkeypatch, tmp_path: Path):
    fake_client_bin = tmp_path / "freefall-client.exe"
    fake_client_bin.write_bytes(b"")
    monkeypatch.setenv("FREEFALL_CLIENT_BIN", str(fake_client_bin))

    spawned: list[_FakeProc] = []
    probe_calls = 0

    def fake_probe():
        nonlocal probe_calls
        probe_calls += 1
        # First probe (pre-spawn) is offline; subsequent probes succeed once spawned.
        return probe_calls >= 2

    def fake_spawn(cmd, env=None, creationflags=0):
        proc = _FakeProc(cmd, env or {}, creationflags)
        spawned.append(proc)
        return proc

    mgr = HeadlessManager(
        host="127.0.0.1",
        port=8799,
        mode="drive",
        max_edge=960,
        ready_timeout_s=2.0,
        spawn_fn=fake_spawn,
        probe_fn=fake_probe,
    )
    status = asyncio.run(mgr.ensure_ready())

    assert status == {
        "reused_hub": False,
        "spawned_brain": True,
        "spawned_client": True,
        "mode": "drive",
        "port": 8799,
    }
    assert len(spawned) == 2

    brain_proc, client_proc = spawned
    assert brain_proc.cmd[1:5] == ["-m", "freefall", "serve", "--host"]
    assert "--headless" in brain_proc.cmd
    assert brain_proc.env["FREEFALL_HEADLESS"] == "1"
    assert brain_proc.env["FREEFALL_DEFAULT_MODE"] == "drive"
    assert brain_proc.env["FREEFALL_APPROVAL_MODE"] == "auto"
    assert brain_proc.env["FREEFALL_MAX_EDGE"] == "960"

    assert client_proc.cmd[0] == str(fake_client_bin)
    assert "connect" in client_proc.cmd
    assert "--url" in client_proc.cmd
    assert "ws://127.0.0.1:8799/v1/session" in client_proc.cmd
    assert "--drive-consent" in client_proc.cmd

    if sys.platform == "win32":
        assert brain_proc.creationflags == CREATE_NO_WINDOW
        assert client_proc.creationflags == CREATE_NO_WINDOW

    mgr.close()
    assert brain_proc.terminated == 1
    assert client_proc.terminated == 1

    # Idempotent second close
    mgr.close()
    assert brain_proc.terminated == 1
    assert client_proc.terminated == 1


def test_cli_headless_flags_and_14_mcp_tools():
    parser = build_parser()

    mcp_args = parser.parse_args(["mcp", "--headless", "--headless-mode", "drive"])
    assert mcp_args.headless is True
    assert mcp_args.headless_mode == "drive"

    serve_args = parser.parse_args(["serve", "--headless"])
    assert serve_args.headless is True

    server = build()
    assert len(server._tool_manager._tools) == 15
