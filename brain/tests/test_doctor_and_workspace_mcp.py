"""Tests for freefall_workspace MCP/Session wiring, Windows doctor checks, and workspace CLI."""
from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

import freefall
import freefall.cli as cli
from freefall.cli import _windows_capabilities, doctor_fixes, doctor_notes, main
from freefall.config import Config
from freefall.mcp import build
from freefall.server.session import Session


KEY_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "TYPESAFE_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "DEEPGRAM_API_KEY",
    "FREEFALL_DEXTER_KEY",
)


def _clear_keys(monkeypatch):
    for name in KEY_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _install_workspace_module(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "freefall.workspace", module)
    monkeypatch.setattr(freefall, "workspace", module, raising=False)


def test_freefall_workspace_tool_registers_and_passes_subop():
    class RecordingBridge:
        def __init__(self):
            self.calls = []

        async def call(self, op, **kwargs):
            self.calls.append((op, kwargs))
            return {"ok": True, "subop": kwargs.get("subop")}

        async def close(self):
            pass

    async def run():
        bridge = RecordingBridge()
        mcp = build(bridge)
        tools = mcp._tool_manager._tools
        assert "freefall_workspace" in tools
        assert len(tools) == 14

        fn = tools["freefall_workspace"].fn
        result = await fn(op="pip_open", mode="pip", target="notepad.exe", width=800, height=500)
        assert result == {"ok": True, "subop": "pip_open"}
        op, kwargs = bridge.calls[0]
        assert op == "workspace"
        assert kwargs["subop"] == "pip_open"
        assert "op" not in kwargs
        assert kwargs == {
            "subop": "pip_open",
            "mode": "pip",
            "target": "notepad.exe",
            "exe": None,
            "args": None,
            "display_id": None,
            "width": 800,
            "height": 500,
            "offscreen": True,
        }

        await fn()
        op, kwargs = bridge.calls[1]
        assert op == "workspace"
        assert kwargs["subop"] == "status"
        assert kwargs["mode"] == "auto" and kwargs["width"] == 640 and kwargs["height"] == 400
        assert kwargs["offscreen"] is True

        await fn(op="unpark", target="notepad.exe", offscreen=False)
        op, kwargs = bridge.calls[2]
        assert op == "workspace" and kwargs["subop"] == "unpark"
        assert kwargs["target"] == "notepad.exe" and kwargs["offscreen"] is False

    asyncio.run(run())


def test_session_workspace_dispatches_to_local_manager_and_closes(monkeypatch):
    calls = []

    class VirtualWorkspaceManager:
        def __init__(self):
            self.closed = False

        def handle_op(self, op, **kwargs):
            calls.append((op, kwargs))
            return {"ok": True, "op": op, "mode": kwargs.get("mode")}

        def close(self):
            self.closed = True

    manager = VirtualWorkspaceManager()
    module = types.ModuleType("freefall.workspace")
    module.get_default_manager = lambda: manager
    module.workspace_status = lambda: {"displays": [], "virtual_displays": []}
    _install_workspace_module(monkeypatch, module)

    async def run():
        session = Session(Config(decider="local"))
        try:
            result = await session.call("workspace", subop="status", mode="auto")
            assert result["ok"] is True and result["op"] == "status"
            await session.call(
                "workspace",
                subop="pip_open",
                mode="pip",
                target="notepad.exe",
                width=640,
                height=400,
            )
            await session.call(
                "workspace",
                subop="attach",
                mode="pip",
                target="notepad.exe",
                offscreen=False,
            )
        finally:
            await session.close()
        assert calls[0][0] == "status"
        assert calls[0][1]["mode"] == "auto"
        assert calls[1] == (
            "pip_open",
            {
                "mode": "pip",
                "target": "notepad.exe",
                "exe": None,
                "args": [],
                "display_id": None,
                "width": 640,
                "height": 400,
                "offscreen": True,
            },
        )
        assert calls[2][0] == "attach"
        assert calls[2][1]["offscreen"] is False
        assert manager.closed is True

    asyncio.run(run())


def test_session_workspace_without_module_returns_structured_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "freefall.workspace", None)
    monkeypatch.delattr(freefall, "workspace", raising=False)

    async def run():
        session = Session(Config(decider="local"))
        try:
            result = await session.call("workspace", subop="status")
            assert result["ok"] is False
            assert "workspace" in result["error"].lower()
        finally:
            await session.close()

    asyncio.run(run())


def test_session_workspace_forwards_over_ws_when_capability_advertised():
    class MockWs:
        def __init__(self, session):
            self.session = session
            self.sent = []

        async def send(self, payload):
            envelope = json.loads(payload)
            self.sent.append(envelope)
            if envelope["type"] == "workspace.op":
                data = envelope["data"]
                await self.session.receive(
                    json.dumps(
                        {
                            "type": "workspace.result",
                            "id": "wres_1",
                            "session": self.session.id,
                            "ts": 1.0,
                            "data": {
                                "req_id": data["req_id"],
                                "ok": True,
                                "op": data["op"],
                                "mode": data["mode"],
                                "target": data["target"],
                            },
                        }
                    )
                )

    async def run():
        session = Session(Config(decider="local"))
        session.ws = MockWs(session)
        session.local = False
        session.capabilities = {"workspace.vdd_pip"}
        try:
            result = await session.call(
                "workspace",
                subop="pip_open",
                mode="pip",
                target="notepad.exe",
                width=800,
                height=450,
            )
            assert result["ok"] is True and result["op"] == "pip_open"
            sent = [event for event in session.ws.sent if event["type"] == "workspace.op"]
            assert len(sent) == 1
            data = sent[0]["data"]
            assert data["op"] == "pip_open" and data["mode"] == "pip"
            assert data["target"] == "notepad.exe" and data["width"] == 800 and data["height"] == 450
            assert data["offscreen"] is True
            assert data["req_id"]
        finally:
            await session.close()

    asyncio.run(run())


def test_session_workspace_unwraps_rust_result_data_and_merges_errors():
    class MockWs:
        def __init__(self, session):
            self.session = session
            self.sent = []
            self.count = 0

        async def send(self, payload):
            envelope = json.loads(payload)
            self.sent.append(envelope)
            if envelope["type"] != "workspace.op":
                return
            data = envelope["data"]
            self.count += 1
            if self.count == 1:
                reply = {
                    "req_id": data["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {
                        "op": data["op"],
                        "mode": data["mode"],
                        "isolation": "offscreen_pip",
                        "pip_open": True,
                        "pip_hwnd": 9001,
                        "source_hwnd": 111,
                        "source_size": [1280, 720],
                        "title": "Freefall PiP · Notepad",
                        "parked_offscreen": True,
                        "display_id": 2,
                        "rect": [12000, 0, 640, 400],
                    },
                }
            else:
                reply = {
                    "req_id": data["req_id"],
                    "ok": False,
                    "error": "no window matched target",
                    "data": {},
                }
            await self.session.receive(
                json.dumps(
                    {
                        "type": "workspace.result",
                        "id": "wres",
                        "session": self.session.id,
                        "ts": 1.0,
                        "data": reply,
                    }
                )
            )

    async def run():
        session = Session(Config(decider="local"))
        session.ws = MockWs(session)
        session.local = False
        session.capabilities = {"workspace.vdd_pip"}
        try:
            result = await session.call(
                "workspace",
                subop="pip_open",
                mode="pip",
                target="notepad.exe",
                width=640,
                height=400,
                offscreen=False,
            )
            assert result["ok"] is True
            assert result["op"] == "pip_open"
            assert result["isolation"] == "offscreen_pip"
            assert result["title"] == "Freefall PiP · Notepad"
            assert result["source_hwnd"] == 111 and result["rect"] == [12000, 0, 640, 400]
            assert "data" not in result and "req_id" not in result
            assert "error" not in result

            failure = await session.call("workspace", subop="status")
            assert failure == {
                "ok": False,
                "op": "status",
                "error": "no window matched target",
            }

            sent = [e["data"] for e in session.ws.sent if e["type"] == "workspace.op"]
            assert sent[0]["offscreen"] is False
            assert sent[1]["offscreen"] is True
        finally:
            await session.close()

    asyncio.run(run())


def test_doctor_windows_zero_api_dexter_mode_has_no_false_positive_fix(monkeypatch):
    _clear_keys(monkeypatch)
    windows_perms = [
        ("Screen capture", "ok", "capture"),
        ("Input injection", "limited", "elevated targets need admin"),
        ("Microphone", "not checked", "--voice"),
    ]
    cfg = Config(decider="local", pointer="dexter")
    fixes = doctor_fixes(windows_perms, set(), set(), cfg)
    assert not any("No model is reachable" in fix for fix in fixes)
    fix_text = "\n".join(fixes)
    for forbidden in ("x-apple.systempreferences", "Quartz", "System Settings > Privacy", "TCC"):
        assert forbidden not in fix_text
    assert doctor_fixes(windows_perms, set(), {"ollama"}, cfg) == []
    assert doctor_fixes(windows_perms, {"gemini"}, set(), cfg) == []

    notes = doctor_notes(cfg)
    assert any(
        "Zero-API MCP + local Dexter mode" in note and "without cloud API keys" in note
        for note in notes
    )

    plain_fixes = doctor_fixes(windows_perms, set(), set(), Config(decider="local"))
    assert any("No model is reachable" in fix for fix in plain_fixes)


def test_windows_capability_rows_report_workspace_and_cdp(monkeypatch):
    module = types.ModuleType("freefall.workspace")
    module.workspace_status = lambda: {
        "platform": "win32",
        "displays": [{"id": 1}, {"id": 2}, {"id": 3}],
        "virtual_displays": [{"id": 3}],
        "vdd_available": True,
        "dwm_pip_supported": True,
        "rdp_child_session": {"ready": False, "note": "EnableChildSessions disabled"},
        "recommended_mode": "vdd",
    }
    _install_workspace_module(monkeypatch, module)
    monkeypatch.setattr(cli, "_cdp_browser_probe", lambda *a, **kw: {"Browser": "Chrome/131.0"})
    monkeypatch.setattr(cli, "_cdp_browser_candidates", lambda: [])

    rows = {name: (status, detail) for name, status, detail in _windows_capabilities()}
    assert rows["Windows UIA"][0] == "ok"
    assert rows["Windows OCR"][0] == "ok"
    assert rows["CDP Browser"][0] == "ok" and "Chrome/131.0" in rows["CDP Browser"][1]
    assert rows["Workspace (VDD/PiP)"][0] == "ok"
    detail = rows["Workspace (VDD/PiP)"][1]
    assert "displays: 3" in detail
    assert "VDD: 1" in detail
    assert "DWM PiP: available" in detail
    assert "RDP child: not ready" in detail


def test_workspace_doctor_row_falls_back_to_displays_without_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "freefall.workspace", None)
    monkeypatch.delattr(freefall, "workspace", raising=False)
    monkeypatch.setattr(cli, "_cdp_browser_probe", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_cdp_browser_candidates", lambda: [])
    monkeypatch.setattr("freefall.capture.displays.list_displays", lambda: [object(), object()])

    rows = {name: (status, detail) for name, status, detail in _windows_capabilities()}
    status, detail = rows["Workspace (VDD/PiP)"]
    assert status == "ok"
    assert "displays: 2" in detail and "VDD: 0" in detail
    assert "DWM PiP: unknown" in detail and "RDP child: unknown" in detail


def test_cmd_doctor_windows_zero_api_output_has_no_macos_hints(monkeypatch, capsys):
    if sys.platform != "win32":
        pytest.skip("Windows-only doctor check")
    _clear_keys(monkeypatch)
    cfg = Config(decider="local", pointer="dexter")
    monkeypatch.setattr(cli, "_config_from_args", lambda args: cfg)
    monkeypatch.setattr(cli, "pointer_check", lambda cfg: ("off (test)", None))

    async def fake_local_servers(_cfg):
        return [
            ("ollama", "not running (test)"),
            ("lmstudio", "not running (test)"),
            ("vllm", "not running (test)"),
        ]

    monkeypatch.setattr(cli, "_local_servers", fake_local_servers)
    monkeypatch.setattr(cli, "_cdp_browser_probe", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_cdp_browser_candidates", lambda: [])
    monkeypatch.setattr(
        cli,
        "_workspace_row",
        lambda: (
            "Workspace (VDD/PiP)",
            "ok",
            "displays: 1, VDD: 0, DWM PiP: available, RDP child: not ready",
        ),
    )
    from freefall.types import DisplayGeometry

    monkeypatch.setattr(
        "freefall.capture.displays.list_displays",
        lambda: [DisplayGeometry(1, 0, 0, 1920, 1080, 1.0)],
    )
    monkeypatch.setattr("freefall.capture.displays.cursor_position", lambda: (10, 20))

    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    for expected in ("Windows UIA", "Windows OCR", "CDP Browser", "Workspace (VDD/PiP)"):
        assert expected in output
    assert "Zero-API MCP + local Dexter mode" in output
    assert "No model is reachable" not in output
    for forbidden in ("x-apple.systempreferences", "Quartz", "System Settings > Privacy", "TCC"):
        assert forbidden not in output


def test_workspace_cli_status_json_and_delegation(monkeypatch, capsys):
    status_payload = {
        "platform": "win32",
        "displays": [{"id": 1}],
        "virtual_displays": [],
        "dwm_pip_supported": True,
        "rdp_child_session": {"ready": False},
    }
    calls = []

    class VirtualWorkspaceManager:
        def handle_op(self, op, **kwargs):
            calls.append((op, kwargs))
            return {"ok": True, "op": op, "kwargs": kwargs}

    manager = VirtualWorkspaceManager()
    module = types.ModuleType("freefall.workspace")
    module.workspace_status = lambda: status_payload
    module.get_default_manager = lambda: manager
    _install_workspace_module(monkeypatch, module)

    assert main(["workspace", "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == status_payload

    assert main(["workspace"]) == 0
    human = capsys.readouterr().out
    assert "displays: 1" in human and "VDD: 0" in human

    assert main(["workspace", "pip-open", "--target", "notepad.exe", "--width", "640", "--height", "400"]) == 0
    capsys.readouterr()
    assert calls[-1] == (
        "pip_open",
        {
            "mode": "pip",
            "target": "notepad.exe",
            "display_id": None,
            "width": 640,
            "height": 400,
            "offscreen": True,
        },
    )

    assert main(["workspace", "pip-open", "--target", "notepad.exe", "--visible"]) == 0
    capsys.readouterr()
    assert calls[-1][0] == "pip_open"
    assert calls[-1][1]["offscreen"] is False

    assert main(["workspace", "pip-close"]) == 0
    capsys.readouterr()
    assert calls[-1] == ("pip_close", {})

    assert main(["workspace", "unpark", "--target", "notepad.exe"]) == 0
    capsys.readouterr()
    assert calls[-1] == ("unpark", {"target": "notepad.exe"})

    assert main(["workspace", "vdd"]) == 0
    capsys.readouterr()
    assert calls[-1][0] == "create" and calls[-1][1]["mode"] == "vdd"
