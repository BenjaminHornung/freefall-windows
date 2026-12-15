"""Tests for the Windows RDP loopback child-session PiP host and fallback."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import freefall.workspace as workspace_package
import freefall.workspace.pip as pip_module
import freefall.workspace.rdp_child as rdp_child_module
import freefall.workspace.vdd as vdd_module
from freefall.workspace import (
    DisplayDeviceInfo,
    RdpChildSessionStatus,
    RdpChildSessionWindow,
    VirtualWorkspaceManager,
    detect_rdp_child_session_support,
    probe_mstscax_control_creation,
    workspace_status,
)
from freefall.workspace.rdp_child import compute_rdp_footer_layout


def _display(
    display_id: int = 1,
    *,
    primary: bool = True,
    is_virtual: bool = False,
    virtual_driver: str | None = None,
    adapter_name: str = "Intel(R) UHD Graphics",
    left: int = 0,
    top: int = 0,
    width: int = 1920,
    height: int = 1080,
    work_left: int = 0,
    work_top: int = 0,
    work_width: int = 1920,
    work_height: int = 1040,
) -> DisplayDeviceInfo:
    return DisplayDeviceInfo(
        id=display_id,
        device_name=f"\\\\.\\DISPLAY{display_id}",
        adapter_name=adapter_name,
        primary=primary,
        is_virtual=is_virtual,
        virtual_driver=virtual_driver,
        left=left,
        top=top,
        width=width,
        height=height,
        work_left=work_left,
        work_top=work_top,
        work_width=work_width,
        work_height=work_height,
    )


def _rdp_status(
    ready: bool,
    *,
    child_sessions_enabled: bool | None = None,
    prog_id: str | None = "MsTscAx.MsTscAx.12",
    atl_present: bool | None = None,
    child_session_id: int | None = None,
) -> RdpChildSessionStatus:
    enabled = ready if child_sessions_enabled is None else child_sessions_enabled
    return RdpChildSessionStatus(
        mstscax_present=True,
        rdp_enabled=False,  # inbound network RDP is not required for loopback
        child_sessions_enabled=enabled,
        ready=ready,
        note="ready" if ready else "not ready",
        atl_present=ready if atl_present is None else atl_present,
        prog_id=prog_id if (ready or prog_id is not None) else None,
        child_session_id=child_session_id,
    )


class FakeBackend:
    def __init__(self) -> None:
        self.windows: dict[int, dict[str, object]] = {}

    def find_window(self, target: str) -> int | None:
        return None

    def window_title(self, hwnd: int) -> str:
        return str(self.windows.get(int(hwnd), {}).get("title", ""))

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        info = self.windows.get(int(hwnd))
        if not info:
            return None
        return tuple(info["rect"])  # type: ignore[return-value]

    def is_window(self, hwnd: int) -> bool:
        return int(hwnd) in self.windows

    def focus_window(self, hwnd: int) -> bool:
        return int(hwnd) in self.windows

    def place_window(
        self,
        hwnd: int,
        rect: tuple[int, int, int, int],
        *,
        no_activate: bool = True,
    ) -> bool:
        if int(hwnd) not in self.windows:
            return False
        self.windows[int(hwnd)]["rect"] = tuple(int(v) for v in rect)
        return True

    def launch_app(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, object]:
        return {"pid": 0, "hwnd": None, "title": "", "rect": None}


class FakePreview:
    def __init__(self) -> None:
        self._open = False
        self.close_calls = 0

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def hwnd(self) -> int | None:
        return 9001 if self._open else None

    @property
    def source_hwnd(self) -> int | None:
        return None

    @property
    def title(self) -> str | None:
        return None

    def open(self, *args, **kwargs) -> bool:
        self._open = True
        return True

    def retarget(self, *args, **kwargs) -> bool:
        return self._open

    def query_source_size(self) -> tuple[int, int] | None:
        return None

    def close(self) -> None:
        self.close_calls += 1
        self._open = False


class FakeRdpChild:
    def __init__(self) -> None:
        self._open = False
        self._hwnd: int | None = None
        self._child_session_id: int | None = None
        self.open_calls: list[tuple[int, int, str]] = []
        self.close_calls = 0
        self.fail_open = False
        self.fail_message = "simulated RDP child COM/window failure"

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def hwnd(self) -> int | None:
        return self._hwnd

    @property
    def child_session_id(self) -> int | None:
        return self._child_session_id

    def open(
        self,
        width: int = 640,
        height: int = 400,
        title: str = "Freefall PiP \u00b7 RDP Child",
    ) -> bool:
        self.open_calls.append((int(width), int(height), title))
        if self.fail_open:
            raise RuntimeError(self.fail_message)
        self._open = True
        self._hwnd = 9100
        self._child_session_id = 7
        return True

    def close(self) -> None:
        self.close_calls += 1
        self._open = False
        self._hwnd = None


def _make_manager(
    monkeypatch: pytest.MonkeyPatch,
    displays: list[DisplayDeviceInfo],
    *,
    rdp_ready: bool,
    rdp_child: FakeRdpChild | None = None,
    rdp_status: RdpChildSessionStatus | None = None,
) -> tuple[VirtualWorkspaceManager, FakeBackend, FakePreview, FakeRdpChild]:
    backend = FakeBackend()
    preview = FakePreview()
    rdp_child = rdp_child or FakeRdpChild()
    status = rdp_status or _rdp_status(rdp_ready)
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: list(displays))
    monkeypatch.setattr(
        vdd_module, "detect_rdp_child_session_support", lambda: status
    )
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: True)
    manager = VirtualWorkspaceManager(
        backend=backend, preview=preview, rdp_child=rdp_child
    )
    return manager, backend, preview, rdp_child


def test_rdp_child_status_new_fields_are_backward_compatible():
    status = RdpChildSessionStatus(
        mstscax_present=True,
        rdp_enabled=False,
        child_sessions_enabled=True,
        ready=True,
        note="ready",
    )
    assert status.atl_present is False
    assert status.prog_id is None
    assert status.child_session_id is None
    data = status.to_dict()
    assert data["atl_present"] is False
    assert data["prog_id"] is None
    assert data["child_session_id"] is None


@pytest.mark.parametrize(
    ("rdp_ready", "has_virtual", "dwm_supported", "expected"),
    [
        (True, True, True, "rdp-child"),
        (True, False, True, "rdp-child"),
        (False, True, True, "vdd"),
        (False, False, True, "pip"),
        (False, False, False, "unsupported"),
    ],
)
def test_workspace_status_three_tier_priority(
    monkeypatch, rdp_ready, has_virtual, dwm_supported, expected
):
    physical = _display(1, primary=True)
    displays = [physical]
    if has_virtual:
        displays.append(
            _display(
                2,
                primary=False,
                is_virtual=True,
                virtual_driver="MikeTheTech Virtual Display Driver",
                adapter_name="MttVDD",
                left=1920,
                work_left=1920,
                width=1280,
                work_width=1280,
                height=1024,
                work_height=1024,
            )
        )
    status = _rdp_status(
        rdp_ready,
        child_sessions_enabled=rdp_ready,
        prog_id="MsTscAx.MsTscAx.12" if rdp_ready else None,
        atl_present=rdp_ready,
        child_session_id=3 if rdp_ready else None,
    )
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: displays)
    monkeypatch.setattr(
        vdd_module, "detect_rdp_child_session_support", lambda: status
    )
    monkeypatch.setattr(
        vdd_module, "_dwm_composition_enabled", lambda: dwm_supported
    )

    snapshot = workspace_status()

    assert snapshot["recommended_mode"] == expected
    assert snapshot["rdp_child_session"]["atl_present"] is rdp_ready
    assert snapshot["rdp_child_session"]["prog_id"] == (
        "MsTscAx.MsTscAx.12" if rdp_ready else None
    )
    assert snapshot["rdp_child_session"]["child_session_id"] == (
        3 if rdp_ready else None
    )
    json.dumps(snapshot)


def test_detect_rdp_child_support_non_windows_fields(monkeypatch):
    monkeypatch.setattr(vdd_module.sys, "platform", "linux")
    status = detect_rdp_child_session_support()
    assert status.ready is False
    assert status.mstscax_present is False
    assert status.atl_present is False
    assert status.prog_id is None
    assert status.child_session_id is None
    assert "Windows" in status.note


def test_rdp_child_window_non_windows_stub(monkeypatch):
    monkeypatch.setattr(rdp_child_module.sys, "platform", "linux")
    window = RdpChildSessionWindow()
    assert window.is_open is False
    assert window.hwnd is None
    assert window.child_session_id is None
    assert window.prog_id is None
    window.close()
    window.close()
    with pytest.raises(RuntimeError, match="Windows"):
        window.open()
    probe = probe_mstscax_control_creation()
    assert probe["ok"] is False
    assert probe["control_created"] is False
    assert probe["extended_settings"] is False
    assert "Windows" in probe["error"]


def test_rdp_child_window_refuses_when_child_sessions_disabled(monkeypatch):
    monkeypatch.setattr(rdp_child_module.sys, "platform", "win32")
    status = _rdp_status(False, child_sessions_enabled=False, prog_id=None)
    monkeypatch.setattr(
        vdd_module, "detect_rdp_child_session_support", lambda: status
    )
    window = RdpChildSessionWindow()
    with pytest.raises(RuntimeError, match="setup-rdp-pip.ps1 -Enable"):
        window.open()
    assert window.is_open is False


def test_manager_auto_falls_back_to_pip_when_rdp_child_disabled(monkeypatch):
    manager, _backend, _preview, rdp_child = _make_manager(
        monkeypatch, [_display(1, primary=True)], rdp_ready=False
    )
    created = manager.handle_op("create", mode="auto", width=640, height=400)

    assert created["ok"] is True
    assert created["mode"] == "pip"
    assert created["isolation"] == "offscreen_pip"
    assert created["rdp_open"] is False
    assert "fallback_from" not in created
    assert rdp_child.open_calls == []
    assert manager.mode == "pip"


def test_manager_auto_selects_rdp_child_when_ready(monkeypatch):
    manager, _backend, _preview, rdp_child = _make_manager(
        monkeypatch, [_display(1, primary=True)], rdp_ready=True
    )
    created = manager.handle_op("create", mode="auto", width=800, height=500)

    assert created["ok"] is True
    assert created["mode"] == "rdp-child"
    assert created["isolation"] == "rdp_child"
    assert created["rdp_open"] is True
    assert created["rdp_hwnd"] == 9100
    assert created["rdp_child_session_id"] == 7
    assert created["rdp_child_session"]["ready"] is True
    assert "fallback_from" not in created
    assert rdp_child.open_calls == [
        (800, 500, "Freefall PiP \u00b7 RDP Child")
    ]
    assert manager.mode == "rdp-child"
    assert manager.workspace_rect == (0, 0, 1920, 1040)
    json.dumps(created)


def test_manager_auto_rdp_open_failure_falls_back_to_pip(monkeypatch):
    rdp_child = FakeRdpChild()
    rdp_child.fail_open = True
    manager, _backend, _preview, _rdp_child = _make_manager(
        monkeypatch,
        [_display(1, primary=True)],
        rdp_ready=True,
        rdp_child=rdp_child,
    )
    created = manager.handle_op("create", mode="auto")

    assert created["ok"] is True
    assert created["mode"] == "pip"
    assert created["isolation"] == "offscreen_pip"
    assert created["fallback_from"] == "rdp-child"
    assert rdp_child.fail_message in created["fallback_reason"]
    assert created["rdp_open"] is False
    assert created["rdp_child_session"]["ready"] is True
    assert rdp_child.open_calls
    assert rdp_child.close_calls >= 1
    assert manager.mode == "pip"


def test_manager_auto_rdp_open_failure_falls_back_to_vdd(monkeypatch):
    rdp_child = FakeRdpChild()
    rdp_child.fail_open = True
    physical = _display(1, primary=True)
    virtual = _display(
        2,
        primary=False,
        is_virtual=True,
        virtual_driver="MikeTheTech Virtual Display Driver",
        adapter_name="MttVDD",
        left=1920,
        work_left=1920,
        width=1280,
        work_width=1280,
        height=1024,
        work_height=1024,
    )
    manager, _backend, _preview, _rdp_child = _make_manager(
        monkeypatch,
        [physical, virtual],
        rdp_ready=True,
        rdp_child=rdp_child,
    )
    created = manager.handle_op("create", mode="auto")

    assert created["ok"] is True
    assert created["mode"] == "vdd"
    assert created["isolation"] == "vdd"
    assert created["display_id"] == 2
    assert created["workspace_rect"] == (1920, 0, 1280, 1024)
    assert created["fallback_from"] == "rdp-child"
    assert rdp_child.fail_message in created["fallback_reason"]


def test_manager_explicit_rdp_child_disabled_returns_actionable_error(monkeypatch):
    manager, _backend, _preview, rdp_child = _make_manager(
        monkeypatch, [_display(1, primary=True)], rdp_ready=False
    )
    result = manager.handle_op("create", mode="rdp-child")

    assert result["ok"] is False
    assert result["mode"] == "rdp-child"
    assert result["rdp_child_session"]["ready"] is False
    error = result["error"]
    assert ".\\scripts\\setup-rdp-pip.ps1 -Enable" in error
    assert "Administrator" in error
    assert 'mode="auto"' in error
    assert rdp_child.open_calls == []
    assert manager.workspace_rect is None


def test_manager_explicit_rdp_child_open_failure_does_not_fallback(monkeypatch):
    rdp_child = FakeRdpChild()
    rdp_child.fail_open = True
    manager, _backend, _preview, _rdp_child = _make_manager(
        monkeypatch,
        [_display(1, primary=True)],
        rdp_ready=True,
        rdp_child=rdp_child,
    )
    result = manager.handle_op("create", mode="rdp-child")

    assert result["ok"] is False
    assert result["mode"] == "rdp-child"
    assert "failed to open RDP child session PiP" in result["error"]
    assert rdp_child.fail_message in result["error"]
    assert "fallback_from" not in result
    assert manager.workspace_rect is None


def test_manager_close_ops_close_rdp_child_window(monkeypatch):
    manager, _backend, _preview, rdp_child = _make_manager(
        monkeypatch, [_display(1, primary=True)], rdp_ready=True
    )
    created = manager.handle_op("create", mode="auto")
    assert created["mode"] == "rdp-child"
    assert rdp_child.is_open is True

    closed_pip = manager.handle_op("pip_close")
    assert closed_pip["ok"] is True
    assert closed_pip["rdp_open"] is False
    assert rdp_child.is_open is False
    assert rdp_child.close_calls == 1

    created = manager.handle_op("create", mode="auto")
    assert created["mode"] == "rdp-child"
    closed = manager.handle_op("close")
    assert closed["ok"] is True
    assert closed["rdp_open"] is False
    assert rdp_child.is_open is False
    assert rdp_child.close_calls == 2

    created = manager.handle_op("create", mode="auto")
    assert created["mode"] == "rdp-child"
    manager.close()
    assert rdp_child.is_open is False
    assert rdp_child.close_calls == 3


def test_workspace_package_exports_rdp_child_helpers():
    assert "RdpChildSessionWindow" in workspace_package.__all__
    assert "probe_mstscax_control_creation" in workspace_package.__all__
    assert workspace_package.RdpChildSessionWindow is RdpChildSessionWindow
    assert callable(workspace_package.probe_mstscax_control_creation)


def test_compute_rdp_footer_layout_keeps_controls_inside_footer():
    layout = compute_rdp_footer_layout(640, 400)
    assert set(layout) == {"footer", "dot", "badge", "btn_close"}
    footer = layout["footer"]
    assert footer == (0, 362, 640, 400)
    for key in ("dot", "btn_close"):
        left, top, right, bottom = layout[key]
        assert footer[0] <= left <= right <= footer[2]
        assert footer[1] <= top <= bottom <= footer[3]
    assert layout["dot"][2] <= layout["badge"][0]
    assert layout["badge"][2] <= layout["btn_close"][0]

    tiny = compute_rdp_footer_layout(20, 10)
    for left, top, right, bottom in tiny.values():
        assert 0 <= left <= right <= 20
        assert 0 <= top <= bottom <= 10


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live RDP status test")
def test_live_detect_rdp_child_session_support_fields():
    status = detect_rdp_child_session_support()
    assert isinstance(status.mstscax_present, bool)
    assert isinstance(status.atl_present, bool)
    assert isinstance(status.child_sessions_enabled, bool)
    assert isinstance(status.rdp_enabled, bool)
    assert status.prog_id is None or status.prog_id.startswith("MsTscAx.MsTscAx.")
    assert status.child_session_id is None or isinstance(status.child_session_id, int)
    assert status.ready == (
        status.mstscax_present
        and status.atl_present
        and status.child_sessions_enabled
        and bool(status.prog_id)
    )
    assert "WTSIsChildSessionsEnabled" in status.note


@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows-only live COM/ActiveX wiring test"
)
def test_live_probe_mstscax_control_creation_com_wiring():
    status = detect_rdp_child_session_support()
    if not (status.mstscax_present and status.atl_present and status.prog_id):
        pytest.skip(
            "MsTscAx/ATL prerequisites are not available on this Windows host"
        )

    probe = probe_mstscax_control_creation()

    assert probe["ok"] is True, probe
    assert probe["prog_id"] == status.prog_id
    assert probe["atl_ax_win_init"] is True
    assert probe["control_created"] is True
    assert probe["server"] == "localhost"
    assert isinstance(probe["desktop_width"], int) and probe["desktop_width"] > 0
    assert isinstance(probe["desktop_height"], int) and probe["desktop_height"] > 0
    assert probe["smart_sizing"] is True
    assert probe["extended_settings"] is True
    assert probe["connect_to_child_session"] is True
    assert probe["connect_called"] is False
    assert probe["error"] is None


@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows-only setup script status test"
)
def test_live_setup_rdp_pip_status_script_exits_zero():
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "setup-rdp-pip.ps1"
    assert script.is_file()
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        bundled = Path("C:/IFI_SourceCode/Utils/PowerShell/pwsh.exe")
        if bundled.is_file():
            pwsh = str(bundled)
    if not pwsh:
        pytest.skip("PowerShell executable is not available")

    completed = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Status",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert "Freefall RDP loopback child-session PiP status (read-only)" in output
    assert "WTSIsChildSessionsEnabled" in output
    assert "WTSGetChildSessionId" in output
    assert "mstscax.dll" in output
    assert "atl.dll" in output
    assert "MsTscAx" in output
    assert "No files, registry values, RDP settings, or WTS child-session settings were changed." in output

