"""Tests for the Windows VDD, DWM PiP, and virtual workspace package."""
from __future__ import annotations

import ctypes
import inspect
import json
import sys
import time
import types

import pytest

import freefall.workspace.pip as pip_module
import freefall.workspace.vdd as vdd_module
from freefall.workspace import (
    DisplayDeviceInfo,
    PipPreviewWindow,
    RdpChildSessionStatus,
    VirtualWorkspaceManager,
    classify_virtual_adapter,
    compute_aspect_fit_rect,
    compute_offscreen_origin,
    compute_pip_layout,
    detect_displays,
    detect_rdp_child_session_support,
    detect_vdd_displays,
    format_pip_window_title,
    workspace_status,
)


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


def _rdp_status(ready: bool = False) -> RdpChildSessionStatus:
    return RdpChildSessionStatus(
        mstscax_present=True,
        rdp_enabled=ready,
        child_sessions_enabled=ready,
        ready=ready,
        note="ready" if ready else "not ready",
    )


class FakeBackend:
    """Deterministic cross-platform stand-in for the Win32 window backend."""

    def __init__(self) -> None:
        self.windows: dict[int, dict[str, object]] = {}
        self.placed: list[tuple[int, tuple[int, int, int, int], bool]] = []
        self.launched: list[tuple[str, list[str], float]] = []
        self.focused: list[int] = []
        self._next_hwnd = 500

    def add_window(
        self,
        hwnd: int,
        title: str,
        exe: str = "notepad.exe",
        rect: tuple[int, int, int, int] = (20, 30, 800, 600),
    ) -> None:
        self.windows[hwnd] = {
            "title": title,
            "exe": exe,
            "rect": tuple(rect),
        }

    def find_window(self, target: str) -> int | None:
        text = (target or "").strip()
        if not text:
            return None
        numeric = pip_module._parse_hwnd_target(text)
        if numeric is not None and numeric > 0:
            return numeric if self.is_window(numeric) else None
        needle = text.lower()
        needle_stem = needle[:-4] if needle.endswith(".exe") else needle
        for hwnd, info in self.windows.items():
            exe = str(info["exe"]).lower()
            stem = exe[:-4] if exe.endswith(".exe") else exe
            title = str(info["title"]).lower()
            if stem == needle_stem or exe == needle or needle in exe or needle in title:
                return hwnd
        return None

    def window_title(self, hwnd: int) -> str:
        info = self.windows.get(int(hwnd))
        return str(info["title"]) if info else ""

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        info = self.windows.get(int(hwnd))
        if not info:
            return None
        return tuple(info["rect"])  # type: ignore[return-value]

    def is_window(self, hwnd: int) -> bool:
        return int(hwnd) in self.windows

    def focus_window(self, hwnd: int) -> bool:
        if int(hwnd) not in self.windows:
            return False
        self.focused.append(int(hwnd))
        return True

    def place_window(
        self,
        hwnd: int,
        rect: tuple[int, int, int, int],
        *,
        no_activate: bool = True,
    ) -> bool:
        if int(hwnd) not in self.windows:
            return False
        normalized = tuple(int(value) for value in rect)
        self.placed.append((int(hwnd), normalized, no_activate))
        self.windows[int(hwnd)]["rect"] = normalized
        return True

    def launch_app(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, object]:
        self.launched.append((exe, list(args or []), timeout_s))
        hwnd = self._next_hwnd
        self._next_hwnd += 1
        title = f"{exe} workspace window"
        self.add_window(hwnd, title, exe=exe, rect=(40, 50, 900, 650))
        return {
            "pid": 4242,
            "hwnd": hwnd,
            "title": title,
            "rect": (40, 50, 900, 650),
        }


class FakePreview:
    """Thread-free preview double used for manager state-transition tests."""

    def __init__(self) -> None:
        self._open = False
        self._hwnd: int | None = None
        self._source_hwnd: int | None = None
        self._title = ""
        self.open_calls: list[tuple[int, str, int, int]] = []
        self.retarget_calls: list[tuple[int, str | None]] = []
        self.close_calls = 0

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def hwnd(self) -> int | None:
        return self._hwnd

    @property
    def source_hwnd(self) -> int | None:
        return self._source_hwnd

    def open(self, source_hwnd: int, title: str, width: int = 640, height: int = 400) -> bool:
        self.open_calls.append((int(source_hwnd), title, int(width), int(height)))
        self._open = True
        self._hwnd = 9001
        self._source_hwnd = int(source_hwnd)
        self._title = title
        return True

    def retarget(self, source_hwnd: int, title: str | None = None) -> bool:
        self.retarget_calls.append((int(source_hwnd), title))
        if not self._open:
            return False
        self._source_hwnd = int(source_hwnd)
        if title is not None:
            self._title = title
        return True

    def query_source_size(self) -> tuple[int, int] | None:
        return (1280, 720) if self._open else None

    def close(self) -> None:
        self.close_calls += 1
        self._open = False
        self._hwnd = None
        self._source_hwnd = None


class FakeRdpChild:
    """Thread-free RDP child PiP double used for manager transition tests."""

    def __init__(self) -> None:
        self._open = False
        self._hwnd: int | None = None
        self._child_session_id: int | None = None
        self.open_calls: list[tuple[int, int, str]] = []
        self.close_calls = 0
        self.fail_open = False
        self.fail_message = "simulated RDP child open failure"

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
    backend: FakeBackend | None = None,
    preview: FakePreview | None = None,
    rdp_ready: bool = False,
    rdp_child: FakeRdpChild | None = None,
) -> tuple[VirtualWorkspaceManager, FakeBackend, FakePreview]:
    backend = backend or FakeBackend()
    preview = preview or FakePreview()
    rdp_child = rdp_child or FakeRdpChild()
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: list(displays))
    monkeypatch.setattr(vdd_module, "detect_rdp_child_session_support", lambda: _rdp_status(rdp_ready))
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: True)
    manager = VirtualWorkspaceManager(
        backend=backend, preview=preview, rdp_child=rdp_child
    )
    return manager, backend, preview


@pytest.mark.parametrize(
    ("adapter", "device", "expected"),
    [
        ("MttVDD", "", "MikeTheTech Virtual Display Driver"),
        ("Virtual Display Driver", "", "MikeTheTech Virtual Display Driver"),
        ("Virtual Display", "", "MikeTheTech Virtual Display Driver"),
        ("Parsec Virtual Display Adapter", "", "Parsec Virtual Display"),
        ("ParsecVDA", "", "Parsec Virtual Display"),
        ("SudoMaker Virtual Display", "", "SudoMaker"),
        ("IddSampleDriver", "", "IddSample"),
        ("Indirect Display Driver", "", "Indirect Display"),
        ("spacedesk Display Adapter", "", "Spacedesk"),
        ("Amyuni Virtual Screen", "", "Amyuni"),
        ("USB Mobile Monitor", "", "USB Mobile Monitor"),
        ("Generic PnP Monitor", r"DISPLAY\MTTVDD1234567", "MikeTheTech Virtual Display Driver"),
    ],
)
def test_classify_virtual_adapter_recognizes_known_drivers(adapter, device, expected):
    assert classify_virtual_adapter(adapter, device) == expected


@pytest.mark.parametrize(
    ("adapter", "device"),
    [
        ("", ""),
        ("Intel(R) UHD Graphics 630", "Generic PnP Monitor"),
        ("NVIDIA GeForce RTX 4090", "Generic PnP Monitor"),
        ("AMD Radeon(TM) Graphics", "Generic PnP Monitor"),
        ("Microsoft Basic Display Adapter", ""),
        ("Microsoft Remote Display Adapter", ""),
    ],
)
def test_classify_virtual_adapter_rejects_physical_adapters(adapter, device):
    assert classify_virtual_adapter(adapter, device) is None


def test_workspace_status_vdd_mode_with_mocked_displays(monkeypatch):
    physical = _display(1, primary=True)
    virtual = _display(
        2,
        primary=False,
        is_virtual=True,
        virtual_driver="MikeTheTech Virtual Display Driver",
        adapter_name="MttVDD Virtual Display Driver",
        left=1920,
        work_left=1920,
        work_width=1280,
        width=1280,
        work_height=1024,
        height=1024,
    )
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: [physical, virtual])
    monkeypatch.setattr(vdd_module, "detect_rdp_child_session_support", lambda: _rdp_status(False))
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: True)

    status = workspace_status({"mode": "vdd", "active_hwnd": 77})

    assert status["recommended_mode"] == "vdd"
    assert status["vdd_available"] is True
    assert status["dwm_pip_supported"] is True
    assert len(status["displays"]) == 2
    assert len(status["virtual_displays"]) == 1
    assert status["virtual_displays"][0]["virtual_driver"] == "MikeTheTech Virtual Display Driver"
    assert status["virtual_displays"][0]["work_left"] == 1920
    assert status["rdp_child_session"]["ready"] is False
    assert status["active"] == {"mode": "vdd", "active_hwnd": 77}
    json.dumps(status)


def test_workspace_status_pip_mode_and_rdp_session_fields(monkeypatch):
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: [_display(1, primary=True)])
    monkeypatch.setattr(vdd_module, "detect_rdp_child_session_support", lambda: _rdp_status(True))
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: True)
    monkeypatch.setattr(vdd_module.sys, "platform", "win32")

    status = workspace_status()

    assert status["recommended_mode"] == "pip"
    assert status["vdd_available"] is False
    assert status["virtual_displays"] == []
    assert status["rdp_child_session"]["ready"] is True
    assert status["rdp_child_session"]["child_sessions_enabled"] is True
    json.dumps(status)


def test_workspace_status_unsupported_on_non_windows(monkeypatch):
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: [_display(1, primary=True)])
    monkeypatch.setattr(vdd_module, "detect_rdp_child_session_support", lambda: _rdp_status(False))
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: False)
    monkeypatch.setattr(vdd_module.sys, "platform", "linux")

    status = workspace_status()

    assert status["recommended_mode"] == "unsupported"
    assert status["dwm_pip_supported"] is False
    assert detect_displays() == []
    assert detect_vdd_displays() == []


def test_manager_create_selects_vdd_then_pip_with_clean_regions(monkeypatch):
    physical = _display(1, primary=True, work_width=1920, work_height=1040)
    virtual = _display(
        2,
        primary=False,
        is_virtual=True,
        virtual_driver="MikeTheTech Virtual Display Driver",
        adapter_name="MttVDD",
        left=1920,
        width=1280,
        height=1024,
        work_left=1920,
        work_width=1280,
        work_height=1024,
    )
    manager, _backend, _preview = _make_manager(monkeypatch, [physical, virtual])

    created = manager.handle_op("create", mode="auto")
    assert created["ok"] is True
    assert created["mode"] == "vdd"
    assert created["display_id"] == 2
    assert manager.mode == "vdd"
    assert manager.workspace_rect == (1920, 0, 1280, 1024)
    assert created["workspace_rect"] == manager.workspace_rect
    assert manager.attached_hwnds == []
    assert manager.active_hwnd is None
    json.dumps(created)

    manager.close()
    assert manager.workspace_rect is None
    assert manager.attached_hwnds == []
    assert manager.active_hwnd is None

    # Without a VDD, auto selects pip and uses a dedicated primary-monitor region.
    manager, _backend, _preview = _make_manager(monkeypatch, [physical])
    created = manager.handle_op("create", mode="auto")
    assert created["ok"] is True
    assert created["mode"] == "pip"
    assert manager.mode == "pip"
    assert manager.workspace_rect is not None
    x, y, width, height = manager.workspace_rect
    assert x >= 0 and y >= 0
    assert width > 0 and height > 0
    assert x + width <= 1920 and y + height <= 1040
    assert manager.workspace_rect != (0, 0, 1920, 1040)

    # With a secondary physical monitor, pip mode prefers that full work area.
    secondary = _display(
        2,
        primary=False,
        left=1920,
        width=1280,
        height=1024,
        work_left=1920,
        work_width=1280,
        work_height=1024,
    )
    manager, _backend, _preview = _make_manager(monkeypatch, [physical, secondary])
    created = manager.handle_op("create", mode="auto")
    assert created["ok"] is True
    assert created["mode"] == "pip"
    assert created["display_id"] == 2
    assert manager.workspace_rect == (1920, 0, 1280, 1024)


def test_manager_attach_launch_pip_and_close_state_transitions(monkeypatch):
    display = _display(1, primary=True, work_width=1920, work_height=1040)
    manager, backend, preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", exe="notepad.exe")

    status = manager.handle_op("status")
    assert status["ok"] is True
    assert status["recommended_mode"] == "pip"
    assert status["active"]["mode"] == "pip"
    assert status["active"]["workspace_rect"] is None
    json.dumps(status)

    # attach auto-creates the workspace, moves the window without activation, and tracks it
    attached = manager.handle_op("attach", target="notepad")
    assert attached["ok"] is True
    assert attached["hwnd"] == 111
    assert attached["title"] == "Notes - Notepad"
    assert manager.active_hwnd == 111
    assert manager.attached_hwnds == [111]
    assert manager.workspace_rect is not None
    assert backend.placed[-2] == (111, manager.workspace_rect, True)
    assert attached["parked_offscreen"] is True
    assert attached["isolation"] == "offscreen_pip"
    assert attached["rect"][0] >= 12000 and attached["rect"][1] == 0
    assert tuple(attached["rect"])[2:] == manager.workspace_rect[2:]
    assert backend.windows[111]["rect"] == tuple(attached["rect"])

    # attach by integer HWND and repeat attach must not duplicate tracking
    attached_again = manager.handle_op("attach", target="111")
    assert attached_again["ok"] is True
    assert manager.attached_hwnds == [111]
    assert manager.handle_op("attach", target="does-not-exist")["ok"] is False

    # launch creates and positions a new app window, then opens PiP because width > 0
    launched = manager.handle_op(
        "launch",
        exe="calc.exe",
        args=["--test"],
        width=320,
        height=200,
    )
    assert launched["ok"] is True
    assert backend.launched == [("calc.exe", ["--test"], 5.0)]
    assert launched["hwnd"] != 111
    assert launched["parked_offscreen"] is True
    assert launched["isolation"] == "offscreen_pip"
    assert launched["rect"][0] >= 12000
    assert tuple(launched["rect"])[2:] == manager.workspace_rect[2:]
    assert launched["pip_open"] is True
    assert launched["pip_hwnd"] == 9001
    assert launched["source_hwnd"] == launched["hwnd"]
    assert launched["source_size"] == (1280, 720)
    assert preview.open_calls[-1][0] == launched["hwnd"]
    assert preview.open_calls[-1][2:] == (320, 200)
    assert manager.active_hwnd == launched["hwnd"]
    assert manager.attached_hwnds == [111, launched["hwnd"]]

    # pip_open with no target retargets to the active window
    popped = manager.handle_op("pip_open", width=400, height=300)
    assert popped["ok"] is True
    assert popped["pip_open"] is True
    assert popped["parked_offscreen"] is True
    assert popped["pip_hwnd"] == 9001
    assert popped["source_hwnd"] == manager.active_hwnd
    assert popped["source_size"] == (1280, 720)
    assert preview.retarget_calls[-1][0] == manager.active_hwnd
    assert set(popped) >= {
        "ok",
        "pip_open",
        "pip_hwnd",
        "source_hwnd",
        "source_size",
        "title",
    }

    # pip_open with an explicit target retargets the existing preview
    popped_target = manager.handle_op("pip_open", target="notepad")
    assert popped_target["ok"] is True
    assert popped_target["parked_offscreen"] is True
    assert popped_target["source_hwnd"] == 111
    assert popped_target["title"] == "Notes - Notepad"
    assert preview.retarget_calls[-1] == (111, "Notes - Notepad")

    # pip_close is idempotent
    closed_pip = manager.handle_op("pip_close")
    assert closed_pip["ok"] is True
    assert closed_pip["pip_open"] is False
    assert manager.handle_op("pip_close")["ok"] is True
    assert preview.close_calls >= 1
    assert not preview.is_open

    # launch with width=0 does not open PiP
    open_count_before = len(preview.open_calls)
    launched_no_pip = manager.handle_op("launch", exe="notepad.exe", width=0)
    assert launched_no_pip["ok"] is True
    assert launched_no_pip["pip_open"] is False
    assert launched_no_pip["parked_offscreen"] is True
    assert len(preview.open_calls) == open_count_before

    # closing the workspace clears state, closes PiP, and is safely idempotent
    closed = manager.handle_op("close")
    assert closed["ok"] is True
    assert closed["restored"] == 3
    assert closed["parked_offscreen"] is False
    assert closed["workspace_rect"] is None
    assert closed["attached_hwnds"] == []
    assert closed["active_hwnd"] is None
    assert manager.workspace_rect is None
    assert manager.attached_hwnds == []
    assert manager.active_hwnd is None
    for hwnd in (111, launched["hwnd"], launched_no_pip["hwnd"]):
        restored_rect = backend.windows[hwnd]["rect"]
        assert restored_rect[0] < 12000
        assert restored_rect[1] >= 0
    assert len(backend.launched) == 2  # user launches only; close never kills apps
    manager.close()
    manager.close()


def test_manager_pip_open_errors_and_target_validation(monkeypatch):
    manager, _backend, preview = _make_manager(monkeypatch, [_display(1, primary=True)])
    manager.handle_op("create", mode="auto")

    result = manager.handle_op("pip_open")
    assert result["ok"] is False
    assert result["pip_open"] is False
    assert result["source_hwnd"] is None
    assert "error" in result

    missing = manager.handle_op("pip_open", target="missing-app")
    assert missing["ok"] is False
    assert "error" in missing
    assert not preview.is_open


def test_manager_create_rdp_child_mode_requires_readiness(monkeypatch):
    display = _display(1, primary=True, work_width=1920, work_height=1040)
    manager, _backend, _preview = _make_manager(monkeypatch, [display], rdp_ready=False)

    not_ready = manager.handle_op("create", mode="rdp-child")
    assert not_ready["ok"] is False
    assert not_ready["mode"] == "rdp-child"
    assert not_ready["rdp_child_session"]["ready"] is False
    assert "setup-rdp-pip.ps1" in not_ready["error"]
    assert manager.workspace_rect is None

    manager, _backend, _preview = _make_manager(monkeypatch, [display], rdp_ready=True)
    ready = manager.handle_op("create", mode="rdp-child")
    assert ready["ok"] is True
    assert ready["mode"] == "rdp-child"
    assert ready["isolation"] == "rdp_child"
    assert ready["rdp_open"] is True
    assert ready["rdp_child_session"]["ready"] is True
    assert manager.mode == "rdp-child"
    assert manager.workspace_rect == (0, 0, 1920, 1040)


def test_manager_create_and_handle_op_validation(monkeypatch):
    manager, _backend, _preview = _make_manager(monkeypatch, [])

    no_displays = manager.handle_op("create", mode="auto")
    assert no_displays["ok"] is False
    assert manager.workspace_rect is None

    monkeypatch.setattr(vdd_module, "detect_displays", lambda: [_display(1, primary=True)])
    invalid_mode = manager.handle_op("create", mode="bogus")
    assert invalid_mode["ok"] is False

    vdd_missing = manager.handle_op("create", mode="vdd")
    assert vdd_missing["ok"] is False
    assert "virtual display" in vdd_missing["error"].lower()

    assert manager.handle_op("launch", mode="auto")["ok"] is False
    assert manager.handle_op("attach", target=None)["ok"] is False
    assert manager.handle_op("not-an-op")["ok"] is False


def test_pip_preview_close_is_idempotent_before_open():
    preview = PipPreviewWindow()
    assert preview.is_open is False
    assert preview.hwnd is None
    assert preview.source_hwnd is None
    assert preview.query_source_size() is None
    preview.close()
    preview.close()
    assert preview.is_open is False


def test_compute_aspect_fit_rect_landscape_portrait_square_and_zero():
    # Landscape source letterboxes vertically.
    assert compute_aspect_fit_rect(800, 600, 1280, 720) == (0, 75, 800, 525)
    # Portrait source pillarboxes horizontally.
    assert compute_aspect_fit_rect(800, 600, 600, 1200) == (250, 0, 550, 600)
    # Square source centered in a wide client rect.
    assert compute_aspect_fit_rect(500, 300, 100, 100) == (100, 0, 400, 300)
    # Degenerate input never produces invalid coordinates.
    assert compute_aspect_fit_rect(0, 600, 1280, 720) == (0, 0, 0, 0)
    assert compute_aspect_fit_rect(800, 0, 1280, 720) == (0, 0, 0, 0)
    assert compute_aspect_fit_rect(800, 600, 0, 0) == (0, 0, 800, 600)


def test_compute_offscreen_origin_stays_outside_all_displays():
    assert compute_offscreen_origin([]) == (12000, 0)
    assert compute_offscreen_origin([_display(1, width=1920)]) == (12000, 0)
    dual = [
        _display(1, left=0, width=1920, work_width=1920),
        _display(2, primary=False, left=1920, width=1280, work_width=1280),
    ]
    assert compute_offscreen_origin(dual) == (12000, 0)
    ultra_wide = [
        _display(1, primary=False, left=18000, width=1920, work_left=18000, work_width=1920)
    ]
    origin = compute_offscreen_origin(ultra_wide)
    assert origin == (18000 + 1920 + 200, 0)
    assert origin[0] > 12000


def test_compute_pip_window_origin_primary_secondary_and_tiny_work_areas():
    assert pip_module.compute_pip_window_origin((0, 0, 1920, 1040), 640, 400) == (1256, 616)
    assert pip_module.compute_pip_window_origin(
        (-2560, -949, 2560, 1392), 640, 400, 24
    ) == (-664, 19)
    assert pip_module.compute_pip_window_origin(
        (-2560, -949, 2560, 1392), 640, 400, 0
    ) == (-640, 43)
    assert pip_module.compute_pip_window_origin(
        (100, 200, 300, 150), 640, 400, 24
    ) == (100, 200)
    assert pip_module.compute_pip_window_origin(
        (-800, -600, 200, 100), 640, 400, 24
    ) == (-800, -600)


def test_active_cursor_work_area_uses_cursor_monitor_and_falls_back():
    captured: dict[str, object] = {}

    class FakeUser32:
        def __init__(
            self,
            *,
            cursor_ok: bool = True,
            monitor: int = 0x1234,
            info_ok: bool = True,
        ) -> None:
            self.cursor_ok = cursor_ok
            self.monitor = monitor
            self.info_ok = info_ok

        def GetCursorPos(self, point_ptr):
            if not self.cursor_ok:
                return 0
            point_ptr._obj.x = -300
            point_ptr._obj.y = -200
            return 1

        def MonitorFromPoint(self, point, flags):
            captured["point"] = (point.x, point.y)
            captured["flags"] = flags
            return self.monitor

        def GetMonitorInfoW(self, monitor, info_ptr):
            captured["monitor"] = getattr(monitor, "value", monitor)
            if not self.info_ok:
                return 0
            work = info_ptr._obj.rcWork
            work.left = -2560
            work.top = -949
            work.right = 0
            work.bottom = 443
            return 1

        def SystemParametersInfoW(self, action, _param, ptr, _flags):
            captured["spi_action"] = action
            work = ctypes.cast(ptr, ctypes.POINTER(pip_module._RECT)).contents
            work.left = 0
            work.top = 0
            work.right = 1920
            work.bottom = 1040
            return 1

        def GetSystemMetrics(self, index):
            return 1920 if index == 0 else 1080

    runtime = types.SimpleNamespace(user32=FakeUser32())
    assert pip_module._active_cursor_work_area(runtime) == (-2560, -949, 2560, 1392)
    assert captured["point"] == (-300, -200)
    assert captured["flags"] == pip_module.MONITOR_DEFAULTTONEAREST
    assert captured["monitor"] == 0x1234

    for failure in ("cursor", "monitor", "info"):
        fake = FakeUser32(
            cursor_ok=failure != "cursor",
            monitor=0 if failure == "monitor" else 0x1234,
            info_ok=failure != "info",
        )
        fallback = pip_module._active_cursor_work_area(
            types.SimpleNamespace(user32=fake)
        )
        assert fallback == (0, 0, 1920, 1040)
        assert captured["spi_action"] == pip_module.SPI_GETWORKAREA


def test_manager_parks_offscreen_and_unpark_restores_saved_rect(monkeypatch):
    display = _display(1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040)
    manager, backend, preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", rect=(20, 30, 800, 600))

    parked = manager.park_window_offscreen(111)
    assert parked == (12000, 0, 800, 600)
    assert manager._saved_rects[111] == (20, 30, 800, 600)
    assert manager._parked_hwnds == {111}
    assert backend.windows[111]["rect"] == parked
    assert backend.placed[-1] == (111, parked, True)

    restored = manager.unpark_window(111)
    assert restored == (20, 30, 800, 600)
    assert manager._parked_hwnds == set()
    assert manager._saved_rects == {}
    assert backend.windows[111]["rect"] == (20, 30, 800, 600)
    assert manager.unpark_window(111) is None


def test_manager_offscreen_false_keeps_window_on_screen(monkeypatch):
    display = _display(1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040)
    manager, backend, _preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", rect=(20, 30, 800, 600))

    attached = manager.handle_op("attach", target="notepad", offscreen=False)
    assert attached["ok"] is True
    assert attached["parked_offscreen"] is False
    assert attached["isolation"] == "visible_pip"
    assert attached["rect"] == manager.workspace_rect
    assert tuple(backend.windows[111]["rect"]) == manager.workspace_rect


def test_manager_unpark_centers_originally_offscreen_window_on_primary(monkeypatch):
    display = _display(1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040)
    manager, backend, preview = _make_manager(monkeypatch, [display])
    backend.add_window(222, "Offscreen App", rect=(13000, 0, 800, 600))
    manager._saved_rects[222] = (13000, 0, 800, 600)
    manager._parked_hwnds.add(222)

    result = manager.handle_op("unpark", target="222")
    assert result["ok"] is True
    assert result["restored"] is True
    assert result["parked_offscreen"] is False
    assert tuple(result["rect"]) == (560, 240, 800, 600)
    assert backend.windows[222]["rect"] == (560, 240, 800, 600)
    assert preview.close_calls == 0


def test_manager_close_always_unparks_and_closes_pip(monkeypatch):
    display = _display(1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040)
    manager, backend, preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", rect=(20, 30, 800, 600))
    backend.add_window(222, "Calculator", rect=(50, 60, 700, 500), exe="calc.exe")

    assert manager.handle_op("attach", target="notepad")["parked_offscreen"] is True
    assert manager.handle_op("attach", target="calc.exe")["parked_offscreen"] is True
    assert manager._parked_hwnds == {111, 222}

    closed = manager.handle_op("close")
    assert closed["ok"] is True
    assert closed["restored"] == 2
    assert closed["parked_offscreen"] is False
    assert closed["pip_open"] is False
    assert closed["workspace_rect"] is None
    assert manager._parked_hwnds == set()
    assert preview.close_calls >= 1
    assert backend.windows[111]["rect"][0] < 12000
    assert backend.windows[222]["rect"][0] < 12000


def test_manager_unified_response_contract_and_isolation(monkeypatch):
    display = _display(1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040)
    manager, backend, _preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", rect=(20, 30, 800, 600))
    required = {
        "ok",
        "op",
        "mode",
        "isolation",
        "pip_open",
        "pip_hwnd",
        "source_hwnd",
        "source_size",
        "title",
        "parked_offscreen",
        "display_id",
        "rect",
    }
    allowed_isolation = {"vdd", "offscreen_pip", "visible_pip", "rdp_child"}

    created = manager.handle_op("create", mode="pip", height=400, width=640)
    assert created["op"] == "create"
    assert created["isolation"] == "offscreen_pip"
    assert required <= set(created) and created["isolation"] in allowed_isolation

    attached = manager.handle_op("attach", target="notepad")
    assert required <= set(attached)
    assert attached["isolation"] == "offscreen_pip"
    assert attached["parked_offscreen"] is True

    visible = manager.handle_op("attach", target="notepad", offscreen=False)
    assert required <= set(visible)
    assert visible["isolation"] == "visible_pip"
    assert visible["parked_offscreen"] is False

    unparked = manager.handle_op("unpark", target="notepad")
    assert required <= set(unparked)

    closed = manager.handle_op("close")
    assert required <= set(closed)
    assert closed["op"] == "close"

    unknown = manager.handle_op("not-an-op")
    assert required <= set(unknown)
    assert unknown["ok"] is False

    vdd_display = _display(
        2,
        primary=False,
        is_virtual=True,
        virtual_driver="MikeTheTech Virtual Display Driver",
        left=1920,
        work_left=1920,
        width=1280,
        work_width=1280,
        height=1024,
        work_height=1024,
    )
    manager, _backend, _preview = _make_manager(monkeypatch, [display, vdd_display])
    vdd_created = manager.handle_op("create", mode="vdd")
    assert required <= set(vdd_created)
    assert vdd_created["isolation"] == "vdd"


def test_manager_pip_title_never_falls_back_to_numeric_hwnd(monkeypatch):
    assert format_pip_window_title("Notes - Notepad") == "Freefall PiP · Notes - Notepad"
    assert format_pip_window_title("") == "Freefall PiP"
    assert format_pip_window_title("Freefall PiP · Notes - Notepad") == "Freefall PiP · Notes - Notepad"

    manager, backend, preview = _make_manager(monkeypatch, [_display(1, primary=True)])
    backend.add_window(111, "", exe="notepad.exe", rect=(20, 30, 800, 600))
    result = manager.handle_op("pip_open", target="111")
    assert result["ok"] is True
    assert result["title"] == "Freefall PiP"
    assert preview.open_calls[-1][1] == "Freefall PiP"
    assert "HWND" not in result["title"] and "111" not in result["title"]


def test_pip_preview_update_thumbnail_dest_letterboxes_with_source_size(monkeypatch):
    captured: dict[str, object] = {}

    class FakeUser32:
        def GetClientRect(self, _hwnd, rect_ptr):
            rect = rect_ptr._obj
            rect.left = 0
            rect.top = 0
            rect.right = 800
            rect.bottom = 600
            return 1

    class FakeDwm:
        def DwmQueryThumbnailSourceSize(self, thumb, size_ptr):
            captured["queried_thumb"] = int(thumb.value or 0) if hasattr(thumb, "value") else int(thumb or 0)
            size = size_ptr._obj
            size.cx = 1280
            size.cy = 720
            return 0

        def DwmUpdateThumbnailProperties(self, thumb, props_ptr):
            props = props_ptr._obj
            captured["updated_thumb"] = int(thumb.value or 0) if hasattr(thumb, "value") else int(thumb or 0)
            captured["dest"] = (
                props.rcDestination.left,
                props.rcDestination.top,
                props.rcDestination.right,
                props.rcDestination.bottom,
            )
            captured["flags"] = props.dwFlags
            return 0

    fake_runtime = types.SimpleNamespace(user32=FakeUser32(), dwmapi=FakeDwm())
    monkeypatch.setattr(pip_module, "_get_win32", lambda: fake_runtime)
    preview = PipPreviewWindow()
    preview._thumbnail = 77

    assert preview._update_thumbnail_dest(1234) is True
    assert captured["queried_thumb"] == 77
    assert captured["updated_thumb"] == 77
    expected_thumb = compute_pip_layout(800, 600, 1280, 720)["thumb"]
    assert expected_thumb == (6, 59, 794, 502)
    assert captured["dest"] == expected_thumb
    assert expected_thumb[3] <= compute_pip_layout(800, 600, 1280, 720)["footer"][1]
    assert int(captured["flags"]) & pip_module.DWM_TNP_RECTDESTINATION


def test_compute_pip_layout_places_thumb_above_footer_and_buttons_inside():
    layout = compute_pip_layout(800, 600, 1280, 720)
    assert set(layout) == {"thumb", "footer", "btn_unpark", "btn_focus", "btn_close"}

    footer = layout["footer"]
    assert footer == (0, 562, 800, 600)
    thumb = layout["thumb"]
    assert thumb == (6, 59, 794, 502)
    assert thumb[3] <= footer[1]
    thumb_w = thumb[2] - thumb[0]
    thumb_h = thumb[3] - thumb[1]
    assert thumb_w > 0 and thumb_h > 0
    assert abs(thumb_w * 720 - thumb_h * 1280) <= 1280
    assert thumb[0] >= 6 and thumb[1] >= 6
    assert thumb[2] <= 800 - 6 and thumb[3] <= footer[1] - 6

    buttons = [layout["btn_unpark"], layout["btn_focus"], layout["btn_close"]]
    for rect in buttons:
        assert rect[2] > rect[0] and rect[3] > rect[1]
        assert footer[0] <= rect[0] and rect[2] <= footer[2]
        assert footer[1] <= rect[1] and rect[3] <= footer[3]
    assert buttons[0][2] < buttons[1][0]
    assert buttons[1][2] < buttons[2][0]


def test_compute_pip_layout_honors_footer_height_and_pad():
    layout = compute_pip_layout(400, 300, 100, 100, footer_height=50, pad=0)
    assert layout["footer"] == (0, 250, 400, 300)
    assert layout["thumb"] == (75, 0, 325, 250)
    assert layout["thumb"][3] <= layout["footer"][1]


@pytest.mark.parametrize(
    ("client_w", "client_h"),
    [
        (0, 0),
        (1, 1),
        (10, 5),
        (40, 20),
        (60, 38),
        (120, 40),
        (0, 100),
        (100, 0),
        (-10, -20),
    ],
)
def test_compute_pip_layout_small_dimensions_are_resilient(client_w, client_h):
    layout = compute_pip_layout(client_w, client_h, 1280, 720)
    max_w = max(0, client_w)
    max_h = max(0, client_h)
    for name, (left, top, right, bottom) in layout.items():
        assert 0 <= left <= right <= max_w, name
        assert 0 <= top <= bottom <= max_h, name

    thumb = layout["thumb"]
    footer = layout["footer"]
    assert thumb[3] <= footer[1]
    assert footer[1] >= 0 and footer[3] == max_h

    unpark = layout["btn_unpark"]
    focus = layout["btn_focus"]
    close = layout["btn_close"]
    assert unpark[2] <= focus[0]
    assert focus[2] <= close[0]
    for rect in (unpark, focus, close):
        assert footer[1] <= rect[1] <= rect[3] <= footer[3]


def test_pip_layout_button_hit_testing_and_point_decoding():
    layout = compute_pip_layout(640, 400, 1280, 720)
    for name in ("unpark", "focus", "close"):
        left, top, right, bottom = layout[f"btn_{name}"]
        center_x = (left + right) // 2
        center_y = (top + bottom) // 2
        assert pip_module._hit_test_pip_button(layout, center_x, center_y) == name
    assert pip_module._hit_test_pip_button(layout, 2, 2) is None
    assert pip_module._hit_test_pip_button(layout, 639, 399) is None
    assert pip_module._hit_test_pip_button(compute_pip_layout(0, 0, 0, 0), 0, 0) is None

    lparam = (123 << 16) | (456 & 0xFFFF)
    assert pip_module._client_point_from_lparam(lparam) == (456, 123)
    negative = ((-5) & 0xFFFF) | (((-9) & 0xFFFF) << 16)
    assert pip_module._client_point_from_lparam(negative) == (-5, -9)


def test_pip_preview_footer_controls_dispatch_callbacks_and_hover(monkeypatch):
    class FakeUser32:
        def __init__(self) -> None:
            self.invalidated: list[int] = []
            self.destroyed: list[int] = []
            self.tracked = 0

        @staticmethod
        def _int(value):
            return int(value.value or 0) if hasattr(value, "value") else int(value or 0)

        def GetClientRect(self, _hwnd, rect_ptr):
            rect = rect_ptr._obj
            rect.left = 0
            rect.top = 0
            rect.right = 640
            rect.bottom = 400
            return 1

        def InvalidateRect(self, hwnd, _rect, _erase):
            self.invalidated.append(self._int(hwnd))
            return 1

        def TrackMouseEvent(self, _track_ptr):
            self.tracked += 1
            return 1

        def DestroyWindow(self, hwnd):
            self.destroyed.append(self._int(hwnd))
            return 1

    fake_user32 = FakeUser32()
    fake_runtime = types.SimpleNamespace(user32=fake_user32)
    monkeypatch.setattr(pip_module, "_get_win32", lambda: fake_runtime)

    preview = PipPreviewWindow()
    calls: list[str] = []
    preview.on_unpark = lambda: calls.append("unpark")
    preview.on_focus = lambda: calls.append("focus")
    preview.on_close = lambda: calls.append("close")
    hwnd = 4321
    layout = compute_pip_layout(640, 400, 0, 0)

    def click_lparam(name: str) -> int:
        left, top, right, bottom = layout[f"btn_{name}"]
        x = (left + right) // 2
        y = (top + bottom) // 2
        return ((y & 0xFFFF) << 16) | (x & 0xFFFF)

    handled, result = preview._handle_window_message(
        hwnd, pip_module.WM_MOUSEMOVE, 0, click_lparam("unpark")
    )
    assert handled is True and result == 0
    assert preview._hover_button == "unpark"
    assert fake_user32.tracked == 1
    assert fake_user32.invalidated == [hwnd]

    preview._handle_window_message(hwnd, pip_module.WM_MOUSEMOVE, 0, click_lparam("close"))
    assert preview._hover_button == "close"
    preview._handle_window_message(hwnd, pip_module.WM_MOUSELEAVE, 0, 0)
    assert preview._hover_button is None

    preview._handle_window_message(hwnd, pip_module.WM_LBUTTONUP, 0, click_lparam("unpark"))
    preview._handle_window_message(hwnd, pip_module.WM_LBUTTONUP, 0, click_lparam("focus"))
    assert calls == ["unpark", "focus"]
    assert fake_user32.destroyed == []

    preview._handle_window_message(hwnd, pip_module.WM_LBUTTONUP, 0, click_lparam("close"))
    assert calls == ["unpark", "focus", "close"]
    assert fake_user32.destroyed == [hwnd]

    other = PipPreviewWindow()
    close_calls: list[str] = []
    other.on_close = lambda: close_calls.append("close")
    other._handle_window_message(hwnd, pip_module.WM_CLOSE, 0, 0)
    other._handle_window_message(hwnd, pip_module.WM_CLOSE, 0, 0)
    assert close_calls == ["close"]
    assert fake_user32.destroyed == [hwnd, hwnd, hwnd]


def test_apply_dwm_window_attributes_uses_win11_tokens_and_ignores_failures():
    class FakeDwm:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, int]] = []

        def DwmSetWindowAttribute(self, _hwnd, attribute, ptr, size):
            value = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value
            self.calls.append((int(attribute), int(value), int(size)))
            return 0

    dwm = FakeDwm()
    pip_module._apply_dwm_window_attributes(types.SimpleNamespace(dwmapi=dwm), 99)
    assert dwm.calls == [
        (20, 1, 4),
        (33, 2, 4),
        (34, 0x004672FF, 4),
        (35, 0x00261F1D, 4),
        (36, 0x00F7F4F3, 4),
    ]

    class FailingDwm:
        def DwmSetWindowAttribute(self, *_args):
            raise OSError("unsupported")

    pip_module._apply_dwm_window_attributes(types.SimpleNamespace(dwmapi=FailingDwm()), 99)
    pip_module._apply_dwm_window_attributes(types.SimpleNamespace(dwmapi=object()), 99)

    assert pip_module.PIP_COLOR_CANVAS == 0x001C1715
    assert pip_module.PIP_COLOR_FOOTER == 0x00261F1D
    assert pip_module.PIP_COLOR_HAIRLINE == 0x00382E2B
    assert pip_module.PIP_COLOR_HOVER == 0x004A3C38
    assert pip_module.PIP_COLOR_ACCENT == 0x004672FF
    assert pip_module.PIP_COLOR_LIVE_DOT == 0x008BC938
    assert pip_module.PIP_COLOR_TEXT_PRIMARY == 0x00F7F4F3
    assert pip_module.PIP_COLOR_TEXT_SECONDARY == 0x00B5A9A4
    assert pip_module.PIP_COLOR_CLOSE_HOVER == 0x005A36E3


def test_pip_preview_open_signature_is_backward_compatible():
    parameters = inspect.signature(PipPreviewWindow.open).parameters
    assert list(parameters)[:5] == ["self", "source_hwnd", "title", "width", "height"]
    assert parameters["width"].default == 640
    assert parameters["height"].default == 400
    assert parameters["badge"].default == "PiP"
    assert parameters["on_unpark"].default is None
    assert parameters["on_focus"].default is None
    assert parameters["on_close"].default is None


def test_manager_wires_pip_footer_controls_and_mode_badges(monkeypatch):
    display = _display(
        1, primary=True, width=1920, height=1080, work_width=1920, work_height=1040
    )
    manager, backend, preview = _make_manager(monkeypatch, [display])
    backend.add_window(111, "Notes - Notepad", rect=(20, 30, 800, 600))

    assert manager.handle_op("create", mode="pip")["ok"] is True
    assert manager.handle_op("attach", target="notepad")["parked_offscreen"] is True
    restored_rect = manager.workspace_rect
    assert restored_rect is not None
    popped = manager.handle_op("pip_open", width=640, height=400)
    assert popped["ok"] is True
    assert popped["parked_offscreen"] is True
    assert preview.badge == "PiP \u00b7 Offscreen"
    assert callable(preview.on_unpark)
    assert callable(preview.on_focus)
    assert callable(preview.on_close)
    assert manager._parked_hwnds == {111}

    preview.on_unpark()
    assert manager._parked_hwnds == set()
    assert backend.windows[111]["rect"] == restored_rect
    assert preview.badge == "PiP \u00b7 Visible"

    manager.park_window_offscreen(111)
    assert manager._parked_hwnds == {111}
    preview.on_focus()
    assert manager._parked_hwnds == set()
    assert backend.focused == [111]
    assert backend.windows[111]["rect"] == restored_rect
    assert preview.badge == "PiP \u00b7 Visible"

    manager.park_window_offscreen(111)
    assert preview.is_open is True
    preview.on_close()
    assert manager._parked_hwnds == set()
    assert backend.windows[111]["rect"] == restored_rect
    assert preview.close_calls >= 1
    assert preview.is_open is False
    assert manager.workspace_rect is None
    assert manager.attached_hwnds == []
    assert manager.active_hwnd is None

    manager.mode = "vdd"
    assert manager._pip_mode_badge() == "PiP \u00b7 VDD"
    manager.mode = "pip"
    assert manager._pip_mode_badge() == "PiP \u00b7 Visible"


@pytest.mark.parametrize(
    ("launched_exe", "window_title", "window_pid"),
    [
        ("calc.exe", "Calculator", 2222),
        ("mspaint.exe", "Untitled - Paint", 2222),
        ("notepad.exe", "Untitled - Notepad", 2222),
        (r"C:\Tools\custom.exe", "Unrelated window", 1111),
    ],
)
def test_windows_backend_launch_detects_new_window_when_alias_pid_exits(
    monkeypatch, launched_exe, window_title, window_pid
):
    state = {
        "windows": {
            100: {"pid": 999, "title": window_title},
        }
    }

    class FakeUser32:
        def __init__(self, win_state):
            self.state = win_state

        @staticmethod
        def _int(handle):
            return int(handle.value or 0) if hasattr(handle, "value") else int(handle or 0)

        def IsWindowVisible(self, handle):
            return 1 if self._int(handle) in self.state["windows"] else 0

        def IsWindow(self, handle):
            return 1 if self._int(handle) in self.state["windows"] else 0

        def IsIconic(self, _handle):
            return 0

        def GetWindowTextLengthW(self, handle):
            info = self.state["windows"].get(self._int(handle), {})
            return len(str(info.get("title", "")))

        def GetWindowTextW(self, handle, buffer, _maxcount):
            info = self.state["windows"].get(self._int(handle), {})
            buffer.value = str(info.get("title", ""))
            return len(buffer.value)

        def GetClassNameW(self, _handle, buffer, _maxcount):
            buffer.value = "FakeTopLevelWindow"
            return len(buffer.value)

        def GetWindowThreadProcessId(self, handle, pid_ptr):
            info = self.state["windows"].get(self._int(handle), {})
            pid_ptr._obj.value = int(info.get("pid", 0))
            return 1

        def GetWindow(self, _handle, _cmd):
            return 0

        def GetWindowRect(self, handle, rect_ptr):
            rect = rect_ptr._obj
            rect.left = 10
            rect.top = 20
            rect.right = 810
            rect.bottom = 620
            return 1

        def EnumWindows(self, proc, lparam):
            for hwnd in list(self.state["windows"]):
                if not proc(hwnd, lparam):
                    break
            return 1

    class FakeKernel32:
        def OpenProcess(self, *_args):
            return 0

        def CreateToolhelp32Snapshot(self, *_args):
            return 0

    fake_user32 = FakeUser32(state)
    fake_runtime = types.SimpleNamespace(
        user32=fake_user32,
        kernel32=FakeKernel32(),
        ENUMWINDOWSPROC=lambda fn: fn,
        get_window_long=lambda _handle, _index: 0,
    )

    class FakeProcess:
        pid = 1111

    def fake_popen(command, startupinfo=None):
        state["windows"][200] = {
            "pid": window_pid,
            "title": window_title,
        }
        return FakeProcess()

    monkeypatch.setattr(pip_module.subprocess, "STARTUPINFO", lambda: types.SimpleNamespace(dwFlags=0, wShowWindow=0), raising=False)
    monkeypatch.setattr(pip_module.subprocess, "STARTF_USESHOWWINDOW", 1, raising=False)
    monkeypatch.setattr(pip_module.subprocess, "Popen", fake_popen)

    backend = pip_module._WindowsWorkspaceBackend.__new__(pip_module._WindowsWorkspaceBackend)
    backend._runtime = fake_runtime
    result = backend.launch_app(launched_exe, [], timeout_s=0.5)

    assert result["hwnd"] == 200
    assert result["pid"] == 1111
    assert result["title"] == window_title


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live Win32/DWM smoke test")
def test_windows_live_detect_displays_rdp_and_dwm_pip_smoke():
    import ctypes

    displays = detect_displays()
    assert displays, "expected at least one active Windows display"
    assert any(display.primary for display in displays)
    for display in displays:
        assert display.width > 0 and display.height > 0
        assert display.work_width > 0 and display.work_height > 0
        assert isinstance(display.id, int)
        assert isinstance(display.is_virtual, bool)
    assert detect_vdd_displays() == [display for display in displays if display.is_virtual]

    rdp = detect_rdp_child_session_support()
    assert isinstance(rdp, RdpChildSessionStatus)
    assert isinstance(rdp.mstscax_present, bool)
    assert isinstance(rdp.rdp_enabled, bool)
    assert isinstance(rdp.child_sessions_enabled, bool)
    assert isinstance(rdp.ready, bool)
    assert isinstance(rdp.atl_present, bool)
    assert rdp.prog_id is None or isinstance(rdp.prog_id, str)
    assert rdp.child_session_id is None or isinstance(rdp.child_session_id, int)
    assert rdp.ready == (
        rdp.mstscax_present
        and rdp.atl_present
        and rdp.child_sessions_enabled
        and bool(rdp.prog_id)
    )
    assert rdp.note

    # Create a small visible, non-activating source window so DWM has a real
    # top-level HWND to mirror regardless of what else is on the desktop.
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    HWND = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        HWND,
        HWND,
        HWND,
        ctypes.c_void_p,
    ]
    user32.CreateWindowExW.restype = HWND
    user32.ShowWindow.argtypes = [HWND, ctypes.c_int]
    user32.ShowWindow.restype = ctypes.c_int
    user32.UpdateWindow.argtypes = [HWND]
    user32.UpdateWindow.restype = ctypes.c_int
    user32.DestroyWindow.argtypes = [HWND]
    user32.DestroyWindow.restype = ctypes.c_int
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = HWND

    WS_POPUP = 0x80000000
    WS_VISIBLE = 0x10000000
    source_hwnd = 0
    preview = PipPreviewWindow()
    try:
        handle = user32.CreateWindowExW(
            0,
            "STATIC",
            "Freefall PiP Live Smoke Source",
            WS_POPUP | WS_VISIBLE,
            80,
            80,
            240,
            160,
            None,
            None,
            kernel32.GetModuleHandleW(None),
            None,
        )
        assert handle, f"CreateWindowExW failed: {ctypes.get_last_error()}"
        source_hwnd = int(handle)
        user32.ShowWindow(HWND(source_hwnd), 4)  # SW_SHOWNOACTIVATE
        user32.UpdateWindow(HWND(source_hwnd))

        assert preview.open(
            source_hwnd,
            "Freefall PiP Live Smoke Preview",
            width=240,
            height=160,
        ) is True
        assert preview.is_open is True
        assert preview.hwnd and preview.hwnd != source_hwnd
        assert preview.source_hwnd == source_hwnd
        assert preview.title == "Freefall PiP · Freefall PiP Live Smoke Source"

        deadline = time.monotonic() + 2.0
        source_size = None
        while time.monotonic() < deadline:
            source_size = preview.query_source_size()
            if source_size is not None:
                break
            time.sleep(0.05)
        assert source_size is not None, "DwmQueryThumbnailSourceSize returned no size"
        assert source_size[0] > 0 and source_size[1] > 0
    finally:
        preview.close()
        preview.close()
        if source_hwnd:
            user32.DestroyWindow(HWND(source_hwnd))
    assert preview.is_open is False
    assert preview.hwnd is None
    assert preview.source_hwnd is None
    assert preview.query_source_size() is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live Win32 API test")
def test_windows_live_active_cursor_work_area_matches_detected_display():
    runtime = pip_module._get_win32()
    work_rect = pip_module._active_cursor_work_area(runtime)
    left, top, width, height = work_rect
    assert width > 0 and height > 0
    displays = detect_displays()
    assert displays, "expected at least one active Windows display"
    assert any(
        (display.work_left, display.work_top, display.work_width, display.work_height)
        == (left, top, width, height)
        for display in displays
    ), f"cursor work rect {work_rect} did not match any detected display"
