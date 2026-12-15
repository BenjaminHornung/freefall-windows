"""Tests for the Windows VDD, DWM PiP, and virtual workspace package."""
from __future__ import annotations

import json
import sys
import time

import pytest

import freefall.workspace.pip as pip_module
import freefall.workspace.vdd as vdd_module
from freefall.workspace import (
    DisplayDeviceInfo,
    PipPreviewWindow,
    RdpChildSessionStatus,
    VirtualWorkspaceManager,
    classify_virtual_adapter,
    detect_displays,
    detect_rdp_child_session_support,
    detect_vdd_displays,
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


def _make_manager(
    monkeypatch: pytest.MonkeyPatch,
    displays: list[DisplayDeviceInfo],
    *,
    backend: FakeBackend | None = None,
    preview: FakePreview | None = None,
    rdp_ready: bool = False,
) -> tuple[VirtualWorkspaceManager, FakeBackend, FakePreview]:
    backend = backend or FakeBackend()
    preview = preview or FakePreview()
    monkeypatch.setattr(vdd_module, "detect_displays", lambda: list(displays))
    monkeypatch.setattr(vdd_module, "detect_rdp_child_session_support", lambda: _rdp_status(rdp_ready))
    monkeypatch.setattr(vdd_module, "_dwm_composition_enabled", lambda: True)
    manager = VirtualWorkspaceManager(backend=backend, preview=preview)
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
    expected_recommended = "pip" if sys.platform == "win32" else "unsupported"
    assert status["recommended_mode"] == expected_recommended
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
    assert backend.placed[-1] == (111, manager.workspace_rect, True)
    assert attached["rect"] == manager.workspace_rect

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
    assert launched["rect"] == manager.workspace_rect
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
    assert len(preview.open_calls) == open_count_before

    # closing the workspace clears state, closes PiP, and is safely idempotent
    closed = manager.handle_op("close")
    assert closed["ok"] is True
    assert closed["workspace_rect"] is None
    assert closed["attached_hwnds"] == []
    assert closed["active_hwnd"] is None
    assert manager.workspace_rect is None
    assert manager.attached_hwnds == []
    assert manager.active_hwnd is None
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
    assert manager.workspace_rect is None

    manager, _backend, _preview = _make_manager(monkeypatch, [display], rdp_ready=True)
    ready = manager.handle_op("create", mode="rdp-child")
    assert ready["ok"] is True
    assert ready["mode"] == "rdp-child"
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
    assert rdp.ready == (
        rdp.mstscax_present and rdp.rdp_enabled and rdp.child_sessions_enabled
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
