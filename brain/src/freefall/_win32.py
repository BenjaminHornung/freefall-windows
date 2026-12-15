"""Win32 ctypes helpers shared by Windows capture, input, hook, and power modules.

Uses only Python stdlib ctypes (zero extra dependencies). Safe to import on
non-Windows platforms: constants and pure helpers work anywhere, and Win32
API calls only execute when sys.platform == "win32".
"""
from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

# Marker put into dwExtraInfo on all injected mouse/keyboard events so
# low-level hooks distinguish agent input from real user input.
OUR_TAG = 0x05C7D1FE

# SetThreadExecutionState flags (documented Windows power API, no lock-screen bypass)
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
ES_CONTINUOUS = 0x80000000

_DPI_AWARE = False


def ensure_dpi_aware() -> None:
    """Put the current process into per-monitor DPI-aware v2 mode (idempotent)."""
    global _DPI_AWARE
    if _DPI_AWARE or sys.platform != "win32":
        return
    _DPI_AWARE = True
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        if ctypes.WinDLL("shcore", use_last_error=True).SetProcessDpiAwareness(2) == 0:
            return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


class KeepAwake:
    """RAII guard keeping display/system awake during active tasks on Windows.

    Uses documented SetThreadExecutionState only; never interacts with Winlogon
    or bypasses the lock screen.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.platform == "win32"
        self._active = False

    def __enter__(self) -> "KeepAwake":
        if self.enabled:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.SetThreadExecutionState(
                    ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
                )
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, *_exc) -> None:
        if self._active:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass
            self._active = False


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    exe: str
    title: str
    left: int
    top: int
    width: int
    height: int


def match_target_window(windows: list[WindowInfo], target_app: str) -> WindowInfo | None:
    """Pure target-window matcher: exact exe stem first, then exe/title substring."""
    needle = target_app.strip().lower()
    if not needle:
        return None
    needle_stem = needle[:-4] if needle.endswith(".exe") else needle
    for w in windows:
        exe = w.exe.lower()
        stem = exe[:-4] if exe.endswith(".exe") else exe
        if stem == needle_stem or exe == needle:
            return w
    for w in windows:
        if needle in w.exe.lower() or needle in w.title.lower():
            return w
    return None


def list_windows() -> list[WindowInfo]:
    """Enumerate visible top-level windows with exe name, title, and bounds."""
    if sys.platform != "win32":
        return []
    ensure_dpi_aware()
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
    except Exception:
        dwmapi = None

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW = 0x00000080

    found: list[WindowInfo] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _exe_for_pid(pid: int) -> str:
        if not pid:
            return ""
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                full = buf.value
                return full.rsplit("\\", 1)[-1]
        finally:
            kernel32.CloseHandle(handle)
        return ""

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        exstyle = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if exstyle & WS_EX_TOOLWINDOW:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        tbuf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, tbuf, length + 1)
        title = tbuf.value.strip()
        if not title:
            return True
        rect = wintypes.RECT()
        got_rect = False
        if dwmapi is not None:
            res = dwmapi.DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                ctypes.byref(rect),
                ctypes.sizeof(rect),
            )
            got_rect = res == 0
        if not got_rect and not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w <= 1 or h <= 1:
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        found.append(
            WindowInfo(
                hwnd=int(hwnd),
                pid=int(pid.value),
                exe=_exe_for_pid(int(pid.value)),
                title=title,
                left=int(rect.left),
                top=int(rect.top),
                width=int(w),
                height=int(h),
            )
        )
        return True

    cb = EnumWindowsProc(callback)
    user32.EnumWindows(cb, 0)
    return found


def find_window_by_target(target_app: str) -> WindowInfo | None:
    return match_target_window(list_windows(), target_app)
