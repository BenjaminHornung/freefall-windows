"""Zero-dependency Windows workspace control and live DWM Picture-in-Picture.

``PipPreviewWindow`` mirrors a target top-level window using the Windows
Desktop Window Manager thumbnail API (``DwmRegisterThumbnail`` /
``DwmUpdateThumbnailProperties``).  Thumbnails are composited live in hardware
by DWM at the display refresh rate; no polling timer or screen-capture loop is
needed.  All Win32 calls use explicit 64-bit-safe ctypes prototypes.

The module is import-safe on non-Windows platforms.  Window management actions
require Windows; ``VirtualWorkspaceManager`` supports an injectable backend
for deterministic cross-platform tests.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from typing import Any

from .._win32 import ensure_dpi_aware
from . import vdd

# Window styles / messages / placement flags.
WS_CAPTION = 0x00C00000
WS_SYSMENU = 0x00080000
WS_THICKFRAME = 0x00040000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

WM_DESTROY = 0x0002
WM_SIZE = 0x0005
WM_CLOSE = 0x0010
WM_APP = 0x8000
WM_APP_RETARGET = WM_APP + 1

SW_SHOWNORMAL = 1
SW_SHOWNOACTIVATE = 4
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_NOOWNERZORDER = 0x0200

GWL_EXSTYLE = -20
GW_OWNER = 4
SPI_GETWORKAREA = 0x0030
IDC_ARROW = 32512
COLOR_WINDOW = 5

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ERROR_CLASS_ALREADY_EXISTS = 1410
TH32CS_SNAPPROCESS = 0x00000002

# DWM thumbnail API constants.
DWM_TNP_RECTDESTINATION = 0x00000001
DWM_TNP_RECTSOURCE = 0x00000002
DWM_TNP_OPACITY = 0x00000004
DWM_TNP_VISIBLE = 0x00000008
DWM_TNP_SOURCECLIENTAREAONLY = 0x00000010

PIP_CLASS_NAME = "FreefallBrainPiPClass"


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_int32),
        ("top", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("bottom", ctypes.c_int32),
    ]


class _SIZE(ctypes.Structure):
    _fields_ = [
        ("cx", ctypes.c_int32),
        ("cy", ctypes.c_int32),
    ]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint32),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint32),
        ("pt_x", ctypes.c_int32),
        ("pt_y", ctypes.c_int32),
        ("lPrivate", ctypes.c_uint32),
    ]


class _DWM_THUMBNAIL_PROPERTIES(ctypes.Structure):
    _fields_ = [
        ("dwFlags", ctypes.c_uint32),
        ("rcDestination", _RECT),
        ("rcSource", _RECT),
        ("opacity", ctypes.c_uint8),
        ("fVisible", ctypes.c_int32),
        ("fSourceClientAreaOnly", ctypes.c_int32),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _hwnd_arg(hwnd: int | None) -> ctypes.c_void_p | None:
    return ctypes.c_void_p(int(hwnd)) if hwnd else None


class _Win32Runtime:
    """Lazily loaded Win32 DLLs, structures, and explicit prototypes."""

    def __init__(self) -> None:
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)

        self.WNDPROC = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        )
        self.ENUMWINDOWSPROC = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ssize_t,
        )

        wndproc_type = self.WNDPROC

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_uint32),
                ("style", ctypes.c_uint32),
                ("lpfnWndProc", wndproc_type),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", ctypes.c_void_p),
                ("hIcon", ctypes.c_void_p),
                ("hCursor", ctypes.c_void_p),
                ("hbrBackground", ctypes.c_void_p),
                ("lpszMenuName", ctypes.c_wchar_p),
                ("lpszClassName", ctypes.c_wchar_p),
                ("hIconSm", ctypes.c_void_p),
            ]

        self.WNDCLASSEXW = WNDCLASSEXW
        u = self.user32
        k = self.kernel32
        d = self.dwmapi

        u.EnumWindows.argtypes = [self.ENUMWINDOWSPROC, ctypes.c_ssize_t]
        u.EnumWindows.restype = ctypes.c_int
        u.IsWindow.argtypes = [ctypes.c_void_p]
        u.IsWindow.restype = ctypes.c_int
        u.IsWindowVisible.argtypes = [ctypes.c_void_p]
        u.IsWindowVisible.restype = ctypes.c_int
        u.IsIconic.argtypes = [ctypes.c_void_p]
        u.IsIconic.restype = ctypes.c_int
        u.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        u.GetWindowTextLengthW.restype = ctypes.c_int
        u.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        u.GetWindowTextW.restype = ctypes.c_int
        u.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        u.GetClassNameW.restype = ctypes.c_int
        u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        u.GetWindowThreadProcessId.restype = ctypes.c_uint32

        get_window_long = getattr(u, "GetWindowLongPtrW", None)
        if get_window_long is not None:
            get_window_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_window_long.restype = ctypes.c_ssize_t
        else:  # pragma: no cover - 32-bit Python fallback
            get_window_long = u.GetWindowLongW
            get_window_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_window_long.restype = ctypes.c_int32
        self.get_window_long = get_window_long

        u.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        u.GetWindow.restype = ctypes.c_void_p
        u.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
        u.GetWindowRect.restype = ctypes.c_int
        u.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
        u.GetClientRect.restype = ctypes.c_int
        u.SetWindowPos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        u.SetWindowPos.restype = ctypes.c_int
        u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        u.ShowWindow.restype = ctypes.c_int
        u.UpdateWindow.argtypes = [ctypes.c_void_p]
        u.UpdateWindow.restype = ctypes.c_int
        u.SetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        u.SetWindowTextW.restype = ctypes.c_int
        u.DestroyWindow.argtypes = [ctypes.c_void_p]
        u.DestroyWindow.restype = ctypes.c_int
        u.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t]
        u.PostMessageW.restype = ctypes.c_int
        u.PostQuitMessage.argtypes = [ctypes.c_int]
        u.PostQuitMessage.restype = None
        u.DefWindowProcW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        u.DefWindowProcW.restype = ctypes.c_ssize_t
        u.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        u.RegisterClassExW.restype = ctypes.c_uint16
        u.CreateWindowExW.argtypes = [
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        u.CreateWindowExW.restype = ctypes.c_void_p
        u.AdjustWindowRectEx.argtypes = [ctypes.POINTER(_RECT), ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        u.AdjustWindowRectEx.restype = ctypes.c_int
        u.SystemParametersInfoW.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        u.SystemParametersInfoW.restype = ctypes.c_int
        u.GetSystemMetrics.argtypes = [ctypes.c_int]
        u.GetSystemMetrics.restype = ctypes.c_int
        u.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u.LoadCursorW.restype = ctypes.c_void_p
        u.GetMessageW.argtypes = [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        u.GetMessageW.restype = ctypes.c_int
        u.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
        u.TranslateMessage.restype = ctypes.c_int
        u.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
        u.DispatchMessageW.restype = ctypes.c_ssize_t

        k.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k.GetModuleHandleW.restype = ctypes.c_void_p
        k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.OpenProcess.restype = ctypes.c_void_p
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = ctypes.c_int
        k.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        k.QueryFullProcessImageNameW.restype = ctypes.c_int
        k.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        k.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k.Process32FirstW.restype = ctypes.c_int
        k.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k.Process32NextW.restype = ctypes.c_int

        d.DwmRegisterThumbnail.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        d.DwmRegisterThumbnail.restype = ctypes.c_int32
        d.DwmUnregisterThumbnail.argtypes = [ctypes.c_void_p]
        d.DwmUnregisterThumbnail.restype = ctypes.c_int32
        d.DwmUpdateThumbnailProperties.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_DWM_THUMBNAIL_PROPERTIES),
        ]
        d.DwmUpdateThumbnailProperties.restype = ctypes.c_int32
        d.DwmQueryThumbnailSourceSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SIZE)]
        d.DwmQueryThumbnailSourceSize.restype = ctypes.c_int32


_RUNTIME_LOCK = threading.Lock()
_RUNTIME: _Win32Runtime | None = None


def _get_win32() -> _Win32Runtime:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                runtime = _Win32Runtime()
                ensure_dpi_aware()
                _RUNTIME = runtime
    return _RUNTIME


_WINDOW_CLASS_LOCK = threading.Lock()
_WINDOW_CLASS_REGISTERED = False
_WNDPROC_REF: Any = None
_HWND_INSTANCES: dict[int, "PipPreviewWindow"] = {}
_HWND_INSTANCES_LOCK = threading.RLock()


def _dispatch_window_message(runtime: _Win32Runtime, hwnd, msg, wparam, lparam) -> int:
    key = int(hwnd) if hwnd else 0
    try:
        with _HWND_INSTANCES_LOCK:
            instance = _HWND_INSTANCES.get(key)
        if instance is not None:
            handled, result = instance._handle_window_message(
                key, int(msg), int(wparam), int(lparam)
            )
            if handled:
                return int(result)
    except Exception:
        # Never let a Python exception unwind through a C callback.
        pass
    return int(runtime.user32.DefWindowProcW(hwnd, msg, wparam, lparam))


def _ensure_pip_window_class(runtime: _Win32Runtime) -> None:
    global _WINDOW_CLASS_REGISTERED, _WNDPROC_REF
    if _WINDOW_CLASS_REGISTERED:
        return
    with _WINDOW_CLASS_LOCK:
        if _WINDOW_CLASS_REGISTERED:
            return

        def window_proc(hwnd, msg, wparam, lparam):
            return _dispatch_window_message(runtime, hwnd, msg, wparam, lparam)

        _WNDPROC_REF = runtime.WNDPROC(window_proc)
        wc = runtime.WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(runtime.WNDCLASSEXW)
        wc.style = 0
        wc.lpfnWndProc = _WNDPROC_REF
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        wc.hInstance = runtime.kernel32.GetModuleHandleW(None)
        wc.hIcon = None
        wc.hCursor = runtime.user32.LoadCursorW(None, ctypes.c_void_p(IDC_ARROW))
        wc.hbrBackground = ctypes.c_void_p(COLOR_WINDOW + 1)
        wc.lpszMenuName = None
        wc.lpszClassName = PIP_CLASS_NAME
        wc.hIconSm = None
        atom = runtime.user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            error = ctypes.get_last_error()
            if error != ERROR_CLASS_ALREADY_EXISTS:
                raise OSError(error, "RegisterClassExW failed")
        _WINDOW_CLASS_REGISTERED = True


class PipPreviewWindow:
    """Live always-on-top DWM thumbnail preview window (Windows-only runtime)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._hwnd: int | None = None
        self._source_hwnd: int | None = None
        self._thumbnail: int | None = None
        self._title = "Freefall PiP Preview"
        self._open = False
        self._close_requested = False
        self._ready_event = threading.Event()
        self._closed_event = threading.Event()
        self._initial_error: str | None = None
        self._last_error: str | None = None
        self._pending_source: int | None = None
        self._pending_title: str | None = None
        self._retarget_event = threading.Event()
        self._retarget_result = False
        self._retarget_error: str | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return bool(
                self._open
                and self._hwnd is not None
                and self._thread is not None
                and self._thread.is_alive()
            )

    @property
    def hwnd(self) -> int | None:
        with self._lock:
            return self._hwnd

    @property
    def source_hwnd(self) -> int | None:
        with self._lock:
            return self._source_hwnd

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def open(
        self,
        source_hwnd: int,
        title: str,
        width: int = 640,
        height: int = 400,
    ) -> bool:
        """Open the preview, or retarget it if already open."""
        if sys.platform != "win32":
            raise RuntimeError("PipPreviewWindow requires Windows and DWM composition")
        source = int(source_hwnd)
        if source <= 0:
            raise ValueError("source_hwnd must be a positive HWND")
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        title_text = str(title) if title else "Freefall PiP Preview"

        with self._lock:
            thread = self._thread
            if thread is not None and thread.is_alive():
                if self._open and self._hwnd:
                    existing = self._hwnd
                else:
                    existing = None
            else:
                existing = None
        if existing is not None:
            return self._retarget_and_wait(source, title_text)
        if thread is not None and thread.is_alive():
            # Another open is still completing; wait for it before retargeting.
            self._ready_event.wait(5.0)
            with self._lock:
                existing = self._hwnd if self._open else None
            if existing is not None:
                return self._retarget_and_wait(source, title_text)
            raise RuntimeError(self._initial_error or "PiP preview failed to open")

        with self._lock:
            self._initial_error = None
            self._last_error = None
            self._ready_event.clear()
            self._closed_event.clear()
            self._open = False
            self._close_requested = False
            self._hwnd = None
            self._source_hwnd = source
            self._thumbnail = None
            self._title = title_text
            self._pending_source = source
            self._pending_title = title_text
            thread = threading.Thread(
                target=self._thread_main,
                args=(source, title_text, width, height),
                name="FreefallBrainPiP",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        if not self._ready_event.wait(5.0):
            with self._lock:
                self._close_requested = True
                hwnd = self._hwnd
            if hwnd:
                try:
                    _get_win32().user32.PostMessageW(_hwnd_arg(hwnd), WM_CLOSE, 0, 0)
                except Exception:
                    pass
            thread.join(timeout=2.0)
            raise RuntimeError("timed out waiting for PiP preview window")

        with self._lock:
            error = self._initial_error
            opened = self._open and self._hwnd is not None
        if error or not opened:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)
            raise RuntimeError(error or "failed to create PiP preview window")
        return True

    def retarget(self, source_hwnd: int, title: str | None = None) -> bool:
        """Point an open preview at a different top-level window."""
        if sys.platform != "win32":
            return False
        source = int(source_hwnd)
        if source <= 0:
            raise ValueError("source_hwnd must be a positive HWND")
        with self._lock:
            if not (self._open and self._hwnd and self._thread and self._thread.is_alive()):
                return False
            new_title = self._title if title is None else str(title)
        return self._retarget_and_wait(source, new_title)

    def _retarget_and_wait(self, source: int, title: str) -> bool:
        with self._lock:
            hwnd = self._hwnd
            if not (self._open and hwnd and self._thread and self._thread.is_alive()):
                return False
            self._pending_source = source
            self._pending_title = title
            self._retarget_result = False
            self._retarget_error = None
            self._retarget_event.clear()
        if not _get_win32().user32.PostMessageW(_hwnd_arg(hwnd), WM_APP_RETARGET, 0, 0):
            raise RuntimeError("failed to post retarget message to PiP window")
        if not self._retarget_event.wait(3.0):
            raise RuntimeError("timed out retargeting PiP preview")
        with self._lock:
            ok = self._retarget_result
            error = self._retarget_error
        if not ok:
            raise RuntimeError(error or "failed to retarget PiP preview")
        return True

    def query_source_size(self) -> tuple[int, int] | None:
        """Return the mirrored source's size via DwmQueryThumbnailSourceSize."""
        if sys.platform != "win32":
            return None
        try:
            runtime = _get_win32()
        except Exception:
            return None
        with self._lock:
            thumb = self._thumbnail
            if not self._open or not thumb:
                return None
            size = _SIZE()
            hr = runtime.dwmapi.DwmQueryThumbnailSourceSize(
                _hwnd_arg(thumb), ctypes.byref(size)
            )
            if hr != 0 or size.cx <= 0 or size.cy <= 0:
                return None
            return (int(size.cx), int(size.cy))

    def close(self) -> None:
        """Close the preview and its DWM thumbnail; safe to call repeatedly."""
        with self._lock:
            thread = self._thread
            hwnd = self._hwnd
            self._close_requested = True
            already_closed = thread is None and hwnd is None and not self._open
        if already_closed:
            return
        if hwnd and sys.platform == "win32":
            try:
                _get_win32().user32.PostMessageW(_hwnd_arg(hwnd), WM_CLOSE, 0, 0)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
            if thread.is_alive() and hwnd and sys.platform == "win32":
                try:
                    _get_win32().user32.PostMessageW(_hwnd_arg(hwnd), WM_CLOSE, 0, 0)
                except Exception:
                    pass
                thread.join(timeout=2.0)
        with self._lock:
            if thread is not None and not thread.is_alive() and self._thread is thread:
                self._thread = None
            if thread is None or not thread.is_alive():
                self._open = False
                self._hwnd = None
                self._source_hwnd = None
                self._thumbnail = None
            self._close_requested = False

    def _thread_main(self, source: int, title: str, width: int, height: int) -> None:
        runtime: _Win32Runtime | None = None
        hwnd_int = 0
        started = False
        try:
            runtime = _get_win32()
            _ensure_pip_window_class(runtime)

            style = WS_CAPTION | WS_SYSMENU | WS_THICKFRAME
            exstyle = WS_EX_TOPMOST | WS_EX_NOACTIVATE

            frame = _RECT(0, 0, int(width), int(height))
            if not runtime.user32.AdjustWindowRectEx(
                ctypes.byref(frame), style, 0, exstyle
            ):
                raise OSError(ctypes.get_last_error(), "AdjustWindowRectEx failed")
            outer_w = max(1, int(frame.right - frame.left))
            outer_h = max(1, int(frame.bottom - frame.top))

            work = _RECT()
            if runtime.user32.SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                ctypes.cast(ctypes.byref(work), ctypes.c_void_p),
                0,
            ):
                work_left, work_top = int(work.left), int(work.top)
                work_right, work_bottom = int(work.right), int(work.bottom)
            else:
                work_left, work_top = 0, 0
                work_right = int(runtime.user32.GetSystemMetrics(0)) or 1920
                work_bottom = int(runtime.user32.GetSystemMetrics(1)) or 1080

            margin = 16
            work_w = max(1, work_right - work_left)
            work_h = max(1, work_bottom - work_top)
            outer_w = min(outer_w, max(120, work_w - 2 * margin))
            outer_h = min(outer_h, max(100, work_h - 2 * margin))
            x = max(work_left + margin, work_right - margin - outer_w)
            y = max(work_top + margin, work_bottom - margin - outer_h)

            module = runtime.kernel32.GetModuleHandleW(None)
            hwnd = runtime.user32.CreateWindowExW(
                exstyle,
                PIP_CLASS_NAME,
                title,
                style,
                x,
                y,
                outer_w,
                outer_h,
                None,
                None,
                module,
                None,
            )
            if not hwnd:
                raise OSError(ctypes.get_last_error(), "CreateWindowExW failed")
            hwnd_int = int(hwnd)
            with _HWND_INSTANCES_LOCK:
                _HWND_INSTANCES[hwnd_int] = self
            with self._lock:
                if self._close_requested:
                    raise RuntimeError("PiP preview closed while opening")
                self._hwnd = hwnd_int
                self._source_hwnd = source
                self._title = title

            self._apply_source_on_thread(hwnd_int, source, title)

            runtime.user32.SetWindowPos(
                _hwnd_arg(hwnd_int),
                ctypes.c_void_p(-1),  # HWND_TOPMOST
                x,
                y,
                outer_w,
                outer_h,
                SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            )
            runtime.user32.ShowWindow(_hwnd_arg(hwnd_int), SW_SHOWNOACTIVATE)
            runtime.user32.UpdateWindow(_hwnd_arg(hwnd_int))
            with self._lock:
                if self._close_requested:
                    raise RuntimeError("PiP preview closed while opening")
                self._open = True
            started = True
            self._ready_event.set()

            msg = _MSG()
            while True:
                result = runtime.user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if result <= 0:
                    break
                runtime.user32.TranslateMessage(ctypes.byref(msg))
                runtime.user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            with self._lock:
                self._initial_error = str(exc)
                self._last_error = str(exc)
            if runtime is not None and hwnd_int:
                try:
                    runtime.user32.DestroyWindow(_hwnd_arg(hwnd_int))
                except Exception:
                    pass
                try:
                    runtime.user32.PostQuitMessage(0)
                except Exception:
                    pass
            if not started:
                self._ready_event.set()
        finally:
            if hwnd_int:
                with _HWND_INSTANCES_LOCK:
                    _HWND_INSTANCES.pop(hwnd_int, None)
            self._cleanup_thumbnail()
            with self._lock:
                self._open = False
                self._hwnd = None
                self._source_hwnd = None
                self._thumbnail = None
                self._close_requested = False
            self._closed_event.set()

    def _handle_window_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> tuple[bool, int]:
        if msg == WM_SIZE:
            self._refresh_thumbnail_destination(hwnd)
            return True, 0
        if msg == WM_CLOSE:
            _get_win32().user32.DestroyWindow(_hwnd_arg(hwnd))
            return True, 0
        if msg == WM_DESTROY:
            self._cleanup_thumbnail()
            with _HWND_INSTANCES_LOCK:
                _HWND_INSTANCES.pop(hwnd, None)
            with self._lock:
                self._open = False
                self._source_hwnd = None
                self._hwnd = None
            _get_win32().user32.PostQuitMessage(0)
            return True, 0
        if msg == WM_APP_RETARGET:
            self._handle_retarget_message(hwnd)
            return True, 0
        return False, 0

    def _handle_retarget_message(self, hwnd: int) -> None:
        with self._lock:
            source = self._pending_source
            title = self._pending_title
        try:
            if source is None:
                raise RuntimeError("no retarget source was provided")
            self._apply_source_on_thread(hwnd, int(source), title or self._title)
            result = True
            error = None
        except Exception as exc:
            result = False
            error = str(exc)
        with self._lock:
            self._retarget_result = result
            self._retarget_error = error
            if error:
                self._last_error = error
        self._retarget_event.set()

    def _apply_source_on_thread(self, hwnd: int, source: int, title: str) -> None:
        runtime = _get_win32()
        source_handle = _hwnd_arg(source)
        if not source_handle or not runtime.user32.IsWindow(source_handle):
            raise RuntimeError(f"source HWND {source} is not a valid window")

        new_thumb = ctypes.c_void_p(0)
        hr = runtime.dwmapi.DwmRegisterThumbnail(
            _hwnd_arg(hwnd), source_handle, ctypes.byref(new_thumb)
        )
        if hr != 0 or not new_thumb.value:
            raise RuntimeError(
                f"DwmRegisterThumbnail failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})"
            )
        thumb = int(new_thumb.value)
        try:
            props = self._build_thumbnail_properties(runtime, hwnd, full=True)
            update_hr = runtime.dwmapi.DwmUpdateThumbnailProperties(
                _hwnd_arg(thumb), ctypes.byref(props)
            )
            if update_hr != 0:
                raise RuntimeError(
                    f"DwmUpdateThumbnailProperties failed (HRESULT 0x{update_hr & 0xFFFFFFFF:08X})"
                )
        except Exception:
            runtime.dwmapi.DwmUnregisterThumbnail(_hwnd_arg(thumb))
            raise

        with self._lock:
            old_thumb = self._thumbnail
            self._thumbnail = thumb
            self._source_hwnd = int(source)
            self._title = title
        if old_thumb and old_thumb != thumb:
            runtime.dwmapi.DwmUnregisterThumbnail(_hwnd_arg(old_thumb))
        runtime.user32.SetWindowTextW(_hwnd_arg(hwnd), title)

    def _build_thumbnail_properties(
        self, runtime: _Win32Runtime, hwnd: int, *, full: bool
    ) -> _DWM_THUMBNAIL_PROPERTIES:
        client = _RECT()
        if runtime.user32.GetClientRect(_hwnd_arg(hwnd), ctypes.byref(client)):
            width = max(0, int(client.right - client.left))
            height = max(0, int(client.bottom - client.top))
        else:
            width = 0
            height = 0
        props = _DWM_THUMBNAIL_PROPERTIES()
        props.dwFlags = DWM_TNP_RECTDESTINATION | DWM_TNP_VISIBLE
        props.rcDestination.left = 0
        props.rcDestination.top = 0
        props.rcDestination.right = width
        props.rcDestination.bottom = height
        props.fVisible = 1
        if full:
            props.dwFlags |= DWM_TNP_OPACITY | DWM_TNP_SOURCECLIENTAREAONLY
            props.opacity = 255
            props.fSourceClientAreaOnly = 0
        return props

    def _refresh_thumbnail_destination(self, hwnd: int) -> None:
        runtime = _get_win32()
        with self._lock:
            thumb = self._thumbnail
        if not thumb:
            return
        props = self._build_thumbnail_properties(runtime, hwnd, full=False)
        if props.rcDestination.right <= 0 or props.rcDestination.bottom <= 0:
            return
        hr = runtime.dwmapi.DwmUpdateThumbnailProperties(
            _hwnd_arg(thumb), ctypes.byref(props)
        )
        if hr != 0:
            with self._lock:
                self._last_error = (
                    f"DwmUpdateThumbnailProperties failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})"
                )

    def _cleanup_thumbnail(self) -> None:
        if sys.platform != "win32":
            with self._lock:
                self._thumbnail = None
            return
        with self._lock:
            thumb = self._thumbnail
            self._thumbnail = None
        if not thumb:
            return
        try:
            _get_win32().dwmapi.DwmUnregisterThumbnail(_hwnd_arg(thumb))
        except Exception:
            pass


class _UnsupportedBackend:
    """No-op backend used when running outside Windows."""

    def find_window(self, target: str) -> int | None:
        return None

    def window_title(self, hwnd: int) -> str:
        return ""

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        return None

    def is_window(self, hwnd: int) -> bool:
        return False

    def place_window(
        self,
        hwnd: int,
        rect: tuple[int, int, int, int],
        *,
        no_activate: bool = True,
    ) -> bool:
        return False

    def launch_app(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        raise RuntimeError("Virtual workspace control is only supported on Windows")


def _parse_hwnd_target(target: str) -> int | None:
    text = target.strip()
    if not text:
        return None
    try:
        return int(text, 10)
    except ValueError:
        if text.lower().startswith("0x"):
            try:
                return int(text, 16)
            except ValueError:
                return None
        return None


class _WindowsWorkspaceBackend:
    """Win32 implementation for window discovery, placement, and launching."""

    def __init__(self) -> None:
        self._runtime = _get_win32()

    def _get_text(self, runtime: _Win32Runtime, hwnd: int) -> str:
        length = runtime.user32.GetWindowTextLengthW(_hwnd_arg(hwnd))
        if length <= 0:
            return ""
        buffer = ctypes.create_unicode_buffer(length + 1)
        runtime.user32.GetWindowTextW(_hwnd_arg(hwnd), buffer, length + 1)
        return buffer.value.strip()

    def _get_class_name(self, runtime: _Win32Runtime, hwnd: int) -> str:
        buffer = ctypes.create_unicode_buffer(256)
        length = runtime.user32.GetClassNameW(_hwnd_arg(hwnd), buffer, 256)
        return buffer.value[:length] if length > 0 else ""

    def _get_pid(self, runtime: _Win32Runtime, hwnd: int) -> int:
        pid = ctypes.c_uint32(0)
        runtime.user32.GetWindowThreadProcessId(_hwnd_arg(hwnd), ctypes.byref(pid))
        return int(pid.value)

    def _exe_for_pid(
        self, runtime: _Win32Runtime, pid: int, cache: dict[int, str]
    ) -> str:
        if pid in cache:
            return cache[pid]
        exe = ""
        if pid:
            handle = runtime.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, 0, pid
            )
            if handle:
                try:
                    buffer = ctypes.create_unicode_buffer(1024)
                    size = ctypes.c_uint32(len(buffer))
                    if runtime.kernel32.QueryFullProcessImageNameW(
                        handle, 0, buffer, ctypes.byref(size)
                    ):
                        exe = buffer.value.rsplit("\\", 1)[-1]
                finally:
                    runtime.kernel32.CloseHandle(handle)
        cache[pid] = exe
        return exe

    def _enumerate_windows(self, runtime: _Win32Runtime) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        process_cache: dict[int, str] = {}

        def callback(hwnd, _lparam):
            if not hwnd:
                return 1
            key = int(hwnd)
            handle = _hwnd_arg(key)
            if not runtime.user32.IsWindowVisible(handle):
                return 1
            if runtime.user32.IsIconic(handle):
                return 1
            exstyle = runtime.get_window_long(handle, GWL_EXSTYLE)
            if exstyle & WS_EX_TOOLWINDOW:
                return 1
            if self._get_class_name(runtime, key) == PIP_CLASS_NAME:
                return 1
            title = self._get_text(runtime, key)
            pid = self._get_pid(runtime, key)
            exe = self._exe_for_pid(runtime, pid, process_cache)
            owned = bool(runtime.user32.GetWindow(handle, GW_OWNER))
            entries.append(
                {
                    "hwnd": key,
                    "pid": pid,
                    "exe": exe,
                    "title": title,
                    "owned": owned,
                }
            )
            return 1

        proc = runtime.ENUMWINDOWSPROC(callback)
        runtime.user32.EnumWindows(proc, 0)
        return entries

    def find_window(self, target: str) -> int | None:
        text = (target or "").strip()
        if not text:
            return None
        runtime = self._runtime

        numeric_hwnd = _parse_hwnd_target(text)
        if numeric_hwnd is not None and numeric_hwnd > 0:
            if runtime.user32.IsWindow(_hwnd_arg(numeric_hwnd)):
                return numeric_hwnd

        needle = text.lower()
        needle_stem = needle[:-4] if needle.endswith(".exe") else needle
        best_key: tuple[int, int] | None = None
        best_hwnd: int | None = None
        for index, entry in enumerate(self._enumerate_windows(runtime)):
            exe = str(entry["exe"]).lower()
            stem = exe[:-4] if exe.endswith(".exe") else exe
            title = str(entry["title"]).lower()
            if exe and (stem == needle_stem or exe == needle):
                score = 100
            elif exe and needle in exe:
                score = 60
            elif needle in title:
                score = 40
            else:
                continue
            if not entry["owned"]:
                score += 5
            if title:
                score += 2
            key = (score, -index)
            if best_key is None or key > best_key:
                best_key = key
                best_hwnd = int(entry["hwnd"])
        return best_hwnd

    def window_title(self, hwnd: int) -> str:
        runtime = self._runtime
        if not hwnd or not runtime.user32.IsWindow(_hwnd_arg(hwnd)):
            return ""
        return self._get_text(runtime, hwnd)

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        runtime = self._runtime
        if not hwnd or not runtime.user32.IsWindow(_hwnd_arg(hwnd)):
            return None
        rect = _RECT()
        if not runtime.user32.GetWindowRect(_hwnd_arg(hwnd), ctypes.byref(rect)):
            return None
        return (
            int(rect.left),
            int(rect.top),
            int(rect.right - rect.left),
            int(rect.bottom - rect.top),
        )

    def is_window(self, hwnd: int) -> bool:
        if not hwnd:
            return False
        return bool(self._runtime.user32.IsWindow(_hwnd_arg(hwnd)))

    def place_window(
        self,
        hwnd: int,
        rect: tuple[int, int, int, int],
        *,
        no_activate: bool = True,
    ) -> bool:
        if not hwnd:
            return False
        runtime = self._runtime
        handle = _hwnd_arg(hwnd)
        if not runtime.user32.IsWindow(handle):
            return False
        try:
            x, y, width, height = (int(value) for value in rect)
        except (TypeError, ValueError):
            return False
        width = max(1, width)
        height = max(1, height)
        if no_activate:
            runtime.user32.ShowWindow(handle, SW_SHOWNOACTIVATE)
            flags = SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_SHOWWINDOW
        else:
            runtime.user32.ShowWindow(handle, SW_SHOWNORMAL)
            flags = SWP_NOZORDER | SWP_SHOWWINDOW
        ok = runtime.user32.SetWindowPos(handle, None, x, y, width, height, flags)
        return bool(ok)

    def _find_window_for_pid(self, runtime: _Win32Runtime, pid: int) -> int | None:
        if pid <= 0:
            return None
        allowed_pids = self._descendant_pids(runtime, pid)
        candidates: list[tuple[int, int]] = []  # (score, hwnd)

        def callback(hwnd, _lparam):
            if not hwnd:
                return 1
            key = int(hwnd)
            handle = _hwnd_arg(key)
            if not runtime.user32.IsWindowVisible(handle):
                return 1
            if runtime.user32.IsIconic(handle):
                return 1
            exstyle = runtime.get_window_long(handle, GWL_EXSTYLE)
            if exstyle & WS_EX_TOOLWINDOW:
                return 1
            if self._get_class_name(runtime, key) == PIP_CLASS_NAME:
                return 1
            if self._get_pid(runtime, key) not in allowed_pids:
                return 1
            owned = bool(runtime.user32.GetWindow(handle, GW_OWNER))
            title = self._get_text(runtime, key)
            score = (0 if owned else 4) + (2 if title else 0)
            candidates.append((score, key))
            return 1

        proc = runtime.ENUMWINDOWSPROC(callback)
        runtime.user32.EnumWindows(proc, 0)
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _descendant_pids(self, runtime: _Win32Runtime, root_pid: int) -> set[int]:
        """Return root_pid plus all live descendant process ids."""
        result = {int(root_pid)}
        invalids = {0, ctypes.c_size_t(-1).value}
        snapshot = runtime.kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snapshot or int(snapshot) in invalids:
            return result
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            pairs: list[tuple[int, int]] = []
            if runtime.kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                while True:
                    pairs.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID)))
                    if not runtime.kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                        break
        finally:
            runtime.kernel32.CloseHandle(snapshot)

        children: dict[int, list[int]] = {}
        for child_pid, parent_pid in pairs:
            children.setdefault(parent_pid, []).append(child_pid)
        stack = [int(root_pid)]
        while stack:
            parent_pid = stack.pop()
            for child_pid in children.get(parent_pid, ()):
                if child_pid not in result:
                    result.add(child_pid)
                    stack.append(child_pid)
        return result

    def launch_app(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        exe_text = str(exe or "").strip()
        if not exe_text:
            raise ValueError("exe is required")
        command = [exe_text, *(str(arg) for arg in (args or []))]
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = SW_SHOWNOACTIVATE
        process = subprocess.Popen(command, startupinfo=startupinfo)

        runtime = self._runtime
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        hwnd: int | None = None
        while True:
            hwnd = self._find_window_for_pid(runtime, process.pid)
            if hwnd is not None:
                break
            if time.monotonic() >= deadline:
                break
            if process.poll() is not None:
                descendants = self._descendant_pids(runtime, process.pid) - {int(process.pid)}
                if not descendants:
                    break
            time.sleep(0.05)

        if hwnd is None:
            return {"pid": int(process.pid), "hwnd": None, "title": "", "rect": None}
        return {
            "pid": int(process.pid),
            "hwnd": int(hwnd),
            "title": self.window_title(hwnd),
            "rect": self.window_rect(hwnd),
        }


_DEFAULT_BACKEND_LOCK = threading.Lock()
_DEFAULT_BACKEND: Any | None = None


def _get_default_backend() -> Any:
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        with _DEFAULT_BACKEND_LOCK:
            if _DEFAULT_BACKEND is None:
                if sys.platform == "win32":
                    _DEFAULT_BACKEND = _WindowsWorkspaceBackend()
                else:
                    _DEFAULT_BACKEND = _UnsupportedBackend()
    return _DEFAULT_BACKEND


def _work_rect_for_display(display: vdd.DisplayDeviceInfo) -> tuple[int, int, int, int]:
    if display.work_width > 0 and display.work_height > 0:
        return (
            int(display.work_left),
            int(display.work_top),
            int(display.work_width),
            int(display.work_height),
        )
    return (
        int(display.left),
        int(display.top),
        int(display.width),
        int(display.height),
    )


def _dedicated_primary_region(
    display: vdd.DisplayDeviceInfo, pip_width: int
) -> tuple[int, int, int, int]:
    """Inset region on the primary monitor that leaves a right-side PiP strip."""
    work_left, work_top, work_width, work_height = _work_rect_for_display(display)
    if work_width <= 0 or work_height <= 0:
        return (0, 0, 800, 600)
    margin = min(24, max(8, work_width // 40))
    requested_reserve = max(320, max(0, int(pip_width)) + 32)
    reserve = min(requested_reserve, max(320, work_width // 3))
    usable_width = work_width - reserve - 2 * margin
    usable_width = max(160, min(usable_width, max(1, work_width - 2 * margin)))
    usable_height = max(120, work_height - 2 * margin)
    usable_height = min(usable_height, max(1, work_height - 2 * margin))
    return (
        int(work_left + margin),
        int(work_top + margin),
        int(usable_width),
        int(usable_height),
    )


class VirtualWorkspaceManager:
    """Manage a VDD / PiP / RDP-child workspace with non-activating placement."""

    VALID_MODES = ("vdd", "pip", "rdp-child")

    def __init__(
        self,
        mode: str = "auto",
        *,
        backend: Any | None = None,
        preview: PipPreviewWindow | Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._backend = backend if backend is not None else _get_default_backend()
        self.pip = preview if preview is not None else PipPreviewWindow()
        self.mode: str = mode if mode in self.VALID_MODES else "pip"
        self.workspace_rect: tuple[int, int, int, int] | None = None
        self.attached_hwnds: list[int] = []
        self.active_hwnd: int | None = None
        self.display_id: int | None = None

    @property
    def is_created(self) -> bool:
        with self._lock:
            return self.workspace_rect is not None

    def __enter__(self) -> "VirtualWorkspaceManager":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _active_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "display_id": self.display_id,
                "workspace_rect": self.workspace_rect,
                "attached_hwnds": list(self.attached_hwnds),
                "active_hwnd": self.active_hwnd,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "source_hwnd": getattr(self.pip, "source_hwnd", None),
            }

    def find_window_by_target(self, target: str) -> int | None:
        return self._backend.find_window(target)

    def place_window_in_workspace(
        self,
        hwnd: int,
        rect: tuple[int, int, int, int],
        *,
        no_activate: bool = True,
    ) -> bool:
        if not hwnd:
            return False
        try:
            normalized = tuple(int(value) for value in rect)
        except (TypeError, ValueError):
            return False
        return bool(
            self._backend.place_window(
                int(hwnd), normalized, no_activate=no_activate
            )
        )

    def _backend_window_title(self, hwnd: int) -> str:
        title_fn = getattr(self._backend, "window_title", None)
        if callable(title_fn):
            try:
                return str(title_fn(int(hwnd)) or "")
            except Exception:
                return ""
        return ""

    def _backend_window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        rect_fn = getattr(self._backend, "window_rect", None)
        if callable(rect_fn):
            try:
                rect = rect_fn(int(hwnd))
                if rect is not None:
                    return tuple(int(value) for value in rect)
            except Exception:
                pass
        return None

    def _select_display_and_rect(
        self,
        displays: list[vdd.DisplayDeviceInfo],
        selected_mode: str,
        display_id: int | None,
        width: int,
        height: int,
    ) -> tuple[vdd.DisplayDeviceInfo | None, tuple[int, int, int, int] | None, str | None]:
        if not displays:
            return None, None, "no displays available"

        if selected_mode == "vdd":
            pool = [display for display in displays if display.is_virtual]
            if display_id is not None:
                pool = [display for display in pool if display.id == display_id]
            if not pool:
                return None, None, "no matching virtual display (VDD) available"
            display = sorted(
                pool, key=lambda item: (not item.primary, item.left, item.top, item.id)
            )[0]
            return display, _work_rect_for_display(display), None

        primary = next((item for item in displays if item.primary), displays[0])
        display: vdd.DisplayDeviceInfo | None = None
        if display_id is not None:
            matches = [item for item in displays if item.id == display_id]
            if not matches:
                return None, None, f"display {display_id} not found"
            display = matches[0]
        else:
            non_primary = [
                item
                for item in displays
                if not item.primary
                and item.work_width > 0
                and item.work_height > 0
            ]
            if selected_mode == "pip" and non_primary:
                display = sorted(
                    non_primary,
                    key=lambda item: (
                        -(item.work_width * item.work_height),
                        item.left,
                        item.top,
                        item.id,
                    ),
                )[0]
            else:
                display = primary

        if selected_mode == "pip" and display.primary:
            return display, _dedicated_primary_region(display, width), None
        return display, _work_rect_for_display(display), None

    def _create_workspace(
        self,
        requested_mode: str,
        display_id: int | None,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        requested = (requested_mode or "auto").strip().lower()
        if requested not in ("auto", *self.VALID_MODES):
            return {"ok": False, "error": f"unsupported workspace mode: {requested_mode}"}

        displays = list(vdd.detect_displays() or [])
        virtual_displays = [display for display in displays if display.is_virtual]
        if requested == "auto":
            if virtual_displays:
                selected_mode = "vdd"
            elif displays:
                selected_mode = "pip"
            else:
                return {"ok": False, "error": "no displays available"}
            rdp_status: vdd.RdpChildSessionStatus | None = None
        else:
            selected_mode = requested
            rdp_status = None

        if selected_mode == "rdp-child":
            rdp_status = vdd.detect_rdp_child_session_support()
            if not rdp_status.ready:
                return {
                    "ok": False,
                    "mode": "rdp-child",
                    "rdp_child_session": rdp_status.to_dict(),
                    "error": f"RDP child sessions are not ready: {rdp_status.note}",
                }
        elif selected_mode == "vdd" and not virtual_displays:
            return {
                "ok": False,
                "mode": "vdd",
                "error": "no virtual display (VDD) found; use pip mode or install a VDD",
            }

        display, rect, error = self._select_display_and_rect(
            displays, selected_mode, display_id, width, height
        )
        if error or display is None or rect is None:
            return {
                "ok": False,
                "mode": selected_mode,
                "error": error or "unable to select a workspace display",
            }

        try:
            self.pip.close()
        except Exception:
            pass
        with self._lock:
            self.mode = selected_mode
            self.display_id = int(display.id)
            self.workspace_rect = tuple(int(value) for value in rect)
            self.attached_hwnds = []
            self.active_hwnd = None
            active = self._active_state()

        result: dict[str, Any] = {
            "ok": True,
            "mode": selected_mode,
            "display_id": display.id,
            "workspace_rect": self.workspace_rect,
            "display": display.to_dict(),
            "active": active,
        }
        if rdp_status is not None:
            result["rdp_child_session"] = rdp_status.to_dict()
        return result

    def _ensure_workspace(
        self,
        mode: str,
        display_id: int | None,
        width: int,
        height: int,
    ) -> dict[str, Any] | None:
        with self._lock:
            if self.workspace_rect is not None:
                return None
        result = self._create_workspace(mode, display_id, width, height)
        return None if result.get("ok") else result

    def launch_app_in_workspace(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Launch an app without activation and move its first window into the workspace."""
        with self._lock:
            rect = self.workspace_rect
        if rect is None:
            created = self._create_workspace("auto", None, 640, 400)
            if not created.get("ok"):
                raise RuntimeError(created.get("error", "no workspace available"))
            with self._lock:
                rect = self.workspace_rect
        assert rect is not None

        result = dict(
            self._backend.launch_app(exe, list(args) if args else None, timeout_s=timeout_s)
        )
        hwnd = result.get("hwnd")
        if not hwnd:
            return {
                "pid": int(result.get("pid", 0) or 0),
                "hwnd": None,
                "title": str(result.get("title") or ""),
                "rect": None,
            }

        hwnd_int = int(hwnd)
        placed = self.place_window_in_workspace(hwnd_int, rect, no_activate=True)
        actual_rect = self._backend_window_rect(hwnd_int) if placed else None
        title = str(result.get("title") or "") or self._backend_window_title(hwnd_int)
        return {
            "pid": int(result.get("pid", 0) or 0),
            "hwnd": hwnd_int,
            "title": title,
            "rect": actual_rect or (tuple(rect) if placed else result.get("rect")),
        }

    def _resolve_pip_source(
        self, target: str | None, source_hwnd: int | None
    ) -> tuple[int | None, str | None]:
        if target:
            found = self.find_window_by_target(target)
            if not found:
                return None, f"no window matched target: {target}"
            return int(found), None
        if source_hwnd is not None:
            return int(source_hwnd), None
        with self._lock:
            active = self.active_hwnd
        if active is None:
            return None, "no target or active window for PiP preview"
        return int(active), None

    def _handle_pip_open(
        self,
        *,
        target: str | None = None,
        source_hwnd: int | None = None,
        width: int = 640,
        height: int = 400,
        resolved_title: str | None = None,
    ) -> dict[str, Any]:
        source, error = self._resolve_pip_source(target, source_hwnd)
        if error or source is None:
            return {
                "ok": False,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "source_hwnd": None,
                "source_size": None,
                "title": resolved_title,
                "error": error or "unable to resolve PiP source window",
            }

        is_window_fn = getattr(self._backend, "is_window", None)
        if callable(is_window_fn):
            try:
                if not is_window_fn(source):
                    return {
                        "ok": False,
                        "pip_open": bool(getattr(self.pip, "is_open", False)),
                        "pip_hwnd": getattr(self.pip, "hwnd", None),
                        "source_hwnd": source,
                        "source_size": None,
                        "title": resolved_title,
                        "error": f"source HWND {source} is not a valid window",
                    }
            except Exception:
                pass

        title = resolved_title or self._backend_window_title(source)
        if not title:
            title = target or f"Freefall PiP - HWND {source}"

        try:
            if bool(getattr(self.pip, "is_open", False)):
                retarget_fn = getattr(self.pip, "retarget", None)
                retargeted = False
                if callable(retarget_fn):
                    retargeted = retarget_fn(source, title) is not False
                if not retargeted:
                    self.pip.open(source, title, width=width, height=height)
            else:
                self.pip.open(source, title, width=width, height=height)
        except Exception as exc:
            return {
                "ok": False,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "source_hwnd": source,
                "source_size": None,
                "title": title,
                "error": str(exc),
            }

        source_size = None
        query_fn = getattr(self.pip, "query_source_size", None)
        if callable(query_fn):
            try:
                source_size = query_fn()
            except Exception:
                source_size = None
        actual_source = getattr(self.pip, "source_hwnd", None)
        return {
            "ok": bool(getattr(self.pip, "is_open", True)),
            "pip_open": bool(getattr(self.pip, "is_open", False)),
            "pip_hwnd": getattr(self.pip, "hwnd", None),
            "source_hwnd": int(actual_source) if actual_source is not None else source,
            "source_size": source_size,
            "title": title,
        }

    def handle_op(
        self,
        op: str,
        *,
        mode: str = "auto",
        target: str | None = None,
        exe: str | None = None,
        args: list[str] | None = None,
        display_id: int | None = None,
        width: int = 640,
        height: int = 400,
    ) -> dict[str, Any]:
        name = (op or "").strip().lower()
        if name == "status":
            active = self._active_state()
            status = vdd.workspace_status(active)
            status.update(
                {
                    "ok": True,
                    "mode": active["mode"],
                    "display_id": active["display_id"],
                    "workspace_rect": active["workspace_rect"],
                    "attached_hwnds": active["attached_hwnds"],
                    "active_hwnd": active["active_hwnd"],
                    "pip_open": active["pip_open"],
                    "pip_hwnd": active["pip_hwnd"],
                    "source_hwnd": active["source_hwnd"],
                }
            )
            return status

        if name == "create":
            return self._create_workspace(mode, display_id, width, height)

        if name == "close":
            self.close()
            return {
                "ok": True,
                "closed": True,
                "mode": self.mode,
                "workspace_rect": None,
                "attached_hwnds": [],
                "active_hwnd": None,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
            }

        if name == "launch":
            if not exe:
                return {"ok": False, "error": "exe is required for launch"}
            failure = self._ensure_workspace(mode, display_id, width, height)
            if failure is not None:
                return failure
            try:
                launched = self.launch_app_in_workspace(exe, args, timeout_s=5.0)
            except Exception as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "mode": self.mode,
                    "workspace_rect": self.workspace_rect,
                }
            hwnd = launched.get("hwnd")
            pip_result: dict[str, Any] | None = None
            if hwnd:
                hwnd_int = int(hwnd)
                with self._lock:
                    if hwnd_int not in self.attached_hwnds:
                        self.attached_hwnds.append(hwnd_int)
                    self.active_hwnd = hwnd_int
                if width > 0:
                    pip_result = self._handle_pip_open(
                        source_hwnd=hwnd_int,
                        width=width,
                        height=height,
                        resolved_title=launched.get("title") or None,
                    )
            with self._lock:
                result: dict[str, Any] = {
                    "ok": True,
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "workspace_rect": self.workspace_rect,
                    "pid": launched.get("pid", 0),
                    "hwnd": hwnd,
                    "title": launched.get("title", ""),
                    "rect": launched.get("rect"),
                    "active_hwnd": self.active_hwnd,
                    "attached_hwnds": list(self.attached_hwnds),
                    "pip_open": bool(pip_result and pip_result.get("pip_open")),
                    "pip_hwnd": (
                        pip_result.get("pip_hwnd")
                        if pip_result is not None
                        else getattr(self.pip, "hwnd", None)
                    ),
                    "source_hwnd": (
                        pip_result.get("source_hwnd")
                        if pip_result is not None
                        else getattr(self.pip, "source_hwnd", None)
                    ),
                }
            if pip_result is not None:
                result["source_size"] = pip_result.get("source_size")
                if not pip_result.get("ok"):
                    result["pip_error"] = pip_result.get("error")
            return result

        if name == "attach":
            if not target:
                return {"ok": False, "error": "target is required for attach"}
            failure = self._ensure_workspace(mode, display_id, width, height)
            if failure is not None:
                return failure
            try:
                hwnd = self.find_window_by_target(target)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            if hwnd is None:
                return {"ok": False, "error": f"no window matched target: {target}"}
            hwnd_int = int(hwnd)
            with self._lock:
                rect = self.workspace_rect
            if rect is None:
                return {"ok": False, "error": "workspace has no rectangle"}
            if not self.place_window_in_workspace(hwnd_int, rect, no_activate=True):
                return {
                    "ok": False,
                    "hwnd": hwnd_int,
                    "error": "unable to place target window in workspace",
                }
            title = self._backend_window_title(hwnd_int)
            actual_rect = self._backend_window_rect(hwnd_int) or rect
            with self._lock:
                if hwnd_int not in self.attached_hwnds:
                    self.attached_hwnds.append(hwnd_int)
                self.active_hwnd = hwnd_int
                attached = list(self.attached_hwnds)
                return {
                    "ok": True,
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "hwnd": hwnd_int,
                    "title": title,
                    "rect": actual_rect,
                    "workspace_rect": rect,
                    "active_hwnd": self.active_hwnd,
                    "attached_hwnds": attached,
                }

        if name == "pip_open":
            return self._handle_pip_open(
                target=target,
                source_hwnd=None,
                width=width,
                height=height,
            )

        if name == "pip_close":
            error: str | None = None
            try:
                self.pip.close()
            except Exception as exc:
                error = str(exc)
            result = {
                "ok": error is None,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
            }
            if error:
                result["error"] = error
            return result

        return {"ok": False, "error": f"unknown workspace op: {op}"}

    def close(self) -> None:
        """Close PiP and clear workspace geometry/targets; does not kill apps."""
        try:
            self.pip.close()
        except Exception:
            pass
        with self._lock:
            self.workspace_rect = None
            self.attached_hwnds = []
            self.active_hwnd = None
            self.display_id = None
