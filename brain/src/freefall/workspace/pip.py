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
import os
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .._win32 import ensure_dpi_aware
from . import vdd
from .rdp_child import RDP_DEFAULT_TITLE, RdpChildSessionWindow

# Window styles / messages / placement flags.
WS_CAPTION = 0x00C00000
WS_SYSMENU = 0x00080000
WS_THICKFRAME = 0x00040000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

WM_DESTROY = 0x0002
WM_SIZE = 0x0005
WM_PAINT = 0x000F
WM_CLOSE = 0x0010
WM_ERASEBKGND = 0x0014
WM_MOUSEMOVE = 0x0200
WM_LBUTTONUP = 0x0202
WM_MOUSELEAVE = 0x02A3
WM_APP = 0x8000
WM_APP_RETARGET = WM_APP + 1

SW_SHOWNORMAL = 1
SW_SHOWNOACTIVATE = 4
SW_RESTORE = 9
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_NOOWNERZORDER = 0x0200

GWL_EXSTYLE = -20
GW_OWNER = 4
SPI_GETWORKAREA = 0x0030
MONITOR_DEFAULTTONEAREST = 2
PIP_WINDOW_MARGIN = 24
IDC_ARROW = 32512
COLOR_WINDOW = 5

# Windows 11 DWM window attributes.
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_ROUND = 2
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_TEXT_COLOR = 36

# Freefall design tokens (Win32 COLORREF is 0x00BBGGRR).
PIP_COLOR_CANVAS = 0x001C1715       # #15171C deep canvas / letterbox backdrop
PIP_COLOR_FOOTER = 0x00261F1D       # #1D1F26 dark chrome footer surface
PIP_COLOR_HAIRLINE = 0x00382E2B     # #2B2E38 hairline / pill fill
PIP_COLOR_HOVER = 0x004A3C38        # #383C4A hover pill fill
PIP_COLOR_ACCENT = 0x004672FF       # #FF7246 Freefall canopy orange
PIP_COLOR_LIVE_DOT = 0x008BC938     # #38C98B landed green live dot
PIP_COLOR_TEXT_PRIMARY = 0x00F7F4F3  # #F3F4F7 primary text
PIP_COLOR_TEXT_SECONDARY = 0x00B5A9A4  # #A4A9B5 secondary text
PIP_COLOR_CLOSE_HOVER = 0x005A36E3  # #E3365A cutaway red close hover

# Bottom control strip layout.
PIP_FOOTER_HEIGHT = 38
PIP_LAYOUT_PAD = 6
PIP_BUTTON_GAP = 6
PIP_BUTTON_WIDTHS = (54, 46, 44)  # Unpark, Focus, Close
PIP_BUTTON_LABELS = {
    "unpark": "Unpark",
    "focus": "Focus",
    "close": "Close",
}

# GDI constants used by the custom footer painting.
GDI_NULL_PEN = 8
GDI_TRANSPARENT = 1
GDI_FW_NORMAL = 400
GDI_DEFAULT_CHARSET = 1
GDI_CLEARTYPE_QUALITY = 5
DT_CENTER = 0x00000001
DT_VCENTER = 0x00000004
DT_SINGLELINE = 0x00000020
DT_NOPREFIX = 0x00000800
DT_END_ELLIPSIS = 0x00008000
TME_LEAVE = 0x00000002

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


def format_pip_window_title(source_title: str | None) -> str:
    """Return the clean caption used for the PiP preview window."""
    title = " ".join(str(source_title or "").split())
    if not title:
        return "Freefall PiP"
    if title.startswith("Freefall PiP · "):
        return title
    return f"Freefall PiP · {title}"


def compute_aspect_fit_rect(
    client_w: int, client_h: int, src_w: int, src_h: int
) -> tuple[int, int, int, int]:
    """Fit a source aspect ratio centered inside a client rect (letterboxing)."""
    try:
        cw = int(client_w)
        ch = int(client_h)
    except (TypeError, ValueError):
        return (0, 0, 0, 0)
    if cw <= 0 or ch <= 0:
        return (0, 0, 0, 0)
    try:
        sw = int(src_w)
        sh = int(src_h)
    except (TypeError, ValueError):
        sw = sh = 0
    if sw <= 0 or sh <= 0:
        return (0, 0, cw, ch)
    scale = min(cw / sw, ch / sh)
    dest_w = max(1, min(cw, int(round(sw * scale))))
    dest_h = max(1, min(ch, int(round(sh * scale))))
    left = (cw - dest_w) // 2
    top = (ch - dest_h) // 2
    return (left, top, left + dest_w, top + dest_h)


def compute_pip_layout(
    client_w: int,
    client_h: int,
    src_w: int,
    src_h: int,
    *,
    footer_height: int = PIP_FOOTER_HEIGHT,
    pad: int = PIP_LAYOUT_PAD,
) -> dict[str, tuple[int, int, int, int]]:
    """Compute the PiP client layout: thumbnail above the control footer.

    Rectangles are ``(left, top, right, bottom)`` in client coordinates. The
    thumbnail is aspect-fit inside the area above the footer with ``pad``
    letterbox inset; footer buttons are anchored to the right edge and shrink
    proportionally for small windows.
    """
    try:
        cw = max(0, int(client_w))
        ch = max(0, int(client_h))
    except (TypeError, ValueError):
        cw = ch = 0
    try:
        footer_h = max(0, int(footer_height))
    except (TypeError, ValueError):
        footer_h = 0
    try:
        preferred_pad = max(0, int(pad))
    except (TypeError, ValueError):
        preferred_pad = 0

    actual_footer_h = min(footer_h, ch)
    footer_top = ch - actual_footer_h
    footer = (0, footer_top, cw, ch)

    def inset_for(total: int) -> int:
        if total <= 0 or preferred_pad <= 0:
            return 0
        if total <= 2 * preferred_pad + 1:
            return max(0, (total - 1) // 2)
        return preferred_pad

    area_left = inset_for(cw)
    area_top = inset_for(footer_top)
    area_w = max(0, cw - 2 * area_left)
    area_h = max(0, footer_top - 2 * area_top)
    fit_left, fit_top, fit_right, fit_bottom = compute_aspect_fit_rect(
        area_w, area_h, src_w, src_h
    )
    thumb = (
        area_left + fit_left,
        area_top + fit_top,
        area_left + fit_right,
        area_top + fit_bottom,
    )

    button_top = footer_top
    button_bottom = ch
    if actual_footer_h > 0:
        vertical_pad = min(6, actual_footer_h // 3)
        button_top = footer_top + vertical_pad
        button_bottom = ch - vertical_pad

    side_pad = min(6, cw // 8)
    available = max(0, cw - 2 * side_pad)
    gap = min(PIP_BUTTON_GAP, available // 12)
    space_for_buttons = max(0, available - 2 * gap)
    natural_total = sum(PIP_BUTTON_WIDTHS)
    if space_for_buttons >= natural_total:
        widths = list(PIP_BUTTON_WIDTHS)
    elif space_for_buttons > 0:
        widths = [
            max(0, (width * space_for_buttons) // natural_total)
            for width in PIP_BUTTON_WIDTHS
        ]
        remainder = space_for_buttons - sum(widths)
        for index in range(remainder):
            widths[index % len(widths)] += 1
    else:
        widths = [0, 0, 0]

    cursor = cw - side_pad
    btn_close = (cursor - widths[2], button_top, cursor, button_bottom)
    cursor = btn_close[0] - gap
    btn_focus = (cursor - widths[1], button_top, cursor, button_bottom)
    cursor = btn_focus[0] - gap
    btn_unpark = (cursor - widths[0], button_top, cursor, button_bottom)

    return {
        "thumb": thumb,
        "footer": footer,
        "btn_unpark": btn_unpark,
        "btn_focus": btn_focus,
        "btn_close": btn_close,
    }


def compute_pip_window_origin(
    work_rect: tuple[int, int, int, int],
    outer_w: int,
    outer_h: int,
    margin: int = PIP_WINDOW_MARGIN,
) -> tuple[int, int]:
    """Return the bottom-right PiP window origin within a monitor work rect.

    ``work_rect`` is ``(left, top, width, height)`` in virtual-screen
    coordinates. The origin is clamped to the work-area origin so tiny or
    negative-coordinate monitors still yield valid coordinates.
    """
    work_left, work_top, work_width, work_height = (int(value) for value in work_rect)
    outer_w = max(0, int(outer_w))
    outer_h = max(0, int(outer_h))
    margin = max(0, int(margin))
    x = max(work_left, work_left + work_width - outer_w - margin)
    y = max(work_top, work_top + work_height - outer_h - margin)
    return (x, y)


def compute_offscreen_origin(displays: list[vdd.DisplayDeviceInfo]) -> tuple[int, int]:
    """Compute an off-screen parking origin outside every physical display."""
    max_right = max((int(d.left) + int(d.width) for d in displays), default=1920)
    return (max(max_right + 200, 12000), 0)


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_int32),
        ("top", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("bottom", ctypes.c_int32),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_uint32),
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


class _PAINTSTRUCT(ctypes.Structure):
    _fields_ = [
        ("hdc", ctypes.c_void_p),
        ("fErase", ctypes.c_int32),
        ("rcPaint", _RECT),
        ("fRestore", ctypes.c_int32),
        ("fIncUpdate", ctypes.c_int32),
        ("rgbReserved", ctypes.c_byte * 32),
    ]


class _TRACKMOUSEEVENT(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("hwndTrack", ctypes.c_void_p),
        ("dwHoverTime", ctypes.c_uint32),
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
        self.gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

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
        g = self.gdi32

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
        u.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
        u.GetCursorPos.restype = ctypes.c_int
        u.MonitorFromPoint.argtypes = [_POINT, ctypes.c_uint32]
        u.MonitorFromPoint.restype = ctypes.c_void_p
        u.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFO)]
        u.GetMonitorInfoW.restype = ctypes.c_int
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
        u.BeginPaint.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PAINTSTRUCT)]
        u.BeginPaint.restype = ctypes.c_void_p
        u.EndPaint.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PAINTSTRUCT)]
        u.EndPaint.restype = ctypes.c_int
        u.InvalidateRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT), ctypes.c_int]
        u.InvalidateRect.restype = ctypes.c_int
        u.FillRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT), ctypes.c_void_p]
        u.FillRect.restype = ctypes.c_int
        u.DrawTextW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
            ctypes.POINTER(_RECT),
            ctypes.c_uint32,
        ]
        u.DrawTextW.restype = ctypes.c_int
        u.TrackMouseEvent.argtypes = [ctypes.POINTER(_TRACKMOUSEEVENT)]
        u.TrackMouseEvent.restype = ctypes.c_int
        u.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        u.SetForegroundWindow.restype = ctypes.c_int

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
        set_dwm_attribute = getattr(d, "DwmSetWindowAttribute", None)
        if set_dwm_attribute is not None:
            set_dwm_attribute.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            set_dwm_attribute.restype = ctypes.c_int32

        g.CreateSolidBrush.argtypes = [ctypes.c_uint32]
        g.CreateSolidBrush.restype = ctypes.c_void_p
        g.CreateFontW.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
        ]
        g.CreateFontW.restype = ctypes.c_void_p
        g.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.SelectObject.restype = ctypes.c_void_p
        g.DeleteObject.argtypes = [ctypes.c_void_p]
        g.DeleteObject.restype = ctypes.c_int
        g.GetStockObject.argtypes = [ctypes.c_int]
        g.GetStockObject.restype = ctypes.c_void_p
        g.RoundRect.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        g.RoundRect.restype = ctypes.c_int
        g.Ellipse.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        g.Ellipse.restype = ctypes.c_int
        g.SetBkMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        g.SetBkMode.restype = ctypes.c_int
        g.SetTextColor.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        g.SetTextColor.restype = ctypes.c_uint32
        g.GetTextExtentPoint32W.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
            ctypes.POINTER(_SIZE),
        ]
        g.GetTextExtentPoint32W.restype = ctypes.c_int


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


def _primary_work_area_rect(runtime: Any) -> tuple[int, int, int, int]:
    """Primary monitor work rect ``(left, top, width, height)``."""
    user32 = getattr(runtime, "user32", None)
    if user32 is not None:
        try:
            work = _RECT()
            if user32.SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                ctypes.cast(ctypes.byref(work), ctypes.c_void_p),
                0,
            ):
                width = int(work.right - work.left)
                height = int(work.bottom - work.top)
                if width > 0 and height > 0:
                    return (int(work.left), int(work.top), width, height)
        except Exception:
            pass
        try:
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
            if width > 0 and height > 0:
                return (0, 0, width, height)
        except Exception:
            pass
    return (0, 0, 1920, 1080)


def _pointer_value(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "value"):
        return int(value.value or 0)
    return int(value or 0)


def _active_cursor_work_area(runtime: Any) -> tuple[int, int, int, int]:
    """Work rect ``(left, top, width, height)`` of the monitor under the cursor.

    Uses ``GetCursorPos`` -> ``MonitorFromPoint`` -> ``GetMonitorInfoW`` and
    falls back to the primary monitor work area (``SPI_GETWORKAREA``) if any
    Win32 call fails.
    """
    try:
        user32 = runtime.user32
        point = _POINT()
        if not user32.GetCursorPos(ctypes.byref(point)):
            return _primary_work_area_rect(runtime)
        monitor = _pointer_value(
            user32.MonitorFromPoint(point, MONITOR_DEFAULTTONEAREST)
        )
        if not monitor:
            return _primary_work_area_rect(runtime)
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(ctypes.c_void_p(monitor), ctypes.byref(info)):
            return _primary_work_area_rect(runtime)
        width = int(info.rcWork.right - info.rcWork.left)
        height = int(info.rcWork.bottom - info.rcWork.top)
        if width <= 0 or height <= 0:
            return _primary_work_area_rect(runtime)
        return (int(info.rcWork.left), int(info.rcWork.top), width, height)
    except Exception:
        return _primary_work_area_rect(runtime)


def _apply_dwm_window_attributes(runtime: _Win32Runtime, hwnd: int) -> None:
    """Apply Windows 11 dark chrome and rounded-corner styling safely."""
    dwmapi = getattr(runtime, "dwmapi", None)
    setter = getattr(dwmapi, "DwmSetWindowAttribute", None) if dwmapi is not None else None
    if not callable(setter):
        return
    attributes: tuple[tuple[int, Any], ...] = (
        (DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.c_int(1)),
        (DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.c_int(DWMWCP_ROUND)),
        (DWMWA_BORDER_COLOR, ctypes.c_uint32(PIP_COLOR_ACCENT)),
        (DWMWA_CAPTION_COLOR, ctypes.c_uint32(PIP_COLOR_FOOTER)),
        (DWMWA_TEXT_COLOR, ctypes.c_uint32(PIP_COLOR_TEXT_PRIMARY)),
    )
    handle = _hwnd_arg(hwnd)
    for attribute, value in attributes:
        try:
            setter(
                handle,
                attribute,
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
        except Exception:
            # Older Windows builds reject unknown DWMWA values; styling is optional.
            continue


def _client_point_from_lparam(lparam: int) -> tuple[int, int]:
    x = int(lparam) & 0xFFFF
    y = (int(lparam) >> 16) & 0xFFFF
    if x >= 0x8000:
        x -= 0x10000
    if y >= 0x8000:
        y -= 0x10000
    return x, y


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = rect
    return left <= x < right and top <= y < bottom


def _hit_test_pip_button(
    layout: dict[str, tuple[int, int, int, int]], x: int, y: int
) -> str | None:
    for name in ("close", "focus", "unpark"):
        rect = layout.get(f"btn_{name}")
        if rect is not None and _point_in_rect(x, y, rect):
            return name
    return None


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
        self._badge = "PiP"
        self._hover_button: str | None = None
        self._mouse_tracking = False
        self._close_callback_invoked = False
        self._on_unpark: Callable[[], Any] | None = None
        self._on_focus: Callable[[], Any] | None = None
        self._on_close: Callable[[], Any] | None = None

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
    def title(self) -> str:
        with self._lock:
            return self._title

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def badge(self) -> str:
        with self._lock:
            return self._badge

    @badge.setter
    def badge(self, value: str) -> None:
        self.set_badge(value)

    def set_badge(self, value: str) -> None:
        text = str(value or "PiP")
        with self._lock:
            changed = text != self._badge
            self._badge = text
            hwnd = self._hwnd
        if changed and hwnd and sys.platform == "win32":
            self._invalidate_client(hwnd)

    @property
    def on_unpark(self) -> Callable[[], Any] | None:
        with self._lock:
            return self._on_unpark

    @on_unpark.setter
    def on_unpark(self, callback: Callable[[], Any] | None) -> None:
        with self._lock:
            self._on_unpark = callback

    @property
    def on_focus(self) -> Callable[[], Any] | None:
        with self._lock:
            return self._on_focus

    @on_focus.setter
    def on_focus(self, callback: Callable[[], Any] | None) -> None:
        with self._lock:
            self._on_focus = callback

    @property
    def on_close(self) -> Callable[[], Any] | None:
        with self._lock:
            return self._on_close

    @on_close.setter
    def on_close(self, callback: Callable[[], Any] | None) -> None:
        with self._lock:
            self._on_close = callback

    def open(
        self,
        source_hwnd: int,
        title: str,
        width: int = 640,
        height: int = 400,
        *,
        badge: str = "PiP",
        on_unpark: Callable[[], Any] | None = None,
        on_focus: Callable[[], Any] | None = None,
        on_close: Callable[[], Any] | None = None,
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
        try:
            runtime = _get_win32()
            title_text = self._window_caption(runtime, source, title_text)
        except Exception:
            title_text = format_pip_window_title("")

        with self._lock:
            self._badge = str(badge or "PiP")
            if on_unpark is not None:
                self._on_unpark = on_unpark
            if on_focus is not None:
                self._on_focus = on_focus
            if on_close is not None:
                self._on_close = on_close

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
            self._invalidate_client(existing)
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
            self._hover_button = None
            self._mouse_tracking = False
            self._close_callback_invoked = False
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

    def retarget(
        self,
        source_hwnd: int,
        title: str | None = None,
        *,
        badge: str | None = None,
    ) -> bool:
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
            if badge is not None:
                self._badge = str(badge or "PiP")
        try:
            runtime = _get_win32()
            new_title = self._window_caption(runtime, source, new_title)
        except Exception:
            new_title = format_pip_window_title("")
        result = self._retarget_and_wait(source, new_title)
        if result:
            with self._lock:
                hwnd = self._hwnd
            if hwnd:
                self._invalidate_client(hwnd)
        return result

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
        return self._query_thumbnail_source_size(runtime, thumb)

    def _query_thumbnail_source_size(
        self, runtime: _Win32Runtime, thumb: int
    ) -> tuple[int, int] | None:
        size = _SIZE()
        hr = runtime.dwmapi.DwmQueryThumbnailSourceSize(
            _hwnd_arg(thumb), ctypes.byref(size)
        )
        if hr != 0 or size.cx <= 0 or size.cy <= 0:
            return None
        return (int(size.cx), int(size.cy))

    def _read_source_title(self, runtime: _Win32Runtime, source: int) -> str:
        handle = _hwnd_arg(source)
        length = int(runtime.user32.GetWindowTextLengthW(handle) or 0)
        buffer = ctypes.create_unicode_buffer(max(length + 1, 512))
        runtime.user32.GetWindowTextW(handle, buffer, len(buffer))
        return buffer.value.strip()

    def _window_caption(
        self, runtime: _Win32Runtime, source: int, title_hint: str | None = None
    ) -> str:
        real_title = self._read_source_title(runtime, source)
        if real_title:
            return format_pip_window_title(real_title)
        return format_pip_window_title("")

    def close(self) -> None:
        """Close the preview and its DWM thumbnail; safe to call repeatedly."""
        with self._lock:
            thread = self._thread
            hwnd = self._hwnd
            self._close_requested = True
            already_closed = thread is None and hwnd is None and not self._open
        if already_closed:
            return
        # When called from the PiP UI thread (for example from a close control
        # callback), the window procedure destroys the window itself; posting
        # WM_CLOSE here would queue a duplicate close message.
        on_ui_thread = thread is not None and thread is threading.current_thread()
        if hwnd and sys.platform == "win32" and not on_ui_thread:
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
            exstyle = WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW

            frame = _RECT(0, 0, int(width), int(height))
            if not runtime.user32.AdjustWindowRectEx(
                ctypes.byref(frame), style, 0, exstyle
            ):
                raise OSError(ctypes.get_last_error(), "AdjustWindowRectEx failed")
            outer_w = max(1, int(frame.right - frame.left))
            outer_h = max(1, int(frame.bottom - frame.top))

            work_left, work_top, work_width, work_height = _active_cursor_work_area(
                runtime
            )
            work_width = max(1, int(work_width))
            work_height = max(1, int(work_height))
            outer_w = max(1, min(outer_w, work_width))
            outer_h = max(1, min(outer_h, work_height))
            x, y = compute_pip_window_origin(
                (work_left, work_top, work_width, work_height),
                outer_w,
                outer_h,
                PIP_WINDOW_MARGIN,
            )

            module = runtime.kernel32.GetModuleHandleW(None)
            caption = format_pip_window_title(title)
            hwnd = runtime.user32.CreateWindowExW(
                exstyle,
                PIP_CLASS_NAME,
                caption,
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
            _apply_dwm_window_attributes(runtime, hwnd_int)
            with _HWND_INSTANCES_LOCK:
                _HWND_INSTANCES[hwnd_int] = self
            with self._lock:
                if self._close_requested:
                    raise RuntimeError("PiP preview closed while opening")
                self._hwnd = hwnd_int
                self._source_hwnd = source
                self._title = caption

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
        if msg == WM_ERASEBKGND:
            return True, self._erase_background(hwnd, wparam)
        if msg == WM_PAINT:
            self._paint_window(hwnd)
            return True, 0
        if msg == WM_MOUSEMOVE:
            self._handle_mouse_move(hwnd, lparam)
            return True, 0
        if msg == WM_MOUSELEAVE:
            self._handle_mouse_leave(hwnd)
            return True, 0
        if msg == WM_LBUTTONUP:
            return True, self._handle_left_button_up(hwnd, lparam)
        if msg == WM_CLOSE:
            self._invoke_close_callback()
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
                self._hover_button = None
                self._mouse_tracking = False
            _get_win32().user32.PostQuitMessage(0)
            return True, 0
        if msg == WM_APP_RETARGET:
            self._handle_retarget_message(hwnd)
            return True, 0
        return False, 0

    def _client_size(self, hwnd: int) -> tuple[int, int]:
        try:
            runtime = _get_win32()
            client = _RECT()
            if runtime.user32.GetClientRect(_hwnd_arg(hwnd), ctypes.byref(client)):
                return (
                    max(0, int(client.right - client.left)),
                    max(0, int(client.bottom - client.top)),
                )
        except Exception:
            pass
        return (0, 0)

    def _invalidate_client(self, hwnd: int) -> None:
        try:
            _get_win32().user32.InvalidateRect(_hwnd_arg(hwnd), None, 0)
        except Exception:
            pass

    def _layout_for_client(self, hwnd: int) -> dict[str, tuple[int, int, int, int]]:
        cw, ch = self._client_size(hwnd)
        return compute_pip_layout(cw, ch, 0, 0)

    def _handle_mouse_move(self, hwnd: int, lparam: int) -> None:
        layout = self._layout_for_client(hwnd)
        x, y = _client_point_from_lparam(lparam)
        hover = _hit_test_pip_button(layout, x, y)
        with self._lock:
            changed = hover != self._hover_button
            self._hover_button = hover
            should_track = hover is not None and not self._mouse_tracking
        if should_track:
            try:
                runtime = _get_win32()
                track = _TRACKMOUSEEVENT()
                track.cbSize = ctypes.sizeof(_TRACKMOUSEEVENT)
                track.dwFlags = TME_LEAVE
                track.hwndTrack = _hwnd_arg(hwnd)
                track.dwHoverTime = 0
                if runtime.user32.TrackMouseEvent(ctypes.byref(track)):
                    with self._lock:
                        self._mouse_tracking = True
            except Exception:
                pass
        if changed:
            self._invalidate_client(hwnd)

    def _handle_mouse_leave(self, hwnd: int) -> None:
        with self._lock:
            had_hover = self._hover_button is not None
            self._hover_button = None
            self._mouse_tracking = False
        if had_hover:
            self._invalidate_client(hwnd)

    def _invoke_close_callback(self) -> None:
        with self._lock:
            if self._close_callback_invoked:
                return
            self._close_callback_invoked = True
            callback = self._on_close
        if callable(callback):
            try:
                callback()
            except Exception:
                pass

    def _invoke_button_callback(self, button: str) -> None:
        if button == "close":
            self._invoke_close_callback()
            return
        with self._lock:
            callback = self._on_unpark if button == "unpark" else self._on_focus
        if callable(callback):
            try:
                callback()
            except Exception:
                pass

    def _handle_left_button_up(self, hwnd: int, lparam: int) -> int:
        layout = self._layout_for_client(hwnd)
        x, y = _client_point_from_lparam(lparam)
        button = _hit_test_pip_button(layout, x, y)
        if button is None:
            return 0
        self._invoke_button_callback(button)
        if button == "close":
            try:
                _get_win32().user32.DestroyWindow(_hwnd_arg(hwnd))
            except Exception:
                pass
            return 1
        with self._lock:
            self._hover_button = None
            self._mouse_tracking = False
        self._invalidate_client(hwnd)
        return 1

    def _display_title(self) -> str:
        with self._lock:
            title = self._title
        prefix = "Freefall PiP \u00b7 "
        if title.startswith(prefix):
            title = title[len(prefix) :].strip()
        return title or "Freefall PiP"

    def _erase_background(self, hwnd: int, wparam: int) -> int:
        if sys.platform != "win32":
            return 0
        try:
            runtime = _get_win32()
            gdi = getattr(runtime, "gdi32", None)
            if gdi is None or not wparam:
                return 0
            hdc = ctypes.c_void_p(int(wparam))
            client = _RECT()
            if not runtime.user32.GetClientRect(_hwnd_arg(hwnd), ctypes.byref(client)):
                return 0
            brush = gdi.CreateSolidBrush(PIP_COLOR_CANVAS)
            if not brush:
                return 0
            try:
                runtime.user32.FillRect(hdc, ctypes.byref(client), brush)
            finally:
                gdi.DeleteObject(brush)
            return 1
        except Exception:
            return 0

    def _paint_window(self, hwnd: int) -> None:
        if sys.platform != "win32":
            return
        try:
            runtime = _get_win32()
        except Exception:
            return
        gdi = getattr(runtime, "gdi32", None)
        if gdi is None:
            return
        u = runtime.user32
        paint = _PAINTSTRUCT()
        hdc = u.BeginPaint(_hwnd_arg(hwnd), ctypes.byref(paint))
        if not hdc:
            return
        created: list[Any] = []
        old_font: Any = None
        try:
            client = _RECT()
            if not u.GetClientRect(_hwnd_arg(hwnd), ctypes.byref(client)):
                return
            cw = max(0, int(client.right - client.left))
            ch = max(0, int(client.bottom - client.top))
            if cw <= 0 or ch <= 0:
                return
            layout = compute_pip_layout(cw, ch, 0, 0)
            footer = layout["footer"]
            footer_top = footer[1]
            footer_bottom = footer[3]
            footer_h = max(0, footer_bottom - footer_top)

            def make_brush(color: int) -> Any:
                handle = gdi.CreateSolidBrush(color)
                created.append(handle)
                return handle

            canvas_brush = make_brush(PIP_COLOR_CANVAS)
            footer_brush = make_brush(PIP_COLOR_FOOTER)
            hairline_brush = make_brush(PIP_COLOR_HAIRLINE)
            hover_brush = make_brush(PIP_COLOR_HOVER)
            close_brush = make_brush(PIP_COLOR_CLOSE_HOVER)
            dot_brush = make_brush(PIP_COLOR_LIVE_DOT)
            null_pen = gdi.GetStockObject(GDI_NULL_PEN)

            u.FillRect(hdc, ctypes.byref(_RECT(0, 0, cw, ch)), canvas_brush)
            if footer[2] > footer[0] and footer[3] > footer[1]:
                u.FillRect(hdc, ctypes.byref(_RECT(*footer)), footer_brush)
            if cw > 0 and footer_top < ch:
                u.FillRect(
                    hdc,
                    ctypes.byref(_RECT(0, footer_top, cw, footer_top + 1)),
                    hairline_brush,
                )

            if footer_h <= 0:
                return

            ui_font = gdi.CreateFontW(
                -12,
                0,
                0,
                0,
                GDI_FW_NORMAL,
                0,
                0,
                0,
                GDI_DEFAULT_CHARSET,
                0,
                0,
                GDI_CLEARTYPE_QUALITY,
                0,
                "Segoe UI",
            )
            if ui_font:
                created.append(ui_font)
                old_font = gdi.SelectObject(hdc, ui_font)
            gdi.SetBkMode(hdc, GDI_TRANSPARENT)

            def draw_round_rect(rect: tuple[int, int, int, int], fill: Any, ellipse: int) -> None:
                left, top, right, bottom = rect
                if right <= left or bottom <= top:
                    return
                if right - left <= 2 or bottom - top <= 2:
                    u.FillRect(hdc, ctypes.byref(_RECT(left, top, right, bottom)), fill)
                    return
                old_brush = gdi.SelectObject(hdc, fill)
                old_pen = gdi.SelectObject(hdc, null_pen)
                try:
                    gdi.RoundRect(hdc, left, top, right, bottom, ellipse, ellipse)
                finally:
                    gdi.SelectObject(hdc, old_pen)
                    gdi.SelectObject(hdc, old_brush)

            def measure_text(text: str) -> int:
                if not text:
                    return 0
                size = _SIZE()
                if gdi.GetTextExtentPoint32W(hdc, text, len(text), ctypes.byref(size)):
                    return max(0, int(size.cx))
                return len(text) * 7

            def draw_text(
                rect: tuple[int, int, int, int], text: str, color: int, flags: int
            ) -> None:
                left, top, right, bottom = rect
                if right <= left or bottom <= top or not text:
                    return
                text_rect = _RECT(left, top, right, bottom)
                gdi.SetTextColor(hdc, color)
                u.DrawTextW(hdc, text, len(text), ctypes.byref(text_rect), flags)

            with self._lock:
                badge = self._badge or "PiP"
                hover = self._hover_button
            title_text = self._display_title()

            content_left = footer[0]
            content_limit = max(content_left, layout["btn_unpark"][0] - 6)
            cursor_x = content_left

            dot_size = min(8, max(2, footer_h - 8)) if footer_h >= 12 else 0
            if dot_size:
                dot_left = content_left + min(
                    10, max(0, (content_limit - content_left - dot_size) // 2)
                )
                dot_top = footer_top + (footer_h - dot_size) // 2
                dot_rect = (dot_left, dot_top, dot_left + dot_size, dot_top + dot_size)
                if dot_rect[2] <= content_limit and dot_rect[2] > dot_rect[0]:
                    old_brush = gdi.SelectObject(hdc, dot_brush)
                    old_pen = gdi.SelectObject(hdc, null_pen)
                    try:
                        gdi.Ellipse(
                            hdc, dot_rect[0], dot_rect[1], dot_rect[2], dot_rect[3]
                        )
                    finally:
                        gdi.SelectObject(hdc, old_pen)
                        gdi.SelectObject(hdc, old_brush)
                    cursor_x = dot_rect[2] + 6

            pill_h = min(22, max(0, footer_h - 12))
            if pill_h >= 12 and content_limit - cursor_x >= 28:
                text_width = measure_text(badge)
                pill_w = max(20, min(text_width + 14, content_limit - cursor_x))
                if pill_w >= 20:
                    pill_left = cursor_x
                    pill_right = pill_left + pill_w
                    pill_top = footer_top + (footer_h - pill_h) // 2
                    pill_rect = (pill_left, pill_top, pill_right, pill_top + pill_h)
                    draw_round_rect(pill_rect, hairline_brush, min(12, pill_h))
                    draw_text(
                        pill_rect,
                        badge,
                        PIP_COLOR_TEXT_SECONDARY,
                        DT_CENTER
                        | DT_VCENTER
                        | DT_SINGLELINE
                        | DT_END_ELLIPSIS
                        | DT_NOPREFIX,
                    )
                    cursor_x = pill_right + 8

            if content_limit - cursor_x >= 16:
                title_rect = (cursor_x, footer_top + 4, content_limit, footer_bottom - 4)
                draw_text(
                    title_rect,
                    title_text,
                    PIP_COLOR_TEXT_PRIMARY,
                    DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
                )

            for name in ("unpark", "focus", "close"):
                rect = layout[f"btn_{name}"]
                if rect[2] <= rect[0] or rect[3] <= rect[1]:
                    continue
                if hover == name:
                    fill = close_brush if name == "close" else hover_brush
                else:
                    fill = hairline_brush
                ellipse = max(2, min(12, min(rect[2] - rect[0], rect[3] - rect[1])))
                draw_round_rect(rect, fill, ellipse)
                draw_text(
                    rect,
                    PIP_BUTTON_LABELS[name],
                    PIP_COLOR_TEXT_PRIMARY,
                    DT_CENTER
                    | DT_VCENTER
                    | DT_SINGLELINE
                    | DT_END_ELLIPSIS
                    | DT_NOPREFIX,
                )
        except Exception:
            pass
        finally:
            if old_font:
                try:
                    gdi.SelectObject(hdc, old_font)
                except Exception:
                    pass
            for handle in reversed(created):
                try:
                    gdi.DeleteObject(handle)
                except Exception:
                    pass
            try:
                u.EndPaint(_hwnd_arg(hwnd), ctypes.byref(paint))
            except Exception:
                pass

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
            if not self._update_thumbnail_dest(hwnd, thumb, full=True):
                with self._lock:
                    message = self._last_error
                raise RuntimeError(message or "unable to size DWM thumbnail")
        except Exception:
            runtime.dwmapi.DwmUnregisterThumbnail(_hwnd_arg(thumb))
            raise

        caption = format_pip_window_title(title)
        with self._lock:
            old_thumb = self._thumbnail
            self._thumbnail = thumb
            self._source_hwnd = int(source)
            self._title = caption
        if old_thumb and old_thumb != thumb:
            runtime.dwmapi.DwmUnregisterThumbnail(_hwnd_arg(old_thumb))
        runtime.user32.SetWindowTextW(_hwnd_arg(hwnd), caption)

    def _build_thumbnail_properties(
        self,
        runtime: _Win32Runtime,
        hwnd: int,
        *,
        full: bool,
        thumb: int | None = None,
    ) -> _DWM_THUMBNAIL_PROPERTIES:
        client = _RECT()
        if runtime.user32.GetClientRect(_hwnd_arg(hwnd), ctypes.byref(client)):
            width = max(0, int(client.right - client.left))
            height = max(0, int(client.bottom - client.top))
        else:
            width = 0
            height = 0
        source_thumb = thumb
        if source_thumb is None:
            with self._lock:
                source_thumb = self._thumbnail
        source_size = (
            self._query_thumbnail_source_size(runtime, int(source_thumb))
            if source_thumb
            else None
        )
        src_w = source_size[0] if source_size is not None else 0
        src_h = source_size[1] if source_size is not None else 0
        layout = compute_pip_layout(width, height, src_w, src_h)
        left, top, right, bottom = layout["thumb"]
        props = _DWM_THUMBNAIL_PROPERTIES()
        props.dwFlags = DWM_TNP_RECTDESTINATION | DWM_TNP_VISIBLE
        props.rcDestination.left = left
        props.rcDestination.top = top
        props.rcDestination.right = right
        props.rcDestination.bottom = bottom
        props.fVisible = 1
        if full:
            props.dwFlags |= DWM_TNP_OPACITY | DWM_TNP_SOURCECLIENTAREAONLY
            props.opacity = 255
            props.fSourceClientAreaOnly = 0
        return props

    def _update_thumbnail_dest(
        self, hwnd: int, thumb: int | None = None, *, full: bool = False
    ) -> bool:
        runtime = _get_win32()
        active_thumb = int(thumb) if thumb is not None else None
        if active_thumb is None:
            with self._lock:
                active_thumb = self._thumbnail
        if not active_thumb:
            return False
        props = self._build_thumbnail_properties(
            runtime, hwnd, full=full, thumb=active_thumb
        )
        if (
            props.rcDestination.right <= props.rcDestination.left
            or props.rcDestination.bottom <= props.rcDestination.top
        ):
            return False
        hr = runtime.dwmapi.DwmUpdateThumbnailProperties(
            _hwnd_arg(active_thumb), ctypes.byref(props)
        )
        if hr != 0:
            with self._lock:
                self._last_error = (
                    f"DwmUpdateThumbnailProperties failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})"
                )
            return False
        return True

    def _refresh_thumbnail_destination(self, hwnd: int) -> None:
        self._update_thumbnail_dest(hwnd)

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

    def focus_window(self, hwnd: int) -> bool:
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


def force_foreground_window(hwnd: int) -> bool:
    """Reliably bring a Windows HWND to the foreground and verify activation.

    Handles Windows' foreground-lock restriction (background process calling
    SetForegroundWindow) using AttachThreadInput + z-order raise + brief Alt
    pulse fallback, and only returns True when GetForegroundWindow() actually
    matches the target window (or one of its owned child windows).
    """
    if sys.platform != "win32" or not hwnd:
        return False
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    target = ctypes.c_void_p(int(hwnd))
    if not user32.IsWindow(target):
        return False

    GA_ROOT = 2
    HWND_TOPMOST = ctypes.c_void_p(-1)
    HWND_NOTOPMOST = ctypes.c_void_p(-2)
    SWP_NOMOVE = 0x0002
    SWP_NOSIZE = 0x0001
    SWP_SHOWWINDOW = 0x0040
    ASFW_ANY = 0xFFFFFFFF

    def _is_fg() -> bool:
        fg = user32.GetForegroundWindow()
        if not fg:
            return False
        if int(fg) == int(hwnd):
            return True
        root = user32.GetAncestor(ctypes.c_void_p(int(fg)), GA_ROOT)
        return bool(root) and int(root) == int(hwnd)

    if user32.IsIconic(target):
        user32.ShowWindow(target, SW_RESTORE)
    user32.AllowSetForegroundWindow(ASFW_ANY)
    user32.BringWindowToTop(target)
    user32.SetForegroundWindow(target)
    if _is_fg():
        return True

    fg = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(ctypes.c_void_p(int(fg)), None) if fg else 0
    tgt_tid = user32.GetWindowThreadProcessId(target, None)
    attached_fg = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
    attached_tgt = bool(
        tgt_tid and tgt_tid != cur_tid and tgt_tid != fg_tid and user32.AttachThreadInput(cur_tid, tgt_tid, True)
    )
    try:
        user32.SetWindowPos(target, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        user32.SetWindowPos(target, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        user32.BringWindowToTop(target)
        user32.SetForegroundWindow(target)
    finally:
        if attached_tgt:
            user32.AttachThreadInput(cur_tid, tgt_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)

    if _is_fg():
        return True

    # Last resort when UIPI blocks AttachThreadInput: brief extended Alt key press/release
    # satisfies Windows' foreground lock check, then immediately activate target.
    VK_MENU = 0x12
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
    user32.BringWindowToTop(target)
    user32.SetForegroundWindow(target)
    return _is_fg()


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

    def focus_window(self, hwnd: int) -> bool:
        """Restore and reliably foreground a window without changing its workspace rect."""
        if not hwnd:
            return False
        try:
            return force_foreground_window(int(hwnd))
        except Exception:
            return False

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

    def _snapshot_visible_hwnds(self, runtime: _Win32Runtime) -> set[int]:
        found: set[int] = set()

        def callback(hwnd, _lparam):
            if not hwnd:
                return 1
            key = int(hwnd)
            handle = _hwnd_arg(key)
            if not runtime.user32.IsWindowVisible(handle):
                return 1
            found.add(key)
            return 1

        proc = runtime.ENUMWINDOWSPROC(callback)
        runtime.user32.EnumWindows(proc, 0)
        return found

    def _launch_match_hints(self, exe_text: str) -> tuple[str, ...]:
        name = exe_text.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        if name.endswith(".exe"):
            name = name[:-4]
        hints: list[str] = [name] if name else []
        if name.startswith("ms") and len(name) > 2:
            hints.append(name[2:])
        if name.endswith("app") and len(name) > 3:
            hints.append(name[:-3])
        return tuple(dict.fromkeys(hint for hint in hints if hint))

    def _find_launched_window(
        self,
        runtime: _Win32Runtime,
        pid: int,
        exe_text: str,
        before_hwnds: set[int],
    ) -> int | None:
        if pid > 0:
            try:
                allowed_pids = self._descendant_pids(runtime, pid)
            except Exception:
                allowed_pids = {int(pid)}
        else:
            allowed_pids = set()
        hints = self._launch_match_hints(exe_text)
        exe_name = exe_text.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        exe_stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
        best_key: tuple[int, int] | None = None
        best_hwnd: int | None = None
        for index, entry in enumerate(self._enumerate_windows(runtime)):
            hwnd = int(entry["hwnd"])
            if hwnd in before_hwnds:
                continue
            score: int | None = None
            if int(entry["pid"]) in allowed_pids:
                score = 100
            else:
                window_exe = str(entry["exe"]).lower()
                window_stem = (
                    window_exe[:-4] if window_exe.endswith(".exe") else window_exe
                )
                title = str(entry["title"]).lower()
                if exe_stem and window_stem and window_stem == exe_stem:
                    score = 90
                elif window_stem and any(
                    hint in window_stem or window_stem in hint for hint in hints
                ):
                    score = 75
                elif any(hint in title for hint in hints):
                    score = 60
            if score is None:
                continue
            if not entry["owned"]:
                score += 4
            if entry["title"]:
                score += 2
            key = (score, -index)
            if best_key is None or key > best_key:
                best_key = key
                best_hwnd = hwnd
        return best_hwnd

    def launch_app(
        self,
        exe: str,
        args: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
        initial_rect: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        exe_text = str(exe or "").strip()
        if not exe_text:
            raise ValueError("exe is required")
        arg_list = [str(arg) for arg in (args or [])]
        exe_leaf = os.path.basename(exe_text).lower()
        if initial_rect is not None and exe_leaf in {
            "chrome",
            "chrome.exe",
            "msedge",
            "msedge.exe",
            "chromium",
            "chromium.exe",
            "brave",
            "brave.exe",
        }:
            ix, iy, iw, ih = (int(initial_rect[0]), int(initial_rect[1]), int(initial_rect[2]), int(initial_rect[3]))
            if not any(a.startswith("--window-position=") for a in arg_list):
                arg_list.append(f"--window-position={ix},{iy}")
            if iw > 0 and ih > 0 and not any(a.startswith("--window-size=") for a in arg_list):
                arg_list.append(f"--window-size={iw},{ih}")
        command = [exe_text, *arg_list]
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = SW_SHOWNOACTIVATE
        runtime = self._runtime
        before_hwnds = self._snapshot_visible_hwnds(runtime)
        process = subprocess.Popen(command, startupinfo=startupinfo)

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        hwnd: int | None = None
        while True:
            hwnd = self._find_launched_window(
                runtime, int(process.pid), exe_text, before_hwnds
            )
            if hwnd is not None:
                if initial_rect is not None:
                    try:
                        self.place_window(
                            int(hwnd),
                            (
                                int(initial_rect[0]),
                                int(initial_rect[1]),
                                max(1, int(initial_rect[2])),
                                max(1, int(initial_rect[3])),
                            ),
                            no_activate=True,
                        )
                    except Exception:
                        pass
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)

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


def _rect_visible_on_displays(
    rect: tuple[int, int, int, int], displays: list[vdd.DisplayDeviceInfo]
) -> bool:
    if not displays:
        return True
    x, y, width, height = (int(value) for value in rect)
    right = x + max(1, width)
    bottom = y + max(1, height)
    for display in displays:
        display_right = int(display.left) + max(0, int(display.width))
        display_bottom = int(display.top) + max(0, int(display.height))
        if (
            x < display_right
            and right > int(display.left)
            and y < display_bottom
            and bottom > int(display.top)
        ):
            return True
    return False


def _restore_rect_on_displays(
    saved: tuple[int, int, int, int] | None,
    displays: list[vdd.DisplayDeviceInfo],
) -> tuple[int, int, int, int]:
    width = int(saved[2]) if saved and int(saved[2]) > 0 else 640
    height = int(saved[3]) if saved and int(saved[3]) > 0 else 400
    if saved is not None and _rect_visible_on_displays(saved, displays):
        return (int(saved[0]), int(saved[1]), width, height)
    primary = next((item for item in displays if item.primary), displays[0] if displays else None)
    if primary is not None:
        left = int(primary.left)
        top = int(primary.top)
        monitor_width = int(primary.width) if primary.width > 0 else int(primary.work_width)
        monitor_height = int(primary.height) if primary.height > 0 else int(primary.work_height)
    else:
        left, top, monitor_width, monitor_height = 0, 0, 1920, 1080
    x = left + max(0, (max(1, monitor_width) - width) // 2)
    y = top + max(0, (max(1, monitor_height) - height) // 2)
    return (x, y, width, height)


class VirtualWorkspaceManager:
    """Manage a VDD / PiP / RDP-child workspace with non-activating placement."""

    VALID_MODES = ("vdd", "pip", "rdp-child")

    def __init__(
        self,
        mode: str = "auto",
        *,
        backend: Any | None = None,
        preview: PipPreviewWindow | Any | None = None,
        rdp_child: RdpChildSessionWindow | Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._backend = backend if backend is not None else _get_default_backend()
        self.pip = preview if preview is not None else PipPreviewWindow()
        self.rdp_child = (
            rdp_child if rdp_child is not None else RdpChildSessionWindow()
        )
        self.mode: str = mode if mode in self.VALID_MODES else "pip"
        self.workspace_rect: tuple[int, int, int, int] | None = None
        self.attached_hwnds: list[int] = []
        self.active_hwnd: int | None = None
        self.display_id: int | None = None
        self._saved_rects: dict[int, tuple[int, int, int, int]] = {}
        self._parked_hwnds: set[int] = set()
        self._wire_preview_controls()

    @property
    def is_created(self) -> bool:
        with self._lock:
            return self.workspace_rect is not None

    def __enter__(self) -> "VirtualWorkspaceManager":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _wire_preview_controls(self) -> None:
        try:
            self.pip.on_unpark = self._handle_pip_unpark
            self.pip.on_focus = self._handle_pip_focus
            self.pip.on_close = self._handle_pip_close
        except Exception:
            pass

    def _pip_source_hwnd(self) -> int | None:
        source = getattr(self.pip, "source_hwnd", None)
        if source is not None:
            try:
                return int(source)
            except (TypeError, ValueError):
                pass
        with self._lock:
            if self.active_hwnd is not None:
                return int(self.active_hwnd)
        return None

    def _pip_mode_badge(self, source_hwnd: int | None = None) -> str:
        with self._lock:
            mode = self.mode
        if mode == "vdd":
            return "PiP \u00b7 VDD"
        hwnd = source_hwnd
        if hwnd is None:
            hwnd = self._pip_source_hwnd()
        if mode == "pip" and hwnd is not None and self._is_hwnd_parked(int(hwnd)):
            return "PiP \u00b7 Offscreen"
        return "PiP \u00b7 Visible"

    def _apply_preview_badge(self, badge: str) -> None:
        setter = getattr(self.pip, "set_badge", None)
        if callable(setter):
            try:
                setter(badge)
                return
            except Exception:
                pass
        try:
            setattr(self.pip, "badge", badge)
        except Exception:
            pass

    def _preview_open(
        self, source: int, title: str, width: int, height: int, badge: str
    ) -> Any:
        if isinstance(self.pip, PipPreviewWindow):
            return self.pip.open(
                source,
                title,
                width=width,
                height=height,
                badge=badge,
                on_unpark=self._handle_pip_unpark,
                on_focus=self._handle_pip_focus,
                on_close=self._handle_pip_close,
            )
        return self.pip.open(source, title, width=width, height=height)

    def _preview_retarget(self, source: int, title: str, badge: str) -> bool:
        retarget_fn = getattr(self.pip, "retarget", None)
        if not callable(retarget_fn):
            return False
        if isinstance(self.pip, PipPreviewWindow):
            return retarget_fn(source, title, badge=badge) is not False
        return retarget_fn(source, title) is not False

    def focus_window(self, hwnd: int) -> bool:
        """Unpark, restore, and foreground a window on request from the PiP bar."""
        if not hwnd:
            return False
        hwnd_int = int(hwnd)
        if self._is_hwnd_parked(hwnd_int):
            self.unpark_window(hwnd_int)
        focus_fn = getattr(self._backend, "focus_window", None)
        if callable(focus_fn):
            try:
                return bool(focus_fn(hwnd_int))
            except Exception:
                return False
        return False

    def _handle_pip_unpark(self) -> None:
        hwnd = self._pip_source_hwnd()
        if hwnd is not None:
            self.unpark_window(hwnd)
        self._apply_preview_badge(self._pip_mode_badge(hwnd))

    def _handle_pip_focus(self) -> None:
        hwnd = self._pip_source_hwnd()
        if hwnd is not None:
            self.focus_window(hwnd)
        self._apply_preview_badge(self._pip_mode_badge(hwnd))

    def _handle_pip_close(self) -> None:
        try:
            self.unpark_all()
        except Exception:
            pass
        self._reset_workspace_state()
        self._close_rdp_child()
        close_fn = getattr(self.pip, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def _active_state(self) -> dict[str, Any]:
        with self._lock:
            source_hwnd = getattr(self.pip, "source_hwnd", None)
            active_hwnd = self.active_hwnd
            return {
                "mode": self.mode,
                "display_id": self.display_id,
                "workspace_rect": self.workspace_rect,
                "attached_hwnds": list(self.attached_hwnds),
                "active_hwnd": active_hwnd,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "rdp_open": bool(getattr(self.rdp_child, "is_open", False)),
                "rdp_hwnd": getattr(self.rdp_child, "hwnd", None),
                "rdp_child_session_id": getattr(
                    self.rdp_child, "child_session_id", None
                ),
                "source_hwnd": source_hwnd,
                "parked_offscreen": bool(
                    (active_hwnd is not None and int(active_hwnd) in self._parked_hwnds)
                    or (source_hwnd is not None and int(source_hwnd) in self._parked_hwnds)
                    or bool(self._parked_hwnds)
                ),
            }

    def _rdp_child_state(self) -> dict[str, Any]:
        return {
            "rdp_open": bool(getattr(self.rdp_child, "is_open", False)),
            "rdp_hwnd": getattr(self.rdp_child, "hwnd", None),
            "rdp_child_session_id": getattr(
                self.rdp_child, "child_session_id", None
            ),
        }

    def _open_rdp_child(self, width: int, height: int, title: str) -> None:
        opened = self.rdp_child.open(int(width), int(height), title)
        if opened is False:
            raise RuntimeError("RdpChildSessionWindow.open returned False")

    def _close_rdp_child(self) -> str | None:
        close_fn = getattr(self.rdp_child, "close", None)
        if not callable(close_fn):
            return None
        try:
            close_fn()
            return None
        except Exception as exc:
            return str(exc)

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

    def _is_hwnd_parked(self, hwnd: int | None) -> bool:
        if hwnd is None:
            return False
        with self._lock:
            return int(hwnd) in self._parked_hwnds

    def _clear_parked_state(self, hwnd: int) -> None:
        key = int(hwnd)
        with self._lock:
            self._parked_hwnds.discard(key)
            self._saved_rects.pop(key, None)

    def _should_park_offscreen(self, offscreen: bool) -> bool:
        return bool(offscreen) and self.mode == "pip"

    def park_window_offscreen(
        self,
        hwnd: int,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[int, int, int, int]:
        """Move a window outside all physical displays while keeping DWM live."""
        if not hwnd:
            return (0, 0, 0, 0)
        hwnd_int = int(hwnd)
        displays = list(vdd.detect_displays() or [])
        origin_x, origin_y = compute_offscreen_origin(displays)
        with self._lock:
            already_parked = hwnd_int in self._parked_hwnds
            saved = self._saved_rects.get(hwnd_int)
        current_rect = self._backend_window_rect(hwnd_int)
        if saved is None and current_rect is not None:
            with self._lock:
                self._saved_rects[hwnd_int] = (int(current_rect[0]), int(current_rect[1]), int(current_rect[2]), int(current_rect[3]))
                saved = self._saved_rects[hwnd_int]
        if (
            already_parked
            and (width is None or int(width) <= 0)
            and (height is None or int(height) <= 0)
            and current_rect is not None
            and int(current_rect[0]) == origin_x
            and int(current_rect[1]) == origin_y
        ):
            return tuple(int(value) for value in current_rect)  # type: ignore[return-value]
        base = saved or current_rect
        requested_w = int(width) if width is not None else 0
        requested_h = int(height) if height is not None else 0
        park_w = requested_w if requested_w > 0 else (int(base[2]) if base else 640)
        park_h = requested_h if requested_h > 0 else (int(base[3]) if base else 400)
        target_rect = (origin_x, origin_y, max(1, park_w), max(1, park_h))
        moved = self.place_window_in_workspace(hwnd_int, target_rect, no_activate=True)
        if not moved:
            return base if base is not None else target_rect
        with self._lock:
            self._parked_hwnds.add(hwnd_int)
        actual = self._backend_window_rect(hwnd_int)
        return actual if actual is not None else target_rect

    def unpark_window(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """Restore one parked window to its saved (or primary-center) rect."""
        if not hwnd:
            return None
        hwnd_int = int(hwnd)
        with self._lock:
            if hwnd_int not in self._parked_hwnds:
                return None
            saved = self._saved_rects.get(hwnd_int)
        displays = list(vdd.detect_displays() or [])
        restore_rect = _restore_rect_on_displays(saved, displays)
        moved = self.place_window_in_workspace(hwnd_int, restore_rect, no_activate=True)
        with self._lock:
            self._parked_hwnds.discard(hwnd_int)
            self._saved_rects.pop(hwnd_int, None)
        if not moved:
            return None
        actual = self._backend_window_rect(hwnd_int)
        return actual if actual is not None else restore_rect

    def unpark_all(self) -> int:
        """Restore every parked window; returns the number moved back."""
        with self._lock:
            hwnds = list(self._parked_hwnds)
        restored = 0
        for hwnd in hwnds:
            try:
                if self.unpark_window(hwnd) is not None:
                    restored += 1
            except Exception:
                continue
        with self._lock:
            self._parked_hwnds.clear()
            self._saved_rects.clear()
        return restored

    def _reset_workspace_state(self) -> None:
        with self._lock:
            self.workspace_rect = None
            self.attached_hwnds = []
            self.active_hwnd = None
            self.display_id = None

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
        rdp_status: vdd.RdpChildSessionStatus | None = None
        fallback_from: str | None = None
        fallback_reason: str | None = None

        if requested == "auto":
            rdp_status = vdd.detect_rdp_child_session_support()
            if virtual_displays:
                selected_mode = "vdd"
            elif displays:
                selected_mode = "pip"
            elif rdp_status.ready:
                selected_mode = "rdp-child"
            else:
                return {
                    "ok": False,
                    "mode": "auto",
                    "rdp_child_session": rdp_status.to_dict(),
                    "error": "no displays available",
                }
        else:
            selected_mode = requested

        if selected_mode == "rdp-child":
            if rdp_status is None:
                rdp_status = vdd.detect_rdp_child_session_support()
            if not rdp_status.ready:
                return {
                    "ok": False,
                    "mode": "rdp-child",
                    "rdp_child_session": rdp_status.to_dict(),
                    "error": (
                        f"RDP child sessions are not ready: {rdp_status.note}. "
                        "Run .\\scripts\\setup-rdp-pip.ps1 -Enable in an Administrator "
                        "PowerShell, or use mode=\"auto\" for automatic fallback to vdd/pip."
                    ),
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

        if selected_mode == "rdp-child":
            try:
                self._open_rdp_child(width, height, RDP_DEFAULT_TITLE)
            except Exception as exc:
                self._close_rdp_child()
                failure_reason = str(exc)
                if requested != "auto":
                    return {
                        "ok": False,
                        "mode": "rdp-child",
                        "rdp_child_session": (
                            rdp_status.to_dict() if rdp_status is not None else None
                        ),
                        "error": (
                            "failed to open RDP child session PiP: "
                            f"{failure_reason}"
                        ),
                    }
                fallback_from = "rdp-child"
                fallback_reason = failure_reason
                if virtual_displays:
                    selected_mode = "vdd"
                elif displays:
                    selected_mode = "pip"
                else:
                    return {
                        "ok": False,
                        "mode": "rdp-child",
                        "rdp_child_session": (
                            rdp_status.to_dict() if rdp_status is not None else None
                        ),
                        "fallback_from": fallback_from,
                        "fallback_reason": fallback_reason,
                        "error": (
                            "RDP child session failed and no fallback display "
                            "is available"
                        ),
                    }
                display, rect, error = self._select_display_and_rect(
                    displays, selected_mode, display_id, width, height
                )
                if error or display is None or rect is None:
                    return {
                        "ok": False,
                        "mode": selected_mode,
                        "rdp_child_session": (
                            rdp_status.to_dict() if rdp_status is not None else None
                        ),
                        "fallback_from": fallback_from,
                        "fallback_reason": fallback_reason,
                        "error": (
                            error or "unable to select a fallback workspace display"
                        ),
                    }

        try:
            self.unpark_all()
        except Exception:
            pass
        try:
            self.pip.close()
        except Exception:
            pass
        if selected_mode != "rdp-child":
            self._close_rdp_child()
        with self._lock:
            self.mode = selected_mode
            self.display_id = int(display.id)
            self.workspace_rect = tuple(int(value) for value in rect)
            self.attached_hwnds = []
            self.active_hwnd = None
            active = self._active_state()

        result: dict[str, Any] = {
            "ok": True,
            "op": "create",
            "mode": selected_mode,
            "display_id": display.id,
            "workspace_rect": self.workspace_rect,
            "rect": self.workspace_rect,
            "pip_open": bool(getattr(self.pip, "is_open", False)),
            "pip_hwnd": getattr(self.pip, "hwnd", None),
            "source_hwnd": None,
            "source_size": None,
            "title": None,
            "parked_offscreen": False,
            "display": display.to_dict(),
            "active": active,
        }
        result.update(self._rdp_child_state())
        if rdp_status is not None:
            result["rdp_child_session"] = rdp_status.to_dict()
        if fallback_from is not None:
            result["fallback_from"] = fallback_from
        if fallback_reason is not None:
            result["fallback_reason"] = fallback_reason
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
        offscreen: bool | None = None,
    ) -> dict[str, Any]:
        """Launch an app without activation directly at off-screen/workspace bounds."""
        with self._lock:
            rect = self.workspace_rect
        if rect is None:
            created = self._create_workspace("auto", None, 640, 400)
            if not created.get("ok"):
                raise RuntimeError(created.get("error", "no workspace available"))
            with self._lock:
                rect = self.workspace_rect
        assert rect is not None

        should_park = (
            self._should_park_offscreen(offscreen)
            if offscreen is not None
            else False
        )
        initial_rect: tuple[int, int, int, int] = rect
        if should_park:
            try:
                off_x, off_y = compute_offscreen_origin(vdd.detect_displays())
            except Exception:
                off_x, off_y = (12000, 0)
            initial_rect = (off_x, off_y, max(800, int(rect[2])), max(600, int(rect[3])))

        arg_copy = list(args) if args else None
        try:
            result = dict(
                self._backend.launch_app(
                    exe,
                    arg_copy,
                    timeout_s=timeout_s,
                    initial_rect=initial_rect,
                )
            )
        except TypeError:
            result = dict(
                self._backend.launch_app(exe, arg_copy, timeout_s=timeout_s)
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
        if should_park:
            parked_rect = self.park_window_offscreen(
                hwnd_int, width=int(rect[2]), height=int(rect[3])
            )
            title = str(result.get("title") or "") or self._backend_window_title(hwnd_int)
            return {
                "pid": int(result.get("pid", 0) or 0),
                "hwnd": hwnd_int,
                "title": title,
                "rect": parked_rect or result.get("rect"),
            }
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
        offscreen: bool = True,
    ) -> dict[str, Any]:
        def failure(
            message: str, *, resolved_source: int | None, title: str | None
        ) -> dict[str, Any]:
            rect = (
                self._backend_window_rect(resolved_source)
                if resolved_source is not None
                else None
            )
            return {
                "ok": False,
                "op": "pip_open",
                "mode": self.mode,
                "display_id": self.display_id,
                "workspace_rect": self.workspace_rect,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "source_hwnd": resolved_source,
                "source_size": None,
                "title": title,
                "parked_offscreen": self._is_hwnd_parked(resolved_source),
                "rect": rect,
                "error": message,
            }

        source, error = self._resolve_pip_source(target, source_hwnd)
        if error or source is None:
            return failure(
                error or "unable to resolve PiP source window",
                resolved_source=None,
                title=resolved_title,
            )

        is_window_fn = getattr(self._backend, "is_window", None)
        if callable(is_window_fn):
            try:
                if not is_window_fn(source):
                    return failure(
                        f"source HWND {source} is not a valid window",
                        resolved_source=source,
                        title=resolved_title,
                    )
            except Exception:
                pass

        title = (
            (resolved_title or "").strip()
            or self._backend_window_title(source).strip()
        )
        if not title:
            title = "Freefall PiP"

        if self._should_park_offscreen(offscreen):
            self.park_window_offscreen(source)
        elif not offscreen and self._is_hwnd_parked(source):
            self.unpark_window(source)

        badge = self._pip_mode_badge(source)
        try:
            if bool(getattr(self.pip, "is_open", False)):
                retargeted = self._preview_retarget(source, title, badge)
                if not retargeted:
                    self._preview_open(source, title, width, height, badge)
            else:
                self._preview_open(source, title, width, height, badge)
            self._apply_preview_badge(badge)
        except Exception as exc:
            return failure(str(exc), resolved_source=source, title=title)

        source_size = None
        query_fn = getattr(self.pip, "query_source_size", None)
        if callable(query_fn):
            try:
                source_size = query_fn()
            except Exception:
                source_size = None
        actual_source = getattr(self.pip, "source_hwnd", None)
        final_source = int(actual_source) if actual_source is not None else source
        return {
            "ok": bool(getattr(self.pip, "is_open", True)),
            "op": "pip_open",
            "mode": self.mode,
            "display_id": self.display_id,
            "workspace_rect": self.workspace_rect,
            "pip_open": bool(getattr(self.pip, "is_open", False)),
            "pip_hwnd": getattr(self.pip, "hwnd", None),
            "source_hwnd": final_source,
            "source_size": source_size,
            "title": title,
            "parked_offscreen": self._is_hwnd_parked(final_source),
            "rect": self._backend_window_rect(final_source),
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
        offscreen: bool = True,
    ) -> dict[str, Any]:
        name = (op or "").strip().lower()
        try:
            raw = self._dispatch_op(
                name,
                mode=mode,
                target=target,
                exe=exe,
                args=args,
                display_id=display_id,
                width=width,
                height=height,
                offscreen=offscreen,
            )
        except Exception as exc:
            raw = {"ok": False, "error": str(exc)}
        if not isinstance(raw, dict):
            raw = {"ok": True, "result": raw}
        return self._finalize_response(name, raw, offscreen=offscreen)

    def _dispatch_op(
        self,
        name: str,
        *,
        mode: str,
        target: str | None,
        exe: str | None,
        args: list[str] | None,
        display_id: int | None,
        width: int,
        height: int,
        offscreen: bool,
    ) -> dict[str, Any]:
        if name == "status":
            active = self._active_state()
            status = vdd.workspace_status(active)
            status.update(
                {
                    "ok": True,
                    "op": "status",
                    "mode": active["mode"],
                    "display_id": active["display_id"],
                    "workspace_rect": active["workspace_rect"],
                    "rect": active["workspace_rect"],
                    "attached_hwnds": active["attached_hwnds"],
                    "active_hwnd": active["active_hwnd"],
                    "pip_open": active["pip_open"],
                    "pip_hwnd": active["pip_hwnd"],
                    "rdp_open": active["rdp_open"],
                    "rdp_hwnd": active["rdp_hwnd"],
                    "rdp_child_session_id": active["rdp_child_session_id"],
                    "source_hwnd": active["source_hwnd"],
                    "source_size": None,
                    "title": getattr(self.pip, "title", None) or None,
                    "parked_offscreen": active["parked_offscreen"],
                }
            )
            return status

        if name == "create":
            return self._create_workspace(mode, display_id, width, height)

        if name == "close":
            restored = 0
            try:
                restored = self.unpark_all()
            except Exception:
                restored = 0
            try:
                self.pip.close()
            except Exception:
                pass
            self._close_rdp_child()
            self._reset_workspace_state()
            return {
                "ok": True,
                "op": "close",
                "closed": True,
                "mode": self.mode,
                "display_id": None,
                "workspace_rect": None,
                "rect": None,
                "attached_hwnds": [],
                "active_hwnd": None,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "rdp_open": bool(getattr(self.rdp_child, "is_open", False)),
                "rdp_hwnd": getattr(self.rdp_child, "hwnd", None),
                "rdp_child_session_id": getattr(
                    self.rdp_child, "child_session_id", None
                ),
                "source_hwnd": None,
                "source_size": None,
                "title": None,
                "parked_offscreen": False,
                "restored": restored,
            }

        if name == "launch":
            if not exe:
                return {
                    "ok": False,
                    "op": "launch",
                    "error": "exe is required for launch",
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "workspace_rect": self.workspace_rect,
                }
            failure = self._ensure_workspace(mode, display_id, width, height)
            if failure is not None:
                return failure
            try:
                launched = self.launch_app_in_workspace(
                    exe, args, timeout_s=5.0, offscreen=offscreen
                )
            except Exception as exc:
                return {
                    "ok": False,
                    "op": "launch",
                    "error": str(exc),
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "workspace_rect": self.workspace_rect,
                }
            hwnd = launched.get("hwnd")
            pip_result: dict[str, Any] | None = None
            parked_rect: tuple[int, int, int, int] | None = None
            if hwnd:
                hwnd_int = int(hwnd)
                with self._lock:
                    if hwnd_int not in self.attached_hwnds:
                        self.attached_hwnds.append(hwnd_int)
                    self.active_hwnd = hwnd_int
                if self._should_park_offscreen(offscreen):
                    parked_rect = self.park_window_offscreen(hwnd_int)
                if width > 0:
                    pip_result = self._handle_pip_open(
                        source_hwnd=hwnd_int,
                        width=width,
                        height=height,
                        resolved_title=launched.get("title") or None,
                        offscreen=offscreen,
                    )
            with self._lock:
                active_hwnd = self.active_hwnd
                attached = list(self.attached_hwnds)
                mode_value = self.mode
                display_id_value = self.display_id
                workspace_rect = self.workspace_rect
            title = str(launched.get("title") or "").strip()
            if not title and hwnd:
                title = self._backend_window_title(int(hwnd)).strip()
            if not title:
                title = "Freefall PiP"
            final_rect = parked_rect or launched.get("rect")
            if pip_result is not None and pip_result.get("rect") is not None:
                final_rect = pip_result.get("rect")
            result: dict[str, Any] = {
                "ok": True,
                "op": "launch",
                "mode": mode_value,
                "display_id": display_id_value,
                "workspace_rect": workspace_rect,
                "pid": launched.get("pid", 0),
                "hwnd": hwnd,
                "title": title,
                "rect": final_rect,
                "active_hwnd": active_hwnd,
                "attached_hwnds": attached,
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
                "source_size": (
                    pip_result.get("source_size") if pip_result is not None else None
                ),
                "parked_offscreen": self._is_hwnd_parked(hwnd),
            }
            if pip_result is not None and not pip_result.get("ok"):
                result["pip_error"] = pip_result.get("error")
            return result

        if name == "attach":
            if not target:
                return {
                    "ok": False,
                    "op": "attach",
                    "error": "target is required for attach",
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "workspace_rect": self.workspace_rect,
                }
            failure = self._ensure_workspace(mode, display_id, width, height)
            if failure is not None:
                return failure
            try:
                hwnd = self.find_window_by_target(target)
            except Exception as exc:
                return {
                    "ok": False,
                    "op": "attach",
                    "error": str(exc),
                    "mode": self.mode,
                    "display_id": self.display_id,
                }
            if hwnd is None:
                return {
                    "ok": False,
                    "op": "attach",
                    "error": f"no window matched target: {target}",
                    "mode": self.mode,
                    "display_id": self.display_id,
                }
            hwnd_int = int(hwnd)
            with self._lock:
                rect = self.workspace_rect
            if rect is None:
                return {
                    "ok": False,
                    "op": "attach",
                    "error": "workspace has no rectangle",
                    "mode": self.mode,
                    "display_id": self.display_id,
                }
            if not self.place_window_in_workspace(hwnd_int, rect, no_activate=True):
                return {
                    "ok": False,
                    "op": "attach",
                    "hwnd": hwnd_int,
                    "error": "unable to place target window in workspace",
                    "mode": self.mode,
                    "display_id": self.display_id,
                }
            parked_rect: tuple[int, int, int, int] | None = None
            if self._should_park_offscreen(offscreen):
                parked_rect = self.park_window_offscreen(hwnd_int)
            elif self._is_hwnd_parked(hwnd_int):
                self._clear_parked_state(hwnd_int)
            title = self._backend_window_title(hwnd_int).strip() or "Freefall PiP"
            actual_rect = (
                parked_rect or self._backend_window_rect(hwnd_int) or rect
            )
            with self._lock:
                if hwnd_int not in self.attached_hwnds:
                    self.attached_hwnds.append(hwnd_int)
                self.active_hwnd = hwnd_int
                attached = list(self.attached_hwnds)
                mode_value = self.mode
                display_id_value = self.display_id
            source_size = None
            query_fn = getattr(self.pip, "query_source_size", None)
            if callable(query_fn) and bool(getattr(self.pip, "is_open", False)):
                try:
                    source_size = query_fn()
                except Exception:
                    source_size = None
            return {
                "ok": True,
                "op": "attach",
                "mode": mode_value,
                "display_id": display_id_value,
                "hwnd": hwnd_int,
                "title": title,
                "rect": actual_rect,
                "workspace_rect": rect,
                "active_hwnd": self.active_hwnd,
                "attached_hwnds": attached,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "source_hwnd": getattr(self.pip, "source_hwnd", None),
                "source_size": source_size,
                "parked_offscreen": self._is_hwnd_parked(hwnd_int),
            }

        if name == "pip_open":
            requested_mode = (mode or "auto").strip().lower()
            if (
                not target
                and self.active_hwnd is None
                and requested_mode in ("rdp-child", "rdp", "rdp_child")
            ):
                created = self._create_workspace(mode, display_id, width, height)
                created["op"] = "pip_open"
                return created
            return self._handle_pip_open(
                target=target,
                source_hwnd=None,
                width=width,
                height=height,
                offscreen=offscreen,
            )

        if name == "pip_close":
            error: str | None = None
            try:
                self.pip.close()
            except Exception as exc:
                error = str(exc)
            rdp_error = self._close_rdp_child()
            if rdp_error:
                error = f"{error}; {rdp_error}" if error else rdp_error
            with self._lock:
                parked_any = bool(self._parked_hwnds)
            result = {
                "ok": error is None,
                "op": "pip_close",
                "mode": self.mode,
                "display_id": self.display_id,
                "workspace_rect": self.workspace_rect,
                "pip_open": bool(getattr(self.pip, "is_open", False)),
                "pip_hwnd": getattr(self.pip, "hwnd", None),
                "rdp_open": bool(getattr(self.rdp_child, "is_open", False)),
                "rdp_hwnd": getattr(self.rdp_child, "hwnd", None),
                "rdp_child_session_id": getattr(
                    self.rdp_child, "child_session_id", None
                ),
                "source_hwnd": getattr(self.pip, "source_hwnd", None),
                "source_size": None,
                "title": getattr(self.pip, "title", None) or None,
                "parked_offscreen": parked_any,
                "rect": None,
            }
            if error:
                result["error"] = error
            return result

        if name == "unpark":
            if target:
                try:
                    hwnd = self.find_window_by_target(target)
                except Exception as exc:
                    return {
                        "ok": False,
                        "op": "unpark",
                        "error": str(exc),
                        "mode": self.mode,
                        "display_id": self.display_id,
                    }
                if hwnd is None:
                    return {
                        "ok": False,
                        "op": "unpark",
                        "error": f"no window matched target: {target}",
                        "mode": self.mode,
                        "display_id": self.display_id,
                    }
                hwnd_int = int(hwnd)
                was_parked = self._is_hwnd_parked(hwnd_int)
                restored_rect = self.unpark_window(hwnd_int)
                if restored_rect is None:
                    restored_rect = self._backend_window_rect(hwnd_int)
                title = self._backend_window_title(hwnd_int).strip() or "Freefall PiP"
                ok = (not was_parked) or (restored_rect is not None)
                result = {
                    "ok": ok,
                    "op": "unpark",
                    "mode": self.mode,
                    "display_id": self.display_id,
                    "workspace_rect": self.workspace_rect,
                    "hwnd": hwnd_int,
                    "title": title,
                    "rect": restored_rect,
                    "restored": bool(was_parked and restored_rect is not None),
                    "parked_offscreen": self._is_hwnd_parked(hwnd_int),
                }
                if not ok:
                    result["error"] = "unable to restore parked window"
                return result
            restored_count = self.unpark_all()
            return {
                "ok": True,
                "op": "unpark",
                "mode": self.mode,
                "display_id": self.display_id,
                "workspace_rect": self.workspace_rect,
                "rect": None,
                "restored": restored_count,
                "parked_offscreen": False,
            }

        return {
            "ok": False,
            "op": name,
            "error": f"unknown workspace op: {op}",
            "mode": self.mode,
            "display_id": self.display_id,
        }

    def _finalize_response(
        self, op: str, raw: dict[str, Any], *, offscreen: bool
    ) -> dict[str, Any]:
        result = dict(raw)
        result["ok"] = bool(result.get("ok", False))
        result["op"] = op
        mode = result.get("mode")
        if mode is None:
            mode = self.mode
        result["mode"] = mode
        if "display_id" not in result:
            result["display_id"] = self.display_id
        if "workspace_rect" not in result:
            result["workspace_rect"] = self.workspace_rect
        if "pip_open" not in result:
            result["pip_open"] = bool(getattr(self.pip, "is_open", False))
        if "pip_hwnd" not in result:
            result["pip_hwnd"] = getattr(self.pip, "hwnd", None)
        if "source_hwnd" not in result:
            result["source_hwnd"] = getattr(self.pip, "source_hwnd", None)
        result.setdefault("source_size", None)
        if "title" not in result:
            result["title"] = getattr(self.pip, "title", None) or None
        if "rect" not in result:
            result["rect"] = None
        if result.get("parked_offscreen") is None:
            candidate = result.get("source_hwnd")
            if candidate is None:
                candidate = result.get("hwnd")
            if candidate is None:
                candidate = result.get("active_hwnd")
            if candidate is not None:
                result["parked_offscreen"] = self._is_hwnd_parked(candidate)
            else:
                with self._lock:
                    result["parked_offscreen"] = bool(self._parked_hwnds)
        else:
            result["parked_offscreen"] = bool(result["parked_offscreen"])
        result["isolation"] = self._isolation_label(
            str(mode or ""), bool(result["parked_offscreen"]), offscreen, op
        )
        return result

    @staticmethod
    def _isolation_label(mode: str, parked: bool, offscreen: bool, op: str) -> str:
        if mode == "vdd":
            return "vdd"
        if mode == "rdp-child":
            return "rdp_child"
        if mode == "pip":
            if parked or (op == "create" and offscreen):
                return "offscreen_pip"
            return "visible_pip"
        return "visible_pip"

    def close(self) -> None:
        """Restore parked windows, close PiP, and clear workspace state; does not kill apps."""
        try:
            self.unpark_all()
        except Exception:
            pass
        try:
            self.pip.close()
        except Exception:
            pass
        self._close_rdp_child()
        self._reset_workspace_state()
