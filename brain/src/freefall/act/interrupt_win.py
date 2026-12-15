"""Windows low-level keyboard and mouse hooks (WH_KEYBOARD_LL / WH_MOUSE_LL).

Runs a dedicated Win32 message pump thread. Ignores agent-injected events tagged
with OUR_TAG in dwExtraInfo, triggers KillSwitch on Esc twice within window_s,
and notifies the Brain on real user input.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes

from .._win32 import OUR_TAG

WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
HC_ACTION = 0

WM_QUIT = 0x0012
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_RBUTTONDOWN = 0x0204
WM_MBUTTONDOWN = 0x0207
WM_MOUSEWHEEL = 0x020A
WM_MOUSEHWHEEL = 0x020E

VK_ESCAPE = 0x1B
MAC_ESC_KEYCODE = 53


def classify_win_keyboard_event(wparam: int, vk_code: int, extra_info: int) -> tuple[str, int | None, bool] | None:
    """Pure decoder for WH_KEYBOARD_LL payload -> (kind, keycode, tagged)."""
    if wparam not in (WM_KEYDOWN, WM_SYSKEYDOWN):
        return None
    tagged = (int(extra_info) & 0xFFFFFFFF) == OUR_TAG
    keycode = MAC_ESC_KEYCODE if int(vk_code) == VK_ESCAPE else int(vk_code)
    return "key_down", keycode, tagged


def classify_win_mouse_event(wparam: int, extra_info: int) -> tuple[str, None, bool] | None:
    """Pure decoder for WH_MOUSE_LL payload -> (kind, None, tagged)."""
    kind = {
        WM_LBUTTONDOWN: "mouse_down",
        WM_RBUTTONDOWN: "mouse_down",
        WM_MBUTTONDOWN: "mouse_down",
        WM_MOUSEWHEEL: "scroll",
        WM_MOUSEHWHEEL: "scroll",
        WM_MOUSEMOVE: "mouse_move",
    }.get(int(wparam))
    if kind is None:
        return None
    tagged = (int(extra_info) & 0xFFFFFFFF) == OUR_TAG
    return kind, None, tagged


def run_windows_hook_loop(monitor) -> None:
    """Install WH_KEYBOARD_LL + WH_MOUSE_LL and pump messages until WM_QUIT."""
    if sys.platform != "win32":
        monitor.error = "Windows hooks only supported on Windows"
        monitor._ready.set()
        return

    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
    LRESULT = ctypes.c_int64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_long

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class MSLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("pt", wintypes.POINT),
            ("mouseData", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    user32.CallNextHookEx.restype = LRESULT

    monitor._win_tid = int(kernel32.GetCurrentThreadId())

    def kb_proc(nCode, wParam, lParam):
        if nCode == HC_ACTION and lParam:
            st = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            decoded = classify_win_keyboard_event(wParam, st.vkCode, st.dwExtraInfo)
            if decoded is not None:
                try:
                    monitor.handle(*decoded)
                except Exception:
                    pass
        return user32.CallNextHookEx(None, nCode, wParam, lParam)

    def mouse_proc(nCode, wParam, lParam):
        if nCode == HC_ACTION and lParam:
            st = ctypes.cast(lParam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
            decoded = classify_win_mouse_event(wParam, st.dwExtraInfo)
            if decoded is not None:
                try:
                    monitor.handle(*decoded)
                except Exception:
                    pass
        return user32.CallNextHookEx(None, nCode, wParam, lParam)

    kb_cb = HOOKPROC(kb_proc)
    mouse_cb = HOOKPROC(mouse_proc)
    hmod = kernel32.GetModuleHandleW(None)
    kb_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kb_cb, hmod, 0)
    mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_cb, hmod, 0)
    if not kb_hook or not mouse_hook:
        err = ctypes.get_last_error()
        if kb_hook:
            user32.UnhookWindowsHookEx(kb_hook)
        if mouse_hook:
            user32.UnhookWindowsHookEx(mouse_hook)
        monitor.error = f"could not install Windows low-level input hooks (err={err})"
        monitor._ready.set()
        return

    monitor._ready.set()
    msg = wintypes.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
    finally:
        user32.UnhookWindowsHookEx(kb_hook)
        user32.UnhookWindowsHookEx(mouse_hook)
        monitor._win_tid = None


def stop_windows_hook_loop(monitor) -> None:
    tid = getattr(monitor, "_win_tid", None)
    if tid and sys.platform == "win32":
        try:
            ctypes.WinDLL("user32", use_last_error=True).PostThreadMessageW(tid, WM_QUIT, 0, 0)
        except Exception:
            pass
