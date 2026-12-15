"""Windows Background-mode input backend via PostMessageW to a target HWND.

Allows clicking, scrolling, and typing inside a target window without moving
the user's real cursor or stealing foreground focus. Note: Windows UAC/elevated
windows still reject messages from a non-elevated process (UIPI).
"""
from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass

from .._win32 import ensure_dpi_aware, find_window_by_target
from .events import OSEvent
from .keys import WIN_VK_CODES
from .windows import WHEEL_DELTA, utf16_units

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_CHAR = 0x0102
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A
WM_MOUSEHWHEEL = 0x020E

MK_LBUTTON = 0x0001
MK_RBUTTON = 0x0002
MK_MBUTTON = 0x0010


def makelparam(low: int, high: int) -> int:
    return ((high & 0xFFFF) << 16) | (low & 0xFFFF)


def makewparam(low: int, high: int) -> int:
    return ((high & 0xFFFF) << 16) | (low & 0xFFFF)


@dataclass(frozen=True)
class WindowMsgSpec:
    msg: int
    wparam: int
    lparam: int


def build_window_messages(
    e: OSEvent,
    *,
    client_xy: tuple[int, int] = (0, 0),
    screen_xy: tuple[int, int] = (0, 0),
    buttons_down: set[str] | None = None,
) -> list[WindowMsgSpec]:
    """Pure converter from OSEvent to Win32 PostMessageW tuples (testable on Linux)."""
    if e.kind == "sleep":
        return []
    held = buttons_down or set()
    wflags = (
        (MK_LBUTTON if "left" in held else 0)
        | (MK_RBUTTON if "right" in held else 0)
        | (MK_MBUTTON if "middle" in held else 0)
    )
    cx, cy = int(client_xy[0]), int(client_xy[1])
    lp_client = makelparam(cx, cy)

    if e.kind in {"mouse_move", "mouse_drag"}:
        return [WindowMsgSpec(WM_MOUSEMOVE, wflags, lp_client)]

    if e.kind == "mouse_down":
        btn = e.button
        if btn == "right":
            return [WindowMsgSpec(WM_RBUTTONDOWN, wflags | MK_RBUTTON, lp_client)]
        if btn == "middle":
            return [WindowMsgSpec(WM_MBUTTONDOWN, wflags | MK_MBUTTON, lp_client)]
        if e.click_state == 2:
            return [WindowMsgSpec(WM_LBUTTONDBLCLK, wflags | MK_LBUTTON, lp_client)]
        return [WindowMsgSpec(WM_LBUTTONDOWN, wflags | MK_LBUTTON, lp_client)]

    if e.kind == "mouse_up":
        btn = e.button
        if btn == "right":
            return [WindowMsgSpec(WM_RBUTTONUP, wflags & ~MK_RBUTTON, lp_client)]
        if btn == "middle":
            return [WindowMsgSpec(WM_MBUTTONUP, wflags & ~MK_MBUTTON, lp_client)]
        return [WindowMsgSpec(WM_LBUTTONUP, wflags & ~MK_LBUTTON, lp_client)]

    if e.kind == "scroll":
        # WM_MOUSEWHEEL takes screen coordinates in lParam!
        lp_screen = makelparam(int(screen_xy[0]), int(screen_xy[1]))
        out: list[WindowMsgSpec] = []
        if e.dy:
            out.append(WindowMsgSpec(WM_MOUSEWHEEL, makewparam(wflags, int(e.dy) * WHEEL_DELTA), lp_screen))
        if e.dx:
            out.append(WindowMsgSpec(WM_MOUSEHWHEEL, makewparam(wflags, -int(e.dx) * WHEEL_DELTA), lp_screen))
        return out

    if e.kind in {"key_down", "key_up"}:
        key_name = (e.key or "").lower()
        vk = WIN_VK_CODES.get(key_name)
        if vk is None and len(key_name) == 1:
            return [WindowMsgSpec(WM_CHAR, u, 1) for u in utf16_units(e.key or "")] if e.kind == "key_down" else []
        if not vk:
            return []
        if e.kind == "key_down":
            msgs = [WindowMsgSpec(WM_KEYDOWN, vk, 1)]
            if len(key_name) == 1:
                msgs.append(WindowMsgSpec(WM_CHAR, ord(e.key), 1))
            elif key_name == "return":
                msgs.append(WindowMsgSpec(WM_CHAR, 0x0D, 1))
            elif key_name == "tab":
                msgs.append(WindowMsgSpec(WM_CHAR, 0x09, 1))
            return msgs
        return [WindowMsgSpec(WM_KEYUP, vk, 0xC0000001)]

    if e.kind == "unicode":
        return [WindowMsgSpec(WM_CHAR, unit, 1) for unit in utf16_units(e.text)]

    raise ValueError(f"unknown event kind {e.kind}")


class WindowsBackgroundBackend:
    """Background input backend posting messages directly to a target window."""

    name = "windows-background"

    def __init__(self, target_app: str | None = None, hwnd: int | None = None) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsBackgroundBackend is only available on Windows")
        ensure_dpi_aware()
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.target_app = target_app or ""
        if hwnd is not None:
            self.hwnd = int(hwnd)
        elif target_app:
            win = find_window_by_target(target_app)
            if win is None:
                raise RuntimeError(f"target window {target_app!r} not found")
            self.hwnd = win.hwnd
        else:
            raise ValueError("WindowsBackgroundBackend requires target_app or hwnd")
        self.buttons_down: set[str] = set()
        self._last_screen_xy: tuple[int, int] = (0, 0)

    def _resolve_target_hwnd(self, gx: int, gy: int) -> tuple[int, tuple[int, int]]:
        if not self.user32.IsWindow(self.hwnd) and self.target_app:
            win = find_window_by_target(self.target_app)
            if win is not None:
                self.hwnd = win.hwnd
        pt = wintypes.POINT(int(gx), int(gy))
        self.user32.ScreenToClient(self.hwnd, ctypes.byref(pt))
        child = self.user32.ChildWindowFromPointEx(self.hwnd, pt, 0x0001 | 0x0002)
        target = int(child) if child else self.hwnd
        if target != self.hwnd:
            pt2 = wintypes.POINT(int(gx), int(gy))
            self.user32.ScreenToClient(target, ctypes.byref(pt2))
            return target, (int(pt2.x), int(pt2.y))
        return self.hwnd, (int(pt.x), int(pt.y))

    def post(self, e: OSEvent) -> None:
        if e.kind == "sleep":
            time.sleep(e.ms / 1000.0)
            return
        if e.x is not None and e.y is not None:
            self._last_screen_xy = (round(e.x), round(e.y))
        sx, sy = self._last_screen_xy
        target_hwnd, client_xy = self._resolve_target_hwnd(sx, sy)
        msgs = build_window_messages(
            e,
            client_xy=client_xy,
            screen_xy=(sx, sy),
            buttons_down=self.buttons_down,
        )
        for spec in msgs:
            self.user32.PostMessageW(target_hwnd, spec.msg, spec.wparam, spec.lparam)
        if e.kind == "mouse_down":
            self.buttons_down.add(e.button)
        elif e.kind == "mouse_up":
            self.buttons_down.discard(e.button)
        elif e.kind == "unicode":
            time.sleep(0.004)
