"""Windows Drive-mode input backend using Win32 SendInput via ctypes.

All physical coordinates map across the full virtual desktop (including
negative secondary-monitor origins). Every injected event carries OUR_TAG
in dwExtraInfo so the low-level input monitor distinguishes agent input from
user input.
"""
from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass

from .._win32 import OUR_TAG, ensure_dpi_aware
from .events import OSEvent
from .keys import WIN_EXTENDED_KEYS, WIN_VK_CODES

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

WHEEL_DELTA = 120
MAPVK_VK_TO_VSC = 0


@dataclass(frozen=True)
class MouseInputSpec:
    dx: int
    dy: int
    mouse_data: int
    flags: int
    extra: int = OUR_TAG


@dataclass(frozen=True)
class KeyInputSpec:
    vk: int
    scan: int
    flags: int
    extra: int = OUR_TAG


def normalize_virtual_coords(
    x: float,
    y: float,
    vx: int,
    vy: int,
    vw: int,
    vh: int,
) -> tuple[int, int]:
    """Map physical virtual-screen pixel (x, y) to SendInput [0..65535]."""
    span_x = max(1, vw - 1)
    span_y = max(1, vh - 1)
    nx = round((x - vx) * 65535.0 / span_x)
    ny = round((y - vy) * 65535.0 / span_y)
    return max(0, min(65535, int(nx))), max(0, min(65535, int(ny)))


def utf16_units(text: str) -> list[int]:
    """Encode text into UTF-16LE 16-bit code units (handles surrogate pairs)."""
    raw = text.encode("utf-16-le")
    return [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]


def _mouse_button_flags(button: str, down: bool) -> int:
    if button == "right":
        return MOUSEEVENTF_RIGHTDOWN if down else MOUSEEVENTF_RIGHTUP
    if button == "middle":
        return MOUSEEVENTF_MIDDLEDOWN if down else MOUSEEVENTF_MIDDLEUP
    return MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP


def build_input_specs(
    e: OSEvent,
    *,
    virtual_bounds: tuple[int, int, int, int],
    cursor_pos: tuple[float, float] = (0.0, 0.0),
    scancode_fn=None,
) -> list[MouseInputSpec | KeyInputSpec]:
    """Pure converter from OSEvent to SendInput specs (testable off Windows)."""
    if e.kind == "sleep":
        return []

    if e.kind in {"mouse_move", "mouse_down", "mouse_up", "mouse_drag"}:
        x, y = (e.x, e.y) if e.x is not None and e.y is not None else cursor_pos
        vx, vy, vw, vh = virtual_bounds
        dx, dy = normalize_virtual_coords(x, y, vx, vy, vw, vh)
        flags = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | MOUSEEVENTF_MOVE
        if e.kind == "mouse_down":
            flags |= _mouse_button_flags(e.button, True)
        elif e.kind == "mouse_up":
            flags |= _mouse_button_flags(e.button, False)
        return [MouseInputSpec(dx=dx, dy=dy, mouse_data=0, flags=flags)]

    if e.kind == "scroll":
        out: list[MouseInputSpec | KeyInputSpec] = []
        if e.dy:
            # Freefall events follow Quartz sign: negative dy = scroll down.
            # Win32 MOUSEEVENTF_WHEEL: positive = up, negative = down.
            out.append(MouseInputSpec(dx=0, dy=0, mouse_data=int(e.dy) * WHEEL_DELTA, flags=MOUSEEVENTF_WHEEL))
        if e.dx:
            # Win32 MOUSEEVENTF_HWHEEL: positive = right, negative = left.
            out.append(MouseInputSpec(dx=0, dy=0, mouse_data=-int(e.dx) * WHEEL_DELTA, flags=MOUSEEVENTF_HWHEEL))
        return out

    if e.kind in {"key_down", "key_up"}:
        key_name = (e.key or "").lower()
        vk = WIN_VK_CODES.get(key_name)
        if vk is None:
            if len(key_name) == 1:
                # Try unicode fallback when key is not in ANSI VK table
                units = utf16_units(e.key or "")
                specs: list[MouseInputSpec | KeyInputSpec] = []
                base = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if e.kind == "key_up" else 0)
                for u in units:
                    specs.append(KeyInputSpec(vk=0, scan=u, flags=base))
                return specs
            raise ValueError(f"unsupported Windows key {e.key!r}")
        if vk == 0:
            return []
        flags = KEYEVENTF_EXTENDEDKEY if key_name in WIN_EXTENDED_KEYS else 0
        if e.kind == "key_up":
            flags |= KEYEVENTF_KEYUP
        scan = int(scancode_fn(vk)) if scancode_fn is not None else 0
        return [KeyInputSpec(vk=vk, scan=scan, flags=flags)]

    if e.kind == "unicode":
        specs = []
        for unit in utf16_units(e.text):
            specs.append(KeyInputSpec(vk=0, scan=unit, flags=KEYEVENTF_UNICODE))
            specs.append(KeyInputSpec(vk=0, scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
        return specs

    raise ValueError(f"unknown event kind {e.kind}")


class WindowsBackend:
    """Win32 SendInput backend matching QuartzBackend.post(OSEvent)."""

    name = "windows-sendinput"

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsBackend is only available on Windows")
        ensure_dpi_aware()
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._init_structs()

    def _init_structs(self) -> None:
        ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("_u",)
            _fields_ = [("type", wintypes.DWORD), ("_u", _INPUTUNION)]

        self._INPUT = INPUT
        self._MOUSEINPUT = MOUSEINPUT
        self._KEYBDINPUT = KEYBDINPUT

    def _virtual_bounds(self) -> tuple[int, int, int, int]:
        vx = self.user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = self.user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = self.user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
        vh = self.user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
        return int(vx), int(vy), max(1, int(vw)), max(1, int(vh))

    def _cursor(self) -> tuple[float, float]:
        pt = wintypes.POINT()
        if self.user32.GetCursorPos(ctypes.byref(pt)):
            return float(pt.x), float(pt.y)
        return 0.0, 0.0

    def _scancode(self, vk: int) -> int:
        return int(self.user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC))

    def post(self, e: OSEvent) -> None:
        if e.kind == "sleep":
            time.sleep(e.ms / 1000.0)
            return
        specs = build_input_specs(
            e,
            virtual_bounds=self._virtual_bounds(),
            cursor_pos=self._cursor(),
            scancode_fn=self._scancode,
        )
        if not specs:
            return
        arr = (self._INPUT * len(specs))()
        for i, spec in enumerate(specs):
            if isinstance(spec, MouseInputSpec):
                arr[i].type = INPUT_MOUSE
                arr[i].mi = self._MOUSEINPUT(
                    dx=spec.dx,
                    dy=spec.dy,
                    mouseData=spec.mouse_data & 0xFFFFFFFF,
                    dwFlags=spec.flags,
                    time=0,
                    dwExtraInfo=spec.extra,
                )
            else:
                arr[i].type = INPUT_KEYBOARD
                arr[i].ki = self._KEYBDINPUT(
                    wVk=spec.vk,
                    wScan=spec.scan,
                    dwFlags=spec.flags,
                    time=0,
                    dwExtraInfo=spec.extra,
                )
        sent = self.user32.SendInput(len(arr), arr, ctypes.sizeof(self._INPUT))
        if sent != len(arr):
            err = ctypes.get_last_error()
            raise OSError(err, f"SendInput sent {sent}/{len(arr)} events (err={err})")
        if e.kind == "unicode":
            time.sleep(0.004)
