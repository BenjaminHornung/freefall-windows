"""Linux display enumeration and cursor position (X11 via xrandr/xdotool, mss fallback).

All probes fail soft on headless systems or Wayland sessions without XWayland
so Freefall never crashes importing macOS Quartz bindings.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

from ..types import DisplayGeometry

_XRANDR_CONN_RE = re.compile(
    r"^(?P<name>\S+)\s+connected(?:\s+(?P<primary>primary))?\s+"
    r"(?P<w>\d+)x(?P<h>\d+)\+(?P<x>-?\d+)\+(?P<y>-?\d+)"
    r"(?:\s+.*?(?P<mm_w>\d+)mm\s+x\s+(?P<mm_h>\d+)mm)?",
    re.MULTILINE,
)
_XDOTOOL_POS_RE = {
    "x": re.compile(r"^X=(-?\d+)$", re.MULTILINE),
    "y": re.compile(r"^Y=(-?\d+)$", re.MULTILINE),
}


def _env_scale_hint() -> float:
    for var in ("FREEFALL_DISPLAY_SCALE", "GDK_SCALE", "QT_SCALE_FACTOR"):
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if 0.5 <= val <= 4.0:
            return val
    return 1.0


def parse_xrandr_output(text: str, *, scale_hint: float | None = None) -> list[DisplayGeometry]:
    """Parse ``xrandr --query`` output into sorted ``DisplayGeometry`` records."""
    scale = _env_scale_hint() if scale_hint is None else float(scale_hint)
    out: list[DisplayGeometry] = []
    for idx, match in enumerate(_XRANDR_CONN_RE.finditer(text or ""), start=1):
        w = int(match.group("w"))
        h = int(match.group("h"))
        x = int(match.group("x"))
        y = int(match.group("y"))
        is_primary = match.group("primary") == "primary"
        if w <= 0 or h <= 0:
            continue
        out.append(
            DisplayGeometry(
                display_id=idx,
                x=float(x),
                y=float(y),
                width_pt=float(w) / scale,
                height_pt=float(h) / scale,
                scale=scale,
                is_main=is_primary,
            )
        )
    if out and not any(d.is_main for d in out):
        first = out[0]
        out[0] = DisplayGeometry(
            display_id=first.display_id,
            x=first.x,
            y=first.y,
            width_pt=first.width_pt,
            height_pt=first.height_pt,
            scale=first.scale,
            is_main=True,
        )
    out.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return out


def _list_displays_xrandr() -> list[DisplayGeometry]:
    if not os.environ.get("DISPLAY"):
        return []
    exe = shutil.which("xrandr")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--query"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return parse_xrandr_output(proc.stdout)


def _list_displays_mss() -> list[DisplayGeometry]:
    if not os.environ.get("DISPLAY"):
        return []
    try:
        import mss

        factory = getattr(mss, "MSS", mss.mss)
        with factory() as sct:
            monitors = list(sct.monitors)
    except Exception:
        return []
    entries = monitors[1:] if len(monitors) > 1 else monitors
    scale = _env_scale_hint()
    out: list[DisplayGeometry] = []
    for idx, mon in enumerate(entries, start=1):
        w = int(mon.get("width", 0))
        h = int(mon.get("height", 0))
        if w <= 0 or h <= 0:
            continue
        x = int(mon.get("left", 0))
        y = int(mon.get("top", 0))
        out.append(
            DisplayGeometry(
                display_id=idx,
                x=float(x),
                y=float(y),
                width_pt=float(w) / scale,
                height_pt=float(h) / scale,
                scale=scale,
                is_main=(x == 0 and y == 0) or idx == 1,
            )
        )
    out.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return out


def list_displays() -> list[DisplayGeometry]:
    """Enumerate Linux displays via ``xrandr`` then ``mss``; empty on headless."""
    displays = _list_displays_xrandr()
    if displays:
        return displays
    return _list_displays_mss()


def parse_xdotool_location(text: str) -> tuple[float, float] | None:
    """Parse ``xdotool getmouselocation --shell`` output into ``(x, y)``."""
    mx = _XDOTOOL_POS_RE["x"].search(text or "")
    my = _XDOTOOL_POS_RE["y"].search(text or "")
    if mx is None or my is None:
        return None
    return float(int(mx.group(1))), float(int(my.group(1)))


def _cursor_position_x11_ctypes() -> tuple[float, float] | None:
    import ctypes

    try:
        x11 = ctypes.CDLL("libX11.so.6")
    except OSError:
        return None
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XQueryPointer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XQueryPointer.restype = ctypes.c_int
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    display = x11.XOpenDisplay(None)
    if not display:
        return None
    try:
        root = x11.XDefaultRootWindow(display)
        root_ret = ctypes.c_ulong()
        child_ret = ctypes.c_ulong()
        root_x = ctypes.c_int()
        root_y = ctypes.c_int()
        win_x = ctypes.c_int()
        win_y = ctypes.c_int()
        mask = ctypes.c_uint()
        ok = x11.XQueryPointer(
            display,
            root,
            ctypes.byref(root_ret),
            ctypes.byref(child_ret),
            ctypes.byref(root_x),
            ctypes.byref(root_y),
            ctypes.byref(win_x),
            ctypes.byref(win_y),
            ctypes.byref(mask),
        )
        if not ok:
            return None
        return float(root_x.value), float(root_y.value)
    finally:
        x11.XCloseDisplay(display)


def cursor_position() -> tuple[float, float]:
    """Return ``(x, y)`` pointer location on X11, or ``(0.0, 0.0)`` on headless/Wayland."""
    if not os.environ.get("DISPLAY"):
        return 0.0, 0.0
    exe = shutil.which("xdotool")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "getmouselocation", "--shell"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                parsed = parse_xdotool_location(proc.stdout)
                if parsed is not None:
                    return parsed
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        pos = _cursor_position_x11_ctypes()
        if pos is not None:
            return pos
    except Exception:
        pass
    return 0.0, 0.0
