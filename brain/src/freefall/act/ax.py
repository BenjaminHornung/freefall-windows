"""Accessibility (AX) helpers: read the element under a point, press it.

Reading needs the Accessibility permission. All calls fail soft (return None)
so the agent keeps working from pixels when AX is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AXElement:
    role: str = ""
    title: str = ""
    description: str = ""
    value: str = ""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    ref: object = None

    def label(self) -> str:
        name = self.title or self.description or self.value
        name = (name or "").replace("\n", " ")[:60]
        return f"{self.role.removeprefix('AX') or 'element'} {name!r}".strip()


def _attr(AS, elem, name):
    try:
        err, val = AS.AXUIElementCopyAttributeValue(elem, name, None)
    except Exception:
        return None
    return val if err == 0 else None


def _describe(AS, elem) -> AXElement:
    out = AXElement(ref=elem)
    for field, attr in (("role", "AXRole"), ("title", "AXTitle"), ("description", "AXDescription"), ("value", "AXValue")):
        v = _attr(AS, elem, attr)
        if isinstance(v, (str, int, float)):
            setattr(out, field, str(v))
    pos = _attr(AS, elem, "AXPosition")
    size = _attr(AS, elem, "AXSize")
    try:
        if pos is not None:
            ok, p = AS.AXValueGetValue(pos, AS.kAXValueCGPointType, None)
            if ok:
                out.x, out.y = float(p.x), float(p.y)
        if size is not None:
            ok, s = AS.AXValueGetValue(size, AS.kAXValueCGSizeType, None)
            if ok:
                out.w, out.h = float(s.width), float(s.height)
    except Exception:
        pass
    return out


def _element_chain_win32(gx: float, gy: float, depth: int = 4) -> list[AXElement]:
    import ctypes
    from ctypes import wintypes
    from .._win32 import ensure_dpi_aware

    ensure_dpi_aware()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    pt = wintypes.POINT(round(gx), round(gy))
    hwnd = user32.WindowFromPoint(pt)
    if not hwnd:
        return []
    chain: list[AXElement] = []
    cur = int(hwnd)
    for _ in range(depth + 1):
        if not cur:
            break
        cbuf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(cur, cbuf, 128)
        tlen = max(0, user32.GetWindowTextLengthW(cur))
        tbuf = ctypes.create_unicode_buffer(min(tlen + 1, 256))
        if tlen > 0:
            user32.GetWindowTextW(cur, tbuf, len(tbuf))
        rect = wintypes.RECT()
        x = y = w = h = 0.0
        if user32.GetWindowRect(cur, ctypes.byref(rect)):
            x, y = float(rect.left), float(rect.top)
            w, h = float(rect.right - rect.left), float(rect.bottom - rect.top)
        chain.append(
            AXElement(
                role=cbuf.value or "window",
                title=tbuf.value,
                x=x,
                y=y,
                w=w,
                h=h,
                ref=cur,
            )
        )
        parent = user32.GetParent(cur)
        if not parent or int(parent) == cur:
            break
        cur = int(parent)
    return chain


def _is_trusted_linux() -> bool:
    import importlib.util
    import os

    if os.environ.get("AT_SPI_BUS_ADDRESS"):
        return True
    if importlib.util.find_spec("pyatspi") is not None:
        return True
    if os.environ.get("DISPLAY"):
        return False
    return False


def _element_chain_linux(gx: float, gy: float, depth: int = 4) -> list[AXElement]:
    # Fail soft when AT-SPI2 bindings are absent; avoid importing macOS frameworks.
    try:
        import pyatspi  # type: ignore[import-not-found]
    except Exception:
        return []
    try:
        desktop = pyatspi.Registry.getDesktop(0)
        for app in desktop:
            if app is None:
                continue
            for win in app:
                if win is None:
                    continue
                comp = win.queryComponent()
                ext = comp.getExtents(pyatspi.DESKTOP_COORDS)
                if ext.x <= gx < ext.x + ext.width and ext.y <= gy < ext.y + ext.height:
                    node = comp.getAccessibleAtPoint(round(gx), round(gy), pyatspi.DESKTOP_COORDS) or win
                    chain: list[AXElement] = []
                    cur = node
                    for _ in range(depth + 1):
                        if cur is None:
                            break
                        try:
                            c = cur.queryComponent()
                            e = c.getExtents(pyatspi.DESKTOP_COORDS)
                            x, y, w, h = float(e.x), float(e.y), float(e.width), float(e.height)
                        except Exception:
                            x = y = w = h = 0.0
                        chain.append(
                            AXElement(
                                role=str(getattr(cur, "getRoleName", lambda: "element")() or "element"),
                                title=str(getattr(cur, "name", "") or ""),
                                description=str(getattr(cur, "description", "") or ""),
                                x=x,
                                y=y,
                                w=w,
                                h=h,
                                ref=cur,
                            )
                        )
                        cur = getattr(cur, "parent", None)
                    return chain
    except Exception:
        return []
    return []


def element_chain(gx: float, gy: float, depth: int = 4) -> list[AXElement]:
    """The element at a global point plus up to `depth` ancestors."""
    import sys

    if sys.platform == "win32":
        try:
            return _element_chain_win32(gx, gy, depth)
        except Exception:
            return []
    if sys.platform.startswith("linux"):
        return _element_chain_linux(gx, gy, depth)
    if sys.platform != "darwin":
        return []
    try:
        import ApplicationServices as AS
    except Exception:
        return []
    try:
        system = AS.AXUIElementCreateSystemWide()
        err, elem = AS.AXUIElementCopyElementAtPosition(system, gx, gy, None)
    except Exception:
        return []
    if err != 0 or elem is None:
        return []
    chain = [_describe(AS, elem)]
    cur = elem
    for _ in range(depth):
        cur = _attr(AS, cur, "AXParent")
        if cur is None:
            break
        d = _describe(AS, cur)
        if d.role in {"AXApplication"}:
            break
        chain.append(d)
    return chain


def press(element: AXElement) -> bool:
    """AXPress the element (live mode only). True on success."""
    import sys

    if sys.platform != "darwin":
        return False
    try:
        import ApplicationServices as AS

        return AS.AXUIElementPerformAction(element.ref, "AXPress") == 0
    except Exception:
        return False


def is_trusted() -> bool:
    import sys

    if sys.platform == "win32":
        return True
    if sys.platform.startswith("linux"):
        return _is_trusted_linux()
    if sys.platform != "darwin":
        return False
    try:
        import ApplicationServices as AS

        return bool(AS.AXIsProcessTrusted())
    except Exception:
        return False
