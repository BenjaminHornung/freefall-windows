"""Windows display, Virtual Display Driver (VDD), and RDP child-session detection.

Stdlib-only: Win32 APIs are accessed through ctypes and are only loaded when
``sys.platform == "win32"``.  Importing this module and calling its helpers on
Linux or macOS is safe and returns empty/unsupported results.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any

from .._win32 import ensure_dpi_aware

MONITORINFOF_PRIMARY = 0x00000001


@dataclass(frozen=True)
class DisplayDeviceInfo:
    """One active Windows display/monitor in virtual-screen coordinates."""

    id: int
    device_name: str
    adapter_name: str
    primary: bool
    is_virtual: bool
    virtual_driver: str | None
    left: int
    top: int
    width: int
    height: int
    work_left: int
    work_top: int
    work_width: int
    work_height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RdpChildSessionStatus:
    """Read-only snapshot of Windows RDP child-session prerequisites."""

    mstscax_present: bool
    rdp_enabled: bool
    child_sessions_enabled: bool
    ready: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical product label -> case-insensitive adapter/device substrings.  More
# specific products come before the generic "virtual display" fallback so a
# Parsec or Spacedesk adapter is not mislabeled as a MikeTheTech driver.
_VIRTUAL_ADAPTER_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Parsec Virtual Display", ("parsec virtual", "parsecvda")),
    ("SudoMaker", ("sudomaker",)),
    ("IddSample", ("iddsample",)),
    ("Spacedesk", ("spacedesk",)),
    ("Amyuni", ("amyuni",)),
    ("USB Mobile Monitor", ("usb mobile monitor",)),
    ("Indirect Display", ("indirect display",)),
    (
        "MikeTheTech Virtual Display Driver",
        ("mttvdd", "virtual display driver", "virtual display"),
    ),
)


def classify_virtual_adapter(adapter_name: str, device_string: str = "") -> str | None:
    """Return a canonical virtual-display driver label, or ``None``.

    Recognizes common Windows IddCx / indirect display drivers: MikeTheTech
    VDD (MttVDD), Parsec VDA, SudoMaker, IddSample, Indirect Display,
    Spacedesk, Amyuni, and USB Mobile Monitor.
    """
    haystack = f"{adapter_name or ''}\n{device_string or ''}".lower()
    if not haystack.strip():
        return None
    for label, patterns in _VIRTUAL_ADAPTER_RULES:
        if any(pattern in haystack for pattern in patterns):
            return label
    return None


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_int32),
        ("top", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("bottom", ctypes.c_int32),
    ]


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_uint32),
        ("szDevice", ctypes.c_wchar * 32),
    ]


class _DISPLAY_DEVICEW(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("DeviceName", ctypes.c_wchar * 32),
        ("DeviceString", ctypes.c_wchar * 128),
        ("StateFlags", ctypes.c_uint32),
        ("DeviceID", ctypes.c_wchar * 128),
        ("DeviceKey", ctypes.c_wchar * 128),
    ]


class _DisplayApi:
    """Win32 user32 display prototypes with explicit 64-bit-safe types."""

    def __init__(self) -> None:
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.hmonitor_enum_proc = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_RECT),
            ctypes.c_ssize_t,
        )
        self.user32.EnumDisplayMonitors.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_RECT),
            self.hmonitor_enum_proc,
            ctypes.c_ssize_t,
        ]
        self.user32.EnumDisplayMonitors.restype = ctypes.c_int
        self.user32.GetMonitorInfoW.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_MONITORINFOEXW),
        ]
        self.user32.GetMonitorInfoW.restype = ctypes.c_int
        self.user32.EnumDisplayDevicesW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.POINTER(_DISPLAY_DEVICEW),
            ctypes.c_uint32,
        ]
        self.user32.EnumDisplayDevicesW.restype = ctypes.c_int


_DISPLAY_API: _DisplayApi | None = None


def _get_display_api() -> _DisplayApi:
    global _DISPLAY_API
    if _DISPLAY_API is None:
        _DISPLAY_API = _DisplayApi()
    return _DISPLAY_API


def _display_number(device_name: str, fallback: int) -> int:
    match = re.search(r"(\d+)$", device_name or "")
    return int(match.group(1)) if match else fallback


def _monitor_device_strings(api: _DisplayApi, adapter_device_name: str) -> list[str]:
    descriptions: list[str] = []
    for index in range(16):
        device = _DISPLAY_DEVICEW()
        device.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        if not api.user32.EnumDisplayDevicesW(
            adapter_device_name, index, ctypes.byref(device), 0
        ):
            break
        parts = [part for part in (device.DeviceString, device.DeviceID) if part]
        if parts:
            descriptions.append(" ".join(parts))
    return descriptions


def _enumerate_adapters(api: _DisplayApi) -> dict[str, tuple[str, str]]:
    r"""Map ``\\.\DISPLAYn`` -> (adapter description, monitor/PnP identity text)."""
    adapters: dict[str, tuple[str, str]] = {}
    for index in range(64):
        device = _DISPLAY_DEVICEW()
        device.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        if not api.user32.EnumDisplayDevicesW(None, index, ctypes.byref(device), 0):
            break
        device_name = device.DeviceName
        if not device_name:
            continue
        identity_parts = [device.DeviceID]
        identity_parts.extend(_monitor_device_strings(api, device_name))
        identity = " ".join(part for part in identity_parts if part)
        adapters[device_name] = (device.DeviceString, identity)
    return adapters


def detect_displays() -> list[DisplayDeviceInfo]:
    """Enumerate active Windows displays with work areas and VDD classification."""
    if sys.platform != "win32":
        return []
    try:
        api = _get_display_api()
        ensure_dpi_aware()
    except Exception:
        return []

    try:
        adapters = _enumerate_adapters(api)
    except Exception:
        adapters = {}

    found: list[DisplayDeviceInfo] = []

    def collect(hmonitor, _hdc, _rect, _lparam):
        if not hmonitor:
            return True
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not api.user32.GetMonitorInfoW(
            ctypes.c_void_p(hmonitor), ctypes.byref(info)
        ):
            return True

        device_name = info.szDevice
        adapter_name, identity = adapters.get(device_name, ("", ""))
        if not identity:
            identity = " ".join(_monitor_device_strings(api, device_name))
        if not adapter_name:
            adapter_name = identity.splitlines()[0] if identity else ""

        virtual_driver = classify_virtual_adapter(adapter_name, identity)
        monitor = info.rcMonitor
        work = info.rcWork
        found.append(
            DisplayDeviceInfo(
                id=_display_number(device_name, len(found) + 1),
                device_name=device_name,
                adapter_name=adapter_name,
                primary=bool(info.dwFlags & MONITORINFOF_PRIMARY),
                is_virtual=virtual_driver is not None,
                virtual_driver=virtual_driver,
                left=int(monitor.left),
                top=int(monitor.top),
                width=max(0, int(monitor.right - monitor.left)),
                height=max(0, int(monitor.bottom - monitor.top)),
                work_left=int(work.left),
                work_top=int(work.top),
                work_width=max(0, int(work.right - work.left)),
                work_height=max(0, int(work.bottom - work.top)),
            )
        )
        return True

    callback = api.hmonitor_enum_proc(collect)
    try:
        ok = api.user32.EnumDisplayMonitors(None, None, callback, 0)
    except Exception:
        return []
    if not ok and not found:
        return []
    found.sort(key=lambda display: (not display.primary, display.left, display.top, display.id))
    return found


def detect_vdd_displays() -> list[DisplayDeviceInfo]:
    """Return active displays backed by a recognized virtual display driver."""
    return [display for display in detect_displays() if display.is_virtual]


def _read_registry_dword(winreg_module: Any, hive: Any, path: str, value_name: str) -> int | None:
    """Read a DWORD registry value using KEY_READ only; never writes."""
    try:
        key = winreg_module.OpenKey(hive, path, 0, winreg_module.KEY_READ)
    except OSError:
        return None
    try:
        try:
            value, _value_type = winreg_module.QueryValueEx(key, value_name)
        except OSError:
            return None
        if isinstance(value, int):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    finally:
        try:
            winreg_module.CloseKey(key)
        except OSError:
            pass


def detect_rdp_child_session_support() -> RdpChildSessionStatus:
    """Inspect RDP child-session readiness read-only (never changes registry)."""
    if sys.platform != "win32":
        return RdpChildSessionStatus(
            mstscax_present=False,
            rdp_enabled=False,
            child_sessions_enabled=False,
            ready=False,
            note="RDP child sessions are only available on Windows Pro/Enterprise.",
        )

    try:
        import winreg
    except Exception as exc:  # pragma: no cover - defensive on non-Windows
        return RdpChildSessionStatus(
            mstscax_present=False,
            rdp_enabled=False,
            child_sessions_enabled=False,
            ready=False,
            note=f"Unable to inspect Windows registry: {exc}",
        )

    try:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        mstscax_path = os.path.join(system_root, "System32", "mstscax.dll")
        mstscax_present = os.path.isfile(mstscax_path)

        deny_connections = _read_registry_dword(
            winreg,
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Terminal Server",
            "fDenyTSConnections",
        )
        child_sessions = _read_registry_dword(
            winreg,
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Terminal Server Client",
            "EnableChildSessions",
        )

        rdp_enabled = deny_connections == 0
        child_sessions_enabled = bool(child_sessions) if child_sessions is not None else False
        ready = bool(mstscax_present and rdp_enabled and child_sessions_enabled)

        parts: list[str] = []
        parts.append("mstscax.dll present" if mstscax_present else "mstscax.dll missing")
        if deny_connections is None:
            parts.append("fDenyTSConnections not readable")
        elif rdp_enabled:
            parts.append("RDP enabled (fDenyTSConnections=0)")
        else:
            parts.append(f"RDP disabled (fDenyTSConnections={deny_connections})")
        if child_sessions is None:
            parts.append("EnableChildSessions not configured")
        elif child_sessions_enabled:
            parts.append("EnableChildSessions enabled")
        else:
            parts.append("EnableChildSessions disabled")

        if ready:
            parts.append(
                "RDP child-session prerequisites are ready on Windows Pro/Enterprise; "
                "connect explicitly with an RDP client (Freefall never enables RDP or edits the registry)"
            )
        else:
            parts.append(
                "no changes were made; enable RDP child sessions only through explicit "
                "administrator configuration on Windows Pro/Enterprise"
            )
        return RdpChildSessionStatus(
            mstscax_present=mstscax_present,
            rdp_enabled=rdp_enabled,
            child_sessions_enabled=child_sessions_enabled,
            ready=ready,
            note="; ".join(parts),
        )
    except Exception as exc:
        return RdpChildSessionStatus(
            mstscax_present=False,
            rdp_enabled=False,
            child_sessions_enabled=False,
            ready=False,
            note=f"Unable to inspect RDP child-session support: {exc}",
        )


def _dwm_composition_enabled() -> bool:
    if sys.platform != "win32":
        return False
    try:
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        enabled = ctypes.c_int(0)
        fn = dwmapi.DwmIsCompositionEnabled
        fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
        fn.restype = ctypes.c_int32
        return fn(ctypes.byref(enabled)) == 0 and bool(enabled.value)
    except Exception:
        return False


def workspace_status(active_state: dict | None = None) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of display/VDD/PiP/RDP readiness."""
    displays = detect_displays()
    virtual_displays = detect_vdd_displays()
    vdd_available = bool(virtual_displays)
    rdp_status = detect_rdp_child_session_support()

    if vdd_available:
        recommended_mode = "vdd"
    elif sys.platform == "win32":
        recommended_mode = "pip"
    else:
        recommended_mode = "unsupported"

    return {
        "platform": sys.platform,
        "displays": [display.to_dict() for display in displays],
        "virtual_displays": [display.to_dict() for display in virtual_displays],
        "vdd_available": vdd_available,
        "dwm_pip_supported": _dwm_composition_enabled(),
        "rdp_child_session": rdp_status.to_dict(),
        "recommended_mode": recommended_mode,
        "active": dict(active_state) if active_state is not None else None,
    }
