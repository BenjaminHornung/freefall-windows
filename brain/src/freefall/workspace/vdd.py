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
import threading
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
    atl_present: bool = False
    prog_id: str | None = None
    child_session_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _GUID(ctypes.Structure):
    """Windows GUID layout for read-only COM class/interface probes."""

    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


_IID_IUNKNOWN = _GUID(
    0x00000000,
    0x0000,
    0x0000,
    (ctypes.c_ubyte * 8)(0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46),
)
_MSTSCAX_PROGID_VERSIONS: tuple[int, ...] = tuple(range(13, 7, -1))
_WTS_INVALID_SESSION_ID = 0xFFFFFFFF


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


def _query_wts_child_sessions_enabled() -> bool | None:
    """Call wtsapi32!WTSIsChildSessionsEnabled(BOOL*) read-only."""
    if sys.platform != "win32":
        return None
    try:
        wtsapi32 = ctypes.WinDLL("wtsapi32", use_last_error=True)
        fn = wtsapi32.WTSIsChildSessionsEnabled
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        fn.restype = ctypes.c_int32
        enabled = ctypes.c_int32(0)
        if not fn(ctypes.byref(enabled)):
            return None
        return bool(enabled.value)
    except Exception:
        return None


def _query_wts_child_session_id() -> int | None:
    """Call wtsapi32!WTSGetChildSessionId(ULONG*) read-only."""
    if sys.platform != "win32":
        return None
    try:
        wtsapi32 = ctypes.WinDLL("wtsapi32", use_last_error=True)
        fn = wtsapi32.WTSGetChildSessionId
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        fn.restype = ctypes.c_int32
        session_id = ctypes.c_uint32(0)
        if not fn(ctypes.byref(session_id)):
            return None
        value = int(session_id.value)
        if value == _WTS_INVALID_SESSION_ID:
            return None
        return value
    except Exception:
        return None


def _resolve_progid_clsid(prog_id: str, ole32: Any, clsid_type: Any) -> Any | None:
    try:
        ole32.CLSIDFromProgID.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(clsid_type)]
        ole32.CLSIDFromProgID.restype = ctypes.c_int32
        clsid = clsid_type()
        if ole32.CLSIDFromProgID(prog_id, ctypes.byref(clsid)) != 0:
            return None
        return clsid
    except Exception:
        return None


def _probe_mstscax_progids_creatable(prog_ids: list[str]) -> list[bool] | None:
    """Probe which registered MsTscAx ProgIDs can be instantiated read-only."""
    if sys.platform != "win32" or not prog_ids:
        return None

    result: list[bool] = [False] * len(prog_ids)
    completed = False

    def worker() -> None:
        nonlocal completed
        initialized = False
        try:
            ole32 = ctypes.WinDLL("ole32", use_last_error=True)
            ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            ole32.CoInitializeEx.restype = ctypes.c_int32
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None
            ole32.CoCreateInstance.argtypes = [
                ctypes.POINTER(_GUID),
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ole32.CoCreateInstance.restype = ctypes.c_int32
            hr_init = ole32.CoInitializeEx(None, 0x2)
            initialized = hr_init in (0, 1)
            for index, prog_id in enumerate(prog_ids):
                clsid = _resolve_progid_clsid(prog_id, ole32, _GUID)
                if clsid is None:
                    continue
                unknown = ctypes.c_void_p()
                hr = ole32.CoCreateInstance(
                    ctypes.byref(clsid),
                    None,
                    1,  # CLSCTX_INPROC_SERVER
                    ctypes.byref(_IID_IUNKNOWN),
                    ctypes.byref(unknown),
                )
                if hr == 0 and unknown.value:
                    result[index] = True
                    try:
                        vtable = ctypes.cast(
                            unknown.value, ctypes.POINTER(ctypes.c_void_p)
                        )[0]
                        release_addr = ctypes.cast(
                            vtable, ctypes.POINTER(ctypes.c_void_p)
                        )[2]
                        ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(
                            release_addr
                        )(unknown.value)
                    except Exception:
                        pass
            completed = True
        except Exception:
            completed = False
        finally:
            if initialized:
                try:
                    ole32.CoUninitialize()
                except Exception:
                    pass

    thread = threading.Thread(target=worker, name="FreefallRdpComProbe", daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    if thread.is_alive() or not completed:
        return None
    return result


def _progid_registered(winreg_module: Any, prog_id: str) -> bool:
    try:
        key = winreg_module.OpenKey(
            winreg_module.HKEY_CLASSES_ROOT, prog_id, 0, winreg_module.KEY_READ
        )
    except OSError:
        return False
    try:
        winreg_module.CloseKey(key)
    except OSError:
        pass
    return True


def detect_mstscax_progid(
    winreg_module: Any | None = None,
) -> tuple[str | None, list[str]]:
    """Return (usable newest ProgID, all registered ProgIDs) read-only."""
    if sys.platform != "win32":
        return None, []
    if winreg_module is None:
        try:
            import winreg as winreg_module
        except Exception:
            return None, []

    registered = [
        f"MsTscAx.MsTscAx.{version}"
        for version in _MSTSCAX_PROGID_VERSIONS
        if _progid_registered(winreg_module, f"MsTscAx.MsTscAx.{version}")
    ]
    if not registered:
        return None, []

    creatable = _probe_mstscax_progids_creatable(registered)
    if creatable is None:
        return registered[0], registered
    for prog_id, is_creatable in zip(registered, creatable):
        if is_creatable:
            return prog_id, registered
    return None, registered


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
        atl_path = os.path.join(system_root, "System32", "atl.dll")
        atl_present = os.path.isfile(atl_path)

        deny_connections = _read_registry_dword(
            winreg,
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Terminal Server",
            "fDenyTSConnections",
        )
        wts_enabled = _query_wts_child_sessions_enabled()
        if wts_enabled is None:
            registry_child_sessions = _read_registry_dword(
                winreg,
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Terminal Server Client",
                "EnableChildSessions",
            )
            child_sessions_enabled = bool(registry_child_sessions)
            if registry_child_sessions is None:
                registry_child_label = "not configured"
            else:
                registry_child_label = (
                    "enabled" if child_sessions_enabled else "disabled"
                )
        else:
            child_sessions_enabled = wts_enabled
            registry_child_label = ""
        child_session_id = _query_wts_child_session_id()

        prog_id, registered_prog_ids = detect_mstscax_progid(winreg)
        rdp_enabled = deny_connections == 0
        ready = bool(
            mstscax_present
            and atl_present
            and child_sessions_enabled
            and bool(prog_id)
        )

        parts: list[str] = []
        parts.append("mstscax.dll present" if mstscax_present else "mstscax.dll missing")
        parts.append("atl.dll present" if atl_present else "atl.dll missing")
        if wts_enabled is None:
            parts.append(
                "WTSIsChildSessionsEnabled unavailable"
                f" (EnableChildSessions={registry_child_label})"
            )
        else:
            parts.append(
                "WTSIsChildSessionsEnabled="
                + ("enabled" if child_sessions_enabled else "disabled")
            )
        if prog_id is not None:
            parts.append(f"MsTscAx ProgID={prog_id}")
        elif registered_prog_ids:
            parts.append(
                "MsTscAx ProgID registered but not instantiable: "
                + ", ".join(registered_prog_ids)
            )
        else:
            parts.append("no registered MsTscAx ProgID (13..8)")
        if child_session_id is not None:
            parts.append(f"child session id={child_session_id}")
        else:
            parts.append("no active child session id")
        if deny_connections is None:
            parts.append("fDenyTSConnections not readable")
        else:
            parts.append(
                f"fDenyTSConnections={deny_connections} "
                "(inbound network RDP is informational only for local loopback child sessions)"
            )

        if ready:
            parts.append(
                "RDP child-session prerequisites are ready; Freefall can open the "
                "local loopback ConnectToChildSession PiP host"
            )
        else:
            parts.append(
                "no changes were made; run .\\scripts\\setup-rdp-pip.ps1 -Enable in an "
                "elevated PowerShell only if you want rdp-child mode (Freefall never "
                "enables child sessions automatically)"
            )
        return RdpChildSessionStatus(
            mstscax_present=mstscax_present,
            rdp_enabled=rdp_enabled,
            child_sessions_enabled=child_sessions_enabled,
            ready=ready,
            note="; ".join(parts),
            atl_present=atl_present,
            prog_id=prog_id,
            child_session_id=child_session_id,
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
    dwm_pip_supported = _dwm_composition_enabled()

    if vdd_available:
        recommended_mode = "vdd"
    elif dwm_pip_supported:
        recommended_mode = "pip"
    elif rdp_status.ready:
        recommended_mode = "rdp-child"
    else:
        recommended_mode = "unsupported"

    return {
        "platform": sys.platform,
        "displays": [display.to_dict() for display in displays],
        "virtual_displays": [display.to_dict() for display in virtual_displays],
        "vdd_available": vdd_available,
        "dwm_pip_supported": dwm_pip_supported,
        "rdp_child_session": rdp_status.to_dict(),
        "recommended_mode": recommended_mode,
        "active": dict(active_state) if active_state is not None else None,
    }
