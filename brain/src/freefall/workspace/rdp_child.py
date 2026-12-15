"""Real Windows RDP loopback child-session PiP host.

Hosts Microsoft's RDP ActiveX control (``MsTscAx.MsTscAx.*``) inside a sleek
Freefall PiP window through ATL's ``AtlAxWin`` host.  This module is
stdlib-only (ctypes) and never enables child sessions, edits the registry, or
bypasses UAC: callers must opt in explicitly through
``scripts/setup-rdp-pip.ps1 -Enable`` as Administrator.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from typing import Any

from .._win32 import ensure_dpi_aware
from . import vdd

RDP_CLASS_NAME = "FreefallBrainRdpPiPClass"
RDP_FOOTER_HEIGHT = 38
RDP_BADGE_TEXT = "PiP \u00b7 RDP Child"
RDP_DEFAULT_TITLE = "Freefall PiP \u00b7 RDP Child"
RDP_DEFAULT_WIDTH = 640
RDP_DEFAULT_HEIGHT = 400
RDP_PROBE_WIDTH = 640
RDP_PROBE_HEIGHT = 400
RDP_PROBE_HOST_CLASS = "STATIC"
RDP_AX_WINDOW_CLASS = "AtlAxWin"

# Win32 window/message constants mirroring pip.py's host chrome.
WS_CAPTION = 0x00C00000
WS_SYSMENU = 0x00080000
WS_THICKFRAME = 0x00040000
WS_POPUP = 0x80000000
WS_CHILD = 0x40000000
WS_VISIBLE = 0x10000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080

WM_DESTROY = 0x0002
WM_SIZE = 0x0005
WM_PAINT = 0x000F
WM_CLOSE = 0x0010
WM_ERASEBKGND = 0x0014
WM_MOUSEMOVE = 0x0200
WM_LBUTTONUP = 0x0202
WM_MOUSELEAVE = 0x02A3

SW_SHOWNOACTIVATE = 4
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_NOOWNERZORDER = 0x0200
SPI_GETWORKAREA = 0x0030
IDC_ARROW = 32512
ERROR_CLASS_ALREADY_EXISTS = 1410
TME_LEAVE = 0x00000002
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

# COM / IDispatch constants.
DISPATCH_METHOD = 1
DISPATCH_PROPERTYGET = 2
DISPATCH_PROPERTYPUT = 4
DISPID_PROPERTYPUT = -3
VT_EMPTY = 0
VT_I4 = 3
VT_BSTR = 8
VT_DISPATCH = 9
VT_BOOL = 11
VT_UNKNOWN = 13
DISP_E_TYPEMISMATCH = -2147352571  # 0x80020005


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _VARIANT_UNION(ctypes.Union):
    _fields_ = [
        ("llVal", ctypes.c_int64),
        ("bstrVal", ctypes.c_void_p),
        ("punkVal", ctypes.c_void_p),
        ("intVal", ctypes.c_int32),
        ("boolVal", ctypes.c_int16),
        ("bytes", ctypes.c_ubyte * 16),
    ]


class _VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("wReserved2", ctypes.c_uint16),
        ("wReserved3", ctypes.c_uint16),
        ("u", _VARIANT_UNION),
    ]


class _DISPPARAMS(ctypes.Structure):
    _fields_ = [
        ("rgvarg", ctypes.POINTER(_VARIANT)),
        ("rgdispidNamedArgs", ctypes.POINTER(ctypes.c_int32)),
        ("cArgs", ctypes.c_uint32),
        ("cNamedArgs", ctypes.c_uint32),
    ]


def _guid_from_string(value: str) -> _GUID:
    parts = value.strip("{}").split("-")
    guid = _GUID()
    guid.Data1 = int(parts[0], 16)
    guid.Data2 = int(parts[1], 16)
    guid.Data3 = int(parts[2], 16)
    raw = bytes.fromhex(parts[3] + parts[4])
    for index, byte in enumerate(raw[:8]):
        guid.Data4[index] = byte
    return guid


_IID_IDISPATCH = _guid_from_string("00020400-0000-0000-C000-000000000046")
_IID_IMSRDP_EXTENDED_SETTINGS = _guid_from_string(
    "302D8188-0052-4807-806A-362B628F9AC5"
)
_IID_NULL = _guid_from_string("00000000-0000-0000-0000-000000000000")


def _format_hresult(hr: int) -> str:
    return f"0x{int(hr) & 0xFFFFFFFF:08X}"


_OLEAUT32_LOCK = threading.Lock()
_OLEAUT32: Any = None


def _get_oleaut32() -> Any:
    global _OLEAUT32
    if _OLEAUT32 is None:
        with _OLEAUT32_LOCK:
            if _OLEAUT32 is None:
                lib = ctypes.WinDLL("oleaut32", use_last_error=True)
                lib.SysAllocString.argtypes = [ctypes.c_wchar_p]
                lib.SysAllocString.restype = ctypes.c_void_p
                lib.SysFreeString.argtypes = [ctypes.c_void_p]
                lib.SysFreeString.restype = None
                _OLEAUT32 = lib
    return _OLEAUT32


def _sys_alloc_string(value: str) -> int:
    pointer = _get_oleaut32().SysAllocString(value)
    return int(pointer) if pointer else 0


def _sys_free_string(pointer: int | None) -> None:
    if pointer:
        try:
            _get_oleaut32().SysFreeString(ctypes.c_void_p(int(pointer)))
        except Exception:
            pass


def _com_call(
    pointer: int,
    index: int,
    restype: Any,
    argtypes: list[Any],
    *args: Any,
) -> Any:
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0]
    address = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))[index]
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return prototype(address)(pointer, *args)


def _com_release(pointer: int | None) -> None:
    if not pointer:
        return
    try:
        _com_call(int(pointer), 2, ctypes.c_uint32, [])
    except Exception:
        pass


def _com_query_interface(pointer: int, iid: _GUID) -> tuple[int, int]:
    result = ctypes.c_void_p()
    hr = _com_call(
        int(pointer),
        0,
        ctypes.c_int32,
        [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)],
        ctypes.byref(iid),
        ctypes.byref(result),
    )
    return int(hr), int(result.value) if result.value else 0


def _variant_bool(value: bool) -> _VARIANT:
    variant = _VARIANT()
    variant.vt = VT_BOOL
    variant.u.boolVal = -1 if value else 0
    return variant


def _variant_i4(value: int) -> _VARIANT:
    variant = _VARIANT()
    variant.vt = VT_I4
    variant.u.intVal = int(value)
    return variant


def _variant_bstr(value: str) -> _VARIANT:
    variant = _VARIANT()
    variant.vt = VT_BSTR
    variant.u.bstrVal = ctypes.c_void_p(_sys_alloc_string(value))
    return variant


def _free_variant(variant: _VARIANT) -> None:
    if variant.vt == VT_BSTR and variant.u.bstrVal:
        _sys_free_string(int(variant.u.bstrVal))
        variant.u.bstrVal = None


def _com_get_dispid(dispatch: int, name: str) -> int:
    bstr = _sys_alloc_string(name)
    if not bstr:
        raise RuntimeError(f"failed to allocate BSTR for {name!r}")
    names = (ctypes.c_void_p * 1)(bstr)
    dispid = ctypes.c_int32(-1)
    try:
        hr = _com_call(
            dispatch,
            5,  # IDispatch::GetIDsOfNames
            ctypes.c_int32,
            [
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.byref(_IID_NULL),
            ctypes.cast(names, ctypes.POINTER(ctypes.c_void_p)),
            1,
            0,
            ctypes.byref(dispid),
        )
    finally:
        _sys_free_string(bstr)
    if hr != 0:
        raise RuntimeError(
            f"IDispatch.GetIDsOfNames({name!r}) failed: {_format_hresult(hr)}"
        )
    return int(dispid.value)


def _com_invoke(
    dispatch: int,
    dispid: int,
    flags: int,
    args: list[_VARIANT] | None = None,
    *,
    property_put: bool = False,
) -> tuple[int, _VARIANT]:
    nargs = len(args) if args else 0
    if nargs:
        arg_array = (_VARIANT * nargs)(*args)
        rgvarg = ctypes.cast(arg_array, ctypes.POINTER(_VARIANT))
    else:
        arg_array = None
        rgvarg = None
    named = ctypes.c_int32(DISPID_PROPERTYPUT)
    named_pointer = ctypes.pointer(named) if property_put else None
    params = _DISPPARAMS(
        rgvarg, named_pointer, nargs, 1 if property_put else 0
    )
    result = _VARIANT()
    hr = _com_call(
        dispatch,
        6,  # IDispatch::Invoke
        ctypes.c_int32,
        [
            ctypes.c_int32,
            ctypes.POINTER(_GUID),
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.POINTER(_DISPPARAMS),
            ctypes.POINTER(_VARIANT),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        int(dispid),
        ctypes.byref(_IID_NULL),
        0,
        int(flags),
        ctypes.byref(params),
        ctypes.byref(result),
        None,
        None,
    )
    # Keep arg_array alive until after the COM call.
    _ = arg_array
    return int(hr), result


def _dispatch_put(dispatch: int, name: str, variant: _VARIANT) -> int:
    try:
        dispid = _com_get_dispid(dispatch, name)
        hr, _result = _com_invoke(
            dispatch, dispid, DISPATCH_PROPERTYPUT, [variant], property_put=True
        )
        return hr
    finally:
        _free_variant(variant)


def _dispatch_put_string(dispatch: int, name: str, value: str) -> int:
    return _dispatch_put(dispatch, name, _variant_bstr(value))


def _dispatch_put_int(dispatch: int, name: str, value: int) -> int:
    return _dispatch_put(dispatch, name, _variant_i4(value))


def _dispatch_put_bool(dispatch: int, name: str, value: bool) -> int:
    return _dispatch_put(dispatch, name, _variant_bool(value))


def _dispatch_get(dispatch: int, name: str) -> tuple[int, _VARIANT]:
    dispid = _com_get_dispid(dispatch, name)
    return _com_invoke(dispatch, dispid, DISPATCH_PROPERTYGET)


def _dispatch_get_string(dispatch: int, name: str) -> tuple[int, str | None]:
    hr, variant = _dispatch_get(dispatch, name)
    if hr != 0 or variant.vt != VT_BSTR or not variant.u.bstrVal:
        return hr, None
    try:
        text = ctypes.wstring_at(int(variant.u.bstrVal))
    finally:
        _free_variant(variant)
    return hr, text


def _dispatch_get_int(dispatch: int, name: str) -> tuple[int, int | None]:
    hr, variant = _dispatch_get(dispatch, name)
    if hr != 0:
        return hr, None
    if variant.vt == VT_I4:
        return hr, int(variant.u.intVal)
    if variant.vt == VT_BOOL:
        return hr, 1 if variant.u.boolVal else 0
    return DISP_E_TYPEMISMATCH, None


def _dispatch_get_bool(dispatch: int, name: str) -> tuple[int, bool | None]:
    hr, variant = _dispatch_get(dispatch, name)
    if hr != 0:
        return hr, None
    if variant.vt == VT_BOOL:
        return hr, bool(variant.u.boolVal)
    if variant.vt == VT_I4:
        return hr, bool(variant.u.intVal)
    return DISP_E_TYPEMISMATCH, None


def _dispatch_get_dispatch(dispatch: int, name: str) -> tuple[int, int]:
    hr, variant = _dispatch_get(dispatch, name)
    if hr != 0:
        return hr, 0
    if variant.vt == VT_DISPATCH and variant.u.punkVal:
        return 0, int(variant.u.punkVal)
    if variant.vt == VT_UNKNOWN and variant.u.punkVal:
        unknown = int(variant.u.punkVal)
        hr_qi, dispatch_pointer = _com_query_interface(unknown, _IID_IDISPATCH)
        _com_release(unknown)
        return hr_qi, dispatch_pointer
    return DISP_E_TYPEMISMATCH, 0


def _dispatch_invoke_method(dispatch: int, name: str) -> int:
    dispid = _com_get_dispid(dispatch, name)
    hr, result = _com_invoke(dispatch, dispid, DISPATCH_METHOD)
    _free_variant(result)
    return hr


def _extended_put_variant(extended: int, name: str, variant: _VARIANT) -> int:
    bstr_name = _sys_alloc_string(name)
    if not bstr_name:
        return -2147024882  # E_OUTOFMEMORY
    try:
        hr = _com_call(
            int(extended),
            3,  # IMsRdpExtendedSettings::put_Property(BSTR, VARIANT*)
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.POINTER(_VARIANT)],
            ctypes.c_void_p(bstr_name),
            ctypes.byref(variant),
        )
        return int(hr)
    finally:
        _sys_free_string(bstr_name)


def _extended_put_bool(extended: int, name: str, value: bool) -> int:
    return _extended_put_variant(extended, name, _variant_bool(value))


def _extended_get_bool(extended: int, name: str) -> tuple[int, bool | None]:
    bstr_name = _sys_alloc_string(name)
    if not bstr_name:
        return -2147024882, None
    result = _VARIANT()
    try:
        hr = _com_call(
            int(extended),
            4,  # IMsRdpExtendedSettings::get_Property(BSTR, VARIANT*)
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.POINTER(_VARIANT)],
            ctypes.c_void_p(bstr_name),
            ctypes.byref(result),
        )
    finally:
        _sys_free_string(bstr_name)
    if hr != 0:
        _free_variant(result)
        return int(hr), None
    if result.vt == VT_BOOL:
        return int(hr), bool(result.u.boolVal)
    if result.vt == VT_I4:
        return int(hr), bool(result.u.intVal)
    _free_variant(result)
    return DISP_E_TYPEMISMATCH, None


def _configure_mstscax_control(
    unknown_pointer: int,
    *,
    width: int,
    height: int,
    connect: bool,
) -> dict[str, Any]:
    """Configure an instantiated MsTscAx control via IDispatch + extended settings."""
    info: dict[str, Any] = {
        "server": None,
        "desktop_width": None,
        "desktop_height": None,
        "smart_sizing": None,
        "extended_settings": False,
        "connect_to_child_session": None,
        "connect_called": False,
    }
    hr, dispatch = _com_query_interface(unknown_pointer, _IID_IDISPATCH)
    if hr != 0 or not dispatch:
        raise RuntimeError(
            f"MsTscAx control does not expose IDispatch: {_format_hresult(hr)}"
        )
    try:
        for name, setter, value in (
            ("Server", _dispatch_put_string, "localhost"),
            ("DesktopWidth", _dispatch_put_int, max(200, int(width))),
            ("DesktopHeight", _dispatch_put_int, max(200, int(height))),
        ):
            set_hr = setter(dispatch, name, value)
            if set_hr != 0:
                raise RuntimeError(
                    f"MsTscAx {name} configuration failed: {_format_hresult(set_hr)}"
                )

        get_hr, server = _dispatch_get_string(dispatch, "Server")
        if get_hr == 0:
            info["server"] = server
        get_hr, desktop_width = _dispatch_get_int(dispatch, "DesktopWidth")
        if get_hr == 0:
            info["desktop_width"] = desktop_width
        get_hr, desktop_height = _dispatch_get_int(dispatch, "DesktopHeight")
        if get_hr == 0:
            info["desktop_height"] = desktop_height

        adv_hr = -1
        advanced = 0
        for adv_name in (
            "AdvancedSettings9",
            "AdvancedSettings8",
            "AdvancedSettings7",
            "AdvancedSettings6",
            "AdvancedSettings2",
        ):
            adv_hr, advanced = _dispatch_get_dispatch(dispatch, adv_name)
            if adv_hr == 0 and advanced:
                break
        if adv_hr != 0 or not advanced:
            raise RuntimeError(
                "MsTscAx AdvancedSettings is unavailable: "
                f"{_format_hresult(adv_hr)}"
            )
        try:
            smart_hr = _dispatch_put_bool(advanced, "SmartSizing", True)
            if smart_hr != 0:
                raise RuntimeError(
                    "MsTscAx AdvancedSettings.SmartSizing failed: "
                    f"{_format_hresult(smart_hr)}"
                )
            get_hr, smart_sizing = _dispatch_get_bool(advanced, "SmartSizing")
            if get_hr == 0:
                info["smart_sizing"] = smart_sizing
            credssp_hr = _dispatch_put_bool(advanced, "EnableCredSspSupport", True)
            if credssp_hr == 0:
                info["enable_credssp_support"] = True
        finally:
            _com_release(advanced)

        hr_ext, extended = _com_query_interface(
            unknown_pointer, _IID_IMSRDP_EXTENDED_SETTINGS
        )
        if hr_ext != 0 or not extended:
            raise RuntimeError(
                "MsTscAx control does not expose IMsRdpExtendedSettings "
                f"(ConnectToChildSession): {_format_hresult(hr_ext)}"
            )
        try:
            put_hr = _extended_put_bool(extended, "ConnectToChildSession", True)
            if put_hr != 0:
                raise RuntimeError(
                    "IMsRdpExtendedSettings.put_Property(ConnectToChildSession) "
                    f"failed: {_format_hresult(put_hr)}"
                )
            read_hr, connect_to_child = _extended_get_bool(
                extended, "ConnectToChildSession"
            )
            if read_hr != 0:
                raise RuntimeError(
                    "IMsRdpExtendedSettings.get_Property(ConnectToChildSession) "
                    f"failed: {_format_hresult(read_hr)}"
                )
            if not connect_to_child:
                raise RuntimeError(
                    "ConnectToChildSession property readback was false"
                )
            info["extended_settings"] = True
            info["connect_to_child_session"] = bool(connect_to_child)
        finally:
            _com_release(extended)

        if connect:
            connect_hr = _dispatch_invoke_method(dispatch, "Connect")
            if connect_hr != 0:
                raise RuntimeError(
                    f"MsTscAx Connect() failed: {_format_hresult(connect_hr)}"
                )
            info["connect_called"] = True
    finally:
        _com_release(dispatch)
    return info


def _atl_api() -> Any:
    atl = ctypes.WinDLL("atl", use_last_error=True)
    atl.AtlAxWinInit.argtypes = []
    atl.AtlAxWinInit.restype = ctypes.c_int32
    atl.AtlAxGetControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    atl.AtlAxGetControl.restype = ctypes.c_int32
    return atl


def probe_mstscax_control_creation() -> dict[str, Any]:
    """Probe real AtlAxWin + MsTscAx + extended-settings wiring without Connect().

    Runs on a dedicated STA COM thread, creates an invisible temporary control,
    configures Server/Desktop/SmartSizing/ConnectToChildSession, verifies the
    values through COM readback, and destroys everything cleanly.  It never
    requires child sessions to be enabled and never calls Connect().
    """
    result: dict[str, Any] = {
        "ok": False,
        "prog_id": None,
        "atl_ax_win_init": False,
        "control_created": False,
        "server": None,
        "desktop_width": None,
        "desktop_height": None,
        "smart_sizing": None,
        "extended_settings": False,
        "connect_to_child_session": None,
        "connect_called": False,
        "error": None,
    }
    if sys.platform != "win32":
        result["error"] = "RDP ActiveX COM probe is only available on Windows"
        return result

    try:
        status = vdd.detect_rdp_child_session_support()
    except Exception as exc:
        result["error"] = f"Unable to inspect RDP prerequisites: {exc}"
        return result
    result["prog_id"] = status.prog_id
    if not status.mstscax_present or not status.atl_present or not status.prog_id:
        result["error"] = (
            "RDP ActiveX prerequisites are missing: "
            f"{status.note}"
        )
        return result

    prog_id = str(status.prog_id)
    done = threading.Event()

    def worker() -> None:
        com_initialized = False
        hwnd_host = 0
        hwnd_ax = 0
        unknown: ctypes.c_void_p | None = None
        try:
            ole32 = ctypes.WinDLL("ole32", use_last_error=True)
            ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            ole32.CoInitializeEx.restype = ctypes.c_int32
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None
            hr_init = ole32.CoInitializeEx(None, 0x2)
            if hr_init not in (0, 1):
                raise RuntimeError(
                    f"CoInitializeEx(STA) failed: {_format_hresult(hr_init)}"
                )
            com_initialized = True
            ensure_dpi_aware()

            atl = _atl_api()
            if not atl.AtlAxWinInit():
                raise RuntimeError("AtlAxWinInit failed")
            result["atl_ax_win_init"] = True

            from . import pip as pip_module

            runtime = pip_module._get_win32()
            user32 = runtime.user32
            kernel32 = runtime.kernel32
            module = kernel32.GetModuleHandleW(None)

            hwnd_host = int(
                user32.CreateWindowExW(
                    0,
                    RDP_PROBE_HOST_CLASS,
                    "Freefall RDP Probe Host",
                    WS_POPUP,
                    0,
                    0,
                    RDP_PROBE_WIDTH,
                    RDP_PROBE_HEIGHT,
                    None,
                    None,
                    module,
                    None,
                )
                or 0
            )
            if not hwnd_host:
                raise OSError(
                    ctypes.get_last_error(), "CreateWindowExW probe host failed"
                )

            hwnd_ax = int(
                user32.CreateWindowExW(
                    0,
                    RDP_AX_WINDOW_CLASS,
                    prog_id,
                    WS_CHILD | WS_VISIBLE,
                    0,
                    0,
                    RDP_PROBE_WIDTH,
                    RDP_PROBE_HEIGHT,
                    ctypes.c_void_p(hwnd_host),
                    None,
                    module,
                    None,
                )
                or 0
            )
            if not hwnd_ax:
                raise OSError(
                    ctypes.get_last_error(), "CreateWindowExW AtlAxWin failed"
                )

            unknown = ctypes.c_void_p()
            hr_get = atl.AtlAxGetControl(
                ctypes.c_void_p(hwnd_ax), ctypes.byref(unknown)
            )
            if hr_get != 0 or not unknown.value:
                raise RuntimeError(
                    f"AtlAxGetControl failed: {_format_hresult(hr_get)}"
                )
            result["control_created"] = True

            info = _configure_mstscax_control(
                int(unknown.value),
                width=RDP_PROBE_WIDTH,
                height=RDP_PROBE_HEIGHT,
                connect=False,
            )
            result.update(info)
            if (
                info.get("server") != "localhost"
                or info.get("desktop_width") != RDP_PROBE_WIDTH
                or info.get("desktop_height") != RDP_PROBE_HEIGHT
                or info.get("smart_sizing") is not True
                or info.get("extended_settings") is not True
                or info.get("connect_to_child_session") is not True
            ):
                raise RuntimeError(
                    "MsTscAx configuration readback did not match expected values"
                )
            result["ok"] = True
        except Exception as exc:
            result["ok"] = False
            result["error"] = str(exc)
        finally:
            if unknown is not None and unknown.value:
                _com_release(int(unknown.value))
            try:
                from . import pip as pip_module

                runtime = pip_module._get_win32()
                if hwnd_ax:
                    runtime.user32.DestroyWindow(ctypes.c_void_p(hwnd_ax))
                if hwnd_host:
                    runtime.user32.DestroyWindow(ctypes.c_void_p(hwnd_host))
            except Exception:
                pass
            if com_initialized:
                try:
                    ole32.CoUninitialize()
                except Exception:
                    pass
            done.set()

    thread = threading.Thread(
        target=worker, name="FreefallRdpComProbeWorker", daemon=True
    )
    thread.start()
    if not done.wait(10.0):
        result["error"] = "timed out while probing MsTscAx ActiveX control"
        return result
    return result


def compute_rdp_footer_layout(
    client_w: int, client_h: int
) -> dict[str, tuple[int, int, int, int]]:
    """Return footer, live-dot, badge and Close-button rectangles."""
    cw = max(0, int(client_w))
    ch = max(0, int(client_h))
    footer_h = min(RDP_FOOTER_HEIGHT, ch)
    footer_top = ch - footer_h
    footer = (0, footer_top, cw, ch)

    dot_size = min(8, max(2, footer_h - 8)) if footer_h >= 12 else 0
    dot_left = min(10, max(0, cw))
    dot_top = footer_top + max(0, (footer_h - dot_size) // 2)
    dot = (dot_left, dot_top, dot_left + dot_size, dot_top + dot_size)

    close_h = min(26, max(0, footer_h - 12))
    close_w = min(54, max(0, cw - 16))
    close_right = max(0, cw - 8)
    close_left = max(0, close_right - close_w)
    close_top = footer_top + max(0, (footer_h - close_h) // 2)
    btn_close = (close_left, close_top, close_right, close_top + close_h)

    badge_left = min(cw, dot[2] + 6) if dot_size else min(10, cw)
    badge_right = max(badge_left, close_left - 8)
    badge = (badge_left, footer_top, badge_right, ch)
    return {"footer": footer, "dot": dot, "badge": badge, "btn_close": btn_close}


def _get_win32_runtime() -> Any:
    from . import pip as pip_module

    return pip_module._get_win32()


def _hwnd_value(hwnd: int | None) -> ctypes.c_void_p | None:
    return ctypes.c_void_p(int(hwnd)) if hwnd else None


_RDP_WINDOW_CLASS_LOCK = threading.Lock()
_RDP_WINDOW_CLASS_REGISTERED = False
_RDP_WNDPROC_REF: Any = None
_RDP_BG_BRUSH: Any = None
_RDP_HWND_INSTANCES: dict[int, "RdpChildSessionWindow"] = {}
_RDP_HWND_INSTANCES_LOCK = threading.RLock()


def _dispatch_rdp_window_message(
    runtime: Any, hwnd: Any, msg: int, wparam: int, lparam: int
) -> int:
    key = int(hwnd) if hwnd else 0
    try:
        with _RDP_HWND_INSTANCES_LOCK:
            instance = _RDP_HWND_INSTANCES.get(key)
        if instance is not None:
            handled, result = instance._handle_window_message(
                key, int(msg), int(wparam), int(lparam)
            )
            if handled:
                return int(result)
    except Exception:
        pass
    return int(runtime.user32.DefWindowProcW(hwnd, msg, wparam, lparam))


def _ensure_rdp_window_class(runtime: Any) -> None:
    global _RDP_WINDOW_CLASS_REGISTERED, _RDP_WNDPROC_REF, _RDP_BG_BRUSH
    if _RDP_WINDOW_CLASS_REGISTERED:
        return
    with _RDP_WINDOW_CLASS_LOCK:
        if _RDP_WINDOW_CLASS_REGISTERED:
            return
        from . import pip as pip_module

        def window_proc(hwnd, msg, wparam, lparam):
            return _dispatch_rdp_window_message(runtime, hwnd, msg, wparam, lparam)

        _RDP_WNDPROC_REF = runtime.WNDPROC(window_proc)
        if not _RDP_BG_BRUSH:
            _RDP_BG_BRUSH = runtime.gdi32.CreateSolidBrush(
                pip_module.PIP_COLOR_FOOTER
            )
        wc = runtime.WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(runtime.WNDCLASSEXW)
        wc.style = 0
        wc.lpfnWndProc = _RDP_WNDPROC_REF
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        wc.hInstance = runtime.kernel32.GetModuleHandleW(None)
        wc.hIcon = None
        wc.hCursor = runtime.user32.LoadCursorW(
            None, ctypes.c_void_p(IDC_ARROW)
        )
        wc.hbrBackground = _RDP_BG_BRUSH
        wc.lpszMenuName = None
        wc.lpszClassName = RDP_CLASS_NAME
        wc.hIconSm = None
        atom = runtime.user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            error = ctypes.get_last_error()
            if error != ERROR_CLASS_ALREADY_EXISTS:
                raise OSError(error, "RegisterClassExW failed")
        _RDP_WINDOW_CLASS_REGISTERED = True


class RdpChildSessionWindow:
    """Hosts a local loopback RDP child session in a Freefall PiP window."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._hwnd: int | None = None
        self._child_hwnd: int | None = None
        self._open = False
        self._close_requested = False
        self._ready_event = threading.Event()
        self._closed_event = threading.Event()
        self._initial_error: str | None = None
        self._last_error: str | None = None
        self._title = RDP_DEFAULT_TITLE
        self._width = RDP_DEFAULT_WIDTH
        self._height = RDP_DEFAULT_HEIGHT
        self._prog_id: str | None = None
        self._child_session_id: int | None = None
        self._hover_close = False
        self._mouse_tracking = False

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
    def child_hwnd(self) -> int | None:
        with self._lock:
            return self._child_hwnd

    @property
    def child_session_id(self) -> int | None:
        with self._lock:
            return self._child_session_id

    @property
    def prog_id(self) -> str | None:
        with self._lock:
            return self._prog_id

    @property
    def title(self) -> str:
        with self._lock:
            return self._title

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def open(
        self,
        width: int = RDP_DEFAULT_WIDTH,
        height: int = RDP_DEFAULT_HEIGHT,
        title: str = RDP_DEFAULT_TITLE,
    ) -> bool:
        """Open the RDP child-session PiP window on a dedicated STA thread."""
        if sys.platform != "win32":
            raise RuntimeError(
                "RdpChildSessionWindow requires Windows Pro/Enterprise with "
                "explicitly enabled RDP child sessions"
            )
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")

        status = vdd.detect_rdp_child_session_support()
        if not status.child_sessions_enabled:
            raise RuntimeError(
                "RDP child sessions are disabled; run "
                r".\scripts\setup-rdp-pip.ps1 -Enable"
                " in an elevated PowerShell (Freefall never enables them automatically)"
            )
        if not status.ready:
            raise RuntimeError(
                "RDP child-session prerequisites are not ready: " + status.note
            )
        prog_id = status.prog_id
        assert prog_id is not None
        title_text = str(title or RDP_DEFAULT_TITLE)

        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            self.close()

        with self._lock:
            self._initial_error = None
            self._last_error = None
            self._ready_event.clear()
            self._closed_event.clear()
            self._open = False
            self._close_requested = False
            self._hwnd = None
            self._child_hwnd = None
            self._hover_close = False
            self._mouse_tracking = False
            self._title = title_text
            self._width = width
            self._height = height
            self._prog_id = prog_id
            self._child_session_id = status.child_session_id
            thread = threading.Thread(
                target=self._thread_main,
                args=(width, height, title_text, prog_id, status.child_session_id),
                name="FreefallBrainRdpPiP",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        if not self._ready_event.wait(10.0):
            with self._lock:
                self._close_requested = True
                hwnd = self._hwnd
            if hwnd:
                try:
                    _get_win32_runtime().user32.PostMessageW(
                        _hwnd_value(hwnd), WM_CLOSE, 0, 0
                    )
                except Exception:
                    pass
            thread.join(timeout=2.0)
            raise RuntimeError("timed out waiting for RDP child PiP window")

        with self._lock:
            error = self._initial_error
            opened = self._open and self._hwnd is not None
        if error or not opened:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)
            raise RuntimeError(error or "failed to create RDP child PiP window")
        return True

    def close(self) -> None:
        """Close the RDP child PiP window and its COM thread cleanly."""
        with self._lock:
            thread = self._thread
            hwnd = self._hwnd
            self._close_requested = True
            already_closed = thread is None and hwnd is None and not self._open
        if already_closed:
            return
        on_ui_thread = thread is not None and thread is threading.current_thread()
        if hwnd and sys.platform == "win32":
            try:
                _get_win32_runtime().user32.PostMessageW(
                    _hwnd_value(hwnd), WM_CLOSE, 0, 0
                )
            except Exception:
                pass
        if thread is not None and not on_ui_thread:
            thread.join(timeout=5.0)
            if thread.is_alive() and hwnd and sys.platform == "win32":
                try:
                    _get_win32_runtime().user32.PostMessageW(
                        _hwnd_value(hwnd), WM_CLOSE, 0, 0
                    )
                except Exception:
                    pass
                thread.join(timeout=2.0)
        with self._lock:
            if thread is not None and not thread.is_alive() and self._thread is thread:
                self._thread = None
            if thread is None or not thread.is_alive():
                self._open = False
                self._hwnd = None
                self._child_hwnd = None
            self._close_requested = False

    def _thread_main(
        self,
        width: int,
        height: int,
        title: str,
        prog_id: str,
        initial_child_session_id: int | None,
    ) -> None:
        com_initialized = False
        hwnd_int = 0
        child_int = 0
        unknown: ctypes.c_void_p | None = None
        try:
            ole32 = ctypes.WinDLL("ole32", use_last_error=True)
            ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            ole32.CoInitializeEx.restype = ctypes.c_int32
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None
            hr_init = ole32.CoInitializeEx(None, 0x2)
            if hr_init not in (0, 1):
                raise RuntimeError(
                    f"CoInitializeEx(STA) failed: {_format_hresult(hr_init)}"
                )
            com_initialized = True
            ensure_dpi_aware()

            atl = _atl_api()
            if not atl.AtlAxWinInit():
                raise RuntimeError("AtlAxWinInit failed")

            from . import pip as pip_module

            runtime = pip_module._get_win32()
            _ensure_rdp_window_class(runtime)
            user32 = runtime.user32

            style = WS_CAPTION | WS_SYSMENU | WS_THICKFRAME
            exstyle = WS_EX_TOPMOST | WS_EX_TOOLWINDOW

            frame = pip_module._RECT(0, 0, int(width), int(height))
            if not user32.AdjustWindowRectEx(
                ctypes.byref(frame), style, 0, exstyle
            ):
                raise OSError(ctypes.get_last_error(), "AdjustWindowRectEx failed")
            outer_w = max(1, int(frame.right - frame.left))
            outer_h = max(1, int(frame.bottom - frame.top))

            work = pip_module._RECT()
            if user32.SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                ctypes.cast(ctypes.byref(work), ctypes.c_void_p),
                0,
            ):
                work_left, work_top = int(work.left), int(work.top)
                work_right, work_bottom = int(work.right), int(work.bottom)
            else:
                work_left, work_top = 0, 0
                work_right = int(user32.GetSystemMetrics(0)) or 1920
                work_bottom = int(user32.GetSystemMetrics(1)) or 1080

            margin = 16
            work_w = max(1, work_right - work_left)
            work_h = max(1, work_bottom - work_top)
            outer_w = min(outer_w, max(160, work_w - 2 * margin))
            outer_h = min(outer_h, max(140, work_h - 2 * margin))
            x = max(work_left + margin, work_right - margin - outer_w)
            y = max(work_top + margin, work_bottom - margin - outer_h)

            module = runtime.kernel32.GetModuleHandleW(None)
            hwnd = user32.CreateWindowExW(
                exstyle,
                RDP_CLASS_NAME,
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
            pip_module._apply_dwm_window_attributes(runtime, hwnd_int)
            with _RDP_HWND_INSTANCES_LOCK:
                _RDP_HWND_INSTANCES[hwnd_int] = self
            with self._lock:
                if self._close_requested:
                    raise RuntimeError("RDP child PiP closed while opening")
                self._hwnd = hwnd_int
                self._title = title

            client = pip_module._RECT()
            if user32.GetClientRect(ctypes.c_void_p(hwnd_int), ctypes.byref(client)):
                client_w = max(1, int(client.right - client.left))
                client_h = max(1, int(client.bottom - client.top))
            else:
                client_w, client_h = width, height
            control_h = max(1, client_h - RDP_FOOTER_HEIGHT)

            child = user32.CreateWindowExW(
                0,
                RDP_AX_WINDOW_CLASS,
                prog_id,
                WS_CHILD | WS_VISIBLE,
                0,
                0,
                client_w,
                control_h,
                ctypes.c_void_p(hwnd_int),
                None,
                module,
                None,
            )
            if not child:
                raise OSError(
                    ctypes.get_last_error(),
                    "failed to create AtlAxWin RDP control host",
                )
            child_int = int(child)
            with self._lock:
                self._child_hwnd = child_int

            unknown = ctypes.c_void_p()
            hr_get = atl.AtlAxGetControl(
                ctypes.c_void_p(child_int), ctypes.byref(unknown)
            )
            if hr_get != 0 or not unknown.value:
                raise RuntimeError(
                    f"AtlAxGetControl failed: {_format_hresult(hr_get)}"
                )
            _configure_mstscax_control(
                int(unknown.value),
                width=client_w,
                height=control_h,
                connect=True,
            )
            _com_release(int(unknown.value))
            unknown = None

            refreshed_child_id = vdd._query_wts_child_session_id()
            with self._lock:
                if refreshed_child_id is not None:
                    self._child_session_id = refreshed_child_id
                elif initial_child_session_id is not None:
                    self._child_session_id = initial_child_session_id

            user32.SetWindowPos(
                ctypes.c_void_p(hwnd_int),
                ctypes.c_void_p(-1),  # HWND_TOPMOST
                x,
                y,
                outer_w,
                outer_h,
                SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            )
            user32.ShowWindow(
                ctypes.c_void_p(hwnd_int), SW_SHOWNOACTIVATE
            )
            user32.UpdateWindow(ctypes.c_void_p(hwnd_int))
            with self._lock:
                self._open = True
            self._ready_event.set()

            msg = pip_module._MSG()
            while True:
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            with self._lock:
                self._initial_error = str(exc)
                self._last_error = str(exc)
            if not self._ready_event.is_set():
                self._ready_event.set()
        finally:
            if unknown is not None and unknown.value:
                _com_release(int(unknown.value))
            try:
                from . import pip as pip_module

                runtime = pip_module._get_win32()
                if hwnd_int:
                    if runtime.user32.IsWindow(ctypes.c_void_p(hwnd_int)):
                        runtime.user32.DestroyWindow(ctypes.c_void_p(hwnd_int))
            except Exception:
                pass
            if hwnd_int:
                with _RDP_HWND_INSTANCES_LOCK:
                    _RDP_HWND_INSTANCES.pop(hwnd_int, None)
            with self._lock:
                self._open = False
                self._hwnd = None
                self._child_hwnd = None
                self._hover_close = False
                self._mouse_tracking = False
                if self._thread is threading.current_thread():
                    self._thread = None
            if com_initialized:
                try:
                    ole32.CoUninitialize()
                except Exception:
                    pass
            self._closed_event.set()
            self._ready_event.set()

    def _handle_window_message(
        self, hwnd: int, msg: int, wparam: int, lparam: int
    ) -> tuple[bool, int]:
        if msg == WM_SIZE:
            self._layout_child(hwnd)
            self._invalidate_client(hwnd)
            return True, 0
        if msg == WM_PAINT:
            self._paint_window(hwnd)
            return True, 0
        if msg == WM_ERASEBKGND:
            return True, self._erase_background(hwnd, wparam)
        if msg == WM_MOUSEMOVE:
            self._handle_mouse_move(hwnd, lparam)
            return True, 0
        if msg == WM_MOUSELEAVE:
            self._mouse_tracking = False
            if self._hover_close:
                self._hover_close = False
                self._invalidate_client(hwnd)
            return True, 0
        if msg == WM_LBUTTONUP:
            if self._hit_test_close(hwnd, lparam):
                self._destroy_from_ui_thread(hwnd)
            return True, 0
        if msg == WM_CLOSE:
            self._destroy_from_ui_thread(hwnd)
            return True, 0
        if msg == WM_DESTROY:
            with _RDP_HWND_INSTANCES_LOCK:
                _RDP_HWND_INSTANCES.pop(int(hwnd), None)
            try:
                runtime = _get_win32_runtime()
                runtime.user32.PostQuitMessage(0)
            except Exception:
                pass
            return True, 0
        return False, 0

    def _destroy_from_ui_thread(self, hwnd: int) -> None:
        try:
            runtime = _get_win32_runtime()
            handle = ctypes.c_void_p(int(hwnd))
            if runtime.user32.IsWindow(handle):
                runtime.user32.DestroyWindow(handle)
            else:
                runtime.user32.PostQuitMessage(0)
        except Exception:
            pass

    def _layout_child(self, hwnd: int) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            child = self._child_hwnd
        if not child:
            return
        try:
            runtime = _get_win32_runtime()
            from . import pip as pip_module

            client = pip_module._RECT()
            if not runtime.user32.GetClientRect(
                ctypes.c_void_p(int(hwnd)), ctypes.byref(client)
            ):
                return
            cw = max(1, int(client.right - client.left))
            ch = max(1, int(client.bottom - client.top))
            control_h = max(0, ch - RDP_FOOTER_HEIGHT)
            if control_h <= 0:
                return
            runtime.user32.SetWindowPos(
                ctypes.c_void_p(int(child)),
                None,
                0,
                0,
                cw,
                control_h,
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        except Exception:
            pass

    def _client_size(self, hwnd: int) -> tuple[int, int]:
        try:
            runtime = _get_win32_runtime()
            from . import pip as pip_module

            client = pip_module._RECT()
            if runtime.user32.GetClientRect(
                ctypes.c_void_p(int(hwnd)), ctypes.byref(client)
            ):
                return (
                    max(0, int(client.right - client.left)),
                    max(0, int(client.bottom - client.top)),
                )
        except Exception:
            pass
        return (0, 0)

    def _invalidate_client(self, hwnd: int) -> None:
        if sys.platform != "win32":
            return
        try:
            runtime = _get_win32_runtime()
            runtime.user32.InvalidateRect(ctypes.c_void_p(int(hwnd)), None, 0)
        except Exception:
            pass

    def _hit_test_close(self, hwnd: int, lparam: int) -> bool:
        if sys.platform != "win32":
            return False
        try:
            from . import pip as pip_module

            x, y = pip_module._client_point_from_lparam(lparam)
            cw, ch = self._client_size(hwnd)
            layout = compute_rdp_footer_layout(cw, ch)
            return pip_module._point_in_rect(x, y, layout["btn_close"])
        except Exception:
            return False

    def _handle_mouse_move(self, hwnd: int, lparam: int) -> None:
        if sys.platform != "win32":
            return
        try:
            from . import pip as pip_module

            x, y = pip_module._client_point_from_lparam(lparam)
            cw, ch = self._client_size(hwnd)
            layout = compute_rdp_footer_layout(cw, ch)
            hover = pip_module._point_in_rect(x, y, layout["btn_close"])
            changed = hover != self._hover_close
            self._hover_close = hover
            if changed:
                self._invalidate_client(hwnd)
            if not self._mouse_tracking:
                self._mouse_tracking = True
                track = pip_module._TRACKMOUSEEVENT()
                track.cbSize = ctypes.sizeof(pip_module._TRACKMOUSEEVENT)
                track.dwFlags = TME_LEAVE
                track.hwndTrack = ctypes.c_void_p(int(hwnd))
                track.dwHoverTime = 0
                _get_win32_runtime().user32.TrackMouseEvent(ctypes.byref(track))
        except Exception:
            pass

    def _erase_background(self, hwnd: int, wparam: int) -> int:
        if sys.platform != "win32":
            return 0
        try:
            from . import pip as pip_module

            runtime = _get_win32_runtime()
            gdi = runtime.gdi32
            if not wparam:
                return 0
            hdc = ctypes.c_void_p(int(wparam))
            client = pip_module._RECT()
            if not runtime.user32.GetClientRect(
                ctypes.c_void_p(int(hwnd)), ctypes.byref(client)
            ):
                return 0
            brush = gdi.CreateSolidBrush(pip_module.PIP_COLOR_FOOTER)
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
            from . import pip as pip_module

            runtime = _get_win32_runtime()
        except Exception:
            return
        gdi = getattr(runtime, "gdi32", None)
        if gdi is None:
            return
        u = runtime.user32
        paint = pip_module._PAINTSTRUCT()
        hdc = u.BeginPaint(ctypes.c_void_p(int(hwnd)), ctypes.byref(paint))
        if not hdc:
            return
        created: list[Any] = []
        old_font: Any = None
        try:
            client = pip_module._RECT()
            if not u.GetClientRect(
                ctypes.c_void_p(int(hwnd)), ctypes.byref(client)
            ):
                return
            cw = max(0, int(client.right - client.left))
            ch = max(0, int(client.bottom - client.top))
            if cw <= 0 or ch <= 0:
                return
            layout = compute_rdp_footer_layout(cw, ch)
            footer = layout["footer"]
            footer_top = footer[1]
            footer_bottom = footer[3]
            footer_h = max(0, footer_bottom - footer_top)

            def make_brush(color: int) -> Any:
                handle = gdi.CreateSolidBrush(color)
                created.append(handle)
                return handle

            background_brush = make_brush(pip_module.PIP_COLOR_FOOTER)
            hairline_brush = make_brush(pip_module.PIP_COLOR_HAIRLINE)
            hover_brush = make_brush(pip_module.PIP_COLOR_HOVER)
            close_brush = make_brush(pip_module.PIP_COLOR_CLOSE_HOVER)
            dot_brush = make_brush(pip_module.PIP_COLOR_LIVE_DOT)
            null_pen = gdi.GetStockObject(GDI_NULL_PEN)

            u.FillRect(
                hdc,
                ctypes.byref(pip_module._RECT(0, 0, cw, ch)),
                background_brush,
            )
            if footer[2] > footer[0] and footer[3] > footer[1]:
                u.FillRect(
                    hdc, ctypes.byref(pip_module._RECT(*footer)), background_brush
                )
            if cw > 0 and footer_top < ch:
                u.FillRect(
                    hdc,
                    ctypes.byref(
                        pip_module._RECT(0, footer_top, cw, footer_top + 1)
                    ),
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

            def draw_round_rect(
                rect: tuple[int, int, int, int], fill: Any, ellipse: int
            ) -> None:
                left, top, right, bottom = rect
                if right <= left or bottom <= top:
                    return
                if right - left <= 2 or bottom - top <= 2:
                    u.FillRect(
                        hdc,
                        ctypes.byref(pip_module._RECT(left, top, right, bottom)),
                        fill,
                    )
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
                size = pip_module._SIZE()
                if gdi.GetTextExtentPoint32W(
                    hdc, text, len(text), ctypes.byref(size)
                ):
                    return max(0, int(size.cx))
                return len(text) * 7

            def draw_text(
                rect: tuple[int, int, int, int],
                text: str,
                color: int,
                flags: int,
            ) -> None:
                left, top, right, bottom = rect
                if right <= left or bottom <= top or not text:
                    return
                text_rect = pip_module._RECT(left, top, right, bottom)
                gdi.SetTextColor(hdc, color)
                u.DrawTextW(
                    hdc, text, len(text), ctypes.byref(text_rect), flags
                )

            dot = layout["dot"]
            if dot[2] > dot[0] and dot[3] > dot[1]:
                old_brush = gdi.SelectObject(hdc, dot_brush)
                old_pen = gdi.SelectObject(hdc, null_pen)
                try:
                    gdi.Ellipse(hdc, dot[0], dot[1], dot[2], dot[3])
                finally:
                    gdi.SelectObject(hdc, old_pen)
                    gdi.SelectObject(hdc, old_brush)

            close_rect = layout["btn_close"]
            badge_area = layout["badge"]
            pill_h = min(22, max(0, footer_h - 12))
            cursor_x = badge_area[0]
            if pill_h >= 12 and badge_area[2] - cursor_x >= 28:
                text_width = measure_text(RDP_BADGE_TEXT)
                pill_w = max(
                    20, min(text_width + 16, badge_area[2] - cursor_x)
                )
                pill_left = cursor_x
                pill_right = pill_left + pill_w
                pill_top = footer_top + (footer_h - pill_h) // 2
                pill_rect = (pill_left, pill_top, pill_right, pill_top + pill_h)
                draw_round_rect(pill_rect, hairline_brush, min(12, pill_h))
                draw_text(
                    pill_rect,
                    RDP_BADGE_TEXT,
                    pip_module.PIP_COLOR_TEXT_SECONDARY,
                    DT_CENTER
                    | DT_VCENTER
                    | DT_SINGLELINE
                    | DT_END_ELLIPSIS
                    | DT_NOPREFIX,
                )
                cursor_x = pill_right + 8

            if close_rect[0] - cursor_x >= 16:
                title = self._title
                prefix = "Freefall PiP \u00b7 "
                if title.startswith(prefix):
                    title = title[len(prefix) :].strip()
                draw_text(
                    (cursor_x, footer_top + 4, close_rect[0] - 8, footer_bottom - 4),
                    title or RDP_DEFAULT_TITLE,
                    pip_module.PIP_COLOR_TEXT_PRIMARY,
                    DT_VCENTER
                    | DT_SINGLELINE
                    | DT_END_ELLIPSIS
                    | DT_NOPREFIX,
                )

            if close_rect[2] > close_rect[0] and close_rect[3] > close_rect[1]:
                fill = close_brush if self._hover_close else hairline_brush
                ellipse = max(
                    2,
                    min(
                        12,
                        min(
                            close_rect[2] - close_rect[0],
                            close_rect[3] - close_rect[1],
                        ),
                    ),
                )
                draw_round_rect(close_rect, fill, ellipse)
                draw_text(
                    close_rect,
                    "Close",
                    pip_module.PIP_COLOR_TEXT_PRIMARY,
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
                u.EndPaint(ctypes.c_void_p(int(hwnd)), ctypes.byref(paint))
            except Exception:
                pass
