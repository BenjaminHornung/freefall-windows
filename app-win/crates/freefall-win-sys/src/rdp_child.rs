//! Windows RDP loopback child-session Picture-in-Picture host.
//!
//! On Windows this module hosts the Microsoft Terminal Services ActiveX
//! control (`MsTscAx.MsTscAx.*`) inside an ATL `AtlAxWin` child window and
//! connects it to the local loopback child session through
//! `IMsRdpExtendedSettings::ConnectToChildSession`. The host window uses the
//! Freefall dark Windows 11 chrome matching `pip_window.rs`.
//!
//! Child sessions are an explicit, administrator-enabled Windows
//! Pro/Enterprise feature. This module only probes readiness read-only and
//! never enables child sessions, edits the registry or bypasses UAC/lock
//! screen prompts.
//!
//! On non-Windows platforms a small in-memory stub keeps CI builds and unit
//! tests green.

use serde::{Deserialize, Serialize};

/// Candidate RDP ActiveX ProgIDs in newest-first order.
pub(crate) const MSTSCAX_PROG_IDS: [&str; 6] = [
    "MsTscAx.MsTscAx.13",
    "MsTscAx.MsTscAx.12",
    "MsTscAx.MsTscAx.11",
    "MsTscAx.MsTscAx.10",
    "MsTscAx.MsTscAx.9",
    "MsTscAx.MsTscAx.8",
];

/// Default window title when no caller title is supplied.
pub const DEFAULT_RDP_CHILD_TITLE: &str = "Freefall · RDP Child";
/// Footer badge shown in the hosted RDP child PiP window.
pub const RDP_CHILD_BADGE: &str = "PiP · RDP Child";
/// Height of the interactive footer bar in client pixels (matches DWM PiP).
pub const RDP_CHILD_FOOTER_HEIGHT: i32 = crate::pip_window::FOOTER_HEIGHT;

/// Read-only snapshot of Windows RDP child-session readiness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WtsChildSessionProbe {
    pub mstscax_present: bool,
    pub atl_present: bool,
    pub child_sessions_enabled: Option<bool>,
    pub active_child_session_id: Option<u32>,
    pub prog_id: Option<String>,
}

/// Information about the active hosted RDP child PiP window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdpChildHandleInfo {
    pub hwnd: isize,
    pub child_session_id: Option<u32>,
    pub prog_id: String,
    pub width: i32,
    pub height: i32,
    pub title: String,
}

/// Client-space layout of the hosted RDP child PiP window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdpChildLayout {
    pub footer_rect: [i32; 4],
    pub btn_close: [i32; 4],
}

/// Computes the footer and Close button rectangles for a client size.
pub fn compute_rdp_child_layout(client_w: i32, client_h: i32) -> RdpChildLayout {
    let cw = client_w.max(0);
    let ch = client_h.max(0);
    let footer_top = ch.saturating_sub(RDP_CHILD_FOOTER_HEIGHT).max(0);
    let footer_rect = [0, footer_top, cw, ch];

    let footer_h = ch - footer_top;
    let button_h = 24.min(footer_h).max(0);
    let button_top = footer_top + (footer_h - button_h) / 2;
    let button_w = 56.min(cw);
    let right = cw.saturating_sub(8).max(0);
    let left = right.saturating_sub(button_w).max(0);
    let btn_close = [left, button_top, right, button_top + button_h];

    RdpChildLayout {
        footer_rect,
        btn_close,
    }
}

/// Clamps requested window dimensions to usable RDP desktop sizes.
pub fn clamp_rdp_child_size(width: i32, height: i32) -> (i32, i32) {
    (width.clamp(480, 3840), height.clamp(320, 2160))
}

/// Pure in-memory lifecycle model used by the non-Windows stub and tests.
#[cfg(any(not(windows), test))]
#[derive(Debug, Clone)]
pub(crate) struct RdpChildStubState {
    open: bool,
    hwnd: Option<isize>,
    child_session_id: Option<u32>,
    prog_id: String,
    width: i32,
    height: i32,
    title: String,
}

#[cfg(any(not(windows), test))]
impl RdpChildStubState {
    pub(crate) fn new() -> Self {
        Self {
            open: false,
            hwnd: None,
            child_session_id: None,
            prog_id: MSTSCAX_PROG_IDS[3].to_string(),
            width: 0,
            height: 0,
            title: String::new(),
        }
    }

    pub(crate) fn open(&mut self, width: i32, height: i32, title: &str) -> RdpChildHandleInfo {
        let (width, height) = clamp_rdp_child_size(width, height);
        let hwnd = self.hwnd.unwrap_or(0x1000);
        let title = if title.trim().is_empty() {
            DEFAULT_RDP_CHILD_TITLE.to_string()
        } else {
            title.trim().to_string()
        };
        self.open = true;
        self.hwnd = Some(hwnd);
        self.width = width;
        self.height = height;
        self.title = title.clone();
        RdpChildHandleInfo {
            hwnd,
            child_session_id: self.child_session_id,
            prog_id: self.prog_id.clone(),
            width,
            height,
            title,
        }
    }

    pub(crate) fn close(&mut self) -> bool {
        let was_open = self.open;
        self.open = false;
        self.child_session_id = None;
        was_open
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open
    }

    pub(crate) fn active_hwnd(&self) -> Option<isize> {
        if self.open {
            self.hwnd
        } else {
            None
        }
    }
}

#[cfg(windows)]
mod win_impl {
    use super::*;
    use std::cell::RefCell;
    use std::ffi::OsStr;
    use std::mem::{size_of, size_of_val};
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::ptr;
    use std::sync::mpsc::{self, SyncSender};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use anyhow::{anyhow, bail, Context, Result};
    use windows::core::{w, IUnknown, Interface, BSTR, GUID, PCSTR, PCWSTR, VARIANT};
    use windows::Win32::Foundation::{
        FreeLibrary, GetLastError, COLORREF, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HMODULE, HWND,
        LPARAM, LRESULT, RECT, WPARAM,
    };
    use windows::Win32::Graphics::Dwm::{
        DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR,
        DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW,
        CreateSolidBrush, DeleteDC, DeleteObject, DrawTextW, Ellipse, EndPaint, FillRect,
        GetStockObject, GetTextExtentPoint32W, InvalidateRect, RoundRect, SelectObject, SetBkMode,
        SetTextColor, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH,
        DRAW_TEXT_FORMAT, DT_CENTER, DT_END_ELLIPSIS, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER,
        FF_DONTCARE, FW_NORMAL, HBRUSH, HDC, HFONT, HGDIOBJ, NULL_PEN, OUT_DEFAULT_PRECIS,
        PAINTSTRUCT, SRCCOPY, TRANSPARENT,
    };
    use windows::Win32::System::Com::{
        CLSIDFromProgID, CoCreateInstance, CoInitializeEx, CoUninitialize, IDispatch,
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, DISPATCH_METHOD, DISPATCH_PROPERTYGET,
        DISPATCH_PROPERTYPUT, DISPPARAMS,
    };
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
    use windows::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, HKEY, HKEY_CLASSES_ROOT, KEY_READ,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
        GetClientRect, GetMessageW, IsWindow, LoadCursorW, PostMessageW, PostQuitMessage,
        RegisterClassExW, SendMessageW, SetWindowPos, ShowWindow, TranslateMessage, HWND_TOPMOST,
        IDC_ARROW, MSG, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW,
        SW_HIDE, SW_SHOWNOACTIVATE, WINDOW_EX_STYLE, WM_CLOSE, WM_DESTROY, WM_ERASEBKGND,
        WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_SIZE, WNDCLASSEXW, WS_CHILD, WS_CLIPCHILDREN,
        WS_CLIPSIBLINGS, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
    };

    // Explicit disconnect + destroy message sent only by `close_rdp_child()`
    // (workspace close / shutdown). Ordinary `WM_CLOSE` (clicking X / Close)
    // hides the viewer window instead so the authenticated Windows Child
    // Session stays alive across PiP close/reopen with a single login.
    const WM_APP_FORCE_CLOSE: u32 = 0x800B;

    const IID_IMSRDP_EXTENDED_SETTINGS: GUID = GUID::from_values(
        0x302D8188,
        0x0052,
        0x4807,
        [0x80, 0x6A, 0x36, 0x2B, 0x62, 0x8F, 0x9A, 0xC5],
    );
    const DISPID_PROPERTYPUT: i32 = -3;
    const LOCALE_USER_DEFAULT: u32 = 0x0400;
    // IMsRdpExtendedSettings derives from IUnknown (verified against the
    // mstscax.dll type library): slots 0..=2 are IUnknown, slot 3 is
    // put_Property and slot 4 is get_Property.
    const EXTENDED_SETTINGS_PUT_PROPERTY_SLOT: usize = 3;
    // The windows crate exposes WM_MOUSELEAVE under Win32_UI_Controls, which is
    // not enabled for this crate; the message id is stable since Windows 2000.
    const WM_MOUSELEAVE: u32 = 0x02A3;

    // Freefall design tokens stored in Win32 COLORREF (0x00BBGGRR) form.
    const COLOR_BACKDROP: u32 = 0x001C1715; // #15171C deep canvas letterbox
    const COLOR_FOOTER: u32 = 0x00261F1D; // #1D1F26 dark chrome / footer
    const COLOR_PILL: u32 = 0x00382E2B; // #2B2E38 hairline divider / idle pill
    const COLOR_PILL_HOVER: u32 = 0x004A3C38; // #383C4A hover pill
    const COLOR_ACCENT: u32 = 0x004672FF; // #FF7246 canopy orange
    const COLOR_LIVE_GREEN: u32 = 0x008BC938; // #38C98B landed green
    const COLOR_TEXT_PRIMARY: u32 = 0x00F7F4F3; // #F3F4F7
    const COLOR_TEXT_SECONDARY: u32 = 0x00B5A9A4; // #A4A9B5
    const COLOR_CLOSE_HOVER: u32 = 0x005A36E3; // #E3365A cutaway red
    const COLOR_WHITE: u32 = 0x00FFFFFF;

    type AtlAxGetControlFn = unsafe extern "system" fn(HWND, *mut *mut core::ffi::c_void) -> i32;

    struct LoadedAtl {
        module: HMODULE,
        get_control: AtlAxGetControlFn,
    }

    impl LoadedAtl {
        fn load() -> Result<Self> {
            let dll = wide_null("atl.dll");
            let module = unsafe { LoadLibraryW(PCWSTR(dll.as_ptr())) }
                .context("failed to load atl.dll for RDP child-session hosting")?;
            let init_addr = unsafe { GetProcAddress(module, PCSTR(b"AtlAxWinInit\0".as_ptr())) };
            let get_addr = unsafe { GetProcAddress(module, PCSTR(b"AtlAxGetControl\0".as_ptr())) };
            let (Some(init_addr), Some(get_addr)) = (init_addr, get_addr) else {
                let _ = unsafe { FreeLibrary(module) };
                bail!("atl.dll does not export AtlAxWinInit / AtlAxGetControl");
            };
            let init_fn: unsafe extern "system" fn() -> i32 =
                unsafe { std::mem::transmute(init_addr) };
            let get_control: AtlAxGetControlFn = unsafe { std::mem::transmute(get_addr) };
            if unsafe { init_fn() } == 0 {
                let _ = unsafe { FreeLibrary(module) };
                bail!("AtlAxWinInit failed: {:?}", unsafe { GetLastError() });
            }
            Ok(Self {
                module,
                get_control,
            })
        }
    }

    impl Drop for LoadedAtl {
        fn drop(&mut self) {
            if !self.module.0.is_null() {
                let _ = unsafe { FreeLibrary(self.module) };
            }
        }
    }

    struct ComApartmentGuard;

    impl Drop for ComApartmentGuard {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }

    struct OleGuard {
        module: HMODULE,
        ole_uninitialize: unsafe extern "system" fn(),
    }

    impl OleGuard {
        fn initialize() -> Result<Self> {
            let dll = wide_null("ole32.dll");
            let module = unsafe { LoadLibraryW(PCWSTR(dll.as_ptr())) }
                .context("failed to load ole32.dll for ActiveX hosting")?;
            let init_addr = unsafe { GetProcAddress(module, PCSTR(b"OleInitialize\0".as_ptr())) };
            let uninit_addr =
                unsafe { GetProcAddress(module, PCSTR(b"OleUninitialize\0".as_ptr())) };
            let (Some(init_addr), Some(uninit_addr)) = (init_addr, uninit_addr) else {
                let _ = unsafe { FreeLibrary(module) };
                bail!("ole32.dll does not export OleInitialize / OleUninitialize");
            };
            let ole_initialize: unsafe extern "system" fn(*mut core::ffi::c_void) -> i32 =
                unsafe { std::mem::transmute(init_addr) };
            let ole_uninitialize: unsafe extern "system" fn() =
                unsafe { std::mem::transmute(uninit_addr) };
            let hr = unsafe { ole_initialize(ptr::null_mut()) };
            if hr < 0 {
                let _ = unsafe { FreeLibrary(module) };
                bail!("OleInitialize failed: 0x{:08X}", hr as u32);
            }
            Ok(Self {
                module,
                ole_uninitialize,
            })
        }
    }

    impl Drop for OleGuard {
        fn drop(&mut self) {
            unsafe { (self.ole_uninitialize)() };
            if !self.module.0.is_null() {
                let _ = unsafe { FreeLibrary(self.module) };
            }
        }
    }

    struct RdpChildWindowContext {
        control_hwnd: HWND,
        badge: String,
        hovered_close: bool,
        tracking_mouse: bool,
        font: HFONT,
        dispatch: Option<IDispatch>,
        disconnected: bool,
        post_quit: bool,
    }

    thread_local! {
        static RDP_CTX: RefCell<Option<RdpChildWindowContext>> = RefCell::new(None);
    }

    #[derive(Default)]
    struct RdpChildRuntime {
        open: bool,
        visible: bool,
        window_hwnd: Option<isize>,
        handle_info: Option<RdpChildHandleInfo>,
        thread: Option<JoinHandle<()>>,
    }

    static RUNTIME: OnceLock<Mutex<RdpChildRuntime>> = OnceLock::new();
    static API_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn runtime() -> &'static Mutex<RdpChildRuntime> {
        RUNTIME.get_or_init(|| Mutex::new(RdpChildRuntime::default()))
    }

    fn lock_runtime() -> MutexGuard<'static, RdpChildRuntime> {
        runtime()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn api_lock() -> MutexGuard<'static, ()> {
        API_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn hwnd_from_isize(raw: isize) -> HWND {
        HWND(raw as usize as *mut core::ffi::c_void)
    }

    fn wide_null(value: &str) -> Vec<u16> {
        OsStr::new(value)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn system32_file_present(name: &str) -> bool {
        let root = std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        root.join("System32").join(name).is_file()
    }

    fn registered_prog_id() -> Option<String> {
        for prog_id in MSTSCAX_PROG_IDS {
            let wide = wide_null(prog_id);
            let mut key = HKEY::default();
            let status = unsafe {
                RegOpenKeyExW(
                    HKEY_CLASSES_ROOT,
                    PCWSTR(wide.as_ptr()),
                    0,
                    KEY_READ,
                    &mut key,
                )
            };
            if status.0 == 0 {
                let _ = unsafe { RegCloseKey(key) };
                return Some(prog_id.to_string());
            }
        }
        None
    }

    struct WtsApi {
        is_enabled: Option<unsafe extern "system" fn(*mut i32) -> i32>,
        get_session_id: Option<unsafe extern "system" fn(*mut u32) -> i32>,
    }

    static WTS_API: OnceLock<WtsApi> = OnceLock::new();

    fn wts_api() -> &'static WtsApi {
        WTS_API.get_or_init(|| {
            let dll = wide_null("wtsapi32.dll");
            let Ok(module) = (unsafe { LoadLibraryW(PCWSTR(dll.as_ptr())) }) else {
                return WtsApi {
                    is_enabled: None,
                    get_session_id: None,
                };
            };
            let is_enabled = unsafe {
                GetProcAddress(module, PCSTR(b"WTSIsChildSessionsEnabled\0".as_ptr()))
                    .map(|p| std::mem::transmute(p))
            };
            let get_session_id = unsafe {
                GetProcAddress(module, PCSTR(b"WTSGetChildSessionId\0".as_ptr()))
                    .map(|p| std::mem::transmute(p))
            };
            WtsApi {
                is_enabled,
                get_session_id,
            }
        })
    }

    fn probe_wts_api() -> (Option<bool>, Option<u32>) {
        let api = wts_api();
        let mut enabled = None;
        let mut child_session_id = None;
        if let Some(func) = api.is_enabled {
            let mut value: i32 = 0;
            if unsafe { func(&mut value) } != 0 {
                enabled = Some(value != 0);
            }
        }
        if let Some(func) = api.get_session_id {
            let mut value: u32 = 0;
            if unsafe { func(&mut value) } != 0 && value != 0 {
                child_session_id = Some(value);
            }
        }
        (enabled, child_session_id)
    }

    pub fn probe_wts_child_sessions() -> WtsChildSessionProbe {
        let (child_sessions_enabled, active_child_session_id) = probe_wts_api();
        WtsChildSessionProbe {
            mstscax_present: system32_file_present("mstscax.dll"),
            atl_present: system32_file_present("atl.dll"),
            child_sessions_enabled,
            active_child_session_id,
            prog_id: registered_prog_id(),
        }
    }

    fn lookup_dispid(dispatch: &IDispatch, name: &str) -> Result<i32> {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let names = [PCWSTR(wide.as_ptr())];
        let mut dispid: i32 = 0;
        unsafe {
            dispatch
                .GetIDsOfNames(
                    &GUID::zeroed(),
                    names.as_ptr(),
                    1,
                    LOCALE_USER_DEFAULT,
                    &mut dispid,
                )
                .with_context(|| format!("IDispatch::GetIDsOfNames({name}) failed"))?;
        }
        Ok(dispid)
    }

    fn dispatch_put(dispatch: &IDispatch, name: &str, value: VARIANT) -> Result<()> {
        let dispid = lookup_dispid(dispatch, name)?;
        let mut arg = value;
        let mut named_dispid = DISPID_PROPERTYPUT;
        let params = DISPPARAMS {
            rgvarg: &mut arg as *mut VARIANT,
            rgdispidNamedArgs: &mut named_dispid as *mut i32,
            cArgs: 1,
            cNamedArgs: 1,
        };
        unsafe {
            dispatch
                .Invoke(
                    dispid,
                    &GUID::zeroed(),
                    LOCALE_USER_DEFAULT,
                    DISPATCH_PROPERTYPUT,
                    &params,
                    None,
                    None,
                    None,
                )
                .with_context(|| format!("IDispatch::Invoke({name} put) failed"))?;
        }
        Ok(())
    }

    fn dispatch_get_dispatch(dispatch: &IDispatch, name: &str) -> Result<IDispatch> {
        let dispid = lookup_dispid(dispatch, name)?;
        let params = DISPPARAMS::default();
        let mut result = VARIANT::default();
        unsafe {
            dispatch
                .Invoke(
                    dispid,
                    &GUID::zeroed(),
                    LOCALE_USER_DEFAULT,
                    DISPATCH_PROPERTYGET,
                    &params,
                    Some(&mut result),
                    None,
                    None,
                )
                .with_context(|| format!("IDispatch::Invoke({name} get) failed"))?;
        }
        IDispatch::try_from(&result)
            .with_context(|| format!("IDispatch property {name} did not return IDispatch"))
    }

    fn dispatch_invoke_method(dispatch: &IDispatch, name: &str) -> Result<()> {
        let dispid = lookup_dispid(dispatch, name)?;
        let params = DISPPARAMS::default();
        unsafe {
            dispatch
                .Invoke(
                    dispid,
                    &GUID::zeroed(),
                    LOCALE_USER_DEFAULT,
                    DISPATCH_METHOD,
                    &params,
                    None,
                    None,
                    None,
                )
                .with_context(|| format!("IDispatch::Invoke({name}) failed"))?;
        }
        Ok(())
    }

    fn query_extended_settings(unknown: &IUnknown) -> Result<IUnknown> {
        let mut raw: *mut core::ffi::c_void = ptr::null_mut();
        let hr = unsafe { unknown.query(&IID_IMSRDP_EXTENDED_SETTINGS, &mut raw) };
        if hr.is_err() || raw.is_null() {
            bail!(
                "RDP ActiveX control does not support IMsRdpExtendedSettings (0x{:08X})",
                hr.0 as u32
            );
        }
        Ok(unsafe { IUnknown::from_raw(raw) })
    }

    fn put_extended_bool(extended: &IUnknown, name: &str, value: bool) -> Result<()> {
        let raw = extended.as_raw();
        let vtable = unsafe { *(raw as *const *const usize) };
        if vtable.is_null() {
            bail!("IMsRdpExtendedSettings vtable is null");
        }
        let put_addr = unsafe { *vtable.add(EXTENDED_SETTINGS_PUT_PROPERTY_SLOT) };
        let put_property: unsafe extern "system" fn(
            *mut core::ffi::c_void,
            *mut u16,
            *mut VARIANT,
        ) -> i32 = unsafe { std::mem::transmute(put_addr) };
        let property_name = BSTR::from(name);
        let raw_name = property_name.into_raw() as *mut u16;
        let mut variant = VARIANT::from(value);
        let hr = unsafe { put_property(raw, raw_name, &mut variant as *mut VARIANT) };
        drop(unsafe { BSTR::from_raw(raw_name as *const u16) });
        if hr < 0 {
            bail!(
                "IMsRdpExtendedSettings::put_Property({name}) failed: 0x{:08X}",
                hr as u32
            );
        }
        Ok(())
    }

    fn configure_rdp_control(
        atl: &LoadedAtl,
        child_hwnd: HWND,
        prog_id: &str,
        desktop_width: i32,
        desktop_height: i32,
    ) -> Result<IDispatch> {
        let mut raw_control: *mut core::ffi::c_void = ptr::null_mut();
        let hr = unsafe { (atl.get_control)(child_hwnd, &mut raw_control) };
        if hr < 0 || raw_control.is_null() {
            bail!(
                "AtlAxGetControl failed (0x{:08X}) hosting {prog_id}",
                hr as u32
            );
        }
        let unknown = unsafe { IUnknown::from_raw(raw_control) };
        let extended = query_extended_settings(&unknown).with_context(|| {
            format!(
                "hosted ActiveX control is not a child-session-capable MsTscAx control ({prog_id})"
            )
        })?;
        let dispatch: IDispatch = unknown
            .cast()
            .context("RDP ActiveX control does not expose IDispatch")?;

        dispatch_put(&dispatch, "Server", VARIANT::from("localhost"))?;
        dispatch_put(&dispatch, "DesktopWidth", VARIANT::from(desktop_width))?;
        dispatch_put(&dispatch, "DesktopHeight", VARIANT::from(desktop_height))?;

        for adv_name in [
            "AdvancedSettings9",
            "AdvancedSettings8",
            "AdvancedSettings7",
            "AdvancedSettings6",
            "AdvancedSettings2",
        ] {
            if let Ok(advanced) = dispatch_get_dispatch(&dispatch, adv_name) {
                let _ = dispatch_put(&advanced, "SmartSizing", VARIANT::from(true));
                let _ = dispatch_put(&advanced, "EnableCredSspSupport", VARIANT::from(true));
                let _ = dispatch_put(&advanced, "NegotiateSecurityLayer", VARIANT::from(true));
                let _ = dispatch_put(&advanced, "AuthenticationLevel", VARIANT::from(2i32));
                break;
            }
        }

        put_extended_bool(&extended, "ConnectToChildSession", true)
            .context("failed to set ConnectToChildSession on IMsRdpExtendedSettings")?;
        drop(extended);

        dispatch_invoke_method(&dispatch, "Connect")?;
        Ok(dispatch)
    }

    fn prog_id_is_instantiable(prog_id: &str) -> bool {
        let wide = wide_null(prog_id);
        let Ok(clsid) = (unsafe { CLSIDFromProgID(PCWSTR(wide.as_ptr())) }) else {
            return false;
        };
        let control: std::result::Result<IUnknown, windows::core::Error> =
            unsafe { CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER) };
        match control {
            Ok(control) => query_extended_settings(&control).is_ok(),
            Err(_) => false,
        }
    }

    unsafe fn apply_windows11_styling(hwnd: HWND) {
        let dark_mode = windows::Win32::Foundation::BOOL(1);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            std::ptr::addr_of!(dark_mode).cast(),
            size_of_val(&dark_mode) as u32,
        );
        let corner_preference = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            std::ptr::addr_of!(corner_preference).cast(),
            size_of_val(&corner_preference) as u32,
        );
        let border_color: u32 = COLOR_ACCENT;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            (&border_color as *const u32).cast(),
            size_of_val(&border_color) as u32,
        );
        let caption_color: u32 = COLOR_FOOTER;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR,
            (&caption_color as *const u32).cast(),
            size_of_val(&caption_color) as u32,
        );
        let text_color: u32 = COLOR_TEXT_PRIMARY;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_TEXT_COLOR,
            (&text_color as *const u32).cast(),
            size_of_val(&text_color) as u32,
        );
    }

    fn create_rdp_font() -> HFONT {
        unsafe {
            CreateFontW(
                -12,
                0,
                0,
                0,
                FW_NORMAL.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET.0 as u32,
                OUT_DEFAULT_PRECIS.0 as u32,
                CLIP_DEFAULT_PRECIS.0 as u32,
                CLEARTYPE_QUALITY.0 as u32,
                (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                w!("Segoe UI"),
            )
        }
    }

    unsafe fn fill_rdp_rect(hdc: HDC, rect: [i32; 4], color: u32) {
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return;
        }
        let brush = CreateSolidBrush(COLORREF(color));
        if brush.0.is_null() {
            return;
        }
        let fill = RECT {
            left: rect[0],
            top: rect[1],
            right: rect[2],
            bottom: rect[3],
        };
        let _ = FillRect(hdc, &fill, brush);
        let _ = DeleteObject(brush);
    }

    unsafe fn fill_rdp_round_rect(hdc: HDC, rect: [i32; 4], radius: i32, color: u32) {
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return;
        }
        let brush = CreateSolidBrush(COLORREF(color));
        if brush.0.is_null() {
            return;
        }
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, GetStockObject(NULL_PEN));
        let roundness = radius.saturating_mul(2);
        let _ = RoundRect(
            hdc, rect[0], rect[1], rect[2], rect[3], roundness, roundness,
        );
        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(brush);
    }

    unsafe fn fill_rdp_ellipse(hdc: HDC, left: i32, top: i32, size: i32, color: u32) {
        if size <= 0 {
            return;
        }
        let brush = CreateSolidBrush(COLORREF(color));
        if brush.0.is_null() {
            return;
        }
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, GetStockObject(NULL_PEN));
        let _ = Ellipse(hdc, left, top, left + size, top + size);
        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(brush);
    }

    unsafe fn measure_rdp_text(hdc: HDC, text: &str) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = windows::Win32::Foundation::SIZE::default();
        let _ = GetTextExtentPoint32W(hdc, &wide, &mut size);
        size.cx.max(0)
    }

    unsafe fn draw_rdp_text(
        hdc: HDC,
        text: &str,
        rect: [i32; 4],
        color: u32,
        format: DRAW_TEXT_FORMAT,
    ) {
        if text.is_empty() || rect[2] <= rect[0] || rect[3] <= rect[1] {
            return;
        }
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut text_rect = RECT {
            left: rect[0],
            top: rect[1],
            right: rect[2],
            bottom: rect[3],
        };
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, COLORREF(color));
        let _ = DrawTextW(
            hdc,
            &mut wide,
            &mut text_rect,
            format | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX,
        );
    }

    unsafe fn draw_rdp_button(
        hdc: HDC,
        rect: [i32; 4],
        label: &str,
        hovered: bool,
        destructive: bool,
    ) {
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return;
        }
        let fill_color = if hovered {
            if destructive {
                COLOR_CLOSE_HOVER
            } else {
                COLOR_PILL_HOVER
            }
        } else {
            COLOR_PILL
        };
        fill_rdp_round_rect(hdc, rect, 6, fill_color);
        let text_color = if hovered {
            if destructive {
                COLOR_WHITE
            } else {
                COLOR_TEXT_PRIMARY
            }
        } else {
            COLOR_TEXT_SECONDARY
        };
        let inset = 2.min((rect[2] - rect[0]) / 2);
        let text_rect = [rect[0] + inset, rect[1], rect[2] - inset, rect[3]];
        draw_rdp_text(
            hdc,
            label,
            text_rect,
            text_color,
            DT_CENTER | DT_END_ELLIPSIS,
        );
    }

    unsafe fn paint_rdp_child_window(hwnd: HWND, hdc: HDC) {
        let mut client = RECT::default();
        if GetClientRect(hwnd, &mut client).is_err() {
            return;
        }
        let width = (client.right - client.left).max(0);
        let height = (client.bottom - client.top).max(0);
        if width == 0 || height == 0 {
            return;
        }

        let (badge, hovered, font) = RDP_CTX.with(|cell| {
            let borrowed = cell.borrow();
            match borrowed.as_ref() {
                Some(context) => (context.badge.clone(), context.hovered_close, context.font),
                None => (RDP_CHILD_BADGE.to_string(), false, HFONT::default()),
            }
        });
        let layout = compute_rdp_child_layout(width, height);

        let mem_dc = CreateCompatibleDC(hdc);
        if mem_dc.0.is_null() {
            return;
        }
        let bitmap = CreateCompatibleBitmap(hdc, width, height);
        if bitmap.0.is_null() {
            let _ = DeleteDC(mem_dc);
            return;
        }
        let old_bitmap = SelectObject(mem_dc, HGDIOBJ(bitmap.0));
        let old_font = if font.0.is_null() {
            None
        } else {
            Some(SelectObject(mem_dc, HGDIOBJ(font.0)))
        };

        fill_rdp_rect(mem_dc, [0, 0, width, height], COLOR_BACKDROP);
        let footer = layout.footer_rect;
        fill_rdp_rect(mem_dc, footer, COLOR_FOOTER);
        if footer[3] > footer[1] {
            fill_rdp_rect(
                mem_dc,
                [footer[0], footer[1], footer[2], footer[1] + 1],
                COLOR_PILL,
            );
        }

        let footer_h = footer[3] - footer[1];
        if footer_h > 0 && footer[2] > footer[0] {
            let center_y = footer[1] + footer_h / 2;
            let content_left = footer[0] + 10;
            let content_right = layout.btn_close[0].saturating_sub(8);
            if content_right > content_left {
                let dot_size = 8.min(footer_h);
                fill_rdp_ellipse(
                    mem_dc,
                    content_left,
                    center_y - dot_size / 2,
                    dot_size,
                    COLOR_LIVE_GREEN,
                );
                let cursor_x = content_left + dot_size + 8;
                if !badge.is_empty() && cursor_x < content_right {
                    let pill_h = 20.min(footer_h);
                    let pill_top = center_y - pill_h / 2;
                    let max_pill_w = content_right - cursor_x;
                    let desired_pill_w = measure_rdp_text(mem_dc, &badge) + 16;
                    let pill_w = desired_pill_w.min(max_pill_w);
                    if pill_w >= 10 {
                        let pill_rect = [cursor_x, pill_top, cursor_x + pill_w, pill_top + pill_h];
                        fill_rdp_round_rect(mem_dc, pill_rect, pill_h / 2, COLOR_PILL);
                        let inset = 8.min((pill_w - 2) / 2);
                        draw_rdp_text(
                            mem_dc,
                            &badge,
                            [
                                pill_rect[0] + inset,
                                pill_top,
                                pill_rect[2] - inset,
                                pill_top + pill_h,
                            ],
                            COLOR_ACCENT,
                            DT_CENTER | DT_END_ELLIPSIS,
                        );
                    }
                }
            }
        }

        draw_rdp_button(mem_dc, layout.btn_close, "Close", hovered, true);

        let _ = BitBlt(hdc, 0, 0, width, height, mem_dc, 0, 0, SRCCOPY);
        if let Some(old_font) = old_font {
            SelectObject(mem_dc, old_font);
        }
        SelectObject(mem_dc, old_bitmap);
        let _ = DeleteObject(HGDIOBJ(bitmap.0));
        let _ = DeleteDC(mem_dc);
    }

    fn lparam_client_point(lparam: LPARAM) -> (i32, i32) {
        let packed = lparam.0 as u32;
        let x = (packed & 0xFFFF) as u16 as i16 as i32;
        let y = ((packed >> 16) & 0xFFFF) as u16 as i16 as i32;
        (x, y)
    }

    fn close_button_hit(hwnd: HWND, x: i32, y: i32) -> bool {
        let mut client = RECT::default();
        if unsafe { GetClientRect(hwnd, &mut client) }.is_err() {
            return false;
        }
        let layout =
            compute_rdp_child_layout(client.right - client.left, client.bottom - client.top);
        let rect = layout.btn_close;
        rect[2] > rect[0]
            && rect[3] > rect[1]
            && x >= rect[0]
            && x < rect[2]
            && y >= rect[1]
            && y < rect[3]
    }

    fn take_dispatch_for_disconnect() -> Option<IDispatch> {
        RDP_CTX.with(|cell| {
            let mut borrowed = cell.borrow_mut();
            let context = borrowed.as_mut()?;
            if context.disconnected {
                return None;
            }
            context.disconnected = true;
            context.dispatch.take()
        })
    }

    fn disconnect_rdp_control() {
        if let Some(dispatch) = take_dispatch_for_disconnect() {
            let _ = dispatch_invoke_method(&dispatch, "Disconnect");
        }
    }

    unsafe extern "system" fn rdp_child_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut paint = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut paint);
                if !hdc.0.is_null() {
                    paint_rdp_child_window(hwnd, hdc);
                }
                let _ = EndPaint(hwnd, &paint);
                LRESULT(0)
            }
            WM_SIZE => {
                let mut client = RECT::default();
                if GetClientRect(hwnd, &mut client).is_ok() {
                    let width = (client.right - client.left).max(0);
                    let height = (client.bottom - client.top).max(0);
                    let child_h = (height - RDP_CHILD_FOOTER_HEIGHT).max(0);
                    let control_hwnd = RDP_CTX
                        .with(|cell| cell.borrow().as_ref().map(|context| context.control_hwnd));
                    if let Some(child) = control_hwnd {
                        if !child.0.is_null() && IsWindow(child).as_bool() {
                            let _ = SetWindowPos(
                                child,
                                HWND::default(),
                                0,
                                0,
                                width,
                                child_h,
                                SWP_NOZORDER | SWP_NOACTIVATE,
                            );
                        }
                    }
                }
                let _ = InvalidateRect(hwnd, None, false);
                LRESULT(0)
            }
            WM_MOUSEMOVE => {
                let (x, y) = lparam_client_point(lparam);
                let hovered = close_button_hit(hwnd, x, y);
                let mut hover_changed = false;
                let mut needs_tracking = false;
                RDP_CTX.with(|cell| {
                    let mut borrowed = cell.borrow_mut();
                    if let Some(context) = borrowed.as_mut() {
                        if context.hovered_close != hovered {
                            context.hovered_close = hovered;
                            hover_changed = true;
                        }
                        if !context.tracking_mouse {
                            context.tracking_mouse = true;
                            needs_tracking = true;
                        }
                    }
                });
                if needs_tracking {
                    let mut track = TRACKMOUSEEVENT {
                        cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    let _ = TrackMouseEvent(&mut track);
                }
                if hover_changed {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_MOUSELEAVE => {
                let hover_cleared = RDP_CTX.with(|cell| {
                    let mut borrowed = cell.borrow_mut();
                    match borrowed.as_mut() {
                        Some(context) => {
                            context.tracking_mouse = false;
                            let was_hovered = context.hovered_close;
                            context.hovered_close = false;
                            was_hovered
                        }
                        None => false,
                    }
                });
                if hover_cleared {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_LBUTTONUP => {
                let (x, y) = lparam_client_point(lparam);
                if close_button_hit(hwnd, x, y) {
                    let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                // Keep the authenticated child session alive in the background
                // on ordinary Close/X so reopening PiP requires no second login.
                let _ = ShowWindow(hwnd, SW_HIDE);
                let mut runtime = lock_runtime();
                if runtime.window_hwnd == Some(hwnd.0 as isize) {
                    runtime.visible = false;
                }
                LRESULT(0)
            }
            WM_APP_FORCE_CLOSE => {
                disconnect_rdp_control();
                let _ = DestroyWindow(hwnd);
                LRESULT(0)
            }
            WM_DESTROY => {
                disconnect_rdp_control();
                let context = RDP_CTX.with(|cell| cell.borrow_mut().take());
                let mut post_quit = false;
                if let Some(context) = context {
                    post_quit = context.post_quit;
                    if !context.font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(context.font.0));
                    }
                }
                if post_quit {
                    PostQuitMessage(0);
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn compute_rdp_child_rect(width: i32, height: i32) -> (i32, i32, i32, i32) {
        let (left, top, right, bottom) = crate::displays::primary_work_area();
        let work_w = (right - left).max(1);
        let work_h = (bottom - top).max(1);
        let w = width.clamp(480.min(work_w), work_w);
        let h = height.clamp(320.min(work_h), work_h);
        let margin_x = 16.min(work_w.saturating_sub(w) / 2).max(0);
        let margin_y = 16.min(work_h.saturating_sub(h) / 2).max(0);
        let x = right
            .saturating_sub(w)
            .saturating_sub(margin_x)
            .max(left)
            .min(right.saturating_sub(w).max(left));
        let y = bottom
            .saturating_sub(h)
            .saturating_sub(margin_y)
            .max(top)
            .min(bottom.saturating_sub(h).max(top));
        (x, y, w, h)
    }

    fn create_rdp_window(
        atl: &LoadedAtl,
        width: i32,
        height: i32,
        title: &str,
        prog_id: &str,
    ) -> Result<(HWND, RdpChildHandleInfo)> {
        let (width, height) = clamp_rdp_child_size(width, height);
        let title = if title.trim().is_empty() {
            DEFAULT_RDP_CHILD_TITLE.to_string()
        } else {
            title.trim().to_string()
        };

        unsafe {
            let hinstance: HINSTANCE = GetModuleHandleW(None)?.into();
            let cursor = LoadCursorW(None, IDC_ARROW)?;
            let window_class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(rdp_child_wnd_proc),
                hInstance: hinstance,
                hCursor: cursor,
                hbrBackground: HBRUSH::default(),
                lpszClassName: w!("FreefallRdpPiPClass"),
                ..Default::default()
            };
            let atom = RegisterClassExW(&window_class);
            if atom == 0 {
                let err = GetLastError();
                if err != ERROR_CLASS_ALREADY_EXISTS {
                    bail!("RegisterClassExW(FreefallRdpPiPClass) failed: {err:?}");
                }
            }

            let ex_style = WS_EX_TOPMOST | WS_EX_TOOLWINDOW;
            let style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
            let mut outer = RECT {
                left: 0,
                top: 0,
                right: width,
                bottom: height,
            };
            let _ = AdjustWindowRectEx(&mut outer, style, false, ex_style);
            let outer_w = (outer.right - outer.left).max(width);
            let outer_h = (outer.bottom - outer.top).max(height);
            let (x, y, w, h) = compute_rdp_child_rect(outer_w, outer_h);

            let title_wide = wide_null(&title);
            let hwnd = CreateWindowExW(
                ex_style,
                w!("FreefallRdpPiPClass"),
                PCWSTR(title_wide.as_ptr()),
                style,
                x,
                y,
                w,
                h,
                None,
                None,
                hinstance,
                None,
            )?;
            apply_windows11_styling(hwnd);

            let mut client = RECT::default();
            let (client_w, client_h) = if GetClientRect(hwnd, &mut client).is_ok() {
                (
                    (client.right - client.left).max(1),
                    (client.bottom - client.top).max(1),
                )
            } else {
                (width, height)
            };
            let control_w = client_w.max(1);
            let control_h = (client_h - RDP_CHILD_FOOTER_HEIGHT).max(1);

            let prog_id_wide = wide_null(prog_id);
            let child_hwnd = match CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("AtlAxWin"),
                PCWSTR(prog_id_wide.as_ptr()),
                WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                0,
                0,
                control_w,
                control_h,
                hwnd,
                None,
                hinstance,
                None,
            ) {
                Ok(child) => child,
                Err(err) => {
                    let _ = DestroyWindow(hwnd);
                    return Err(anyhow!(
                        "failed to create AtlAxWin child window for {prog_id}: {err}"
                    ));
                }
            };

            let font = create_rdp_font();
            RDP_CTX.with(|cell| {
                *cell.borrow_mut() = Some(RdpChildWindowContext {
                    control_hwnd: child_hwnd,
                    badge: RDP_CHILD_BADGE.to_string(),
                    hovered_close: false,
                    tracking_mouse: false,
                    font,
                    dispatch: None,
                    disconnected: false,
                    post_quit: false,
                });
            });

            let dispatch =
                match configure_rdp_control(atl, child_hwnd, prog_id, control_w, control_h) {
                    Ok(dispatch) => dispatch,
                    Err(err) => {
                        let _ = DestroyWindow(hwnd);
                        return Err(err);
                    }
                };
            RDP_CTX.with(|cell| {
                if let Some(context) = cell.borrow_mut().as_mut() {
                    context.dispatch = Some(dispatch);
                    context.post_quit = true;
                }
            });

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );

            let child_session_id = probe_wts_child_sessions().active_child_session_id;
            Ok((
                hwnd,
                RdpChildHandleInfo {
                    hwnd: hwnd.0 as isize,
                    child_session_id,
                    prog_id: prog_id.to_string(),
                    width,
                    height,
                    title,
                },
            ))
        }
    }

    fn rdp_thread_main(
        width: i32,
        height: i32,
        title: String,
        prog_ids: Vec<String>,
        init_tx: SyncSender<Result<RdpChildHandleInfo>>,
    ) {
        let com_hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if com_hr.is_err() {
            let _ = init_tx.send(Err(anyhow!(
                "CoInitializeEx(COINIT_APARTMENTTHREADED) failed: 0x{:08X}",
                com_hr.0 as u32
            )));
            return;
        }
        let _com_guard = ComApartmentGuard;
        let _ole_guard = match OleGuard::initialize() {
            Ok(guard) => guard,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        let atl = match LoadedAtl::load() {
            Ok(atl) => atl,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        let mut created = None;
        let mut failures = Vec::new();
        for prog_id in &prog_ids {
            if !prog_id_is_instantiable(prog_id) {
                failures.push(format!(
                    "{prog_id}: CoCreateInstance/IMsRdpExtendedSettings unavailable"
                ));
                continue;
            }
            match create_rdp_window(&atl, width, height, &title, prog_id) {
                Ok(created_window) => {
                    created = Some(created_window);
                    break;
                }
                Err(err) => failures.push(format!("{prog_id}: {err}")),
            }
        }
        let Some((hwnd, info)) = created else {
            let _ = init_tx.send(Err(anyhow!(
                "failed to host any MsTscAx control ({})",
                failures.join("; ")
            )));
            return;
        };
        if init_tx.send(Ok(info)).is_err() {
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            return;
        }
        unsafe {
            let mut message = MSG::default();
            loop {
                let result = GetMessageW(&mut message, None, 0, 0);
                if result.0 <= 0 {
                    break;
                }
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        let leftover = RDP_CTX.with(|cell| cell.borrow_mut().take());
        if let Some(context) = leftover {
            if let Some(dispatch) = context.dispatch {
                let _ = dispatch_invoke_method(&dispatch, "Disconnect");
            }
            if !context.font.0.is_null() {
                let _ = unsafe { DeleteObject(HGDIOBJ(context.font.0)) };
            }
        }
        let mut runtime = lock_runtime();
        runtime.open = false;
        runtime.visible = false;
        runtime.window_hwnd = None;
        runtime.handle_info = None;
    }

    pub fn open_rdp_child(width: i32, height: i32, title: &str) -> Result<RdpChildHandleInfo> {
        let probe = probe_wts_child_sessions();
        if probe.child_sessions_enabled != Some(true) {
            let detail = match probe.child_sessions_enabled {
                Some(false) => "WTSIsChildSessionsEnabled reported disabled",
                None => "WTSIsChildSessionsEnabled could not be queried",
                Some(true) => unreachable!(),
            };
            bail!(
                "RDP child sessions are not enabled ({detail}); run `.\\scripts\\setup-rdp-pip.ps1 -Enable` once as Administrator on Windows Pro/Enterprise (Freefall never enables child sessions, edits the registry or bypasses UAC/lock screen)"
            );
        }
        if !probe.mstscax_present {
            bail!("mstscax.dll was not found in %SystemRoot%\\System32");
        }
        if !probe.atl_present {
            bail!("atl.dll was not found in %SystemRoot%\\System32");
        }
        let detected_prog_id = probe.prog_id.clone().ok_or_else(|| {
            anyhow!("no registered MsTscAx.MsTscAx.{{8..13}} ProgID was found in HKEY_CLASSES_ROOT")
        })?;
        let mut prog_ids = vec![detected_prog_id.clone()];
        for candidate in MSTSCAX_PROG_IDS {
            if candidate != detected_prog_id.as_str() {
                prog_ids.push(candidate.to_string());
            }
        }
        let (width, height) = clamp_rdp_child_size(width, height);
        let title = if title.trim().is_empty() {
            DEFAULT_RDP_CHILD_TITLE.to_string()
        } else {
            title.trim().to_string()
        };

        let _api = api_lock();
        let existing = {
            let runtime = lock_runtime();
            match (
                runtime.open,
                runtime.window_hwnd,
                runtime.handle_info.clone(),
            ) {
                (true, Some(hwnd), Some(info))
                    if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } =>
                {
                    Some(info)
                }
                _ => None,
            }
        };
        if let Some(info) = existing {
            {
                let mut runtime = lock_runtime();
                runtime.visible = true;
            }
            unsafe {
                let target = hwnd_from_isize(info.hwnd);
                let _ = ShowWindow(target, SW_SHOWNOACTIVATE);
                let _ = SetWindowPos(
                    target,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
            return Ok(info);
        }

        let stale_thread = {
            let mut runtime = lock_runtime();
            runtime.open = false;
            runtime.visible = false;
            runtime.window_hwnd = None;
            runtime.handle_info = None;
            runtime.thread.take()
        };
        if let Some(handle) = stale_thread {
            let _ = handle.join();
        }

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<RdpChildHandleInfo>>(1);
        let thread_title = title.clone();
        let handle = thread::Builder::new()
            .name("freefall-rdp-child".to_string())
            .spawn(move || {
                rdp_thread_main(width, height, thread_title, prog_ids, init_tx);
            })
            .context("failed to spawn freefall-rdp-child thread")?;

        let init = match init_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(result) => result,
            Err(err) => {
                let _ = handle;
                bail!("timed out waiting for RDP child window initialization: {err}");
            }
        };
        match init {
            Ok(info) => {
                let mut runtime = lock_runtime();
                runtime.open = true;
                runtime.visible = true;
                runtime.window_hwnd = Some(info.hwnd);
                runtime.handle_info = Some(info.clone());
                runtime.thread = Some(handle);
                Ok(info)
            }
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    /// Hides the RDP child PiP window without disconnecting the authenticated
    /// Windows Child Session, so a later `open_rdp_child()` reappears instantly
    /// without prompting for Windows credentials again.
    pub fn hide_rdp_child() -> Result<bool> {
        let _api = api_lock();
        let (window_hwnd, was_visible) = {
            let mut runtime = lock_runtime();
            let valid = runtime.open
                && runtime
                    .window_hwnd
                    .map(|hwnd| unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() })
                    .unwrap_or(false);
            let was_visible = valid && runtime.visible;
            if valid {
                runtime.visible = false;
            }
            (if valid { runtime.window_hwnd } else { None }, was_visible)
        };
        if let Some(hwnd) = window_hwnd {
            unsafe {
                let _ = ShowWindow(hwnd_from_isize(hwnd), SW_HIDE);
            }
        }
        Ok(was_visible)
    }

    pub fn close_rdp_child() -> Result<bool> {
        let _api = api_lock();
        let (window_hwnd, thread_handle, was_open) = {
            let mut runtime = lock_runtime();
            let was_open = runtime.open
                && runtime
                    .window_hwnd
                    .map(|hwnd| unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() })
                    .unwrap_or(false);
            let hwnd = runtime.window_hwnd.take();
            let thread = runtime.thread.take();
            runtime.open = false;
            runtime.visible = false;
            runtime.handle_info = None;
            (hwnd, thread, was_open)
        };
        if let Some(hwnd) = window_hwnd {
            let target = hwnd_from_isize(hwnd);
            unsafe {
                if IsWindow(target).as_bool()
                    && PostMessageW(target, WM_APP_FORCE_CLOSE, WPARAM(0), LPARAM(0)).is_err()
                {
                    let _ = SendMessageW(target, WM_APP_FORCE_CLOSE, WPARAM(0), LPARAM(0));
                }
            }
        }
        if let Some(handle) = thread_handle {
            if handle.join().is_err() {
                bail!("freefall-rdp-child thread panicked");
            }
        }
        Ok(was_open)
    }

    pub fn has_persistent_rdp_child() -> bool {
        let runtime = lock_runtime();
        if !runtime.open {
            return false;
        }
        match runtime.window_hwnd {
            Some(hwnd) => unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() },
            None => false,
        }
    }

    pub fn is_rdp_child_open() -> bool {
        let runtime = lock_runtime();
        if !runtime.open || !runtime.visible {
            return false;
        }
        match runtime.window_hwnd {
            Some(hwnd) => unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() },
            None => false,
        }
    }

    pub fn active_rdp_child_hwnd() -> Option<isize> {
        let runtime = lock_runtime();
        if !runtime.open || !runtime.visible {
            return None;
        }
        let hwnd = runtime.window_hwnd?;
        if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } {
            Some(hwnd)
        } else {
            None
        }
    }

    pub fn active_child_session_id() -> Option<u32> {
        let stored = {
            let runtime = lock_runtime();
            if runtime.open {
                runtime
                    .handle_info
                    .as_ref()
                    .and_then(|info| info.child_session_id)
            } else {
                None
            }
        };
        stored.or_else(|| probe_wts_child_sessions().active_child_session_id)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows::Win32::UI::WindowsAndMessaging::{PeekMessageW, PM_REMOVE};

        #[test]
        fn extended_settings_put_connect_to_child_session_accepts_real_control() {
            // Headless Windows Server CI runners intermittently hit STATUS_ACCESS_VIOLATION
            // (0xc0000005) inside mstscax.dll's ActiveX COM teardown during process exit.
            // Keep this live COM probe enabled on local interactive Windows desktops.
            if std::env::var_os("CI").is_some() || std::env::var_os("GITHUB_ACTIONS").is_some() {
                eprintln!("skipping live MsTscAx ActiveX COM instantiation on headless CI runner");
                return;
            }
            // Run on a dedicated STA thread so COM/OLE apartment teardown does not
            // collide with the test harness thread or other parallel tests.
            let handle = std::thread::Builder::new()
                .name("rdp-com-test".to_string())
                .spawn(|| {
                    let Ok(_ole_guard) = OleGuard::initialize() else {
                        return;
                    };
                    let mut verified = false;
                    for prog_id in MSTSCAX_PROG_IDS {
                        let wide = wide_null(prog_id);
                        let Ok(clsid) = (unsafe { CLSIDFromProgID(PCWSTR(wide.as_ptr())) }) else {
                            continue;
                        };
                        let control: IUnknown =
                            match unsafe { CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER) } {
                                Ok(control) => control,
                                Err(_) => continue,
                            };
                        let Ok(extended) = query_extended_settings(&control) else {
                            drop(control);
                            continue;
                        };
                        let res = put_extended_bool(&extended, "ConnectToChildSession", true);
                        drop(extended);
                        drop(control);
                        res.unwrap_or_else(|err| {
                            panic!("put ConnectToChildSession failed for {prog_id}: {err}")
                        });
                        verified = true;
                        break;
                    }
                    // Drain any STA messages posted during ActiveX teardown before OleUninitialize.
                    unsafe {
                        let mut msg = MSG::default();
                        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                            let _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }
                    if !verified {
                        eprintln!("no MsTscAx control CLSID could be instantiated on this machine");
                    }
                })
                .expect("spawn rdp COM test thread");
            handle.join().expect("rdp COM test thread panicked");
        }
    }
}

#[cfg(not(windows))]
mod stub_impl {
    use super::*;
    use anyhow::Result;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    static STUB: OnceLock<Mutex<RdpChildStubState>> = OnceLock::new();

    fn lock_stub() -> MutexGuard<'static, RdpChildStubState> {
        STUB.get_or_init(|| Mutex::new(RdpChildStubState::new()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn probe_wts_child_sessions() -> WtsChildSessionProbe {
        WtsChildSessionProbe {
            mstscax_present: false,
            atl_present: false,
            child_sessions_enabled: None,
            active_child_session_id: None,
            prog_id: None,
        }
    }

    pub fn open_rdp_child(width: i32, height: i32, title: &str) -> Result<RdpChildHandleInfo> {
        Ok(lock_stub().open(width, height, title))
    }

    pub fn hide_rdp_child() -> Result<bool> {
        Ok(lock_stub().close())
    }

    pub fn close_rdp_child() -> Result<bool> {
        Ok(lock_stub().close())
    }

    pub fn has_persistent_rdp_child() -> bool {
        lock_stub().is_open()
    }

    pub fn is_rdp_child_open() -> bool {
        lock_stub().is_open()
    }

    pub fn active_rdp_child_hwnd() -> Option<isize> {
        lock_stub().active_hwnd()
    }

    pub fn active_child_session_id() -> Option<u32> {
        None
    }
}

#[cfg(windows)]
pub use win_impl::{
    active_child_session_id, active_rdp_child_hwnd, close_rdp_child, has_persistent_rdp_child,
    hide_rdp_child, is_rdp_child_open, open_rdp_child, probe_wts_child_sessions,
};

#[cfg(not(windows))]
pub use stub_impl::{
    active_child_session_id, active_rdp_child_hwnd, close_rdp_child, has_persistent_rdp_child,
    hide_rdp_child, is_rdp_child_open, open_rdp_child, probe_wts_child_sessions,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prog_id_candidates_are_newest_first() {
        assert_eq!(MSTSCAX_PROG_IDS[0], "MsTscAx.MsTscAx.13");
        assert_eq!(MSTSCAX_PROG_IDS[5], "MsTscAx.MsTscAx.8");
        assert!(MSTSCAX_PROG_IDS.windows(2).all(|pair| {
            let a: u32 = pair[0].rsplit('.').next().unwrap().parse().unwrap();
            let b: u32 = pair[1].rsplit('.').next().unwrap().parse().unwrap();
            a > b
        }));
    }

    #[test]
    fn layout_reserves_38px_footer_and_close_button() {
        let layout = compute_rdp_child_layout(480, 270);
        assert_eq!(RDP_CHILD_FOOTER_HEIGHT, 38);
        assert_eq!(layout.footer_rect, [0, 270 - 38, 480, 270]);
        let close = layout.btn_close;
        assert!(close[0] >= layout.footer_rect[0]);
        assert!(close[2] <= layout.footer_rect[2]);
        assert!(close[1] >= layout.footer_rect[1]);
        assert!(close[3] <= layout.footer_rect[3]);
        assert!(close[2] > close[0] && close[3] > close[1]);
        assert_eq!(close[2], 480 - 8);
        assert_eq!(
            close[1] - layout.footer_rect[1],
            layout.footer_rect[3] - close[3]
        );
    }

    #[test]
    fn layout_handles_tiny_sizes() {
        for (width, height) in [(0, 0), (1, 1), (10, 20), (80, 40), (480, 30)] {
            let layout = compute_rdp_child_layout(width, height);
            assert!(layout.footer_rect[0] <= layout.footer_rect[2]);
            assert!(layout.footer_rect[1] <= layout.footer_rect[3]);
            assert!(layout.btn_close[0] <= layout.btn_close[2]);
            assert!(layout.btn_close[1] <= layout.btn_close[3]);
            assert!(layout.btn_close[2] <= width);
            assert!(layout.btn_close[3] <= height);
        }
    }

    #[test]
    fn clamps_rdp_child_size() {
        assert_eq!(clamp_rdp_child_size(0, 0), (480, 320));
        assert_eq!(clamp_rdp_child_size(1280, 800), (1280, 800));
        assert_eq!(clamp_rdp_child_size(9999, 9999), (3840, 2160));
    }

    #[test]
    fn stub_lifecycle_tracks_open_window() {
        let mut state = RdpChildStubState::new();
        assert!(!state.is_open());
        assert_eq!(state.active_hwnd(), None);

        let info = state.open(960, 600, "");
        assert!(info.hwnd != 0);
        assert_eq!(info.title, DEFAULT_RDP_CHILD_TITLE);
        assert_eq!(info.prog_id, "MsTscAx.MsTscAx.10");
        assert!(state.is_open());
        assert_eq!(state.active_hwnd(), Some(info.hwnd));

        assert!(state.close());
        assert!(!state.is_open());
        assert_eq!(state.active_hwnd(), None);
        assert!(!state.close());
    }

    #[test]
    fn probe_reports_consistent_read_only_state() {
        let probe = probe_wts_child_sessions();
        assert!(probe
            .prog_id
            .as_deref()
            .map_or(true, |id| MSTSCAX_PROG_IDS.contains(&id)));
        if let Some(id) = probe.active_child_session_id {
            assert!(id > 0);
        }
        let again = probe_wts_child_sessions();
        assert_eq!(probe.prog_id, again.prog_id);
        assert_eq!(probe.child_sessions_enabled, again.child_sessions_enabled);
        if !cfg!(windows) {
            assert!(!probe.mstscax_present);
            assert!(!probe.atl_present);
            assert_eq!(probe.child_sessions_enabled, None);
            assert_eq!(probe.active_child_session_id, None);
            assert_eq!(probe.prog_id, None);
        }
    }

    #[cfg(windows)]
    #[test]
    fn refuses_open_when_wts_child_sessions_disabled() {
        let probe = probe_wts_child_sessions();
        if probe.child_sessions_enabled != Some(true) {
            let err =
                open_rdp_child(960, 600, "Test").expect_err("must refuse without child sessions");
            let message = err.to_string();
            assert!(
                message.contains("not enabled"),
                "unexpected error: {message}"
            );
            assert!(
                message.contains("setup-rdp-pip.ps1 -Enable"),
                "unexpected error: {message}"
            );
            assert_eq!(active_rdp_child_hwnd(), None);
            assert!(!is_rdp_child_open());
        }
    }
}
