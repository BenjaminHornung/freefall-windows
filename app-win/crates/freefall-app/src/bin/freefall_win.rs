#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
mod win_gui {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::{c_void, OsString};
    use std::mem::size_of;
    use std::net::TcpStream;
    use std::os::windows::ffi::OsStringExt;
    use std::process::Child;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use freefall_app::hotkey::{HotkeyConfig, HotkeyEvent, PttHotkeyHook};
    use freefall_app::mic::{LiveVadGate, PcmMicCapture, VadAction};
    use freefall_app::overlay::{state_from_label, OverlayBuddyState, OverlayManager};
    use freefall_app::theme::{
        self, colors, colors::*, ButtonStyle, Canvas, Palette, PopoverLayout, ThemeMode,
    };
    use freefall_app::{
        read_all_credential_statuses, run_client_session, spawn_brain_process, SessionRunConfig,
        UiBridgeEvent, UiCommand, KNOWN_CREDENTIAL_KEYS,
    };
    use freefall_core::activity::ActivityGate;
    use freefall_core::safety::PendingConfirm;
    use freefall_core::traits::CredentialStore;
    use freefall_app::platform::dpi::ensure_per_monitor_dpi_aware;
    use freefall_app::platform::window_find::list_visible_windows;
    use freefall_app::platform::PlatformCredentialStore as WinCredentialStore;
    use tokio::sync::mpsc;
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        BOOL, COLORREF, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, CreateBitmap, CreateDIBSection, CreatePen, CreateRoundRectRgn,
        CreateSolidBrush, DeleteObject, EndPaint, FillRect, GetDC, GetStockObject,
        GetTextMetricsW, InvalidateRect, MapWindowPoints, Polygon, RedrawWindow, ReleaseDC,
        SelectObject, RDW_ALLCHILDREN, RDW_ERASE, RDW_FRAME, RDW_INVALIDATE,
        SetBkColor, SetTextCharacterExtra, SetTextColor, SetWindowRgn, BITMAPINFO,
        BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_CENTER, DT_END_ELLIPSIS,
        DT_LEFT, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, FW_MEDIUM, FW_NORMAL, FW_SEMIBOLD, HBRUSH,
        HDC, HFONT, HGDIOBJ, PAINTSTRUCT, PS_SOLID, TEXTMETRICW,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetFocus, RegisterHotKey, UnregisterHotKey, MOD_CONTROL, VK_SPACE,
    };
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, AppendMenuW, CallWindowProcW, CreateIconIndirect, CreatePopupMenu,
        CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow, DispatchMessageW,
        GetClientRect, GetCursorPos, GetMessageW, GetParent, GetSystemMetrics, GetWindowLongPtrW,
        GetWindowTextLengthW, GetWindowTextW, HideCaret, IsIconic, IsWindowVisible, LoadCursorW,
        LoadIconW, MoveWindow, PostQuitMessage, RegisterClassExW, SendMessageW,
        SetForegroundWindow, SetLayeredWindowAttributes, SetTimer, SetWindowDisplayAffinity,
        SetWindowLongPtrW, SetWindowPos, SetWindowTextW, ShowCaret, ShowWindow,
        SystemParametersInfoW, TrackPopupMenu, TranslateMessage, BS_OWNERDRAW, CBS_DROPDOWNLIST,
        CBS_HASSTRINGS, CBS_OWNERDRAWFIXED, EN_KILLFOCUS, EN_SETFOCUS, ES_AUTOHSCROLL,
        ES_AUTOVSCROLL, ES_MULTILINE, ES_PASSWORD, ES_READONLY, GWLP_USERDATA, GWLP_WNDPROC, HICON,
        HMENU, HWND_TOPMOST, ICONINFO, IDC_ARROW, IDI_APPLICATION, LWA_ALPHA, LWA_COLORKEY,
        MF_STRING, MSG, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SWP_NOACTIVATE, SWP_NOSIZE,
        SWP_NOZORDER, SWP_SHOWWINDOW, SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE,
        TPM_BOTTOMALIGN, TPM_LEFTALIGN, WDA_EXCLUDEFROMCAPTURE, WINDOW_EX_STYLE, WINDOW_STYLE,
        WM_APP, WM_CLOSE, WM_COMMAND, WM_CTLCOLORBTN, WM_CTLCOLOREDIT, WM_CTLCOLORLISTBOX,
        WM_CTLCOLORSTATIC, WM_DESTROY, WM_DRAWITEM, WM_ERASEBKGND, WM_HOTKEY, WM_MEASUREITEM,
        WM_NCACTIVATE, WM_NCPAINT, WM_PAINT, WM_RBUTTONUP, WM_SIZE, WM_TIMER, WNDCLASSEXW,
        WS_CAPTION, WS_CHILD, WS_CLIPCHILDREN, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_OVERLAPPED, WS_OVERLAPPEDWINDOW, WS_POPUP, WS_SYSMENU,
        WS_TABSTOP, WS_VISIBLE,
    };

    const WM_TRAY: u32 = WM_APP + 1;
    const TIMER_UI_POLL: usize = 1;
    const TIMER_AUTO_EXIT: usize = 2;
    const HOTKEY_TOGGLE_PANEL: i32 = 1;

    const EM_SETSEL_MSG: u32 = 0x00B1;
    const EM_SCROLLCARET_MSG: u32 = 0x00B7;
    const EM_SETMARGINS_MSG: u32 = 0x00D3;
    const EC_LEFTMARGIN_VAL: usize = 0x0001;
    const EC_RIGHTMARGIN_VAL: usize = 0x0002;
    const CB_ADDSTRING_MSG: u32 = 0x0143;
    const CB_GETCURSEL_MSG: u32 = 0x0147;
    const CB_GETLBTEXT_MSG: u32 = 0x0148;
    const CB_GETLBTEXTLEN_MSG: u32 = 0x0149;
    const CB_RESETCONTENT_MSG: u32 = 0x014B;
    const CB_SETCURSEL_MSG: u32 = 0x014E;
    const CB_SETITEMHEIGHT_MSG: u32 = 0x0153;
    const CB_SETDROPPEDWIDTH_MSG: u32 = 0x0160;
    const WM_SETFONT_MSG: u32 = 0x0030;
    const WM_LBUTTONUP_MSG: u32 = 0x0202;
    const WM_LBUTTONDBLCLK_MSG: u32 = 0x0203;

    const SS_NOPREFIX_VAL: i32 = 0x0080;
    const ODS_SELECTED_VAL: u32 = 0x0001;
    const ODS_DISABLED_VAL: u32 = 0x0004;
    const ODT_COMBOBOX_VAL: u32 = 3;
    const ODS_COMBOBOXEDIT_VAL: u32 = 0x1000;
    const WM_GETFONT_MSG: u32 = 0x0031;
    const WM_SETTINGCHANGE_MSG: u32 = 0x001A;
    const WM_DPICHANGED_MSG: u32 = 0x02E0;
    const WM_GETMINMAXINFO_MSG: u32 = 0x0024;
    const WM_SETFOCUS_MSG: u32 = 0x0007;
    const WM_DISPLAYCHANGE_MSG: u32 = 0x007E;

    #[repr(C)]
    struct MinMaxInfo {
        pt_reserved: POINT,
        pt_max_size: POINT,
        pt_max_position: POINT,
        pt_min_track_size: POINT,
        pt_max_track_size: POINT,
    }
    const WM_KILLFOCUS_MSG: u32 = 0x0008;
    const WM_NCDESTROY_MSG: u32 = 0x0082;
    const CBN_SELCHANGE_CODE: u32 = 1;

    const ID_MODE_BACKGROUND: usize = 102;
    const ID_MODE_DRIVE: usize = 103;
    const ID_KEEP_AWAKE: usize = 105;
    const ID_TARGET_COMBO: usize = 106;
    const ID_REFRESH_APPS: usize = 107;
    const ID_PROVIDER_EDIT: usize = 108;
    const ID_CONNECT_BTN: usize = 109;
    const ID_CREDS_BTN: usize = 110;
    const ID_PROMPT_EDIT: usize = 111;
    const ID_SEND_BTN: usize = 112;
    const ID_STOP_BTN: usize = 113;
    const ID_LOG_EDIT: usize = 114;
    const ID_PIP_OPEN: usize = 115;
    const ID_PIP_UNPARK: usize = 116;
    const ID_PIP_CLOSE: usize = 117;
    const ID_OFFSCREEN: usize = 118;
    const ID_VOICE_TOGGLE: usize = 119;
    const ID_VOICE_PROFILE: usize = 120;
    const ID_AUTO_APPROVE: usize = 121;

    const ID_CONFIRM_APPROVE: usize = 201;
    const ID_CONFIRM_DENY: usize = 202;
    const ID_CONFIRM_TEXT: usize = 203;

    const ID_CRED_SAVE: usize = 301;
    const ID_CRED_CLOSE: usize = 302;
    const ID_CRED_FIRST_EDIT: usize = 320;

    const ID_TRAY_SHOW: usize = 401;
    const ID_TRAY_STOP: usize = 402;
    const ID_TRAY_CREDS: usize = 403;
    const ID_TRAY_EXIT: usize = 404;

    const PANEL_W: i32 = theme::POPOVER_WIDTH;
    const PANEL_H: i32 = theme::POPOVER_HEIGHT;

    const VOICE_PROFILES: [&str; 5] = [
        "Fast-Lane Only (0 Quota)",
        "Claude Haiku (CLI Sub)",
        "AGY Hydrogen (CLI Sub)",
        "Pi Fast (RPC)",
        "Dictate to Active Chat",
    ];

    fn voice_profile_id(index: usize) -> &'static str {
        match index {
            1 => "claude-haiku",
            2 => "agy-hydrogen",
            3 => "pi-fast",
            4 => "dictate-to-chat",
            _ => "fastlane-only",
        }
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct DrawItemStruct {
        ctl_type: u32,
        ctl_id: u32,
        item_id: u32,
        item_action: u32,
        item_state: u32,
        hwnd_item: HWND,
        hdc: HDC,
        rc_item: RECT,
        item_data: usize,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct MeasureItemStruct {
        ctl_type: u32,
        ctl_id: u32,
        item_id: u32,
        item_width: u32,
        item_height: u32,
        item_data: usize,
    }

    #[derive(Clone)]
    struct TargetChoice {
        session_target: Option<String>,
        hwnd: Option<u64>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(usize)]
    enum VoiceMicMode {
        Off = 0,
        Ptt = 1,
        Live = 2,
    }

    impl VoiceMicMode {
        fn label(self) -> &'static str {
            match self {
                Self::Off => "Mic · Off",
                Self::Ptt => "Mic · PTT",
                Self::Live => "Mic · Live",
            }
        }

        fn next(self) -> Self {
            match self {
                Self::Off => Self::Ptt,
                Self::Ptt => Self::Live,
                Self::Live => Self::Off,
            }
        }

        fn wire_name(self) -> &'static str {
            match self {
                Self::Off => "off",
                Self::Ptt => "ptt",
                Self::Live => "live",
            }
        }

        fn from_userdata(value: isize) -> Self {
            match value {
                1 => Self::Ptt,
                2 => Self::Live,
                _ => Self::Off,
            }
        }
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetDpiForWindow(hwnd: HWND) -> u32;
        fn GetDpiForSystem() -> u32;
        fn AdjustWindowRectExForDpi(
            lprect: *mut RECT,
            dwstyle: u32,
            bmenu: i32,
            dwexstyle: u32,
            dpi: u32,
        ) -> i32;
    }

    const DEFAULT_PROVIDER_SPEC: &str = "mcp:external";

    struct PanelControls {
        panel: HWND,
        hud: Option<HWND>,
        ghost: Option<HWND>,
        confirm_win: HWND,
        confirm_label: HWND,
        creds_win: Option<HWND>,
        mode_buttons: [HWND; 2],
        keep_awake_btn: HWND,
        auto_approve_btn: HWND,
        target_combo: HWND,
        voice_toggle: HWND,
        voice_profile_combo: HWND,
        provider_edit: HWND,
        connect_btn: HWND,
        creds_btn: HWND,
        send_btn: HWND,
        stop_btn: HWND,
        refresh_btn: HWND,
        pip_open_btn: HWND,
        pip_unpark_btn: HWND,
        pip_close_btn: HWND,
        offscreen_btn: HWND,
        prompt_edit: HWND,
        log_edit: HWND,
    }

    struct GuiRuntime {
        controls: PanelControls,
        rt: tokio::runtime::Runtime,
        ui_rx: mpsc::UnboundedReceiver<UiBridgeEvent>,
        ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
        cmd_tx: Option<mpsc::UnboundedSender<UiCommand>>,
        brain_child: Option<Child>,
        target_choices: Vec<TargetChoice>,
        session_active: bool,
        hud_label: String,
        hud_metrics: String,
        last_telemetry_at: Option<Instant>,
        ghost_hide_at: Option<Instant>,
        drive_border_hold_until: Option<Instant>,
        pending_confirm: Option<PendingConfirm>,
        logs: String,
        cred_edits: Vec<HWND>,
        cred_present: Vec<bool>,
        mode_index: usize,
        ptt_hook: Option<PttHotkeyHook>,
        ptt_rx: Option<std::sync::mpsc::Receiver<HotkeyEvent>>,
        mic_capture: Option<PcmMicCapture>,
        mic_rx: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
        vad: LiveVadGate,
        ptt_recording: bool,
        voice_mode: VoiceMicMode,
        voice_profile_index: usize,
        drive_consent: bool,
        keep_awake: bool,
        auto_approve: bool,
        offscreen: bool,
        workspace_text: String,
        workspace_active: bool,
        workspace_ok: bool,
        last_workspace_refresh: Instant,
        demo_overlay: bool,
        overlay: Option<OverlayManager>,
        activity: Arc<ActivityGate>,
        activity_active: bool,
    }

    thread_local! {
        static STATE: RefCell<Option<GuiRuntime>> = const { RefCell::new(None) };
        static BRUSH_CACHE: RefCell<HashMap<u32, isize>> = RefCell::new(HashMap::new());
        static FONT_CACHE: RefCell<HashMap<(i32, i32), isize>> = RefCell::new(HashMap::new());
        static PANEL_CHROME: RefCell<Option<Canvas>> = const { RefCell::new(None) };
        static THEME_MODE: std::cell::Cell<ThemeMode> =
            const { std::cell::Cell::new(ThemeMode::Dark) };
        static PANEL_HWND: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
        static PANEL_DPI: std::cell::Cell<u32> = const { std::cell::Cell::new(theme::BASE_DPI) };
        static PANEL_CLIENT: std::cell::Cell<(i32, i32)> =
            const { std::cell::Cell::new((theme::POPOVER_WIDTH, theme::POPOVER_HEIGHT)) };
        static EDIT_SUBCLASSES: RefCell<HashMap<isize, EditSubclass>> = RefCell::new(HashMap::new());
    }

    fn current_dpi() -> u32 {
        PANEL_DPI.with(|dpi| dpi.get()).clamp(72, 384)
    }

    fn spx(design_px: i32) -> i32 {
        theme::scale_px(design_px, current_dpi())
    }

    fn spf(design_px: f32) -> f32 {
        design_px * (current_dpi() as f32 / theme::BASE_DPI as f32)
    }

    unsafe fn query_window_dpi(hwnd: HWND) -> u32 {
        let dpi = if !hwnd.0.is_null() {
            GetDpiForWindow(hwnd)
        } else {
            GetDpiForSystem()
        };
        if dpi >= 72 { dpi } else { theme::BASE_DPI }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn get_window_string(hwnd: HWND) -> String {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len + 1) as usize];
        let copied = GetWindowTextW(hwnd, &mut buf);
        if copied <= 0 {
            return String::new();
        }
        OsString::from_wide(&buf[..copied as usize])
            .to_string_lossy()
            .into_owned()
    }

    unsafe fn set_window_string(hwnd: HWND, text: &str) {
        let wide = to_wide(text);
        let _ = SetWindowTextW(hwnd, PCWSTR(wide.as_ptr()));
    }

    fn cached_brush(color: u32) -> HBRUSH {
        if let Some(raw) = BRUSH_CACHE.with(|cache| cache.borrow().get(&color).copied()) {
            return HBRUSH(raw as *mut c_void);
        }
        unsafe {
            let brush = CreateSolidBrush(COLORREF(color));
            BRUSH_CACHE.with(|cache| {
                cache.borrow_mut().insert(color, brush.0 as isize);
            });
            brush
        }
    }

    unsafe fn cached_font(height: i32, weight: i32) -> HFONT {
        let scaled_height = spx(height);
        let key = (scaled_height, weight);
        if let Some(raw) = FONT_CACHE.with(|cache| cache.borrow().get(&key).copied()) {
            return HFONT(raw as *mut c_void);
        }
        let font = theme::create_ui_font(scaled_height, weight);
        if font.0.is_null() {
            let stock = GetStockObject(windows::Win32::Graphics::Gdi::DEFAULT_GUI_FONT);
            return HFONT(stock.0);
        }
        FONT_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, font.0 as isize);
        });
        font
    }

    fn rect_array(rect: RECT) -> [i32; 4] {
        [
            rect.left,
            rect.top,
            (rect.right - rect.left).max(0),
            (rect.bottom - rect.top).max(0),
        ]
    }

    unsafe fn fill_solid_rect(hdc: HDC, rect: [i32; 4], color: u32) {
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let brush = cached_brush(color);
        let native = RECT {
            left: rect[0],
            top: rect[1],
            right: rect[0].saturating_add(rect[2]),
            bottom: rect[1].saturating_add(rect[3]),
        };
        let _ = FillRect(hdc, &native, brush);
    }

    /// Live neutral palette (dark or light), shared by every painter.
    fn pal() -> &'static Palette {
        THEME_MODE.with(|mode| mode.get()).palette()
    }

    /// `FREEFALL_THEME=light|dark` overrides the Windows app-mode setting.
    fn resolve_theme_mode() -> ThemeMode {
        let override_value = std::env::var("FREEFALL_THEME").ok();
        ThemeMode::from_override(override_value.as_deref(), theme::system_prefers_light())
    }

    /// Re-reads the theme and repaints every Freefall window when it changed
    /// (Windows broadcasts `ImmersiveColorSet` on a light/dark switch).
    unsafe fn refresh_theme(panel: HWND) {
        let mode = resolve_theme_mode();
        if THEME_MODE.with(|current| current.replace(mode)) == mode {
            return;
        }
        PANEL_CHROME.with(|chrome| chrome.borrow_mut().take());
        let mut windows = vec![(panel, pal().panel_border)];
        STATE.with(|cell| {
            let guard = cell.try_borrow().ok();
            if let Some(state) = guard.as_ref().and_then(|guard| guard.as_ref()) {
                windows.push((state.controls.confirm_win, HOLD));
                if let Some(creds) = state.controls.creds_win {
                    windows.push((creds, pal().panel_border));
                }
            }
        });
        for (hwnd, border) in windows {
            theme::apply_win11_chrome(hwnd, border, pal());
            let _ = RedrawWindow(
                hwnd,
                None,
                None,
                RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN,
            );
        }
    }

    fn panel_layout() -> PopoverLayout {
        let (cw, ch) = PANEL_CLIENT.with(|c| c.get());
        theme::compute_popover_layout_for_client(cw, ch, current_dpi())
    }

    unsafe fn set_control_font(hwnd: HWND, height: i32, weight: i32) {
        let font = cached_font(height, weight);
        SendMessageW(
            hwnd,
            WM_SETFONT_MSG,
            WPARAM(font.0 as usize),
            LPARAM(1),
        );
    }

    unsafe fn set_edit_margins(hwnd: HWND, left: i32, right: i32) {
        let packed = ((left & 0xFFFF) | ((right & 0xFFFF) << 16)) as isize;
        SendMessageW(
            hwnd,
            EM_SETMARGINS_MSG,
            WPARAM(EC_LEFTMARGIN_VAL | EC_RIGHTMARGIN_VAL),
            LPARAM(packed),
        );
    }

    unsafe fn font_line_height(font: HFONT) -> i32 {
        let screen = GetDC(HWND::default());
        let previous = SelectObject(screen, HGDIOBJ(font.0));
        let mut metrics = TEXTMETRICW::default();
        let ok = GetTextMetricsW(screen, &mut metrics).as_bool();
        SelectObject(screen, previous);
        let _ = ReleaseDC(HWND::default(), screen);
        if ok {
            metrics.tmHeight.max(1)
        } else {
            18
        }
    }

    /// Places a borderless single-line EDIT vertically centered inside a
    /// painted rounded `field`; Win32 single-line edits draw their text at the
    /// top of their client rect, so centering the control centers the text.
    unsafe fn field_edit_rect(field: [i32; 4], font: HFONT, inset_x: i32) -> [i32; 4] {
        let line = font_line_height(font).min(field[3] - 4).max(1);
        [
            field[0] + inset_x,
            field[1] + (field[3] - line) / 2,
            (field[2] - inset_x * 2).max(1),
            line,
        ]
    }

    unsafe fn draw_text(
        hdc: HDC,
        text: &str,
        rect: [i32; 4],
        color: u32,
        font: HFONT,
        format: DRAW_TEXT_FORMAT,
    ) {
        theme::draw_text(hdc, text, rect, color, font, format);
    }

    /// Small uppercase section caption with a touch of letter spacing.
    unsafe fn draw_caption(hdc: HDC, text: &str, rect: [i32; 4], color: u32, format: DRAW_TEXT_FORMAT) {
        let previous = SetTextCharacterExtra(hdc, 1);
        draw_text(
            hdc,
            text,
            rect,
            color,
            cached_font(-10, FW_SEMIBOLD.0 as i32),
            format | DT_SINGLELINE | DT_VCENTER,
        );
        SetTextCharacterExtra(hdc, previous);
    }

    const TEXT_LEFT: DRAW_TEXT_FORMAT = DRAW_TEXT_FORMAT(
        DT_LEFT.0 | DT_VCENTER.0 | DT_SINGLELINE.0 | DT_END_ELLIPSIS.0,
    );
    const TEXT_RIGHT: DRAW_TEXT_FORMAT = DRAW_TEXT_FORMAT(
        DT_RIGHT.0 | DT_VCENTER.0 | DT_SINGLELINE.0 | DT_END_ELLIPSIS.0,
    );
    const TEXT_CENTER: DRAW_TEXT_FORMAT = DRAW_TEXT_FORMAT(
        DT_CENTER.0 | DT_VCENTER.0 | DT_SINGLELINE.0 | DT_END_ELLIPSIS.0,
    );

    /// Renders the DropMark app icon with the shared `DropShape` distance
    /// field, so the taskbar/tray icon matches the in-app mark and cursor.
    fn render_drop_mark_bgra(size: u32) -> Vec<u8> {
        let mut pixels = vec![0u8; (size * size * 4) as usize];
        let scale = size as f32 / theme::DROP_GRID;
        let samples = 4u32;
        for py in 0..size {
            for px in 0..size {
                let mut coverage = 0.0f32;
                for sy in 0..samples {
                    for sx in 0..samples {
                        let gx = (px as f32 + (sx as f32 + 0.5) / samples as f32) / scale;
                        let gy = (py as f32 + (sy as f32 + 0.5) / samples as f32) / scale;
                        if theme::drop_shape_distance(gx, gy) <= 0.0 {
                            coverage += 1.0;
                        }
                    }
                }
                if coverage <= 0.0 {
                    continue;
                }
                let gy = (py as f32 + 0.5) / scale;
                let color = colors::mix(CANOPY_BORDER, CANOPY_DEEP, (gy - 3.0) / 22.0);
                let (r, g, b) = colors::rgb_tuple(color);
                let index = ((py * size + px) * 4) as usize;
                pixels[index] = b;
                pixels[index + 1] = g;
                pixels[index + 2] = r;
                pixels[index + 3] =
                    ((coverage / (samples * samples) as f32) * 255.0).round() as u8;
            }
        }
        pixels
    }

    unsafe fn create_hicon_from_bgra(size: u32, pixels: &[u8]) -> Option<HICON> {
        let mut bitmap_info = BITMAPINFO::default();
        bitmap_info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
        bitmap_info.bmiHeader.biWidth = size as i32;
        bitmap_info.bmiHeader.biHeight = -(size as i32);
        bitmap_info.bmiHeader.biPlanes = 1;
        bitmap_info.bmiHeader.biBitCount = 32;
        bitmap_info.bmiHeader.biCompression = BI_RGB.0;
        let mut bits: *mut c_void = std::ptr::null_mut();
        let screen_dc = GetDC(HWND::default());
        let color_bitmap = CreateDIBSection(
            screen_dc,
            &bitmap_info,
            DIB_RGB_COLORS,
            &mut bits,
            HANDLE::default(),
            0,
        )
        .ok()?;
        if !bits.is_null() {
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits as *mut u8, pixels.len());
        }
        let _ = ReleaseDC(HWND::default(), screen_dc);
        let mask_bitmap = CreateBitmap(size as i32, size as i32, 1, 1, None);
        let icon_info = ICONINFO {
            fIcon: BOOL(1),
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask_bitmap,
            hbmColor: color_bitmap,
        };
        let icon = CreateIconIndirect(&icon_info).ok();
        let _ = DeleteObject(HGDIOBJ(color_bitmap.0));
        let _ = DeleteObject(HGDIOBJ(mask_bitmap.0));
        icon
    }

    unsafe fn create_drop_mark_icon(size: u32) -> Option<HICON> {
        let pixels = render_drop_mark_bgra(size);
        create_hicon_from_bgra(size, &pixels)
    }

    /// Static panel chrome (window fill, cards, segmented track, keycaps and
    /// the workspace chip body). Child controls crop their exact backdrop from
    /// this canvas, so anti-aliased corners blend into the real parent pixels
    /// instead of a mismatched rectangle.
    fn build_panel_chrome(layout: &PopoverLayout) -> Canvas {
        let mut canvas = Canvas::new(layout.panel[2].max(1), layout.panel[3].max(1), pal().surface);
        canvas.draw_card(layout.ask_card, spf(12.0), pal().card, pal().card_border);
        canvas.draw_card(layout.mode_track, spf(10.0), pal().track, pal().track_border);
        canvas.draw_card(layout.voice_card, spf(12.0), pal().card, pal().card_border);
        canvas.draw_card(layout.workspace_card, spf(12.0), pal().card, pal().card_border);
        canvas.draw_card(layout.activity_log_card, spf(12.0), pal().card, pal().card_border);
        canvas.draw_card(layout.status_badge, spf(12.0), pal().field, pal().field_border);
        let keycap_r = spf(5.0);
        let keycap_drop = spx(1).max(1);
        for keycap in shortcut_keycaps(layout).into_iter().chain(voice_keycaps(layout)) {
            canvas.fill_round_rect(
                [keycap[0], keycap[1] + keycap_drop, keycap[2], keycap[3]],
                keycap_r,
                pal().track,
                1.0,
            );
            canvas.draw_card(keycap, keycap_r, pal().button, pal().button_border);
        }
        canvas
    }

    /// "Ctrl" and "Space" keycaps right-aligned in the shortcut hint rect.
    fn shortcut_keycaps(layout: &PopoverLayout) -> [[i32; 4]; 2] {
        let [x, y, w, h] = layout.shortcut_hint;
        let right = x + w;
        let space_w = spx(46);
        let ctrl_w = spx(34);
        let gap = spx(6);
        let space = [right - space_w, y, space_w, h];
        let ctrl = [space[0] - gap - ctrl_w, y, ctrl_w, h];
        [ctrl, space]
    }

    /// "Ctrl", "Shift" and "Space" keycaps right-aligned inside the voice hint.
    fn voice_keycaps(layout: &PopoverLayout) -> [[i32; 4]; 3] {
        let [x, y, w, h] = layout.voice_hint;
        if w <= 0 || h <= 0 {
            return [[0, 0, 0, 0]; 3];
        }
        let scale = (w as f32 / 150.0).min(h as f32 / 16.0);
        let ctrl_w = (30.0 * scale).round() as i32;
        let shift_w = (34.0 * scale).round() as i32;
        let space_w = (42.0 * scale).round() as i32;
        let gap = (4.0 * scale).round() as i32;
        let space = [x + w - space_w, y, space_w, h];
        let shift = [space[0] - gap - shift_w, y, shift_w, h];
        let ctrl = [shift[0] - gap - ctrl_w, y, ctrl_w, h];
        [ctrl, shift, space]
    }

    fn panel_chrome_crop(rect: [i32; 4]) -> Canvas {
        PANEL_CHROME.with(|cell| {
            let mut chrome = cell.borrow_mut();
            let canvas = chrome.get_or_insert_with(|| build_panel_chrome(&panel_layout()));
            canvas.crop(rect, pal().surface)
        })
    }

    /// Exact backdrop pixels behind a child control.
    unsafe fn control_backdrop(control: HWND, width: i32, height: i32) -> Canvas {
        let parent = GetParent(control).unwrap_or_default();
        let panel = PANEL_HWND.with(|cell| cell.get());
        if panel != 0 && parent.0 as isize == panel {
            let mut origin = [POINT::default()];
            MapWindowPoints(control, parent, &mut origin);
            panel_chrome_crop([origin[0].x, origin[0].y, width, height])
        } else {
            Canvas::new(width, height, pal().surface)
        }
    }

    fn button_style_for(ctl_id: usize, userdata: isize) -> (ButtonStyle, Option<u32>) {
        match ctl_id {
            ID_CONNECT_BTN if userdata != 0 => (ButtonStyle::Secondary, None),
            ID_CONNECT_BTN | ID_SEND_BTN | ID_CRED_SAVE | ID_CONFIRM_APPROVE => {
                (ButtonStyle::Primary, None)
            }
            ID_STOP_BTN if userdata != 0 => (ButtonStyle::Danger, None),
            ID_STOP_BTN => (ButtonStyle::Quiet, None),
            ID_PIP_OPEN if userdata != 0 => (ButtonStyle::Primary, None),
            ID_PIP_OPEN => (ButtonStyle::Tinted, None),
            ID_PIP_CLOSE if userdata != 0 => (ButtonStyle::Secondary, Some(pal().cutaway_text)),
            _ => (ButtonStyle::Secondary, None),
        }
    }

    unsafe fn paint_checkbox(hdc: HDC, origin: [i32; 2], mut canvas: Canvas, label: &str, checked: bool) {
        let height = canvas.height();
        let size = spx(16).min(height.saturating_sub(2)).max(12);
        let box_rect = [spx(1), (height - size) / 2, size, size];
        let s = size as f32 / 16.0;
        if checked {
            canvas.fill_round_rect(box_rect, 4.5 * s, CANOPY_PRIMARY, 1.0);
            let (x, y) = (box_rect[0] as f32, box_rect[1] as f32);
            canvas.stroke_polyline(
                &[
                    (x + 4.3 * s, y + 8.4 * s),
                    (x + 7.0 * s, y + 11.0 * s),
                    (x + 11.8 * s, y + 5.4 * s),
                ],
                1.8 * s,
                WHITE,
                1.0,
            );
        } else {
            canvas.draw_card(box_rect, 4.5 * s, pal().field, pal().button_border);
        }
        let gap = spx(9);
        let label_rect = [size + gap, 0, (canvas.width() - size - gap).max(0), height];
        theme::present_canvas(hdc, origin[0], origin[1], &canvas, |dc| {
            draw_text(dc, label, label_rect, pal().ink, cached_font(-12, FW_NORMAL.0 as i32), TEXT_LEFT);
        });
    }

    unsafe fn paint_segment(
        hdc: HDC,
        origin: [i32; 2],
        mut canvas: Canvas,
        label: &str,
        active: bool,
        pressed: bool,
    ) {
        let (width, height) = (canvas.width(), canvas.height());
        let rad = spf(8.0);
        if active {
            canvas.draw_card([0, 0, width, height], rad, pal().segment_active, pal().segment_active_border);
        } else if pressed {
            canvas.fill_round_rect(
                [0, 0, width, height],
                rad,
                colors::mix(pal().track, pal().segment_active, 0.55),
                1.0,
            );
        }
        let weight = if active { FW_SEMIBOLD.0 } else { FW_MEDIUM.0 };
        let font = cached_font(-12, weight as i32);
        let text_width = theme::measure_text(hdc, label, font);
        let dot = spx(6);
        let gap = spx(7);
        let total = if active { dot + gap + text_width } else { text_width };
        let start = ((width - total) / 2).max(0);
        if active {
            let r = spf(3.0);
            canvas.fill_circle(start as f32 + r, height as f32 / 2.0, r, CANOPY_ORANGE, 1.0);
        }
        let text_x = if active { start + dot + gap } else { start };
        let color = if active { pal().segment_active_text } else { pal().muted_ink };
        theme::present_canvas(hdc, origin[0], origin[1], &canvas, |dc| {
            draw_text(dc, label, [text_x, 0, text_width + spx(4), height], color, font, TEXT_LEFT);
        });
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn paint_push_button(
        hdc: HDC,
        origin: [i32; 2],
        mut canvas: Canvas,
        label: &str,
        style: ButtonStyle,
        text_override: Option<u32>,
        pressed: bool,
        disabled: bool,
    ) {
        let (width, height) = (canvas.width(), canvas.height());
        let backdrop = canvas.pixel(width / 2, height / 2).unwrap_or(pal().surface);
        let palette = style.colors(pressed, disabled, backdrop, pal());
        let radius = if height >= spx(30) { spf(8.0) } else { spf(7.0) };
        theme::paint_button_body(&mut canvas, [0, 0, width, height], radius, palette);
        let text_color = text_override.unwrap_or(palette.text);
        let pad = spx(4);
        theme::present_canvas(hdc, origin[0], origin[1], &canvas, |dc| {
            draw_text(
                dc,
                label,
                [pad, 0, (width - pad * 2).max(0), height],
                text_color,
                cached_font(-12, FW_SEMIBOLD.0 as i32),
                TEXT_CENTER,
            );
        });
    }

    unsafe fn paint_voice_toggle(
        hdc: HDC,
        origin: [i32; 2],
        mut canvas: Canvas,
        label: &str,
        mode: VoiceMicMode,
        pressed: bool,
        disabled: bool,
    ) {
        let (width, height) = (canvas.width(), canvas.height());
        let backdrop = canvas.pixel(width / 2, height / 2).unwrap_or(pal().surface);
        let style = match mode {
            VoiceMicMode::Off => ButtonStyle::Secondary,
            VoiceMicMode::Ptt => ButtonStyle::Tinted,
            VoiceMicMode::Live => ButtonStyle::Danger,
        };
        let palette = style.colors(pressed, disabled, backdrop, pal());
        theme::paint_button_body(
            &mut canvas,
            [0, 0, width, height],
            height as f32 / 2.0,
            palette,
        );
        let text_color = palette.text;
        let cy = height as f32 * 0.5;
        let s = (current_dpi() as f32 / theme::BASE_DPI as f32).max(0.75);
        let icon_cx = (17.0 * s).min(width as f32 * 0.22);

        // Crisp anti-aliased mic glyph: capsule, cradle arc, stem and foot.
        canvas.fill_round_rect_edges(
            [icon_cx - 2.3 * s, cy - 5.9 * s, icon_cx + 2.3 * s, cy + 0.9 * s],
            2.3 * s,
            text_color,
            1.0,
        );
        let arc_center_y = cy - 0.7 * s;
        let radius = 4.1 * s;
        let mut cradle = Vec::with_capacity(9);
        for step in 0..=8 {
            let t = step as f32 / 8.0;
            let angle = std::f32::consts::PI * (0.10 + 0.80 * t);
            cradle.push((
                icon_cx + radius * angle.cos(),
                arc_center_y + radius * angle.sin(),
            ));
        }
        canvas.stroke_polyline(&cradle, 1.35 * s, text_color, 1.0);
        let stem_top = arc_center_y + radius - 0.3 * s;
        canvas.stroke_polyline(
            &[(icon_cx, stem_top), (icon_cx, stem_top + 2.2 * s)],
            1.35 * s,
            text_color,
            1.0,
        );
        canvas.stroke_polyline(
            &[(icon_cx - 2.7 * s, stem_top + 2.2 * s), (icon_cx + 2.7 * s, stem_top + 2.2 * s)],
            1.35 * s,
            text_color,
            1.0,
        );

        let dot_cx = (width as f32 - 13.0 * s).max(icon_cx + 8.0 * s);
        let dot_color = if disabled {
            pal().placeholder
        } else {
            match mode {
                VoiceMicMode::Off => pal().placeholder,
                VoiceMicMode::Ptt => CANOPY_ORANGE,
                VoiceMicMode::Live => WHITE,
            }
        };
        canvas.fill_circle(dot_cx, cy, 2.4 * s, dot_color, 1.0);

        let text_x = (icon_cx + 10.0 * s).round() as i32;
        let text_w = (dot_cx - 8.0 * s - text_x as f32).max(0.0).round() as i32;
        theme::present_canvas(hdc, origin[0], origin[1], &canvas, |dc| {
            draw_text(
                dc,
                label,
                [text_x, 0, text_w, height],
                text_color,
                cached_font(-12, FW_SEMIBOLD.0 as i32),
                TEXT_LEFT,
            );
        });
    }

    unsafe fn draw_owner_button(dis: &DrawItemStruct) {
        let rect = rect_array(dis.rc_item);
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let origin = [rect[0], rect[1]];
        let canvas = control_backdrop(dis.hwnd_item, rect[2], rect[3]);
        let ctl_id = dis.ctl_id as usize;
        let pressed = (dis.item_state & ODS_SELECTED_VAL) != 0;
        let disabled = (dis.item_state & ODS_DISABLED_VAL) != 0;
        let label = get_window_string(dis.hwnd_item);
        let userdata = GetWindowLongPtrW(dis.hwnd_item, GWLP_USERDATA);
        match ctl_id {
            ID_KEEP_AWAKE | ID_AUTO_APPROVE | ID_OFFSCREEN => {
                paint_checkbox(dis.hdc, origin, canvas, &label, userdata != 0);
            }
            ID_MODE_BACKGROUND | ID_MODE_DRIVE => {
                paint_segment(dis.hdc, origin, canvas, &label, userdata != 0, pressed);
            }
            ID_VOICE_TOGGLE => {
                paint_voice_toggle(
                    dis.hdc,
                    origin,
                    canvas,
                    &label,
                    VoiceMicMode::from_userdata(userdata),
                    pressed,
                    disabled,
                );
            }
            _ => {
                let (style, text_override) = button_style_for(ctl_id, userdata);
                paint_push_button(
                    dis.hdc,
                    origin,
                    canvas,
                    &label,
                    style,
                    text_override,
                    pressed,
                    disabled,
                );
            }
        }
    }

    unsafe fn combo_text(combo: HWND, index: i32) -> String {
        if index < 0 {
            return String::new();
        }
        let len = SendMessageW(
            combo,
            CB_GETLBTEXTLEN_MSG,
            WPARAM(index as usize),
            LPARAM(0),
        )
        .0;
        if len <= 0 {
            return String::new();
        }
        let mut buffer = vec![0u16; len as usize + 1];
        SendMessageW(
            combo,
            CB_GETLBTEXT_MSG,
            WPARAM(index as usize),
            LPARAM(buffer.as_mut_ptr() as isize),
        );
        let end = buffer
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(buffer.len());
        String::from_utf16_lossy(&buffer[..end])
    }

    unsafe fn draw_combo_item(dis: &DrawItemStruct) {
        let rect = rect_array(dis.rc_item);
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        if dis.item_id == u32::MAX || (dis.item_state & ODS_COMBOBOXEDIT_VAL) != 0 {
            // The selection field is painted by the combo subclass with the
            // anti-aliased field chrome; repaint it there instead.
            let _ = InvalidateRect(dis.hwnd_item, None, false);
            return;
        }
        let text = combo_text(dis.hwnd_item, dis.item_id as i32);
        let selected = (dis.item_state & ODS_SELECTED_VAL) != 0;
        fill_solid_rect(
            dis.hdc,
            rect,
            if selected { pal().segment_active } else { pal().field },
        );
        if selected {
            fill_solid_rect(
                dis.hdc,
                [rect[0], rect[1] + 6, 2, (rect[3] - 12).max(0)],
                CANOPY_ORANGE,
            );
        }
        draw_text(
            dis.hdc,
            &text,
            [rect[0] + 12, rect[1], (rect[2] - 18).max(0), rect[3]],
            pal().ink,
            cached_font(-12, FW_NORMAL.0 as i32),
            TEXT_LEFT,
        );
    }

    struct PanelPaintSnapshot {
        status_word: &'static str,
        status_color: u32,
        control_active: bool,
        workspace_text: String,
        workspace_active: bool,
        workspace_ok: bool,
        prompt_focused: bool,
        provider_focused: bool,
    }

    fn status_presentation(state: &GuiRuntime) -> (&'static str, u32, bool) {
        if state.demo_overlay && !state.session_active {
            return ("Hands-Free · Listening", LANDED, false);
        }
        if !state.session_active {
            return ("Offline", pal().muted_ink, false);
        }
        let drive_mode = state.mode_index == 1;
        match state.hud_label.trim().to_ascii_lowercase().as_str() {
            "recording" | "recording..." => ("Recording...", CUTAWAY, false),
            "transcribing" | "transcribing..." => ("Transcribing...", SKY, false),
            "working" | "acting" | "executing" | "thinking" | "pointing" | "running" | "driving" => {
                if drive_mode {
                    ("CONTROL ACTIVE · Esc×2", CUTAWAY, true)
                } else {
                    ("Hands-Free · Working", LANDED, false)
                }
            }
            "waiting for you" | "confirm" => ("Waiting for you", HOLD, false),
            "error" | "failed" | "failure" => ("Error", CUTAWAY, false),
            "paused" | "idle" | "hold" => ("Paused", pal().muted_ink, false),
            _ => {
                if drive_mode {
                    ("Drive · Listening", HOLD, false)
                } else {
                    ("Hands-Free · Listening", LANDED, false)
                }
            }
        }
    }

    fn hud_presentation(state: &GuiRuntime) -> (&'static str, u32, String) {
        if state.demo_overlay && !state.session_active {
            return (
                "Hands-Free · Listening",
                LANDED,
                "demo · 60 fps".to_string(),
            );
        }
        if !state.session_active {
            return ("Offline", pal().muted_ink, String::new());
        }
        let (word, color, _) = status_presentation(state);
        (word, color, state.hud_metrics.clone())
    }

    fn panel_paint_snapshot() -> PanelPaintSnapshot {
        let focus = unsafe { GetFocus() };
        STATE.with(|cell| {
            let guard = cell.try_borrow().ok();
            if let Some(state) = guard.as_ref().and_then(|guard| guard.as_ref()) {
                let (status_word, status_color, control_active) = status_presentation(state);
                PanelPaintSnapshot {
                    status_word,
                    status_color,
                    control_active,
                    workspace_text: state.workspace_text.clone(),
                    workspace_active: state.workspace_active,
                    workspace_ok: state.workspace_ok,
                    prompt_focused: focus == state.controls.prompt_edit,
                    provider_focused: focus == state.controls.provider_edit,
                }
            } else {
                PanelPaintSnapshot {
                    status_word: "Offline",
                    status_color: pal().muted_ink,
                    control_active: false,
                    workspace_text: "Checking workspace...".to_string(),
                    workspace_active: false,
                    workspace_ok: false,
                    prompt_focused: false,
                    provider_focused: false,
                }
            }
        })
    }

    fn field_border(focused: bool) -> u32 {
        if focused {
            colors::mix(pal().field_border, CANOPY_ORANGE, 0.6)
        } else {
            pal().field_border
        }
    }

    unsafe fn paint_panel(hdc: HDC, snapshot: &PanelPaintSnapshot) {
        let layout = panel_layout();
        let mut canvas = panel_chrome_crop([0, 0, layout.panel[2], layout.panel[3]]);

        // Header: live status pill sized to its text, capped safely before Connect button.
        let status_font = cached_font(-12, FW_SEMIBOLD.0 as i32);
        let status_width = theme::measure_text(hdc, snapshot.status_word, status_font);
        let [header_x, header_y, _, header_h] = layout.header;
        let max_pill_w = (layout.connect_button[0] - header_x - spx(8)).max(spx(80));
        let pill_w = (spx(34) + status_width).min(max_pill_w);
        let pill = [header_x, header_y + spx(1), pill_w, (header_h - spx(2)).max(1)];
        let (pill_fill, pill_border, pill_text_color, dot_color) = if snapshot.control_active {
            (CUTAWAY_ACTIVE, CUTAWAY, WHITE, WHITE)
        } else {
            (pal().card, pal().card_border, pal().ink, snapshot.status_color)
        };
        canvas.draw_card(pill, (pill[3] / 2) as f32, pill_fill, pill_border);
        let dot_cx = (layout.status_dot[0] + layout.status_dot[2] / 2) as f32;
        let dot_cy = pill[1] as f32 + pill[3] as f32 / 2.0;
        canvas.fill_circle(dot_cx, dot_cy, spf(6.0), dot_color, 0.22);
        canvas.fill_circle(dot_cx, dot_cy, spf(3.5), dot_color, 1.0);

        // Input fields with a Canopy focus ring.
        let field_rad = spf(8.0);
        canvas.draw_card(layout.ask_input, field_rad, pal().field, field_border(snapshot.prompt_focused));
        canvas.draw_card(
            layout.provider_input,
            field_rad,
            pal().field,
            field_border(snapshot.provider_focused),
        );

        // Workspace chip dot.
        let chip = layout.status_badge;
        let chip_dot = if !snapshot.workspace_ok {
            HOLD
        } else if snapshot.workspace_active {
            CANOPY_ORANGE
        } else {
            LANDED
        };
        let chip_cy = chip[1] as f32 + chip[3] as f32 / 2.0;
        canvas.fill_circle(chip[0] as f32 + spf(13.0), chip_cy, spf(3.5), chip_dot, 1.0);

        theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
            let text_left = pill[0] + spx(24);
            let text_avail = (pill[0] + pill[2] - text_left - spx(8)).max(0);
            draw_text(
                dc,
                snapshot.status_word,
                [text_left, pill[1], text_avail, pill[3]],
                pill_text_color,
                status_font,
                TEXT_LEFT,
            );

            let card = layout.ask_card;
            let hint = layout.shortcut_hint;
            draw_caption(
                dc,
                "ASK FREEFALL",
                [card[0] + spx(14), hint[1], spx(160), hint[3]],
                pal().caption_ink,
                DT_LEFT,
            );
            let keycaps = shortcut_keycaps(&layout);
            draw_text(
                dc,
                "Toggle",
                [keycaps[0][0] - spx(64), hint[1], spx(58), hint[3]],
                pal().caption_ink,
                cached_font(-11, FW_NORMAL.0 as i32),
                TEXT_RIGHT,
            );
            for (keycap, label) in keycaps.iter().zip(["Ctrl", "Space"]) {
                draw_text(
                    dc,
                    label,
                    *keycap,
                    pal().muted_ink,
                    cached_font(-10, FW_SEMIBOLD.0 as i32),
                    TEXT_CENTER,
                );
            }

            let voice = layout.voice_card;
            let voice_hint = layout.voice_hint;
            draw_caption(
                dc,
                "LIVE VOICE",
                [
                    voice[0] + spx(14),
                    voice_hint[1],
                    (voice_hint[0] - voice[0] - spx(24)).max(0),
                    voice_hint[3],
                ],
                pal().caption_ink,
                DT_LEFT,
            );
            let voice_keys = voice_keycaps(&layout);
            let hold_width = (voice_keys[0][0] - voice_hint[0] - spx(4)).max(0);
            if hold_width > spx(12) {
                draw_text(
                    dc,
                    "Hold",
                    [voice_hint[0], voice_hint[1], hold_width, voice_hint[3]],
                    pal().caption_ink,
                    cached_font(-11, FW_NORMAL.0 as i32),
                    TEXT_RIGHT,
                );
            }
            for (keycap, label) in voice_keys.iter().zip(["Ctrl", "Shift", "Space"]) {
                if keycap[2] > 0 && keycap[3] > 0 {
                    draw_text(
                        dc,
                        label,
                        *keycap,
                        pal().muted_ink,
                        cached_font(-10, FW_SEMIBOLD.0 as i32),
                        TEXT_CENTER,
                    );
                }
            }

            let workspace = layout.workspace_card;
            draw_caption(
                dc,
                "WORKSPACE",
                [workspace[0] + spx(14), chip[1], chip[0] - workspace[0] - spx(14), chip[3]],
                pal().caption_ink,
                DT_LEFT,
            );
            draw_text(
                dc,
                &snapshot.workspace_text,
                [chip[0] + spx(23), chip[1], chip[2] - spx(31), chip[3]],
                if snapshot.workspace_ok { pal().ink } else { pal().muted_ink },
                cached_font(-11, FW_MEDIUM.0 as i32),
                TEXT_LEFT,
            );
            draw_text(
                dc,
                "Off-screen keeps the target hidden from monitors",
                layout.offscreen_hint,
                pal().caption_ink,
                cached_font(-11, FW_NORMAL.0 as i32),
                TEXT_LEFT,
            );

            let provider = layout.provider_row;
            let field = layout.provider_input;
            draw_caption(
                dc,
                "PROVIDER",
                [provider[0] + spx(2), provider[1], field[0] - provider[0] - spx(4), provider[3]],
                pal().caption_ink,
                DT_LEFT,
            );
            let hint_x = field[0] + field[2] + spx(8);
            draw_text(
                dc,
                "Paseo / MCP",
                [hint_x, provider[1], (provider[0] + provider[2] - hint_x).max(0), provider[3]],
                pal().caption_ink,
                cached_font(-11, FW_NORMAL.0 as i32),
                TEXT_RIGHT,
            );

            let log_card = layout.activity_log_card;
            let caption_row = [log_card[0] + spx(14), log_card[1] + spx(10), log_card[2] - spx(28), spx(18)];
            draw_caption(dc, "ACTIVITY", caption_row, pal().caption_ink, DT_LEFT);
            draw_text(
                dc,
                "speech · actions · telemetry",
                caption_row,
                pal().caption_ink,
                cached_font(-10, FW_NORMAL.0 as i32),
                TEXT_RIGHT,
            );
        });
    }

    unsafe fn paint_confirm(hwnd: HWND, hdc: HDC) {
        let mut client = RECT::default();
        let _ = GetClientRect(hwnd, &mut client);
        let mut canvas = Canvas::new(client.right, client.bottom, pal().surface);
        canvas.fill_round_rect([16, 12, 3, 16], 1.5, HOLD, 1.0);
        canvas.fill_rect([16, 86, client.right - 32, 1], pal().card_border);
        theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
            draw_caption(dc, "CONFIRM ACTION", [26, 10, 240, 20], HOLD, DT_LEFT);
        });
    }

    const CRED_FIRST_ROW_Y: i32 = 60;
    const CRED_SAVED_PLACEHOLDER: &str = "Saved · type to replace";
    const CRED_ROW_PITCH: i32 = 32;
    const CRED_FIELD_H: i32 = 26;
    const CRED_FOOTER_Y: i32 = 302;

    fn cred_field_rect(idx: usize) -> [i32; 4] {
        [192, CRED_FIRST_ROW_Y + (idx as i32) * CRED_ROW_PITCH, 272, CRED_FIELD_H]
    }

    unsafe fn paint_creds(hwnd: HWND, hdc: HDC, present: &[bool]) {
        let mut client = RECT::default();
        let _ = GetClientRect(hwnd, &mut client);
        let mut canvas = Canvas::new(client.right, client.bottom, pal().surface);
        for (idx, _) in KNOWN_CREDENTIAL_KEYS.iter().enumerate() {
            let field = cred_field_rect(idx);
            let saved = present.get(idx).copied().unwrap_or(false);
            canvas.fill_circle(
                22.0,
                field[1] as f32 + field[3] as f32 / 2.0,
                3.5,
                if saved { LANDED } else { pal().button_border },
                1.0,
            );
            canvas.draw_card(field, 7.0, pal().field, pal().field_border);
        }
        canvas.fill_rect([18, CRED_FOOTER_Y - 10, client.right - 36, 1], pal().card_border);
        theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
            draw_text(
                dc,
                "Credentials",
                [18, 12, 300, 24],
                pal().ink,
                cached_font(-16, FW_SEMIBOLD.0 as i32),
                TEXT_LEFT,
            );
            draw_text(
                dc,
                "Stored in Windows Credential Manager · leave blank to keep existing",
                [18, 36, 444, 18],
                pal().caption_ink,
                cached_font(-11, FW_NORMAL.0 as i32),
                TEXT_LEFT,
            );
            for (idx, key) in KNOWN_CREDENTIAL_KEYS.iter().enumerate() {
                let field = cred_field_rect(idx);
                let saved = present.get(idx).copied().unwrap_or(false);
                draw_text(
                    dc,
                    key,
                    [32, field[1], 152, field[3]],
                    if saved { pal().ink } else { pal().muted_ink },
                    cached_font(-11, FW_SEMIBOLD.0 as i32),
                    TEXT_LEFT,
                );
            }
            draw_text(
                dc,
                "Secrets never leave this PC.",
                [18, CRED_FOOTER_Y, 228, 32],
                pal().caption_ink,
                cached_font(-11, FW_NORMAL.0 as i32),
                TEXT_LEFT,
            );
        });
    }

    unsafe fn paint_hud(hdc: HDC) {
        let (word, color, metrics) = STATE.with(|cell| {
            let guard = cell.try_borrow().ok();
            if let Some(state) = guard.as_ref().and_then(|guard| guard.as_ref()) {
                hud_presentation(state)
            } else {
                ("Paused", pal().muted_ink, String::new())
            }
        });
        let mut canvas = Canvas::new(320, 46, pal().surface);
        canvas.stroke_round_rect([0, 0, 320, 46], 14.0, pal().panel_border, 1.0);
        canvas.fill_drop_mark([10, 11, 24, 24], CANOPY_BORDER, CANOPY_DEEP);
        canvas.fill_circle(46.0, 23.0, 3.5, color, 1.0);
        let label = format!("Freefall · {word}");
        theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
            draw_text(
                dc,
                &label,
                [56, 8, 140, 30],
                pal().ink,
                cached_font(-13, FW_SEMIBOLD.0 as i32),
                TEXT_LEFT,
            );
            if !metrics.is_empty() {
                draw_text(
                    dc,
                    &metrics,
                    [190, 8, 118, 30],
                    pal().muted_ink,
                    cached_font(-11, FW_MEDIUM.0 as i32),
                    TEXT_RIGHT,
                );
            }
        });
    }

    /// Placeholder cue painted by an EDIT subclass whenever the edit is empty.
    /// It works without a comctl32 v6 manifest (unlike `EM_SETCUEBANNER`).
    struct EditSubclass {
        old_proc: isize,
        placeholder: String,
        was_empty: bool,
    }

    unsafe fn install_edit_placeholder(edit: HWND, placeholder: &str) {
        let old_proc = GetWindowLongPtrW(edit, GWLP_WNDPROC);
        if old_proc == 0 {
            return;
        }
        let was_empty = GetWindowTextLengthW(edit) == 0;
        EDIT_SUBCLASSES.with(|map| {
            map.borrow_mut().insert(
                edit.0 as isize,
                EditSubclass {
                    old_proc,
                    placeholder: placeholder.to_string(),
                    was_empty,
                },
            );
        });
        let new_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT =
            edit_subclass_proc;
        let _ = SetWindowLongPtrW(edit, GWLP_WNDPROC, new_proc as usize as isize);
    }

    unsafe fn set_edit_placeholder(edit: HWND, placeholder: &str) {
        EDIT_SUBCLASSES.with(|map| {
            if let Some(entry) = map.borrow_mut().get_mut(&(edit.0 as isize)) {
                entry.placeholder = placeholder.to_string();
            }
        });
        let _ = InvalidateRect(edit, None, true);
    }

    /// Messages after which an EDIT's text may have changed: key input, IME,
    /// WM_SETTEXT, EM_REPLACESEL, EM_UNDO and the clipboard edits.
    fn may_change_text(msg: u32) -> bool {
        matches!(
            msg,
            0x0100 | 0x0102 | 0x0286 | 0x000C | 0x00C2 | 0x00C7 | 0x0300 | 0x0302 | 0x0303 | 0x0304
        )
    }

    unsafe extern "system" fn edit_subclass_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let key = hwnd.0 as isize;
        let entry = EDIT_SUBCLASSES.with(|map| {
            map.borrow()
                .get(&key)
                .map(|entry| (entry.old_proc, entry.placeholder.clone()))
        });
        let Some((old_raw, placeholder)) = entry else {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        };
        let old_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT =
            std::mem::transmute(old_raw as usize);
        if msg == WM_PAINT && !placeholder.is_empty() && GetWindowTextLengthW(hwnd) == 0 {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let _ = HideCaret(hwnd);
            let mut client = RECT::default();
            let _ = GetClientRect(hwnd, &mut client);
            fill_solid_rect(hdc, rect_array(client), pal().field);
            let font =
                HFONT(SendMessageW(hwnd, WM_GETFONT_MSG, WPARAM(0), LPARAM(0)).0 as *mut c_void);
            draw_text(
                hdc,
                &placeholder,
                [1, 0, (client.right - 1).max(0), client.bottom],
                pal().placeholder,
                font,
                TEXT_LEFT,
            );
            let _ = ShowCaret(hwnd);
            let _ = EndPaint(hwnd, &ps);
            return LRESULT(0);
        }
        if msg == WM_NCDESTROY_MSG {
            EDIT_SUBCLASSES.with(|map| {
                map.borrow_mut().remove(&key);
            });
            let _ = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, old_raw);
            return CallWindowProcW(Some(old_proc), hwnd, msg, wparam, lparam);
        }
        let result = CallWindowProcW(Some(old_proc), hwnd, msg, wparam, lparam);
        if may_change_text(msg) {
            let empty = GetWindowTextLengthW(hwnd) == 0;
            let changed = EDIT_SUBCLASSES.with(|map| {
                map.borrow_mut()
                    .get_mut(&key)
                    .map(|entry| std::mem::replace(&mut entry.was_empty, empty) != empty)
                    .unwrap_or(false)
            });
            if changed {
                let _ = InvalidateRect(hwnd, None, true);
            }
        }
        result
    }

    unsafe fn paint_ghost(hdc: HDC) {
        fill_solid_rect(hdc, [0, 0, 32, 32], 0x0000_0000);
        let brush = cached_brush(CANOPY_ORANGE);
        let pen = CreatePen(PS_SOLID, 2, COLORREF(pal().ink));
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, HGDIOBJ(pen.0));
        let arrow = [
            POINT { x: 2, y: 2 },
            POINT { x: 2, y: 24 },
            POINT { x: 8, y: 19 },
            POINT { x: 13, y: 29 },
            POINT { x: 17, y: 27 },
            POINT { x: 12, y: 17 },
            POINT { x: 20, y: 17 },
        ];
        let _ = Polygon(hdc, &arrow);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        let _ = DeleteObject(HGDIOBJ(pen.0));
    }


    unsafe fn primary_work_area() -> (i32, i32, i32, i32) {
        let mut rect = RECT::default();
        let ok = SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some((&mut rect as *mut RECT).cast()),
            Default::default(),
        )
        .is_ok();
        if ok && rect.right > rect.left && rect.bottom > rect.top {
            (rect.left, rect.top, rect.right, rect.bottom)
        } else {
            (
                0,
                0,
                GetSystemMetrics(SM_CXSCREEN).max(640),
                GetSystemMetrics(SM_CYSCREEN).max(480),
            )
        }
    }

    unsafe fn window_outer_size_for_dpi(
        style: WINDOW_STYLE,
        exstyle: WINDOW_EX_STYLE,
        client_w: i32,
        client_h: i32,
        dpi: u32,
    ) -> (i32, i32) {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: client_w,
            bottom: client_h,
        };
        if AdjustWindowRectExForDpi(&mut rect, style.0, 0, exstyle.0, dpi.clamp(72, 384)) == 0 {
            let _ = AdjustWindowRectEx(&mut rect, style, false, exstyle);
        }
        (
            (rect.right - rect.left).max(client_w),
            (rect.bottom - rect.top).max(client_h),
        )
    }

    unsafe fn window_outer_size(
        style: WINDOW_STYLE,
        exstyle: WINDOW_EX_STYLE,
        client_w: i32,
        client_h: i32,
    ) -> (i32, i32) {
        window_outer_size_for_dpi(style, exstyle, client_w, client_h, current_dpi())
    }

    unsafe fn exclude_from_capture(hwnd: HWND) {
        if std::env::var("FREEFALL_OVERLAY_ALLOW_CAPTURE").as_deref() == Ok("1") {
            return;
        }
        let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
    }

    unsafe fn combo_old_proc(
        hwnd: HWND,
    ) -> Option<unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT> {
        let raw = GetWindowLongPtrW(hwnd, GWLP_USERDATA);
        if raw == 0 {
            None
        } else {
            Some(std::mem::transmute(raw as usize))
        }
    }

    unsafe fn combo_selection_text(
        hwnd: HWND,
        old_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT,
    ) -> String {
        let index = CallWindowProcW(
            Some(old_proc),
            hwnd,
            CB_GETCURSEL_MSG,
            WPARAM(0),
            LPARAM(0),
        )
        .0 as i32;
        if index < 0 {
            return String::new();
        }
        let len = CallWindowProcW(
            Some(old_proc),
            hwnd,
            CB_GETLBTEXTLEN_MSG,
            WPARAM(index as usize),
            LPARAM(0),
        )
        .0;
        if len <= 0 {
            return String::new();
        }
        let mut buffer = vec![0u16; len as usize + 1];
        CallWindowProcW(
            Some(old_proc),
            hwnd,
            CB_GETLBTEXT_MSG,
            WPARAM(index as usize),
            LPARAM(buffer.as_mut_ptr() as isize),
        );
        let end = buffer
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(buffer.len());
        String::from_utf16_lossy(&buffer[..end])
    }

    unsafe fn paint_combo_client(
        hwnd: HWND,
        hdc: HDC,
        old_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT,
    ) {
        let mut client = RECT::default();
        if GetClientRect(hwnd, &mut client).is_err() {
            return;
        }
        let width = client.right.max(1);
        let height = client.bottom.max(1);
        let mut canvas = control_backdrop(hwnd, width, height);
        canvas.draw_card([0, 0, width, height], spf(8.0), pal().field, field_border(GetFocus() == hwnd));
        let chevron_x = (width - spx(18)) as f32;
        let chevron_y = height as f32 / 2.0;
        let cs = spf(1.0);
        canvas.stroke_polyline(
            &[
                (chevron_x - 4.0 * cs, chevron_y - 2.0 * cs),
                (chevron_x, chevron_y + 2.0 * cs),
                (chevron_x + 4.0 * cs, chevron_y - 2.0 * cs),
            ],
            1.6 * cs,
            pal().muted_ink,
            1.0,
        );
        let text = combo_selection_text(hwnd, old_proc);
        let font_height = if height < spx(32) { -12 } else { -13 };
        theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
            draw_text(
                dc,
                &text,
                [spx(12), 0, (width - spx(40)).max(0), height],
                pal().ink,
                cached_font(font_height, FW_NORMAL.0 as i32),
                TEXT_LEFT,
            );
        });
    }

    unsafe extern "system" fn combo_subclass_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let Some(old_proc) = combo_old_proc(hwnd) else {
                    return DefWindowProcW(hwnd, msg, wparam, lparam);
                };
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                paint_combo_client(hwnd, hdc, old_proc);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_NCPAINT => LRESULT(0),
            WM_NCACTIVATE => LRESULT(1),
            WM_SETFOCUS_MSG | WM_KILLFOCUS_MSG => {
                let Some(old_proc) = combo_old_proc(hwnd) else {
                    return DefWindowProcW(hwnd, msg, wparam, lparam);
                };
                let result = CallWindowProcW(Some(old_proc), hwnd, msg, wparam, lparam);
                let _ = InvalidateRect(hwnd, None, false);
                result
            }
            _ => {
                let Some(old_proc) = combo_old_proc(hwnd) else {
                    return DefWindowProcW(hwnd, msg, wparam, lparam);
                };
                CallWindowProcW(Some(old_proc), hwnd, msg, wparam, lparam)
            }
        }
    }

    unsafe fn install_combo_subclass(combo: HWND) {
        let old_proc = GetWindowLongPtrW(combo, GWLP_WNDPROC);
        if old_proc == 0 {
            return;
        }
        let _ = SetWindowLongPtrW(combo, GWLP_USERDATA, old_proc);
        let new_proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT =
            combo_subclass_proc;
        let _ = SetWindowLongPtrW(combo, GWLP_WNDPROC, new_proc as usize as isize);
        let _ = InvalidateRect(combo, None, true);
    }

    unsafe fn create_owner_combo(
        hinstance: HINSTANCE,
        parent: HWND,
        id: usize,
        rect: [i32; 4],
        dropdown_height: i32,
        font_height: i32,
    ) -> windows::core::Result<HWND> {
        let combo = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("COMBOBOX"),
            w!(""),
            WS_CHILD
                | WS_VISIBLE
                | WS_TABSTOP
                | WINDOW_STYLE(
                    (CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS) as u32,
                ),
            rect[0],
            rect[1],
            rect[2],
            dropdown_height,
            parent,
            HMENU(id as isize as *mut c_void),
            hinstance,
            None,
        )?;
        set_control_font(combo, font_height, FW_NORMAL.0 as i32);
        // The selection field height fixes the closed combo height; the combo
        // adds 6 px of frame, which the subclass paints as the field.
        SendMessageW(
            combo,
            CB_SETITEMHEIGHT_MSG,
            WPARAM((-1isize) as usize),
            LPARAM((rect[3] - 6).max(16) as isize),
        );
        SendMessageW(combo, CB_SETITEMHEIGHT_MSG, WPARAM(0), LPARAM(spx(28).max(20) as isize));
        SendMessageW(
            combo,
            CB_SETDROPPEDWIDTH_MSG,
            WPARAM(0),
            LPARAM(rect[2] as isize),
        );
        install_combo_subclass(combo);
        Ok(combo)
    }

    unsafe fn populate_voice_profiles(combo: HWND) {
        SendMessageW(combo, CB_RESETCONTENT_MSG, WPARAM(0), LPARAM(0));
        for label in VOICE_PROFILES {
            let wide = to_wide(label);
            SendMessageW(
                combo,
                CB_ADDSTRING_MSG,
                WPARAM(0),
                LPARAM(wide.as_ptr() as isize),
            );
        }
        SendMessageW(combo, CB_SETCURSEL_MSG, WPARAM(0), LPARAM(0));
    }

    unsafe fn toggle_panel(hwnd: HWND) {
        if IsWindowVisible(hwnd).as_bool() {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
            } else {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
        } else {
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
        }
    }

    unsafe fn append_log(state: &mut GuiRuntime, line: &str) {
        if state.logs.len() > 16_000 {
            let mut cut = state.logs.len() - 8_000;
            while cut < state.logs.len() && !state.logs.is_char_boundary(cut) {
                cut += 1;
            }
            if cut < state.logs.len() {
                state.logs.drain(..cut);
            }
        }
        if !state.logs.is_empty() {
            state.logs.push_str("\r\n");
        }
        state.logs.push_str(line);
        set_window_string(state.controls.log_edit, &state.logs);
        let end = state.logs.encode_utf16().count();
        SendMessageW(
            state.controls.log_edit,
            EM_SETSEL_MSG,
            WPARAM(end),
            LPARAM(end as isize),
        );
        SendMessageW(
            state.controls.log_edit,
            EM_SCROLLCARET_MSG,
            WPARAM(0),
            LPARAM(0),
        );
    }

    /// Repaints the rounded field ring around a focused/unfocused edit.
    unsafe fn invalidate_field(panel: HWND, field: [i32; 4]) {
        let rect = RECT {
            left: field[0] - 1,
            top: field[1] - 1,
            right: field[0] + field[2] + 1,
            bottom: field[1] + field[3] + 1,
        };
        let _ = InvalidateRect(panel, Some(&rect), false);
    }

    /// Open PiP becomes the primary action once a concrete target app is
    /// selected; with the full-display entry it stays a calm tinted button.
    unsafe fn sync_pip_open_emphasis(state: &GuiRuntime) {
        let index = SendMessageW(state.controls.target_combo, CB_GETCURSEL_MSG, WPARAM(0), LPARAM(0)).0;
        set_button_flag(state.controls.pip_open_btn, index > 0);
    }

    unsafe fn set_button_flag(button: HWND, flag: bool) {
        let value = if flag { 1 } else { 0 };
        if GetWindowLongPtrW(button, GWLP_USERDATA) != value {
            let _ = SetWindowLongPtrW(button, GWLP_USERDATA, value);
            let _ = InvalidateRect(button, None, false);
        }
    }

    unsafe fn sync_voice_toggle(state: &GuiRuntime) {
        let button = state.controls.voice_toggle;
        set_window_string(button, state.voice_mode.label());
        let _ = SetWindowLongPtrW(
            button,
            GWLP_USERDATA,
            state.voice_mode as usize as isize,
        );
        let _ = InvalidateRect(button, None, false);
    }

    unsafe fn send_voice_mode(state: &GuiRuntime) {
        if let Some(tx) = state.cmd_tx.as_ref() {
            let _ = tx.send(UiCommand::VoiceSetMode {
                mode: state.voice_mode.wire_name().to_string(),
                profile: voice_profile_id(state.voice_profile_index).to_string(),
            });
        }
    }

    unsafe fn start_mic_capture(state: &mut GuiRuntime) -> bool {
        if state.mic_capture.is_some() {
            return true;
        }
        match PcmMicCapture::start() {
            Ok((capture, rx)) => {
                state.mic_capture = Some(capture);
                state.mic_rx = Some(rx);
                true
            }
            Err(err) => {
                append_log(state, &format!("Mic capture error: {err:#}"));
                false
            }
        }
    }

    unsafe fn stop_mic_capture(state: &mut GuiRuntime, flush_to_brain: bool) {
        if let Some(rx) = state.mic_rx.take() {
            while let Ok(chunk) = rx.try_recv() {
                if flush_to_brain {
                    if let Some(tx) = state.cmd_tx.as_ref() {
                        let _ = tx.send(UiCommand::VoiceAudioPcm(chunk));
                    }
                }
            }
        }
        if let Some(mut capture) = state.mic_capture.take() {
            capture.stop();
        }
        state.ptt_recording = false;
    }

    unsafe fn handle_hotkey_event(state: &mut GuiRuntime, event: HotkeyEvent) {
        match event {
            HotkeyEvent::PttDown => {
                if state.voice_mode == VoiceMicMode::Off {
                    state.voice_mode = VoiceMicMode::Ptt;
                    sync_voice_toggle(state);
                    send_voice_mode(state);
                }
                if !state.ptt_recording {
                    if start_mic_capture(state) {
                        state.ptt_recording = true;
                        if let Some(tx) = state.cmd_tx.as_ref() {
                            let _ = tx.send(UiCommand::VoicePttStart);
                        }
                        if let Some(ov) = state.overlay.as_ref() {
                            ov.set_status("Recording", OverlayBuddyState::Recording);
                        }
                    }
                }
            }
            HotkeyEvent::PttUp => {
                if state.ptt_recording {
                    stop_mic_capture(state, true);
                    if let Some(tx) = state.cmd_tx.as_ref() {
                        let _ = tx.send(UiCommand::VoicePttStop);
                    }
                    if let Some(ov) = state.overlay.as_ref() {
                        ov.set_status("Transcribing", OverlayBuddyState::Transcribing);
                    }
                }
            }
            HotkeyEvent::ToggleLiveVoice => {
                cycle_voice_mode(state);
            }
            HotkeyEvent::Cancel => {
                if state.ptt_recording {
                    stop_mic_capture(state, false);
                    if let Some(tx) = state.cmd_tx.as_ref() {
                        let _ = tx.send(UiCommand::VoicePttStop);
                    }
                }
                if let Some(tx) = state.cmd_tx.as_ref() {
                    let _ = tx.send(UiCommand::StopTask);
                }
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status("Listening", OverlayBuddyState::Listening);
                }
            }
        }
    }

    unsafe fn cycle_voice_mode(state: &mut GuiRuntime) {
        state.voice_mode = state.voice_mode.next();
        state.vad.reset();
        sync_voice_toggle(state);
        append_log(state, &format!("Voice mode: {}", state.voice_mode.label()));
        send_voice_mode(state);
        match state.voice_mode {
            VoiceMicMode::Off => {
                let was_recording = state.ptt_recording;
                stop_mic_capture(state, false);
                if was_recording {
                    if let Some(tx) = state.cmd_tx.as_ref() {
                        let _ = tx.send(UiCommand::VoicePttStop);
                    }
                }
            }
            VoiceMicMode::Live => {
                if state.cmd_tx.is_some() {
                    if start_mic_capture(state) {
                        append_log(
                            state,
                            "Live Voice armed (VAD + local Cohere Nano on Arc 140T): speak anytime.",
                        );
                    }
                } else {
                    append_log(
                        state,
                        "Live Voice selected — click Connect to activate microphone & local STT.",
                    );
                }
            }
            VoiceMicMode::Ptt => {
                if !state.ptt_recording {
                    stop_mic_capture(state, false);
                }
                append_log(state, "PTT armed: hold Ctrl+Shift+Space to speak.");
            }
        }
    }

    unsafe fn handle_voice_profile_change(state: &mut GuiRuntime) {
        let index = SendMessageW(
            state.controls.voice_profile_combo,
            CB_GETCURSEL_MSG,
            WPARAM(0),
            LPARAM(0),
        )
        .0;
        let index = if index < 0 { 0 } else { index as usize };
        state.voice_profile_index = index;
        let label = VOICE_PROFILES
            .get(state.voice_profile_index)
            .copied()
            .unwrap_or(VOICE_PROFILES[0]);
        append_log(state, &format!("Voice profile: {label}"));
        send_voice_mode(state);
    }

    unsafe fn push_target_choice(
        combo: HWND,
        choices: &mut Vec<TargetChoice>,
        label: &str,
        session_target: Option<String>,
        hwnd: Option<u64>,
    ) {
        let wide = to_wide(label);
        SendMessageW(
            combo,
            CB_ADDSTRING_MSG,
            WPARAM(0),
            LPARAM(wide.as_ptr() as isize),
        );
        choices.push(TargetChoice {
            session_target,
            hwnd,
        });
    }

    unsafe fn populate_targets(state: &mut GuiRuntime) {
        let combo = state.controls.target_combo;
        SendMessageW(combo, CB_RESETCONTENT_MSG, WPARAM(0), LPARAM(0));
        state.target_choices.clear();
        push_target_choice(
            combo,
            &mut state.target_choices,
            "(Full Display · Drive)",
            None,
            None,
        );
        if let Ok(windows) = list_visible_windows() {
            for window in windows.into_iter().take(40) {
                let label = if window.exe.is_empty() {
                    window.title.clone()
                } else if window.title.is_empty() {
                    window.exe.clone()
                } else {
                    format!("{} - {}", window.exe, window.title)
                };
                let session_target = if !window.exe.is_empty() {
                    Some(window.exe.clone())
                } else if !window.title.is_empty() {
                    Some(window.title.clone())
                } else {
                    None
                };
                if session_target.is_none() {
                    continue;
                }
                push_target_choice(
                    combo,
                    &mut state.target_choices,
                    &label,
                    session_target,
                    Some(window.id),
                );
            }
        }
        SendMessageW(combo, CB_SETCURSEL_MSG, WPARAM(0), LPARAM(0));
        sync_pip_open_emphasis(state);
    }

    unsafe fn current_target_choice(state: &GuiRuntime) -> Option<TargetChoice> {
        let index = SendMessageW(
            state.controls.target_combo,
            CB_GETCURSEL_MSG,
            WPARAM(0),
            LPARAM(0),
        )
        .0;
        if index < 0 {
            return None;
        }
        state.target_choices.get(index as usize).cloned()
    }

    fn refresh_workspace_status(state: &mut GuiRuntime) {
        let status = freefall_app::platform::workspace::detect_workspace_status();
        let mode_label = match status.recommended_mode.as_str() {
            "vdd" => "VDD",
            "pip" => "PiP · Offscreen",
            "rdp-child" => "RDP Ready",
            _ => "Unavailable",
        };
        let display_count = status.displays.len();
        let display_word = if display_count == 1 { "display" } else { "displays" };
        state.workspace_ok = mode_label != "Unavailable";
        state.workspace_active = status.active_pip_open;
        state.workspace_text = format!("{mode_label} · {display_count} {display_word}");
        state.last_workspace_refresh = Instant::now();
        unsafe { set_button_flag(state.controls.pip_close_btn, state.workspace_active) };
    }

    unsafe fn relayout_panel_for_dpi(panel: HWND, state: &GuiRuntime) {
        let dpi = current_dpi();
        let layout = panel_layout();
        let pills = theme::two_mode_pills(layout.mode_track, dpi);
        let checks = theme::two_checkbox_rects(layout.checkboxes_row, dpi);
        let place = |hwnd: HWND, r: [i32; 4]| {
            let _ = MoveWindow(hwnd, r[0], r[1], r[2], r[3], true);
        };
        place(state.controls.connect_btn, layout.connect_button);
        place(state.controls.creds_btn, layout.creds_button);
        set_control_font(state.controls.prompt_edit, -14, FW_NORMAL.0 as i32);
        let prompt_font = cached_font(-14, FW_NORMAL.0 as i32);
        place(state.controls.prompt_edit, field_edit_rect(layout.ask_input, prompt_font, spx(12)));
        place(state.controls.send_btn, layout.send_button);
        place(state.controls.stop_btn, layout.stop_button);
        place(state.controls.mode_buttons[0], pills[0]);
        place(state.controls.mode_buttons[1], pills[1]);
        place(state.controls.keep_awake_btn, checks[0]);
        place(state.controls.auto_approve_btn, checks[1]);
        place(state.controls.voice_toggle, layout.voice_toggle);
        set_control_font(state.controls.voice_profile_combo, -12, FW_NORMAL.0 as i32);
        let vp = layout.voice_profile_combo;
        let _ = MoveWindow(state.controls.voice_profile_combo, vp[0], vp[1], vp[2], spx(168), true);
        SendMessageW(
            state.controls.voice_profile_combo,
            CB_SETITEMHEIGHT_MSG,
            WPARAM((-1isize) as usize),
            LPARAM((vp[3] - 6).max(16) as isize),
        );
        SendMessageW(state.controls.voice_profile_combo, CB_SETITEMHEIGHT_MSG, WPARAM(0), LPARAM(spx(28).max(20) as isize));
        SendMessageW(state.controls.voice_profile_combo, CB_SETDROPPEDWIDTH_MSG, WPARAM(0), LPARAM(vp[2] as isize));

        place(state.controls.refresh_btn, layout.refresh_button);
        set_control_font(state.controls.target_combo, -13, FW_NORMAL.0 as i32);
        let tc = layout.target_combo;
        let _ = MoveWindow(state.controls.target_combo, tc[0], tc[1], tc[2], spx(280), true);
        SendMessageW(
            state.controls.target_combo,
            CB_SETITEMHEIGHT_MSG,
            WPARAM((-1isize) as usize),
            LPARAM((tc[3] - 6).max(16) as isize),
        );
        SendMessageW(state.controls.target_combo, CB_SETITEMHEIGHT_MSG, WPARAM(0), LPARAM(spx(28).max(20) as isize));
        SendMessageW(state.controls.target_combo, CB_SETDROPPEDWIDTH_MSG, WPARAM(0), LPARAM(tc[2] as isize));

        place(state.controls.pip_open_btn, layout.open_pip_button);
        place(state.controls.pip_unpark_btn, layout.unpark_button);
        place(state.controls.pip_close_btn, layout.close_pip_button);
        place(state.controls.offscreen_btn, layout.offscreen_toggle);

        set_control_font(state.controls.provider_edit, -13, FW_NORMAL.0 as i32);
        let provider_font = cached_font(-13, FW_NORMAL.0 as i32);
        place(state.controls.provider_edit, field_edit_rect(layout.provider_input, provider_font, spx(12)));

        set_control_font(state.controls.log_edit, -12, FW_NORMAL.0 as i32);
        place(state.controls.log_edit, layout.activity_log);

        PANEL_CHROME.with(|chrome| chrome.borrow_mut().take());
        let _ = RedrawWindow(
            panel,
            None,
            None,
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN,
        );
    }

    fn ui_prefs_path() -> Option<std::path::PathBuf> {
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("USERPROFILE"))?;
        Some(std::path::PathBuf::from(base).join("Freefall").join("ui_prefs.txt"))
    }

    fn parse_mode_index(raw: &str) -> Option<usize> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "drive" | "full" | "full-control" | "1" => Some(1),
            "background" | "bg" | "hands-free" | "0" => Some(0),
            _ => None,
        }
    }

    fn load_persisted_mode() -> Option<String> {
        let path = ui_prefs_path()?;
        let content = std::fs::read_to_string(path).ok()?;
        for line in content.lines() {
            if let Some(val) = line.trim().strip_prefix("mode=") {
                return Some(val.trim().to_string());
            }
        }
        None
    }

    fn save_persisted_mode(index: usize) {
        let Some(path) = ui_prefs_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let val = if index == 1 { "drive" } else { "background" };
        let _ = std::fs::write(path, format!("mode={val}\n"));
    }

    fn resolve_initial_mode_index(
        cli_mode: Option<&str>,
        env_mode: Option<&str>,
        persisted_mode: Option<&str>,
    ) -> usize {
        for candidate in [cli_mode, env_mode, persisted_mode].into_iter().flatten() {
            if let Some(idx) = parse_mode_index(candidate) {
                return idx;
            }
        }
        0
    }

    unsafe fn select_mode(state: &mut GuiRuntime, index: usize) {
        let index = index.min(1);
        let changed = state.mode_index != index;
        state.mode_index = index;
        state.drive_consent = index == 1;
        save_persisted_mode(index);
        for (idx, button) in state.controls.mode_buttons.iter().enumerate() {
            let _ = SetWindowLongPtrW(
                *button,
                GWLP_USERDATA,
                if idx == index { 1 } else { 0 },
            );
            let _ = InvalidateRect(*button, None, true);
        }
        let _ = InvalidateRect(state.controls.panel, None, false);
        if state.session_active && changed {
            append_log(
                state,
                if index == 1 {
                    "Switching live session to Drive (Full Control)..."
                } else {
                    "Switching live session to Background (Hands-Free)..."
                },
            );
            // Reconnect seamlessly with the new mode & drive_consent so MCP
            // sees the new mode immediately without a manual Disconnect/Connect.
            start_or_stop_session(state);
            start_or_stop_session(state);
        }
    }

    unsafe fn toggle_checkbox(state: &mut GuiRuntime, hwnd: HWND, id: usize) {
        let next = GetWindowLongPtrW(hwnd, GWLP_USERDATA) == 0;
        let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, if next { 1 } else { 0 });
        match id {
            ID_KEEP_AWAKE => state.keep_awake = next,
            ID_AUTO_APPROVE => {
                state.auto_approve = next;
                let mode = if next { "auto" } else { "per-task" };
                append_log(
                    state,
                    if next {
                        "Approval: Auto-Approve (all allowed, hard-deny stays active)."
                    } else {
                        "Approval: Once per task (1x confirm per task)."
                    },
                );
                if let Some(tx) = state.cmd_tx.as_ref() {
                    let _ = tx.send(UiCommand::SetApprovalMode(mode.to_string()));
                }
            }
            ID_OFFSCREEN => state.offscreen = next,
            _ => {}
        }
        let _ = InvalidateRect(hwnd, None, true);
    }

    const DRIVE_BORDER_HOLD_MS: u64 = 7_000;

    fn is_active_drive_label(label: &str) -> bool {
        matches!(
            label.trim().to_ascii_lowercase().as_str(),
            "working" | "acting" | "executing" | "thinking" | "pointing" | "running" | "driving"
        )
    }

    fn is_immediate_border_off_label(label: &str) -> bool {
        matches!(
            label.trim().to_ascii_lowercase().as_str(),
            "paused" | "offline" | "idle" | "error" | "failed" | "stopped" | "done" | "landed"
        )
    }

    unsafe fn touch_drive_border_hold(state: &mut GuiRuntime) {
        if state.activity.is_active() && state.session_active && state.mode_index == 1 {
            state.drive_border_hold_until =
                Some(Instant::now() + Duration::from_millis(DRIVE_BORDER_HOLD_MS));
            sync_drive_border(state);
        }
    }

    unsafe fn sync_drive_border(state: &mut GuiRuntime) {
        if !state.activity.is_active()
            || !state.session_active
            || state.mode_index != 1
            || is_immediate_border_off_label(&state.hud_label)
        {
            state.drive_border_hold_until = None;
        } else if is_active_drive_label(&state.hud_label) {
            state.drive_border_hold_until =
                Some(Instant::now() + Duration::from_millis(DRIVE_BORDER_HOLD_MS));
        }
        let held = state
            .drive_border_hold_until
            .map_or(false, |until| Instant::now() < until);
        let active = state.activity.is_active()
            && state.session_active
            && state.mode_index == 1
            && (is_active_drive_label(&state.hud_label) || held);
        if let Some(ov) = state.overlay.as_ref() {
            ov.set_drive_border(active);
        }
    }

    unsafe fn sync_activity_state(state: &mut GuiRuntime) {
        let active = state.activity.is_active();
        if state.activity_active == active {
            return;
        }
        state.activity_active = active;
        if let Some(ov) = state.overlay.as_ref() {
            ov.set_paused(!active);
        }
        sync_drive_border(state);
    }

    unsafe fn set_connect_state(state: &mut GuiRuntime, connected: bool) {
        state.session_active = connected;
        set_window_string(
            state.controls.connect_btn,
            if connected { "Disconnect" } else { "Connect" },
        );
        let _ = SetWindowLongPtrW(
            state.controls.connect_btn,
            GWLP_USERDATA,
            if connected { 1 } else { 0 },
        );
        let _ = InvalidateRect(state.controls.connect_btn, None, true);
        set_button_flag(state.controls.stop_btn, connected);
        sync_drive_border(state);
        let _ = InvalidateRect(state.controls.panel, None, false);
        if let Some(hud) = state.controls.hud {
            let _ = InvalidateRect(hud, None, false);
        }
    }

    unsafe fn start_or_stop_session(state: &mut GuiRuntime) {
        if let Some(tx) = state.cmd_tx.take() {
            let _ = tx.send(UiCommand::Disconnect);
            if let Some(mut child) = state.brain_child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            state.hud_label = "Paused".to_string();
            state.hud_metrics.clear();
            state.ghost_hide_at = None;
            if let Some(ghost) = state.controls.ghost {
                let _ = ShowWindow(ghost, SW_HIDE);
            }
            set_connect_state(state, false);
            stop_mic_capture(state, false);
            append_log(state, "Disconnected session and stopped Brain.");
            return;
        }

        let mode = match state.mode_index {
            1 => "drive",
            _ => "background",
        }
        .to_string();
        state.drive_consent = state.mode_index == 1;
        let target_app = current_target_choice(state).and_then(|choice| choice.session_target);
        let provider = get_window_string(state.controls.provider_edit);
        let provider_trimmed = provider.trim();
        let spawn_provider = if provider_trimmed.is_empty()
            || provider_trimmed.eq_ignore_ascii_case(DEFAULT_PROVIDER_SPEC)
        {
            "openrouter:google/gemini-3.1-flash-lite".to_string()
        } else {
            provider_trimmed.to_string()
        };

        let store = WinCredentialStore::default();
        let brain_running = TcpStream::connect_timeout(
            &"127.0.0.1:8765".parse().unwrap(),
            Duration::from_millis(120),
        )
        .is_ok();
        if !brain_running {
            match spawn_brain_process(8765, &spawn_provider, "local", None, None, &store) {
                Ok(child) => {
                    state.brain_child = Some(child);
                    append_log(
                        state,
                        &format!(
                            "Started Freefall Brain (provider={spawn_provider}) on 127.0.0.1:8765"
                        ),
                    );
                    std::thread::sleep(Duration::from_millis(650));
                }
                Err(err) => {
                    append_log(
                        state,
                        &format!("Warning: could not auto-launch Brain: {err}"),
                    );
                }
            }
        }

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        state.cmd_tx = Some(cmd_tx);
        let ui_tx = state.ui_tx.clone();
        let max_edge = std::env::var("FREEFALL_MAX_EDGE")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .map(|value| (value > 0).then_some(value))
            .unwrap_or(Some(1024));
        let config = SessionRunConfig {
            url: "ws://127.0.0.1:8765/v1/session".into(),
            mode,
            drive_consent: state.drive_consent,
            approval_mode: Some(if state.auto_approve {
                "auto".into()
            } else {
                "per-task".into()
            }),
            target_app,
            keep_awake: state.keep_awake,
            fps: 4.0,
            max_edge,
            initial_text: None,
            activity: Arc::clone(&state.activity),
        };
        state.rt.spawn(async move {
            if let Err(err) = run_client_session(config, ui_tx.clone(), cmd_rx).await {
                let _ = ui_tx.send(UiBridgeEvent::Error(format!("{err:#}")));
                let _ = ui_tx.send(UiBridgeEvent::Disconnected);
            }
        });
        state.hud_label = "Listening".to_string();
        set_connect_state(state, true);
    }

    unsafe fn handle_workspace_action(state: &mut GuiRuntime, op: &str) {
        let target = if op == "pip_open" {
            current_target_choice(state).and_then(|choice| {
                choice
                    .hwnd
                    .map(|hwnd| hwnd.to_string())
                    .or(choice.session_target)
            })
        } else {
            None
        };
        let offscreen = if op == "pip_open" {
            Some(state.offscreen)
        } else {
            None
        };
        let result = freefall_app::platform::workspace::handle_workspace_op_ex(
            op,
            Some("auto"),
            target.as_deref(),
            None,
            &[],
            None,
            None,
            None,
            offscreen,
        );
        match result {
            Ok(value) => {
                let line = match op {
                    "pip_open" => {
                        let mode = value
                            .get("mode")
                            .and_then(|value| value.as_str())
                            .unwrap_or("auto");
                        let title = value
                            .get("title")
                            .and_then(|value| value.as_str())
                            .unwrap_or("");
                        let parked = value
                            .get("parked_offscreen")
                            .and_then(|value| value.as_bool())
                            .unwrap_or(false);
                        let opened = value
                            .get("pip_open")
                            .and_then(|value| value.as_bool())
                            .unwrap_or(false);
                        let suffix = if title.is_empty() {
                            String::new()
                        } else {
                            format!(" · {title}")
                        };
                        format!(
                            "Workspace: Open PiP ok (mode={mode}, open={opened}, offscreen={parked}){suffix}"
                        )
                    }
                    "unpark" => {
                        let restored = value
                            .get("unparked")
                            .and_then(|value| value.as_u64())
                            .unwrap_or(0);
                        format!("Workspace: Unpark restored {restored} window(s).")
                    }
                    "pip_close" => {
                        let closed = value
                            .get("closed")
                            .and_then(|value| value.as_bool())
                            .unwrap_or(false);
                        let restored = value
                            .get("unparked")
                            .and_then(|value| value.as_u64())
                            .unwrap_or(0);
                        format!("Workspace: Close PiP ok (closed={closed}, unparked={restored}).")
                    }
                    other => format!("Workspace: {other} ok."),
                };
                append_log(state, &line);
            }
            Err(err) => append_log(state, &format!("Workspace: {op} failed: {err:#}")),
        }
        refresh_workspace_status(state);
        let _ = InvalidateRect(state.controls.panel, None, false);
    }

    unsafe fn handle_ui_event(state: &mut GuiRuntime, event: UiBridgeEvent) {
        match event {
            UiBridgeEvent::Connected {
                session_id,
                provider,
            } => {
                state.hud_label = "Listening".to_string();
                if let Some(ov) = state.overlay.as_ref() {
                    let label = if state.mode_index == 1 {
                        "Drive · Listening"
                    } else {
                        "Hands-Free · Listening"
                    };
                    ov.set_status(label, OverlayBuddyState::Listening);
                }
                set_connect_state(state, true);
                sync_activity_state(state);
                send_voice_mode(state);
                if state.voice_mode == VoiceMicMode::Live {
                    state.vad.reset();
                    if start_mic_capture(state) {
                        append_log(
                            state,
                            "Live Voice armed (VAD + local Cohere Nano on Arc 140T): speak anytime.",
                        );
                    }
                }
                append_log(state, &format!("Connected ({session_id}, {provider})"));
            }
            UiBridgeEvent::Label(label) => {
                if state.hud_label != label {
                    state.hud_label = label.clone();
                    let (display_word, _, control_active) = status_presentation(state);
                    if let Some(ov) = state.overlay.as_ref() {
                        let buddy = if control_active {
                            OverlayBuddyState::Acting
                        } else {
                            state_from_label(&label)
                        };
                        ov.set_status(display_word, buddy);
                    }
                    sync_drive_border(state);
                    if let Some(hud) = state.controls.hud {
                        let _ = InvalidateRect(hud, None, false);
                    }
                    let _ = InvalidateRect(state.controls.panel, None, false);
                }
            }
            UiBridgeEvent::Metrics(metrics) => {
                if state.hud_metrics != metrics {
                    if let Some(ov) = state.overlay.as_ref() {
                        ov.set_metrics(&metrics);
                    }
                    state.hud_metrics = metrics;
                    if let Some(hud) = state.controls.hud {
                        let _ = InvalidateRect(hud, None, false);
                    }
                    if state
                        .last_telemetry_at
                        .map_or(true, |at| at.elapsed() >= Duration::from_millis(1500))
                    {
                        let line = format!("Telemetry: {}", state.hud_metrics);
                        state.last_telemetry_at = Some(Instant::now());
                        append_log(state, &line);
                    }
                }
            }
            UiBridgeEvent::GhostCursor { x, y, ttl_ms } => {
                touch_drive_border_hold(state);
                if let Some(ov) = state.overlay.as_ref() {
                    ov.move_cursor(x, y, ttl_ms);
                } else if let Some(ghost) = state.controls.ghost {
                    let _ = SetWindowPos(
                        ghost,
                        HWND_TOPMOST,
                        x - 2,
                        y - 2,
                        32,
                        32,
                        SWP_NOACTIVATE | SWP_NOSIZE | SWP_SHOWWINDOW,
                    );
                    state.ghost_hide_at =
                        Some(Instant::now() + Duration::from_millis(ttl_ms.max(150)));
                }
            }
            UiBridgeEvent::GhostClick { x, y } => {
                touch_drive_border_hold(state);
                if let Some(ov) = state.overlay.as_ref() {
                    ov.trigger_click(x, y);
                }
            }
            UiBridgeEvent::Say(text) => {
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_speech(&text, 4200);
                }
                append_log(state, &format!("Agent: {text}"));
            }
            UiBridgeEvent::InkRect { rect, ttl_ms } => {
                if let Some(ov) = state.overlay.as_ref() {
                    ov.show_ink_rect(rect, ttl_ms);
                }
                append_log(state, &format!("Inspect box {rect:?} ({ttl_ms}ms)"));
            }
            UiBridgeEvent::WorkspaceStatus(_status) => {
                refresh_workspace_status(state);
                let _ = InvalidateRect(state.controls.panel, None, false);
            }
            UiBridgeEvent::VoiceState {
                state: voice_state,
                mode,
                detail,
            } => {
                if !mode.is_empty() {
                    let parsed = match mode.as_str() {
                        "ptt" => Some(VoiceMicMode::Ptt),
                        "live" => Some(VoiceMicMode::Live),
                        "off" => Some(VoiceMicMode::Off),
                        _ => None,
                    };
                    if let Some(next_mode) = parsed {
                        if state.voice_mode != next_mode {
                            state.voice_mode = next_mode;
                            sync_voice_toggle(state);
                        }
                    }
                }
                let buddy = match voice_state.as_str() {
                    "recording" => OverlayBuddyState::Recording,
                    "transcribing" => OverlayBuddyState::Transcribing,
                    "acting" => OverlayBuddyState::Acting,
                    "listening" | "armed" => OverlayBuddyState::Listening,
                    "error" => OverlayBuddyState::Error,
                    _ => state_from_label(&voice_state),
                };
                let label = match voice_state.as_str() {
                    "recording" => "Recording".to_string(),
                    "transcribing" => "Transcribing".to_string(),
                    "acting" => "Acting".to_string(),
                    "idle" | "off" => "Listening".to_string(),
                    other => other.to_string(),
                };
                state.hud_label = label.clone();
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status(&label, buddy);
                    if !detail.is_empty()
                        && !matches!(voice_state.as_str(), "armed" | "recording" | "transcribing")
                    {
                        ov.set_speech(&detail, 3800);
                    }
                }
                sync_drive_border(state);
                if let Some(hud) = state.controls.hud {
                    let _ = InvalidateRect(hud, None, false);
                }
                if !detail.is_empty() {
                    append_log(state, &format!("Voice ({voice_state}): {detail}"));
                }
            }
            // This GUI plays no agent speech, so there is nothing to flush either.
            UiBridgeEvent::VoiceAudioPcm24k(_) | UiBridgeEvent::VoiceFlush => {}
            UiBridgeEvent::Confirm(pending) => {
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status("Confirm", OverlayBuddyState::Hold);
                    ov.set_speech(&pending.summary, 6000);
                }
                let text = format!("{}: {}", pending.cmd_id, pending.summary);
                set_window_string(state.controls.confirm_label, &text);
                state.pending_confirm = Some(pending);
                let _ = ShowWindow(state.controls.confirm_win, SW_SHOW);
                let _ = SetForegroundWindow(state.controls.confirm_win);
                let _ = InvalidateRect(state.controls.confirm_win, None, true);
            }
            UiBridgeEvent::Log(line) => append_log(state, &line),
            UiBridgeEvent::Error(err) => {
                state.hud_label = "Error".to_string();
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status("Error", OverlayBuddyState::Error);
                }
                sync_drive_border(state);
                append_log(state, &format!("ERROR: {err}"));
            }
            UiBridgeEvent::Disconnected => {
                state.cmd_tx = None;
                state.hud_label = "Paused".to_string();
                state.hud_metrics.clear();
                state.ghost_hide_at = None;
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status("Paused", OverlayBuddyState::Idle);
                    ov.set_metrics("");
                }
                if let Some(ghost) = state.controls.ghost {
                    let _ = ShowWindow(ghost, SW_HIDE);
                }
                set_connect_state(state, false);
                sync_activity_state(state);
                append_log(state, "Session disconnected.");
            }
        }
    }

    unsafe fn open_credentials_window(hinstance: HINSTANCE) {
        let existing =
            STATE.with(|cell| cell.borrow().as_ref().and_then(|state| state.controls.creds_win));
        if let Some(hwnd) = existing {
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            let _ = InvalidateRect(hwnd, None, false);
            return;
        }
        let statuses: Vec<(&'static str, bool)> = read_all_credential_statuses();
        let cred_style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
        let cred_exstyle = WS_EX_TOPMOST | WS_EX_TOOLWINDOW;
        let (outer_w, outer_h) = window_outer_size(cred_style, cred_exstyle, 480, 350);
        let (work_l, work_t, work_r, work_b) = primary_work_area();
        let x = work_l + ((work_r - work_l - outer_w) / 2).max(0);
        let y = work_t + ((work_b - work_t - outer_h) / 2).max(0);
        let hwnd = match CreateWindowExW(
            cred_exstyle,
            w!("FreefallCredsClass"),
            w!("Freefall Credentials"),
            cred_style,
            x,
            y,
            outer_w,
            outer_h,
            None,
            None,
            hinstance,
            None,
        ) {
            Ok(hwnd) => hwnd,
            Err(_) => return,
        };
        let mut edits = Vec::with_capacity(statuses.len());
        let edit_font = cached_font(-13, FW_NORMAL.0 as i32);
        for (idx, (_, saved)) in statuses.iter().enumerate() {
            let [x, y, w, h] = field_edit_rect(cred_field_rect(idx), edit_font, 10);
            if let Ok(edit) = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!(""),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE((ES_PASSWORD | ES_AUTOHSCROLL) as u32),
                x,
                y,
                w,
                h,
                hwnd,
                HMENU((ID_CRED_FIRST_EDIT + idx) as isize as *mut c_void),
                hinstance,
                None,
            ) {
                set_control_font(edit, -13, FW_NORMAL.0 as i32);
                set_edit_margins(edit, 0, 0);
                install_edit_placeholder(
                    edit,
                    if *saved { CRED_SAVED_PLACEHOLDER } else { "Not set" },
                );
                edits.push(edit);
            }
        }
        let _ = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("BUTTON"),
            w!("Save"),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_OWNERDRAW as u32),
            258,
            302,
            116,
            32,
            hwnd,
            HMENU(ID_CRED_SAVE as isize as *mut c_void),
            hinstance,
            None,
        );
        let _ = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("BUTTON"),
            w!("Close"),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_OWNERDRAW as u32),
            382,
            302,
            82,
            32,
            hwnd,
            HMENU(ID_CRED_CLOSE as isize as *mut c_void),
            hinstance,
            None,
        );
        theme::apply_win11_chrome(hwnd, pal().panel_border, pal());
        STATE.with(|cell| {
            if let Some(state) = cell.borrow_mut().as_mut() {
                state.controls.creds_win = Some(hwnd);
                state.cred_edits = edits;
                state.cred_present = statuses
                    .iter()
                    .map(|(_, present)| *present)
                    .collect();
            }
        });
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
        let _ = InvalidateRect(hwnd, None, true);
    }


    unsafe fn create_owner_button(
        hinstance: HINSTANCE,
        parent: HWND,
        id: usize,
        text: &str,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> windows::core::Result<HWND> {
        let wide = to_wide(text);
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("BUTTON"),
            PCWSTR(wide.as_ptr()),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_OWNERDRAW as u32),
            x,
            y,
            width,
            height,
            parent,
            HMENU(id as isize as *mut c_void),
            hinstance,
            None,
        )
    }

    unsafe extern "system" fn panel_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_GETMINMAXINFO_MSG => {
                if lparam.0 != 0 {
                    let mmi = &mut *(lparam.0 as *mut MinMaxInfo);
                    let dpi = current_dpi();
                    // Never let the user shrink the panel below the design layout:
                    // every child rect is laid out against that minimum.
                    let (min_cw, min_ch) = theme::min_client_size(dpi);
                    let panel_style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
                    let (min_ow, min_oh) = window_outer_size_for_dpi(
                        panel_style,
                        WINDOW_EX_STYLE(0),
                        min_cw,
                        min_ch,
                        dpi,
                    );
                    mmi.pt_min_track_size.x = min_ow;
                    mmi.pt_min_track_size.y = min_oh;
                }
                LRESULT(0)
            }
            WM_SIZE => {
                // Ignore SIZE_MINIMIZED (1); relayout smoothly on resize / restore / maximize.
                if wparam.0 != 1 {
                    let cw = (lparam.0 & 0xFFFF) as i16 as i32;
                    let ch = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
                    if cw > 0 && ch > 0 {
                        let prev = PANEL_CLIENT.with(|c| c.replace((cw, ch)));
                        if prev != (cw, ch) {
                            STATE.with(|cell| {
                                if let Ok(guard) = cell.try_borrow() {
                                    if let Some(state) = guard.as_ref() {
                                        relayout_panel_for_dpi(hwnd, state);
                                    }
                                }
                            });
                        }
                    }
                }
                LRESULT(0)
            }
            WM_DPICHANGED_MSG => {
                freefall_app::platform::displays::invalidate_display_cache();
                let new_dpi = (wparam.0 & 0xFFFF) as u32;
                if new_dpi >= 72 {
                    PANEL_DPI.with(|d| d.set(new_dpi));
                    let suggested = if lparam.0 != 0 {
                        Some(*(lparam.0 as *const RECT))
                    } else {
                        None
                    };
                    let panel_style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
                    let client_w = theme::scale_px(PANEL_W, new_dpi);
                    let client_h = theme::scale_px(PANEL_H, new_dpi);
                    PANEL_CLIENT.with(|c| c.set((client_w, client_h)));
                    let (outer_w, outer_h) = window_outer_size_for_dpi(
                        panel_style,
                        WINDOW_EX_STYLE(0),
                        client_w,
                        client_h,
                        new_dpi,
                    );
                    if let Some(rect) = suggested {
                        let _ = SetWindowPos(
                            hwnd,
                            HWND::default(),
                            rect.left,
                            rect.top,
                            outer_w,
                            outer_h,
                            SWP_NOZORDER | SWP_NOACTIVATE,
                        );
                    }
                    STATE.with(|cell| {
                        if let Ok(guard) = cell.try_borrow() {
                            if let Some(state) = guard.as_ref() {
                                relayout_panel_for_dpi(hwnd, state);
                            }
                        }
                    });
                }
                LRESULT(0)
            }
            WM_DISPLAYCHANGE_MSG => {
                freefall_app::platform::displays::invalidate_display_cache();
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            refresh_workspace_status(state);
                            let _ = InvalidateRect(state.controls.panel, None, false);
                        }
                    }
                });
                LRESULT(0)
            }
            WM_SETTINGCHANGE_MSG => {
                if lparam.0 != 0 {
                    let area = PCWSTR(lparam.0 as *const u16).to_string().unwrap_or_default();
                    if area == "ImmersiveColorSet" {
                        refresh_theme(hwnd);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_HOTKEY => {
                if wparam.0 as i32 == HOTKEY_TOGGLE_PANEL {
                    toggle_panel(hwnd);
                }
                LRESULT(0)
            }
            WM_TIMER => {
                let timer_id = wparam.0;
                if timer_id == TIMER_AUTO_EXIT {
                    let _ = DestroyWindow(hwnd);
                    return LRESULT(0);
                }
                if timer_id != TIMER_UI_POLL {
                    return LRESULT(0);
                }
                let mut events = Vec::new();
                let mut hotkey_events = Vec::new();
                let mut mic_chunks = Vec::new();
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            while let Ok(event) = state.ui_rx.try_recv() {
                                events.push(event);
                            }
                            if let Some(rx) = state.ptt_rx.as_ref() {
                                while let Ok(ev) = rx.try_recv() {
                                    hotkey_events.push(ev);
                                }
                            }
                            if let Some(rx) = state.mic_rx.as_ref() {
                                while let Ok(chunk) = rx.try_recv() {
                                    mic_chunks.push(chunk);
                                }
                            }
                        }
                    }
                });
                if !events.is_empty() || !hotkey_events.is_empty() || !mic_chunks.is_empty() {
                    STATE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut() {
                            if let Some(state) = guard.as_mut() {
                                for event in events {
                                    handle_ui_event(state, event);
                                }
                                for chunk in mic_chunks {
                                    if state.voice_mode == VoiceMicMode::Live {
                                        match state.vad.push_chunk(chunk) {
                                            VadAction::Idle => {}
                                            VadAction::SpeechStarted(pre_chunks) => {
                                                state.ptt_recording = true;
                                                state.hud_label = "Recording".to_string();
                                                if let Some(tx) = state.cmd_tx.as_ref() {
                                                    let _ = tx.send(UiCommand::VoicePttStart);
                                                    for c in pre_chunks {
                                                        let _ = tx.send(UiCommand::VoiceAudioPcm(c));
                                                    }
                                                }
                                                if let Some(ov) = state.overlay.as_ref() {
                                                    ov.set_status("Recording...", OverlayBuddyState::Recording);
                                                }
                                                let _ = InvalidateRect(state.controls.panel, None, false);
                                            }
                                            VadAction::SpeechChunk(c) => {
                                                if let Some(tx) = state.cmd_tx.as_ref() {
                                                    let _ = tx.send(UiCommand::VoiceAudioPcm(c));
                                                }
                                            }
                                            VadAction::SpeechEnded => {
                                                state.ptt_recording = false;
                                                state.hud_label = "Transcribing".to_string();
                                                if let Some(tx) = state.cmd_tx.as_ref() {
                                                    let _ = tx.send(UiCommand::VoicePttStop);
                                                }
                                                if let Some(ov) = state.overlay.as_ref() {
                                                    ov.set_status("Transcribing...", OverlayBuddyState::Transcribing);
                                                }
                                                let _ = InvalidateRect(state.controls.panel, None, false);
                                            }
                                        }
                                    } else if state.ptt_recording {
                                        if let Some(tx) = state.cmd_tx.as_ref() {
                                            let _ = tx.send(UiCommand::VoiceAudioPcm(chunk));
                                        }
                                    }
                                }
                                if state.activity.is_active() {
                                    for h_ev in hotkey_events {
                                        handle_hotkey_event(state, h_ev);
                                    }
                                }
                            }
                        }
                    });
                }
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            let mut dirty = false;
                            if let Some(hide_at) = state.ghost_hide_at {
                                if Instant::now() >= hide_at {
                                    state.ghost_hide_at = None;
                                    if let Some(ghost) = state.controls.ghost {
                                        let _ = ShowWindow(ghost, SW_HIDE);
                                    }
                                }
                            }
                            sync_activity_state(state);
                            if let Some(hold_until) = state.drive_border_hold_until {
                                if Instant::now() >= hold_until {
                                    state.drive_border_hold_until = None;
                                    sync_drive_border(state);
                                }
                            }
                            if state.activity.is_active()
                                && state.last_workspace_refresh.elapsed()
                                >= Duration::from_millis(1500)
                            {
                                let previous_text = state.workspace_text.clone();
                                let previous_ok = state.workspace_ok;
                                let previous_active = state.workspace_active;
                                refresh_workspace_status(state);
                                if state.workspace_text != previous_text
                                    || state.workspace_ok != previous_ok
                                    || state.workspace_active != previous_active
                                {
                                    dirty = true;
                                }
                            }
                            if dirty {
                                let _ = InvalidateRect(state.controls.panel, None, false);
                            }
                        }
                    }
                });
                LRESULT(0)
            }
            WM_TRAY => {
                let event = lparam.0 as u32;
                if event == WM_LBUTTONUP_MSG || event == WM_LBUTTONDBLCLK_MSG {
                    toggle_panel(hwnd);
                } else if event == WM_RBUTTONUP {
                    let mut point = POINT::default();
                    let _ = GetCursorPos(&mut point);
                    if let Ok(menu) = CreatePopupMenu() {
                        let _ = AppendMenuW(
                            menu,
                            MF_STRING,
                            ID_TRAY_SHOW,
                            w!("Show Control Panel"),
                        );
                        let _ = AppendMenuW(
                            menu,
                            MF_STRING,
                            ID_TRAY_STOP,
                            w!("Stop Active Task (Esc)"),
                        );
                        let _ = AppendMenuW(
                            menu,
                            MF_STRING,
                            ID_TRAY_CREDS,
                            w!("Credentials..."),
                        );
                        let _ = AppendMenuW(
                            menu,
                            MF_STRING,
                            ID_TRAY_EXIT,
                            w!("Exit Freefall"),
                        );
                        let _ = SetForegroundWindow(hwnd);
                        let _ = TrackPopupMenu(
                            menu,
                            TPM_LEFTALIGN | TPM_BOTTOMALIGN,
                            point.x,
                            point.y,
                            0,
                            hwnd,
                            None,
                        );
                        let _ = DestroyMenu(menu);
                    }
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                let id = (wparam.0 & 0xFFFF) as usize;
                let code = ((wparam.0 >> 16) & 0xFFFF) as u32;
                let control_hwnd = HWND(lparam.0 as *mut c_void);
                match id {
                    ID_CREDS_BTN | ID_TRAY_CREDS => {
                        if let Ok(module) = GetModuleHandleW(None) {
                            let hinstance: HINSTANCE = module.into();
                            open_credentials_window(hinstance);
                        }
                    }
                    ID_TRAY_SHOW => {
                        let _ = ShowWindow(hwnd, SW_SHOW);
                        let _ = SetForegroundWindow(hwnd);
                    }
                    ID_TRAY_EXIT => {
                        let _ = DestroyWindow(hwnd);
                    }
                    _ => {
                        STATE.with(|cell| {
                            if let Ok(mut guard) = cell.try_borrow_mut() {
                                if let Some(state) = guard.as_mut() {
                                    match id {
                                        ID_PROMPT_EDIT | ID_PROVIDER_EDIT
                                            if code == EN_SETFOCUS || code == EN_KILLFOCUS =>
                                        {
                                            let layout = panel_layout();
                                            let field = if id == ID_PROMPT_EDIT {
                                                layout.ask_input
                                            } else {
                                                layout.provider_input
                                            };
                                            invalidate_field(state.controls.panel, field);
                                        }
                                        ID_TARGET_COMBO if code == CBN_SELCHANGE_CODE => {
                                            sync_pip_open_emphasis(state);
                                        }
                                        ID_VOICE_PROFILE if code == CBN_SELCHANGE_CODE => {
                                            handle_voice_profile_change(state);
                                        }
                                        ID_VOICE_TOGGLE => cycle_voice_mode(state),
                                        ID_REFRESH_APPS => {
                                            populate_targets(state);
                                            refresh_workspace_status(state);
                                            let _ = InvalidateRect(
                                                state.controls.panel,
                                                None,
                                                false,
                                            );
                                        }
                                        ID_CONNECT_BTN => start_or_stop_session(state),
                                        ID_SEND_BTN => {
                                            let prompt =
                                                get_window_string(state.controls.prompt_edit);
                                            let prompt = prompt.trim().to_string();
                                            if !prompt.is_empty() {
                                                if let Some(tx) = state.cmd_tx.as_ref() {
                                                    let _ = tx.send(UiCommand::SendPrompt(
                                                        prompt.clone(),
                                                    ));
                                                    append_log(state, &format!("You: {prompt}"));
                                                    set_window_string(
                                                        state.controls.prompt_edit,
                                                        "",
                                                    );
                                                } else {
                                                    append_log(
                                                        state,
                                                        "Connect to Brain first before sending tasks.",
                                                    );
                                                }
                                            }
                                        }
                                        ID_STOP_BTN | ID_TRAY_STOP => {
                                            if let Some(tx) = state.cmd_tx.as_ref() {
                                                let _ = tx.send(UiCommand::StopTask);
                                                append_log(state, "Stop requested.");
                                            }
                                        }
                                        ID_MODE_BACKGROUND => select_mode(state, 0),
                                        ID_MODE_DRIVE => select_mode(state, 1),
                                        ID_KEEP_AWAKE
                                        | ID_AUTO_APPROVE
                                        | ID_OFFSCREEN => {
                                            toggle_checkbox(state, control_hwnd, id);
                                        }
                                        ID_PIP_OPEN => handle_workspace_action(state, "pip_open"),
                                        ID_PIP_UNPARK => handle_workspace_action(state, "unpark"),
                                        ID_PIP_CLOSE => handle_workspace_action(state, "pip_close"),
                                        _ => {}
                                    }
                                }
                            }
                        });
                    }
                }
                LRESULT(0)
            }
            WM_CTLCOLORSTATIC => {
                // The only static-colored child is the read-only activity log.
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().log_ink));
                let _ = SetBkColor(hdc, COLORREF(pal().card));
                LRESULT(cached_brush(pal().card).0 as isize)
            }
            WM_CTLCOLOREDIT => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().field));
                LRESULT(cached_brush(pal().field).0 as isize)
            }
            WM_CTLCOLORLISTBOX => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().field));
                LRESULT(cached_brush(pal().field).0 as isize)
            }
            WM_CTLCOLORBTN => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().surface));
                LRESULT(cached_brush(pal().surface).0 as isize)
            }
            WM_DRAWITEM => {
                let dis = &*(lparam.0 as *const DrawItemStruct);
                if dis.ctl_id as usize == ID_TARGET_COMBO
                    || dis.ctl_id as usize == ID_VOICE_PROFILE
                {
                    draw_combo_item(dis);
                } else {
                    draw_owner_button(dis);
                }
                LRESULT(1)
            }
            WM_MEASUREITEM => {
                let mis = &mut *(lparam.0 as *mut MeasureItemStruct);
                if mis.ctl_type == ODT_COMBOBOX_VAL {
                    mis.item_height = spx(28).max(20) as u32;
                }
                LRESULT(1)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                let snapshot = panel_paint_snapshot();
                paint_panel(hdc, &snapshot);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                LRESULT(0)
            }
            WM_DESTROY => {
                let taken = STATE.with(|cell| cell.borrow_mut().take());
                let _ = UnregisterHotKey(hwnd, HOTKEY_TOGGLE_PANEL);
                let mut nid = NOTIFYICONDATAW {
                    cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                    hWnd: hwnd,
                    uID: 1,
                    ..Default::default()
                };
                let _ = Shell_NotifyIconW(NIM_DELETE, &mut nid);
                if let Some(mut state) = taken {
                    stop_mic_capture(&mut state, false);
                    if let Some(mut hook) = state.ptt_hook.take() {
                        hook.stop();
                    }
                    state.ptt_rx = None;
                    if let Some(creds) = state.controls.creds_win.take() {
                        let _ = DestroyWindow(creds);
                    }
                    let _ = DestroyWindow(state.controls.confirm_win);
                    if let Some(ov) = state.overlay.take() {
                        ov.shutdown();
                    }
                    if let Some(hud) = state.controls.hud.take() {
                        let _ = DestroyWindow(hud);
                    }
                    if let Some(ghost) = state.controls.ghost.take() {
                        let _ = DestroyWindow(ghost);
                    }
                    if let Some(tx) = state.cmd_tx.take() {
                        let _ = tx.send(UiCommand::Disconnect);
                    }
                    if let Some(mut child) = state.brain_child.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn hud_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                paint_hud(hdc);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn ghost_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                paint_ghost(hdc);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn confirm_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = (wparam.0 & 0xFFFF) as usize;
                if id == ID_CONFIRM_APPROVE || id == ID_CONFIRM_DENY {
                    let approved = id == ID_CONFIRM_APPROVE;
                    STATE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut() {
                            if let Some(state) = guard.as_mut() {
                                if let Some(pending) = state.pending_confirm.take() {
                                    if let Some(tx) = state.cmd_tx.as_ref() {
                                        let _ = tx.send(UiCommand::ConfirmReply {
                                            confirm_id: pending.confirm_id,
                                            approved,
                                        });
                                    }
                                    append_log(
                                        state,
                                        &format!(
                                            "Confirm {}: {}",
                                            pending.cmd_id,
                                            if approved { "APPROVED" } else { "DENIED" }
                                        ),
                                    );
                                }
                            }
                        }
                    });
                    let _ = ShowWindow(hwnd, SW_HIDE);
                }
                LRESULT(0)
            }
            WM_CTLCOLORSTATIC | WM_CTLCOLORBTN => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().surface));
                LRESULT(cached_brush(pal().surface).0 as isize)
            }
            WM_CTLCOLOREDIT => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(ELEVATED));
                LRESULT(cached_brush(ELEVATED).0 as isize)
            }
            WM_DRAWITEM => {
                let dis = &*(lparam.0 as *const DrawItemStruct);
                draw_owner_button(dis);
                LRESULT(1)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                paint_confirm(hwnd, hdc);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn creds_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = (wparam.0 & 0xFFFF) as usize;
                if id == ID_CRED_SAVE {
                    STATE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut() {
                            if let Some(state) = guard.as_mut() {
                                let store = WinCredentialStore::default();
                                let mut saved = 0usize;
                                for (idx, edit) in state.cred_edits.iter().enumerate() {
                                    if let Some(&key) = KNOWN_CREDENTIAL_KEYS.get(idx) {
                                        let value = get_window_string(*edit);
                                        let value = value.trim();
                                        if !value.is_empty()
                                            && store.write_secret(key, value).is_ok()
                                        {
                                            saved += 1;
                                            set_window_string(*edit, "");
                                            set_edit_placeholder(*edit, CRED_SAVED_PLACEHOLDER);
                                            if let Some(present) =
                                                state.cred_present.get_mut(idx)
                                            {
                                                *present = true;
                                            }
                                        }
                                    }
                                }
                                append_log(
                                    state,
                                    &format!(
                                        "Saved {saved} credential(s) to Windows Credential Manager."
                                    ),
                                );
                            }
                        }
                    });
                    let _ = InvalidateRect(hwnd, None, false);
                } else if id == ID_CRED_CLOSE {
                    let _ = DestroyWindow(hwnd);
                }
                LRESULT(0)
            }
            WM_CTLCOLORSTATIC | WM_CTLCOLORBTN => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().surface));
                LRESULT(cached_brush(pal().surface).0 as isize)
            }
            WM_CTLCOLOREDIT | WM_CTLCOLORLISTBOX => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(pal().ink));
                let _ = SetBkColor(hdc, COLORREF(pal().field));
                LRESULT(cached_brush(pal().field).0 as isize)
            }
            WM_DRAWITEM => {
                let dis = &*(lparam.0 as *const DrawItemStruct);
                draw_owner_button(dis);
                LRESULT(1)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let present = STATE.with(|cell| {
                    cell.borrow()
                        .as_ref()
                        .map(|state| state.cred_present.clone())
                        .unwrap_or_default()
                });
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                paint_creds(hwnd, hdc, &present);
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = DestroyWindow(hwnd);
                LRESULT(0)
            }
            WM_DESTROY => {
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            state.controls.creds_win = None;
                            state.cred_edits.clear();
                            state.cred_present.clear();
                        }
                    }
                });
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }


    pub fn run() -> anyhow::Result<()> {
        let _ = ensure_per_monitor_dpi_aware();
        PcmMicCapture::prewarm();
        THEME_MODE.with(|mode| mode.set(resolve_theme_mode()));
        let args: Vec<String> = std::env::args().collect();
        let no_hud = args.iter().any(|arg| arg == "--no-hud")
            || std::env::var("FREEFALL_NO_HUD").as_deref() == Ok("1");
        let demo_overlay = args.iter().any(|arg| arg == "--demo-overlay");
        let mut auto_exit_ms: Option<u64> = None;
        let mut cli_mode: Option<String> = None;
        let mut index = 0usize;
        while index < args.len() {
            if args[index] == "--auto-exit-ms" {
                if let Some(value) = args
                    .get(index + 1)
                    .and_then(|value| value.parse::<u64>().ok())
                {
                    auto_exit_ms = Some(value);
                    index += 2;
                    continue;
                }
            } else if let Some(value) = args[index].strip_prefix("--auto-exit-ms=") {
                if let Ok(parsed) = value.parse::<u64>() {
                    auto_exit_ms = Some(parsed);
                }
            } else if args[index] == "--mode" && index + 1 < args.len() {
                cli_mode = Some(args[index + 1].clone());
                index += 2;
                continue;
            } else if let Some(value) = args[index].strip_prefix("--mode=") {
                cli_mode = Some(value.to_string());
            }
            index += 1;
        }
        let env_mode = std::env::var("FREEFALL_DEFAULT_MODE").ok();
        let persisted_mode = load_persisted_mode();
        let initial_mode_index = resolve_initial_mode_index(
            cli_mode.as_deref(),
            env_mode.as_deref(),
            persisted_mode.as_deref(),
        );
        unsafe {
            let hinstance: HINSTANCE = match GetModuleHandleW(None) {
                Ok(module) => module.into(),
                Err(err) => return Err(err.into()),
            };
            let arrow = LoadCursorW(None, IDC_ARROW)?;
            let fallback_icon = LoadIconW(None, IDI_APPLICATION)?;
            let fallback_raw = fallback_icon.0 as isize;
            let icon_big = create_drop_mark_icon(32)
                .unwrap_or(HICON(fallback_raw as *mut c_void));
            let icon_small = create_drop_mark_icon(16)
                .unwrap_or(HICON(icon_big.0));
            let icon_big_raw = icon_big.0 as isize;
            let icon_small_raw = icon_small.0 as isize;

            let register = |name: PCWSTR,
                            proc: unsafe extern "system" fn(
                HWND,
                u32,
                WPARAM,
                LPARAM,
            ) -> LRESULT,
                            background: u32| {
                let window_class = WNDCLASSEXW {
                    cbSize: size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(proc),
                    hInstance: hinstance,
                    hIcon: HICON(icon_big_raw as *mut c_void),
                    hIconSm: HICON(icon_small_raw as *mut c_void),
                    hCursor: arrow,
                    hbrBackground: cached_brush(background),
                    lpszClassName: name,
                    ..Default::default()
                };
                RegisterClassExW(&window_class);
            };
            register(w!("FreefallPanelClass"), panel_wnd_proc, pal().surface);
            register(w!("FreefallHudClass"), hud_wnd_proc, pal().surface);
            register(w!("FreefallGhostClass"), ghost_wnd_proc, 0x0000_0000);
            register(w!("FreefallConfirmClass"), confirm_wnd_proc, pal().surface);
            register(w!("FreefallCredsClass"), creds_wnd_proc, pal().surface);

            let (work_l, work_t, work_r, work_b) = primary_work_area();
            let startup_dpi = query_window_dpi(HWND::default());
            PANEL_DPI.with(|d| d.set(startup_dpi));
            // Resizable window with minimize/maximize + thick frame; close hides
            // to the system tray and Ctrl+Space toggles visibility.
            let panel_style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
            let init_client_w = theme::scale_px(PANEL_W, startup_dpi);
            let init_client_h = theme::scale_px(PANEL_H, startup_dpi);
            PANEL_CLIENT.with(|c| c.set((init_client_w, init_client_h)));
            let (panel_w, panel_h) = window_outer_size_for_dpi(
                panel_style,
                WINDOW_EX_STYLE(0),
                init_client_w,
                init_client_h,
                startup_dpi,
            );
            let panel_x = (work_r - panel_w - spx(16)).max(work_l);
            let panel_y = (work_b - panel_h - spx(16)).max(work_t);
            let panel = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("FreefallPanelClass"),
                w!("Freefall"),
                panel_style | WS_VISIBLE,
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                None,
                None,
                hinstance,
                None,
            )?;
            let actual_dpi = query_window_dpi(panel);
            if actual_dpi != startup_dpi {
                PANEL_DPI.with(|d| d.set(actual_dpi));
                let cw = theme::scale_px(PANEL_W, actual_dpi);
                let ch = theme::scale_px(PANEL_H, actual_dpi);
                PANEL_CLIENT.with(|c| c.set((cw, ch)));
                let (ow, oh) = window_outer_size_for_dpi(
                    panel_style,
                    WINDOW_EX_STYLE(0),
                    cw,
                    ch,
                    actual_dpi,
                );
                let _ = SetWindowPos(
                    panel,
                    HWND::default(),
                    (work_r - ow - spx(16)).max(work_l),
                    (work_b - oh - spx(16)).max(work_t),
                    ow,
                    oh,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
            PANEL_HWND.with(|cell| cell.set(panel.0 as isize));
            theme::apply_win11_chrome(panel, pal().panel_border, pal());

            let dpi = current_dpi();
            let layout = panel_layout();
            let mode_pills = theme::two_mode_pills(layout.mode_track, dpi);
            let check_rects = theme::two_checkbox_rects(layout.checkboxes_row, dpi);
            let button = |id: usize, text: &str, rect: [i32; 4]| {
                create_owner_button(hinstance, panel, id, text, rect[0], rect[1], rect[2], rect[3])
            };

            let connect_btn = button(ID_CONNECT_BTN, "Connect", layout.connect_button)?;
            let creds_btn = button(ID_CREDS_BTN, "Keys", layout.creds_button)?;

            let prompt_font = cached_font(-14, FW_NORMAL.0 as i32);
            let [prompt_x, prompt_y, prompt_w, prompt_h] =
                field_edit_rect(layout.ask_input, prompt_font, spx(12));
            let prompt_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!(""),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                prompt_x,
                prompt_y,
                prompt_w,
                prompt_h,
                panel,
                HMENU(ID_PROMPT_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(prompt_edit, -14, FW_NORMAL.0 as i32);
            set_edit_margins(prompt_edit, 0, 0);
            install_edit_placeholder(prompt_edit, "Ask Freefall…");

            let send_btn = button(ID_SEND_BTN, "Send", layout.send_button)?;
            let stop_btn = button(ID_STOP_BTN, "Stop", layout.stop_button)?;

            let mode_background = button(ID_MODE_BACKGROUND, "Background (Hands-Free)", mode_pills[0])?;
            let mode_drive = button(ID_MODE_DRIVE, "Drive (Full Control)", mode_pills[1])?;
            let _ = SetWindowLongPtrW(
                mode_background,
                GWLP_USERDATA,
                if initial_mode_index == 0 { 1 } else { 0 },
            );
            let _ = SetWindowLongPtrW(
                mode_drive,
                GWLP_USERDATA,
                if initial_mode_index == 1 { 1 } else { 0 },
            );

            let keep_awake_btn = button(ID_KEEP_AWAKE, "Keep Awake", check_rects[0])?;
            let _ = SetWindowLongPtrW(keep_awake_btn, GWLP_USERDATA, 1);
            let initial_auto_approve = std::env::var("FREEFALL_APPROVAL_MODE")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "auto" | "auto-approve" | "all"))
                .unwrap_or(false);
            let auto_approve_btn = button(ID_AUTO_APPROVE, "Auto-Approve", check_rects[1])?;
            let _ = SetWindowLongPtrW(
                auto_approve_btn,
                GWLP_USERDATA,
                if initial_auto_approve { 1 } else { 0 },
            );

            let combo_rect = layout.target_combo;
            let target_combo =
                create_owner_combo(hinstance, panel, ID_TARGET_COMBO, combo_rect, spx(280), -13)?;

            let voice_toggle = button(
                ID_VOICE_TOGGLE,
                VoiceMicMode::Off.label(),
                layout.voice_toggle,
            )?;
            let voice_profile_combo = create_owner_combo(
                hinstance,
                panel,
                ID_VOICE_PROFILE,
                layout.voice_profile_combo,
                spx(168),
                -12,
            )?;
            populate_voice_profiles(voice_profile_combo);

            let refresh_btn = button(ID_REFRESH_APPS, "Refresh", layout.refresh_button)?;
            let pip_open_btn = button(ID_PIP_OPEN, "Open PiP", layout.open_pip_button)?;
            let pip_unpark_btn = button(ID_PIP_UNPARK, "Unpark", layout.unpark_button)?;
            let pip_close_btn = button(ID_PIP_CLOSE, "Close PiP", layout.close_pip_button)?;
            let offscreen_btn = button(ID_OFFSCREEN, "Off-Screen", layout.offscreen_toggle)?;
            let _ = SetWindowLongPtrW(offscreen_btn, GWLP_USERDATA, 1);

            let provider_font = cached_font(-13, FW_NORMAL.0 as i32);
            let [provider_x, provider_y, provider_w, provider_h] =
                field_edit_rect(layout.provider_input, provider_font, spx(12));
            let provider_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!("mcp:external"),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                provider_x,
                provider_y,
                provider_w,
                provider_h,
                panel,
                HMENU(ID_PROVIDER_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(provider_edit, -13, FW_NORMAL.0 as i32);
            set_edit_margins(provider_edit, 0, 0);
            install_edit_placeholder(provider_edit, DEFAULT_PROVIDER_SPEC);

            let log_rect = layout.activity_log;
            let log_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!("Freefall ready. Ctrl+Space toggles the panel."),
                WS_CHILD
                    | WS_VISIBLE
                    | WINDOW_STYLE((ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY) as u32),
                log_rect[0],
                log_rect[1],
                log_rect[2],
                log_rect[3],
                panel,
                HMENU(ID_LOG_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(log_edit, -12, FW_NORMAL.0 as i32);
            set_edit_margins(log_edit, 0, 0);

            let activity = Arc::new(ActivityGate::new());
            let overlay = if no_hud {
                None
            } else {
                OverlayManager::with_paused(true, !demo_overlay).ok()
            };
            let hud = if no_hud || overlay.is_some() {
                None
            } else {
                let hud_x = (work_r - 320 - 16).max(work_l);
                let hud_y = work_t + 16;
                let handle = CreateWindowExW(
                    WS_EX_LAYERED
                        | WS_EX_TRANSPARENT
                        | WS_EX_TOPMOST
                        | WS_EX_TOOLWINDOW
                        | WS_EX_NOACTIVATE,
                    w!("FreefallHudClass"),
                    w!("Freefall HUD"),
                    WS_POPUP | WS_VISIBLE,
                    hud_x,
                    hud_y,
                    320,
                    46,
                    None,
                    None,
                    hinstance,
                    None,
                )?;
                let _ = SetLayeredWindowAttributes(handle, COLORREF(0), 236, LWA_ALPHA);
                let region = CreateRoundRectRgn(0, 0, 321, 47, 28, 28);
                if !region.0.is_null() {
                    let _ = SetWindowRgn(handle, region, true);
                }
                exclude_from_capture(handle);
                let _ = ShowWindow(handle, SW_SHOWNOACTIVATE);
                Some(handle)
            };
            let ghost = if no_hud || overlay.is_some() {
                None
            } else {
                let handle = CreateWindowExW(
                    WS_EX_LAYERED
                        | WS_EX_TRANSPARENT
                        | WS_EX_TOPMOST
                        | WS_EX_TOOLWINDOW
                        | WS_EX_NOACTIVATE,
                    w!("FreefallGhostClass"),
                    w!("Freefall Ghost Cursor"),
                    WS_POPUP,
                    0,
                    0,
                    32,
                    32,
                    None,
                    None,
                    hinstance,
                    None,
                )?;
                let _ = SetLayeredWindowAttributes(handle, COLORREF(0), 255, LWA_COLORKEY);
                exclude_from_capture(handle);
                Some(handle)
            };

            let confirm_style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
            let confirm_exstyle = WS_EX_TOPMOST | WS_EX_TOOLWINDOW;
            let (confirm_w, confirm_h) =
                window_outer_size(confirm_style, confirm_exstyle, 356, 138);
            let confirm_x = work_l + ((work_r - work_l - confirm_w) / 2).max(0);
            let confirm_y = work_t + 80;
            let confirm_win = CreateWindowExW(
                confirm_exstyle,
                w!("FreefallConfirmClass"),
                w!("Freefall Confirmation"),
                confirm_style,
                confirm_x,
                confirm_y,
                confirm_w,
                confirm_h,
                None,
                None,
                hinstance,
                None,
            )?;
            theme::apply_win11_chrome(confirm_win, HOLD, pal());
            let confirm_label = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Approve action?"),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(SS_NOPREFIX_VAL as u32),
                16,
                28,
                324,
                54,
                confirm_win,
                HMENU(ID_CONFIRM_TEXT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(confirm_label, -13, FW_NORMAL.0 as i32);
            let _ = create_owner_button(
                hinstance,
                confirm_win,
                ID_CONFIRM_APPROVE,
                "Approve",
                16,
                94,
                154,
                30,
            )?;
            let _ = create_owner_button(
                hinstance,
                confirm_win,
                ID_CONFIRM_DENY,
                "Deny",
                186,
                94,
                154,
                30,
            )?;

            let (ui_tx, ui_rx) = mpsc::unbounded_channel();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            STATE.with(|cell| {
                let mut state = GuiRuntime {
                    controls: PanelControls {
                        panel,
                        hud,
                        ghost,
                        confirm_win,
                        confirm_label,
                        creds_win: None,
                        mode_buttons: [mode_background, mode_drive],
                        keep_awake_btn,
                        auto_approve_btn,
                        target_combo,
                        voice_toggle,
                        voice_profile_combo,
                        provider_edit,
                        connect_btn,
                        creds_btn,
                        send_btn,
                        stop_btn,
                        refresh_btn,
                        pip_open_btn,
                        pip_unpark_btn,
                        pip_close_btn,
                        offscreen_btn,
                        prompt_edit,
                        log_edit,
                    },
                    rt,
                    ui_rx,
                    ui_tx,
                    cmd_tx: None,
                    brain_child: None,
                    target_choices: Vec::new(),
                    session_active: false,
                    hud_label: "Offline".to_string(),
                    hud_metrics: String::new(),
                    last_telemetry_at: None,
                    ghost_hide_at: None,
                    drive_border_hold_until: None,
                    pending_confirm: None,
                    logs: if initial_mode_index == 1 {
                        "Freefall ready (Drive · Full Control). Ctrl+Space toggles the panel."
                    } else {
                        "Freefall ready (Background · Hands-Free). Ctrl+Space toggles the panel."
                    }
                    .to_string(),
                    cred_edits: Vec::new(),
                    cred_present: Vec::new(),
                    mode_index: initial_mode_index,
                    ptt_hook: None,
                    ptt_rx: None,
                    mic_capture: None,
                    mic_rx: None,
                    vad: LiveVadGate::new(),
                    ptt_recording: false,
                    voice_mode: VoiceMicMode::Off,
                    voice_profile_index: 0,
                    drive_consent: initial_mode_index == 1,
                    keep_awake: true,
                    auto_approve: initial_auto_approve,
                    offscreen: true,
                    workspace_text: "Checking workspace...".to_string(),
                    workspace_active: false,
                    workspace_ok: false,
                    last_workspace_refresh: Instant::now(),
                    demo_overlay,
                    overlay,
                    activity: Arc::clone(&activity),
                    activity_active: false,
                };
                populate_targets(&mut state);
                refresh_workspace_status(&mut state);
                // Auto-connect on startup when a Freefall Brain Hub is already
                // listening on 127.0.0.1:8765 (skip in --auto-exit-ms test runs).
                if auto_exit_ms.is_none()
                    && TcpStream::connect_timeout(
                        &"127.0.0.1:8765".parse().unwrap(),
                        Duration::from_millis(80),
                    )
                    .is_ok()
                {
                    start_or_stop_session(&mut state);
                }
                if demo_overlay && !no_hud {
                    if let Some(ov) = state.overlay.as_ref() {
                        ov.play_demo();
                    } else if let Some(ghost) = state.controls.ghost {
                        let ghost_x = work_l + ((work_r - work_l) * 3) / 5;
                        let ghost_y = work_t + ((work_b - work_t) * 2) / 5;
                        let _ = SetWindowPos(
                            ghost,
                            HWND_TOPMOST,
                            ghost_x,
                            ghost_y,
                            32,
                            32,
                            SWP_NOACTIVATE | SWP_NOSIZE | SWP_SHOWWINDOW,
                        );
                    }
                    append_log(&mut state, "Demo overlay active: Drop Cursor, HUD, and Ink highlight running.");
                }
                *cell.borrow_mut() = Some(state);
            });

            let mut tip = [0u16; 128];
            for (slot, unit) in tip
                .iter_mut()
                .zip("Freefall · Ctrl+Space".encode_utf16())
            {
                *slot = unit;
            }
            let mut notify_data = NOTIFYICONDATAW {
                cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: panel,
                uID: 1,
                uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
                uCallbackMessage: WM_TRAY,
                hIcon: icon_big,
                szTip: tip,
                ..Default::default()
            };
            let _ = Shell_NotifyIconW(NIM_ADD, &mut notify_data);
            if auto_exit_ms.is_none() {
                match PttHotkeyHook::start_with_activity(
                    HotkeyConfig::default(),
                    Some(Arc::clone(&activity)),
                ) {
                    Ok((hook, rx)) => {
                        STATE.with(|cell| {
                            if let Ok(mut guard) = cell.try_borrow_mut() {
                                if let Some(state) = guard.as_mut() {
                                    state.ptt_hook = Some(hook);
                                    state.ptt_rx = Some(rx);
                                }
                            }
                        });
                    }
                    Err(err) => {
                        STATE.with(|cell| {
                            if let Ok(mut guard) = cell.try_borrow_mut() {
                                if let Some(state) = guard.as_mut() {
                                    append_log(state, &format!("PTT hotkey disabled: {err:#}"));
                                }
                            }
                        });
                    }
                }
            }
            let _ = RegisterHotKey(
                panel,
                HOTKEY_TOGGLE_PANEL,
                MOD_CONTROL,
                VK_SPACE.0 as u32,
            );
            let _ = SetTimer(panel, TIMER_UI_POLL, 60, None);
            if let Some(auto_exit) = auto_exit_ms {
                let _ = SetTimer(panel, TIMER_AUTO_EXIT, auto_exit.max(50) as u32, None);
            }

            let mut message = MSG::default();
            while GetMessageW(&mut message, None, 0, 0).as_bool() {
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn voice_mic_mode_cycles_off_ptt_live() {
            assert_eq!(VoiceMicMode::Off.label(), "Mic · Off");
            assert_eq!(VoiceMicMode::Ptt.label(), "Mic · PTT");
            assert_eq!(VoiceMicMode::Live.label(), "Mic · Live");
            assert_eq!(VoiceMicMode::Off.next(), VoiceMicMode::Ptt);
            assert_eq!(VoiceMicMode::Ptt.next(), VoiceMicMode::Live);
            assert_eq!(VoiceMicMode::Live.next(), VoiceMicMode::Off);
            assert_eq!(VoiceMicMode::from_userdata(0), VoiceMicMode::Off);
            assert_eq!(VoiceMicMode::from_userdata(1), VoiceMicMode::Ptt);
            assert_eq!(VoiceMicMode::from_userdata(2), VoiceMicMode::Live);
        }

        #[test]
        fn voice_profiles_match_subscription_cli_options() {
            assert_eq!(
                VOICE_PROFILES,
                [
                    "Fast-Lane Only (0 Quota)",
                    "Claude Haiku (CLI Sub)",
                    "AGY Hydrogen (CLI Sub)",
                    "Pi Fast (RPC)",
                    "Dictate to Active Chat",
                ]
            );
        }

        #[test]
        fn drive_border_active_only_during_control_labels() {
            assert!(is_active_drive_label("Acting"));
            assert!(is_active_drive_label("Working"));
            assert!(is_active_drive_label("Thinking"));
            assert!(is_active_drive_label("Pointing"));
            assert!(!is_active_drive_label("Listening"));
            assert!(!is_active_drive_label("Idle"));
            assert!(!is_active_drive_label("Paused"));
            assert!(!is_active_drive_label("Offline"));
            assert!(!is_active_drive_label("Error"));
        }

        #[test]
        fn resolves_initial_mode_priority_cli_env_persisted_default() {
            assert_eq!(resolve_initial_mode_index(Some("drive"), Some("background"), Some("background")), 1);
            assert_eq!(resolve_initial_mode_index(None, Some("drive"), Some("background")), 1);
            assert_eq!(resolve_initial_mode_index(None, None, Some("drive")), 1);
            assert_eq!(resolve_initial_mode_index(None, None, Some("background")), 0);
            assert_eq!(resolve_initial_mode_index(None, None, None), 0);
        }
    }
}

fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        win_gui::run()
    }
    #[cfg(not(windows))]
    {
        println!("freefall-win desktop tray UI is Windows-only; use freefall-client on this platform.");
        Ok(())
    }
}
