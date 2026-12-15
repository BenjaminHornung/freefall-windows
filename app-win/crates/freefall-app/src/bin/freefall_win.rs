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
    use std::time::{Duration, Instant};

    use freefall_app::overlay::{state_from_label, OverlayBuddyState, OverlayManager};
    use freefall_app::{
        read_all_credential_statuses, run_client_session, spawn_brain_process, SessionRunConfig,
        UiBridgeEvent, UiCommand, KNOWN_CREDENTIAL_KEYS,
    };
    use freefall_core::safety::PendingConfirm;
    use freefall_core::traits::CredentialStore;
    use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
    use freefall_win_sys::window_find::list_visible_windows;
    use freefall_win_sys::WinCredentialStore;
    use tokio::sync::mpsc;
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        BOOL, COLORREF, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM,
    };
    use windows::Win32::Graphics::Dwm::{
        DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR,
        DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, CreateBitmap, CreateDIBSection, CreateFontW, CreatePen, CreateRoundRectRgn,
        CreateSolidBrush, DeleteObject, DrawTextW, Ellipse, EndPaint, FillRect, GetDC,
        GetStockObject, InvalidateRect, Polygon, Polyline, ReleaseDC, RoundRect, SelectObject,
        SetBkColor, SetBkMode, SetTextColor, SetWindowRgn, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
        CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS,
        DRAW_TEXT_FORMAT, DT_CENTER, DT_END_ELLIPSIS, DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE,
        DT_VCENTER, FF_DONTCARE, FW_MEDIUM, FW_NORMAL, FW_SEMIBOLD, HBRUSH, HDC, HFONT, HGDIOBJ,
        NULL_PEN, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetFocus, RegisterHotKey, SetFocus, UnregisterHotKey, MOD_CONTROL, VK_SPACE,
    };
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, AppendMenuW, CallWindowProcW, CreateIconIndirect, CreatePopupMenu,
        CreateWindowExW,
        DefWindowProcW, DestroyMenu, DestroyWindow, DispatchMessageW, DrawIconEx, GetClientRect,
        GetCursorPos, GetDlgCtrlID, GetMessageW, GetSystemMetrics, GetWindowLongPtrW,
        GetWindowTextLengthW, GetWindowTextW, IsIconic, IsWindowVisible, LoadCursorW, LoadIconW,
        PostQuitMessage, RegisterClassExW, SendMessageW, SetForegroundWindow,
        SetLayeredWindowAttributes, SetTimer, SetWindowDisplayAffinity, SetWindowLongPtrW,
        SetWindowPos, SetWindowTextW, ShowWindow, SystemParametersInfoW, TrackPopupMenu,
        TranslateMessage, BS_OWNERDRAW, CBS_DROPDOWNLIST, CBS_HASSTRINGS, CBS_OWNERDRAWFIXED,
        DI_NORMAL, EN_CHANGE, EN_KILLFOCUS, EN_SETFOCUS, ES_AUTOHSCROLL,
        ES_AUTOVSCROLL, ES_MULTILINE, ES_PASSWORD, ES_READONLY, GWLP_USERDATA, GWLP_WNDPROC, HICON, HMENU,
        HWND_TOPMOST, ICONINFO, IDC_ARROW, IDI_APPLICATION, LWA_ALPHA, LWA_COLORKEY, MF_STRING, MSG,
        SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, STN_CLICKED, SWP_NOACTIVATE, SWP_NOSIZE,
        SWP_SHOWWINDOW, SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE, TPM_BOTTOMALIGN,
        TPM_LEFTALIGN, WDA_EXCLUDEFROMCAPTURE, WINDOW_EX_STYLE, WINDOW_STYLE, WM_APP, WM_CLOSE,
        WM_COMMAND, WM_CTLCOLORBTN, WM_CTLCOLOREDIT, WM_CTLCOLORLISTBOX, WM_CTLCOLORSTATIC,
        WM_DESTROY, WM_DRAWITEM, WM_ERASEBKGND, WM_HOTKEY, WM_MEASUREITEM, WM_NCACTIVATE,
        WM_NCPAINT, WM_PAINT, WM_RBUTTONUP, WM_TIMER, WNDCLASSEXW, WS_CAPTION, WS_CHILD,
        WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_POPUP,
        WS_SYSMENU, WS_TABSTOP, WS_VISIBLE,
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

    const SS_CENTERIMAGE_VAL: i32 = 0x0200;
    const SS_NOPREFIX_VAL: i32 = 0x0080;
    const SS_NOTIFY_VAL: i32 = 0x0100;
    const ODS_SELECTED_VAL: u32 = 0x0001;
    const ODS_DISABLED_VAL: u32 = 0x0004;
    const ODT_COMBOBOX_VAL: u32 = 3;

    const ID_MODE_DRY_RUN: usize = 101;
    const ID_MODE_BACKGROUND: usize = 102;
    const ID_MODE_DRIVE: usize = 103;
    const ID_DRIVE_CONSENT: usize = 104;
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
    const ID_PROMPT_PLACEHOLDER: usize = 119;
    const ID_SHORTCUT_BADGE: usize = 120;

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

    const PANEL_W: i32 = 440;
    const PANEL_H: i32 = 680;

    // MERGE_HOOK_P3_THEME: palette tokens and 440x680 popover geometry mirror
    // P3-Theme's freefall_app::theme module (colors::*, POPOVER_WIDTH/HEIGHT and
    // compute_popover_layout). Once pub mod theme is enabled in lib.rs, delete
    // these local tokens and import freefall_app::theme::colors::*.
    const CANOPY_ORANGE: u32 = 0x0033_62FF; // #FF6233
    const CANOPY_BORDER: u32 = 0x0046_72FF; // #FF7246
    const CANOPY_DEEP: u32 = 0x001C_4AE3; // #E34A1C
    const HOLD: u32 = 0x0000_A6F2; // #F2A600
    const CUTAWAY: u32 = 0x005A_36E3; // #E3365A
    const LANDED: u32 = 0x008B_C938; // #38C98B
    const SURFACE: u32 = 0x0026_1F1D; // #1D1F26
    const SUNKEN: u32 = 0x001C_1715; // #15171C
    const ELEVATED: u32 = 0x0034_2A26; // #262A34
    const ELEVATED_HOVER: u32 = 0x0042_3530; // #303542
    const BORDER: u32 = 0x0047_3A34; // #343A47
    const INK: u32 = 0x00F7_F4F3; // #F3F4F7
    const MUTED_INK: u32 = 0x00B2_A19A; // #9AA1B2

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

    struct PanelControls {
        panel: HWND,
        hud: Option<HWND>,
        ghost: Option<HWND>,
        confirm_win: HWND,
        confirm_label: HWND,
        creds_win: Option<HWND>,
        mode_buttons: [HWND; 3],
        target_combo: HWND,
        provider_edit: HWND,
        connect_btn: HWND,
        prompt_edit: HWND,
        prompt_placeholder: HWND,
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
        pending_confirm: Option<PendingConfirm>,
        logs: String,
        cred_edits: Vec<HWND>,
        cred_present: Vec<bool>,
        mode_index: usize,
        drive_consent: bool,
        keep_awake: bool,
        offscreen: bool,
        workspace_text: String,
        workspace_active: bool,
        workspace_ok: bool,
        last_workspace_refresh: Instant,
        demo_overlay: bool,
        app_icon: isize,
        overlay: Option<OverlayManager>,
    }

    thread_local! {
        static STATE: RefCell<Option<GuiRuntime>> = const { RefCell::new(None) };
        static BRUSH_CACHE: RefCell<HashMap<u32, isize>> = RefCell::new(HashMap::new());
        static FONT_CACHE: RefCell<HashMap<(i32, i32), isize>> = RefCell::new(HashMap::new());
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
        let key = (height, weight);
        if let Some(raw) = FONT_CACHE.with(|cache| cache.borrow().get(&key).copied()) {
            return HFONT(raw as *mut c_void);
        }
        let font = CreateFontW(
            height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET.0 as u32,
            OUT_DEFAULT_PRECIS.0 as u32,
            CLIP_DEFAULT_PRECIS.0 as u32,
            CLEARTYPE_QUALITY.0 as u32,
            (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
            w!("Segoe UI"),
        );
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

    unsafe fn paint_round_rect(
        hdc: HDC,
        rect: [i32; 4],
        radius: i32,
        fill: u32,
        border: Option<u32>,
    ) {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return;
        }
        let radius = radius.max(0).min(w.min(h) / 2);
        let brush = cached_brush(fill);
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let (old_pen, pen_raw) = match border {
            Some(color) => {
                let pen = CreatePen(PS_SOLID, 1, COLORREF(color));
                let old = SelectObject(hdc, HGDIOBJ(pen.0));
                (old, pen.0 as isize)
            }
            None => (SelectObject(hdc, GetStockObject(NULL_PEN)), 0),
        };
        let _ = RoundRect(
            hdc,
            x,
            y,
            x.saturating_add(w),
            y.saturating_add(h),
            radius.saturating_mul(2),
            radius.saturating_mul(2),
        );
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        if pen_raw != 0 {
            let _ = DeleteObject(HGDIOBJ(pen_raw as *mut c_void));
        }
    }

    unsafe fn draw_card(hdc: HDC, rect: [i32; 4], radius: i32, fill: u32, border: u32) {
        paint_round_rect(hdc, rect, radius, fill, Some(border));
    }

    unsafe fn paint_input_frame(hdc: HDC, rect: [i32; 4], radius: i32) {
        paint_round_rect(
            hdc,
            [rect[0] - 1, rect[1] - 1, rect[2] + 2, rect[3] + 2],
            radius + 1,
            BORDER,
            None,
        );
    }

    unsafe fn apply_child_round_region(hwnd: HWND, width: i32, height: i32, radius: i32) {
        let rgn = CreateRoundRectRgn(0, 0, width + 1, height + 1, radius * 2, radius * 2);
        if !rgn.0.is_null() {
            let _ = SetWindowRgn(hwnd, rgn, true);
        }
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

    unsafe fn draw_text(
        hdc: HDC,
        text: &str,
        rect: [i32; 4],
        color: u32,
        font: HFONT,
        format: DRAW_TEXT_FORMAT,
    ) {
        if text.is_empty() || rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let old_font = SelectObject(hdc, HGDIOBJ(font.0));
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut native = RECT {
            left: rect[0],
            top: rect[1],
            right: rect[0].saturating_add(rect[2]),
            bottom: rect[1].saturating_add(rect[3]),
        };
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, COLORREF(color));
        let _ = DrawTextW(hdc, &mut wide, &mut native, format | DT_NOPREFIX);
        SelectObject(hdc, old_font);
    }

    fn drop_mark_polygon_28() -> Vec<(f32, f32)> {
        let mut points = Vec::with_capacity(29);
        points.push((3.0f32, 3.0f32));
        const SEGMENTS: usize = 24;
        let start_angle = (7.34f32 - 16.0).atan2(18.43f32 - 16.0);
        let end_angle = (18.43f32 - 16.0).atan2(7.34f32 - 16.0);
        for step in 0..=SEGMENTS {
            let t = step as f32 / SEGMENTS as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            points.push((
                16.0 + 9.0 * angle.cos(),
                16.0 + 9.0 * angle.sin(),
            ));
        }
        points
    }

    fn point_in_polygon(x: f32, y: f32, polygon: &[(f32, f32)]) -> bool {
        let mut inside = false;
        let count = polygon.len();
        let mut j = count - 1;
        for i in 0..count {
            let (xi, yi) = polygon[i];
            let (xj, yj) = polygon[j];
            if ((yi > y) != (yj > y))
                && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    fn drop_mark_colors_at(_gx: f32, gy: f32) -> (u8, u8, u8) {
        let t = ((gy - 3.0) / 22.0).clamp(0.0, 1.0);
        let start = (255.0f32, 114.0f32, 70.0f32); // #FF7246 canopy border
        let end = (227.0f32, 74.0f32, 28.0f32); // #E34A1C canopy deep
        let r = start.0 + (end.0 - start.0) * t;
        let g = start.1 + (end.1 - start.1) * t;
        let b = start.2 + (end.2 - start.2) * t;
        (r as u8, g as u8, b as u8)
    }

    fn render_drop_mark_bgra(size: u32) -> Vec<u8> {
        let polygon = drop_mark_polygon_28();
        let mut pixels = vec![0u8; (size * size * 4) as usize];
        let samples = 4u32;
        let total = (samples * samples) as f32;
        for py in 0..size {
            for px in 0..size {
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut hits = 0u32;
                for sy in 0..samples {
                    for sx in 0..samples {
                        let gx = ((px as f32 + (sx as f32 + 0.5) / samples as f32)
                            / size as f32)
                            * 28.0;
                        let gy = ((py as f32 + (sy as f32 + 0.5) / samples as f32)
                            / size as f32)
                            * 28.0;
                        if point_in_polygon(gx, gy, &polygon) {
                            let (r, g, b) = drop_mark_colors_at(gx, gy);
                            r_sum += r as u32;
                            g_sum += g as u32;
                            b_sum += b as u32;
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    let index = ((py * size + px) * 4) as usize;
                    pixels[index] = (b_sum / hits) as u8;
                    pixels[index + 1] = (g_sum / hits) as u8;
                    pixels[index + 2] = (r_sum / hits) as u8;
                    pixels[index + 3] = ((hits as f32 / total) * 255.0).round() as u8;
                }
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

    unsafe fn draw_drop_mark_gdi(hdc: HDC, rect: [i32; 4], fill: u32, outline: u32) {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return;
        }
        let side = w.min(h) as f32;
        let scale = side / 28.0;
        let origin_x = x as f32 + (w as f32 - side) / 2.0;
        let origin_y = y as f32 + (h as f32 - side) / 2.0;
        let source = drop_mark_polygon_28();
        let points: Vec<POINT> = source
            .iter()
            .map(|(px, py)| POINT {
                x: (origin_x + px * scale).round() as i32,
                y: (origin_y + py * scale).round() as i32,
            })
            .collect();
        let brush = cached_brush(fill);
        let pen = CreatePen(PS_SOLID, 1, COLORREF(outline));
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, HGDIOBJ(pen.0));
        let _ = Polygon(hdc, &points);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        let _ = DeleteObject(HGDIOBJ(pen.0));
    }

    unsafe fn draw_status_dot(hdc: HDC, rect: [i32; 4], color: u32) {
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let brush = cached_brush(color);
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, GetStockObject(NULL_PEN));
        let _ = Ellipse(
            hdc,
            rect[0],
            rect[1],
            rect[0].saturating_add(rect[2]),
            rect[1].saturating_add(rect[3]),
        );
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
    }


    #[derive(Clone, Copy)]
    enum PillStyle {
        Primary,
        Secondary,
        Danger,
        DangerSubtle,
        Success,
        Chip,
    }

    fn shade_color(color: u32, num: u32, den: u32) -> u32 {
        let r = (((color & 0xFF) * num) / den).min(255);
        let g = ((((color >> 8) & 0xFF) * num) / den).min(255);
        let b = ((((color >> 16) & 0xFF) * num) / den).min(255);
        (b << 16) | (g << 8) | r
    }

    fn pill_colors(style: PillStyle, pressed: bool, disabled: bool) -> (u32, u32, u32) {
        if disabled {
            return (ELEVATED, BORDER, MUTED_INK);
        }
        match style {
            PillStyle::Primary => {
                if pressed {
                    (CANOPY_DEEP, CANOPY_DEEP, SUNKEN)
                } else {
                    (CANOPY_ORANGE, CANOPY_BORDER, SUNKEN)
                }
            }
            PillStyle::Secondary => {
                if pressed {
                    (BORDER, BORDER, INK)
                } else {
                    (ELEVATED, BORDER, INK)
                }
            }
            PillStyle::Danger => {
                if pressed {
                    let deep = shade_color(CUTAWAY, 4, 5);
                    (deep, deep, INK)
                } else {
                    (CUTAWAY, CUTAWAY, INK)
                }
            }
            PillStyle::DangerSubtle => {
                if pressed {
                    (CUTAWAY, CUTAWAY, INK)
                } else {
                    (ELEVATED, CUTAWAY, CUTAWAY)
                }
            }
            PillStyle::Success => {
                if pressed {
                    let deep = shade_color(LANDED, 4, 5);
                    (deep, deep, SUNKEN)
                } else {
                    (LANDED, LANDED, SUNKEN)
                }
            }
            PillStyle::Chip => (ELEVATED_HOVER, BORDER, MUTED_INK),
        }
    }

    fn pill_style_for_id(ctl_id: usize, userdata: isize) -> PillStyle {
        match ctl_id {
            ID_CONNECT_BTN => {
                if userdata != 0 {
                    PillStyle::Secondary
                } else {
                    PillStyle::Primary
                }
            }
            ID_SEND_BTN | ID_PIP_OPEN | ID_CRED_SAVE => PillStyle::Primary,
            ID_STOP_BTN | ID_CONFIRM_DENY => PillStyle::Danger,
            ID_PIP_CLOSE => PillStyle::DangerSubtle,
            ID_CONFIRM_APPROVE => PillStyle::Success,
            ID_SHORTCUT_BADGE => PillStyle::Chip,
            _ => PillStyle::Secondary,
        }
    }

    unsafe fn draw_pill_button(
        hdc: HDC,
        rect: [i32; 4],
        label: &str,
        style: PillStyle,
        pressed: bool,
        disabled: bool,
        font_px: i32,
        weight: i32,
    ) {
        let (fill, border, text_color) = pill_colors(style, pressed, disabled);
        let radius = (rect[3] / 2).max(1);
        paint_round_rect(hdc, rect, radius, fill, Some(border));
        let inset = 5.min(rect[2] / 4);
        let text_rect = [
            rect[0] + inset,
            rect[1],
            (rect[2] - inset * 2).max(0),
            rect[3],
        ];
        draw_text(
            hdc,
            label,
            text_rect,
            text_color,
            cached_font(-font_px, weight),
            DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
    }

    unsafe fn draw_checkbox_button(
        hdc: HDC,
        rect: [i32; 4],
        label: &str,
        checked: bool,
        background: u32,
    ) {
        fill_solid_rect(hdc, rect, background);
        let box_size = 14;
        let box_x = rect[0] + 1;
        let box_y = rect[1] + (rect[3] - box_size) / 2;
        let box_rect = [box_x, box_y, box_size, box_size];
        if checked {
            paint_round_rect(hdc, box_rect, 4, CANOPY_ORANGE, Some(CANOPY_BORDER));
            let pen = CreatePen(PS_SOLID, 2, COLORREF(SUNKEN));
            let old_pen = SelectObject(hdc, HGDIOBJ(pen.0));
            let check = [
                POINT {
                    x: box_x + 3,
                    y: box_y + 7,
                },
                POINT {
                    x: box_x + 6,
                    y: box_y + 10,
                },
                POINT {
                    x: box_x + 11,
                    y: box_y + 4,
                },
            ];
            let _ = Polyline(hdc, &check);
            SelectObject(hdc, old_pen);
            let _ = DeleteObject(HGDIOBJ(pen.0));
        } else {
            paint_round_rect(hdc, box_rect, 4, ELEVATED, Some(BORDER));
        }
        let label_rect = [
            box_x + box_size + 6,
            rect[1],
            (rect[2] - box_size - 7).max(0),
            rect[3],
        ];
        if label_rect[2] > 0 {
            draw_text(
                hdc,
                label,
                label_rect,
                INK,
                cached_font(-12, FW_NORMAL.0 as i32),
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        }
    }

    unsafe fn draw_owner_button(dis: &DrawItemStruct) {
        let rect = rect_array(dis.rc_item);
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let ctl_id = dis.ctl_id as usize;
        let pressed = (dis.item_state & ODS_SELECTED_VAL) != 0;
        let disabled = (dis.item_state & ODS_DISABLED_VAL) != 0;
        let label = get_window_string(dis.hwnd_item);
        if matches!(
            ctl_id,
            ID_DRIVE_CONSENT | ID_KEEP_AWAKE | ID_OFFSCREEN
        ) {
            let checked = GetWindowLongPtrW(dis.hwnd_item, GWLP_USERDATA) != 0;
            let background = if ctl_id == ID_OFFSCREEN { SUNKEN } else { SURFACE };
            draw_checkbox_button(dis.hdc, rect, &label, checked, background);
            return;
        }
        if matches!(
            ctl_id,
            ID_MODE_DRY_RUN | ID_MODE_BACKGROUND | ID_MODE_DRIVE
        ) {
            let active = GetWindowLongPtrW(dis.hwnd_item, GWLP_USERDATA) != 0;
            let style = if active {
                PillStyle::Primary
            } else {
                PillStyle::Secondary
            };
            draw_pill_button(
                dis.hdc,
                rect,
                &label,
                style,
                pressed,
                false,
                12,
                FW_SEMIBOLD.0 as i32,
            );
            return;
        }
        let userdata = GetWindowLongPtrW(dis.hwnd_item, GWLP_USERDATA);
        let style = pill_style_for_id(ctl_id, userdata);
        if ctl_id == ID_SHORTCUT_BADGE {
            draw_pill_button(
                dis.hdc,
                rect,
                &label,
                PillStyle::Chip,
                false,
                false,
                10,
                FW_MEDIUM.0 as i32,
            );
        } else {
            draw_pill_button(
                dis.hdc,
                rect,
                &label,
                style,
                pressed,
                disabled,
                12,
                FW_SEMIBOLD.0 as i32,
            );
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
        let selection_field = dis.item_id == u32::MAX;
        let index = if selection_field {
            SendMessageW(dis.hwnd_item, CB_GETCURSEL_MSG, WPARAM(0), LPARAM(0)).0 as i32
        } else {
            dis.item_id as i32
        };
        let text = combo_text(dis.hwnd_item, index);
        if selection_field {
            fill_solid_rect(dis.hdc, rect, ELEVATED);
            let text_rect = [rect[0] + 12, rect[1], (rect[2] - 24).max(0), rect[3]];
            draw_text(
                dis.hdc,
                &text,
                text_rect,
                INK,
                cached_font(-13, FW_NORMAL.0 as i32),
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        } else {
            let selected = (dis.item_state & ODS_SELECTED_VAL) != 0;
            fill_solid_rect(
                dis.hdc,
                rect,
                if selected { ELEVATED_HOVER } else { SUNKEN },
            );
            let text_rect = [rect[0] + 10, rect[1], (rect[2] - 16).max(0), rect[3]];
            draw_text(
                dis.hdc,
                &text,
                text_rect,
                INK,
                cached_font(-12, FW_NORMAL.0 as i32),
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        }
    }

    struct PanelPaintSnapshot {
        status_word: &'static str,
        status_color: u32,
        workspace_text: String,
        workspace_active: bool,
        workspace_ok: bool,
        app_icon: isize,
    }

    fn status_presentation(state: &GuiRuntime) -> (&'static str, u32) {
        if state.demo_overlay && !state.session_active {
            return ("Listening", LANDED);
        }
        if !state.session_active {
            return ("Paused", MUTED_INK);
        }
        match state.hud_label.trim().to_ascii_lowercase().as_str() {
            "working" | "acting" | "executing" => ("Acting", CANOPY_ORANGE),
            "thinking" => ("Thinking", HOLD),
            "error" | "failed" | "failure" => ("Paused", CUTAWAY),
            "paused" | "idle" | "hold" => ("Paused", MUTED_INK),
            _ => ("Listening", LANDED),
        }
    }

    fn hud_presentation(state: &GuiRuntime) -> (&'static str, u32, String) {
        if state.demo_overlay && !state.session_active {
            return (
                "Listening",
                LANDED,
                "demo · 60 fps".to_string(),
            );
        }
        if !state.session_active {
            return ("Paused", MUTED_INK, String::new());
        }
        let (word, color) = status_presentation(state);
        (word, color, state.hud_metrics.clone())
    }

    fn panel_paint_snapshot() -> PanelPaintSnapshot {
        STATE.with(|cell| {
            if let Some(state) = cell.borrow().as_ref() {
                let (status_word, status_color) = status_presentation(state);
                PanelPaintSnapshot {
                    status_word,
                    status_color,
                    workspace_text: state.workspace_text.clone(),
                    workspace_active: state.workspace_active,
                    workspace_ok: state.workspace_ok,
                    app_icon: state.app_icon,
                }
            } else {
                PanelPaintSnapshot {
                    status_word: "Paused",
                    status_color: MUTED_INK,
                    workspace_text: "Checking workspace...".to_string(),
                    workspace_active: false,
                    workspace_ok: false,
                    app_icon: 0,
                }
            }
        })
    }

    unsafe fn paint_panel(hdc: HDC, snapshot: &PanelPaintSnapshot) {
        fill_solid_rect(hdc, [0, 0, PANEL_W, PANEL_H], SURFACE);

        // Header: DropMark, wordmark and live status pill.
        let icon_ok = if snapshot.app_icon != 0 {
            DrawIconEx(
                hdc,
                14,
                13,
                HICON(snapshot.app_icon as *mut c_void),
                26,
                26,
                0,
                HBRUSH::default(),
                DI_NORMAL,
            )
            .is_ok()
        } else {
            false
        };
        if !icon_ok {
            draw_drop_mark_gdi(hdc, [14, 13, 26, 26], CANOPY_ORANGE, CANOPY_BORDER);
        }
        draw_text(
            hdc,
            "Freefall",
            [48, 11, 90, 28],
            INK,
            cached_font(-18, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        paint_round_rect(hdc, [146, 16, 104, 20], 10, ELEVATED, Some(BORDER));
        draw_status_dot(hdc, [156, 22, 8, 8], snapshot.status_color);
        draw_text(
            hdc,
            snapshot.status_word,
            [168, 16, 76, 20],
            INK,
            cached_font(-11, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        // Ask / task command bar card.
        draw_card(hdc, [10, 42, 420, 54], 12, SUNKEN, BORDER);
        paint_input_frame(hdc, [14, 50, 194, 38], 9);

        // Segmented mode track.
        draw_card(hdc, [14, 98, 412, 34], 17, SUNKEN, BORDER);

        // Target app and integrated PiP workspace card.
        draw_card(hdc, [14, 176, 412, 160], 12, SUNKEN, BORDER);
        draw_text(
            hdc,
            "WORKSPACE",
            [26, 188, 74, 24],
            MUTED_INK,
            cached_font(-10, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        paint_round_rect(hdc, [104, 186, 242, 26], 13, ELEVATED, Some(BORDER));
        let strip_dot_color = if !snapshot.workspace_ok {
            HOLD
        } else if snapshot.workspace_active {
            CANOPY_ORANGE
        } else {
            LANDED
        };
        draw_status_dot(hdc, [116, 195, 8, 8], strip_dot_color);
        draw_text(
            hdc,
            &snapshot.workspace_text,
            [130, 186, 208, 26],
            if snapshot.workspace_ok { INK } else { MUTED_INK },
            cached_font(-11, FW_MEDIUM.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        paint_input_frame(hdc, [26, 220, 388, 30], 9);
        draw_text(
            hdc,
            "Off-screen keeps the target hidden from monitors",
            [26, 300, 280, 24],
            MUTED_INK,
            cached_font(-11, FW_NORMAL.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        // Provider strip.
        draw_text(
            hdc,
            "PROVIDER",
            [14, 351, 76, 24],
            MUTED_INK,
            cached_font(-10, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        paint_input_frame(hdc, [94, 348, 210, 30], 9);
        draw_text(
            hdc,
            "no API key needed",
            [316, 351, 110, 24],
            MUTED_INK,
            cached_font(-11, FW_NORMAL.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        // Activity log card.
        draw_card(hdc, [14, 390, 412, 276], 12, SUNKEN, BORDER);
        draw_text(
            hdc,
            "ACTIVITY LOG",
            [26, 400, 180, 20],
            MUTED_INK,
            cached_font(-10, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "buddy speech · actions · telemetry",
            [220, 400, 194, 20],
            MUTED_INK,
            cached_font(-10, FW_NORMAL.0 as i32),
            DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        paint_input_frame(hdc, [26, 424, 388, 230], 11);
    }

    unsafe fn paint_confirm(hwnd: HWND, hdc: HDC) {
        let mut client = RECT::default();
        let _ = GetClientRect(hwnd, &mut client);
        fill_solid_rect(hdc, [0, 0, client.right, client.bottom], SURFACE);
        fill_solid_rect(hdc, [16, 12, 3, 14], HOLD);
        draw_text(
            hdc,
            "CONFIRM ACTION",
            [26, 8, 240, 22],
            HOLD,
            cached_font(-10, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        fill_solid_rect(hdc, [16, 86, 324, 1], BORDER);
    }

    unsafe fn paint_creds(hwnd: HWND, hdc: HDC, present: &[bool]) {
        let mut client = RECT::default();
        let _ = GetClientRect(hwnd, &mut client);
        fill_solid_rect(hdc, [0, 0, client.right, client.bottom], SURFACE);
        draw_text(
            hdc,
            "Credentials",
            [18, 12, 300, 24],
            INK,
            cached_font(-16, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Stored in Windows Credential Manager · leave blank to keep existing",
            [18, 36, 444, 18],
            MUTED_INK,
            cached_font(-11, FW_NORMAL.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        for (idx, key) in KNOWN_CREDENTIAL_KEYS.iter().enumerate() {
            let y = 56 + (idx as i32) * 32;
            let saved = present.get(idx).copied().unwrap_or(false);
            draw_status_dot(
                hdc,
                [18, y + 9, 8, 8],
                if saved { LANDED } else { BORDER },
            );
            draw_text(
                hdc,
                key,
                [32, y + 2, 152, 22],
                if saved { INK } else { MUTED_INK },
                cached_font(-11, FW_SEMIBOLD.0 as i32),
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
            paint_input_frame(hdc, [192, y, 272, 26], 7);
        }
        draw_text(
            hdc,
            "Secrets stay in Windows Credential Manager.",
            [18, 304, 228, 28],
            MUTED_INK,
            cached_font(-10, FW_NORMAL.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
    }

    unsafe fn paint_hud(hdc: HDC) {
        let (word, color, metrics, app_icon) = STATE.with(|cell| {
            if let Some(state) = cell.borrow().as_ref() {
                let (word, color, metrics) = hud_presentation(state);
                (word, color, metrics, state.app_icon)
            } else {
                ("Paused", MUTED_INK, String::new(), 0)
            }
        });
        paint_round_rect(hdc, [0, 0, 320, 46], 14, SURFACE, Some(BORDER));
        let icon_ok = if app_icon != 0 {
            DrawIconEx(
                hdc,
                10,
                11,
                HICON(app_icon as *mut c_void),
                24,
                24,
                0,
                HBRUSH::default(),
                DI_NORMAL,
            )
            .is_ok()
        } else {
            false
        };
        if !icon_ok {
            draw_drop_mark_gdi(hdc, [10, 11, 24, 24], CANOPY_ORANGE, CANOPY_BORDER);
        }
        draw_status_dot(hdc, [42, 19, 8, 8], color);
        let label = format!("Freefall · {word}");
        draw_text(
            hdc,
            &label,
            [56, 8, 140, 30],
            INK,
            cached_font(-13, FW_SEMIBOLD.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        if !metrics.is_empty() {
            draw_text(
                hdc,
                &metrics,
                [190, 8, 118, 30],
                MUTED_INK,
                cached_font(-11, FW_MEDIUM.0 as i32),
                DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
            );
        }
    }

    unsafe fn paint_ghost(hdc: HDC) {
        fill_solid_rect(hdc, [0, 0, 32, 32], 0x0000_0000);
        let brush = cached_brush(CANOPY_ORANGE);
        let pen = CreatePen(PS_SOLID, 2, COLORREF(INK));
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

    unsafe fn window_outer_size(
        style: WINDOW_STYLE,
        exstyle: WINDOW_EX_STYLE,
        client_w: i32,
        client_h: i32,
    ) -> (i32, i32) {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: client_w,
            bottom: client_h,
        };
        let _ = AdjustWindowRectEx(&mut rect, style, false, exstyle);
        (
            (rect.right - rect.left).max(client_w),
            (rect.bottom - rect.top).max(client_h),
        )
    }

    unsafe fn apply_dark_chrome(
        hwnd: HWND,
        border_color: u32,
        caption_color: u32,
        text_color: u32,
    ) {
        let dark_mode = BOOL(1);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&dark_mode as *const BOOL).cast(),
            size_of::<BOOL>() as u32,
        );
        // Attribute 33 is DWMWA_WINDOW_CORNER_PREFERENCE; the value
        // DWMWCP_ROUND is 2 (Windows 11 rounded corners).
        let corner_preference = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            std::ptr::addr_of!(corner_preference).cast(),
            std::mem::size_of_val(&corner_preference) as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            (&border_color as *const u32).cast(),
            size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR,
            (&caption_color as *const u32).cast(),
            size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_TEXT_COLOR,
            (&text_color as *const u32).cast(),
            size_of::<u32>() as u32,
        );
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
        fill_solid_rect(hdc, [0, 0, width, height], ELEVATED);
        let text = combo_selection_text(hwnd, old_proc);
        draw_text(
            hdc,
            &text,
            [12, 0, (width - 36).max(0), height],
            INK,
            cached_font(-13, FW_NORMAL.0 as i32),
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        let chevron_x = width - 15;
        let chevron_y = height / 2;
        let pen = CreatePen(PS_SOLID, 2, COLORREF(MUTED_INK));
        let old_pen = SelectObject(hdc, HGDIOBJ(pen.0));
        let chevron = [
            POINT {
                x: chevron_x - 4,
                y: chevron_y - 2,
            },
            POINT {
                x: chevron_x,
                y: chevron_y + 2,
            },
            POINT {
                x: chevron_x + 4,
                y: chevron_y - 2,
            },
        ];
        let _ = Polyline(hdc, &chevron);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(HGDIOBJ(pen.0));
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

    unsafe fn set_placeholder_visible(state: &GuiRuntime, visible: bool) {
        let _ = ShowWindow(
            state.controls.prompt_placeholder,
            if visible { SW_SHOW } else { SW_HIDE },
        );
    }

    unsafe fn sync_prompt_placeholder(state: &GuiRuntime) {
        let text = get_window_string(state.controls.prompt_edit);
        let focused = GetFocus() == state.controls.prompt_edit;
        set_placeholder_visible(state, text.is_empty() && !focused);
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
            "(Full Display · Drive / Dry-Run)",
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
        let status = freefall_win_sys::workspace::detect_workspace_status();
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
    }

    unsafe fn select_mode(state: &mut GuiRuntime, index: usize) {
        state.mode_index = index;
        for (idx, button) in state.controls.mode_buttons.iter().enumerate() {
            let _ = SetWindowLongPtrW(
                *button,
                GWLP_USERDATA,
                if idx == index { 1 } else { 0 },
            );
            let _ = InvalidateRect(*button, None, true);
        }
    }

    unsafe fn toggle_checkbox(state: &mut GuiRuntime, hwnd: HWND, id: usize) {
        let next = GetWindowLongPtrW(hwnd, GWLP_USERDATA) == 0;
        let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, if next { 1 } else { 0 });
        match id {
            ID_DRIVE_CONSENT => state.drive_consent = next,
            ID_KEEP_AWAKE => state.keep_awake = next,
            ID_OFFSCREEN => state.offscreen = next,
            _ => {}
        }
        let _ = InvalidateRect(hwnd, None, true);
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
            append_log(state, "Disconnected session and stopped Brain.");
            return;
        }

        let mode = match state.mode_index {
            1 => "background",
            2 => "drive",
            _ => "dry-run",
        }
        .to_string();
        let target_app = current_target_choice(state).and_then(|choice| choice.session_target);
        let provider = get_window_string(state.controls.provider_edit);
        let provider = if provider.trim().is_empty() {
            "fake:demo".to_string()
        } else {
            provider.trim().to_string()
        };

        let store = WinCredentialStore::default();
        let brain_running = TcpStream::connect_timeout(
            &"127.0.0.1:8765".parse().unwrap(),
            Duration::from_millis(120),
        )
        .is_ok();
        if !brain_running {
            match spawn_brain_process(8765, &provider, "local", None, None, &store) {
                Ok(child) => {
                    state.brain_child = Some(child);
                    append_log(
                        state,
                        &format!(
                            "Started Freefall Brain (provider={provider}) on 127.0.0.1:8765"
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
            .unwrap_or(Some(1366));
        let config = SessionRunConfig {
            url: "ws://127.0.0.1:8765/v1/session".into(),
            mode,
            drive_consent: state.drive_consent,
            target_app,
            keep_awake: state.keep_awake,
            fps: 4.0,
            max_edge,
            initial_text: None,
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
        let result = freefall_win_sys::workspace::handle_workspace_op_ex(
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
                    ov.set_status("Listening", OverlayBuddyState::Listening);
                }
                set_connect_state(state, true);
                append_log(state, &format!("Connected ({session_id}, {provider})"));
            }
            UiBridgeEvent::Label(label) => {
                if state.hud_label != label {
                    if let Some(ov) = state.overlay.as_ref() {
                        ov.set_status(&label, state_from_label(&label));
                    }
                    state.hud_label = label;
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
                if let Some(ov) = state.overlay.as_ref() {
                    ov.set_status("Error", OverlayBuddyState::Error);
                }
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
        let cred_style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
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
        for (idx, _) in statuses.iter().enumerate() {
            let row_y = 56 + (idx as i32) * 32;
            if let Ok(edit) = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!(""),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE((ES_PASSWORD | ES_AUTOHSCROLL) as u32),
                192,
                row_y,
                272,
                26,
                hwnd,
                HMENU((ID_CRED_FIRST_EDIT + idx) as isize as *mut c_void),
                hinstance,
                None,
            ) {
                set_control_font(edit, -13, FW_NORMAL.0 as i32);
                set_edit_margins(edit, 10, 8);
                apply_child_round_region(edit, 272, 26, 7);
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
        apply_dark_chrome(hwnd, CANOPY_BORDER, SURFACE, INK);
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
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            while let Ok(event) = state.ui_rx.try_recv() {
                                events.push(event);
                            }
                        }
                    }
                });
                if !events.is_empty() {
                    STATE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut() {
                            if let Some(state) = guard.as_mut() {
                                for event in events {
                                    handle_ui_event(state, event);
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
                            if state.last_workspace_refresh.elapsed()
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
                    ID_PROMPT_PLACEHOLDER => {
                        if code == STN_CLICKED {
                            STATE.with(|cell| {
                                if let Some(state) = cell.borrow().as_ref() {
                                    let _ = SetFocus(state.controls.prompt_edit);
                                    set_placeholder_visible(state, false);
                                }
                            });
                        }
                    }
                    _ => {
                        STATE.with(|cell| {
                            if let Ok(mut guard) = cell.try_borrow_mut() {
                                if let Some(state) = guard.as_mut() {
                                    match id {
                                        ID_PROMPT_EDIT => match code {
                                            EN_SETFOCUS => set_placeholder_visible(state, false),
                                            EN_KILLFOCUS => sync_prompt_placeholder(state),
                                            EN_CHANGE => sync_prompt_placeholder(state),
                                            _ => {}
                                        },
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
                                                    sync_prompt_placeholder(state);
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
                                        ID_MODE_DRY_RUN => select_mode(state, 0),
                                        ID_MODE_BACKGROUND => select_mode(state, 1),
                                        ID_MODE_DRIVE => select_mode(state, 2),
                                        ID_DRIVE_CONSENT | ID_KEEP_AWAKE | ID_OFFSCREEN => {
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
                let hdc = HDC(wparam.0 as *mut c_void);
                let control = HWND(lparam.0 as *mut c_void);
                let control_id = GetDlgCtrlID(control);
                let (foreground, background) = if control_id == ID_PROMPT_PLACEHOLDER as i32 {
                    (MUTED_INK, ELEVATED)
                } else if control_id == ID_LOG_EDIT as i32 {
                    (INK, SUNKEN)
                } else {
                    (INK, SUNKEN)
                };
                let _ = SetTextColor(hdc, COLORREF(foreground));
                let _ = SetBkColor(hdc, COLORREF(background));
                LRESULT(cached_brush(background).0 as isize)
            }
            WM_CTLCOLOREDIT => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(ELEVATED));
                LRESULT(cached_brush(ELEVATED).0 as isize)
            }
            WM_CTLCOLORLISTBOX => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(SUNKEN));
                LRESULT(cached_brush(SUNKEN).0 as isize)
            }
            WM_CTLCOLORBTN => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(SURFACE));
                LRESULT(cached_brush(SURFACE).0 as isize)
            }
            WM_DRAWITEM => {
                let dis = &*(lparam.0 as *const DrawItemStruct);
                if dis.ctl_id as usize == ID_TARGET_COMBO {
                    draw_combo_item(dis);
                } else {
                    draw_owner_button(dis);
                }
                LRESULT(1)
            }
            WM_MEASUREITEM => {
                let mis = &mut *(lparam.0 as *mut MeasureItemStruct);
                if mis.ctl_type == ODT_COMBOBOX_VAL {
                    mis.item_height = 26;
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
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(SURFACE));
                LRESULT(cached_brush(SURFACE).0 as isize)
            }
            WM_CTLCOLOREDIT => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(INK));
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
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(SURFACE));
                LRESULT(cached_brush(SURFACE).0 as isize)
            }
            WM_CTLCOLOREDIT | WM_CTLCOLORLISTBOX => {
                let hdc = HDC(wparam.0 as *mut c_void);
                let _ = SetTextColor(hdc, COLORREF(INK));
                let _ = SetBkColor(hdc, COLORREF(SUNKEN));
                LRESULT(cached_brush(SUNKEN).0 as isize)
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
        let args: Vec<String> = std::env::args().collect();
        let no_hud = args.iter().any(|arg| arg == "--no-hud")
            || std::env::var("FREEFALL_NO_HUD").as_deref() == Ok("1");
        let demo_overlay = args.iter().any(|arg| arg == "--demo-overlay");
        let mut auto_exit_ms: Option<u64> = None;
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
            }
            index += 1;
        }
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
            register(w!("FreefallPanelClass"), panel_wnd_proc, SURFACE);
            register(w!("FreefallHudClass"), hud_wnd_proc, SURFACE);
            register(w!("FreefallGhostClass"), ghost_wnd_proc, 0x0000_0000);
            register(w!("FreefallConfirmClass"), confirm_wnd_proc, SURFACE);
            register(w!("FreefallCredsClass"), creds_wnd_proc, SURFACE);

            let (work_l, work_t, work_r, work_b) = primary_work_area();
            let panel_style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
            let (panel_w, panel_h) =
                window_outer_size(panel_style, WINDOW_EX_STYLE(0), PANEL_W, PANEL_H);
            let panel_x = (work_r - panel_w - 16).max(work_l);
            let panel_y = (work_b - panel_h - 16).max(work_t);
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
            apply_dark_chrome(panel, CANOPY_BORDER, SURFACE, INK);

            let connect_btn = create_owner_button(
                hinstance,
                panel,
                ID_CONNECT_BTN,
                "Connect",
                278,
                14,
                82,
                24,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_CREDS_BTN,
                "Keys",
                368,
                14,
                58,
                24,
            )?;

            let prompt_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!(""),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                14,
                50,
                194,
                38,
                panel,
                HMENU(ID_PROMPT_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(prompt_edit, -14, FW_NORMAL.0 as i32);
            set_edit_margins(prompt_edit, 12, 10);
            apply_child_round_region(prompt_edit, 194, 38, 9);

            let prompt_placeholder = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Ask Freefall..."),
                WS_CHILD
                    | WS_VISIBLE
                    | WINDOW_STYLE(
                        (SS_CENTERIMAGE_VAL | SS_NOPREFIX_VAL | SS_NOTIFY_VAL) as u32,
                    ),
                24,
                50,
                172,
                38,
                panel,
                HMENU(ID_PROMPT_PLACEHOLDER as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(prompt_placeholder, -14, FW_NORMAL.0 as i32);

            let _ = create_owner_button(
                hinstance,
                panel,
                ID_SHORTCUT_BADGE,
                "Ctrl+Space",
                214,
                58,
                70,
                22,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_SEND_BTN,
                "Send",
                306,
                50,
                58,
                38,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_STOP_BTN,
                "Stop",
                372,
                50,
                54,
                38,
            )?;

            let mode_dry = create_owner_button(
                hinstance,
                panel,
                ID_MODE_DRY_RUN,
                "Dry-Run",
                17,
                101,
                133,
                28,
            )?;
            let mode_background = create_owner_button(
                hinstance,
                panel,
                ID_MODE_BACKGROUND,
                "Background",
                154,
                101,
                132,
                28,
            )?;
            let mode_drive = create_owner_button(
                hinstance,
                panel,
                ID_MODE_DRIVE,
                "Drive",
                290,
                101,
                133,
                28,
            )?;
            let _ = SetWindowLongPtrW(mode_dry, GWLP_USERDATA, 1);
            let _ = SetWindowLongPtrW(mode_background, GWLP_USERDATA, 0);
            let _ = SetWindowLongPtrW(mode_drive, GWLP_USERDATA, 0);

            let drive_consent = create_owner_button(
                hinstance,
                panel,
                ID_DRIVE_CONSENT,
                "Drive Consent",
                14,
                142,
                136,
                24,
            )?;
            let _ = SetWindowLongPtrW(drive_consent, GWLP_USERDATA, 0);
            let keep_awake = create_owner_button(
                hinstance,
                panel,
                ID_KEEP_AWAKE,
                "Keep Awake",
                154,
                142,
                126,
                24,
            )?;
            let _ = SetWindowLongPtrW(keep_awake, GWLP_USERDATA, 1);

            let target_combo = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("COMBOBOX"),
                w!(""),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE(
                        (CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS) as u32,
                    ),
                26,
                220,
                388,
                280,
                panel,
                HMENU(ID_TARGET_COMBO as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(target_combo, -13, FW_NORMAL.0 as i32);
            SendMessageW(
                target_combo,
                CB_SETITEMHEIGHT_MSG,
                WPARAM((-1isize) as usize),
                LPARAM(24),
            );
            SendMessageW(
                target_combo,
                CB_SETITEMHEIGHT_MSG,
                WPARAM(0),
                LPARAM(26),
            );
            SendMessageW(
                target_combo,
                CB_SETDROPPEDWIDTH_MSG,
                WPARAM(0),
                LPARAM(388),
            );
            apply_child_round_region(target_combo, 388, 34, 9);
            install_combo_subclass(target_combo);

            let _ = create_owner_button(
                hinstance,
                panel,
                ID_REFRESH_APPS,
                "Refresh",
                352,
                188,
                62,
                24,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_PIP_OPEN,
                "Open PiP",
                26,
                258,
                132,
                32,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_PIP_UNPARK,
                "Unpark",
                168,
                258,
                112,
                32,
            )?;
            let _ = create_owner_button(
                hinstance,
                panel,
                ID_PIP_CLOSE,
                "Close PiP",
                290,
                258,
                124,
                32,
            )?;
            let offscreen_check = create_owner_button(
                hinstance,
                panel,
                ID_OFFSCREEN,
                "Off-Screen",
                320,
                300,
                94,
                24,
            )?;
            let _ = SetWindowLongPtrW(offscreen_check, GWLP_USERDATA, 1);

            let provider_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!("fake:demo"),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                94,
                348,
                210,
                30,
                panel,
                HMENU(ID_PROVIDER_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(provider_edit, -13, FW_NORMAL.0 as i32);
            set_edit_margins(provider_edit, 10, 8);
            apply_child_round_region(provider_edit, 210, 30, 9);

            let log_edit = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!("Freefall ready. Ctrl+Space toggles the panel."),
                WS_CHILD
                    | WS_VISIBLE
                    | WS_TABSTOP
                    | WINDOW_STYLE((ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY) as u32),
                26,
                424,
                388,
                230,
                panel,
                HMENU(ID_LOG_EDIT as isize as *mut c_void),
                hinstance,
                None,
            )?;
            set_control_font(log_edit, -12, FW_NORMAL.0 as i32);
            set_edit_margins(log_edit, 10, 10);
            apply_child_round_region(log_edit, 388, 230, 11);

            let overlay = if no_hud {
                None
            } else {
                OverlayManager::new(true).ok()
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

            let confirm_style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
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
            apply_dark_chrome(confirm_win, HOLD, SURFACE, INK);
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
                        mode_buttons: [mode_dry, mode_background, mode_drive],
                        target_combo,
                        provider_edit,
                        connect_btn,
                        prompt_edit,
                        prompt_placeholder,
                        log_edit,
                    },
                    rt,
                    ui_rx,
                    ui_tx,
                    cmd_tx: None,
                    brain_child: None,
                    target_choices: Vec::new(),
                    session_active: false,
                    hud_label: "Paused".to_string(),
                    hud_metrics: String::new(),
                    last_telemetry_at: None,
                    ghost_hide_at: None,
                    pending_confirm: None,
                    logs: "Freefall ready. Ctrl+Space toggles the panel.".to_string(),
                    cred_edits: Vec::new(),
                    cred_present: Vec::new(),
                    mode_index: 0,
                    drive_consent: false,
                    keep_awake: true,
                    offscreen: true,
                    workspace_text: "Checking workspace...".to_string(),
                    workspace_active: false,
                    workspace_ok: false,
                    last_workspace_refresh: Instant::now(),
                    demo_overlay,
                    app_icon: icon_big_raw,
                    overlay,
                };
                populate_targets(&mut state);
                refresh_workspace_status(&mut state);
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

