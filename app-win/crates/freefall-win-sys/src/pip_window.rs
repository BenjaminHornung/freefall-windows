//! Hardware-composited DWM Thumbnail Picture-in-Picture preview window.
//!
//! On Windows this module owns a single always-on-top, non-activating window
//! (`FreefallPiPClass`) on a dedicated message-pump thread. The target window
//! is shown through `DwmRegisterThumbnail` / `DwmUpdateThumbnailProperties`,
//! so the desktop compositor renders a live preview with no CPU capture or
//! encode work.
//!
//! On other platforms a small in-memory stub tracks open/source state so unit
//! tests and non-Windows CI builds compile and behave predictably.

#[cfg(any(not(windows), test))]
use anyhow::{ensure, Result};

/// Pure in-memory lifecycle model used by the non-Windows stub and tests.
#[cfg(any(not(windows), test))]
#[derive(Debug, Default, Clone)]
pub(crate) struct PipStubState {
    open: bool,
    source_hwnd: Option<isize>,
}

#[cfg(any(not(windows), test))]
impl PipStubState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn open(&mut self, source_hwnd: isize) -> Result<()> {
        ensure!(source_hwnd != 0, "invalid PiP source window handle");
        self.open = true;
        self.source_hwnd = Some(source_hwnd);
        Ok(())
    }

    pub(crate) fn retarget(&mut self, source_hwnd: isize) -> Result<()> {
        ensure!(source_hwnd != 0, "invalid PiP source window handle");
        ensure!(self.open, "PiP window is not open");
        self.source_hwnd = Some(source_hwnd);
        Ok(())
    }

    pub(crate) fn close(&mut self) -> bool {
        let was_open = self.open;
        self.open = false;
        self.source_hwnd = None;
        was_open
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open
    }

    pub(crate) fn active_source_hwnd(&self) -> Option<isize> {
        if self.open {
            self.source_hwnd
        } else {
            None
        }
    }
}

/// Computes the largest centered rectangle with the source aspect ratio that
/// fits inside `client_w` x `client_h`.
///
/// Returns `(left, top, right, bottom)` in client coordinates. Invalid client
/// or source dimensions fall back to the full client rect.
pub fn compute_aspect_fit_rect(
    client_w: i32,
    client_h: i32,
    src_w: i32,
    src_h: i32,
) -> (i32, i32, i32, i32) {
    let client_w = client_w.max(0);
    let client_h = client_h.max(0);
    if client_w == 0 || client_h == 0 || src_w <= 0 || src_h <= 0 {
        return (0, 0, client_w, client_h);
    }

    let cw = client_w as i64;
    let ch = client_h as i64;
    let sw = src_w as i64;
    let sh = src_h as i64;
    let (dest_w, dest_h) = if sw * ch >= cw * sh {
        let dest_w = cw;
        let dest_h = ((cw * sh) / sw).clamp(1, ch);
        (dest_w, dest_h)
    } else {
        let dest_h = ch;
        let dest_w = ((ch * sw) / sh).clamp(1, cw);
        (dest_w, dest_h)
    };
    let left = (cw - dest_w) / 2;
    let top = (ch - dest_h) / 2;
    (
        left as i32,
        top as i32,
        (left + dest_w) as i32,
        (top + dest_h) as i32,
    )
}

/// Margin in pixels between the PiP window and the target monitor work-area
/// edges.
pub const PIP_WINDOW_MARGIN: i32 = 24;

/// Computes the bottom-right origin of a PiP window inside a monitor work
/// area given as `[left, top, width, height]`.
///
/// The origin is clamped to the work-area origin so tiny or negative-origin
/// work areas still yield valid coordinates that keep the window inside the
/// monitor whenever the window fits.
pub fn compute_pip_window_origin(
    work_area: [i32; 4],
    outer_w: i32,
    outer_h: i32,
    margin: i32,
) -> (i32, i32) {
    let [work_left, work_top, work_width, work_height] = work_area;
    let work_right = i64::from(work_left) + i64::from(work_width);
    let work_bottom = i64::from(work_top) + i64::from(work_height);
    let margin = i64::from(margin.max(0));
    let x = (work_right - i64::from(outer_w.max(0)) - margin).max(i64::from(work_left));
    let y = (work_bottom - i64::from(outer_h.max(0)) - margin).max(i64::from(work_top));
    (
        x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    )
}

/// Returns the work area (`[left, top, width, height]`) of the monitor under
/// the mouse cursor, falling back to the primary monitor's work area.
#[cfg(windows)]
fn active_cursor_work_area() -> [i32; 4] {
    use std::mem::size_of;
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

    fn primary_work_area() -> [i32; 4] {
        let (left, top, right, bottom) = crate::displays::primary_work_area();
        [
            left,
            top,
            right.saturating_sub(left).max(1),
            bottom.saturating_sub(top).max(1),
        ]
    }

    unsafe {
        let mut point = POINT::default();
        if GetCursorPos(&mut point).is_err() {
            return primary_work_area();
        }
        let monitor = MonitorFromPoint(point, MONITOR_DEFAULTTONEAREST);
        if monitor.is_invalid() {
            return primary_work_area();
        }
        let mut info = MONITORINFO::default();
        info.cbSize = size_of::<MONITORINFO>() as u32;
        if !GetMonitorInfoW(monitor, &mut info).as_bool() {
            return primary_work_area();
        }
        let width = info.rcWork.right.saturating_sub(info.rcWork.left);
        let height = info.rcWork.bottom.saturating_sub(info.rcWork.top);
        if width <= 0 || height <= 0 {
            return primary_work_area();
        }
        [info.rcWork.left, info.rcWork.top, width, height]
    }
}

/// Fixed height of the interactive bottom control bar in PiP client pixels.
pub const FOOTER_HEIGHT: i32 = 38;
/// Padding between the client edge and the thumbnail area.
pub const THUMB_PAD: i32 = 6;

const BTN_HEIGHT: i32 = 24;
const BTN_UNPARK_WIDTH: i32 = 58;
const BTN_FOCUS_WIDTH: i32 = 46;
const BTN_CLOSE_WIDTH: i32 = 48;
const BTN_GAP: i32 = 6;
const FOOTER_PAD_RIGHT: i32 = 8;

/// Client-space rectangles (left, top, right, bottom) for the PiP viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipLayout {
    pub thumb_rect: [i32; 4],
    pub footer_rect: [i32; 4],
    pub btn_unpark: [i32; 4],
    pub btn_focus: [i32; 4],
    pub btn_close: [i32; 4],
}

/// Computes the thumbnail, footer, and control button layout for a PiP client
/// size. The thumbnail is aspect-fit inside the padded region above the footer
/// so the bottom control bar always stays clear and clickable.
pub fn compute_pip_layout(client_w: i32, client_h: i32, src_w: i32, src_h: i32) -> PipLayout {
    let cw = client_w.max(0);
    let ch = client_h.max(0);

    let footer_top = ch.saturating_sub(FOOTER_HEIGHT).max(0);
    let footer_rect = [0, footer_top, cw, ch];

    let footer_h = ch - footer_top;
    let button_h = BTN_HEIGHT.min(footer_h).max(0);
    let button_top = footer_top + (footer_h - button_h) / 2;
    let button_bottom = button_top + button_h;

    let button_span = cw.saturating_sub(FOOTER_PAD_RIGHT).max(0);
    let desired_span = BTN_UNPARK_WIDTH + BTN_FOCUS_WIDTH + BTN_CLOSE_WIDTH + BTN_GAP * 2;
    let (unpark_w, focus_w, close_w, gap) = if button_span >= desired_span {
        (BTN_UNPARK_WIDTH, BTN_FOCUS_WIDTH, BTN_CLOSE_WIDTH, BTN_GAP)
    } else {
        let scale = |value: i32| -> i32 {
            ((i64::from(value) * i64::from(button_span)) / i64::from(desired_span)) as i32
        };
        (
            scale(BTN_UNPARK_WIDTH),
            scale(BTN_FOCUS_WIDTH),
            scale(BTN_CLOSE_WIDTH),
            scale(BTN_GAP),
        )
    };

    let right = button_span;
    let close_left = right.saturating_sub(close_w).max(0);
    let focus_right = close_left.saturating_sub(gap).max(0);
    let focus_left = focus_right.saturating_sub(focus_w).max(0);
    let unpark_right = focus_left.saturating_sub(gap).max(0);
    let unpark_left = unpark_right.saturating_sub(unpark_w).max(0);

    let btn_unpark = [unpark_left, button_top, unpark_right, button_bottom];
    let btn_focus = [focus_left, button_top, focus_right, button_bottom];
    let btn_close = [close_left, button_top, right, button_bottom];

    let area_left = THUMB_PAD.min(cw);
    let area_right = cw.saturating_sub(THUMB_PAD).max(area_left);
    let area_bottom = ch
        .saturating_sub(FOOTER_HEIGHT)
        .saturating_sub(THUMB_PAD)
        .max(THUMB_PAD + 1)
        .min(footer_top)
        .min(ch);
    let area_top = THUMB_PAD.min(ch).min(area_bottom);
    let area_w = area_right - area_left;
    let area_h = area_bottom - area_top;
    let (left, top, right, bottom) = compute_aspect_fit_rect(area_w, area_h, src_w, src_h);
    let thumb_rect = [
        area_left + left,
        area_top + top,
        area_left + right,
        area_top + bottom,
    ];

    PipLayout {
        thumb_rect,
        footer_rect,
        btn_unpark,
        btn_focus,
        btn_close,
    }
}

#[cfg(not(windows))]
mod stub_impl {
    use super::PipStubState;
    use anyhow::Result;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    static STUB: OnceLock<Mutex<PipStubState>> = OnceLock::new();

    fn stub() -> &'static Mutex<PipStubState> {
        STUB.get_or_init(|| Mutex::new(PipStubState::new()))
    }

    fn lock_stub() -> MutexGuard<'static, PipStubState> {
        stub()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn open_pip(source_hwnd: isize, title: &str, width: i32, height: i32) -> Result<()> {
        open_pip_with_badge(source_hwnd, title, "PiP", width, height)
    }

    pub fn open_pip_with_badge(
        source_hwnd: isize,
        _title: &str,
        _badge: &str,
        _width: i32,
        _height: i32,
    ) -> Result<()> {
        lock_stub().open(source_hwnd)
    }

    pub fn retarget_pip(source_hwnd: isize) -> Result<()> {
        lock_stub().retarget(source_hwnd)
    }

    pub fn close_pip() -> Result<()> {
        let _ = lock_stub().close();
        Ok(())
    }

    pub fn is_pip_open() -> bool {
        lock_stub().is_open()
    }

    pub fn active_source_hwnd() -> Option<isize> {
        lock_stub().active_source_hwnd()
    }

    pub fn active_pip_hwnd() -> Option<isize> {
        None
    }

    pub fn query_source_size() -> Option<(i32, i32)> {
        None
    }

    pub fn dwm_pip_supported() -> bool {
        false
    }
}

#[cfg(windows)]
mod win_impl {
    use super::{
        active_cursor_work_area, compute_pip_layout, compute_pip_window_origin, PipLayout,
        PIP_WINDOW_MARGIN,
    };
    use std::cell::RefCell;
    use std::ffi::OsStr;
    use std::mem::{size_of, size_of_val};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::mpsc::{self, SyncSender};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use anyhow::{anyhow, bail, Context, Result};
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        COLORREF, GetLastError, BOOL, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM,
        LRESULT, RECT, SIZE, WPARAM,
    };
    use windows::Win32::Graphics::Dwm::{
        DwmIsCompositionEnabled, DwmQueryThumbnailSourceSize, DwmRegisterThumbnail,
        DwmSetWindowAttribute, DwmUnregisterThumbnail, DwmUpdateThumbnailProperties,
        DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
        DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DWM_THUMBNAIL_PROPERTIES, DWM_TNP_OPACITY,
        DWM_TNP_RECTDESTINATION, DWM_TNP_SOURCECLIENTAREAONLY, DWM_TNP_VISIBLE,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, BitBlt, CreateCompatibleDC, CreateDIBSection, CreateFontW, CreateSolidBrush,
        DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, GdiFlush, GetTextExtentPoint32W,
        HBRUSH, HDC, HFONT, HGDIOBJ, InvalidateRect, SelectObject, SetBkMode, SetTextColor,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_CENTER,
        DT_END_ELLIPSIS, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, FF_DONTCARE, FW_NORMAL,
        OUT_DEFAULT_PRECIS, PAINTSTRUCT, SRCCOPY, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect,
        GetMessageW, GetWindowTextLengthW, GetWindowTextW, IsIconic, IsWindow, LoadCursorW,
        PostMessageW, PostQuitMessage, RegisterClassExW, SendMessageW, SetForegroundWindow,
        SetWindowPos, SetWindowTextW, ShowWindow, TranslateMessage, HWND_TOPMOST, IDC_ARROW, MSG,
        SWP_NOACTIVATE, SWP_SHOWWINDOW, SW_RESTORE, SW_SHOWNOACTIVATE, WM_APP, WM_CLOSE,
        WM_DESTROY, WM_ERASEBKGND, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_SIZE, WNDCLASSEXW,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_OVERLAPPEDWINDOW,
    };

    const WM_PIP_RETARGET: u32 = WM_APP + 10;
    const WM_PIP_UPDATE: u32 = WM_APP + 11;
    // The windows crate exposes WM_MOUSELEAVE under Win32_UI_Controls, which is
    // not enabled for this crate; the message id is stable since Windows 2000.
    const WM_MOUSELEAVE: u32 = 0x02A3;

    // Freefall design tokens stored in Win32 COLORREF (0x00BBGGRR) form.
    const COLOR_BACKDROP: u32 = 0x001C1715; // #15171C deep canvas letterbox
    const COLOR_FOOTER: u32 = 0x00261F1D; // #1D1F26 dark chrome / footer
    // Button and badge tokens mirror freefall_app::theme (BUTTON, BUTTON_BORDER,
    // BUTTON_PRESSED, CUTAWAY_ACTIVE, CANOPY_TEXT and a 14 % Canopy tint).
    const COLOR_PILL: u32 = 0x00392E2A; // #2A2E39 divider / idle button
    const COLOR_PILL_HOVER: u32 = 0x00473934; // #343947 hover button
    const COLOR_BUTTON_BORDER: u32 = 0x004E3F39; // #393F4E button border
    const COLOR_BADGE_FILL: u32 = 0x0028283D; // #3D2828 canopy-tinted badge
    const COLOR_BADGE_BORDER: u32 = 0x002B3B7C; // #7C3B2B canopy badge border
    const COLOR_BADGE_TEXT: u32 = 0x00668FFF; // #FF8F66 canopy label
    const COLOR_LIVE_GREEN: u32 = 0x008BC938; // #38C98B landed green
    const COLOR_WINDOW_BORDER: u32 = 0x004C3F3A; // #3A3F4C panel border
    const COLOR_TEXT_PRIMARY: u32 = 0x00F7F4F3; // #F3F4F7
    const COLOR_CLOSE_HOVER: u32 = 0x005436D9; // #D93654 cutaway crimson
    const COLOR_WHITE: u32 = 0x00FFFFFF;

    const BTN_UNPARK: usize = 0;
    const BTN_FOCUS: usize = 1;
    const BTN_CLOSE: usize = 2;

    struct PipWindowContext {
        thumbnail: isize,
        source_hwnd: isize,
        badge: String,
        label: String,
        hovered_btn: Option<usize>,
        tracking_mouse: bool,
        font: HFONT,
    }

    struct ContentUpdateRequest {
        badge: Option<String>,
        label: Option<String>,
    }

    thread_local! {
        static PIP_CTX: RefCell<Option<PipWindowContext>> = RefCell::new(None);
    }

    #[derive(Default)]
    struct PipRuntime {
        open: bool,
        source_hwnd: Option<isize>,
        window_hwnd: Option<isize>,
        thumbnail: Option<isize>,
        thread: Option<JoinHandle<()>>,
    }

    static RUNTIME: OnceLock<Mutex<PipRuntime>> = OnceLock::new();
    static API_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn runtime() -> &'static Mutex<PipRuntime> {
        RUNTIME.get_or_init(|| Mutex::new(PipRuntime::default()))
    }

    fn lock_runtime() -> MutexGuard<'static, PipRuntime> {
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

    fn normalized_title(title: &str) -> String {
        let trimmed = title.trim();
        if trimmed.is_empty() {
            "Freefall PiP".to_string()
        } else {
            trimmed.to_string()
        }
    }

    fn normalized_badge(badge: &str) -> String {
        let trimmed = badge.trim();
        if trimmed.is_empty() {
            "PiP".to_string()
        } else {
            trimmed.to_string()
        }
    }

    fn footer_label(title: &str) -> String {
        let normalized = normalized_title(title);
        normalized
            .strip_prefix("Freefall PiP \u{00b7} ")
            .map(str::to_string)
            .unwrap_or(normalized)
    }

    unsafe fn apply_windows11_styling(hwnd: HWND) {
        let dark_mode = BOOL(1);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&dark_mode as *const BOOL).cast(),
            size_of_val(&dark_mode) as u32,
        );
        let corner_preference = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            std::ptr::addr_of!(corner_preference).cast(),
            size_of_val(&corner_preference) as u32,
        );
        let border_color: u32 = COLOR_WINDOW_BORDER;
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

    fn create_pip_font() -> HFONT {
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

    unsafe fn fill_pip_rect(hdc: HDC, rect: [i32; 4], color: u32) {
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

    /// Pixels of the off-screen 32-bpp DIB the footer is painted into. Shapes
    /// are filled with signed-distance coverage so pills and buttons get the
    /// same anti-aliased curves as the main Freefall panel instead of GDI
    /// `RoundRect` stair-steps.
    struct PipPixels {
        bits: *mut u32,
        width: i32,
        height: i32,
    }

    impl PipPixels {
        /// Blends `colorref` into the pixels where `coverage` returns > 0.
        unsafe fn shade(&self, rect: [i32; 4], color: u32, coverage: impl Fn(f32, f32) -> f32) {
            // GDI may have pending fills/text on this DIB; flush before CPU writes.
            let _ = GdiFlush();
            let (r, g, b) = (color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF);
            for y in rect[1].max(0)..rect[3].min(self.height) {
                for x in rect[0].max(0)..rect[2].min(self.width) {
                    let alpha = coverage(x as f32 + 0.5, y as f32 + 0.5).clamp(0.0, 1.0);
                    if alpha <= 0.0 {
                        continue;
                    }
                    let pixel = self.bits.add((y * self.width + x) as usize);
                    let dst = *pixel;
                    let mixc = |d: u32, s: u32| {
                        (d as f32 + (s as f32 - d as f32) * alpha).round() as u32 & 0xFF
                    };
                    let red = mixc((dst >> 16) & 0xFF, r);
                    let green = mixc((dst >> 8) & 0xFF, g);
                    let blue = mixc(dst & 0xFF, b);
                    *pixel = (red << 16) | (green << 8) | blue;
                }
            }
        }

        /// Fills an anti-aliased rounded rect given as `[left, top, right, bottom]`.
        unsafe fn fill_round_rect(&self, rect: [i32; 4], radius: f32, color: u32) {
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                return;
            }
            let (left, top, right, bottom) =
                (rect[0] as f32, rect[1] as f32, rect[2] as f32, rect[3] as f32);
            let radius = radius.max(0.0).min((right - left) * 0.5).min((bottom - top) * 0.5);
            self.shade(rect, color, |px, py| {
                let qx = (px - (left + right) * 0.5).abs() - ((right - left) * 0.5 - radius);
                let qy = (py - (top + bottom) * 0.5).abs() - ((bottom - top) * 0.5 - radius);
                let distance =
                    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - radius;
                0.5 - distance
            });
        }

        /// Fills a rounded body with a crisp 1 px border.
        unsafe fn draw_round_card(&self, rect: [i32; 4], radius: f32, fill: u32, border: u32) {
            self.fill_round_rect(rect, radius, border);
            self.fill_round_rect(
                [rect[0] + 1, rect[1] + 1, rect[2] - 1, rect[3] - 1],
                (radius - 1.0).max(0.0),
                fill,
            );
        }

        unsafe fn fill_circle(&self, cx: f32, cy: f32, radius: f32, color: u32) {
            let bounds = [
                (cx - radius - 1.0).floor() as i32,
                (cy - radius - 1.0).floor() as i32,
                (cx + radius + 1.0).ceil() as i32,
                (cy + radius + 1.0).ceil() as i32,
            ];
            self.shade(bounds, color, |px, py| 0.5 - ((px - cx).hypot(py - cy) - radius));
        }
    }

    unsafe fn measure_pip_text(hdc: HDC, text: &str) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = SIZE::default();
        let _ = GetTextExtentPoint32W(hdc, &wide, &mut size);
        size.cx.max(0)
    }

    unsafe fn draw_pip_text(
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

    unsafe fn draw_pip_button(
        hdc: HDC,
        pixels: &PipPixels,
        rect: [i32; 4],
        label: &str,
        hovered: bool,
        destructive: bool,
    ) {
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return;
        }
        let (fill_color, border_color, text_color) = match (hovered, destructive) {
            (true, true) => (COLOR_CLOSE_HOVER, COLOR_CLOSE_HOVER, COLOR_WHITE),
            (true, false) => (COLOR_PILL_HOVER, COLOR_BUTTON_BORDER, COLOR_TEXT_PRIMARY),
            (false, _) => (COLOR_PILL, COLOR_BUTTON_BORDER, COLOR_TEXT_PRIMARY),
        };
        pixels.draw_round_card(rect, 7.0, fill_color, border_color);
        let inset = 2.min((rect[2] - rect[0]) / 2);
        let text_rect = [rect[0] + inset, rect[1], rect[2] - inset, rect[3]];
        draw_pip_text(hdc, label, text_rect, text_color, DT_CENTER | DT_END_ELLIPSIS);
    }

    unsafe fn pip_layout_for_window(hwnd: HWND, thumbnail: isize) -> PipLayout {
        let mut client = RECT::default();
        if GetClientRect(hwnd, &mut client).is_err() {
            return compute_pip_layout(0, 0, 0, 0);
        }
        let (src_w, src_h) = match DwmQueryThumbnailSourceSize(thumbnail) {
            Ok(size) if size.cx > 0 && size.cy > 0 => (size.cx, size.cy),
            _ => (0, 0),
        };
        compute_pip_layout(
            (client.right - client.left).max(0),
            (client.bottom - client.top).max(0),
            src_w,
            src_h,
        )
    }

    fn lparam_client_point(lparam: LPARAM) -> (i32, i32) {
        let packed = lparam.0 as u32;
        let x = (packed & 0xFFFF) as u16 as i16 as i32;
        let y = ((packed >> 16) & 0xFFFF) as u16 as i16 as i32;
        (x, y)
    }

    fn point_in_pip_rect(rect: [i32; 4], x: i32, y: i32) -> bool {
        rect[2] > rect[0]
            && rect[3] > rect[1]
            && x >= rect[0]
            && x < rect[2]
            && y >= rect[1]
            && y < rect[3]
    }

    fn hit_test_pip_button(layout: &PipLayout, x: i32, y: i32) -> Option<usize> {
        if point_in_pip_rect(layout.btn_unpark, x, y) {
            Some(BTN_UNPARK)
        } else if point_in_pip_rect(layout.btn_focus, x, y) {
            Some(BTN_FOCUS)
        } else if point_in_pip_rect(layout.btn_close, x, y) {
            Some(BTN_CLOSE)
        } else {
            None
        }
    }

    fn send_content_update(hwnd: HWND, badge: Option<&str>, label: Option<&str>) {
        let request = ContentUpdateRequest {
            badge: badge.map(str::to_string),
            label: label.map(str::to_string),
        };
        unsafe {
            let _ = SendMessageW(
                hwnd,
                WM_PIP_UPDATE,
                WPARAM(0),
                LPARAM((&request as *const ContentUpdateRequest) as isize),
            );
        }
    }

    fn update_pip_badge(hwnd: HWND, badge: &str) {
        let changed = PIP_CTX.with(|cell| {
            let mut borrowed = cell.borrow_mut();
            match borrowed.as_mut() {
                Some(context) if context.badge != badge => {
                    context.badge = badge.to_string();
                    true
                }
                _ => false,
            }
        });
        if changed {
            unsafe {
                let _ = InvalidateRect(hwnd, None, false);
            }
        }
    }

    fn compute_pip_rect(width: i32, height: i32) -> (i32, i32, i32, i32) {
        let [work_left, work_top, work_width, work_height] = active_cursor_work_area();
        let work_w = work_width.max(1);
        let work_h = work_height.max(1);
        let min_w = 160.min(work_w);
        let min_h = 90.min(work_h);
        let w = width.clamp(min_w, work_w);
        let h = height.clamp(min_h, work_h);
        let (x, y) = compute_pip_window_origin(
            [work_left, work_top, work_w, work_h],
            w,
            h,
            PIP_WINDOW_MARGIN,
        );
        (x, y, w, h)
    }

    unsafe fn update_thumbnail_destination(hwnd: HWND, thumbnail: isize) -> Result<()> {
        let mut client = RECT::default();
        GetClientRect(hwnd, &mut client)?;
        let width = (client.right - client.left).max(1);
        let height = (client.bottom - client.top).max(1);
        let (src_w, src_h) = match DwmQueryThumbnailSourceSize(thumbnail) {
            Ok(size) if size.cx > 0 && size.cy > 0 => (size.cx, size.cy),
            _ => (0, 0),
        };
        let layout = compute_pip_layout(width, height, src_w, src_h);
        let properties = DWM_THUMBNAIL_PROPERTIES {
            dwFlags: DWM_TNP_RECTDESTINATION
                | DWM_TNP_VISIBLE
                | DWM_TNP_OPACITY
                | DWM_TNP_SOURCECLIENTAREAONLY,
            rcDestination: RECT {
                left: layout.thumb_rect[0],
                top: layout.thumb_rect[1],
                right: layout.thumb_rect[2],
                bottom: layout.thumb_rect[3],
            },
            rcSource: RECT::default(),
            opacity: 255,
            fVisible: BOOL(1),
            fSourceClientAreaOnly: BOOL(1),
        };
        DwmUpdateThumbnailProperties(thumbnail, &properties)?;
        Ok(())
    }

    struct RetargetRequest {
        source_hwnd: isize,
        thumbnail: isize,
        ok: bool,
        error: Option<String>,
    }

    unsafe fn paint_pip_window(hwnd: HWND, hdc: HDC) {
        let mut client = RECT::default();
        if GetClientRect(hwnd, &mut client).is_err() {
            return;
        }
        let width = (client.right - client.left).max(0);
        let height = (client.bottom - client.top).max(0);
        if width == 0 || height == 0 {
            return;
        }

        let (thumbnail, badge, label, hovered, font) = PIP_CTX.with(|cell| {
            let borrowed = cell.borrow();
            match borrowed.as_ref() {
                Some(context) => (
                    context.thumbnail,
                    context.badge.clone(),
                    context.label.clone(),
                    context.hovered_btn,
                    context.font,
                ),
                None => (0, String::new(), String::new(), None, HFONT::default()),
            }
        });
        let (src_w, src_h) = if thumbnail != 0 {
            match DwmQueryThumbnailSourceSize(thumbnail) {
                Ok(size) if size.cx > 0 && size.cy > 0 => (size.cx, size.cy),
                _ => (0, 0),
            }
        } else {
            (0, 0)
        };
        let layout = compute_pip_layout(width, height, src_w, src_h);

        let mem_dc = CreateCompatibleDC(hdc);
        if mem_dc.0.is_null() {
            return;
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let bitmap = match CreateDIBSection(mem_dc, &info, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bitmap) if !bits.is_null() => bitmap,
            Ok(bitmap) => {
                let _ = DeleteObject(HGDIOBJ(bitmap.0));
                let _ = DeleteDC(mem_dc);
                return;
            }
            Err(_) => {
                let _ = DeleteDC(mem_dc);
                return;
            }
        };
        let pixels = PipPixels {
            bits: bits.cast(),
            width,
            height,
        };
        let old_bitmap = SelectObject(mem_dc, HGDIOBJ(bitmap.0));
        let old_font = if font.0.is_null() {
            None
        } else {
            Some(SelectObject(mem_dc, HGDIOBJ(font.0)))
        };

        fill_pip_rect(mem_dc, [0, 0, width, height], COLOR_BACKDROP);
        let footer = layout.footer_rect;
        fill_pip_rect(mem_dc, footer, COLOR_FOOTER);
        if footer[3] > footer[1] {
            fill_pip_rect(
                mem_dc,
                [footer[0], footer[1], footer[2], footer[1] + 1],
                COLOR_PILL,
            );
        }

        let footer_h = footer[3] - footer[1];
        if footer_h > 0 && footer[2] > footer[0] {
            let center_y = footer[1] + footer_h / 2;
            let content_left = footer[0] + 10;
            let content_right = layout.btn_unpark[0].saturating_sub(8);
            if content_right > content_left {
                let dot_size = 8.min(footer_h);
                pixels.fill_circle(
                    content_left as f32 + dot_size as f32 / 2.0,
                    footer[1] as f32 + footer_h as f32 / 2.0,
                    dot_size as f32 / 2.0 - 0.5,
                    COLOR_LIVE_GREEN,
                );
                let mut cursor_x = content_left + dot_size + 8;

                if !badge.is_empty() && cursor_x < content_right {
                    let pill_h = 20.min(footer_h);
                    let pill_top = center_y - pill_h / 2;
                    let max_pill_w = content_right - cursor_x;
                    let desired_pill_w = measure_pip_text(mem_dc, &badge) + 16;
                    let pill_w = desired_pill_w.min(max_pill_w);
                    if pill_w >= 10 {
                        let pill_rect =
                            [cursor_x, pill_top, cursor_x + pill_w, pill_top + pill_h];
                        pixels.draw_round_card(pill_rect, (pill_h / 2) as f32, COLOR_BADGE_FILL, COLOR_BADGE_BORDER);
                        let inset = 8.min((pill_w - 2) / 2);
                        draw_pip_text(
                            mem_dc,
                            &badge,
                            [
                                pill_rect[0] + inset,
                                pill_top,
                                pill_rect[2] - inset,
                                pill_top + pill_h,
                            ],
                            COLOR_BADGE_TEXT,
                            DT_CENTER | DT_END_ELLIPSIS,
                        );
                        cursor_x += pill_w + 8;
                    }
                }

                if !label.is_empty() && content_right - cursor_x >= 12 {
                    draw_pip_text(
                        mem_dc,
                        &label,
                        [cursor_x, footer[1], content_right, footer[3]],
                        COLOR_TEXT_PRIMARY,
                        DT_LEFT | DT_END_ELLIPSIS,
                    );
                }
            }
        }

        draw_pip_button(
            mem_dc,
            &pixels,
            layout.btn_unpark,
            "Unpark",
            hovered == Some(BTN_UNPARK),
            false,
        );
        draw_pip_button(
            mem_dc,
            &pixels,
            layout.btn_focus,
            "Focus",
            hovered == Some(BTN_FOCUS),
            false,
        );
        draw_pip_button(
            mem_dc,
            &pixels,
            layout.btn_close,
            "Close",
            hovered == Some(BTN_CLOSE),
            true,
        );

        let _ = BitBlt(hdc, 0, 0, width, height, mem_dc, 0, 0, SRCCOPY);
        if let Some(old_font) = old_font {
            SelectObject(mem_dc, old_font);
        }
        SelectObject(mem_dc, old_bitmap);
        let _ = DeleteObject(HGDIOBJ(bitmap.0));
        let _ = DeleteDC(mem_dc);
    }

    unsafe extern "system" fn pip_wnd_proc(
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
                    paint_pip_window(hwnd, hdc);
                }
                let _ = EndPaint(hwnd, &paint);
                LRESULT(0)
            }
            WM_SIZE => {
                let thumbnail =
                    PIP_CTX.with(|cell| cell.borrow().as_ref().map(|ctx| ctx.thumbnail));
                if let Some(thumbnail) = thumbnail {
                    let _ = update_thumbnail_destination(hwnd, thumbnail);
                }
                let _ = InvalidateRect(hwnd, None, false);
                LRESULT(0)
            }
            WM_MOUSEMOVE => {
                let (x, y) = lparam_client_point(lparam);
                let mut hover_changed = false;
                let mut needs_tracking = false;
                PIP_CTX.with(|cell| {
                    let mut borrowed = cell.borrow_mut();
                    if let Some(context) = borrowed.as_mut() {
                        let layout = pip_layout_for_window(hwnd, context.thumbnail);
                        let hovered = hit_test_pip_button(&layout, x, y);
                        if context.hovered_btn != hovered {
                            context.hovered_btn = hovered;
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
                let hover_cleared = PIP_CTX.with(|cell| {
                    let mut borrowed = cell.borrow_mut();
                    match borrowed.as_mut() {
                        Some(context) => {
                            context.tracking_mouse = false;
                            context.hovered_btn.take().is_some()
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
                let hit = PIP_CTX.with(|cell| {
                    let borrowed = cell.borrow();
                    let context = borrowed.as_ref()?;
                    let layout = pip_layout_for_window(hwnd, context.thumbnail);
                    let button = hit_test_pip_button(&layout, x, y)?;
                    Some((button, context.source_hwnd))
                });
                if let Some((button, source_hwnd)) = hit {
                    match button {
                        BTN_UNPARK => {
                            let _ = crate::workspace::unpark_window(source_hwnd);
                            update_pip_badge(hwnd, "PiP \u{00b7} Visible");
                        }
                        BTN_FOCUS => {
                            let _ = crate::workspace::unpark_window(source_hwnd);
                            update_pip_badge(hwnd, "PiP \u{00b7} Visible");
                            let source = hwnd_from_isize(source_hwnd);
                            if IsWindow(source).as_bool() {
                                if IsIconic(source).as_bool() {
                                    let _ = ShowWindow(source, SW_RESTORE);
                                }
                                let _ = SetForegroundWindow(source);
                            }
                        }
                        BTN_CLOSE => {
                            let _ = DestroyWindow(hwnd);
                        }
                        _ => {}
                    }
                }
                LRESULT(0)
            }
            WM_PIP_RETARGET => {
                let request_ptr = lparam.0 as *mut RetargetRequest;
                if request_ptr.is_null() {
                    return LRESULT(1);
                }
                let request = &mut *request_ptr;
                let result = PIP_CTX.with(|cell| -> Result<(), String> {
                    let mut borrowed = cell.borrow_mut();
                    let context = borrowed
                        .as_mut()
                        .ok_or_else(|| "PiP window context is not initialized".to_string())?;
                    let source = hwnd_from_isize(request.source_hwnd);
                    if !IsWindow(source).as_bool() {
                        return Err(format!(
                            "source window handle {:#x} is not a valid window",
                            request.source_hwnd
                        ));
                    }
                    if context.source_hwnd == request.source_hwnd {
                        update_thumbnail_destination(hwnd, context.thumbnail)
                            .map_err(|err| format!("failed to update PiP thumbnail: {err}"))?;
                        request.thumbnail = context.thumbnail;
                        return Ok(());
                    }
                    let thumbnail = DwmRegisterThumbnail(hwnd, source)
                        .map_err(|err| format!("DwmRegisterThumbnail failed: {err}"))?;
                    if let Err(err) = update_thumbnail_destination(hwnd, thumbnail) {
                        let _ = DwmUnregisterThumbnail(thumbnail);
                        return Err(format!("failed to update PiP thumbnail: {err}"));
                    }
                    let previous_thumbnail = context.thumbnail;
                    context.thumbnail = thumbnail;
                    context.source_hwnd = request.source_hwnd;
                    let _ = DwmUnregisterThumbnail(previous_thumbnail);
                    request.thumbnail = context.thumbnail;
                    Ok(())
                });
                match result {
                    Ok(()) => {
                        request.ok = true;
                        request.error = None;
                        LRESULT(0)
                    }
                    Err(err) => {
                        request.ok = false;
                        request.error = Some(err);
                        LRESULT(1)
                    }
                }
            }
            WM_PIP_UPDATE => {
                let request_ptr = lparam.0 as *const ContentUpdateRequest;
                if request_ptr.is_null() {
                    return LRESULT(1);
                }
                let request = &*request_ptr;
                let changed = PIP_CTX.with(|cell| {
                    let mut borrowed = cell.borrow_mut();
                    match borrowed.as_mut() {
                        Some(context) => {
                            let mut changed = false;
                            if let Some(badge) = &request.badge {
                                if context.badge != *badge {
                                    context.badge = badge.clone();
                                    changed = true;
                                }
                            }
                            if let Some(label) = &request.label {
                                if context.label != *label {
                                    context.label = label.clone();
                                    changed = true;
                                }
                            }
                            changed
                        }
                        None => false,
                    }
                });
                if changed {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = DestroyWindow(hwnd);
                LRESULT(0)
            }
            WM_DESTROY => {
                let context = PIP_CTX.with(|cell| cell.borrow_mut().take());
                if let Some(context) = context {
                    let _ = DwmUnregisterThumbnail(context.thumbnail);
                    if !context.font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(context.font.0));
                    }
                    let _ = crate::workspace::unpark_window(context.source_hwnd);
                }
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn set_pip_title(hwnd: HWND, title: &str) -> Result<()> {
        let title_wide = wide_null(title);
        unsafe {
            SetWindowTextW(hwnd, PCWSTR(title_wide.as_ptr()))?;
        }
        Ok(())
    }

    fn read_window_title_text(hwnd: isize) -> Option<String> {
        if hwnd == 0 {
            return None;
        }
        let target = hwnd_from_isize(hwnd);
        unsafe {
            if !IsWindow(target).as_bool() {
                return None;
            }
            let len = GetWindowTextLengthW(target);
            let mut buffer = vec![0u16; len.max(0) as usize + 1];
            let copied = GetWindowTextW(target, &mut buffer);
            if copied <= 0 {
                return None;
            }
            let title = String::from_utf16_lossy(&buffer[..copied as usize]);
            let trimmed = title.trim();
            if trimmed.is_empty() || trimmed.chars().all(|c| c.is_ascii_digit()) {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }

    fn place_pip_window(hwnd: HWND, width: i32, height: i32) {
        let (x, y, w, h) = compute_pip_rect(width, height);
        unsafe {
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
        }
    }

    fn create_pip_window(
        source_hwnd: isize,
        title: &str,
        badge: &str,
        width: i32,
        height: i32,
    ) -> Result<(HWND, isize)> {
        let source = hwnd_from_isize(source_hwnd);
        unsafe {
            if !IsWindow(source).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
            let hinstance: HINSTANCE = GetModuleHandleW(None)?.into();
            let cursor = LoadCursorW(None, IDC_ARROW)?;
            let window_class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(pip_wnd_proc),
                hInstance: hinstance,
                hCursor: cursor,
                hbrBackground: HBRUSH::default(),
                lpszClassName: w!("FreefallPiPClass"),
                ..Default::default()
            };
            let atom = RegisterClassExW(&window_class);
            if atom == 0 {
                let err = GetLastError();
                if err != ERROR_CLASS_ALREADY_EXISTS {
                    bail!("RegisterClassExW failed: {err:?}");
                }
            }

            let (x, y, w, h) = compute_pip_rect(width, height);
            let title_wide = wide_null(title);
            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("FreefallPiPClass"),
                PCWSTR(title_wide.as_ptr()),
                WS_OVERLAPPEDWINDOW,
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

            let font = create_pip_font();
            let thumbnail = match DwmRegisterThumbnail(hwnd, source) {
                Ok(thumbnail) => thumbnail,
                Err(err) => {
                    if !font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(font.0));
                    }
                    let _ = DestroyWindow(hwnd);
                    return Err(anyhow!("DwmRegisterThumbnail failed: {err}"));
                }
            };
            PIP_CTX.with(|cell| {
                *cell.borrow_mut() = Some(PipWindowContext {
                    thumbnail,
                    source_hwnd,
                    badge: badge.to_string(),
                    label: footer_label(title),
                    hovered_btn: None,
                    tracking_mouse: false,
                    font,
                });
            });
            if let Err(err) = update_thumbnail_destination(hwnd, thumbnail) {
                let context = PIP_CTX.with(|cell| cell.borrow_mut().take());
                if let Some(context) = context {
                    if !context.font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(context.font.0));
                    }
                }
                let _ = DwmUnregisterThumbnail(thumbnail);
                let _ = DestroyWindow(hwnd);
                return Err(err);
            }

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
            Ok((hwnd, thumbnail))
        }
    }

    fn pip_thread_main(
        source_hwnd: isize,
        title: String,
        badge: String,
        width: i32,
        height: i32,
        init_tx: SyncSender<Result<(isize, isize)>>,
    ) {
        match create_pip_window(source_hwnd, &title, &badge, width, height) {
            Ok((hwnd, thumbnail)) => {
                if init_tx.send(Ok((hwnd.0 as isize, thumbnail))).is_err() {
                    unsafe {
                        let _ = DestroyWindow(hwnd);
                    }
                    return;
                }
                unsafe {
                    let mut message = MSG::default();
                    while GetMessageW(&mut message, None, 0, 0).as_bool() {
                        let _ = TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                }
                let leftover = PIP_CTX.with(|cell| cell.borrow_mut().take());
                if let Some(context) = leftover {
                    let _ = unsafe { DwmUnregisterThumbnail(context.thumbnail) };
                    if !context.font.0.is_null() {
                        let _ = unsafe { DeleteObject(HGDIOBJ(context.font.0)) };
                    }
                    let _ = crate::workspace::unpark_window(context.source_hwnd);
                }
                let mut runtime = lock_runtime();
                runtime.open = false;
                runtime.window_hwnd = None;
                runtime.source_hwnd = None;
                runtime.thumbnail = None;
            }
            Err(err) => {
                let _ = init_tx.send(Err(err));
            }
        }
    }

    pub fn open_pip(source_hwnd: isize, title: &str, width: i32, height: i32) -> Result<()> {
        open_pip_with_badge(source_hwnd, title, "PiP", width, height)
    }

    pub fn open_pip_with_badge(
        source_hwnd: isize,
        title: &str,
        badge: &str,
        width: i32,
        height: i32,
    ) -> Result<()> {
        if source_hwnd == 0 {
            bail!("invalid PiP source window handle");
        }
        let source = hwnd_from_isize(source_hwnd);
        unsafe {
            if !IsWindow(source).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
        }

        let _api = api_lock();
        let title = normalized_title(title);
        let badge = normalized_badge(badge);

        let existing = {
            let runtime = lock_runtime();
            match (runtime.open, runtime.window_hwnd) {
                (true, Some(hwnd)) if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } => {
                    Some((hwnd, runtime.source_hwnd))
                }
                _ => None,
            }
        };
        if let Some((hwnd, current_source)) = existing {
            if current_source != Some(source_hwnd) {
                retarget_pip_impl(source_hwnd)?;
            }
            let target = hwnd_from_isize(hwnd);
            let _ = set_pip_title(target, &title);
            send_content_update(target, Some(&badge), Some(&footer_label(&title)));
            place_pip_window(target, width, height);
            return Ok(());
        }

        let stale_thread = {
            let mut runtime = lock_runtime();
            runtime.open = false;
            runtime.window_hwnd = None;
            runtime.source_hwnd = None;
            runtime.thumbnail = None;
            runtime.thread.take()
        };
        if let Some(handle) = stale_thread {
            let _ = handle.join();
        }

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(isize, isize)>>(1);
        let thread_title = title.clone();
        let thread_badge = badge.clone();
        let handle = thread::Builder::new()
            .name("freefall-pip-window".to_string())
            .spawn(move || {
                pip_thread_main(
                    source_hwnd,
                    thread_title,
                    thread_badge,
                    width,
                    height,
                    init_tx,
                );
            })
            .context("failed to spawn freefall-pip-window thread")?;

        let init = match init_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(result) => result,
            Err(err) => {
                let _ = handle;
                bail!("timed out waiting for PiP window initialization: {err}");
            }
        };
        match init {
            Ok((hwnd, thumbnail)) => {
                let mut runtime = lock_runtime();
                runtime.open = true;
                runtime.source_hwnd = Some(source_hwnd);
                runtime.window_hwnd = Some(hwnd);
                runtime.thumbnail = Some(thumbnail);
                runtime.thread = Some(handle);
                Ok(())
            }
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    fn retarget_pip_impl(source_hwnd: isize) -> Result<()> {
        if source_hwnd == 0 {
            bail!("invalid PiP source window handle");
        }
        let hwnd = {
            let runtime = lock_runtime();
            if !runtime.open {
                bail!("PiP window is not open");
            }
            runtime
                .window_hwnd
                .ok_or_else(|| anyhow!("PiP window handle is not available"))?
        };
        let target = hwnd_from_isize(hwnd);
        unsafe {
            if !IsWindow(target).as_bool() {
                bail!("PiP window is no longer valid");
            }
            if !IsWindow(hwnd_from_isize(source_hwnd)).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
        }

        let mut request = RetargetRequest {
            source_hwnd,
            thumbnail: 0,
            ok: false,
            error: None,
        };
        unsafe {
            let _ = SendMessageW(
                target,
                WM_PIP_RETARGET,
                WPARAM(0),
                LPARAM((&mut request as *mut RetargetRequest) as isize),
            );
        }
        if !request.ok {
            if let Some(err) = request.error {
                bail!("{err}");
            }
            bail!("failed to retarget PiP thumbnail");
        }
        let mut runtime = lock_runtime();
        if runtime.open && runtime.window_hwnd == Some(hwnd) {
            runtime.source_hwnd = Some(source_hwnd);
            if request.thumbnail != 0 {
                runtime.thumbnail = Some(request.thumbnail);
            }
        }
        drop(runtime);
        let title = read_window_title_text(source_hwnd)
            .map(|title| format!("Freefall PiP · {title}"))
            .unwrap_or_else(|| "Freefall PiP".to_string());
        let _ = set_pip_title(target, &title);
        send_content_update(target, None, Some(&footer_label(&title)));
        Ok(())
    }

    pub fn retarget_pip(source_hwnd: isize) -> Result<()> {
        let _api = api_lock();
        retarget_pip_impl(source_hwnd)
    }

    pub fn close_pip() -> Result<()> {
        let _api = api_lock();
        let (window_hwnd, thread_handle) = {
            let mut runtime = lock_runtime();
            let hwnd = runtime.window_hwnd.take();
            let handle = runtime.thread.take();
            runtime.open = false;
            runtime.source_hwnd = None;
            runtime.thumbnail = None;
            (hwnd, handle)
        };
        if let Some(hwnd) = window_hwnd {
            let target = hwnd_from_isize(hwnd);
            unsafe {
                if IsWindow(target).as_bool()
                    && PostMessageW(target, WM_CLOSE, WPARAM(0), LPARAM(0)).is_err()
                {
                    let _ = SendMessageW(target, WM_CLOSE, WPARAM(0), LPARAM(0));
                }
            }
        }
        if let Some(handle) = thread_handle {
            if handle.join().is_err() {
                bail!("freefall-pip-window thread panicked");
            }
        }
        Ok(())
    }

    pub fn is_pip_open() -> bool {
        let runtime = lock_runtime();
        if !runtime.open {
            return false;
        }
        match runtime.window_hwnd {
            Some(hwnd) => unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() },
            None => false,
        }
    }

    pub fn active_source_hwnd() -> Option<isize> {
        let runtime = lock_runtime();
        if !runtime.open {
            return None;
        }
        let hwnd = runtime.window_hwnd?;
        if !unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } {
            return None;
        }
        runtime.source_hwnd
    }

    pub fn active_pip_hwnd() -> Option<isize> {
        let runtime = lock_runtime();
        if !runtime.open {
            return None;
        }
        let hwnd = runtime.window_hwnd?;
        if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } {
            Some(hwnd)
        } else {
            None
        }
    }

    pub fn query_source_size() -> Option<(i32, i32)> {
        let thumbnail = {
            let runtime = lock_runtime();
            if !runtime.open {
                return None;
            }
            runtime.thumbnail?
        };
        unsafe {
            DwmQueryThumbnailSourceSize(thumbnail)
                .ok()
                .map(|size| (size.cx, size.cy))
                .filter(|(width, height)| *width > 0 && *height > 0)
        }
    }

    pub fn dwm_pip_supported() -> bool {
        unsafe {
            DwmIsCompositionEnabled()
                .map(|enabled| enabled.as_bool())
                .unwrap_or(false)
        }
    }
}

#[cfg(windows)]
pub use win_impl::{
    active_pip_hwnd, active_source_hwnd, close_pip, dwm_pip_supported, is_pip_open, open_pip,
    open_pip_with_badge, query_source_size, retarget_pip,
};

#[cfg(not(windows))]
pub use stub_impl::{
    active_pip_hwnd, active_source_hwnd, close_pip, dwm_pip_supported, is_pip_open, open_pip,
    open_pip_with_badge, query_source_size, retarget_pip,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_fit_letterboxes_landscape_source_in_square_client() {
        assert_eq!(
            compute_aspect_fit_rect(100, 100, 200, 100),
            (0, 25, 100, 75)
        );
    }

    #[test]
    fn aspect_fit_pillarboxes_portrait_source_in_landscape_client() {
        assert_eq!(
            compute_aspect_fit_rect(200, 100, 50, 100),
            (75, 0, 125, 100)
        );
    }

    #[test]
    fn aspect_fit_exact_match_uses_full_client() {
        assert_eq!(
            compute_aspect_fit_rect(1920, 1080, 1920, 1080),
            (0, 0, 1920, 1080)
        );
        assert_eq!(
            compute_aspect_fit_rect(480, 270, 1920, 1080),
            (0, 0, 480, 270)
        );
    }

    #[test]
    fn aspect_fit_falls_back_to_full_client_for_invalid_source_size() {
        assert_eq!(
            compute_aspect_fit_rect(640, 480, 0, 0),
            (0, 0, 640, 480)
        );
        assert_eq!(
            compute_aspect_fit_rect(640, 480, 1280, 0),
            (0, 0, 640, 480)
        );
        assert_eq!(
            compute_aspect_fit_rect(640, 480, -1, 720),
            (0, 0, 640, 480)
        );
    }

    #[test]
    fn aspect_fit_keeps_odd_centers_within_client_bounds() {
        let (left, top, right, bottom) = compute_aspect_fit_rect(301, 200, 1000, 500);
        assert!(left >= 0 && top >= 0);
        assert!(right <= 301 && bottom <= 200);
        assert!(right - left > 0 && bottom - top > 0);
        assert!((left - (301 - right)).abs() <= 1);
        assert!((top - (200 - bottom)).abs() <= 1);
    }

    #[test]
    fn pip_origin_uses_bottom_right_with_margin_on_primary_monitor() {
        assert_eq!(
            compute_pip_window_origin([0, 0, 1920, 1040], 640, 400, PIP_WINDOW_MARGIN),
            (1256, 616)
        );
    }

    #[test]
    fn pip_origin_supports_negative_origin_secondary_monitor() {
        assert_eq!(
            compute_pip_window_origin([-2560, -949, 2560, 1392], 640, 400, PIP_WINDOW_MARGIN),
            (-664, 19)
        );
    }

    #[test]
    fn pip_origin_clamps_to_work_area_origin_for_tiny_work_areas() {
        assert_eq!(
            compute_pip_window_origin([100, 200, 300, 150], 640, 400, PIP_WINDOW_MARGIN),
            (100, 200)
        );
        assert_eq!(
            compute_pip_window_origin([-800, -600, 200, 100], 640, 400, PIP_WINDOW_MARGIN),
            (-800, -600)
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_pip_queries_return_none() {
        assert_eq!(active_pip_hwnd(), None);
        assert_eq!(query_source_size(), None);
    }

    #[test]
    fn pip_layout_reserves_footer_and_fits_thumbnail_above_it() {
        let layout = compute_pip_layout(480, 270, 1920, 1080);
        assert_eq!(layout.footer_rect, [0, 270 - FOOTER_HEIGHT, 480, 270]);
        let thumb = layout.thumb_rect;
        assert!(thumb[0] >= THUMB_PAD);
        assert!(thumb[1] >= THUMB_PAD);
        assert!(thumb[2] <= 480 - THUMB_PAD);
        assert!(thumb[3] <= 270 - FOOTER_HEIGHT - THUMB_PAD);
        assert!(thumb[3] <= layout.footer_rect[1]);
        assert!(thumb[2] > thumb[0] && thumb[3] > thumb[1]);
    }

    #[test]
    fn pip_layout_preserves_source_aspect_ratio() {
        for (client_w, client_h, src_w, src_h) in [
            (480, 270, 1920, 1080),
            (480, 400, 1080, 1920),
            (640, 400, 1280, 720),
        ] {
            let layout = compute_pip_layout(client_w, client_h, src_w, src_h);
            let thumb_w = i64::from(layout.thumb_rect[2] - layout.thumb_rect[0]);
            let thumb_h = i64::from(layout.thumb_rect[3] - layout.thumb_rect[1]);
            assert!(thumb_w > 0 && thumb_h > 0);
            let diff = (thumb_w * i64::from(src_h) - thumb_h * i64::from(src_w)).abs();
            assert!(
                diff <= i64::from(src_w.max(src_h)),
                "aspect ratio drift {diff} for {client_w}x{client_h} source {src_w}x{src_h}"
            );
        }
    }

    #[test]
    fn pip_layout_keeps_buttons_inside_footer() {
        let layout = compute_pip_layout(480, 270, 1920, 1080);
        let footer = layout.footer_rect;
        for button in [layout.btn_unpark, layout.btn_focus, layout.btn_close] {
            assert!(button[0] >= footer[0]);
            assert!(button[2] <= footer[2]);
            assert!(button[1] >= footer[1]);
            assert!(button[3] <= footer[3]);
            assert!(button[2] > button[0]);
            assert!(button[3] > button[1]);
        }
        assert!(layout.btn_unpark[2] <= layout.btn_focus[0]);
        assert!(layout.btn_focus[2] <= layout.btn_close[0]);
        assert_eq!(layout.btn_close[2], 480 - 8);
        assert_eq!(
            layout.btn_close[1] - footer[1],
            footer[3] - layout.btn_close[3]
        );
    }

    #[test]
    fn pip_layout_handles_tiny_and_zero_client_sizes() {
        for (client_w, client_h) in [(0, 0), (1, 1), (12, 20), (80, 40), (160, 90), (480, 30)] {
            let layout = compute_pip_layout(client_w, client_h, 1280, 720);
            for rect in [
                layout.thumb_rect,
                layout.footer_rect,
                layout.btn_unpark,
                layout.btn_focus,
                layout.btn_close,
            ] {
                assert!(
                    rect[0] <= rect[2],
                    "inverted x in {client_w}x{client_h}: {rect:?}"
                );
                assert!(
                    rect[1] <= rect[3],
                    "inverted y in {client_w}x{client_h}: {rect:?}"
                );
                assert!(rect[0] >= 0 && rect[1] >= 0);
                assert!(rect[2] <= client_w && rect[3] <= client_h);
            }
            assert!(layout.thumb_rect[3] <= layout.footer_rect[1]);
            for button in [layout.btn_unpark, layout.btn_focus, layout.btn_close] {
                assert!(button[0] >= layout.footer_rect[0]);
                assert!(button[2] <= layout.footer_rect[2]);
                assert!(button[1] >= layout.footer_rect[1]);
                assert!(button[3] <= layout.footer_rect[3]);
            }
        }
    }
}
