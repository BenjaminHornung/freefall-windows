//! Freefall Windows 11 dark Fluent design system.
//!
//! Pure palette tokens, buddy visual state mapping and popover geometry live
//! here so they can be tested on every platform. Windows-only Win32/DWM/GDI
//! integration is isolated behind `#[cfg(windows)]`.

/// Win32 colors, layout geometry and drawing helpers.
pub mod colors {
    /// Converts RGB components into a Win32 `COLORREF` (`0x00BBGGRR`).
    pub const fn rgb(r: u8, g: u8, b: u8) -> u32 {
        ((b as u32) << 16) | ((g as u32) << 8) | (r as u32)
    }

    /// Converts a Win32 `COLORREF` into `(r, g, b)` components.
    pub const fn rgb_tuple(colorref: u32) -> (u8, u8, u8) {
        (
            (colorref & 0xFF) as u8,
            ((colorref >> 8) & 0xFF) as u8,
            ((colorref >> 16) & 0xFF) as u8,
        )
    }

    pub const CANOPY_ORANGE: u32 = rgb(0xFF, 0x62, 0x33);
    pub const CANOPY_BORDER: u32 = rgb(0xFF, 0x72, 0x46);
    pub const CANOPY_DEEP: u32 = rgb(0xE3, 0x4A, 0x1C);
    pub const SKY: u32 = rgb(0x5E, 0x9B, 0xFF);
    pub const HOLD: u32 = rgb(0xF2, 0xA6, 0x00);
    pub const CUTAWAY: u32 = rgb(0xE3, 0x36, 0x5A);
    pub const LANDED: u32 = rgb(0x38, 0xC9, 0x8B);
    pub const SURFACE: u32 = rgb(0x1D, 0x1F, 0x26);
    pub const SUNKEN: u32 = rgb(0x15, 0x17, 0x1C);
    pub const ELEVATED: u32 = rgb(0x26, 0x2A, 0x34);
    pub const ELEVATED_HOVER: u32 = rgb(0x30, 0x35, 0x42);
    pub const BORDER: u32 = rgb(0x34, 0x3A, 0x47);
    pub const INK: u32 = rgb(0xF3, 0xF4, 0xF7);
    pub const MUTED_INK: u32 = rgb(0x9A, 0xA1, 0xB2);
}

/// Visual state of the Freefall buddy, mapped from brain activity labels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BuddyVisualState {
    #[default]
    Idle,
    Listening,
    Thinking,
    Acting,
    Hold,
    Error,
    Landed,
}

impl BuddyVisualState {
    /// Maps protocol labels (for example `"Working"`, `"Waiting for you"`,
    /// `"Done"`) to a visual state. Unknown labels fall back to [`Self::Idle`].
    pub fn from_label(label: &str) -> Self {
        let normalized = label.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "listening" => Self::Listening,
            "thinking" => Self::Thinking,
            "working" | "acting" | "executing" => Self::Acting,
            "waiting for you" | "waiting" | "paused" | "hold" | "hold on" => Self::Hold,
            "error" | "failed" | "failure" => Self::Error,
            "done" | "landed" | "complete" | "completed" => Self::Landed,
            _ => Self::Idle,
        }
    }

    /// Accent color used for the status dot, mirroring upstream `BuddyState.dot`.
    pub fn accent_colorref(self) -> u32 {
        match self {
            Self::Hold => colors::HOLD,
            Self::Error => colors::CUTAWAY,
            Self::Landed => colors::LANDED,
            Self::Idle | Self::Listening | Self::Thinking | Self::Acting => colors::CANOPY_ORANGE,
        }
    }

    /// Human-readable state word, matching upstream `BuddyState.word`.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Acting => "Working",
            Self::Hold => "Waiting for you",
            Self::Error => "Error",
            Self::Landed => "Done",
        }
    }
}

/// Base client size of the macOS-popover-inspired Windows panel.
pub const POPOVER_WIDTH: i32 = 440;
pub const POPOVER_HEIGHT: i32 = 680;

/// Non-overlapping rectangles for the popover, each stored as `[x, y, w, h]`.
///
/// `header`, `mode_track` and `workspace_card` are containers: their child
/// controls are guaranteed to be contained within them and not to overlap one
/// another. All sibling controls and bands are disjoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PopoverLayout {
    /// Full panel bounds.
    pub panel: [i32; 4],
    /// Header band containing the title, status and connection controls.
    pub header: [i32; 4],
    pub status_dot: [i32; 4],
    pub connect_button: [i32; 4],
    pub creds_button: [i32; 4],
    pub ask_input: [i32; 4],
    pub send_button: [i32; 4],
    pub stop_button: [i32; 4],
    /// Segmented mode track; the three selectable pills live inside it.
    pub mode_track: [i32; 4],
    pub mode_pills: [[i32; 4]; 3],
    pub checkboxes_row: [i32; 4],
    /// Workspace / PiP card; its controls live inside this rect.
    pub workspace_card: [i32; 4],
    pub target_combo: [i32; 4],
    pub refresh_button: [i32; 4],
    pub status_badge: [i32; 4],
    pub open_pip_button: [i32; 4],
    pub unpark_button: [i32; 4],
    pub close_pip_button: [i32; 4],
    pub offscreen_toggle: [i32; 4],
    pub provider_row: [i32; 4],
    pub activity_log_card: [i32; 4],
}

/// Computes the popover geometry for a client area of `width` x `height`.
///
/// At the 440 x 680 design size the rects are pixel-exact. Smaller viewports
/// scale every edge monotonically so the layout stays contained and
/// non-overlapping; larger viewports keep the design geometry anchored at the
/// top-left.
pub fn compute_popover_layout(width: i32, height: i32) -> PopoverLayout {
    let viewport_w = width.max(0);
    let viewport_h = height.max(0);
    let map = |rect: [i32; 4]| map_rect(rect, viewport_w, viewport_h);

    // Design-space layout on a 440 x 680 grid.
    let header = [14, 12, 412, 28];
    let status_dot = [260, 22, 8, 8];
    let connect_button = [278, 14, 82, 24];
    let creds_button = [368, 14, 58, 24];
    let ask_input = [14, 50, 284, 38];
    let send_button = [306, 50, 58, 38];
    let stop_button = [372, 50, 54, 38];
    let mode_track = [14, 98, 412, 34];
    let mode_pills = [[17, 101, 133, 28], [154, 101, 132, 28], [290, 101, 133, 28]];
    let checkboxes_row = [14, 142, 412, 24];
    let workspace_card = [14, 176, 412, 160];
    let target_combo = [26, 220, 388, 30];
    let refresh_button = [386, 188, 28, 24];
    let status_badge = [306, 188, 72, 24];
    let open_pip_button = [26, 258, 132, 32];
    let unpark_button = [168, 258, 112, 32];
    let close_pip_button = [290, 258, 124, 32];
    let offscreen_toggle = [320, 300, 94, 24];
    let provider_row = [14, 348, 412, 30];
    let activity_log_card = [14, 390, 412, 276];

    PopoverLayout {
        panel: [0, 0, viewport_w, viewport_h],
        header: map(header),
        status_dot: map(status_dot),
        connect_button: map(connect_button),
        creds_button: map(creds_button),
        ask_input: map(ask_input),
        send_button: map(send_button),
        stop_button: map(stop_button),
        mode_track: map(mode_track),
        mode_pills: [map(mode_pills[0]), map(mode_pills[1]), map(mode_pills[2])],
        checkboxes_row: map(checkboxes_row),
        workspace_card: map(workspace_card),
        target_combo: map(target_combo),
        refresh_button: map(refresh_button),
        status_badge: map(status_badge),
        open_pip_button: map(open_pip_button),
        unpark_button: map(unpark_button),
        close_pip_button: map(close_pip_button),
        offscreen_toggle: map(offscreen_toggle),
        provider_row: map(provider_row),
        activity_log_card: map(activity_log_card),
    }
}

fn map_rect(rect: [i32; 4], viewport_w: i32, viewport_h: i32) -> [i32; 4] {
    let [x, y, w, h] = rect;
    let left = map_edge(x, viewport_w, POPOVER_WIDTH);
    let right = map_edge(x.saturating_add(w), viewport_w, POPOVER_WIDTH);
    let top = map_edge(y, viewport_h, POPOVER_HEIGHT);
    let bottom = map_edge(y.saturating_add(h), viewport_h, POPOVER_HEIGHT);
    [left, top, (right - left).max(0), (bottom - top).max(0)]
}

fn map_edge(edge: i32, viewport: i32, base: i32) -> i32 {
    if viewport <= 0 {
        return 0;
    }
    if viewport >= base {
        edge.clamp(0, viewport)
    } else {
        ((edge as i64 * viewport as i64) / base as i64) as i32
    }
}

#[cfg(windows)]
mod windows_theme {
    use std::ffi::c_void;
    use std::mem::{size_of, transmute};
    use std::sync::OnceLock;

    use windows::core::{w, PCSTR, PCWSTR};
    use windows::Win32::Foundation::{COLORREF, HWND, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        CreateFontW, CreatePen, CreateSolidBrush, DeleteObject, DrawTextW, Ellipse, GetStockObject,
        Polygon, RoundRect, SelectObject, SetBkMode, SetTextColor, CLEARTYPE_QUALITY,
        CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DT_CENTER, DT_END_ELLIPSIS,
        DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, FF_DONTCARE, FW_MEDIUM, FW_NORMAL, FW_SEMIBOLD,
        HBRUSH, HDC, HFONT, HGDIOBJ, HPEN, NULL_PEN, OUT_DEFAULT_PRECIS, PS_SOLID, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    use super::colors;

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_CAPTION_COLOR: u32 = 35;
    const DWMWA_TEXT_COLOR: u32 = 36;
    const DWMWCP_ROUND: u32 = 2;

    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

    type DwmSetWindowAttributeFn = unsafe extern "system" fn(HWND, u32, *const c_void, u32) -> i32;
    type SetWindowDisplayAffinityFn = unsafe extern "system" fn(HWND, u32) -> i32;

    fn load_proc(dll: &str, proc_name: &[u8]) -> Option<usize> {
        let wide: Vec<u16> = dll.encode_utf16().chain(std::iter::once(0)).collect();
        // System DLLs stay loaded for the process lifetime, so the resolved
        // function pointer remains valid and the module is never unloaded.
        let module = unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }.ok()?;
        let proc = unsafe { GetProcAddress(module, PCSTR(proc_name.as_ptr())) }?;
        Some(proc as usize)
    }

    fn dwm_set_window_attribute_fn() -> Option<DwmSetWindowAttributeFn> {
        static PROC: OnceLock<Option<usize>> = OnceLock::new();
        let address = *PROC.get_or_init(|| load_proc("dwmapi.dll", b"DwmSetWindowAttribute\0"));
        address.map(|addr| unsafe { transmute::<usize, DwmSetWindowAttributeFn>(addr) })
    }

    fn set_window_display_affinity_fn() -> Option<SetWindowDisplayAffinityFn> {
        static PROC: OnceLock<Option<usize>> = OnceLock::new();
        let address = *PROC.get_or_init(|| load_proc("user32.dll", b"SetWindowDisplayAffinity\0"));
        address.map(|addr| unsafe { transmute::<usize, SetWindowDisplayAffinityFn>(addr) })
    }

    /// Applies Windows 11 dark chrome and rounded corners to a window.
    ///
    /// Sets the DWM attributes for immersive dark mode (20), rounded corners
    /// (33), border color (34), caption color (35) and text color (36).
    pub fn apply_win11_dark_chrome(hwnd: HWND, border_colorref: u32) {
        if hwnd.0.is_null() {
            return;
        }
        let Some(set_attribute) = dwm_set_window_attribute_fn() else {
            return;
        };
        let dark_mode: i32 = 1;
        let corner_preference: u32 = DWMWCP_ROUND;
        let caption_color = colors::SURFACE;
        let text_color = colors::INK;
        unsafe {
            let _ = set_attribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark_mode as *const i32).cast(),
                size_of::<i32>() as u32,
            );
            let _ = set_attribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&corner_preference as *const u32).cast(),
                size_of::<u32>() as u32,
            );
            let _ = set_attribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                (&border_colorref as *const u32).cast(),
                size_of::<u32>() as u32,
            );
            let _ = set_attribute(
                hwnd,
                DWMWA_CAPTION_COLOR,
                (&caption_color as *const u32).cast(),
                size_of::<u32>() as u32,
            );
            let _ = set_attribute(
                hwnd,
                DWMWA_TEXT_COLOR,
                (&text_color as *const u32).cast(),
                size_of::<u32>() as u32,
            );
        }
    }

    /// Excludes a window from screen capture while keeping it visible on the
    /// local display (`WDA_EXCLUDEFROMCAPTURE`). Returns `false` when the
    /// platform does not support the call or the window rejects it.
    pub fn set_exclude_from_capture(hwnd: HWND) -> bool {
        if hwnd.0.is_null() {
            return false;
        }
        let Some(set_affinity) = set_window_display_affinity_fn() else {
            return false;
        };
        unsafe { set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE) != 0 }
    }

    fn create_theme_brush(colorref: u32) -> HBRUSH {
        unsafe { CreateSolidBrush(COLORREF(colorref)) }
    }

    fn create_segoe_font(height: i32, weight: i32) -> HFONT {
        unsafe {
            CreateFontW(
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
            )
        }
    }

    /// Drop-safe RAII holder for reusable GDI brushes and Segoe UI fonts.
    pub struct ThemeGdiResources {
        pub brush_surface: HBRUSH,
        pub brush_sunken: HBRUSH,
        pub brush_elevated: HBRUSH,
        pub brush_elevated_hover: HBRUSH,
        pub brush_border: HBRUSH,
        pub brush_canopy_orange: HBRUSH,
        pub brush_canopy_border: HBRUSH,
        pub brush_canopy_deep: HBRUSH,
        pub brush_sky: HBRUSH,
        pub brush_hold: HBRUSH,
        pub brush_cutaway: HBRUSH,
        pub brush_landed: HBRUSH,
        pub brush_ink: HBRUSH,
        pub brush_muted_ink: HBRUSH,
        pub font_display: HFONT,
        pub font_title: HFONT,
        pub font_headline: HFONT,
        pub font_body: HFONT,
        pub font_label: HFONT,
        pub font_caption: HFONT,
        pub font_mono: HFONT,
    }

    impl ThemeGdiResources {
        /// Creates all brushes and Segoe UI fonts used by the panel.
        pub fn new() -> Self {
            Self {
                brush_surface: create_theme_brush(colors::SURFACE),
                brush_sunken: create_theme_brush(colors::SUNKEN),
                brush_elevated: create_theme_brush(colors::ELEVATED),
                brush_elevated_hover: create_theme_brush(colors::ELEVATED_HOVER),
                brush_border: create_theme_brush(colors::BORDER),
                brush_canopy_orange: create_theme_brush(colors::CANOPY_ORANGE),
                brush_canopy_border: create_theme_brush(colors::CANOPY_BORDER),
                brush_canopy_deep: create_theme_brush(colors::CANOPY_DEEP),
                brush_sky: create_theme_brush(colors::SKY),
                brush_hold: create_theme_brush(colors::HOLD),
                brush_cutaway: create_theme_brush(colors::CUTAWAY),
                brush_landed: create_theme_brush(colors::LANDED),
                brush_ink: create_theme_brush(colors::INK),
                brush_muted_ink: create_theme_brush(colors::MUTED_INK),
                font_display: create_segoe_font(-26, FW_SEMIBOLD.0 as i32),
                font_title: create_segoe_font(-15, FW_SEMIBOLD.0 as i32),
                font_headline: create_segoe_font(-13, FW_SEMIBOLD.0 as i32),
                font_body: create_segoe_font(-13, FW_NORMAL.0 as i32),
                font_label: create_segoe_font(-12, FW_SEMIBOLD.0 as i32),
                font_caption: create_segoe_font(-11, FW_MEDIUM.0 as i32),
                font_mono: create_segoe_font(-11, FW_NORMAL.0 as i32),
            }
        }
    }

    impl Default for ThemeGdiResources {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for ThemeGdiResources {
        fn drop(&mut self) {
            let brushes = [
                self.brush_surface,
                self.brush_sunken,
                self.brush_elevated,
                self.brush_elevated_hover,
                self.brush_border,
                self.brush_canopy_orange,
                self.brush_canopy_border,
                self.brush_canopy_deep,
                self.brush_sky,
                self.brush_hold,
                self.brush_cutaway,
                self.brush_landed,
                self.brush_ink,
                self.brush_muted_ink,
            ];
            let fonts = [
                self.font_display,
                self.font_title,
                self.font_headline,
                self.font_body,
                self.font_label,
                self.font_caption,
                self.font_mono,
            ];
            unsafe {
                for brush in brushes {
                    if !brush.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(brush.0));
                    }
                }
                for font in fonts {
                    if !font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(font.0));
                    }
                }
            }
        }
    }

    fn round_rect_geometry(rect: [i32; 4], radius: i32) -> Option<(i32, i32, i32, i32, i32, i32)> {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return None;
        }
        let radius = radius.max(0).min(w.min(h) / 2);
        let right = x.saturating_add(w);
        let bottom = y.saturating_add(h);
        let diameter = radius.saturating_mul(2);
        Some((x, y, right, bottom, diameter, diameter))
    }

    unsafe fn paint_round_rect(
        hdc: HDC,
        rect: [i32; 4],
        radius: i32,
        fill_colorref: u32,
        border_colorref: Option<u32>,
    ) {
        let Some((left, top, right, bottom, ellipse_w, ellipse_h)) =
            round_rect_geometry(rect, radius)
        else {
            return;
        };
        let brush = CreateSolidBrush(COLORREF(fill_colorref));
        if brush.0.is_null() {
            return;
        }
        let pen = match border_colorref {
            Some(colorref) => CreatePen(PS_SOLID, 1, COLORREF(colorref)),
            None => HPEN::default(),
        };
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = if pen.0.is_null() {
            SelectObject(hdc, GetStockObject(NULL_PEN))
        } else {
            SelectObject(hdc, HGDIOBJ(pen.0))
        };
        let _ = RoundRect(hdc, left, top, right, bottom, ellipse_w, ellipse_h);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        if !pen.0.is_null() {
            let _ = DeleteObject(HGDIOBJ(pen.0));
        }
        let _ = DeleteObject(HGDIOBJ(brush.0));
    }

    /// Fills a rounded rectangle with a solid color. `rect` is `[x, y, w, h]`.
    ///
    /// # Safety
    /// `hdc` must be a valid device context for the lifetime of the call.
    pub unsafe fn fill_round_rect(hdc: HDC, rect: [i32; 4], radius: i32, colorref: u32) {
        paint_round_rect(hdc, rect, radius, colorref, None);
    }

    /// Draws a filled card with a one-pixel rounded border.
    ///
    /// # Safety
    /// `hdc` must be a valid device context for the lifetime of the call.
    pub unsafe fn draw_card(
        hdc: HDC,
        rect: [i32; 4],
        radius: i32,
        fill_colorref: u32,
        border_colorref: u32,
    ) {
        paint_round_rect(hdc, rect, radius, fill_colorref, Some(border_colorref));
    }

    /// Draws a rounded filled button with a centered single-line label.
    ///
    /// Pass a null `HFONT` to keep the DC's currently selected font.
    ///
    /// # Safety
    /// `hdc` must be a valid device context and `font`, when non-null, must be
    /// a valid GDI font handle for the lifetime of the call.
    pub unsafe fn draw_pill_button(
        hdc: HDC,
        rect: [i32; 4],
        radius: i32,
        label: &str,
        font: HFONT,
        fill_colorref: u32,
        border_colorref: u32,
        text_colorref: u32,
    ) {
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        draw_card(hdc, rect, radius, fill_colorref, border_colorref);
        if label.is_empty() {
            return;
        }
        let old_font = if font.0.is_null() {
            None
        } else {
            Some(SelectObject(hdc, HGDIOBJ(font.0)))
        };
        let inset = 6.min(rect[2] / 4);
        let mut wide: Vec<u16> = label.encode_utf16().collect();
        let mut text_rect = RECT {
            left: rect[0] + inset,
            top: rect[1],
            right: rect[0].saturating_add(rect[2]) - inset,
            bottom: rect[1].saturating_add(rect[3]),
        };
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, COLORREF(text_colorref));
        let _ = DrawTextW(
            hdc,
            &mut wide,
            &mut text_rect,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
        );
        if let Some(old_font) = old_font {
            SelectObject(hdc, old_font);
        }
    }

    /// Draws the Freefall Drop brand mark: a circle with a tangent tip at the
    /// top-left, matching upstream `DropShape`.
    ///
    /// # Safety
    /// `hdc` must be a valid device context for the lifetime of the call.
    pub unsafe fn draw_drop_mark_icon(
        hdc: HDC,
        rect: [i32; 4],
        fill_colorref: u32,
        outline_colorref: u32,
    ) {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return;
        }
        let side = w.min(h) as f32;
        let scale = side / 28.0;
        let origin_x = x as f32 + (w as f32 - side) / 2.0;
        let origin_y = y as f32 + (h as f32 - side) / 2.0;
        let point = |px: f32, py: f32| POINT {
            x: (origin_x + px * scale).round() as i32,
            y: (origin_y + py * scale).round() as i32,
        };

        // Tip (3,3), tangent line to (18.43,7.34), then the circle arc around
        // (16,16) radius 9 to (7.34,18.43), matching upstream DropShape.
        const ARC_SEGMENTS: usize = 18;
        let start_angle = (7.34f32 - 16.0).atan2(18.43f32 - 16.0);
        let end_angle = (18.43f32 - 16.0).atan2(7.34f32 - 16.0);
        let mut points = Vec::with_capacity(ARC_SEGMENTS + 2);
        points.push(point(3.0, 3.0));
        for step in 0..=ARC_SEGMENTS {
            let t = step as f32 / ARC_SEGMENTS as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            points.push(point(16.0 + 9.0 * angle.cos(), 16.0 + 9.0 * angle.sin()));
        }

        let brush = CreateSolidBrush(COLORREF(fill_colorref));
        if brush.0.is_null() {
            return;
        }
        let pen = CreatePen(PS_SOLID, 1, COLORREF(outline_colorref));
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = if pen.0.is_null() {
            SelectObject(hdc, GetStockObject(NULL_PEN))
        } else {
            SelectObject(hdc, HGDIOBJ(pen.0))
        };
        let _ = Polygon(hdc, &points);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        if !pen.0.is_null() {
            let _ = DeleteObject(HGDIOBJ(pen.0));
        }
        let _ = DeleteObject(HGDIOBJ(brush.0));
    }

    /// Draws a filled status dot filling `rect` (stored as `[x, y, w, h]`).
    ///
    /// # Safety
    /// `hdc` must be a valid device context for the lifetime of the call.
    pub unsafe fn draw_status_dot(hdc: HDC, rect: [i32; 4], colorref: u32) {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return;
        }
        let brush = CreateSolidBrush(COLORREF(colorref));
        if brush.0.is_null() {
            return;
        }
        let old_brush = SelectObject(hdc, HGDIOBJ(brush.0));
        let old_pen = SelectObject(hdc, GetStockObject(NULL_PEN));
        let _ = Ellipse(hdc, x, y, x.saturating_add(w), y.saturating_add(h));
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        let _ = DeleteObject(HGDIOBJ(brush.0));
    }
}

#[cfg(windows)]
pub use windows_theme::{
    apply_win11_dark_chrome, draw_card, draw_drop_mark_icon, draw_pill_button, draw_status_dot,
    fill_round_rect, set_exclude_from_capture, ThemeGdiResources,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_contains(outer: [i32; 4], inner: [i32; 4]) -> bool {
        inner[0] >= outer[0]
            && inner[1] >= outer[1]
            && inner[0] + inner[2] <= outer[0] + outer[2]
            && inner[1] + inner[3] <= outer[1] + outer[3]
    }

    fn rects_overlap(a: [i32; 4], b: [i32; 4]) -> bool {
        a[2] > 0
            && a[3] > 0
            && b[2] > 0
            && b[3] > 0
            && a[0] < b[0] + b[2]
            && b[0] < a[0] + a[2]
            && a[1] < b[1] + b[3]
            && b[1] < a[1] + a[3]
    }

    fn assert_all_inside_panel(layout: &PopoverLayout, width: i32, height: i32) {
        let panel = [0, 0, width.max(0), height.max(0)];
        assert_eq!(layout.panel, panel);
        let all_rects = [
            layout.header,
            layout.status_dot,
            layout.connect_button,
            layout.creds_button,
            layout.ask_input,
            layout.send_button,
            layout.stop_button,
            layout.mode_track,
            layout.mode_pills[0],
            layout.mode_pills[1],
            layout.mode_pills[2],
            layout.checkboxes_row,
            layout.workspace_card,
            layout.target_combo,
            layout.refresh_button,
            layout.status_badge,
            layout.open_pip_button,
            layout.unpark_button,
            layout.close_pip_button,
            layout.offscreen_toggle,
            layout.provider_row,
            layout.activity_log_card,
        ];
        for rect in all_rects {
            assert!(rect[2] >= 0 && rect[3] >= 0, "negative size: {rect:?}");
            assert!(
                rect_contains(panel, rect),
                "rect {rect:?} escapes panel {panel:?}"
            );
        }
    }

    fn assert_hierarchy_and_non_overlap(layout: &PopoverLayout) {
        // Top-level bands and standalone controls are pairwise disjoint.
        let top_level = [
            layout.header,
            layout.ask_input,
            layout.send_button,
            layout.stop_button,
            layout.mode_track,
            layout.checkboxes_row,
            layout.workspace_card,
            layout.provider_row,
            layout.activity_log_card,
        ];
        for (i, a) in top_level.iter().enumerate() {
            for b in top_level.iter().skip(i + 1) {
                assert!(!rects_overlap(*a, *b), "top-level overlap: {a:?} vs {b:?}");
            }
        }

        let header_children = [
            layout.status_dot,
            layout.connect_button,
            layout.creds_button,
        ];
        assert_children(layout.header, &header_children);
        assert_children(layout.mode_track, &layout.mode_pills);
        let workspace_children = [
            layout.target_combo,
            layout.refresh_button,
            layout.status_badge,
            layout.open_pip_button,
            layout.unpark_button,
            layout.close_pip_button,
            layout.offscreen_toggle,
        ];
        assert_children(layout.workspace_card, &workspace_children);
    }

    fn assert_children(container: [i32; 4], children: &[[i32; 4]]) {
        for (i, child) in children.iter().enumerate() {
            assert!(
                rect_contains(container, *child),
                "child {child:?} escapes container {container:?}"
            );
            for sibling in children.iter().skip(i + 1) {
                assert!(
                    !rects_overlap(*child, *sibling),
                    "sibling overlap: {child:?} vs {sibling:?}"
                );
            }
        }
    }

    #[test]
    fn colorref_roundtrips_rgb_components() {
        assert_eq!(colors::rgb(0x12, 0x34, 0x56), 0x0056_3412);
        assert_eq!(colors::rgb_tuple(0x0056_3412), (0x12, 0x34, 0x56));
        for (r, g, b) in [(0, 0, 0), (255, 255, 255), (255, 98, 51), (154, 161, 178)] {
            assert_eq!(colors::rgb_tuple(colors::rgb(r, g, b)), (r, g, b));
        }
    }

    #[test]
    fn palette_matches_freefall_dark_tokens() {
        assert_eq!(colors::rgb_tuple(colors::CANOPY_ORANGE), (0xFF, 0x62, 0x33));
        assert_eq!(colors::rgb_tuple(colors::CANOPY_BORDER), (0xFF, 0x72, 0x46));
        assert_eq!(colors::rgb_tuple(colors::CANOPY_DEEP), (0xE3, 0x4A, 0x1C));
        assert_eq!(colors::rgb_tuple(colors::SKY), (0x5E, 0x9B, 0xFF));
        assert_eq!(colors::rgb_tuple(colors::HOLD), (0xF2, 0xA6, 0x00));
        assert_eq!(colors::rgb_tuple(colors::CUTAWAY), (0xE3, 0x36, 0x5A));
        assert_eq!(colors::rgb_tuple(colors::LANDED), (0x38, 0xC9, 0x8B));
        assert_eq!(colors::rgb_tuple(colors::SURFACE), (0x1D, 0x1F, 0x26));
        assert_eq!(colors::rgb_tuple(colors::SUNKEN), (0x15, 0x17, 0x1C));
        assert_eq!(colors::rgb_tuple(colors::ELEVATED), (0x26, 0x2A, 0x34));
        assert_eq!(
            colors::rgb_tuple(colors::ELEVATED_HOVER),
            (0x30, 0x35, 0x42)
        );
        assert_eq!(colors::rgb_tuple(colors::BORDER), (0x34, 0x3A, 0x47));
        assert_eq!(colors::rgb_tuple(colors::INK), (0xF3, 0xF4, 0xF7));
        assert_eq!(colors::rgb_tuple(colors::MUTED_INK), (0x9A, 0xA1, 0xB2));
        assert_eq!(colors::CANOPY_ORANGE, 0x0033_62FF);
    }

    #[test]
    fn buddy_state_maps_protocol_labels_and_roundtrips_display_name() {
        assert_eq!(BuddyVisualState::from_label("Idle"), BuddyVisualState::Idle);
        assert_eq!(
            BuddyVisualState::from_label("Listening"),
            BuddyVisualState::Listening
        );
        assert_eq!(
            BuddyVisualState::from_label("Thinking"),
            BuddyVisualState::Thinking
        );
        assert_eq!(
            BuddyVisualState::from_label("Working"),
            BuddyVisualState::Acting
        );
        assert_eq!(
            BuddyVisualState::from_label("Waiting for you"),
            BuddyVisualState::Hold
        );
        assert_eq!(
            BuddyVisualState::from_label("Paused"),
            BuddyVisualState::Hold
        );
        assert_eq!(
            BuddyVisualState::from_label("Error"),
            BuddyVisualState::Error
        );
        assert_eq!(
            BuddyVisualState::from_label("Done"),
            BuddyVisualState::Landed
        );
        assert_eq!(
            BuddyVisualState::from_label("  thinking  "),
            BuddyVisualState::Thinking
        );
        assert_eq!(
            BuddyVisualState::from_label("unknown"),
            BuddyVisualState::Idle
        );
        assert_eq!(BuddyVisualState::from_label(""), BuddyVisualState::Idle);

        for state in [
            BuddyVisualState::Idle,
            BuddyVisualState::Listening,
            BuddyVisualState::Thinking,
            BuddyVisualState::Acting,
            BuddyVisualState::Hold,
            BuddyVisualState::Error,
            BuddyVisualState::Landed,
        ] {
            assert!(!state.display_name().is_empty());
            assert_eq!(BuddyVisualState::from_label(state.display_name()), state);
        }
    }

    #[test]
    fn buddy_state_accent_colors_match_upstream_dot_semantics() {
        for state in [
            BuddyVisualState::Idle,
            BuddyVisualState::Listening,
            BuddyVisualState::Thinking,
            BuddyVisualState::Acting,
        ] {
            assert_eq!(state.accent_colorref(), colors::CANOPY_ORANGE);
        }
        assert_eq!(BuddyVisualState::Hold.accent_colorref(), colors::HOLD);
        assert_eq!(BuddyVisualState::Error.accent_colorref(), colors::CUTAWAY);
        assert_eq!(BuddyVisualState::Landed.accent_colorref(), colors::LANDED);
    }

    #[test]
    fn popover_layout_is_clean_at_design_size() {
        let layout = compute_popover_layout(POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_eq!(layout.panel, [0, 0, 440, 680]);
        assert_all_inside_panel(&layout, POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_hierarchy_and_non_overlap(&layout);
        assert_eq!(layout.ask_input, [14, 50, 284, 38]);
        assert_eq!(layout.activity_log_card, [14, 390, 412, 276]);

        let all_rects = [
            layout.panel,
            layout.header,
            layout.status_dot,
            layout.connect_button,
            layout.creds_button,
            layout.ask_input,
            layout.send_button,
            layout.stop_button,
            layout.mode_track,
            layout.mode_pills[0],
            layout.mode_pills[1],
            layout.mode_pills[2],
            layout.checkboxes_row,
            layout.workspace_card,
            layout.target_combo,
            layout.refresh_button,
            layout.status_badge,
            layout.open_pip_button,
            layout.unpark_button,
            layout.close_pip_button,
            layout.offscreen_toggle,
            layout.provider_row,
            layout.activity_log_card,
        ];
        for rect in all_rects {
            assert!(
                rect[2] > 0 && rect[3] > 0,
                "collapsed rect at design size: {rect:?}"
            );
        }
    }

    #[test]
    fn popover_layout_clamps_gracefully_on_tiny_and_invalid_sizes() {
        for (width, height) in [
            (0, 0),
            (1, 1),
            (-40, 120),
            (37, 53),
            (120, 160),
            (220, 340),
            (439, 679),
        ] {
            let layout = compute_popover_layout(width, height);
            assert_all_inside_panel(&layout, width, height);
            assert_hierarchy_and_non_overlap(&layout);
        }
    }

    #[test]
    fn popover_layout_keeps_design_geometry_on_larger_viewports() {
        let layout = compute_popover_layout(800, 900);
        assert_eq!(layout.panel, [0, 0, 800, 900]);
        assert_eq!(layout.header, [14, 12, 412, 28]);
        assert_eq!(layout.activity_log_card, [14, 390, 412, 276]);
        assert_all_inside_panel(&layout, 800, 900);
        assert_hierarchy_and_non_overlap(&layout);
    }
}
