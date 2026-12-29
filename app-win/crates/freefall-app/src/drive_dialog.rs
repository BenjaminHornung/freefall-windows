//! Windows 11 Dark Fluent pre-Drive confirmation dialog.
//!
//! Pure layout geometry, hit-testing, interaction state and anti-aliased
//! software canvas rendering live outside `#[cfg(windows)]` so they compile
//! and are tested headlessly on every platform. Win32 window hosting is
//! isolated in `platform`.

use crate::theme::{colors, paint_button_body, scale_px, scale_rect, ButtonColors, Canvas, BASE_DPI};

#[cfg(windows)]
use std::sync::Mutex;

/// HWND of the currently active modal pre-Drive confirmation dialog, or 0.
///
/// Guarded by a mutex so the owning dialog thread can clear and destroy the
/// window while holding the lock, preventing `PostMessageW` in
/// `close_active_dialog` from dispatching to a destroyed or recycled HWND.
#[cfg(windows)]
static ACTIVE_DIALOG_HWND: Mutex<isize> = Mutex::new(0);

/// Requests the active pre-Drive confirmation dialog (if any) to close by
/// posting `WM_CLOSE`, so a Ctrl+C shutdown can exit promptly while the modal
/// dialog is running on a blocking worker thread.
pub fn close_active_dialog() {
    #[cfg(windows)]
    platform::close_active_dialog();
}

/// Logical dialog dimensions at 96 DPI (100% scale).
pub const DIALOG_WIDTH: i32 = 464;
pub const DIALOG_HEIGHT: i32 = 248;

pub const WINDOW_TITLE: &str = "Freefall Drive-Modus";
pub const BADGE_TEXT: &str = "FREEFALL · DRIVE-MODUS";
pub const HEADLINE_TEXT: &str = "Freefall übernimmt Maus & Tastatur";
pub const BODY_TEXT: &str =
    "Solange der orange Rahmen, das Status-Overlay und der Freefall-Zeiger aktiv sind, bitte Maus und Tastatur nicht bewegen.\n\
     Esc oder eine Mausbewegung pausiert sofort.";
pub const CANCEL_LABEL: &str = "Abbrechen";
pub const START_LABEL: &str = "Starten";

/// Clickable controls inside the pre-Drive confirmation dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DialogControl {
    Start,
    Cancel,
    Close,
}

/// Keyboard actions supported by the dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DialogKey {
    Enter,
    Space,
    Escape,
}

/// DPI-scaled layout rectangles (`[x, y, w, h]`) for the pre-Drive dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriveDialogLayout {
    pub panel: [i32; 4],
    pub accent_bar: [i32; 4],
    pub logo: [i32; 4],
    pub badge: [i32; 4],
    pub close_button: [i32; 4],
    pub headline: [i32; 4],
    pub body_card: [i32; 4],
    pub body_accent: [i32; 4],
    pub body_text: [i32; 4],
    pub divider: [i32; 4],
    pub cancel_button: [i32; 4],
    pub start_button: [i32; 4],
}

/// Computes DPI-scaled rectangles for the pre-Drive confirmation dialog.
pub fn compute_dialog_layout(dpi: u32) -> DriveDialogLayout {
    let s = |rect: [i32; 4]| scale_rect(rect, dpi);
    let mut divider = s([20, 186, 424, 1]);
    divider[3] = divider[3].max(1);
    let mut accent_bar = s([0, 0, DIALOG_WIDTH, 4]);
    accent_bar[3] = accent_bar[3].max(3);
    let mut body_accent = s([28, 96, 3, 68]);
    body_accent[2] = body_accent[2].max(2);

    DriveDialogLayout {
        panel: s([0, 0, DIALOG_WIDTH, DIALOG_HEIGHT]),
        accent_bar,
        logo: s([20, 16, 26, 26]),
        badge: s([54, 18, 192, 22]),
        close_button: s([422, 16, 26, 26]),
        headline: s([20, 52, 424, 26]),
        body_card: s([20, 84, 424, 92]),
        body_accent,
        body_text: s([40, 92, 394, 76]),
        divider,
        cancel_button: s([214, 198, 110, 34]),
        start_button: s([334, 198, 110, 34]),
    }
}

/// Centers a `width x height` window inside `work_area` (`[left, top, right, bottom]`),
/// clamping to the top-left corner when the work area is smaller than the window.
pub fn center_on_work_area(work_area: [i32; 4], width: i32, height: i32) -> (i32, i32) {
    let [left, top, right, bottom] = work_area;
    let area_w = (right - left).max(0);
    let area_h = (bottom - top).max(0);
    let x = left + ((area_w - width) / 2).max(0);
    let y = top + ((area_h - height) / 2).max(0);
    (x, y)
}

/// Returns whether `(x, y)` lies within `[rx, ry, rw, rh]` (half-open bounds).
pub fn point_in_rect(rect: [i32; 4], x: i32, y: i32) -> bool {
    rect[2] > 0
        && rect[3] > 0
        && x >= rect[0]
        && y >= rect[1]
        && x < rect[0].saturating_add(rect[2])
        && y < rect[1].saturating_add(rect[3])
}

/// Hit-tests client coordinates `(x, y)` against the interactive controls.
pub fn hit_test(layout: &DriveDialogLayout, x: i32, y: i32) -> Option<DialogControl> {
    if point_in_rect(layout.start_button, x, y) {
        Some(DialogControl::Start)
    } else if point_in_rect(layout.cancel_button, x, y) {
        Some(DialogControl::Cancel)
    } else if point_in_rect(layout.close_button, x, y) {
        Some(DialogControl::Close)
    } else {
        None
    }
}

/// Pure pointer/keyboard interaction state for the pre-Drive dialog.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DialogInteractionState {
    pub hovered: Option<DialogControl>,
    pub pressed: Option<DialogControl>,
}

impl DialogInteractionState {
    /// Updates hover state on mouse movement; returns `true` when repaint is needed.
    pub fn on_mouse_move(&mut self, layout: &DriveDialogLayout, x: i32, y: i32) -> bool {
        let next = hit_test(layout, x, y);
        if self.hovered != next {
            self.hovered = next;
            true
        } else {
            false
        }
    }

    /// Clears hover state when the cursor leaves the window; returns `true` when repaint is needed.
    pub fn on_mouse_leave(&mut self) -> bool {
        if self.hovered.take().is_some() {
            true
        } else {
            false
        }
    }

    /// Captures a button press at `(x, y)`; returns `true` when repaint is needed.
    pub fn on_mouse_down(&mut self, layout: &DriveDialogLayout, x: i32, y: i32) -> bool {
        let target = hit_test(layout, x, y);
        let changed = self.hovered != target || self.pressed != target;
        self.hovered = target;
        self.pressed = target;
        changed
    }

    /// Completes a pointer release at `(x, y)`.
    ///
    /// Returns `(needs_repaint, decision)`: a decision is only emitted when the
    /// release lands on the same control that was pressed.
    pub fn on_mouse_up(
        &mut self,
        layout: &DriveDialogLayout,
        x: i32,
        y: i32,
    ) -> (bool, Option<bool>) {
        let released_over = hit_test(layout, x, y);
        let was_pressed = self.pressed.take();
        let hover_changed = self.hovered != released_over;
        self.hovered = released_over;
        let decision = match (was_pressed, released_over) {
            (Some(DialogControl::Start), Some(DialogControl::Start)) => Some(true),
            (Some(DialogControl::Cancel), Some(DialogControl::Cancel)) => Some(false),
            (Some(DialogControl::Close), Some(DialogControl::Close)) => Some(false),
            _ => None,
        };
        (was_pressed.is_some() || hover_changed, decision)
    }

    /// Clears pressed state if pointer capture is cancelled externally.
    pub fn on_capture_lost(&mut self) -> bool {
        self.pressed.take().is_some()
    }

    /// Resolves keyboard shortcuts (`Enter`/`Space` -> `true`, `Escape` -> `false`).
    pub fn on_key_down(key: DialogKey) -> Option<bool> {
        match key {
            DialogKey::Enter | DialogKey::Space => Some(true),
            DialogKey::Escape => Some(false),
        }
    }

    pub fn is_pressed(&self, control: DialogControl) -> bool {
        self.pressed == Some(control) && self.hovered == Some(control)
    }

    pub fn is_hovered(&self, control: DialogControl) -> bool {
        self.hovered == Some(control)
    }
}

/// Resolves primary ("Starten") button colors for the current interaction state.
pub fn start_button_colors(hovered: bool, pressed: bool) -> ButtonColors {
    if pressed {
        ButtonColors {
            fill_top: colors::CANOPY_DEEP,
            fill_bottom: colors::CANOPY_DEEP,
            border: colors::CANOPY_PRIMARY,
            text: colors::WHITE,
        }
    } else if hovered {
        ButtonColors {
            fill_top: colors::mix(colors::CANOPY_PRIMARY_TOP, colors::WHITE, 0.12),
            fill_bottom: colors::CANOPY_ORANGE,
            border: colors::CANOPY_BORDER,
            text: colors::WHITE,
        }
    } else {
        ButtonColors {
            fill_top: colors::CANOPY_PRIMARY_TOP,
            fill_bottom: colors::CANOPY_PRIMARY,
            border: colors::CANOPY_PRIMARY_EDGE,
            text: colors::WHITE,
        }
    }
}

/// Resolves secondary ("Abbrechen") button colors for the current interaction state.
pub fn cancel_button_colors(hovered: bool, pressed: bool) -> ButtonColors {
    if pressed {
        ButtonColors {
            fill_top: colors::BUTTON_PRESSED,
            fill_bottom: colors::BUTTON_PRESSED,
            border: colors::BUTTON_BORDER,
            text: colors::INK,
        }
    } else if hovered {
        ButtonColors {
            fill_top: colors::ELEVATED_HOVER,
            fill_bottom: colors::ELEVATED_HOVER,
            border: colors::mix(colors::BUTTON_BORDER, colors::WHITE, 0.14),
            text: colors::WHITE,
        }
    } else {
        ButtonColors {
            fill_top: colors::BUTTON,
            fill_bottom: colors::BUTTON,
            border: colors::BUTTON_BORDER,
            text: colors::INK,
        }
    }
}

/// Renders the anti-aliased Dark Fluent dialog chrome (background, accent bar,
/// Freefall Drop logo, badge pill, info card, close glyph and action buttons)
/// into a software [`Canvas`]. Text is overlaid via ClearType GDI on Windows.
pub fn render_dialog_canvas(
    layout: &DriveDialogLayout,
    state: &DialogInteractionState,
    dpi: u32,
) -> Canvas {
    let scale = dpi.clamp(48, 384) as f32 / BASE_DPI as f32;
    let mut canvas = Canvas::new(layout.panel[2], layout.panel[3], colors::SURFACE);

    // Top Canopy-Orange accent bar.
    canvas.fill_rect(layout.accent_bar, colors::CANOPY_ORANGE);

    // Freefall DropMark logo in Canopy Orange.
    canvas.fill_drop_mark(layout.logo, colors::CANOPY_BORDER, colors::CANOPY_DEEP);

    // Uppercase pill badge ("FREEFALL · DRIVE-MODUS").
    let badge_radius = layout.badge[3] as f32 * 0.5;
    let badge_fill = colors::mix(colors::SURFACE, colors::CANOPY_ORANGE, 0.14);
    let badge_border = colors::mix(colors::SURFACE, colors::CANOPY_ORANGE, 0.44);
    canvas.draw_card(layout.badge, badge_radius, badge_fill, badge_border);

    // Close [X] button in top-right corner.
    let close_hovered = state.is_hovered(DialogControl::Close);
    let close_pressed = state.is_pressed(DialogControl::Close);
    if close_pressed {
        canvas.fill_round_rect(layout.close_button, 6.0 * scale, colors::BUTTON_PRESSED, 1.0);
    } else if close_hovered {
        canvas.fill_round_rect(layout.close_button, 6.0 * scale, colors::ELEVATED_HOVER, 1.0);
    }
    let close_color = if close_pressed {
        colors::INK
    } else if close_hovered {
        colors::WHITE
    } else {
        colors::MUTED_INK
    };
    let cx = layout.close_button[0] as f32 + layout.close_button[2] as f32 * 0.5;
    let cy = layout.close_button[1] as f32 + layout.close_button[3] as f32 * 0.5;
    let arm = 4.2 * scale;
    let stroke_w = (1.5 * scale).max(1.25);
    canvas.stroke_polyline(
        &[(cx - arm, cy - arm), (cx + arm, cy + arm)],
        stroke_w,
        close_color,
        1.0,
    );
    canvas.stroke_polyline(
        &[(cx + arm, cy - arm), (cx - arm, cy + arm)],
        stroke_w,
        close_color,
        1.0,
    );

    // Body info card + left Canopy accent stripe.
    canvas.draw_card(layout.body_card, 8.0 * scale, colors::CARD, colors::CARD_BORDER);
    canvas.fill_round_rect(
        layout.body_accent,
        (layout.body_accent[2] as f32 * 0.5).max(1.0),
        colors::CANOPY_ORANGE,
        1.0,
    );

    // Action row divider.
    canvas.fill_rect(layout.divider, colors::CARD_BORDER);

    // Secondary "Abbrechen" and Primary "Starten" buttons.
    let btn_radius = 7.0 * scale;
    let cancel_colors = cancel_button_colors(
        state.is_hovered(DialogControl::Cancel),
        state.is_pressed(DialogControl::Cancel),
    );
    paint_button_body(&mut canvas, layout.cancel_button, btn_radius, cancel_colors);

    let start_colors = start_button_colors(
        state.is_hovered(DialogControl::Start),
        state.is_pressed(DialogControl::Start),
    );
    paint_button_body(&mut canvas, layout.start_button, btn_radius, start_colors);

    let _ = scale_px(1, dpi);
    canvas
}

/// Shows the modal top-most Freefall Dark Fluent confirmation dialog before
/// headless Drive mode takes control of mouse and keyboard.
///
/// Always invoke inside `tokio::task::spawn_blocking`. Returns `true` when the
/// user approves (`Starten` / `Enter` / `Space`) and `false` on cancel (`Abbrechen`
/// / `Esc` / `[X]`).
#[cfg(windows)]
pub fn show_pre_drive_confirmation_dialog() -> bool {
    platform::show_dialog()
}

#[cfg(target_os = "linux")]
pub fn show_pre_drive_confirmation_dialog() -> bool {
    linux_dialog::show_dialog()
}

#[cfg(target_os = "linux")]
mod linux_dialog {
    use std::process::{Command, Stdio};

    use super::{BODY_TEXT, CANCEL_LABEL, HEADLINE_TEXT, START_LABEL};

    pub(crate) fn select_dialog_command<F>(has_bin: F) -> Option<(&'static str, Vec<String>)>
    where
        F: Fn(&str) -> bool,
    {
        let body = format!("{HEADLINE_TEXT}\n\n{BODY_TEXT}");
        if has_bin("zenity") {
            return Some((
                "zenity",
                vec![
                    "--question".into(),
                    "--title=Freefall Drive".into(),
                    format!("--text={body}"),
                    format!("--ok-label={START_LABEL}"),
                    format!("--cancel-label={CANCEL_LABEL}"),
                ],
            ));
        }
        if has_bin("kdialog") {
            return Some((
                "kdialog",
                vec![
                    "--title".into(),
                    "Freefall Drive".into(),
                    "--yes-label".into(),
                    START_LABEL.into(),
                    "--no-label".into(),
                    CANCEL_LABEL.into(),
                    "--yesno".into(),
                    body,
                ],
            ));
        }
        None
    }

    fn bin_in_path(name: &str) -> bool {
        let Some(path) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&path).any(|dir| dir.join(name).is_file())
    }

    pub fn show_dialog() -> bool {
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return false;
        }
        let Some((bin, args)) = select_dialog_command(bin_in_path) else {
            return false;
        };
        Command::new(bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|st| st.success())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn selects_zenity_then_kdialog() {
            let z = select_dialog_command(|b| b == "zenity" || b == "kdialog");
            assert_eq!(z.as_ref().map(|(b, _)| *b), Some("zenity"));
            let k = select_dialog_command(|b| b == "kdialog");
            assert_eq!(k.as_ref().map(|(b, _)| *b), Some("kdialog"));
            assert!(select_dialog_command(|_| false).is_none());
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn show_pre_drive_confirmation_dialog() -> bool {
    true
}

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::mem::size_of;

    use windows::core::w;
    use windows::Win32::Foundation::{
        GetLastError, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT,
        WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, DeleteObject, EndPaint, GetMonitorInfoW, InvalidateRect, MonitorFromPoint,
        SetTextCharacterExtra, DRAW_TEXT_FORMAT, DT_CENTER, DT_LEFT, DT_SINGLELINE, DT_VCENTER,
        DT_WORDBREAK, FW_NORMAL, FW_SEMIBOLD, HFONT, HGDIOBJ, MONITORINFO,
        MONITOR_DEFAULTTOPRIMARY, PAINTSTRUCT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        ReleaseCapture, SetActiveWindow, SetCapture, SetFocus, TrackMouseEvent, TME_LEAVE,
        TRACKMOUSEEVENT, VK_ESCAPE, VK_RETURN, VK_SPACE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW,
        GetSystemMetrics, GetWindowLongPtrW, IsWindow, LoadCursorW, PostMessageW, PostQuitMessage,
        RegisterClassExW, SetCursor, SetForegroundWindow, SetWindowLongPtrW, SetWindowPos,
        ShowWindow, SystemParametersInfoW, TranslateMessage, CREATESTRUCTW, GWLP_USERDATA, HTCLIENT,
        HWND_TOPMOST, IDC_ARROW, IDC_HAND, MSG, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA,
        SWP_NOACTIVATE, SW_SHOW, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, WM_CAPTURECHANGED, WM_CLOSE,
        WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP,
        WM_MOUSEMOVE, WM_NCCREATE, WM_NCDESTROY, WM_PAINT, WM_SETCURSOR, WNDCLASSEXW,
        WS_CLIPCHILDREN, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };

    const WM_MOUSELEAVE: u32 = 0x02A3;

    use crate::theme::{self, colors, scale_px, Palette, BASE_DPI};

    use super::{
        cancel_button_colors, center_on_work_area, compute_dialog_layout, render_dialog_canvas,
        start_button_colors, DialogControl, DialogInteractionState, DialogKey, DriveDialogLayout,
        BADGE_TEXT, BODY_TEXT, CANCEL_LABEL, HEADLINE_TEXT, START_LABEL,
    };

    #[link(name = "user32")]
    extern "system" {
        fn GetDpiForWindow(hwnd: HWND) -> u32;
        fn GetDpiForSystem() -> u32;
    }

    struct DialogFonts {
        badge: HFONT,
        headline: HFONT,
        body: HFONT,
        button: HFONT,
    }

    impl DialogFonts {
        fn new(dpi: u32) -> Self {
            Self {
                badge: theme::create_ui_font(scale_px(-10, dpi), FW_SEMIBOLD.0 as i32),
                headline: theme::create_ui_font(scale_px(-16, dpi), FW_SEMIBOLD.0 as i32),
                body: theme::create_ui_font(scale_px(-13, dpi), FW_NORMAL.0 as i32),
                button: theme::create_ui_font(scale_px(-13, dpi), FW_SEMIBOLD.0 as i32),
            }
        }
    }

    impl Drop for DialogFonts {
        fn drop(&mut self) {
            unsafe {
                for font in [self.badge, self.headline, self.body, self.button] {
                    if !font.0.is_null() {
                        let _ = DeleteObject(HGDIOBJ(font.0));
                    }
                }
            }
        }
    }

    struct DialogWindowState {
        dpi: u32,
        layout: DriveDialogLayout,
        fonts: DialogFonts,
        interaction: DialogInteractionState,
        tracking_mouse: bool,
        decision: Option<bool>,
    }

    impl DialogWindowState {
        fn new(dpi: u32) -> Self {
            Self {
                dpi,
                layout: compute_dialog_layout(dpi),
                fonts: DialogFonts::new(dpi),
                interaction: DialogInteractionState::default(),
                tracking_mouse: false,
                decision: None,
            }
        }

        fn update_dpi(&mut self, dpi: u32) {
            if self.dpi == dpi {
                return;
            }
            self.dpi = dpi;
            self.layout = compute_dialog_layout(dpi);
            self.fonts = DialogFonts::new(dpi);
        }
    }

    fn primary_work_area() -> [i32; 4] {
        unsafe {
            let mut rect = RECT::default();
            if SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some((&mut rect as *mut RECT).cast::<c_void>()),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )
            .is_ok()
                && rect.right > rect.left
                && rect.bottom > rect.top
            {
                return [rect.left, rect.top, rect.right, rect.bottom];
            }
            let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if GetMonitorInfoW(monitor, &mut info).as_bool()
                && info.rcWork.right > info.rcWork.left
                && info.rcWork.bottom > info.rcWork.top
            {
                return [
                    info.rcWork.left,
                    info.rcWork.top,
                    info.rcWork.right,
                    info.rcWork.bottom,
                ];
            }
            [
                0,
                0,
                GetSystemMetrics(SM_CXSCREEN).max(1),
                GetSystemMetrics(SM_CYSCREEN).max(1),
            ]
        }
    }

    fn system_dpi() -> u32 {
        let dpi = unsafe { GetDpiForSystem() };
        if dpi >= 72 { dpi } else { BASE_DPI }
    }

    fn window_dpi(hwnd: HWND) -> u32 {
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        if dpi >= 72 { dpi } else { system_dpi() }
    }

    fn unpack_point(lparam: LPARAM) -> (i32, i32) {
        let x = (lparam.0 & 0xFFFF) as u16 as i16 as i32;
        let y = ((lparam.0 >> 16) & 0xFFFF) as u16 as i16 as i32;
        (x, y)
    }

    unsafe fn state_ptr(hwnd: HWND) -> *mut DialogWindowState {
        GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut DialogWindowState
    }

    unsafe fn paint_dialog(hwnd: HWND, state: &DialogWindowState) {
        let mut ps = PAINTSTRUCT::default();
        let hdc = BeginPaint(hwnd, &mut ps);
        if !hdc.0.is_null() {
            let canvas = render_dialog_canvas(&state.layout, &state.interaction, state.dpi);
            let cancel_colors = cancel_button_colors(
                state.interaction.is_hovered(DialogControl::Cancel),
                state.interaction.is_pressed(DialogControl::Cancel),
            );
            let start_colors = start_button_colors(
                state.interaction.is_hovered(DialogControl::Start),
                state.interaction.is_pressed(DialogControl::Start),
            );
            let single_center: DRAW_TEXT_FORMAT = DT_CENTER | DT_VCENTER | DT_SINGLELINE;
            let single_left: DRAW_TEXT_FORMAT = DT_LEFT | DT_VCENTER | DT_SINGLELINE;
            let wrapped_left: DRAW_TEXT_FORMAT = DT_LEFT | DT_WORDBREAK;

            theme::present_canvas(hdc, 0, 0, &canvas, |dc| {
                let prev_extra = SetTextCharacterExtra(dc, 1);
                theme::draw_text(
                    dc,
                    BADGE_TEXT,
                    state.layout.badge,
                    colors::CANOPY_TEXT,
                    state.fonts.badge,
                    single_center,
                );
                SetTextCharacterExtra(dc, prev_extra);

                theme::draw_text(
                    dc,
                    HEADLINE_TEXT,
                    state.layout.headline,
                    colors::INK,
                    state.fonts.headline,
                    single_left,
                );

                theme::draw_text(
                    dc,
                    BODY_TEXT,
                    state.layout.body_text,
                    colors::MUTED_INK,
                    state.fonts.body,
                    wrapped_left,
                );

                theme::draw_text(
                    dc,
                    CANCEL_LABEL,
                    state.layout.cancel_button,
                    cancel_colors.text,
                    state.fonts.button,
                    single_center,
                );

                theme::draw_text(
                    dc,
                    START_LABEL,
                    state.layout.start_button,
                    start_colors.text,
                    state.fonts.button,
                    single_center,
                );
            });
        }
        let _ = EndPaint(hwnd, &ps);
    }

    fn clear_active_dialog_hwnd(hwnd: HWND) {
        let mut active = super::ACTIVE_DIALOG_HWND
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *active == hwnd.0 as isize {
            *active = 0;
        }
    }

    fn publish_active_dialog_hwnd(hwnd: HWND) {
        let mut active = super::ACTIVE_DIALOG_HWND
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = hwnd.0 as isize;
    }

    unsafe fn finish_dialog(hwnd: HWND, ptr: *mut DialogWindowState, approved: bool) {
        if (*ptr).decision.is_none() {
            (*ptr).decision = Some(approved);
        }
        // Clear the published HWND before DestroyWindow (under the same mutex
        // close_active_dialog holds across PostMessageW) so the HWND cannot be
        // freed while a concurrent PostMessageW is targeted at it.
        clear_active_dialog_hwnd(hwnd);
        // ReleaseCapture / DestroyWindow synchronously re-enter dialog_wnd_proc
        // (WM_CAPTURECHANGED / WM_DESTROY), so hold no `&mut` borrow across them.
        let _ = ReleaseCapture();
        let _ = DestroyWindow(hwnd);
    }

    unsafe extern "system" fn dialog_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_NCCREATE {
            let cs = &*(lparam.0 as *const CREATESTRUCTW);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, cs.lpCreateParams as isize);
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        let ptr = state_ptr(hwnd);
        if ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        match msg {
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                paint_dialog(hwnd, &*ptr);
                LRESULT(0)
            }
            WM_MOUSEMOVE => {
                let (x, y) = unpack_point(lparam);
                if !(*ptr).tracking_mouse {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    if TrackMouseEvent(&mut tme).is_ok() {
                        (*ptr).tracking_mouse = true;
                    }
                }
                if (*ptr).interaction.on_mouse_move(&(*ptr).layout, x, y) {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_MOUSELEAVE => {
                (*ptr).tracking_mouse = false;
                if (*ptr).interaction.on_mouse_leave() {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_LBUTTONDOWN => {
                let (x, y) = unpack_point(lparam);
                let repaint = (*ptr).interaction.on_mouse_down(&(*ptr).layout, x, y);
                SetCapture(hwnd);
                if repaint {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_LBUTTONUP => {
                let (x, y) = unpack_point(lparam);
                // Evaluate button release BEFORE ReleaseCapture(): Windows sends
                // WM_CAPTURECHANGED synchronously inside ReleaseCapture(), which
                // clears `pressed` and would otherwise swallow every click.
                let (repaint, decision) = (*ptr).interaction.on_mouse_up(&(*ptr).layout, x, y);
                let _ = ReleaseCapture();
                if let Some(approved) = decision {
                    finish_dialog(hwnd, ptr, approved);
                } else if repaint {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_CAPTURECHANGED => {
                if (*ptr).interaction.on_capture_lost() {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                LRESULT(0)
            }
            WM_SETCURSOR => {
                let hit_code = (lparam.0 & 0xFFFF) as u32;
                if hit_code == HTCLIENT {
                    let cursor_id = if (*ptr).interaction.hovered.is_some() {
                        IDC_HAND
                    } else {
                        IDC_ARROW
                    };
                    if let Ok(cursor) = LoadCursorW(None, cursor_id) {
                        SetCursor(cursor);
                        return LRESULT(1);
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_KEYDOWN => {
                let vk = (wparam.0 & 0xFFFF) as u16;
                let key = if vk == VK_RETURN.0 {
                    Some(DialogKey::Enter)
                } else if vk == VK_SPACE.0 {
                    Some(DialogKey::Space)
                } else if vk == VK_ESCAPE.0 {
                    Some(DialogKey::Escape)
                } else {
                    None
                };
                if let Some(approved) = key.and_then(DialogInteractionState::on_key_down) {
                    finish_dialog(hwnd, ptr, approved);
                    return LRESULT(0);
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_CLOSE => {
                finish_dialog(hwnd, ptr, false);
                LRESULT(0)
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            WM_NCDESTROY => {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn register_dialog_class(hinstance: HINSTANCE) -> bool {
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(dialog_wnd_proc),
            hInstance: hinstance,
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: w!("FreefallDriveConsentDialogClass"),
            ..Default::default()
        };
        let atom = RegisterClassExW(&wc);
        if atom == 0 {
            GetLastError() == ERROR_CLASS_ALREADY_EXISTS
        } else {
            true
        }
    }

    pub fn close_active_dialog() {
        // Hold the mutex across PostMessageW so the dialog thread cannot clear
        // and DestroyWindow (freeing/recycling the HWND) mid-dispatch.
        let active = super::ACTIVE_DIALOG_HWND
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let raw = *active;
        if raw == 0 {
            return;
        }
        let hwnd = HWND(raw as *mut c_void);
        unsafe {
            let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
        }
    }

    pub fn show_dialog() -> bool {
        let _ = crate::platform::dpi::ensure_per_monitor_dpi_aware();
        unsafe {
            let Ok(module) = GetModuleHandleW(None) else {
                return false;
            };
            let hinstance: HINSTANCE = module.into();
            if !register_dialog_class(hinstance) {
                return false;
            }

            let initial_dpi = system_dpi();
            let mut state = Box::new(DialogWindowState::new(initial_dpi));
            let work_area = primary_work_area();
            let width = state.layout.panel[2];
            let height = state.layout.panel[3];
            let (x, y) = center_on_work_area(work_area, width, height);

            let Ok(hwnd) = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                w!("FreefallDriveConsentDialogClass"),
                w!("Freefall Drive-Modus"),
                WS_POPUP | WS_CLIPCHILDREN,
                x,
                y,
                width,
                height,
                None,
                None,
                hinstance,
                Some((&mut *state as *mut DialogWindowState).cast::<c_void>()),
            ) else {
                return false;
            };

            // Reconcile per-monitor DPI if the actual monitor differs from system DPI.
            let actual_dpi = window_dpi(hwnd);
            if actual_dpi != state.dpi {
                state.update_dpi(actual_dpi);
                let new_w = state.layout.panel[2];
                let new_h = state.layout.panel[3];
                let (nx, ny) = center_on_work_area(work_area, new_w, new_h);
                let _ = SetWindowPos(hwnd, HWND_TOPMOST, nx, ny, new_w, new_h, SWP_NOACTIVATE);
            }

            theme::apply_win11_chrome(hwnd, colors::CANOPY_BORDER, &Palette::DARK);
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            let _ = SetActiveWindow(hwnd);
            let _ = SetFocus(hwnd);

            publish_active_dialog_hwnd(hwnd);

            let mut msg = MSG::default();
            loop {
                let ret = GetMessageW(&mut msg, HWND::default(), 0, 0);
                if ret.0 <= 0 {
                    break;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            // Clear under the mutex BEFORE the post-loop DestroyWindow so a
            // concurrent close_active_dialog() cannot post to a stale HWND.
            clear_active_dialog_hwnd(hwnd);

            // If the message loop exited without WM_DESTROY (for example a
            // WM_QUIT posted from another source), destroy the window while
            // `state` is still alive so GWLP_USERDATA can never dangle.
            if IsWindow(hwnd).as_bool() {
                let _ = DestroyWindow(hwnd);
            }

            // `DialogFonts::drop` frees all HFONT handles when `state` drops.
            state.decision.unwrap_or(false)
        }
    }
}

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

    fn rect_center(r: [i32; 4]) -> (i32, i32) {
        (r[0] + r[2] / 2, r[1] + r[3] / 2)
    }

    #[test]
    fn dialog_layout_stays_contained_and_disjoint_across_dpis() {
        for dpi in [96, 120, 144, 192] {
            let layout = compute_dialog_layout(dpi);
            let all = [
                layout.accent_bar,
                layout.logo,
                layout.badge,
                layout.close_button,
                layout.headline,
                layout.body_card,
                layout.body_accent,
                layout.body_text,
                layout.divider,
                layout.cancel_button,
                layout.start_button,
            ];
            for rect in all {
                assert!(rect[2] > 0 && rect[3] > 0, "empty rect at {dpi} DPI: {rect:?}");
                assert!(
                    rect_contains(layout.panel, rect),
                    "rect {rect:?} escapes panel {:?} at {dpi} DPI",
                    layout.panel
                );
            }

            // Body card contains its stripe and wrapped text without overlap.
            assert!(rect_contains(layout.body_card, layout.body_accent));
            assert!(rect_contains(layout.body_card, layout.body_text));
            assert!(!rects_overlap(layout.body_accent, layout.body_text));

            // Top-level peers never overlap.
            let peers = [
                layout.accent_bar,
                layout.logo,
                layout.badge,
                layout.close_button,
                layout.headline,
                layout.body_card,
                layout.divider,
                layout.cancel_button,
                layout.start_button,
            ];
            for (i, a) in peers.iter().enumerate() {
                for b in peers.iter().skip(i + 1) {
                    assert!(
                        !rects_overlap(*a, *b),
                        "overlap at {dpi} DPI: {a:?} vs {b:?}"
                    );
                }
            }

            // Primary action stays right-aligned to the right of Cancel.
            assert!(layout.start_button[0] > layout.cancel_button[0] + layout.cancel_button[2]);
        }
    }

    #[test]
    fn centering_and_hit_testing_resolve_controls_accurately() {
        assert_eq!(center_on_work_area([0, 0, 1920, 1040], 464, 248), (728, 396));
        assert_eq!(center_on_work_area([100, 50, 400, 200], 464, 248), (100, 50));

        let layout = compute_dialog_layout(144);
        let (sx, sy) = rect_center(layout.start_button);
        let (cx, cy) = rect_center(layout.cancel_button);
        let (xx, xy) = rect_center(layout.close_button);
        assert_eq!(hit_test(&layout, sx, sy), Some(DialogControl::Start));
        assert_eq!(hit_test(&layout, cx, cy), Some(DialogControl::Cancel));
        assert_eq!(hit_test(&layout, xx, xy), Some(DialogControl::Close));
        assert_eq!(hit_test(&layout, layout.headline[0] + 4, layout.headline[1] + 4), None);
        // Right/bottom edges are half-open so adjacent pixels do not false-hit.
        assert_eq!(
            hit_test(
                &layout,
                layout.start_button[0] + layout.start_button[2],
                layout.start_button[1]
            ),
            None
        );
    }

    #[test]
    fn interaction_state_requires_matching_press_and_release_and_handles_keys() {
        let layout = compute_dialog_layout(96);
        let (sx, sy) = rect_center(layout.start_button);
        let (cx, cy) = rect_center(layout.cancel_button);
        let (xx, xy) = rect_center(layout.close_button);

        let mut state = DialogInteractionState::default();
        assert!(state.on_mouse_move(&layout, sx, sy));
        assert!(state.is_hovered(DialogControl::Start));
        assert!(!state.on_mouse_move(&layout, sx, sy));

        // Pressing Start then dragging off before release must NOT confirm.
        assert!(state.on_mouse_down(&layout, sx, sy));
        assert!(state.is_pressed(DialogControl::Start));
        let (repaint, decision) = state.on_mouse_up(&layout, cx, cy);
        assert!(repaint);
        assert_eq!(decision, None);
        assert_eq!(state.pressed, None);

        // Pressing and releasing on Start approves.
        assert!(state.on_mouse_down(&layout, sx, sy));
        assert_eq!(state.on_mouse_up(&layout, sx, sy), (true, Some(true)));

        // Cancel and Close both return false.
        assert!(state.on_mouse_down(&layout, cx, cy));
        assert_eq!(state.on_mouse_up(&layout, cx, cy), (true, Some(false)));
        assert!(state.on_mouse_down(&layout, xx, xy));
        assert_eq!(state.on_mouse_up(&layout, xx, xy), (true, Some(false)));

        // Keyboard shortcuts match Fluent dialog contract.
        assert_eq!(DialogInteractionState::on_key_down(DialogKey::Enter), Some(true));
        assert_eq!(DialogInteractionState::on_key_down(DialogKey::Space), Some(true));
        assert_eq!(DialogInteractionState::on_key_down(DialogKey::Escape), Some(false));
    }

    #[test]
    fn rendered_canvas_paints_canopy_accent_drop_logo_and_hover_feedback() {
        let layout = compute_dialog_layout(96);
        let idle_state = DialogInteractionState::default();
        let idle = render_dialog_canvas(&layout, &idle_state, 96);

        // Top accent bar is solid Canopy Orange.
        assert_eq!(idle.pixel(10, 1), Some(colors::CANOPY_ORANGE));
        // Drop logo center contains non-surface Canopy pixels.
        let (lx, ly) = rect_center(layout.logo);
        assert_ne!(idle.pixel(lx, ly), Some(colors::SURFACE));

        // Hovering Start visibly changes the Start button fill.
        let hovered_state = DialogInteractionState {
            hovered: Some(DialogControl::Start),
            pressed: None,
        };
        let hovered = render_dialog_canvas(&layout, &hovered_state, 96);
        let (sx, sy) = rect_center(layout.start_button);
        assert_ne!(idle.pixel(sx, sy), hovered.pixel(sx, sy));
    }
}
