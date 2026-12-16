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

    // Refined surface hierarchy used by the polished Windows panel: the window
    // is the darkest neutral, cards float one step above it, input fields and
    // the segmented track are sunken one step below the card they live in.
    pub const PANEL_BORDER: u32 = rgb(0x3A, 0x3F, 0x4C);
    pub const CARD: u32 = rgb(0x23, 0x26, 0x2E);
    pub const CARD_BORDER: u32 = rgb(0x2D, 0x31, 0x3B);
    pub const FIELD: u32 = rgb(0x17, 0x19, 0x1F);
    pub const FIELD_BORDER: u32 = rgb(0x2E, 0x33, 0x40);
    pub const TRACK: u32 = rgb(0x13, 0x15, 0x1B);
    pub const TRACK_BORDER: u32 = rgb(0x26, 0x2A, 0x33);
    pub const SEGMENT_ACTIVE: u32 = rgb(0x2B, 0x30, 0x3E);
    pub const SEGMENT_ACTIVE_BORDER: u32 = rgb(0x3B, 0x41, 0x52);
    pub const BUTTON: u32 = rgb(0x2A, 0x2E, 0x39);
    pub const BUTTON_BORDER: u32 = rgb(0x39, 0x3F, 0x4E);
    pub const BUTTON_PRESSED: u32 = rgb(0x34, 0x39, 0x47);

    // Accents. Primary actions use white text on a slightly deeper Canopy
    // orange so labels stay readable; Cutaway crimson is reserved for an
    // active session that can actually be stopped.
    pub const CANOPY_PRIMARY: u32 = rgb(0xE8, 0x5A, 0x2C);
    pub const CANOPY_PRIMARY_TOP: u32 = rgb(0xF1, 0x67, 0x38);
    pub const CANOPY_PRIMARY_EDGE: u32 = rgb(0xF5, 0x74, 0x47);
    pub const CANOPY_TEXT: u32 = rgb(0xFF, 0x8F, 0x66);
    pub const CUTAWAY_ACTIVE: u32 = rgb(0xD9, 0x36, 0x54);
    pub const CUTAWAY_TEXT: u32 = rgb(0xF2, 0x6D, 0x86);

    // Text roles.
    pub const WHITE: u32 = rgb(0xFF, 0xFF, 0xFF);
    pub const CAPTION_INK: u32 = rgb(0x86, 0x8D, 0x9F);
    pub const PLACEHOLDER: u32 = rgb(0x7D, 0x85, 0x98);
    pub const LOG_INK: u32 = rgb(0xC8, 0xCD, 0xD8);

    /// Linearly mixes two `COLORREF`s; `t = 0` returns `a`, `t = 1` returns `b`.
    pub fn mix(a: u32, b: u32, t: f32) -> u32 {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let (ar, ag, ab) = rgb_tuple(a);
        let (br, bg, bb) = rgb_tuple(b);
        let lerp = |from: u8, to: u8| (from as f32 + (to as f32 - from as f32) * t).round() as u8;
        rgb(lerp(ar, br), lerp(ag, bg), lerp(ab, bb))
    }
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
    Recording,
    Transcribing,
}

impl BuddyVisualState {
    /// Maps protocol labels (for example `"Working"`, `"Waiting for you"`,
    /// `"Done"`) to a visual state. Unknown labels fall back to [`Self::Idle`].
    pub fn from_label(label: &str) -> Self {
        let normalized = label.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "listening" => Self::Listening,
            "listening · mic" | "listening - mic" | "listening mic" => Self::Recording,
            "thinking" => Self::Thinking,
            "working" | "acting" | "executing" => Self::Acting,
            "recording" | "recording..." | "record" => Self::Recording,
            "transcribing" | "transcribing..." | "transcribe" => Self::Transcribing,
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
            Self::Recording => colors::CUTAWAY,
            Self::Transcribing => colors::SKY,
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
            Self::Recording => "Recording",
            Self::Transcribing => "Transcribing",
        }
    }
}

/// Base client size of the macOS-popover-inspired Windows panel (at 96 DPI).
pub const POPOVER_WIDTH: i32 = 440;
pub const POPOVER_HEIGHT: i32 = 752;
pub const BASE_DPI: u32 = 96;

/// Scales a 96-DPI design pixel (positive length or negative GDI font height)
/// to a target monitor DPI using symmetric rounding.
pub fn scale_px(value: i32, dpi: u32) -> i32 {
    let dpi = dpi.clamp(48, 384) as i64;
    let v = value as i64;
    if v >= 0 {
        ((v * dpi + 48) / 96) as i32
    } else {
        -(((-v) * dpi + 48) / 96) as i32
    }
}

/// Scales a `[x, y, w, h]` rectangle from 96-DPI design space to `dpi` by
/// scaling edges monotonically so adjacent controls never develop 1 px gaps.
pub fn scale_rect(rect: [i32; 4], dpi: u32) -> [i32; 4] {
    let [x, y, w, h] = rect;
    let left = scale_px(x, dpi);
    let top = scale_px(y, dpi);
    let right = scale_px(x.saturating_add(w), dpi);
    let bottom = scale_px(y.saturating_add(h), dpi);
    [left, top, (right - left).max(0), (bottom - top).max(0)]
}

/// Computes the popover layout scaled cleanly to a monitor's DPI (`96` = 100%,
/// `120` = 125%, `144` = 150%, `192` = 200%).
pub fn compute_popover_layout_for_dpi(dpi: u32) -> PopoverLayout {
    let base = compute_popover_layout(POPOVER_WIDTH, POPOVER_HEIGHT);
    let s = |rect: [i32; 4]| scale_rect(rect, dpi);
    PopoverLayout {
        panel: s(base.panel),
        header: s(base.header),
        status_dot: s(base.status_dot),
        connect_button: s(base.connect_button),
        creds_button: s(base.creds_button),
        ask_card: s(base.ask_card),
        shortcut_hint: s(base.shortcut_hint),
        ask_input: s(base.ask_input),
        send_button: s(base.send_button),
        stop_button: s(base.stop_button),
        mode_track: s(base.mode_track),
        mode_pills: [s(base.mode_pills[0]), s(base.mode_pills[1]), s(base.mode_pills[2])],
        checkboxes_row: s(base.checkboxes_row),
        drive_consent: s(base.drive_consent),
        keep_awake: s(base.keep_awake),
        auto_approve: s(base.auto_approve),
        voice_card: s(base.voice_card),
        voice_hint: s(base.voice_hint),
        voice_toggle: s(base.voice_toggle),
        voice_profile_combo: s(base.voice_profile_combo),
        workspace_card: s(base.workspace_card),
        status_badge: s(base.status_badge),
        refresh_button: s(base.refresh_button),
        target_combo: s(base.target_combo),
        open_pip_button: s(base.open_pip_button),
        unpark_button: s(base.unpark_button),
        close_pip_button: s(base.close_pip_button),
        offscreen_hint: s(base.offscreen_hint),
        offscreen_toggle: s(base.offscreen_toggle),
        provider_row: s(base.provider_row),
        provider_input: s(base.provider_input),
        activity_log_card: s(base.activity_log_card),
        activity_log: s(base.activity_log),
    }
}

/// Smallest client size the responsive popover renders without collapsing: the
/// design layout at `dpi`. Bigger viewports stretch, smaller ones are clamped.
pub fn min_client_size(dpi: u32) -> (i32, i32) {
    (scale_px(POPOVER_WIDTH, dpi), scale_px(POPOVER_HEIGHT, dpi))
}

/// Computes a responsive popover layout for an arbitrary physical `client_w` x
/// `client_h` window size at `dpi`. Horizontal resize stretches cards, inputs,
/// combos, and evenly distributes the PiP action buttons; vertical resize grows
/// or shrinks the Activity log card cleanly.
pub fn compute_popover_layout_for_client(
    client_w: i32,
    client_h: i32,
    dpi: u32,
) -> PopoverLayout {
    let base = compute_popover_layout_for_dpi(dpi);
    let (min_w, min_h) = min_client_size(dpi);
    let cw = client_w.max(min_w);
    let ch = client_h.max(min_h);
    let dw = cw - base.panel[2];
    let dh = ch - base.panel[3];
    if dw == 0 && dh == 0 {
        return base;
    }

    let shift_x = |r: [i32; 4]| [r[0] + dw, r[1], r[2], r[3]];
    let grow_w = |r: [i32; 4]| [r[0], r[1], (r[2] + dw).max(scale_px(40, dpi)), r[3]];

    // Evenly distribute the 3 PiP buttons inside the stretched workspace card.
    let ws = grow_w(base.workspace_card);
    let pad = scale_px(12, dpi);
    let gap = scale_px(6, dpi);
    let pip_y = base.open_pip_button[1];
    let pip_h = base.open_pip_button[3];
    let inner_x = ws[0] + pad;
    let inner_w = (ws[2] - pad * 2).max(scale_px(120, dpi));
    let btn_w = ((inner_w - gap * 2) / 3).max(scale_px(40, dpi));
    let open_pip = [inner_x, pip_y, btn_w, pip_h];
    let unpark = [inner_x + btn_w + gap, pip_y, btn_w, pip_h];
    let close_x = unpark[0] + btn_w + gap;
    let close_pip = [close_x, pip_y, (inner_x + inner_w - close_x).max(scale_px(40, dpi)), pip_h];

    let mut log_card = grow_w(base.activity_log_card);
    log_card[3] = (log_card[3] + dh).max(scale_px(80, dpi));
    let mut log_edit = grow_w(base.activity_log);
    log_edit[3] = (log_edit[3] + dh).max(scale_px(40, dpi));

    let mode_track = grow_w(base.mode_track);
    let p_pad = scale_px(3, dpi).max(2);
    let p_gap = scale_px(2, dpi).max(1);
    let p_w = ((mode_track[2] - p_pad * 2 - p_gap * 2) / 3).max(scale_px(30, dpi));
    let p_y = mode_track[1] + p_pad;
    let p_h = (mode_track[3] - p_pad * 2).max(1);
    let p0 = [mode_track[0] + p_pad, p_y, p_w, p_h];
    let p1 = [p0[0] + p_w + p_gap, p_y, p_w, p_h];
    let p2_x = p1[0] + p_w + p_gap;
    let p2 = [p2_x, p_y, (mode_track[0] + mode_track[2] - p_pad - p2_x).max(1), p_h];

    let checkboxes_row = grow_w(base.checkboxes_row);
    let cb_gap = scale_px(4, dpi).max(2);
    let cb_w = ((checkboxes_row[2] - cb_gap * 2) / 3).max(scale_px(30, dpi));
    let cb0 = [checkboxes_row[0], checkboxes_row[1], cb_w, checkboxes_row[3]];
    let cb1 = [cb0[0] + cb_w + cb_gap, checkboxes_row[1], cb_w, checkboxes_row[3]];
    let cb2_x = cb1[0] + cb_w + cb_gap;
    let cb2 = [
        cb2_x,
        checkboxes_row[1],
        (checkboxes_row[0] + checkboxes_row[2] - cb2_x).max(1),
        checkboxes_row[3],
    ];

    PopoverLayout {
        panel: [0, 0, cw, ch],
        header: grow_w(base.header),
        status_dot: base.status_dot,
        connect_button: shift_x(base.connect_button),
        creds_button: shift_x(base.creds_button),
        ask_card: grow_w(base.ask_card),
        shortcut_hint: shift_x(base.shortcut_hint),
        ask_input: grow_w(base.ask_input),
        send_button: shift_x(base.send_button),
        stop_button: shift_x(base.stop_button),
        mode_track,
        mode_pills: [p0, p1, p2],
        checkboxes_row,
        drive_consent: cb0,
        keep_awake: cb1,
        auto_approve: cb2,
        voice_card: grow_w(base.voice_card),
        voice_hint: shift_x(base.voice_hint),
        voice_toggle: base.voice_toggle,
        voice_profile_combo: grow_w(base.voice_profile_combo),
        workspace_card: ws,
        status_badge: grow_w(base.status_badge),
        refresh_button: shift_x(base.refresh_button),
        target_combo: grow_w(base.target_combo),
        open_pip_button: open_pip,
        unpark_button: unpark,
        close_pip_button: close_pip,
        offscreen_hint: grow_w(base.offscreen_hint),
        offscreen_toggle: shift_x(base.offscreen_toggle),
        provider_row: grow_w(base.provider_row),
        provider_input: grow_w(base.provider_input),
        activity_log_card: log_card,
        activity_log: log_edit,
    }
}

/// Two full-width mode pills (`Background` and `Drive`) inside `mode_track`.
pub fn two_mode_pills(track: [i32; 4], dpi: u32) -> [[i32; 4]; 2] {
    let pad = scale_px(3, dpi).max(2);
    let gap = scale_px(4, dpi).max(2);
    let inner_x = track[0] + pad;
    let inner_y = track[1] + pad;
    let inner_w = (track[2] - pad * 2).max(0);
    let inner_h = (track[3] - pad * 2).max(0);
    let left_w = ((inner_w - gap) / 2).max(0);
    let right_x = inner_x + left_w + gap;
    let right_w = (inner_x + inner_w - right_x).max(0);
    [
        [inner_x, inner_y, left_w, inner_h],
        [right_x, inner_y, right_w, inner_h],
    ]
}

/// Two balanced checkboxes (`Keep Awake`, `Auto-Approve`) inside `checkboxes_row`.
pub fn two_checkbox_rects(row: [i32; 4], dpi: u32) -> [[i32; 4]; 2] {
    let pad = scale_px(4, dpi);
    let half = ((row[2] - pad * 2) / 2).max(0);
    [
        [row[0] + pad, row[1], half, row[3]],
        [row[0] + pad + half, row[1], (row[2] - pad * 2 - half).max(0), row[3]],
    ]
}

/// Non-overlapping rectangles for the popover, each stored as `[x, y, w, h]`.
///
/// `header`, `ask_card`, `mode_track`, `voice_card`, `workspace_card`,
/// `provider_row` and `activity_log_card` are containers: their child rects
/// are guaranteed to be contained within them and not to overlap one another.
/// All top-level bands are disjoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PopoverLayout {
    /// Full panel bounds.
    pub panel: [i32; 4],
    /// Header band containing the status pill and connection controls.
    pub header: [i32; 4],
    pub status_dot: [i32; 4],
    pub connect_button: [i32; 4],
    pub creds_button: [i32; 4],
    /// Ask card: caption row with the keyboard shortcut hint, then the input
    /// field with Send and Stop.
    pub ask_card: [i32; 4],
    pub shortcut_hint: [i32; 4],
    /// Rounded input field; the edit control sits vertically centered inside.
    pub ask_input: [i32; 4],
    pub send_button: [i32; 4],
    pub stop_button: [i32; 4],
    /// Segmented mode track; the three selectable pills live inside it.
    pub mode_track: [i32; 4],
    pub mode_pills: [[i32; 4]; 3],
    pub checkboxes_row: [i32; 4],
    pub drive_consent: [i32; 4],
    pub keep_awake: [i32; 4],
    pub auto_approve: [i32; 4],
    /// Live-voice strip: PTT/mic toggle, CLI profile selector and keycap hint.
    pub voice_card: [i32; 4],
    pub voice_hint: [i32; 4],
    pub voice_toggle: [i32; 4],
    pub voice_profile_combo: [i32; 4],
    /// Workspace / PiP card; its controls live inside this rect.
    pub workspace_card: [i32; 4],
    pub status_badge: [i32; 4],
    pub refresh_button: [i32; 4],
    pub target_combo: [i32; 4],
    pub open_pip_button: [i32; 4],
    pub unpark_button: [i32; 4],
    pub close_pip_button: [i32; 4],
    pub offscreen_hint: [i32; 4],
    pub offscreen_toggle: [i32; 4],
    /// Provider row: caption, rounded input field and hint.
    pub provider_row: [i32; 4],
    pub provider_input: [i32; 4],
    pub activity_log_card: [i32; 4],
    /// Text area of the activity log inside its card.
    pub activity_log: [i32; 4],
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

    // Design-space layout on a 440 x 752 grid: 16 px outer margin, 12 px card
    // padding, 8 px control radius rhythm. The compact voice strip adds 64 px
    // plus its 8 px rhythm gap above the workspace card.
    PopoverLayout {
        panel: [0, 0, viewport_w, viewport_h],
        header: map([16, 12, 408, 28]),
        status_dot: map([28, 22, 8, 8]),
        connect_button: map([268, 12, 96, 28]),
        creds_button: map([370, 12, 54, 28]),
        ask_card: map([16, 52, 408, 92]),
        shortcut_hint: map([300, 62, 112, 18]),
        ask_input: map([28, 90, 232, 40]),
        send_button: map([268, 90, 70, 40]),
        stop_button: map([344, 90, 68, 40]),
        mode_track: map([16, 156, 408, 36]),
        mode_pills: [
            map([19, 159, 133, 30]),
            map([154, 159, 132, 30]),
            map([288, 159, 133, 30]),
        ],
        checkboxes_row: map([16, 202, 408, 22]),
        drive_consent: map([18, 202, 134, 22]),
        keep_awake: map([158, 202, 120, 22]),
        auto_approve: map([284, 202, 138, 22]),
        voice_card: map([16, 232, 408, 64]),
        voice_hint: map([262, 242, 150, 16]),
        voice_toggle: map([28, 262, 108, 28]),
        voice_profile_combo: map([144, 262, 268, 28]),
        workspace_card: map([16, 308, 408, 162]),
        status_badge: map([112, 320, 220, 24]),
        refresh_button: map([340, 320, 72, 24]),
        target_combo: map([28, 356, 384, 34]),
        open_pip_button: map([28, 400, 128, 32]),
        unpark_button: map([162, 400, 118, 32]),
        close_pip_button: map([286, 400, 126, 32]),
        offscreen_hint: map([28, 440, 276, 22]),
        offscreen_toggle: map([312, 440, 100, 22]),
        provider_row: map([16, 482, 408, 34]),
        provider_input: map([96, 482, 216, 34]),
        activity_log_card: map([16, 528, 408, 212]),
        activity_log: map([30, 562, 380, 166]),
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

/// Signed distance from `(px, py)` to a rounded rectangle given by its edges.
/// Negative inside, positive outside, in the same units as the inputs.
pub fn rounded_rect_distance(
    px: f32,
    py: f32,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    radius: f32,
) -> f32 {
    let cx = (left + right) * 0.5;
    let cy = (top + bottom) * 0.5;
    let hx = (right - left) * 0.5;
    let hy = (bottom - top) * 0.5;
    let radius = radius.max(0.0).min(hx).min(hy);
    let qx = (px - cx).abs() - (hx - radius);
    let qy = (py - cy).abs() - (hy - radius);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - radius
}

fn triangle_distance(p: (f32, f32), p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let e0 = (p1.0 - p0.0, p1.1 - p0.1);
    let e1 = (p2.0 - p1.0, p2.1 - p1.1);
    let e2 = (p0.0 - p2.0, p0.1 - p2.1);
    let v0 = (p.0 - p0.0, p.1 - p0.1);
    let v1 = (p.0 - p1.0, p.1 - p1.1);
    let v2 = (p.0 - p2.0, p.1 - p2.1);
    let project = |v: (f32, f32), e: (f32, f32)| -> (f32, f32) {
        let denom = (e.0 * e.0 + e.1 * e.1).max(1e-8);
        let t = ((v.0 * e.0 + v.1 * e.1) / denom).clamp(0.0, 1.0);
        (v.0 - e.0 * t, v.1 - e.1 * t)
    };
    let pq0 = project(v0, e0);
    let pq1 = project(v1, e1);
    let pq2 = project(v2, e2);
    let winding = (e0.0 * e2.1 - e0.1 * e2.0).signum();
    let cross = |v: (f32, f32), e: (f32, f32)| winding * (v.0 * e.1 - v.1 * e.0);
    // Distance comes from the nearest edge, but the point is inside only when
    // it lies on the inner side of every edge (component-wise minimum, as in
    // the reference triangle SDF).
    let distance_sq = (pq0.0 * pq0.0 + pq0.1 * pq0.1)
        .min(pq1.0 * pq1.0 + pq1.1 * pq1.1)
        .min(pq2.0 * pq2.0 + pq2.1 * pq2.1);
    let inside = cross(v0, e0).min(cross(v1, e1)).min(cross(v2, e2)) > 0.0;
    if inside {
        -distance_sq.sqrt()
    } else {
        distance_sq.sqrt()
    }
}

/// Logical grid size of the Freefall Drop silhouette.
pub const DROP_GRID: f32 = 28.0;
const DROP_TIP: (f32, f32) = (3.0, 3.0);
const DROP_CENTER: (f32, f32) = (16.0, 16.0);
const DROP_RADIUS: f32 = 9.0;
/// Minkowski rounding of the pointer tip so it tapers into the bulb without a
/// needle-sharp single pixel.
const DROP_TIP_ROUNDING: f32 = 0.8;

/// Signed distance (in 28-unit grid space) to the Freefall `DropShape`: a
/// circle of radius 9 at (16, 16) joined by tangent lines to a pointer tip at
/// (3, 3). The tip is softly rounded; the outer silhouette keeps the upstream
/// geometry so the cursor hotspot stays at the tip.
pub fn drop_shape_distance(x: f32, y: f32) -> f32 {
    let k = DROP_TIP_ROUNDING;
    let (cx, cy) = DROP_CENTER;
    let dx = cx - DROP_TIP.0;
    let dy = cy - DROP_TIP.1;
    let distance = dx.hypot(dy);
    let (ux, uy) = (dx / distance, dy / distance);
    let sin_half = DROP_RADIUS / distance;
    let tip = (DROP_TIP.0 + ux * k / sin_half, DROP_TIP.1 + uy * k / sin_half);
    let radius = DROP_RADIUS - k;
    let inner_distance = (cx - tip.0).hypot(cy - tip.1);
    let tangent_length_sq = (inner_distance * inner_distance - radius * radius).max(0.0);
    let along = tangent_length_sq / inner_distance;
    let across = tangent_length_sq.sqrt() * radius / inner_distance;
    let (vx, vy) = (-uy, ux);
    let tangent_a = (tip.0 + ux * along + vx * across, tip.1 + uy * along + vy * across);
    let tangent_b = (tip.0 + ux * along - vx * across, tip.1 + uy * along - vy * across);
    let circle = (x - cx).hypot(y - cy) - radius;
    let cone = triangle_distance((x, y), tip, tangent_a, tangent_b);
    circle.min(cone) - k
}

/// Opaque anti-aliased software canvas used for every rounded surface in the
/// Windows UI. Pixels are stored in 32-bpp DIB order (`0x00RRGGBB`) so the
/// buffer can be copied straight into a DIB section; the drawing API accepts
/// Win32 `COLORREF`s (`0x00BBGGRR`). All shapes use signed-distance coverage,
/// so curves and 1 px borders stay smooth at any radius.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Canvas {
    width: i32,
    height: i32,
    pixels: Vec<u32>,
}

fn colorref_to_dib(colorref: u32) -> u32 {
    let (r, g, b) = colors::rgb_tuple(colorref);
    ((r as u32) << 16) | ((g as u32) << 8) | b as u32
}

fn dib_to_colorref(pixel: u32) -> u32 {
    colors::rgb(
        ((pixel >> 16) & 0xFF) as u8,
        ((pixel >> 8) & 0xFF) as u8,
        (pixel & 0xFF) as u8,
    )
}

impl Canvas {
    /// Creates a canvas filled with `background` (a `COLORREF`).
    pub fn new(width: i32, height: i32, background: u32) -> Self {
        let width = width.max(0);
        let height = height.max(0);
        Self {
            width,
            height,
            pixels: vec![colorref_to_dib(background); width as usize * height as usize],
        }
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    pub fn height(&self) -> i32 {
        self.height
    }

    /// Raw pixels in DIB order (`0x00RRGGBB`), row-major, top-down.
    pub fn dib_pixels(&self) -> &[u32] {
        &self.pixels
    }

    /// Returns the `COLORREF` at `(x, y)`, or `None` outside the canvas.
    pub fn pixel(&self, x: i32, y: i32) -> Option<u32> {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return None;
        }
        Some(dib_to_colorref(
            self.pixels[(y * self.width + x) as usize],
        ))
    }

    /// Copies `rect` (`[x, y, w, h]`) into a new canvas; pixels outside this
    /// canvas are filled with `fallback`.
    pub fn crop(&self, rect: [i32; 4], fallback: u32) -> Canvas {
        let [x, y, w, h] = rect;
        let mut out = Canvas::new(w, h, fallback);
        for row in 0..out.height {
            let sy = y + row;
            if sy < 0 || sy >= self.height {
                continue;
            }
            for col in 0..out.width {
                let sx = x + col;
                if sx < 0 || sx >= self.width {
                    continue;
                }
                out.pixels[(row * out.width + col) as usize] =
                    self.pixels[(sy * self.width + sx) as usize];
            }
        }
        out
    }

    /// Fills an axis-aligned rectangle without anti-aliasing.
    pub fn fill_rect(&mut self, rect: [i32; 4], color: u32) {
        let dib = colorref_to_dib(color);
        let x0 = rect[0].max(0);
        let y0 = rect[1].max(0);
        let x1 = rect[0].saturating_add(rect[2]).min(self.width);
        let y1 = rect[1].saturating_add(rect[3]).min(self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                self.pixels[(y * self.width + x) as usize] = dib;
            }
        }
    }

    fn blend(&mut self, x: i32, y: i32, color_dib: u32, alpha: f32) {
        if x < 0 || y < 0 || x >= self.width || y >= self.height || !(alpha > 0.0) {
            return;
        }
        let alpha = alpha.min(1.0);
        let index = (y * self.width + x) as usize;
        if alpha >= 0.999 {
            self.pixels[index] = color_dib;
            return;
        }
        let dst = self.pixels[index];
        let channel = |shift: u32| {
            let d = ((dst >> shift) & 0xFF) as f32;
            let s = ((color_dib >> shift) & 0xFF) as f32;
            ((d + (s - d) * alpha).round() as u32).min(255) << shift
        };
        self.pixels[index] = channel(16) | channel(8) | channel(0);
    }

    /// Visits every pixel whose center lies within `bounds` (`[l, t, r, b]`)
    /// and blends the `(coverage, COLORREF)` pair returned by `sample`.
    fn paint(&mut self, bounds: [f32; 4], mut sample: impl FnMut(f32, f32) -> (f32, u32)) {
        let x0 = (bounds[0].floor() as i32).max(0);
        let y0 = (bounds[1].floor() as i32).max(0);
        let x1 = (bounds[2].ceil() as i32).min(self.width);
        let y1 = (bounds[3].ceil() as i32).min(self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                let (coverage, color) = sample(x as f32 + 0.5, y as f32 + 0.5);
                if coverage > 0.0 {
                    self.blend(x, y, colorref_to_dib(color), coverage);
                }
            }
        }
    }

    /// Fills an anti-aliased rounded rectangle given in continuous pixel
    /// edges (`[left, top, right, bottom]`).
    pub fn fill_round_rect_edges(&mut self, edges: [f32; 4], radius: f32, color: u32, alpha: f32) {
        let [left, top, right, bottom] = edges;
        if right <= left || bottom <= top || !(alpha > 0.0) {
            return;
        }
        self.paint([left - 1.0, top - 1.0, right + 1.0, bottom + 1.0], |px, py| {
            let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);
            ((0.5 - sd).clamp(0.0, 1.0) * alpha, color)
        });
    }

    /// Fills an anti-aliased rounded rectangle (`rect` is `[x, y, w, h]`).
    pub fn fill_round_rect(&mut self, rect: [i32; 4], radius: f32, color: u32, alpha: f32) {
        self.fill_round_rect_edges(edges_of(rect), radius, color, alpha);
    }

    /// Fills a rounded rectangle with a top-to-bottom vertical gradient.
    pub fn fill_round_rect_gradient(&mut self, rect: [i32; 4], radius: f32, top_color: u32, bottom_color: u32) {
        let [left, top, right, bottom] = edges_of(rect);
        if right <= left || bottom <= top {
            return;
        }
        let height = (bottom - top).max(1.0);
        self.paint([left - 1.0, top - 1.0, right + 1.0, bottom + 1.0], |px, py| {
            let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);
            let color = colors::mix(top_color, bottom_color, (py - top) / height);
            ((0.5 - sd).clamp(0.0, 1.0), color)
        });
    }

    /// Draws a filled rounded card with a crisp anti-aliased 1 px border.
    pub fn draw_card(&mut self, rect: [i32; 4], radius: f32, fill: u32, border: u32) {
        if rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        self.fill_round_rect(rect, radius, border, 1.0);
        self.fill_round_rect_edges(inset_edges(rect, 1.0), (radius - 1.0).max(0.0), fill, 1.0);
    }

    /// Draws only a 1 px anti-aliased rounded outline in `color`.
    pub fn stroke_round_rect(&mut self, rect: [i32; 4], radius: f32, color: u32, alpha: f32) {
        let [left, top, right, bottom] = edges_of(rect);
        if right <= left || bottom <= top {
            return;
        }
        self.paint([left - 1.0, top - 1.0, right + 1.0, bottom + 1.0], |px, py| {
            let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);
            let outer = (0.5 - sd).clamp(0.0, 1.0);
            let inner = (0.5 - (sd + 1.0)).clamp(0.0, 1.0);
            ((outer - inner).max(0.0) * alpha, color)
        });
    }

    /// Paints a soft drop shadow beneath a rounded rectangle.
    pub fn draw_shadow(&mut self, rect: [i32; 4], radius: f32, offset_y: f32, blur: f32, alpha: f32) {
        let [left, top, right, bottom] = edges_of(rect);
        if right <= left || bottom <= top || blur <= 0.0 {
            return;
        }
        let (top, bottom) = (top + offset_y, bottom + offset_y);
        self.paint(
            [left - blur - 1.0, top - blur - 1.0, right + blur + 1.0, bottom + blur + 1.0],
            |px, py| {
                let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);
                let t = ((blur - sd) / (2.0 * blur)).clamp(0.0, 1.0);
                (t * t * (3.0 - 2.0 * t) * alpha, 0)
            },
        );
    }

    /// Fills an anti-aliased circle.
    pub fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, color: u32, alpha: f32) {
        if !(radius > 0.0) {
            return;
        }
        self.paint(
            [cx - radius - 1.0, cy - radius - 1.0, cx + radius + 1.0, cy + radius + 1.0],
            |px, py| {
                let sd = (px - cx).hypot(py - cy) - radius;
                ((0.5 - sd).clamp(0.0, 1.0) * alpha, color)
            },
        );
    }

    /// Strokes an anti-aliased polyline with round caps and joins.
    pub fn stroke_polyline(&mut self, points: &[(f32, f32)], width: f32, color: u32, alpha: f32) {
        if points.len() < 2 || !(width > 0.0) {
            return;
        }
        let half = width * 0.5;
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for &(x, y) in points {
            bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
        }
        let pad = half + 1.0;
        self.paint(
            [bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad],
            |px, py| {
                let mut nearest = f32::MAX;
                for segment in points.windows(2) {
                    let (ax, ay) = segment[0];
                    let (bx, by) = segment[1];
                    let (ex, ey) = (bx - ax, by - ay);
                    let length_sq = (ex * ex + ey * ey).max(1e-6);
                    let t = (((px - ax) * ex + (py - ay) * ey) / length_sq).clamp(0.0, 1.0);
                    nearest = nearest.min((px - ax - ex * t).hypot(py - ay - ey * t));
                }
                ((half + 0.5 - nearest).clamp(0.0, 1.0) * alpha, color)
            },
        );
    }

    /// Draws the Freefall DropMark inside `rect` (`[x, y, w, h]`) with a
    /// vertical gradient from `top_color` to `bottom_color`.
    pub fn fill_drop_mark(&mut self, rect: [i32; 4], top_color: u32, bottom_color: u32) {
        let [x, y, w, h] = rect;
        if w <= 0 || h <= 0 {
            return;
        }
        let side = w.min(h) as f32;
        let scale = side / DROP_GRID;
        let origin_x = x as f32 + (w as f32 - side) * 0.5;
        let origin_y = y as f32 + (h as f32 - side) * 0.5;
        self.paint([origin_x, origin_y, origin_x + side, origin_y + side], |px, py| {
            let lx = (px - origin_x) / scale;
            let ly = (py - origin_y) / scale;
            let sd = drop_shape_distance(lx, ly) * scale;
            let color = colors::mix(top_color, bottom_color, (ly - 3.0) / 22.0);
            ((0.5 - sd).clamp(0.0, 1.0), color)
        });
    }
}

fn edges_of(rect: [i32; 4]) -> [f32; 4] {
    [
        rect[0] as f32,
        rect[1] as f32,
        rect[0].saturating_add(rect[2]) as f32,
        rect[1].saturating_add(rect[3]) as f32,
    ]
}

fn inset_edges(rect: [i32; 4], inset: f32) -> [f32; 4] {
    let [l, t, r, b] = edges_of(rect);
    [l + inset, t + inset, r - inset, b - inset]
}

/// Visual role of a rounded push button in the Freefall Windows UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonStyle {
    /// Canopy-orange call to action with white text.
    Primary,
    /// Calm elevated dark button.
    Secondary,
    /// Subtle Canopy-tinted button for a suggested but optional action.
    Tinted,
    /// Muted placeholder look for an action that is currently idle.
    Quiet,
    /// Cutaway crimson; only used while something can actually be stopped.
    Danger,
}

/// Fill, border and text colors for a button in the given state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ButtonColors {
    pub fill_top: u32,
    pub fill_bottom: u32,
    pub border: u32,
    pub text: u32,
}

/// Light or dark appearance of the Freefall Windows UI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    /// Resolves an explicit `FREEFALL_THEME`-style override (`light`, `dark`)
    /// or falls back to the system preference (`system`, empty, unknown).
    pub fn from_override(value: Option<&str>, system_prefers_light: bool) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("light") => Self::Light,
            Some("dark") => Self::Dark,
            _ if system_prefers_light => Self::Light,
            _ => Self::Dark,
        }
    }

    pub fn palette(self) -> &'static Palette {
        match self {
            Self::Dark => &Palette::DARK,
            Self::Light => &Palette::LIGHT,
        }
    }
}

/// Neutral surface and text roles for one appearance. Brand accents (Canopy,
/// Hold, Landed, Cutaway) are shared by both palettes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub is_dark: bool,
    pub surface: u32,
    pub panel_border: u32,
    pub card: u32,
    pub card_border: u32,
    pub field: u32,
    pub field_border: u32,
    pub track: u32,
    pub track_border: u32,
    pub segment_active: u32,
    pub segment_active_border: u32,
    pub segment_active_text: u32,
    pub button: u32,
    pub button_border: u32,
    pub button_pressed: u32,
    pub ink: u32,
    pub muted_ink: u32,
    pub caption_ink: u32,
    pub placeholder: u32,
    pub log_ink: u32,
    /// Canopy label on a tinted button; darker on light surfaces for contrast.
    pub canopy_text: u32,
    pub cutaway_text: u32,
}

impl Palette {
    pub const DARK: Palette = Palette {
        is_dark: true,
        surface: colors::SURFACE,
        panel_border: colors::PANEL_BORDER,
        card: colors::CARD,
        card_border: colors::CARD_BORDER,
        field: colors::FIELD,
        field_border: colors::FIELD_BORDER,
        track: colors::TRACK,
        track_border: colors::TRACK_BORDER,
        segment_active: colors::SEGMENT_ACTIVE,
        segment_active_border: colors::SEGMENT_ACTIVE_BORDER,
        segment_active_text: colors::WHITE,
        button: colors::BUTTON,
        button_border: colors::BUTTON_BORDER,
        button_pressed: colors::BUTTON_PRESSED,
        ink: colors::INK,
        muted_ink: colors::MUTED_INK,
        caption_ink: colors::CAPTION_INK,
        placeholder: colors::PLACEHOLDER,
        log_ink: colors::LOG_INK,
        canopy_text: colors::CANOPY_TEXT,
        cutaway_text: colors::CUTAWAY_TEXT,
    };

    /// Fluent-style light appearance: a soft grey window, white cards and
    /// sunken light-grey fields, with near-black ink.
    pub const LIGHT: Palette = Palette {
        is_dark: false,
        surface: colors::rgb(0xF3, 0xF4, 0xF6),
        panel_border: colors::rgb(0xCF, 0xD3, 0xDA),
        card: colors::rgb(0xFF, 0xFF, 0xFF),
        card_border: colors::rgb(0xE2, 0xE5, 0xEA),
        field: colors::rgb(0xF6, 0xF7, 0xF9),
        field_border: colors::rgb(0xD4, 0xD8, 0xDF),
        track: colors::rgb(0xE8, 0xEA, 0xEE),
        track_border: colors::rgb(0xDC, 0xDF, 0xE5),
        segment_active: colors::rgb(0xFF, 0xFF, 0xFF),
        segment_active_border: colors::rgb(0xD2, 0xD6, 0xDD),
        segment_active_text: colors::rgb(0x1B, 0x1D, 0x23),
        button: colors::rgb(0xFF, 0xFF, 0xFF),
        button_border: colors::rgb(0xD2, 0xD6, 0xDD),
        button_pressed: colors::rgb(0xEC, 0xEE, 0xF2),
        ink: colors::rgb(0x1B, 0x1D, 0x23),
        muted_ink: colors::rgb(0x5A, 0x61, 0x6F),
        caption_ink: colors::rgb(0x6B, 0x72, 0x80),
        placeholder: colors::rgb(0x89, 0x8F, 0x9C),
        log_ink: colors::rgb(0x33, 0x38, 0x43),
        canopy_text: colors::rgb(0xC9, 0x45, 0x18),
        cutaway_text: colors::rgb(0xC0, 0x22, 0x44),
    };
}

/// WCAG relative-luminance contrast ratio between two `COLORREF`s.
pub fn contrast_ratio(a: u32, b: u32) -> f32 {
    fn luminance(colorref: u32) -> f32 {
        let (r, g, b) = colors::rgb_tuple(colorref);
        let linear = |c: u8| {
            let c = c as f32 / 255.0;
            if c <= 0.03928 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
    }
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

impl ButtonStyle {
    /// Resolves fill, border and text for this style. `backdrop` is the
    /// surface the button sits on and is used to blend tinted fills.
    pub fn colors(
        self,
        pressed: bool,
        disabled: bool,
        backdrop: u32,
        palette: &Palette,
    ) -> ButtonColors {
        use colors::{mix, CANOPY_DEEP, CANOPY_ORANGE, CANOPY_PRIMARY, CANOPY_PRIMARY_EDGE};
        use colors::{CANOPY_PRIMARY_TOP, CUTAWAY_ACTIVE, WHITE};
        let flat = |fill: u32, border: u32, text: u32| ButtonColors {
            fill_top: fill,
            fill_bottom: fill,
            border,
            text,
        };
        if disabled {
            return flat(
                mix(backdrop, palette.button, 0.6),
                mix(backdrop, palette.button_border, 0.6),
                palette.placeholder,
            );
        }
        match self {
            Self::Primary if pressed => flat(CANOPY_DEEP, CANOPY_DEEP, WHITE),
            Self::Primary => ButtonColors {
                fill_top: CANOPY_PRIMARY_TOP,
                fill_bottom: CANOPY_PRIMARY,
                border: CANOPY_PRIMARY_EDGE,
                text: WHITE,
            },
            Self::Secondary => flat(
                if pressed { palette.button_pressed } else { palette.button },
                palette.button_border,
                palette.ink,
            ),
            Self::Tinted => flat(
                mix(backdrop, CANOPY_ORANGE, if pressed { 0.24 } else { 0.12 }),
                mix(backdrop, CANOPY_ORANGE, 0.42),
                palette.canopy_text,
            ),
            Self::Quiet => flat(
                if pressed {
                    palette.button_pressed
                } else {
                    mix(backdrop, palette.button, 0.55)
                },
                mix(backdrop, palette.button_border, 0.7),
                palette.muted_ink,
            ),
            Self::Danger => flat(
                if pressed { mix(CUTAWAY_ACTIVE, 0, 0.18) } else { CUTAWAY_ACTIVE },
                mix(CUTAWAY_ACTIVE, WHITE, 0.12),
                WHITE,
            ),
        }
    }
}

/// Paints a button body (fill + border) into `canvas` covering `rect`.
pub fn paint_button_body(canvas: &mut Canvas, rect: [i32; 4], radius: f32, palette: ButtonColors) {
    canvas.fill_round_rect(rect, radius, palette.border, 1.0);
    let inner = [rect[0] + 1, rect[1] + 1, rect[2] - 2, rect[3] - 2];
    if palette.fill_top == palette.fill_bottom {
        canvas.fill_round_rect(inner, (radius - 1.0).max(0.0), palette.fill_top, 1.0);
    } else {
        canvas.fill_round_rect_gradient(inner, (radius - 1.0).max(0.0), palette.fill_top, palette.fill_bottom);
    }
}

#[cfg(windows)]
mod windows_theme {
    use std::ffi::c_void;
    use std::mem::{size_of, transmute};
    use std::sync::OnceLock;

    use windows::core::{w, PCSTR, PCWSTR};
    use windows::Win32::Foundation::{COLORREF, HWND, RECT, SIZE};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject,
        DrawTextW, GdiFlush, GetDC, GetTextExtentPoint32W, GetTextFaceW, ReleaseDC, SelectObject,
        SetBkMode, SetTextColor, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CLEARTYPE_QUALITY,
        CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DRAW_TEXT_FORMAT,
        DT_NOPREFIX, FF_DONTCARE, FW_NORMAL, HBITMAP, HDC, HFONT, HGDIOBJ, OUT_DEFAULT_PRECIS,
        SRCCOPY, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    use super::{Canvas, Palette};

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

    type RegGetValueFn = unsafe extern "system" fn(
        isize,
        PCWSTR,
        PCWSTR,
        u32,
        *mut u32,
        *mut c_void,
        *mut u32,
    ) -> i32;

    fn reg_get_value_fn() -> Option<RegGetValueFn> {
        static PROC: OnceLock<Option<usize>> = OnceLock::new();
        let address = *PROC.get_or_init(|| load_proc("advapi32.dll", b"RegGetValueW\0"));
        address.map(|addr| unsafe { transmute::<usize, RegGetValueFn>(addr) })
    }

    /// Reads the Windows "app mode" preference
    /// (`HKCU\...\Themes\Personalize\AppsUseLightTheme`). Missing values mean
    /// dark, which is also the Freefall default.
    pub fn system_prefers_light() -> bool {
        const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as i32 as isize;
        const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
        let Some(get_value) = reg_get_value_fn() else {
            return false;
        };
        let mut value: u32 = 0;
        let mut size = size_of::<u32>() as u32;
        let status = unsafe {
            get_value(
                HKEY_CURRENT_USER,
                w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
                w!("AppsUseLightTheme"),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&mut value as *mut u32).cast(),
                &mut size,
            )
        };
        status == 0 && value != 0
    }

    /// Applies Windows 11 chrome matching `palette` and rounded corners.
    ///
    /// Sets the DWM attributes for immersive dark mode (20), rounded corners
    /// (33), border color (34), caption color (35) and text color (36).
    pub fn apply_win11_chrome(hwnd: HWND, border_colorref: u32, palette: &Palette) {
        if hwnd.0.is_null() {
            return;
        }
        let Some(set_attribute) = dwm_set_window_attribute_fn() else {
            return;
        };
        let dark_mode: i32 = i32::from(palette.is_dark);
        let corner_preference: u32 = DWMWCP_ROUND;
        let caption_color = palette.surface;
        let text_color = palette.ink;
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

    fn create_font_with_face(height: i32, weight: i32, face: PCWSTR) -> HFONT {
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
                face,
            )
        }
    }

    /// Returns `true` when Windows 11's "Segoe UI Variable Text" is installed.
    /// GDI silently substitutes unknown faces, so the actual selected face is
    /// checked once and cached.
    fn segoe_variable_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| unsafe {
            let font = create_font_with_face(-12, FW_NORMAL.0 as i32, w!("Segoe UI Variable Text"));
            if font.0.is_null() {
                return false;
            }
            let screen = GetDC(HWND::default());
            let previous = SelectObject(screen, HGDIOBJ(font.0));
            let mut face = [0u16; 64];
            let copied = GetTextFaceW(screen, Some(&mut face));
            SelectObject(screen, previous);
            let _ = ReleaseDC(HWND::default(), screen);
            let _ = DeleteObject(HGDIOBJ(font.0));
            let end = face.iter().position(|&unit| unit == 0).unwrap_or(copied.max(0) as usize);
            String::from_utf16_lossy(&face[..end]).starts_with("Segoe UI Variable")
        })
    }

    /// Creates the Freefall UI font: Segoe UI Variable Text on Windows 11,
    /// falling back to Segoe UI. `height` follows `CreateFontW` semantics
    /// (negative = character height in pixels). The caller owns the handle.
    pub fn create_ui_font(height: i32, weight: i32) -> HFONT {
        if segoe_variable_available() {
            create_font_with_face(height, weight, w!("Segoe UI Variable Text"))
        } else {
            create_font_with_face(height, weight, w!("Segoe UI"))
        }
    }

    /// Draws `text` into `rect` (`[x, y, w, h]`) with a transparent background.
    ///
    /// # Safety
    /// `hdc` must be a valid device context and `font` a valid font handle.
    pub unsafe fn draw_text(
        hdc: HDC,
        text: &str,
        rect: [i32; 4],
        colorref: u32,
        font: HFONT,
        format: DRAW_TEXT_FORMAT,
    ) {
        if text.is_empty() || rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let previous = SelectObject(hdc, HGDIOBJ(font.0));
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut native = RECT {
            left: rect[0],
            top: rect[1],
            right: rect[0].saturating_add(rect[2]),
            bottom: rect[1].saturating_add(rect[3]),
        };
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, COLORREF(colorref));
        let _ = DrawTextW(hdc, &mut wide, &mut native, format | DT_NOPREFIX);
        SelectObject(hdc, previous);
    }

    /// Measures the single-line width of `text` in pixels.
    ///
    /// # Safety
    /// `hdc` must be a valid device context and `font` a valid font handle.
    pub unsafe fn measure_text(hdc: HDC, text: &str, font: HFONT) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let previous = SelectObject(hdc, HGDIOBJ(font.0));
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = SIZE::default();
        let _ = GetTextExtentPoint32W(hdc, &wide, &mut size);
        SelectObject(hdc, previous);
        size.cx.max(0)
    }

    /// Off-screen 32-bpp DIB section used to composite an anti-aliased
    /// [`Canvas`] plus ClearType GDI text, then blit it in one step without
    /// flicker.
    pub struct DibSurface {
        dc: HDC,
        bitmap: HBITMAP,
        previous: HGDIOBJ,
        bits: *mut u32,
        width: i32,
        height: i32,
    }

    impl DibSurface {
        /// Creates a surface compatible with `reference`.
        ///
        /// # Safety
        /// `reference` must be a valid device context.
        pub unsafe fn new(reference: HDC, width: i32, height: i32) -> Option<Self> {
            if width <= 0 || height <= 0 {
                return None;
            }
            let dc = CreateCompatibleDC(reference);
            if dc.0.is_null() {
                return None;
            }
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width,
                    biHeight: -height,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = match CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, None, 0) {
                Ok(bitmap) if !bits.is_null() => bitmap,
                Ok(bitmap) => {
                    let _ = DeleteObject(HGDIOBJ(bitmap.0));
                    let _ = DeleteDC(dc);
                    return None;
                }
                Err(_) => {
                    let _ = DeleteDC(dc);
                    return None;
                }
            };
            let previous = SelectObject(dc, HGDIOBJ(bitmap.0));
            Some(Self {
                dc,
                bitmap,
                previous,
                bits: bits.cast(),
                width,
                height,
            })
        }

        /// Device context for GDI text drawn on top of the canvas pixels.
        pub fn dc(&self) -> HDC {
            self.dc
        }

        /// Copies canvas pixels into the DIB (top-left aligned).
        ///
        /// # Safety
        /// Must not race with GDI drawing on [`Self::dc`].
        pub unsafe fn upload(&mut self, canvas: &Canvas) {
            let _ = GdiFlush();
            let rows = self.height.min(canvas.height());
            let cols = self.width.min(canvas.width());
            let source = canvas.dib_pixels();
            for row in 0..rows {
                let src = &source[(row * canvas.width()) as usize..][..cols as usize];
                let dst = self.bits.add((row * self.width) as usize);
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, cols as usize);
            }
        }

        /// Blits the whole surface to `target` at `(x, y)`.
        ///
        /// # Safety
        /// `target` must be a valid device context.
        pub unsafe fn present(&self, target: HDC, x: i32, y: i32) {
            let _ = BitBlt(target, x, y, self.width, self.height, self.dc, 0, 0, SRCCOPY);
        }
    }

    impl Drop for DibSurface {
        fn drop(&mut self) {
            unsafe {
                SelectObject(self.dc, self.previous);
                let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
                let _ = DeleteDC(self.dc);
            }
        }
    }

    /// Composites `canvas` and the GDI text painted by `text` off-screen, then
    /// blits the result to `target` at `(x, y)`.
    ///
    /// # Safety
    /// `target` must be a valid device context.
    pub unsafe fn present_canvas(target: HDC, x: i32, y: i32, canvas: &Canvas, text: impl FnOnce(HDC)) {
        let Some(mut surface) = DibSurface::new(target, canvas.width(), canvas.height()) else {
            return;
        };
        surface.upload(canvas);
        text(surface.dc());
        surface.present(target, x, y);
    }
}

#[cfg(windows)]
pub use windows_theme::{
    apply_win11_chrome, create_ui_font, draw_text, measure_text, present_canvas,
    set_exclude_from_capture, system_prefers_light, DibSurface,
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

    fn all_rects(layout: &PopoverLayout) -> Vec<[i32; 4]> {
        let mut rects = vec![
            layout.header,
            layout.status_dot,
            layout.connect_button,
            layout.creds_button,
            layout.ask_card,
            layout.shortcut_hint,
            layout.ask_input,
            layout.send_button,
            layout.stop_button,
            layout.mode_track,
            layout.checkboxes_row,
            layout.drive_consent,
            layout.keep_awake,
            layout.auto_approve,
            layout.voice_card,
            layout.voice_hint,
            layout.voice_toggle,
            layout.voice_profile_combo,
            layout.workspace_card,
            layout.status_badge,
            layout.refresh_button,
            layout.target_combo,
            layout.open_pip_button,
            layout.unpark_button,
            layout.close_pip_button,
            layout.offscreen_hint,
            layout.offscreen_toggle,
            layout.provider_row,
            layout.provider_input,
            layout.activity_log_card,
            layout.activity_log,
        ];
        rects.extend_from_slice(&layout.mode_pills);
        rects
    }

    fn assert_all_inside_panel(layout: &PopoverLayout, width: i32, height: i32) {
        let panel = [0, 0, width.max(0), height.max(0)];
        assert_eq!(layout.panel, panel);
        for rect in all_rects(layout) {
            assert!(rect[2] >= 0 && rect[3] >= 0, "negative size: {rect:?}");
            assert!(
                rect_contains(panel, rect),
                "rect {rect:?} escapes panel {panel:?}"
            );
        }
    }

    fn assert_hierarchy_and_non_overlap(layout: &PopoverLayout) {
        // Top-level bands are pairwise disjoint.
        let top_level = [
            layout.header,
            layout.ask_card,
            layout.mode_track,
            layout.checkboxes_row,
            layout.voice_card,
            layout.workspace_card,
            layout.provider_row,
            layout.activity_log_card,
        ];
        for (i, a) in top_level.iter().enumerate() {
            for b in top_level.iter().skip(i + 1) {
                assert!(!rects_overlap(*a, *b), "top-level overlap: {a:?} vs {b:?}");
            }
        }

        assert_children(
            layout.header,
            &[layout.status_dot, layout.connect_button, layout.creds_button],
        );
        assert_children(
            layout.ask_card,
            &[
                layout.shortcut_hint,
                layout.ask_input,
                layout.send_button,
                layout.stop_button,
            ],
        );
        assert_children(layout.mode_track, &layout.mode_pills);
        assert_children(
            layout.checkboxes_row,
            &[layout.drive_consent, layout.keep_awake, layout.auto_approve],
        );
        assert_children(
            layout.voice_card,
            &[
                layout.voice_hint,
                layout.voice_toggle,
                layout.voice_profile_combo,
            ],
        );
        assert_children(
            layout.workspace_card,
            &[
                layout.status_badge,
                layout.refresh_button,
                layout.target_combo,
                layout.open_pip_button,
                layout.unpark_button,
                layout.close_pip_button,
                layout.offscreen_hint,
                layout.offscreen_toggle,
            ],
        );
        assert_children(layout.provider_row, &[layout.provider_input]);
        assert_children(layout.activity_log_card, &[layout.activity_log]);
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
            BuddyVisualState::from_label("Listening · Mic"),
            BuddyVisualState::Recording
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
            BuddyVisualState::from_label("Recording"),
            BuddyVisualState::Recording
        );
        assert_eq!(
            BuddyVisualState::from_label("Recording..."),
            BuddyVisualState::Recording
        );
        assert_eq!(
            BuddyVisualState::from_label("Transcribing"),
            BuddyVisualState::Transcribing
        );
        assert_eq!(
            BuddyVisualState::from_label("Transcribing..."),
            BuddyVisualState::Transcribing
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
            BuddyVisualState::Recording,
            BuddyVisualState::Transcribing,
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
        assert_eq!(BuddyVisualState::Recording.accent_colorref(), colors::CUTAWAY);
        assert_eq!(BuddyVisualState::Transcribing.accent_colorref(), colors::SKY);
    }

    #[test]
    fn popover_layout_is_clean_at_design_size() {
        let layout = compute_popover_layout(POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_eq!(layout.panel, [0, 0, 440, 752]);
        assert_all_inside_panel(&layout, POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_hierarchy_and_non_overlap(&layout);
        for rect in all_rects(&layout) {
            assert!(
                rect[2] > 0 && rect[3] > 0,
                "collapsed rect at design size: {rect:?}"
            );
        }
    }

    #[test]
    fn voice_strip_is_compact_and_non_overlapping() {
        let layout = compute_popover_layout(POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_eq!(layout.voice_card, [16, 232, 408, 64]);
        assert_eq!(layout.voice_toggle, [28, 262, 108, 28]);
        assert_eq!(layout.voice_profile_combo, [144, 262, 268, 28]);
        assert_eq!(layout.voice_hint, [262, 242, 150, 16]);
        // The strip sits on the same card rhythm as the rest of the panel.
        assert_eq!(
            layout.voice_card[1] - (layout.checkboxes_row[1] + layout.checkboxes_row[3]),
            8
        );
        assert_eq!(
            layout.workspace_card[1] - (layout.voice_card[1] + layout.voice_card[3]),
            12
        );
        assert_eq!(
            layout.panel[3] - (layout.activity_log_card[1] + layout.activity_log_card[3]),
            12
        );
        assert!(!rects_overlap(layout.voice_hint, layout.voice_toggle));
        assert!(!rects_overlap(layout.voice_hint, layout.voice_profile_combo));
        assert!(!rects_overlap(layout.voice_toggle, layout.voice_profile_combo));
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
        let design = compute_popover_layout(POPOVER_WIDTH, POPOVER_HEIGHT);
        assert_eq!(
            PopoverLayout {
                panel: design.panel,
                ..layout
            },
            design
        );
        assert_all_inside_panel(&layout, 800, 900);
        assert_hierarchy_and_non_overlap(&layout);
    }

    #[test]
    fn canvas_round_rect_is_antialiased_and_clears_corners() {
        let background = colors::SURFACE;
        let mut canvas = Canvas::new(40, 24, background);
        canvas.fill_round_rect([0, 0, 40, 24], 10.0, colors::CANOPY_PRIMARY, 1.0);
        // The extreme corner stays the exact backdrop (no dark halo / stair).
        assert_eq!(canvas.pixel(0, 0), Some(background));
        // The center is solid fill.
        assert_eq!(canvas.pixel(20, 12), Some(colors::CANOPY_PRIMARY));
        // Somewhere along the curved edge a pixel is a partial blend, which is
        // what distinguishes AA coverage from a GDI stair-step.
        let blended = (0..10).any(|i| {
            let px = canvas.pixel(i, 2).unwrap();
            px != background && px != colors::CANOPY_PRIMARY
        });
        assert!(blended, "rounded corner must contain anti-aliased pixels");
    }

    #[test]
    fn drop_shape_has_tip_and_bulb() {
        assert!(drop_shape_distance(16.0, 16.0) < -8.0, "bulb center inside");
        assert!(drop_shape_distance(4.6, 4.6) < 0.0, "pointer tip region inside");
        assert!(drop_shape_distance(2.0, 2.0) > 0.0, "outside beyond the tip");
        assert!(drop_shape_distance(26.0, 4.0) > 0.0, "outside the cone");
        // Regression: a triangle SDF that took its sign from the nearest edge
        // only reported this point beyond the upper tangent as inside.
        assert!(drop_shape_distance(24.0, 2.0) > 0.0, "above the upper tangent");
        // The bulb keeps the upstream radius of 9.
        assert!(drop_shape_distance(25.0, 16.0).abs() < 0.05);
    }

    #[test]
    fn both_palettes_keep_text_readable() {
        for palette in [&Palette::DARK, &Palette::LIGHT] {
            for surface in [palette.surface, palette.card, palette.field] {
                assert!(contrast_ratio(palette.ink, surface) >= 7.0, "{palette:?}");
                assert!(contrast_ratio(palette.muted_ink, surface) >= 4.5, "{palette:?}");
                assert!(contrast_ratio(palette.caption_ink, surface) >= 3.0, "{palette:?}");
            }
            let tinted = colors::mix(palette.card, colors::CANOPY_ORANGE, 0.12);
            assert!(contrast_ratio(palette.canopy_text, tinted) >= 3.0, "{palette:?}");
        }
    }

    #[test]
    fn theme_override_wins_over_system_preference() {
        assert_eq!(ThemeMode::from_override(Some("light"), false), ThemeMode::Light);
        assert_eq!(ThemeMode::from_override(Some(" Dark "), true), ThemeMode::Dark);
        assert_eq!(ThemeMode::from_override(Some("system"), true), ThemeMode::Light);
        assert_eq!(ThemeMode::from_override(None, false), ThemeMode::Dark);
    }

    #[test]
    fn dpi_scaled_layout_scales_monotonically_without_overlap() {
        for dpi in [96u32, 120, 144, 192] {
            let layout = compute_popover_layout_for_dpi(dpi);
            assert_eq!(layout.panel[2], scale_px(POPOVER_WIDTH, dpi));
            assert_eq!(layout.panel[3], scale_px(POPOVER_HEIGHT, dpi));
            assert_all_inside_panel(&layout, layout.panel[2], layout.panel[3]);
            assert_hierarchy_and_non_overlap(&layout);
            let pills = two_mode_pills(layout.mode_track, dpi);
            assert!(!rects_overlap(pills[0], pills[1]));
            assert!(pills[0][2] > 0 && pills[1][2] > 0);
            let checks = two_checkbox_rects(layout.checkboxes_row, dpi);
            assert!(!rects_overlap(checks[0], checks[1]));
        }
        assert_eq!(scale_px(-12, 144), -18);
        assert_eq!(scale_px(440, 144), 660);

        // Resizable layout: larger and narrower viewports stay contained with zero overlap.
        for (cw, ch, dpi) in [(720, 1080, 120u32), (400, 640, 96), (900, 1100, 144)] {
            let resized = compute_popover_layout_for_client(cw, ch, dpi);
            let (min_w, min_h) = min_client_size(dpi);
            assert_eq!(resized.panel[2], cw.max(min_w));
            assert_eq!(resized.panel[3], ch.max(min_h));
            assert_eq!(resized.panel[2], scale_px(POPOVER_WIDTH, dpi).max(cw));
            assert_eq!(resized.panel[3], scale_px(POPOVER_HEIGHT, dpi).max(ch));
            assert_all_inside_panel(&resized, resized.panel[2], resized.panel[3]);
            assert_hierarchy_and_non_overlap(&resized);
        }
    }
}
