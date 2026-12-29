//! Freefall overlay engine for Windows 11.
//!
//! The module is split into a platform-independent animation model and a pure
//! premultiplied-BGRA software rasterizer, plus a Windows layered-window host.
//! The non-Windows build provides a small in-memory stub so Linux CI compiles
//! and tests the animation model without Win32.

use std::collections::VecDeque;

use crate::theme::{drop_shape_distance, rounded_rect_distance, DROP_GRID};

/// Visual state of the Freefall Drop companion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayBuddyState {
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

impl OverlayBuddyState {
    #[cfg_attr(not(windows), allow(dead_code))]
    fn default_label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Acting => "Acting",
            Self::Hold => "Hold",
            Self::Error => "Error",
            Self::Landed => "Landed",
            Self::Recording => "Listening · Mic",
            Self::Transcribing => "Transcribing...",
        }
    }
}

/// Maps a human-readable status label (for example a Brain event label) to a
/// companion animation state.
pub fn state_from_label(label: &str) -> OverlayBuddyState {
    let normalized = label.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return OverlayBuddyState::Idle;
    }

    let has_any = |needles: &[&str]| needles.iter().any(|needle| normalized.contains(needle));

    if has_any(&["error", "fail", "disconnect", "denied", "cutaway"]) {
        return OverlayBuddyState::Error;
    }
    if has_any(&["land", "done", "complete", "success", "finished"]) {
        return OverlayBuddyState::Landed;
    }
    if has_any(&["transcrib", "transcri"]) {
        return OverlayBuddyState::Transcribing;
    }
    if has_any(&["recording", "record", "live mic", "mic live"])
        || (normalized.contains("listen") && normalized.contains("mic"))
    {
        return OverlayBuddyState::Recording;
    }
    if has_any(&["hold", "confirm", "approv", "wait"]) {
        return OverlayBuddyState::Hold;
    }
    if has_any(&[
        "think",
        "work",
        "plan",
        "reason",
        "rout",
        "analy",
        "inspect",
    ]) {
        return OverlayBuddyState::Thinking;
    }
    if has_any(&["act", "click", "typ", "driv", "execut", "dictat"]) {
        return OverlayBuddyState::Acting;
    }
    if has_any(&["listen", "observ", "connect", "ready", "watch"]) {
        return OverlayBuddyState::Listening;
    }
    OverlayBuddyState::Idle
}

/// Who authored a HUD speech bubble line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechSpeaker {
    Agent,
    User,
}

fn strip_prefix_ascii_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let head = text.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&text[prefix.len()..])
    } else {
        None
    }
}

/// Splits an optional speaker prefix from HUD speech text.
///
/// `Du:`, `You:` and `Steer:` mark user speech (for example an STT
/// transcript); `Agent:`, `Modell:` and `Model:` mark agent speech.
/// Unprefixed text defaults to the agent speaker.
pub fn parse_speech_speaker(raw: &str) -> (SpeechSpeaker, &str) {
    let trimmed = raw.trim();
    const USER_PREFIXES: [&str; 3] = ["Du:", "You:", "Steer:"];
    const AGENT_PREFIXES: [&str; 3] = ["Agent:", "Modell:", "Model:"];
    for prefix in USER_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_case(trimmed, prefix) {
            return (SpeechSpeaker::User, rest.trim());
        }
    }
    for prefix in AGENT_PREFIXES {
        if let Some(rest) = strip_prefix_ascii_case(trimmed, prefix) {
            return (SpeechSpeaker::Agent, rest.trim());
        }
    }
    (SpeechSpeaker::Agent, trimmed)
}

pub const CANOPY_ORANGE: (u8, u8, u8) = (0xFF, 0x62, 0x33);
pub const HOLD_AMBER: (u8, u8, u8) = (0xF2, 0xA6, 0x00);
pub const CUTAWAY_RED: (u8, u8, u8) = (0xE3, 0x36, 0x5A);
pub const LANDED_GREEN: (u8, u8, u8) = (0x38, 0xC9, 0x8B);
pub const SKY_BLUE: (u8, u8, u8) = (0x5E, 0x9B, 0xFF);
pub const HUD_BACKDROP: (u8, u8, u8) = (0x1D, 0x1F, 0x26);

fn state_color(state: OverlayBuddyState) -> (u8, u8, u8) {
    match state {
        OverlayBuddyState::Idle | OverlayBuddyState::Thinking | OverlayBuddyState::Acting => {
            CANOPY_ORANGE
        }
        OverlayBuddyState::Listening => SKY_BLUE,
        OverlayBuddyState::Hold => HOLD_AMBER,
        OverlayBuddyState::Error => CUTAWAY_RED,
        OverlayBuddyState::Landed => LANDED_GREEN,
        OverlayBuddyState::Recording => CUTAWAY_RED,
        OverlayBuddyState::Transcribing => SKY_BLUE,
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn ink_accent_for_state(state: OverlayBuddyState) -> (u8, u8, u8) {
    match state {
        OverlayBuddyState::Listening => SKY_BLUE,
        OverlayBuddyState::Hold => HOLD_AMBER,
        OverlayBuddyState::Error => CUTAWAY_RED,
        OverlayBuddyState::Landed => LANDED_GREEN,
        OverlayBuddyState::Recording => CUTAWAY_RED,
        OverlayBuddyState::Transcribing => SKY_BLUE,
        OverlayBuddyState::Idle | OverlayBuddyState::Thinking | OverlayBuddyState::Acting => {
            CANOPY_ORANGE
        }
    }
}

const CURSOR_FLIGHT_MS: u64 = 140;
const TRAIL_POINTS_MAX: usize = 10;
const TRAIL_FADE_MS: u64 = 320;
const RIPPLE_DURATION_MS: u64 = 420;
const RIPPLE_START_RADIUS: f32 = 6.0;
const RIPPLE_END_RADIUS: f32 = 36.0;
#[cfg_attr(not(windows), allow(dead_code))]
const INK_FADE_IN_MS: u64 = 80;
#[cfg_attr(not(windows), allow(dead_code))]
const INK_FADE_OUT_MS: u64 = 220;
#[cfg_attr(not(windows), allow(dead_code))]
const THINKING_PERIOD_MS: u64 = 1200;
#[cfg_attr(not(windows), allow(dead_code))]
const RECORDING_PERIOD_MS: u64 = 1000;
#[cfg_attr(not(windows), allow(dead_code))]
const TRANSCRIBING_PERIOD_MS: u64 = 1200;

#[cfg_attr(not(windows), allow(dead_code))]
fn animation_period_ms(state: OverlayBuddyState) -> u64 {
    match state {
        OverlayBuddyState::Thinking => THINKING_PERIOD_MS,
        OverlayBuddyState::Recording => RECORDING_PERIOD_MS,
        OverlayBuddyState::Transcribing => TRANSCRIBING_PERIOD_MS,
        _ => 0,
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn animation_phase(state: OverlayBuddyState, now_ms: u64) -> f32 {
    let period = animation_period_ms(state);
    if period == 0 {
        0.0
    } else {
        (now_ms % period) as f32 / period as f32
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn animation_phase_step(state: OverlayBuddyState, now_ms: u64) -> u8 {
    let period = animation_period_ms(state);
    if period == 0 {
        0
    } else {
        ((now_ms % period) * 30 / period) as u8
    }
}

#[derive(Debug, Clone, Copy)]
struct CursorState {
    from_x: f32,
    from_y: f32,
    to_x: f32,
    to_y: f32,
    start_ms: u64,
    duration_ms: u64,
    expires_ms: u64,
}

impl CursorState {
    fn position_at(&self, now_ms: u64) -> (f32, f32) {
        let elapsed = now_ms.saturating_sub(self.start_ms);
        if self.duration_ms == 0 || elapsed >= self.duration_ms {
            return (self.to_x, self.to_y);
        }
        let t = (elapsed as f32 / self.duration_ms as f32).clamp(0.0, 1.0);
        let eased = 1.0 - (1.0 - t).powi(3);
        (
            self.from_x + (self.to_x - self.from_x) * eased,
            self.from_y + (self.to_y - self.from_y) * eased,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct TrailPoint {
    x: f32,
    y: f32,
    at_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct RippleState {
    x: f32,
    y: f32,
    start_ms: u64,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(windows), allow(dead_code))]
struct InkRectState {
    rect: [i32; 4],
    start_ms: u64,
    expires_ms: u64,
}

#[derive(Debug, Clone)]
struct SpeechState {
    text: String,
    expires_ms: u64,
}

/// Time-based model for the animated companion overlay.
#[derive(Debug, Clone)]
pub struct OverlayAnimator {
    status_label: String,
    buddy_state: OverlayBuddyState,
    metrics: String,
    speech: Option<SpeechState>,
    cursor: Option<CursorState>,
    trail: VecDeque<TrailPoint>,
    ripples: Vec<RippleState>,
    ink_rects: Vec<InkRectState>,
}

impl Default for OverlayAnimator {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayAnimator {
    pub fn new() -> Self {
        Self {
            status_label: "Idle".to_string(),
            buddy_state: OverlayBuddyState::Idle,
            metrics: String::new(),
            speech: None,
            cursor: None,
            trail: VecDeque::with_capacity(TRAIL_POINTS_MAX),
            ripples: Vec::new(),
            ink_rects: Vec::new(),
        }
    }

    /// Requests a flight of the Drop cursor to screen coordinates `x, y`.
    ///
    /// Subsequent moves start from the currently interpolated position, so a
    /// stream of calls forms a smooth curved path instead of teleporting.
    pub fn move_cursor(&mut self, x: i32, y: i32, ttl_ms: u64, now_ms: u64) {
        let target_x = x as f32;
        let target_y = y as f32;
        let previous = if self.is_cursor_visible(now_ms) {
            self.cursor.map(|cursor| cursor.position_at(now_ms))
        } else {
            None
        };

        let (from_x, from_y, duration_ms) = if let Some((px, py)) = previous {
            self.push_trail(px, py, now_ms);
            (px, py, CURSOR_FLIGHT_MS.min(ttl_ms))
        } else {
            (target_x, target_y, 0)
        };

        self.cursor = Some(CursorState {
            from_x,
            from_y,
            to_x: target_x,
            to_y: target_y,
            start_ms: now_ms,
            duration_ms,
            expires_ms: now_ms.saturating_add(ttl_ms),
        });
    }

    /// Starts an expanding Canopy-Orange click ripple at `x, y`.
    pub fn trigger_click(&mut self, x: i32, y: i32, now_ms: u64) {
        self.ripples.push(RippleState {
            x: x as f32,
            y: y as f32,
            start_ms: now_ms,
        });
        if self.ripples.len() > 16 {
            let overflow = self.ripples.len() - 16;
            self.ripples.drain(..overflow);
        }
    }

    /// Activates a temporary rounded inspection highlight around `[x, y, w, h]`.
    pub fn add_ink_rect(&mut self, rect: [i32; 4], ttl_ms: u64, now_ms: u64) {
        if rect[2] <= 0 || rect[3] <= 0 || ttl_ms == 0 {
            return;
        }
        self.ink_rects.push(InkRectState {
            rect,
            start_ms: now_ms,
            expires_ms: now_ms.saturating_add(ttl_ms),
        });
        if self.ink_rects.len() > 8 {
            let overflow = self.ink_rects.len() - 8;
            self.ink_rects.drain(..overflow);
        }
    }

    /// Shows (or clears, when empty) the HUD speech line.
    pub fn set_speech(&mut self, text: String, ttl_ms: u64, now_ms: u64) {
        if text.trim().is_empty() || ttl_ms == 0 {
            self.speech = None;
        } else {
            self.speech = Some(SpeechState {
                text,
                expires_ms: now_ms.saturating_add(ttl_ms),
            });
        }
    }

    pub fn set_status(&mut self, label: String, state: OverlayBuddyState) {
        self.status_label = label;
        self.buddy_state = state;
    }

    pub fn set_metrics(&mut self, metrics: String) {
        self.metrics = metrics;
    }

    /// Advances time-dependent state and reports whether anything still needs
    /// animation ticks. Once this returns `false` the host stops its 60 fps timer.
    pub fn tick(&mut self, now_ms: u64) -> bool {
        if self
            .cursor
            .as_ref()
            .is_some_and(|cursor| now_ms >= cursor.expires_ms)
        {
            self.cursor = None;
        }
        self.trail
            .retain(|point| now_ms < point.at_ms.saturating_add(TRAIL_FADE_MS));
        self.ripples
            .retain(|ripple| now_ms < ripple.start_ms.saturating_add(RIPPLE_DURATION_MS));
        self.ink_rects.retain(|ink| now_ms < ink.expires_ms);
        if self
            .speech
            .as_ref()
            .is_some_and(|speech| now_ms >= speech.expires_ms)
        {
            self.speech = None;
        }

        let moving_position = self.cursor.and_then(|cursor| {
            let elapsed = now_ms.saturating_sub(cursor.start_ms);
            (elapsed < cursor.duration_ms).then(|| cursor.position_at(now_ms))
        });
        if let Some((x, y)) = moving_position {
            self.push_trail(x, y, now_ms);
        }

        self.cursor.is_some()
            || !self.trail.is_empty()
            || !self.ripples.is_empty()
            || !self.ink_rects.is_empty()
            || self.speech.is_some()
            || matches!(
                self.buddy_state,
                OverlayBuddyState::Thinking
                    | OverlayBuddyState::Recording
                    | OverlayBuddyState::Transcribing
            )
    }

    pub fn is_cursor_visible(&self, now_ms: u64) -> bool {
        self.cursor.is_some_and(|cursor| now_ms < cursor.expires_ms)
    }

    /// Current interpolated cursor position, if visible at `now_ms`.
    pub fn cursor_position(&self, now_ms: u64) -> Option<(f32, f32)> {
        let cursor = self.cursor?;
        (now_ms < cursor.expires_ms).then(|| cursor.position_at(now_ms))
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn has_active_trail_or_ripples(&self, now_ms: u64) -> bool {
        self.trail
            .iter()
            .any(|point| now_ms.saturating_sub(point.at_ms) < TRAIL_FADE_MS)
            || self
                .ripples
                .iter()
                .any(|ripple| now_ms.saturating_sub(ripple.start_ms) < RIPPLE_DURATION_MS)
    }

    pub fn status_label(&self) -> &str {
        &self.status_label
    }

    pub fn buddy_state(&self) -> OverlayBuddyState {
        self.buddy_state
    }

    pub fn metrics(&self) -> &str {
        &self.metrics
    }

    pub fn speech_text_at(&self, now_ms: u64) -> Option<&str> {
        let speech = self.speech.as_ref()?;
        (now_ms < speech.expires_ms && !speech.text.trim().is_empty())
            .then_some(speech.text.as_str())
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn active_ink_rect(&self, now_ms: u64) -> Option<([i32; 4], f32)> {
        for ink in self.ink_rects.iter().rev() {
            if now_ms >= ink.expires_ms {
                continue;
            }
            let total = ink.expires_ms.saturating_sub(ink.start_ms).max(1);
            let elapsed = now_ms.saturating_sub(ink.start_ms).min(total);
            let remaining = ink.expires_ms.saturating_sub(now_ms);
            let fade_in_ms = INK_FADE_IN_MS.min(total).max(1);
            let fade_out_ms = INK_FADE_OUT_MS.min(total).max(1);
            let fade_in = if elapsed >= fade_in_ms {
                1.0
            } else {
                elapsed as f32 / fade_in_ms as f32
            };
            let fade_out = if remaining >= fade_out_ms {
                1.0
            } else {
                remaining as f32 / fade_out_ms as f32
            };
            let alpha = fade_in.min(fade_out).clamp(0.0, 1.0);
            return Some((ink.rect, alpha));
        }
        None
    }

    fn push_trail(&mut self, x: f32, y: f32, at_ms: u64) {
        if let Some(last) = self.trail.back_mut() {
            if last.at_ms == at_ms {
                last.x = x;
                last.y = y;
                return;
            }
            if (last.x - x).hypot(last.y - y) < 0.05 {
                return;
            }
        }
        self.trail.push_back(TrailPoint { x, y, at_ms });
        while self.trail.len() > TRAIL_POINTS_MAX {
            self.trail.pop_front();
        }
    }
}

fn cursor_sprite_origin(cursor_x: f32, cursor_y: f32, sprite_size: u32) -> (i32, i32) {
    let tip = 3.0 * (sprite_size as f32 / 28.0);
    (
        (cursor_x - tip).round() as i32,
        (cursor_y - tip).round() as i32,
    )
}

fn pinned_cursor_visual_state(state: OverlayBuddyState) -> OverlayBuddyState {
    match state {
        OverlayBuddyState::Thinking => OverlayBuddyState::Thinking,
        _ => OverlayBuddyState::Acting,
    }
}

/// Overlay cursor sprite must only be drawn when the real OS cursor is hidden;
/// otherwise the user sees two cursors stacked on top of each other.
fn should_draw_overlay_cursor_sprite(os_cursor_hidden: bool) -> bool {
    os_cursor_hidden
}

fn resolve_effective_cursor(
    animator: &OverlayAnimator,
    now_ms: u64,
    pinned_pos: Option<(i32, i32)>,
) -> Option<((f32, f32), OverlayBuddyState, bool)> {
    if let Some(pos) = animator.cursor_position(now_ms) {
        Some((pos, animator.buddy_state(), false))
    } else if let Some((px, py)) = pinned_pos {
        Some((
            (px as f32, py as f32),
            pinned_cursor_visual_state(animator.buddy_state()),
            true,
        ))
    } else {
        None
    }
}

fn compute_effect_bounds_with_cursor(
    animator: &OverlayAnimator,
    now_ms: u64,
    sprite_size: u32,
    cursor_pos: Option<(f32, f32)>,
) -> Option<[i32; 4]> {
    let mut min_x = i64::MAX;
    let mut min_y = i64::MAX;
    let mut max_x = i64::MIN;
    let mut max_y = i64::MIN;
    let mut include = |x0: i64, y0: i64, x1: i64, y1: i64| {
        min_x = min_x.min(x0);
        min_y = min_y.min(y0);
        max_x = max_x.max(x1);
        max_y = max_y.max(y1);
    };

    if let Some((cx, cy)) = cursor_pos {
        let (ox, oy) = cursor_sprite_origin(cx, cy, sprite_size);
        let size = sprite_size as i64;
        include(ox as i64, oy as i64, ox as i64 + size, oy as i64 + size);
    }

    for point in &animator.trail {
        if now_ms.saturating_sub(point.at_ms) >= TRAIL_FADE_MS {
            continue;
        }
        let pad = 10_i64;
        let x = point.x.floor() as i64;
        let y = point.y.floor() as i64;
        include(x - pad, y - pad, x + pad, y + pad);
    }

    for ripple in &animator.ripples {
        if now_ms.saturating_sub(ripple.start_ms) >= RIPPLE_DURATION_MS {
            continue;
        }
        let pad = RIPPLE_END_RADIUS.ceil() as i64 + 4;
        let x = ripple.x.floor() as i64;
        let y = ripple.y.floor() as i64;
        include(x - pad, y - pad, x + pad, y + pad);
    }

    if min_x == i64::MAX {
        return None;
    }

    let min_x = min_x.clamp(i32::MIN as i64 + 1, i32::MAX as i64 - 1) as i32;
    let min_y = min_y.clamp(i32::MIN as i64 + 1, i32::MAX as i64 - 1) as i32;
    let max_x = max_x.clamp(min_x as i64 + 1, i32::MAX as i64) as i32;
    let max_y = max_y.clamp(min_y as i64 + 1, i32::MAX as i64) as i32;
    Some([min_x, min_y, max_x - min_x, max_y - min_y])
}

#[cfg_attr(not(test), allow(dead_code))]
fn place_hud_top_right(work_area: [i32; 4], width: i32, height: i32) -> [i32; 4] {
    const MARGIN: i32 = 8;
    let [left, top, right, bottom] = work_area;
    let max_x = right.saturating_sub(width).saturating_sub(MARGIN);
    let x = max_x.max(left);
    let max_y = bottom.saturating_sub(height);
    let y = top.saturating_add(MARGIN).min(max_y.max(top));
    [x, y, width, height]
}

/// Scales a logical HUD pixel metric by a monitor's DPI scale factor, clamped
/// to sane bounds so 100%, 125%, 150% and 200% monitors share one physical size.
fn scale_hud_i32(logical: i32, scale: f32) -> i32 {
    let clamped = if scale.is_finite() {
        scale.clamp(0.75, 3.0)
    } else {
        1.0
    };
    (logical as f32 * clamped).round().max(1.0) as i32
}

/// Centers the floating Skydive HUD capsule near the top edge of a monitor's
/// work area. Works with negative multi-monitor virtual-desktop origins.
fn place_hud_top_center(work_area: [i32; 4], width: i32, height: i32, scale: f32) -> [i32; 4] {
    let top_margin = scale_hud_i32(12, scale);
    let [left, top, right, bottom] = work_area;
    let mon_w = right.saturating_sub(left);
    let centered_x = left.saturating_add((mon_w.saturating_sub(width)) / 2);
    let max_x = right.saturating_sub(width).max(left);
    let x = centered_x.clamp(left, max_x);
    let max_y = bottom.saturating_sub(height).max(top);
    let y = top.saturating_add(top_margin).min(max_y);
    [x, y, width, height]
}

fn blend_premultiplied_over(dst: &mut [u8], src: [u8; 4]) {
    let src_a = src[3] as u32;
    if src_a == 0 {
        return;
    }
    let inv = 255 - src_a;
    let dst_b = dst[0] as u32;
    let dst_g = dst[1] as u32;
    let dst_r = dst[2] as u32;
    let dst_a = dst[3] as u32;

    let out_a = (src_a * 255 + dst_a * inv + 127) / 255;
    let out_b = ((src[0] as u32 * 255 + dst_b * inv + 127) / 255).min(out_a);
    let out_g = ((src[1] as u32 * 255 + dst_g * inv + 127) / 255).min(out_a);
    let out_r = ((src[2] as u32 * 255 + dst_r * inv + 127) / 255).min(out_a);

    dst[0] = out_b as u8;
    dst[1] = out_g as u8;
    dst[2] = out_r as u8;
    dst[3] = out_a as u8;
}

#[derive(Debug, Clone)]
struct Canvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Canvas {
    fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            pixels: vec![0; len],
        }
    }

    fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }

    fn blend_coverage(&mut self, x: i32, y: i32, rgb: (u8, u8, u8), coverage: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let coverage = if coverage.is_finite() {
            coverage.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let alpha = (coverage * 255.0 + 0.5) as u32;
        if alpha == 0 {
            return;
        }
        let r = ((rgb.0 as u32 * alpha + 127) / 255).min(alpha) as u8;
        let g = ((rgb.1 as u32 * alpha + 127) / 255).min(alpha) as u8;
        let b = ((rgb.2 as u32 * alpha + 127) / 255).min(alpha) as u8;
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        blend_premultiplied_over(&mut self.pixels[idx..idx + 4], [b, g, r, alpha as u8]);
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, rgb: (u8, u8, u8), alpha: f32) {
        if !radius.is_finite() || radius <= 0.0 || !cx.is_finite() || !cy.is_finite() {
            return;
        }
        let x0 = (cx - radius - 1.0).floor().max(0.0) as i32;
        let y0 = (cy - radius - 1.0).floor().max(0.0) as i32;
        let x1 = (cx + radius + 1.0).ceil().min(self.width as f32) as i32;
        let y1 = (cy + radius + 1.0).ceil().min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let distance = (px - cx).hypot(py - cy);
                let coverage = (0.5 + radius - distance).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend_coverage(x, y, rgb, coverage * alpha);
                }
            }
        }
    }

    fn stroke_ring(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        thickness: f32,
        rgb: (u8, u8, u8),
        alpha: f32,
    ) {
        if !radius.is_finite()
            || !thickness.is_finite()
            || radius <= 0.0
            || thickness <= 0.0
            || !cx.is_finite()
            || !cy.is_finite()
        {
            return;
        }
        let outer = radius + thickness * 0.5 + 1.0;
        let x0 = (cx - outer).floor().max(0.0) as i32;
        let y0 = (cy - outer).floor().max(0.0) as i32;
        let x1 = (cx + outer).ceil().min(self.width as f32) as i32;
        let y1 = (cy + outer).ceil().min(self.height as f32) as i32;
        let half_thickness = thickness * 0.5;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let distance = (px - cx).hypot(py - cy);
                let signed = (distance - radius).abs() - half_thickness;
                let coverage = (0.5 - signed).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend_coverage(x, y, rgb, coverage * alpha);
                }
            }
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn fill_rounded_rect(
        &mut self,
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
        radius: f32,
        rgb: (u8, u8, u8),
        alpha: f32,
    ) {
        if right <= left || bottom <= top {
            return;
        }
        let radius = radius
            .max(0.0)
            .min((right - left) * 0.5)
            .min((bottom - top) * 0.5);
        let x0 = (left - 1.0).floor().max(0.0) as i32;
        let y0 = (top - 1.0).floor().max(0.0) as i32;
        let x1 = (right + 1.0).ceil().min(self.width as f32) as i32;
        let y1 = (bottom + 1.0).ceil().min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let sd = rounded_rect_distance(
                    x as f32 + 0.5,
                    y as f32 + 0.5,
                    left,
                    top,
                    right,
                    bottom,
                    radius,
                );
                let coverage = (0.5 - sd).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend_coverage(x, y, rgb, coverage * alpha);
                }
            }
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn stroke_rounded_rect(
        &mut self,
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
        radius: f32,
        thickness: f32,
        rgb: (u8, u8, u8),
        alpha: f32,
    ) {
        if right <= left || bottom <= top || thickness <= 0.0 {
            return;
        }
        let radius = radius
            .max(0.0)
            .min((right - left) * 0.5)
            .min((bottom - top) * 0.5);
        let x0 = (left - 1.0).floor().max(0.0) as i32;
        let y0 = (top - 1.0).floor().max(0.0) as i32;
        let x1 = (right + 1.0).ceil().min(self.width as f32) as i32;
        let y1 = (bottom + 1.0).ceil().min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let sd = rounded_rect_distance(
                    x as f32 + 0.5,
                    y as f32 + 0.5,
                    left,
                    top,
                    right,
                    bottom,
                    radius,
                );
                let outer = (0.5 - sd).clamp(0.0, 1.0);
                let inner = (0.5 - (sd + thickness)).clamp(0.0, 1.0);
                let ring = (outer - inner).max(0.0);
                if ring > 0.0 {
                    self.blend_coverage(x, y, rgb, ring * alpha);
                }
            }
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn stroke_polyline(
        &mut self,
        points: &[(f32, f32)],
        width: f32,
        rgb: (u8, u8, u8),
        alpha: f32,
    ) {
        if points.len() < 2 || !width.is_finite() || width <= 0.0 {
            return;
        }
        let half = width * 0.5;
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for &(x, y) in points {
            if !x.is_finite() || !y.is_finite() {
                return;
            }
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let pad = half + 1.0;
        let x0 = (min_x - pad).floor().max(0.0) as i32;
        let y0 = (min_y - pad).floor().max(0.0) as i32;
        let x1 = (max_x + pad).ceil().min(self.width as f32) as i32;
        let y1 = (max_y + pad).ceil().min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let mut nearest = f32::MAX;
                for segment in points.windows(2) {
                    let (ax, ay) = segment[0];
                    let (bx, by) = segment[1];
                    let (ex, ey) = (bx - ax, by - ay);
                    let length_sq = (ex * ex + ey * ey).max(1e-6);
                    let t = (((px - ax) * ex + (py - ay) * ey) / length_sq).clamp(0.0, 1.0);
                    nearest = nearest.min((px - ax - ex * t).hypot(py - ay - ey * t));
                }
                let coverage = (half + 0.5 - nearest).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend_coverage(x, y, rgb, coverage * alpha);
                }
            }
        }
    }

    /// Sweeps a soft, rounded-rectangle-clipped shimmer band across `left..right`.
    /// Used by the Sky-Blue Transcribing HUD pill without spilling past its AA edge.
    #[cfg_attr(not(windows), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    fn fill_rounded_rect_shimmer(
        &mut self,
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
        radius: f32,
        phase: f32,
        rgb: (u8, u8, u8),
        alpha: f32,
    ) {
        if right <= left || bottom <= top || !(alpha > 0.0) {
            return;
        }
        let width = right - left;
        let phase = if phase.is_finite() {
            phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let radius = radius
            .max(0.0)
            .min(width * 0.5)
            .min((bottom - top) * 0.5);
        let band_center = left + width * phase;
        let band_half = (width * 0.22).clamp(18.0, 56.0);
        let x0 = (left - 1.0).floor().max(0.0) as i32;
        let y0 = (top - 1.0).floor().max(0.0) as i32;
        let x1 = (right + 1.0).ceil().min(self.width as f32) as i32;
        let y1 = (bottom + 1.0).ceil().min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);
                let inside = (0.5 - sd).clamp(0.0, 1.0);
                if inside <= 0.0 {
                    continue;
                }
                let distance = (px - band_center).abs() / band_half;
                if distance >= 1.0 {
                    continue;
                }
                let t = 1.0 - distance;
                let band = t * t * (3.0 - 2.0 * t);
                if band > 0.0 {
                    self.blend_coverage(x, y, rgb, inside * band * alpha);
                }
            }
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn draw_rounded_shadow(
        &mut self,
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
        radius: f32,
        offset_y: f32,
        blur: f32,
        alpha: f32,
    ) {
        if right <= left || bottom <= top || blur <= 0.0 {
            return;
        }
        let radius = radius
            .max(0.0)
            .min((right - left) * 0.5)
            .min((bottom - top) * 0.5);
        let x0 = (left - blur - 1.0).floor().max(0.0) as i32;
        let y0 = (top + offset_y - blur - 1.0).floor().max(0.0) as i32;
        let x1 = (right + blur + 1.0).ceil().min(self.width as f32) as i32;
        let y1 = (bottom + offset_y + blur + 1.0)
            .ceil()
            .min(self.height as f32) as i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let sd = rounded_rect_distance(
                    x as f32 + 0.5,
                    y as f32 + 0.5,
                    left,
                    top + offset_y,
                    right,
                    bottom + offset_y,
                    radius,
                );
                let t = ((blur - sd) / (2.0 * blur)).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                if smooth > 0.0 {
                    self.blend_coverage(x, y, (0, 0, 0), smooth * alpha);
                }
            }
        }
    }
}

/// Center of the Drop bulb on the 28-unit grid (used by the thinking ring).
const DROP_BULB_CENTER: (f32, f32) = (16.0, 16.0);

/// Renders the iconic Freefall Drop cursor as premultiplied BGRA pixels.
///
/// The design lives on a 28x28 logical grid with the sharp pointer tip at
/// (3, 3) and the circular drop head centered at (16, 16) with radius 9. Each
/// output pixel is supersampled 2x2 and anti-aliased with signed-distance
/// coverage. Every output pixel satisfies `b <= a, g <= a, r <= a`.
pub fn render_drop_cursor_bgra(size: u32, state: OverlayBuddyState, shimmer_phase: f32) -> Vec<u8> {
    let mut canvas = Canvas::new(size, size);
    if size == 0 {
        return canvas.into_pixels();
    }

    let scale = size as f32 / DROP_GRID;
    let fill_color = state_color(state);
    // A light sheen toward the tip and a slightly deeper base give the drop
    // volume; the bulb center keeps the exact state color.
    let sheen = mix_rgb(fill_color, (255, 255, 255), 0.22);
    let base = mix_rgb(fill_color, (0, 0, 0), 0.12);
    let outline_width = 1.6_f32;
    let shadow_offset = (0.6_f32, 1.4_f32);
    let shadow_blur = 2.6_f32;
    let phase = if shimmer_phase.is_finite() {
        shimmer_phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let thinking = state == OverlayBuddyState::Thinking;
    let transcribing = state == OverlayBuddyState::Transcribing;
    let recording = state == OverlayBuddyState::Recording;
    let shimmer_ring = thinking || transcribing;
    let recording_pulse = 0.5 + 0.5 * (phase * std::f32::consts::TAU).sin();
    let shimmer_rgb = if transcribing {
        mix_rgb(SKY_BLUE, (255, 255, 255), 0.55)
    } else {
        (255, 255, 255)
    };
    let recording_rgb = mix_rgb(CUTAWAY_RED, CANOPY_ORANGE, recording_pulse);
    let samples: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];

    for py in 0..size {
        for px in 0..size {
            let mut shadow_sum = 0.0_f32;
            let mut shimmer_sum = 0.0_f32;
            let mut recording_halo_sum = 0.0_f32;
            let mut white_sum = 0.0_f32;
            let mut fill_sum = 0.0_f32;

            for (sub_x, sub_y) in samples {
                let lx = (px as f32 + sub_x) / scale;
                let ly = (py as f32 + sub_y) / scale;

                let shadow_sd =
                    drop_shape_distance(lx - shadow_offset.0, ly - shadow_offset.1) * scale;
                let t = ((shadow_blur - shadow_sd) / (2.0 * shadow_blur)).clamp(0.0, 1.0);
                shadow_sum += t * t * (3.0 - 2.0 * t);

                let sd_px = drop_shape_distance(lx, ly) * scale;
                white_sum += (0.5 - sd_px).clamp(0.0, 1.0);
                fill_sum += (0.5 - (sd_px + outline_width * scale)).clamp(0.0, 1.0);

                if shimmer_ring {
                    let dx = lx - DROP_BULB_CENTER.0;
                    let dy = ly - DROP_BULB_CENTER.1;
                    let distance = dx.hypot(dy);
                    let ring_sd = ((distance - 10.8).abs() - 0.35) * scale;
                    let ring_cov = (0.5 - ring_sd).clamp(0.0, 1.0);
                    let angle = dy.atan2(dx);
                    let wave = 0.5 + 0.5 * (angle - phase * std::f32::consts::TAU).cos();
                    let arc = if thinking {
                        0.35 + 0.65 * wave
                    } else {
                        0.15 + 0.85 * wave * wave
                    };
                    shimmer_sum += ring_cov * arc;
                }
                if recording {
                    let dx = lx - DROP_BULB_CENTER.0;
                    let dy = ly - DROP_BULB_CENTER.1;
                    let distance = dx.hypot(dy);
                    let halo_radius = 10.6 + 0.8 * recording_pulse;
                    let halo_sd = ((distance - halo_radius).abs() - 0.55) * scale;
                    let halo_cov = (0.5 - halo_sd).clamp(0.0, 1.0);
                    recording_halo_sum += halo_cov * (0.35 + 0.65 * recording_pulse);
                }
            }

            let shadow_alpha = (shadow_sum * 0.25) * 0.34;
            let shimmer_alpha = (shimmer_sum * 0.25) * 0.45;
            let recording_alpha = (recording_halo_sum * 0.25) * 0.55;
            let white_alpha = white_sum * 0.25;
            let fill_alpha = fill_sum * 0.25;
            let x = px as i32;
            let y = py as i32;
            canvas.blend_coverage(x, y, (0, 0, 0), shadow_alpha);
            if shimmer_ring {
                canvas.blend_coverage(x, y, shimmer_rgb, shimmer_alpha);
            }
            if recording {
                canvas.blend_coverage(x, y, recording_rgb, recording_alpha);
            }
            canvas.blend_coverage(x, y, (255, 255, 255), white_alpha);
            if fill_alpha > 0.0 {
                let lx = (px as f32 + 0.5) / scale;
                let ly = (py as f32 + 0.5) / scale;
                let color = drop_body_color(lx, ly, fill_color, sheen, base);
                canvas.blend_coverage(x, y, color, fill_alpha);
            }
        }
    }

    canvas.into_pixels()
}

/// Diagonal body gradient: sheen toward the tip, the exact state color across
/// the bulb center, and a slightly deeper tone at the lower-right base.
fn drop_body_color(
    lx: f32,
    ly: f32,
    fill: (u8, u8, u8),
    sheen: (u8, u8, u8),
    base: (u8, u8, u8),
) -> (u8, u8, u8) {
    const FLAT_BAND: f32 = 0.18;
    let along = ((lx + ly) - (DROP_BULB_CENTER.0 + DROP_BULB_CENTER.1)) / 18.0;
    if along < -FLAT_BAND {
        mix_rgb(fill, sheen, (-along - FLAT_BAND) / (1.0 - FLAT_BAND))
    } else if along > FLAT_BAND {
        mix_rgb(fill, base, (along - FLAT_BAND) / (1.0 - FLAT_BAND))
    } else {
        fill
    }
}

fn mix_rgb(a: (u8, u8, u8), b: (u8, u8, u8), t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    let lerp = |from: u8, to: u8| (from as f32 + (to as f32 - from as f32) * t).round() as u8;
    (lerp(a.0, b.0), lerp(a.1, b.1), lerp(a.2, b.2))
}

#[cfg_attr(not(windows), allow(dead_code))]
fn composite_bgra(
    dst: &mut [u8],
    dst_width: u32,
    dst_height: u32,
    src: &[u8],
    src_width: u32,
    src_height: u32,
    dst_x: i32,
    dst_y: i32,
) {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return;
    }
    let expected_src = src_width as usize * src_height as usize * 4;
    if src.len() < expected_src {
        return;
    }
    for sy in 0..src_height {
        for sx in 0..src_width {
            let dx = dst_x + sx as i32;
            let dy = dst_y + sy as i32;
            if dx < 0 || dy < 0 || dx >= dst_width as i32 || dy >= dst_height as i32 {
                continue;
            }
            let si = ((sy * src_width + sx) * 4) as usize;
            let src_pixel = [src[si], src[si + 1], src[si + 2], src[si + 3]];
            if src_pixel[3] == 0 {
                continue;
            }
            let di = ((dy as u32 * dst_width + dx as u32) * 4) as usize;
            if di + 4 <= dst.len() {
                blend_premultiplied_over(&mut dst[di..di + 4], src_pixel);
            }
        }
    }
}

/// Renders the fading motion trail and expanding click ripples at `now_ms`.
///
/// `origin_x` and `origin_y` are the desktop coordinates of the buffer's
/// top-left pixel, so negative multi-monitor origins work without translation
/// hacks. Coordinates are continuous desktop points; pixel centers sit at +0.5.
pub fn render_ripple_and_trail_bgra(
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    animator: &OverlayAnimator,
    now_ms: u64,
) -> Vec<u8> {
    let mut canvas = Canvas::new(width, height);
    if width == 0 || height == 0 {
        return canvas.into_pixels();
    }

    let trail_color = state_color(animator.buddy_state);
    for point in &animator.trail {
        let age = now_ms.saturating_sub(point.at_ms);
        if age >= TRAIL_FADE_MS {
            continue;
        }
        let fade = 1.0 - age as f32 / TRAIL_FADE_MS as f32;
        let alpha = fade * fade * 0.55;
        let radius = 2.5 + 4.5 * fade;
        let lx = point.x - origin_x as f32;
        let ly = point.y - origin_y as f32;
        canvas.fill_circle(lx, ly, radius, trail_color, alpha);
    }

    for ripple in &animator.ripples {
        let elapsed = now_ms.saturating_sub(ripple.start_ms);
        if elapsed >= RIPPLE_DURATION_MS {
            continue;
        }
        let t = elapsed as f32 / RIPPLE_DURATION_MS as f32;
        let eased = 1.0 - (1.0 - t).powi(3);
        let radius = RIPPLE_START_RADIUS + (RIPPLE_END_RADIUS - RIPPLE_START_RADIUS) * eased;
        let thickness = (3.4 * (1.0 - t) + 0.7).max(0.7);
        let alpha = ((1.0 - t).powf(1.5) * 0.95).clamp(0.0, 1.0);
        let lx = ripple.x - origin_x as f32;
        let ly = ripple.y - origin_y as f32;
        canvas.stroke_ring(lx, ly, radius, thickness + 3.0, CANOPY_ORANGE, alpha * 0.16);
        canvas.stroke_ring(lx, ly, radius, thickness, CANOPY_ORANGE, alpha);
    }

    canvas.into_pixels()
}

/// Renders a rounded inspection highlight frame with a soft interior tint.
///
/// `w` and `h` describe the target rectangle in pixels; the frame, glow and
/// rounded corners all stay inside the returned buffer.
pub fn render_ink_rect_bgra(w: u32, h: u32, accent_rgb: (u8, u8, u8), alpha_scale: f32) -> Vec<u8> {
    let mut canvas = Canvas::new(w, h);
    if w == 0 || h == 0 {
        return canvas.into_pixels();
    }
    let alpha_scale = if alpha_scale.is_finite() {
        alpha_scale.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if alpha_scale <= 0.0 {
        return canvas.into_pixels();
    }

    let wf = w as f32;
    let hf = h as f32;
    let inset = 1.5_f32.min(wf * 0.25).min(hf * 0.25).max(0.0);
    let left = inset;
    let top = inset;
    let right = wf - inset;
    let bottom = hf - inset;
    let half_w = (right - left) * 0.5;
    let half_h = (bottom - top) * 0.5;
    let radius = 10.0_f32.min(half_w).min(half_h).max(0.0);
    let border = 2.5_f32.min(half_w).min(half_h).max(0.1);

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let sd = rounded_rect_distance(px, py, left, top, right, bottom, radius);

            if sd > 0.0 {
                let glow = (1.0 - sd / 4.0).max(0.0);
                let glow_alpha = glow * glow * 0.30 * alpha_scale;
                if glow_alpha > 0.0 {
                    canvas.blend_coverage(x, y, accent_rgb, glow_alpha);
                }
            }

            let outer_cov = (0.5 - sd).clamp(0.0, 1.0);
            let inner_cov = (0.5 - (sd + border)).clamp(0.0, 1.0);
            let ring_cov = (outer_cov - inner_cov).max(0.0);
            if inner_cov > 0.0 {
                canvas.blend_coverage(x, y, accent_rgb, inner_cov * 0.12 * alpha_scale);
            }
            if ring_cov > 0.0 {
                canvas.blend_coverage(x, y, accent_rgb, ring_cov * 0.95 * alpha_scale);
            }
        }
    }

    canvas.into_pixels()
}

#[cfg(windows)]
mod platform {
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::mpsc::{self, SyncSender};
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::thread::{self, JoinHandle};
    use std::time::Instant;

    use anyhow::{anyhow, bail, ensure, Context, Result};
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        GetLastError, COLORREF, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM, LRESULT,
        POINT, RECT, SIZE, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, DrawTextW, GetDC,
        GetMonitorInfoW, MonitorFromPoint, ReleaseDC, SelectObject, SetBkMode, SetTextColor,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_END_ELLIPSIS,
        DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, FW_SEMIBOLD, HDC,
        HFONT, HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTOPRIMARY, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos,
        GetMessageW, GetSystemMetrics, KillTimer, PostMessageW, PostQuitMessage, RegisterClassExW,
        SetTimer, SetWindowDisplayAffinity, ShowWindow, SystemParametersInfoW, TranslateMessage,
        UpdateLayeredWindow, MSG, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SW_HIDE,
        SW_SHOWNOACTIVATE, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE,
        WM_APP, WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };

    use super::{
        animation_phase, animation_phase_step, composite_bgra, compute_effect_bounds_with_cursor,
        cursor_sprite_origin, ink_accent_for_state, mix_rgb, place_hud_top_center,
        parse_speech_speaker, render_drop_cursor_bgra, render_ink_rect_bgra,
        render_ripple_and_trail_bgra, resolve_effective_cursor, scale_hud_i32,
        should_draw_overlay_cursor_sprite, state_color,
        Canvas, OverlayAnimator, OverlayBuddyState, SpeechSpeaker, CANOPY_ORANGE, CUTAWAY_RED,
        HUD_BACKDROP, SKY_BLUE,
    };

    const WM_APP_WAKE: u32 = WM_APP + 51;
    const WM_APP_DEMO: u32 = WM_APP + 52;
    const WM_APP_SHUTDOWN: u32 = WM_APP + 53;
    const WM_APP_DRIVE_BORDER: u32 = WM_APP + 54;
    const WM_APP_PAUSED: u32 = WM_APP + 55;
    const WM_APP_DRIVE_CURSOR_PINNED: u32 = WM_APP + 56;
    const DRIVE_BORDER_THICKNESS: i32 = 10;
    const TIMER_ANIM_ID: usize = 1;
    const TIMER_INTERVAL_MS: u32 = 16;
    const CURSOR_SPRITE_SIZE: u32 = 56;

    const HUD_CANVAS_W: i32 = 480;
    const HUD_MARGIN: i32 = 10;
    const HUD_PILL_H: i32 = 40;
    const HUD_SPEECH_H: i32 = 48;
    const HUD_GAP: i32 = 5;
    #[cfg(test)]
    const HUD_CANVAS_H_SPEECH: i32 = HUD_MARGIN * 2 + HUD_PILL_H + HUD_GAP + HUD_SPEECH_H;
    const HUD_BORDER: (u8, u8, u8) = (0x3A, 0x3F, 0x4D);
    const HUD_SPEECH_BACKDROP: (u8, u8, u8) = (0x23, 0x26, 0x30);
    const HUD_TEXT_PRIMARY: (u8, u8, u8) = (0xF3, 0xF4, 0xF7);
    const HUD_TEXT_SECONDARY: (u8, u8, u8) = (0xA4, 0xA9, 0xB5);

    struct OverlayShared {
        origin: Instant,
        animator: Mutex<OverlayAnimator>,
        shutdown: AtomicBool,
        hud_hwnd: AtomicIsize,
        paused: AtomicBool,
        drive_cursor_pinned: AtomicBool,
        border_only: bool,
        refresh_count: std::sync::atomic::AtomicU64,
    }

    impl OverlayShared {
        fn new(paused: bool, border_only: bool) -> Self {
            Self {
                origin: Instant::now(),
                animator: Mutex::new(OverlayAnimator::new()),
                shutdown: AtomicBool::new(false),
                hud_hwnd: AtomicIsize::new(0),
                paused: AtomicBool::new(paused),
                drive_cursor_pinned: AtomicBool::new(false),
                border_only,
                refresh_count: std::sync::atomic::AtomicU64::new(0),
            }
        }

        fn now_ms(&self) -> u64 {
            self.origin.elapsed().as_millis().min(u64::MAX as u128) as u64
        }

        fn animator(&self) -> MutexGuard<'_, OverlayAnimator> {
            self.animator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    #[derive(Clone, Copy)]
    struct DemoState {
        start_ms: u64,
        start: (f32, f32),
        control: (f32, f32),
        end: (f32, f32),
        ink_rect: [i32; 4],
        speech_done: bool,
        transcribing_done: bool,
        acting_done: bool,
        ink_done: bool,
        click_done: bool,
        finish_done: bool,
    }

    impl DemoState {
        fn point_at(&self, u: f32) -> (f32, f32) {
            let u = u.clamp(0.0, 1.0);
            let inv = 1.0 - u;
            let x = inv * inv * self.start.0 + 2.0 * inv * u * self.control.0 + u * u * self.end.0;
            let y = inv * inv * self.start.1 + 2.0 * inv * u * self.control.1 + u * u * self.end.1;
            (x, y)
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct HudKey {
        label: String,
        metrics: String,
        state: OverlayBuddyState,
        speech: Option<String>,
        phase_step: u8,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MonitorHudArea {
        rect: [i32; 4],
        scale_pct: u32,
    }

    impl MonitorHudArea {
        fn scale(self) -> f32 {
            (self.scale_pct as f32 / 100.0).clamp(0.75, 3.0)
        }
    }

    struct OverlayThreadUi {
        shared: Arc<OverlayShared>,
        hud_hwnd: HWND,
        extra_hud_hwnds: Vec<HWND>,
        effect_hwnd: HWND,
        ink_hwnd: HWND,
        drive_border_hwnds: Vec<HWND>,
        drive_border_active: bool,
        drive_cursor_pinned: bool,
        os_cursor_hidden: bool,
        last_pinned_effect_key: Option<(i32, i32, OverlayBuddyState, u8)>,
        timer_active: bool,
        hud_visible: bool,
        effect_visible: bool,
        ink_visible: bool,
        last_hud_key: Option<HudKey>,
        last_hud_monitors: Vec<MonitorHudArea>,
        demo: Option<DemoState>,
    }

    impl OverlayThreadUi {
        fn refresh(&mut self) -> Result<()> {
            if self.shared.border_only {
                return Ok(());
            }
            if self.shared.paused.load(Ordering::Acquire) {
                if self.timer_active {
                    unsafe {
                        let _ = KillTimer(self.hud_hwnd, TIMER_ANIM_ID);
                    }
                    self.timer_active = false;
                }
                return Ok(());
            }
            self.shared.refresh_count.fetch_add(1, Ordering::Relaxed);
            let now = self.shared.now_ms();
            if self.demo.is_some() {
                self.advance_demo(now);
            }

            let (animating, snapshot) = {
                let mut animator = self.shared.animator();
                let animating = animator.tick(now);
                (animating, animator.clone())
            };

            if let Err(err) = self.render_effects(&snapshot, now) {
                tracing::warn!("freefall overlay effect render failed: {err:#}");
            }
            if let Err(err) = self.render_ink(&snapshot, now) {
                tracing::warn!("freefall overlay ink render failed: {err:#}");
            }
            if let Err(err) = self.render_hud(&snapshot, now) {
                tracing::warn!("freefall overlay HUD render failed: {err:#}");
            }

            let should_run = animating || self.demo.is_some() || self.drive_cursor_pinned;
            if should_run && !self.timer_active {
                let timer_id =
                    unsafe { SetTimer(self.hud_hwnd, TIMER_ANIM_ID, TIMER_INTERVAL_MS, None) };
                if timer_id != 0 {
                    self.timer_active = true;
                } else {
                    tracing::warn!("freefall overlay SetTimer failed");
                }
            } else if !should_run && self.timer_active {
                unsafe {
                    let _ = KillTimer(self.hud_hwnd, TIMER_ANIM_ID);
                }
                self.timer_active = false;
            }
            Ok(())
        }

        fn set_paused(&mut self, paused: bool) {
            if self.shared.paused.load(Ordering::Acquire) == paused {
                return;
            }
            self.shared.paused.store(paused, Ordering::Release);
            if paused {
                if self.timer_active {
                    unsafe {
                        let _ = KillTimer(self.hud_hwnd, TIMER_ANIM_ID);
                    }
                    self.timer_active = false;
                }
                self.hide_effect_window();
                self.hide_ink_window();
                if self.hud_visible {
                    unsafe {
                        let _ = ShowWindow(self.hud_hwnd, SW_HIDE);
                        for &hwnd in &self.extra_hud_hwnds {
                            if !hwnd.0.is_null() {
                                let _ = ShowWindow(hwnd, SW_HIDE);
                            }
                        }
                    }
                    self.hud_visible = false;
                }
            } else {
                self.last_hud_key = None;
                if let Err(err) = self.refresh() {
                    tracing::warn!("freefall overlay resume refresh failed: {err:#}");
                }
            }
        }

        fn set_drive_cursor_pinned(&mut self, pinned: bool) {
            if self.shared.border_only {
                return;
            }
            self.shared
                .drive_cursor_pinned
                .store(pinned, Ordering::Release);
            if self.drive_cursor_pinned == pinned {
                return;
            }
            self.drive_cursor_pinned = pinned;
            self.last_pinned_effect_key = None;
            if let Err(err) = self.refresh() {
                tracing::warn!("freefall overlay pinned cursor refresh failed: {err:#}");
            }
        }

        fn render_effects(&mut self, snapshot: &OverlayAnimator, now_ms: u64) -> Result<()> {
            let draw_sprite = should_draw_overlay_cursor_sprite(self.os_cursor_hidden);
            let pinned_pos = if draw_sprite
                && self.drive_cursor_pinned
                && !snapshot.is_cursor_visible(now_ms)
            {
                let mut pt = POINT::default();
                unsafe { GetCursorPos(&mut pt).is_ok() }.then_some((pt.x, pt.y))
            } else {
                None
            };
            let effective_cursor = if draw_sprite {
                resolve_effective_cursor(snapshot, now_ms, pinned_pos)
            } else {
                None
            };
            let cursor_pos = effective_cursor.map(|(pos, _, _)| pos);
            let Some([bx, by, bw, bh]) = compute_effect_bounds_with_cursor(
                snapshot,
                now_ms,
                CURSOR_SPRITE_SIZE,
                cursor_pos,
            ) else {
                self.hide_effect_window();
                return Ok(());
            };
            if bw <= 0 || bh <= 0 || (bw as u64).saturating_mul(bh as u64) > 16_000_000 {
                self.hide_effect_window();
                return Ok(());
            }

            let only_pinned = matches!(effective_cursor, Some((_, _, true)))
                && !snapshot.has_active_trail_or_ripples(now_ms);
            if only_pinned {
                if let Some(((cx, cy), vis_state, true)) = effective_cursor {
                    let phase_step = animation_phase_step(vis_state, now_ms);
                    let key = (cx.round() as i32, cy.round() as i32, vis_state, phase_step);
                    if self.effect_visible && self.last_pinned_effect_key == Some(key) {
                        return Ok(());
                    }
                    self.last_pinned_effect_key = Some(key);
                }
            } else {
                self.last_pinned_effect_key = None;
            }

            let width = bw as u32;
            let height = bh as u32;
            let mut pixels = render_ripple_and_trail_bgra(width, height, bx, by, snapshot, now_ms);

            if let Some(((cx, cy), vis_state, _)) = effective_cursor {
                let (ox, oy) = cursor_sprite_origin(cx, cy, CURSOR_SPRITE_SIZE);
                let phase = animation_phase(vis_state, now_ms);
                let sprite = render_drop_cursor_bgra(CURSOR_SPRITE_SIZE, vis_state, phase);
                composite_bgra(
                    &mut pixels,
                    width,
                    height,
                    &sprite,
                    CURSOR_SPRITE_SIZE,
                    CURSOR_SPRITE_SIZE,
                    ox - bx,
                    oy - by,
                );
            }

            unsafe {
                update_layered_bgra(self.effect_hwnd, bx, by, bw, bh, &pixels)?;
                if !self.effect_visible {
                    let _ = ShowWindow(self.effect_hwnd, SW_SHOWNOACTIVATE);
                    self.effect_visible = true;
                }
            }
            Ok(())
        }

        fn render_ink(&mut self, snapshot: &OverlayAnimator, now_ms: u64) -> Result<()> {
            let Some((rect, alpha)) = snapshot.active_ink_rect(now_ms) else {
                self.hide_ink_window();
                return Ok(());
            };
            let [x, y, w, h] = rect;
            if w <= 0 || h <= 0 || (w as u64).saturating_mul(h as u64) > 16_000_000 {
                self.hide_ink_window();
                return Ok(());
            }
            let accent = ink_accent_for_state(snapshot.buddy_state());
            let pixels = render_ink_rect_bgra(w as u32, h as u32, accent, alpha);
            unsafe {
                update_layered_bgra(self.ink_hwnd, x, y, w, h, &pixels)?;
                if !self.ink_visible {
                    let _ = ShowWindow(self.ink_hwnd, SW_SHOWNOACTIVATE);
                    self.ink_visible = true;
                }
            }
            Ok(())
        }

        fn render_hud(&mut self, snapshot: &OverlayAnimator, now_ms: u64) -> Result<()> {
            let speech = snapshot.speech_text_at(now_ms).map(sanitize_single_line);
            let phase_step = animation_phase_step(snapshot.buddy_state(), now_ms);
            let key = HudKey {
                label: snapshot.status_label().to_string(),
                metrics: snapshot.metrics().to_string(),
                state: snapshot.buddy_state(),
                speech: speech.clone(),
                phase_step,
            };
            let monitors = all_monitor_work_areas();
            if self.last_hud_key.as_ref() == Some(&key)
                && self.last_hud_monitors == monitors
                && self.hud_visible
            {
                return Ok(());
            }

            let label = if key.label.trim().is_empty() {
                key.state.default_label().to_string()
            } else {
                key.label.clone()
            };

            let needed_extra = monitors.len().saturating_sub(1);
            if self.extra_hud_hwnds.len() > needed_extra {
                unsafe {
                    for hwnd in self.extra_hud_hwnds.drain(needed_extra..) {
                        if !hwnd.0.is_null() {
                            let _ = DestroyWindow(hwnd);
                        }
                    }
                }
            }
            if self.extra_hud_hwnds.len() < needed_extra {
                if let Ok(module) = unsafe { GetModuleHandleW(None) } {
                    let hinstance: HINSTANCE = module.into();
                    while self.extra_hud_hwnds.len() < needed_extra {
                        match unsafe { create_overlay_window(hinstance, w!("Freefall Overlay HUD")) }
                        {
                            Ok(hwnd) => self.extra_hud_hwnds.push(hwnd),
                            Err(err) => {
                                tracing::warn!(
                                    "failed to create secondary monitor HUD window: {err:#}"
                                );
                                break;
                            }
                        }
                    }
                }
            }

            // Render once per distinct DPI scale across connected monitors so
            // 100%, 125% and 150% 4K monitors all show the exact same crisp physical size.
            let mut rendered_by_scale: std::collections::HashMap<u32, (u32, u32, Vec<u8>)> =
                std::collections::HashMap::new();
            for mon in &monitors {
                rendered_by_scale.entry(mon.scale_pct).or_insert_with(|| {
                    build_hud_pixels(
                        &label,
                        &key.metrics,
                        key.state,
                        speech.as_deref(),
                        now_ms,
                        mon.scale(),
                    )
                });
            }

            let primary_mon = monitors.first().copied().unwrap_or(MonitorHudArea {
                rect: primary_work_area(),
                scale_pct: 100,
            });
            let (pw, ph, p_pixels) = &rendered_by_scale[&primary_mon.scale_pct];
            let [x, y, w, h] = place_hud_top_center(
                primary_mon.rect,
                *pw as i32,
                *ph as i32,
                primary_mon.scale(),
            );
            unsafe {
                update_layered_bgra(self.hud_hwnd, x, y, w, h, p_pixels)?;
                if !self.hud_visible {
                    let _ = ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                }
                for (mon, &extra_hwnd) in monitors.iter().skip(1).zip(self.extra_hud_hwnds.iter()) {
                    if extra_hwnd.0.is_null() {
                        continue;
                    }
                    let (mw, mh, m_pixels) = &rendered_by_scale[&mon.scale_pct];
                    let [ex, ey, ew, eh] =
                        place_hud_top_center(mon.rect, *mw as i32, *mh as i32, mon.scale());
                    if update_layered_bgra(extra_hwnd, ex, ey, ew, eh, m_pixels).is_ok() {
                        let _ = ShowWindow(extra_hwnd, SW_SHOWNOACTIVATE);
                    }
                }
            }
            self.hud_visible = true;
            self.last_hud_key = Some(key);
            self.last_hud_monitors = monitors;
            Ok(())
        }

        fn hide_effect_window(&mut self) {
            self.last_pinned_effect_key = None;
            if self.effect_visible {
                unsafe {
                    let _ = ShowWindow(self.effect_hwnd, SW_HIDE);
                }
                self.effect_visible = false;
            }
        }

        fn hide_ink_window(&mut self) {
            if self.ink_visible {
                unsafe {
                    let _ = ShowWindow(self.ink_hwnd, SW_HIDE);
                }
                self.ink_visible = false;
            }
        }

        fn start_demo(&mut self) {
            if self.shared.border_only {
                return;
            }
            let now = self.shared.now_ms();
            let work = primary_work_area();
            let width = (work[2] - work[0]).max(320);
            let height = (work[3] - work[1]).max(240);
            let cx = work[0] + width / 2;
            let cy = work[1] + height / 2;

            let span_left = (width / 4).clamp(110, 420);
            let span_right = (width / 5).clamp(90, 340);
            let drop_down = (height / 6).clamp(40, 150);
            let lift_up = (height / 10).clamp(30, 90);
            let arc_left = (width / 12).clamp(20, 120);
            let arc_lift = (height / 3).clamp(80, 260);

            let start = (cx as f32 - span_left as f32, cy as f32 + drop_down as f32);
            let end = (cx as f32 + span_right as f32, cy as f32 - lift_up as f32);
            let control = (cx as f32 - arc_left as f32, cy as f32 - arc_lift as f32);
            let ink_w = (width / 4)
                .clamp(200, 420)
                .min(width.saturating_sub(40).max(40));
            let ink_h = (height / 5)
                .clamp(100, 170)
                .min(height.saturating_sub(40).max(40));
            let ink_rect = [cx - ink_w / 2, cy - ink_h / 2, ink_w.max(1), ink_h.max(1)];

            {
                let mut animator = self.shared.animator();
                animator.set_speech(String::new(), 0, now);
                animator.set_status(
                    "Listening · Mic".to_string(),
                    OverlayBuddyState::Recording,
                );
                animator.set_metrics("mic | 60 fps".to_string());
                animator.move_cursor(start.0.round() as i32, start.1.round() as i32, 420, now);
            }
            self.demo = Some(DemoState {
                start_ms: now,
                start,
                control,
                end,
                ink_rect,
                speech_done: false,
                transcribing_done: false,
                acting_done: false,
                ink_done: false,
                click_done: false,
                finish_done: false,
            });
            if let Err(err) = self.refresh() {
                tracing::warn!("freefall overlay demo start failed: {err:#}");
            }
        }

        fn advance_demo(&mut self, now_ms: u64) {
            let Some(mut demo) = self.demo else {
                return;
            };
            let elapsed = now_ms.saturating_sub(demo.start_ms);
            let flight_ms = 760_u64;
            let end_x = demo.end.0.round() as i32;
            let end_y = demo.end.1.round() as i32;

            {
                let mut animator = self.shared.animator();
                if elapsed <= flight_ms {
                    let raw_t = elapsed as f32 / flight_ms as f32;
                    let eased_t = raw_t * raw_t * (3.0 - 2.0 * raw_t);
                    let (px, py) = demo.point_at(eased_t);
                    animator.move_cursor(px.round() as i32, py.round() as i32, 420, now_ms);
                }
                if !demo.speech_done && elapsed >= 420 {
                    animator.set_speech("Ready on Windows 11".to_string(), 1400, now_ms);
                    demo.speech_done = true;
                }
                if !demo.transcribing_done && elapsed >= 560 {
                    animator.set_status(
                        "Transcribing...".to_string(),
                        OverlayBuddyState::Transcribing,
                    );
                    animator.set_metrics("stt | 60 fps".to_string());
                    demo.transcribing_done = true;
                }
                if !demo.acting_done && elapsed >= 780 {
                    animator.set_status("Acting".to_string(), OverlayBuddyState::Acting);
                    animator.set_metrics("drive | 60 fps".to_string());
                    demo.acting_done = true;
                }
                if !demo.ink_done && elapsed >= 840 {
                    animator.add_ink_rect(demo.ink_rect, 760, now_ms);
                    demo.ink_done = true;
                }
                if !demo.click_done && elapsed >= 950 {
                    animator.move_cursor(end_x, end_y, 320, now_ms);
                    animator.trigger_click(end_x, end_y, now_ms);
                    animator.set_status("Landed".to_string(), OverlayBuddyState::Landed);
                    animator.set_metrics("ready | 60 fps".to_string());
                    demo.click_done = true;
                }
                if !demo.finish_done && elapsed >= 1700 {
                    animator.set_status("Idle".to_string(), OverlayBuddyState::Idle);
                    animator.set_metrics(String::new());
                    demo.finish_done = true;
                }
            }

            if demo.finish_done {
                self.demo = None;
            } else {
                self.demo = Some(demo);
            }
        }

        fn set_drive_border(&mut self, active: bool) {
            if self.drive_border_active == active {
                return;
            }
            self.drive_border_active = active;
            self.clear_drive_borders();
            if !active {
                return;
            }
            let displays = crate::platform::displays::cached_display_details()
                .unwrap_or_default();
            let monitors: Vec<([i32; 4], f32)> = if displays.is_empty() {
                let wa = primary_work_area();
                vec![(
                    [wa[0], wa[1], (wa[2] - wa[0]).max(1), (wa[3] - wa[1]).max(1)],
                    1.0,
                )]
            } else {
                displays
                    .iter()
                    .map(|d| {
                        (
                            [d.left, d.top, d.width_px.max(1), d.height_px.max(1)],
                            (d.scale as f32).clamp(0.75, 3.0),
                        )
                    })
                    .collect()
            };
            let hinstance: HINSTANCE = match unsafe { GetModuleHandleW(None) } {
                Ok(m) => m.into(),
                Err(_) => return,
            };
            for ([ml, mt, mw, mh], scale) in monitors {
                let t = scale_hud_i32(DRIVE_BORDER_THICKNESS, scale).max(6);
                // 4 subtle inward-fading Canopy-Orange glow strips per monitor:
                // top, bottom, left, right (0% CPU static layered windows, click-through,
                // excluded from screen capture).
                let edges: [(i32, i32, i32, i32, u8); 4] = [
                    (ml, mt, mw, t, 0),                           // top -> fades down
                    (ml, mt + mh - t, mw, t, 1),                  // bottom -> fades up
                    (ml, mt + t, t, (mh - t * 2).max(1), 2),      // left -> fades right
                    (ml + mw - t, mt + t, t, (mh - t * 2).max(1), 3), // right -> fades left
                ];
                for (ex, ey, ew, eh, dir) in edges {
                    if ew <= 0 || eh <= 0 {
                        continue;
                    }
                    let Ok(hwnd) =
                        (unsafe { create_overlay_window(hinstance, w!("Freefall Drive Border")) })
                    else {
                        continue;
                    };
                    let pixels = build_drive_border_strip_bgra(ew, eh, dir);
                    if unsafe { update_layered_bgra(hwnd, ex, ey, ew, eh, &pixels) }.is_ok() {
                        unsafe {
                            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                        }
                        self.drive_border_hwnds.push(hwnd);
                    } else {
                        unsafe {
                            let _ = DestroyWindow(hwnd);
                        }
                    }
                }
            }
        }

        fn clear_drive_borders(&mut self) {
            unsafe {
                for hwnd in self.drive_border_hwnds.drain(..) {
                    if !hwnd.0.is_null() {
                        let _ = DestroyWindow(hwnd);
                    }
                }
            }
        }

        fn shutdown_windows(&mut self) {
            self.clear_drive_borders();
            self.drive_border_active = false;
            self.drive_cursor_pinned = false;
            self.last_pinned_effect_key = None;
            self.shared
                .drive_cursor_pinned
                .store(false, Ordering::Release);
            unsafe {
                if self.timer_active {
                    let _ = KillTimer(self.hud_hwnd, TIMER_ANIM_ID);
                    self.timer_active = false;
                }
                for hwnd in [self.effect_hwnd, self.ink_hwnd, self.hud_hwnd] {
                    if !hwnd.0.is_null() {
                        let _ = DestroyWindow(hwnd);
                    }
                }
                for hwnd in self.extra_hud_hwnds.drain(..) {
                    if !hwnd.0.is_null() {
                        let _ = DestroyWindow(hwnd);
                    }
                }
            }
            self.hud_hwnd = HWND::default();
            self.effect_hwnd = HWND::default();
            self.ink_hwnd = HWND::default();
            self.hud_visible = false;
            self.effect_visible = false;
            self.ink_visible = false;
            self.last_hud_monitors.clear();
            self.shared.hud_hwnd.store(0, Ordering::SeqCst);
        }
    }

    fn sanitize_single_line(text: &str) -> String {
        text.chars()
            .map(|ch| match ch {
                '\r' | '\n' | '\t' => ' ',
                other => other,
            })
            .collect()
    }

    fn draw_live_mic_glyph(canvas: &mut Canvas, cx: f32, cy: f32, rgb: (u8, u8, u8)) {
        // Capsule, lower cradle arc, stem and foot, all on the SDF canvas so the
        // live-mic indicator stays crisp at 1x/2x scaling.
        canvas.fill_rounded_rect(cx - 2.4, cy - 6.2, cx + 2.4, cy + 1.0, 2.4, rgb, 1.0);
        let radius = 4.3;
        let center_y = cy - 0.6;
        let cradle: Vec<(f32, f32)> = (0..=10)
            .map(|step| {
                let t = step as f32 / 10.0;
                let angle = std::f32::consts::PI * (0.10 + 0.80 * t);
                (cx + radius * angle.cos(), center_y + radius * angle.sin())
            })
            .collect();
        canvas.stroke_polyline(&cradle, 1.4, rgb, 1.0);
        let stem_top = center_y + radius - 0.3;
        canvas.fill_rounded_rect(cx - 0.7, stem_top, cx + 0.7, stem_top + 2.4, 0.7, rgb, 1.0);
        canvas.fill_rounded_rect(
            cx - 2.8,
            stem_top + 1.9,
            cx + 2.8,
            stem_top + 2.9,
            0.5,
            rgb,
            1.0,
        );
    }

    fn build_hud_pixels(
        label: &str,
        metrics: &str,
        state: OverlayBuddyState,
        speech: Option<&str>,
        now_ms: u64,
        scale: f32,
    ) -> (u32, u32, Vec<u8>) {
        let s = if scale.is_finite() {
            scale.clamp(0.75, 3.0)
        } else {
            1.0
        };
        let parsed_speech = speech
            .filter(|text| !text.trim().is_empty())
            .map(parse_speech_speaker);
        let margin = scale_hud_i32(HUD_MARGIN, s);
        let pill_h = scale_hud_i32(HUD_PILL_H, s);
        let speech_h = scale_hud_i32(HUD_SPEECH_H, s);
        let gap = scale_hud_i32(HUD_GAP, s);
        let width = scale_hud_i32(HUD_CANVAS_W, s);
        let height = if parsed_speech.is_some() {
            margin * 2 + pill_h + gap + speech_h
        } else {
            margin * 2 + pill_h
        };
        let mut canvas = Canvas::new(width as u32, height as u32);
        let state_rgb = state_color(state);

        let pill_left = margin as f32;
        let pill_top = margin as f32;
        let pill_right = (width - margin) as f32;
        let pill_bottom = (margin + pill_h) as f32;
        let pill_radius = pill_h as f32 / 2.0;
        canvas.draw_rounded_shadow(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            2.0 * s,
            7.5 * s,
            0.40,
        );
        // Subtle Skydive ambient halo around the top capsule tinted with the active state color.
        canvas.stroke_rounded_rect(
            pill_left - 1.5 * s,
            pill_top - 1.5 * s,
            pill_right + 1.5 * s,
            pill_bottom + 1.5 * s,
            pill_radius + 1.5 * s,
            2.5 * s,
            state_rgb,
            0.16,
        );
        canvas.fill_rounded_rect(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            mix_rgb(HUD_BACKDROP, (0x10, 0x12, 0x18), 0.45),
            0.96,
        );
        canvas.stroke_rounded_rect(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            1.1 * s,
            mix_rgb(HUD_BORDER, state_rgb, 0.35),
            0.94,
        );

        let dot_x = pill_left + 18.0 * s;
        let dot_y = pill_top + pill_h as f32 / 2.0;
        let phase = animation_phase(state, now_ms);
        let pulse = 0.5 + 0.5 * (phase * std::f32::consts::TAU).sin();
        let is_thinking = state == OverlayBuddyState::Thinking;
        let is_recording = state == OverlayBuddyState::Recording;
        let is_transcribing = state == OverlayBuddyState::Transcribing;
        let recording_rgb = mix_rgb(CUTAWAY_RED, CANOPY_ORANGE, 0.25 + 0.55 * pulse);
        let transcribing_pulse = 0.5 + 0.5 * (phase * std::f32::consts::TAU * 2.0).sin();

        if is_transcribing {
            canvas.fill_rounded_rect_shimmer(
                pill_left + s,
                pill_top + s,
                pill_right - s,
                pill_bottom - s,
                pill_radius - s,
                phase,
                SKY_BLUE,
                0.30,
            );
            canvas.stroke_rounded_rect(
                pill_left,
                pill_top,
                pill_right,
                pill_bottom,
                pill_radius,
                1.0 * s,
                SKY_BLUE,
                0.28 + 0.28 * pulse,
            );
        } else if is_recording {
            canvas.stroke_rounded_rect(
                pill_left,
                pill_top,
                pill_right,
                pill_bottom,
                pill_radius,
                1.0 * s,
                recording_rgb,
                0.30 + 0.40 * pulse,
            );
        }

        let (halo_radius, halo_alpha, halo_rgb) = if is_recording {
            ((6.4 + 2.2 * pulse) * s, 0.15 + 0.34 * pulse, recording_rgb)
        } else if is_transcribing {
            (
                (6.2 + 1.6 * transcribing_pulse) * s,
                0.16 + 0.28 * transcribing_pulse,
                SKY_BLUE,
            )
        } else if is_thinking {
            ((6.2 + 1.7 * pulse) * s, 0.16 + 0.30 * pulse, state_rgb)
        } else {
            (6.4 * s, 0.22, state_rgb)
        };
        if is_recording {
            canvas.stroke_ring(
                dot_x,
                dot_y,
                (8.6 + 2.6 * pulse) * s,
                1.2 * s,
                recording_rgb,
                0.30 * (1.0 - 0.55 * pulse),
            );
        } else if is_transcribing {
            canvas.stroke_ring(
                dot_x,
                dot_y,
                (8.2 + 1.8 * transcribing_pulse) * s,
                1.1 * s,
                SKY_BLUE,
                0.24 * (1.0 - 0.5 * transcribing_pulse),
            );
        }
        canvas.fill_circle(dot_x, dot_y, halo_radius, halo_rgb, halo_alpha);
        if is_recording {
            draw_live_mic_glyph(&mut canvas, dot_x, dot_y, recording_rgb);
        } else {
            canvas.fill_circle(dot_x, dot_y, 4.0 * s, state_rgb, 1.0);
        }

        if let Some((speaker, _)) = parsed_speech {
            let speech_left = margin as f32;
            let speech_top = (margin + pill_h + gap) as f32;
            let speech_right = (width - margin) as f32;
            let speech_bottom = speech_top + speech_h as f32;
            let speech_radius = 12.0 * s;
            let accent_rgb = match speaker {
                SpeechSpeaker::User => SKY_BLUE,
                SpeechSpeaker::Agent => CANOPY_ORANGE,
            };
            canvas.draw_rounded_shadow(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                2.0 * s,
                5.5 * s,
                0.32,
            );
            canvas.fill_rounded_rect(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                HUD_SPEECH_BACKDROP,
                0.96,
            );
            canvas.stroke_rounded_rect(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                1.0 * s,
                mix_rgb(HUD_BORDER, accent_rgb, 0.25),
                0.90,
            );
            let bar_left = speech_left + 10.0 * s;
            let bar_top = speech_top + 8.0 * s;
            let bar_right = bar_left + 3.0 * s;
            let bar_bottom = speech_bottom - 8.0 * s;
            canvas.fill_rounded_rect(
                bar_left, bar_top, bar_right, bar_bottom, 1.5 * s, accent_rgb, 0.95,
            );
            let badge_cx = speech_left + 27.0 * s;
            let badge_cy = speech_top + speech_h as f32 / 2.0;
            canvas.fill_circle(badge_cx, badge_cy, 9.0 * s, accent_rgb, 1.0);
            match speaker {
                SpeechSpeaker::User => {
                    draw_live_mic_glyph(&mut canvas, badge_cx, badge_cy, HUD_TEXT_PRIMARY);
                }
                SpeechSpeaker::Agent => {
                    canvas.fill_circle(badge_cx, badge_cy - 2.3 * s, 2.6 * s, HUD_TEXT_PRIMARY, 1.0);
                    canvas.fill_rounded_rect(
                        badge_cx - 4.0 * s,
                        badge_cy + 1.2 * s,
                        badge_cx + 4.0 * s,
                        badge_cy + 5.2 * s,
                        2.0 * s,
                        HUD_TEXT_PRIMARY,
                        1.0,
                    );
                }
            }
        }

        let mut pixels = canvas.into_pixels();
        if let Err(err) =
            unsafe { draw_hud_text(&mut pixels, width, height, label, metrics, parsed_speech, s) }
        {
            tracing::warn!("freefall overlay HUD text rendering failed: {err:#}");
        }
        (width as u32, height as u32, pixels)
    }

    fn colorref(rgb: (u8, u8, u8)) -> COLORREF {
        COLORREF((rgb.2 as u32) | ((rgb.1 as u32) << 8) | ((rgb.0 as u32) << 16))
    }

    unsafe fn create_hud_font(height: i32, weight: i32) -> HFONT {
        crate::theme::create_ui_font(height, weight)
    }

    unsafe fn draw_gdi_text(
        hdc: HDC,
        text: &str,
        rect: RECT,
        rgb: (u8, u8, u8),
        font: HFONT,
        align: DRAW_TEXT_FORMAT,
    ) {
        if text.is_empty() || font.0.is_null() {
            return;
        }
        let old_font = SelectObject(hdc, HGDIOBJ(font.0));
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut text_rect = rect;
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, colorref(rgb));
        let _ = DrawTextW(
            hdc,
            &mut wide,
            &mut text_rect,
            align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS,
        );
        SelectObject(hdc, old_font);
    }

    unsafe fn draw_gdi_wrapped_text(
        hdc: HDC,
        text: &str,
        rect: RECT,
        rgb: (u8, u8, u8),
        font: HFONT,
    ) {
        if text.is_empty() || font.0.is_null() {
            return;
        }
        let old_font = SelectObject(hdc, HGDIOBJ(font.0));
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        let mut text_rect = rect;
        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, colorref(rgb));
        let _ = DrawTextW(
            hdc,
            &mut wide,
            &mut text_rect,
            DT_LEFT | DT_WORDBREAK | DT_NOPREFIX | DT_END_ELLIPSIS,
        );
        SelectObject(hdc, old_font);
    }

    unsafe fn draw_hud_text(
        pixels: &mut [u8],
        width: i32,
        height: i32,
        label: &str,
        metrics: &str,
        speech: Option<(SpeechSpeaker, &str)>,
        scale: f32,
    ) -> Result<()> {
        ensure!(width > 0 && height > 0, "invalid HUD dimensions");
        let expected_len = width as usize * height as usize * 4;
        ensure!(pixels.len() >= expected_len, "HUD buffer too small");
        let shape_alpha: Vec<u8> = pixels.chunks_exact(4).map(|pixel| pixel[3]).collect();

        let screen_dc = GetDC(HWND::default());
        if screen_dc.0.is_null() {
            bail!("GetDC(NULL) returned null");
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.0.is_null() {
            let _ = ReleaseDC(HWND::default(), screen_dc);
            bail!("CreateCompatibleDC failed");
        }

        let bmi = BITMAPINFO {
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
        let mut bits: *mut c_void = ptr::null_mut();
        let hbmp = match CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bitmap) => bitmap,
            Err(err) => {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(HWND::default(), screen_dc);
                return Err(err.into());
            }
        };
        if bits.is_null() {
            let _ = DeleteObject(HGDIOBJ(hbmp.0));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(HWND::default(), screen_dc);
            bail!("CreateDIBSection returned null bits");
        }

        let old_bitmap = SelectObject(mem_dc, hbmp);
        ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u8>(), expected_len);

        let label_font = create_hud_font(-scale_hud_i32(14, scale), FW_SEMIBOLD.0 as i32);
        let metrics_font = create_hud_font(-scale_hud_i32(11, scale), 400);
        let speech_font = create_hud_font(-scale_hud_i32(12, scale), 400);

        let pill_top = scale_hud_i32(HUD_MARGIN, scale);
        let pill_bottom = pill_top + scale_hud_i32(HUD_PILL_H, scale);
        let text_left = scale_hud_i32(42, scale);
        let text_right = width - scale_hud_i32(22, scale);
        let split_x = scale_hud_i32(268, scale);

        if !metrics.is_empty() {
            draw_gdi_text(
                mem_dc,
                label,
                RECT {
                    left: text_left,
                    top: pill_top,
                    right: split_x,
                    bottom: pill_bottom,
                },
                HUD_TEXT_PRIMARY,
                label_font,
                DT_LEFT,
            );
            draw_gdi_text(
                mem_dc,
                metrics,
                RECT {
                    left: split_x + scale_hud_i32(4, scale),
                    top: pill_top,
                    right: text_right,
                    bottom: pill_bottom,
                },
                HUD_TEXT_SECONDARY,
                metrics_font,
                DT_RIGHT,
            );
        } else {
            draw_gdi_text(
                mem_dc,
                label,
                RECT {
                    left: text_left,
                    top: pill_top,
                    right: text_right,
                    bottom: pill_bottom,
                },
                HUD_TEXT_PRIMARY,
                label_font,
                DT_LEFT,
            );
        }

        if let Some((_speaker, body)) = speech {
            if !body.is_empty() {
                let speech_top = pill_bottom + scale_hud_i32(HUD_GAP + 6, scale);
                let speech_bottom =
                    pill_bottom + scale_hud_i32(HUD_GAP + HUD_SPEECH_H - 6, scale);
                draw_gdi_wrapped_text(
                    mem_dc,
                    body,
                    RECT {
                        left: scale_hud_i32(56, scale),
                        top: speech_top,
                        right: text_right,
                        bottom: speech_bottom,
                    },
                    HUD_TEXT_PRIMARY,
                    speech_font,
                );
            }
        }

        ptr::copy_nonoverlapping(
            bits.cast::<u8>() as *const u8,
            pixels.as_mut_ptr(),
            expected_len,
        );
        SelectObject(mem_dc, old_bitmap);
        for font in [label_font, metrics_font, speech_font] {
            if !font.0.is_null() {
                let _ = DeleteObject(HGDIOBJ(font.0));
            }
        }
        let _ = DeleteObject(HGDIOBJ(hbmp.0));
        let _ = DeleteDC(mem_dc);
        let _ = ReleaseDC(HWND::default(), screen_dc);

        for (pixel, &alpha) in pixels.chunks_exact_mut(4).zip(shape_alpha.iter()) {
            pixel[3] = alpha;
            pixel[0] = pixel[0].min(alpha);
            pixel[1] = pixel[1].min(alpha);
            pixel[2] = pixel[2].min(alpha);
        }
        Ok(())
    }

    fn capture_exclusion_disabled() -> bool {
        std::env::var("FREEFALL_OVERLAY_ALLOW_CAPTURE").as_deref() == Ok("1")
    }

    unsafe fn exclude_from_capture(hwnd: HWND) {
        if capture_exclusion_disabled() {
            return;
        }
        // WDA_EXCLUDEFROMCAPTURE (0x00000011) keeps the overlay out of DXGI/WGC
        // desktop captures, PrintWindow, and Dexter pointer frames.
        if let Err(err) = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) {
            tracing::warn!(
                "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed for overlay window: {err}"
            );
        }
    }

    fn all_monitor_work_areas() -> Vec<MonitorHudArea> {
        let displays = crate::platform::displays::cached_display_details().unwrap_or_default();
        if displays.is_empty() {
            return vec![MonitorHudArea {
                rect: primary_work_area(),
                scale_pct: 100,
            }];
        }
        let mut areas = Vec::with_capacity(displays.len());
        for d in displays.iter() {
            let right = d.left.saturating_add(d.width_px.max(1));
            let bottom = d.top.saturating_add(d.height_px.max(1));
            let scale_pct = ((d.scale as f32).clamp(0.75, 3.0) * 100.0).round() as u32;
            areas.push(MonitorHudArea {
                rect: [d.left, d.top, right, bottom],
                scale_pct,
            });
        }
        areas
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

    unsafe fn update_layered_bgra(
        hwnd: HWND,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        pixels: &[u8],
    ) -> Result<()> {
        ensure!(width > 0 && height > 0, "invalid layered window size");
        let expected_len = width as usize * height as usize * 4;
        ensure!(
            pixels.len() >= expected_len,
            "layered window buffer too small"
        );

        let screen_dc = GetDC(HWND::default());
        ensure!(!screen_dc.0.is_null(), "GetDC(NULL) returned null");
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.0.is_null() {
            let _ = ReleaseDC(HWND::default(), screen_dc);
            bail!("CreateCompatibleDC failed");
        }

        let bmi = BITMAPINFO {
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
        let mut bits: *mut c_void = ptr::null_mut();
        let hbmp = match CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bitmap) => bitmap,
            Err(err) => {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(HWND::default(), screen_dc);
                return Err(err.into());
            }
        };
        if bits.is_null() {
            let _ = DeleteObject(HGDIOBJ(hbmp.0));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(HWND::default(), screen_dc);
            bail!("CreateDIBSection returned null bits");
        }

        ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u8>(), expected_len);
        let old_bitmap = SelectObject(mem_dc, hbmp);
        let dst_point = POINT { x, y };
        let size = SIZE {
            cx: width,
            cy: height,
        };
        let src_point = POINT { x: 0, y: 0 };
        let blend = windows::Win32::Graphics::Gdi::BLENDFUNCTION {
            BlendOp: windows::Win32::Graphics::Gdi::AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: windows::Win32::Graphics::Gdi::AC_SRC_ALPHA as u8,
        };
        let result = UpdateLayeredWindow(
            hwnd,
            screen_dc,
            Some(&dst_point),
            Some(&size),
            mem_dc,
            Some(&src_point),
            COLORREF(0),
            Some(&blend),
            ULW_ALPHA,
        );

        SelectObject(mem_dc, old_bitmap);
        let _ = DeleteObject(HGDIOBJ(hbmp.0));
        let _ = DeleteDC(mem_dc);
        let _ = ReleaseDC(HWND::default(), screen_dc);
        result?;
        Ok(())
    }

    unsafe fn register_overlay_class(hinstance: HINSTANCE) -> Result<()> {
        let window_class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinstance,
            lpszClassName: w!("FreefallOverlayLayerClass"),
            ..Default::default()
        };
        let atom = RegisterClassExW(&window_class);
        if atom == 0 {
            let err = GetLastError();
            if err != ERROR_CLASS_ALREADY_EXISTS {
                bail!("RegisterClassExW failed: {err:?}");
            }
        }
        Ok(())
    }

    unsafe fn create_overlay_window(hinstance: HINSTANCE, title: PCWSTR) -> Result<HWND> {
        let ex_style =
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
        let hwnd = CreateWindowExW(
            ex_style,
            w!("FreefallOverlayLayerClass"),
            title,
            WS_POPUP,
            0,
            0,
            1,
            1,
            None,
            None,
            hinstance,
            None,
        )
        .context("CreateWindowExW failed for Freefall overlay window")?;
        exclude_from_capture(hwnd);
        Ok(hwnd)
    }

    fn build_drive_border_strip_bgra(width: i32, height: i32, dir: u8) -> Vec<u8> {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        let mut pixels = vec![0u8; w * h * 4];
        let (cr, cg, cb) = CANOPY_ORANGE;
        // Soft inward-fading orange edge glow (~78% alpha on the outer pixel down to ~12%).
        let span = if dir <= 1 { h } else { w }.max(1);
        for y in 0..h {
            for x in 0..w {
                let dist = match dir {
                    0 => y,
                    1 => h - 1 - y,
                    2 => x,
                    _ => w - 1 - x,
                };
                let t = (1.0 - (dist as f32 / span as f32)).clamp(0.0, 1.0);
                // Smooth Skydive-style ambient inward fade all the way to 0 alpha
                // so there is no hard inner step line on any monitor.
                let alpha = (0.74 * t.powf(2.3) * 255.0).round().clamp(0.0, 210.0) as u32;
                let r = ((cr as u32 * alpha + 127) / 255).min(alpha) as u8;
                let g = ((cg as u32 * alpha + 127) / 255).min(alpha) as u8;
                let b = ((cb as u32 * alpha + 127) / 255).min(alpha) as u8;
                let idx = (y * w + x) * 4;
                pixels[idx] = b;
                pixels[idx + 1] = g;
                pixels[idx + 2] = r;
                pixels[idx + 3] = alpha as u8;
            }
        }
        pixels
    }

    unsafe fn create_thread_ui(shared: Arc<OverlayShared>) -> Result<OverlayThreadUi> {
        let hinstance: HINSTANCE = GetModuleHandleW(None)
            .context("GetModuleHandleW failed")?
            .into();
        register_overlay_class(hinstance)?;

        let hud_hwnd = create_overlay_window(hinstance, w!("Freefall Overlay HUD"))?;
        let (effect_hwnd, ink_hwnd) = if shared.border_only {
            (HWND::default(), HWND::default())
        } else {
            let effect_hwnd = match create_overlay_window(hinstance, w!("Freefall Overlay Cursor")) {
                Ok(hwnd) => hwnd,
                Err(err) => {
                    let _ = DestroyWindow(hud_hwnd);
                    return Err(err);
                }
            };
            let ink_hwnd = match create_overlay_window(hinstance, w!("Freefall Overlay Ink")) {
                Ok(hwnd) => hwnd,
                Err(err) => {
                    let _ = DestroyWindow(effect_hwnd);
                    let _ = DestroyWindow(hud_hwnd);
                    return Err(err);
                }
            };
            (effect_hwnd, ink_hwnd)
        };

        Ok(OverlayThreadUi {
            shared,
            hud_hwnd,
            extra_hud_hwnds: Vec::new(),
            effect_hwnd,
            ink_hwnd,
            drive_border_hwnds: Vec::new(),
            drive_border_active: false,
            drive_cursor_pinned: false,
            os_cursor_hidden: false,
            last_pinned_effect_key: None,
            timer_active: false,
            hud_visible: false,
            effect_visible: false,
            ink_visible: false,
            last_hud_key: None,
            last_hud_monitors: Vec::new(),
            demo: None,
        })
    }

    thread_local! {
        static OVERLAY_THREAD_UI: RefCell<Option<OverlayThreadUi>> = RefCell::new(None);
    }

    fn with_thread_ui<R>(f: impl FnOnce(&mut OverlayThreadUi) -> R) -> Option<R> {
        OVERLAY_THREAD_UI.with(|slot| {
            let Ok(mut guard) = slot.try_borrow_mut() else {
                // Win32 can synchronously re-enter overlay_wnd_proc (for example
                // WM_DPICHANGED fired inside UpdateLayeredWindow when a multi-DPI
                // Drive border strip moves to another monitor). Never panic across
                // the extern "system" WndProc boundary.
                return None;
            };
            guard.as_mut().map(f)
        })
    }

    unsafe extern "system" fn overlay_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_APP_WAKE => {
                let _ = with_thread_ui(|ui| {
                    if let Err(err) = ui.refresh() {
                        tracing::warn!("freefall overlay refresh failed: {err:#}");
                    }
                });
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == TIMER_ANIM_ID => {
                let _ = with_thread_ui(|ui| {
                    if let Err(err) = ui.refresh() {
                        tracing::warn!("freefall overlay timer refresh failed: {err:#}");
                    }
                });
                LRESULT(0)
            }
            WM_APP_DEMO => {
                let _ = with_thread_ui(|ui| ui.start_demo());
                LRESULT(0)
            }
            WM_APP_DRIVE_BORDER => {
                let active = wparam.0 != 0;
                let _ = with_thread_ui(|ui| ui.set_drive_border(active));
                LRESULT(0)
            }
            WM_APP_PAUSED => {
                let paused = wparam.0 != 0;
                let _ = with_thread_ui(|ui| ui.set_paused(paused));
                LRESULT(0)
            }
            WM_APP_DRIVE_CURSOR_PINNED => {
                let pinned = wparam.0 != 0;
                let _ = with_thread_ui(|ui| ui.set_drive_cursor_pinned(pinned));
                LRESULT(0)
            }
            0x007E => {
                // WM_DISPLAYCHANGE: invalidate display cache and schedule an
                // asynchronous refresh so we never re-enter RefCell inside a
                // synchronous Win32 callback.
                crate::platform::displays::invalidate_display_cache();
                let _ = PostMessageW(hwnd, WM_APP_WAKE, WPARAM(0), LPARAM(0));
                LRESULT(0)
            }
            0x02E0 => {
                // WM_DPICHANGED: moving a Drive border strip onto a different-DPI
                // monitor fires this synchronously inside UpdateLayeredWindow.
                // Only refresh asynchronously when we are not already inside a
                // thread-UI borrow.
                let reentrant = OVERLAY_THREAD_UI.with(|slot| slot.try_borrow_mut().is_err());
                if !reentrant {
                    crate::platform::displays::invalidate_display_cache();
                    let _ = PostMessageW(hwnd, WM_APP_WAKE, WPARAM(0), LPARAM(0));
                }
                LRESULT(0)
            }
            WM_APP_SHUTDOWN => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn overlay_thread_main(shared: Arc<OverlayShared>, ready_tx: SyncSender<Result<(), String>>) {
        let _ = crate::platform::dpi::ensure_per_monitor_dpi_aware();
        let _ = crate::platform::dpi::ensure_thread_per_monitor_dpi_aware();
        crate::platform::displays::invalidate_display_cache();
        let mut ui = match unsafe { create_thread_ui(Arc::clone(&shared)) } {
            Ok(ui) => ui,
            Err(err) => {
                let _ = ready_tx.send(Err(format!("{err:#}")));
                return;
            }
        };
        if !shared.border_only {
            if let Err(err) = ui.refresh() {
                tracing::warn!("initial freefall overlay render failed: {err:#}");
            }
        }
        let hud_raw = ui.hud_hwnd.0 as isize;
        shared.hud_hwnd.store(hud_raw, Ordering::SeqCst);
        OVERLAY_THREAD_UI.with(|slot| {
            *slot.borrow_mut() = Some(ui);
        });
        let _ = ready_tx.send(Ok(()));

        let mut msg = MSG::default();
        loop {
            let ret = unsafe { GetMessageW(&mut msg, HWND::default(), 0, 0) };
            if ret.0 <= 0 {
                break;
            }
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        OVERLAY_THREAD_UI.with(|slot| {
            if let Some(mut ui) = slot.borrow_mut().take() {
                ui.shutdown_windows();
            }
        });
        shared.hud_hwnd.store(0, Ordering::SeqCst);
    }

    /// Windows layered-window overlay host.
    pub struct OverlayManager {
        shared: Arc<OverlayShared>,
        thread: Mutex<Option<JoinHandle<()>>>,
        enabled: bool,
    }

    impl OverlayManager {
        pub fn new(enabled: bool) -> Result<Self> {
            Self::with_options(enabled, false, false)
        }

        pub fn with_paused(enabled: bool, paused: bool) -> Result<Self> {
            Self::with_options(enabled, paused, false)
        }

        /// Creates an overlay host that renders only the Canopy-Orange Drive edge
        /// border on demand, leaving the HUD buddy pill, ghost cursor and ink layers
        /// completely hidden with zero animation timer overhead.
        pub fn new_border_only(enabled: bool) -> Result<Self> {
            Self::with_options(enabled, false, true)
        }

        fn with_options(enabled: bool, paused: bool, border_only: bool) -> Result<Self> {
            if !enabled {
                return Ok(Self {
                    shared: Arc::new(OverlayShared::new(paused, border_only)),
                    thread: Mutex::new(None),
                    enabled: false,
                });
            }

            let shared = Arc::new(OverlayShared::new(paused, border_only));
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let thread_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name("freefall-overlay".to_string())
                .spawn(move || overlay_thread_main(thread_shared, ready_tx))
                .context("failed to spawn freefall-overlay thread")?;

            let ready = ready_rx
                .recv()
                .map_err(|_| anyhow!("freefall-overlay thread exited before becoming ready"))?;
            match ready {
                Ok(()) => Ok(Self {
                    shared,
                    thread: Mutex::new(Some(handle)),
                    enabled: true,
                }),
                Err(err) => {
                    let _ = handle.join();
                    Err(anyhow!("failed to initialize Freefall overlay host: {err}"))
                }
            }
        }

        pub fn is_border_only(&self) -> bool {
            self.shared.border_only
        }

        fn post(&self, message: u32) {
            if !self.enabled || self.shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let raw = self.shared.hud_hwnd.load(Ordering::SeqCst);
            if raw == 0 {
                return;
            }
            let hwnd = HWND(raw as usize as *mut c_void);
            unsafe {
                let _ = PostMessageW(hwnd, message, WPARAM(0), LPARAM(0));
            }
        }

        fn wake(&self) {
            self.post(WM_APP_WAKE);
        }

        fn mutate(&self, f: impl FnOnce(&mut OverlayAnimator, u64)) {
            if !self.enabled || self.shared.border_only || self.shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let now = self.shared.now_ms();
            {
                let mut animator = self.shared.animator();
                f(&mut animator, now);
            }
            self.wake();
        }

        pub fn move_cursor(&self, x: i32, y: i32, ttl_ms: u64) {
            self.mutate(|animator, now| animator.move_cursor(x, y, ttl_ms, now));
        }

        pub fn trigger_click(&self, x: i32, y: i32) {
            self.mutate(|animator, now| animator.trigger_click(x, y, now));
        }

        pub fn show_ink_rect(&self, rect: [i32; 4], ttl_ms: u64) {
            self.mutate(|animator, now| animator.add_ink_rect(rect, ttl_ms, now));
        }

        pub fn set_status(&self, label: &str, state: OverlayBuddyState) {
            self.mutate(|animator, _| animator.set_status(label.to_string(), state));
        }

        pub fn set_metrics(&self, metrics: &str) {
            self.mutate(|animator, _| animator.set_metrics(metrics.to_string()));
        }

        pub fn set_speech(&self, text: &str, ttl_ms: u64) {
            self.mutate(|animator, now| animator.set_speech(text.to_string(), ttl_ms, now));
        }

        /// Plays an asynchronous ~1.8 second visual demo across the primary
        /// monitor work area (curved Drop flight, click ripple, ink highlight,
        /// and the "Ready on Windows 11" speech line).
        pub fn play_demo(&self) {
            self.post(WM_APP_DEMO);
        }

        /// Shows or hides a subtle Canopy-Orange edge glow across all monitors
        /// while Drive mode is active.
        pub fn set_drive_border(&self, active: bool) {
            if !self.enabled || self.shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let raw = self.shared.hud_hwnd.load(Ordering::SeqCst);
            if raw == 0 {
                return;
            }
            let hwnd = HWND(raw as usize as *mut c_void);
            unsafe {
                let _ = PostMessageW(
                    hwnd,
                    WM_APP_DRIVE_BORDER,
                    WPARAM(if active { 1 } else { 0 }),
                    LPARAM(0),
                );
            }
        }

        /// Keeps the Canopy-Orange Freefall Drop cursor pinned at the live OS mouse
        /// pointer whenever no active `GhostCursor` flight is running. Ignored when
        /// `border_only` is enabled so border-only hosts keep zero timer overhead.
        pub fn set_drive_cursor_pinned(&self, pinned: bool) {
            if !self.enabled || self.shared.border_only || self.shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            self.shared
                .drive_cursor_pinned
                .store(pinned, Ordering::Release);
            let raw = self.shared.hud_hwnd.load(Ordering::SeqCst);
            if raw == 0 {
                return;
            }
            let hwnd = HWND(raw as usize as *mut c_void);
            unsafe {
                let _ = PostMessageW(
                    hwnd,
                    WM_APP_DRIVE_CURSOR_PINNED,
                    WPARAM(if pinned { 1 } else { 0 }),
                    LPARAM(0),
                );
            }
        }

        pub fn is_drive_cursor_pinned(&self) -> bool {
            self.shared.drive_cursor_pinned.load(Ordering::Acquire)
        }

        /// Pauses every overlay render/timer while no hub session is connected
        /// or the interactive session is locked; resume repaints immediately.
        pub fn set_paused(&self, paused: bool) {
            if !self.enabled || self.shared.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let raw = self.shared.hud_hwnd.load(Ordering::SeqCst);
            if raw == 0 {
                return;
            }
            let hwnd = HWND(raw as usize as *mut c_void);
            unsafe {
                let _ = PostMessageW(
                    hwnd,
                    WM_APP_PAUSED,
                    WPARAM(if paused { 1 } else { 0 }),
                    LPARAM(0),
                );
            }
        }

        pub fn is_paused(&self) -> bool {
            self.shared.paused.load(Ordering::Acquire)
        }

        pub fn render_count(&self) -> u64 {
            self.shared.refresh_count.load(Ordering::Relaxed)
        }

        pub fn shutdown(&self) {
            if !self.enabled {
                return;
            }
            let first_shutdown = !self.shared.shutdown.swap(true, Ordering::SeqCst);
            if first_shutdown {
                let raw = self.shared.hud_hwnd.load(Ordering::SeqCst);
                if raw != 0 {
                    let hwnd = HWND(raw as usize as *mut c_void);
                    unsafe {
                        let _ = PostMessageW(hwnd, WM_APP_SHUTDOWN, WPARAM(0), LPARAM(0));
                    }
                }
            }
            let handle = self
                .thread
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
    }

    impl Drop for OverlayManager {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows::Win32::UI::WindowsAndMessaging::GetWindowDisplayAffinity;

        #[test]
        fn overlay_windows_exclude_themselves_from_capture() {
            if capture_exclusion_disabled() {
                return;
            }
            let manager = OverlayManager::new(true).expect("create Windows overlay manager");
            let raw = manager.shared.hud_hwnd.load(Ordering::SeqCst);
            assert_ne!(raw, 0);
            let hwnd = HWND(raw as usize as *mut c_void);
            let mut affinity = 0_u32;
            unsafe {
                GetWindowDisplayAffinity(hwnd, &mut affinity)
                    .expect("GetWindowDisplayAffinity query");
            }
            assert_eq!(affinity, WDA_EXCLUDEFROMCAPTURE.0);
            manager.shutdown();
        }

        #[test]
        fn paused_overlay_does_not_render_or_tick_until_resumed() {
            let manager =
                OverlayManager::with_paused(true, true).expect("create paused overlay manager");
            manager.set_status("Thinking", OverlayBuddyState::Thinking);
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(manager.is_paused());
            assert_eq!(manager.render_count(), 0, "paused overlay must not render");

            manager.set_paused(false);
            let started = std::time::Instant::now();
            while manager.render_count() == 0
                && started.elapsed() < std::time::Duration::from_millis(1000)
            {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(manager.render_count() > 0, "resume must repaint immediately");

            manager.set_paused(true);
            std::thread::sleep(std::time::Duration::from_millis(100));
            let paused_count = manager.render_count();
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert_eq!(
                manager.render_count(),
                paused_count,
                "paused overlay must stop its animation timer"
            );
            manager.shutdown();
        }

        #[test]
        fn hud_buffer_is_premultiplied_bgra() {
            let (width, height, pixels) = build_hud_pixels(
                "Listening",
                "cap 4.2ms | uia 1.1ms",
                OverlayBuddyState::Listening,
                Some("Ready on Windows 11"),
                0,
                1.0,
            );
            assert_eq!(pixels.len(), width as usize * height as usize * 4);
            for (index, pixel) in pixels.chunks_exact(4).enumerate() {
                let (b, g, r, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
                assert!(
                    b <= a && g <= a && r <= a,
                    "HUD pixel {index}: {b},{g},{r},{a}"
                );
            }
            assert!(pixels.chunks_exact(4).any(|pixel| pixel[3] >= 240));
            let has_bright_label_pixel = (4..44).any(|y| {
                (36..208).any(|x| {
                    let idx = ((y as u32 * width + x as u32) * 4) as usize;
                    pixels[idx + 2] > 180 && pixels[idx + 1] > 180 && pixels[idx] > 180
                })
            });
            assert!(
                has_bright_label_pixel,
                "GDI label text should be visible in the HUD"
            );
            // Verify 1.5x DPI scaling produces proportionally larger crisp HUD bitmap.
            let (w150, h150, px150) = build_hud_pixels(
                "Listening",
                "cap 4.2ms",
                OverlayBuddyState::Listening,
                Some("Scaled 150%"),
                0,
                1.5,
            );
            assert_eq!(w150, 720);
            assert!(h150 > height);
            assert_eq!(px150.len(), w150 as usize * h150 as usize * 4);
        }

        #[test]
        fn hud_speech_wraps_two_lines_and_uses_speaker_accent() {
            let long_speech = "Du: please move the active window to the left monitor and keep the terminal focused while I finish reading this long status update carefully";
            let (width, height, user_pixels) = build_hud_pixels(
                "Listening",
                "mic | 60 fps",
                OverlayBuddyState::Listening,
                Some(long_speech),
                0,
                1.0,
            );
            assert_eq!(width, HUD_CANVAS_W as u32);
            assert_eq!(width, 480);
            assert_eq!(height, HUD_CANVAS_H_SPEECH as u32);
            assert_eq!(height, 113);
            for (index, pixel) in user_pixels.chunks_exact(4).enumerate() {
                let (b, g, r, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
                assert!(b <= a && g <= a && r <= a, "HUD pixel {index}: {b},{g},{r},{a}");
            }
            let second_line_has_text = (79..97).any(|y| {
                (56..458).any(|x| {
                    let idx = ((y as u32 * width + x as u32) * 4) as usize;
                    user_pixels[idx + 2] > 180
                        && user_pixels[idx + 1] > 180
                        && user_pixels[idx] > 180
                })
            });
            assert!(
                second_line_has_text,
                "wrapped speech text should reach the second line of the 48px speech box"
            );

            // Speech box accent bar: Sky-Blue for user speech, Canopy-Orange for agent speech.
            let bar_idx = ((79u32 * width + 21u32) * 4) as usize;
            let user_bar = &user_pixels[bar_idx..bar_idx + 4];
            assert!(
                user_bar[0] > user_bar[2],
                "user accent bar should be Sky-Blue (BGRA), got {user_bar:?}"
            );
            let (_, _, agent_pixels) = build_hud_pixels(
                "Listening",
                "mic | 60 fps",
                OverlayBuddyState::Listening,
                Some("Agent: all done"),
                0,
                1.0,
            );
            let agent_bar = &agent_pixels[bar_idx..bar_idx + 4];
            assert!(
                agent_bar[2] > agent_bar[0],
                "agent accent bar should be Canopy-Orange (BGRA), got {agent_bar:?}"
            );
        }

        #[test]
        fn hud_voice_states_pulse_and_shimmer() {
            for (state, label, period) in [
                (
                    OverlayBuddyState::Recording,
                    "Listening · Mic",
                    super::super::RECORDING_PERIOD_MS,
                ),
                (
                    OverlayBuddyState::Transcribing,
                    "Transcribing...",
                    super::super::TRANSCRIBING_PERIOD_MS,
                ),
            ] {
                let (width, height, start) =
                    build_hud_pixels(label, "mic | 60 fps", state, None, period / 4, 1.0);
                let (_, _, mid) =
                    build_hud_pixels(label, "mic | 60 fps", state, None, period * 3 / 4, 1.0);
                assert_eq!(start.len(), width as usize * height as usize * 4);
                for (index, pixel) in start.chunks_exact(4).enumerate() {
                    let (b, g, r, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
                    assert!(b <= a && g <= a && r <= a, "HUD pixel {index}: {b},{g},{r},{a}");
                }
                assert_ne!(
                    start, mid,
                    "{state:?} HUD indicator must animate across its pulse period"
                );
            }
        }

        #[test]
        fn border_only_overlay_never_renders_hud_pill_and_toggles_drive_border_cleanly() {
            let manager =
                OverlayManager::new_border_only(true).expect("create border-only overlay manager");
            assert!(manager.is_border_only());
            manager.set_status("Acting", OverlayBuddyState::Acting);
            manager.set_drive_border(true);
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert_eq!(
                manager.render_count(),
                0,
                "border-only overlay must not render the HUD buddy pill or start animation ticks"
            );
            manager.set_drive_border(false);
            manager.shutdown();
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use std::sync::Mutex;
    use std::time::Instant;

    use anyhow::Result;

    use super::{OverlayAnimator, OverlayBuddyState};

    struct StubState {
        animator: OverlayAnimator,
        drive_cursor_pinned: bool,
        shutdown: bool,
    }

    /// Cross-platform no-op overlay manager that still tracks animation state
    /// in memory so callers and CI exercise the same API on Linux.
    pub struct OverlayManager {
        enabled: bool,
        border_only: bool,
        clock: Instant,
        state: Mutex<StubState>,
    }

    impl OverlayManager {
        pub fn new(enabled: bool) -> Result<Self> {
            Self::with_options(enabled, false, false)
        }

        pub fn with_paused(enabled: bool, paused: bool) -> Result<Self> {
            Self::with_options(enabled, paused, false)
        }

        pub fn new_border_only(enabled: bool) -> Result<Self> {
            Self::with_options(enabled, false, true)
        }

        fn with_options(enabled: bool, _paused: bool, border_only: bool) -> Result<Self> {
            Ok(Self {
                enabled,
                border_only,
                clock: Instant::now(),
                state: Mutex::new(StubState {
                    animator: OverlayAnimator::new(),
                    drive_cursor_pinned: false,
                    shutdown: false,
                }),
            })
        }

        pub fn is_border_only(&self) -> bool {
            self.border_only
        }

        fn now_ms(&self) -> u64 {
            self.clock.elapsed().as_millis().min(u64::MAX as u128) as u64
        }

        fn with_state(&self, f: impl FnOnce(&mut StubState, u64)) {
            if !self.enabled {
                return;
            }
            let now = self.now_ms();
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if state.shutdown {
                return;
            }
            f(&mut state, now);
        }

        pub fn move_cursor(&self, x: i32, y: i32, ttl_ms: u64) {
            self.with_state(|state, now| {
                state.animator.move_cursor(x, y, ttl_ms, now);
            });
        }

        pub fn trigger_click(&self, x: i32, y: i32) {
            self.with_state(|state, now| {
                state.animator.trigger_click(x, y, now);
            });
        }

        pub fn show_ink_rect(&self, rect: [i32; 4], ttl_ms: u64) {
            self.with_state(|state, now| {
                state.animator.add_ink_rect(rect, ttl_ms, now);
            });
        }

        pub fn set_status(&self, label: &str, state: OverlayBuddyState) {
            self.with_state(|stub, _| {
                stub.animator.set_status(label.to_string(), state);
            });
            #[cfg(all(target_os = "linux", not(test)))]
            if self.enabled && !self.border_only && has_linux_gui() {
                let summary = format!("Freefall — {label}");
                let _ = std::thread::Builder::new()
                    .name("freefall-hud-notify".into())
                    .spawn(move || {
                        let _ = crate::platform::wayland::notify_desktop_hud(&summary, "", 3500);
                    });
            }
        }

        pub fn set_metrics(&self, metrics: &str) {
            self.with_state(|stub, _| {
                stub.animator.set_metrics(metrics.to_string());
            });
        }

        pub fn set_speech(&self, text: &str, ttl_ms: u64) {
            self.with_state(|stub, now| {
                stub.animator.set_speech(text.to_string(), ttl_ms, now);
            });
            #[cfg(all(target_os = "linux", not(test)))]
            if self.enabled && !self.border_only && !text.trim().is_empty() && has_linux_gui() {
                let body = text.trim().to_string();
                let expire = ttl_ms.clamp(1200, 10_000) as i32;
                let _ = std::thread::Builder::new()
                    .name("freefall-hud-notify".into())
                    .spawn(move || {
                        let _ =
                            crate::platform::wayland::notify_desktop_hud("Freefall", &body, expire);
                    });
            }
        }

        pub fn play_demo(&self) {
            self.with_state(|stub, now| {
                stub.animator
                    .set_status("Landed".to_string(), OverlayBuddyState::Landed);
                stub.animator.set_metrics("demo | 60 fps".to_string());
                stub.animator
                    .set_speech("Ready on Linux".to_string(), 1800, now);
                stub.animator.trigger_click(0, 0, now);
            });
        }

        pub fn set_drive_border(&self, _active: bool) {}

        pub fn set_drive_cursor_pinned(&self, pinned: bool) {
            if self.border_only {
                return;
            }
            self.with_state(|stub, _| {
                stub.drive_cursor_pinned = pinned;
            });
        }

        pub fn is_drive_cursor_pinned(&self) -> bool {
            self.state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .drive_cursor_pinned
        }

        pub fn set_paused(&self, _paused: bool) {}

        pub fn is_paused(&self) -> bool {
            false
        }

        pub fn render_count(&self) -> u64 {
            0
        }

        pub fn shutdown(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
            #[cfg(all(target_os = "linux", not(test)))]
            if self.enabled && !self.border_only && has_linux_gui() {
                crate::platform::wayland::close_desktop_hud();
            }
        }
    }

    #[cfg(all(target_os = "linux", not(test)))]
    fn has_linux_gui() -> bool {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }

    impl Drop for OverlayManager {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

pub use platform::OverlayManager;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_premultiplied_bgra(bytes: &[u8]) {
        assert_eq!(bytes.len() % 4, 0);
        for (index, pixel) in bytes.chunks_exact(4).enumerate() {
            let (b, g, r, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
            assert!(
                b <= a && g <= a && r <= a,
                "pixel {index} is not premultiplied BGRA: b={b} g={g} r={r} a={a}"
            );
        }
    }

    fn pixel_at(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * width + x) * 4) as usize;
        [bytes[idx], bytes[idx + 1], bytes[idx + 2], bytes[idx + 3]]
    }

    fn max_nonzero_distance_from(bytes: &[u8], width: u32, height: u32, cx: f32, cy: f32) -> f32 {
        let mut max_distance = 0.0_f32;
        for y in 0..height {
            for x in 0..width {
                if pixel_at(bytes, width, x, y)[3] > 0 {
                    let distance = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
                    max_distance = max_distance.max(distance);
                }
            }
        }
        max_distance
    }

    #[test]
    fn state_from_label_maps_all_labels() {
        assert_eq!(state_from_label("Idle"), OverlayBuddyState::Idle);
        assert_eq!(state_from_label("Paused"), OverlayBuddyState::Idle);
        assert_eq!(
            state_from_label("  Listening "),
            OverlayBuddyState::Listening
        );
        assert_eq!(state_from_label("Connected"), OverlayBuddyState::Listening);
        assert_eq!(state_from_label("Thinking"), OverlayBuddyState::Thinking);
        assert_eq!(state_from_label("Working"), OverlayBuddyState::Thinking);
        assert_eq!(
            state_from_label("transcribing"),
            OverlayBuddyState::Transcribing
        );
        assert_eq!(
            state_from_label("Transcribing..."),
            OverlayBuddyState::Transcribing
        );
        assert_eq!(
            state_from_label("Recording..."),
            OverlayBuddyState::Recording
        );
        assert_eq!(
            state_from_label("Listening · Mic"),
            OverlayBuddyState::Recording
        );
        assert_eq!(state_from_label("Acting"), OverlayBuddyState::Acting);
        assert_eq!(state_from_label("Clicking"), OverlayBuddyState::Acting);
        assert_eq!(state_from_label("Hold"), OverlayBuddyState::Hold);
        assert_eq!(state_from_label("Confirm needed"), OverlayBuddyState::Hold);
        assert_eq!(state_from_label("Error"), OverlayBuddyState::Error);
        assert_eq!(state_from_label("Disconnected"), OverlayBuddyState::Error);
        assert_eq!(state_from_label("Landed"), OverlayBuddyState::Landed);
        assert_eq!(state_from_label("Done"), OverlayBuddyState::Landed);
        assert_eq!(state_from_label(""), OverlayBuddyState::Idle);
    }

    #[test]
    fn parse_speech_speaker_distinguishes_user_agent_and_unprefixed_text() {
        assert_eq!(
            parse_speech_speaker("Du: move the window"),
            (SpeechSpeaker::User, "move the window")
        );
        assert_eq!(
            parse_speech_speaker("steer:  open settings  "),
            (SpeechSpeaker::User, "open settings")
        );
        assert_eq!(
            parse_speech_speaker("YOU: confirm"),
            (SpeechSpeaker::User, "confirm")
        );
        assert_eq!(
            parse_speech_speaker("Agent: Ready on Windows 11"),
            (SpeechSpeaker::Agent, "Ready on Windows 11")
        );
        assert_eq!(
            parse_speech_speaker("modell:  erledigt "),
            (SpeechSpeaker::Agent, "erledigt")
        );
        assert_eq!(
            parse_speech_speaker("Model: still working"),
            (SpeechSpeaker::Agent, "still working")
        );
        assert_eq!(
            parse_speech_speaker("  Ready on Windows 11  "),
            (SpeechSpeaker::Agent, "Ready on Windows 11")
        );
        assert_eq!(
            parse_speech_speaker("Du:"),
            (SpeechSpeaker::User, "")
        );
        assert_eq!(
            parse_speech_speaker("Dual monitor moved"),
            (SpeechSpeaker::Agent, "Dual monitor moved")
        );
    }

    #[test]
    fn drop_cursor_is_premultiplied_and_shaped() {
        let states = [
            OverlayBuddyState::Idle,
            OverlayBuddyState::Listening,
            OverlayBuddyState::Thinking,
            OverlayBuddyState::Acting,
            OverlayBuddyState::Hold,
            OverlayBuddyState::Error,
            OverlayBuddyState::Landed,
            OverlayBuddyState::Recording,
            OverlayBuddyState::Transcribing,
        ];
        for state in states {
            let pixels = render_drop_cursor_bgra(28, state, 0.25);
            assert_eq!(pixels.len(), 28 * 28 * 4);
            assert_premultiplied_bgra(&pixels);
            let center = pixel_at(&pixels, 28, 16, 16);
            assert_eq!(center[3], 255, "center must be opaque for {state:?}");
            let (r, g, b) = state_color(state);
            assert_eq!(center[2], r);
            assert_eq!(center[1], g);
            assert_eq!(center[0], b);
            assert_eq!(pixel_at(&pixels, 28, 0, 0)[3], 0);
            assert_eq!(pixel_at(&pixels, 28, 27, 27)[3], 0);
            assert!(
                pixel_at(&pixels, 28, 3, 3)[3] > 0,
                "sharp tip must be visible"
            );
            assert!(
                pixel_at(&pixels, 28, 16, 24)[3] > 0,
                "drop head must be visible"
            );
            let white_edge = pixel_at(&pixels, 28, 16, 24);
            assert!(white_edge[0] >= 200 && white_edge[1] >= 200 && white_edge[2] >= 200);
        }

        let sized = render_drop_cursor_bgra(56, OverlayBuddyState::Thinking, 0.5);
        assert_eq!(sized.len(), 56 * 56 * 4);
        assert_premultiplied_bgra(&sized);
        let idle = render_drop_cursor_bgra(28, OverlayBuddyState::Idle, 0.0);
        let thinking_a = render_drop_cursor_bgra(28, OverlayBuddyState::Thinking, 0.0);
        let thinking_b = render_drop_cursor_bgra(28, OverlayBuddyState::Thinking, 0.5);
        assert_ne!(
            thinking_a, thinking_b,
            "thinking shimmer must move with phase"
        );
        let ring_pixel_a = pixel_at(&thinking_a, 28, 26, 16);
        let ring_pixel_idle = pixel_at(&idle, 28, 26, 16);
        assert!(ring_pixel_a[3] > ring_pixel_idle[3]);

        let recording_a = render_drop_cursor_bgra(28, OverlayBuddyState::Recording, 0.25);
        let recording_b = render_drop_cursor_bgra(28, OverlayBuddyState::Recording, 0.75);
        let transcribing_a = render_drop_cursor_bgra(28, OverlayBuddyState::Transcribing, 0.25);
        let transcribing_b = render_drop_cursor_bgra(28, OverlayBuddyState::Transcribing, 0.75);
        for buffer in [
            &recording_a,
            &recording_b,
            &transcribing_a,
            &transcribing_b,
        ] {
            assert_premultiplied_bgra(buffer);
        }
        assert_ne!(recording_a, recording_b, "recording pulse must animate");
        assert_ne!(
            transcribing_a, transcribing_b,
            "transcribing shimmer must animate"
        );
        assert_eq!(state_color(OverlayBuddyState::Recording), CUTAWAY_RED);
        assert_eq!(state_color(OverlayBuddyState::Transcribing), SKY_BLUE);
    }

    #[test]
    fn animator_interpolates_and_stops_when_idle() {
        let mut animator = OverlayAnimator::new();
        assert!(!animator.tick(0));

        animator.move_cursor(0, 0, 1000, 0);
        assert!(animator.is_cursor_visible(0));
        animator.move_cursor(100, 0, 1000, 10);
        let start = animator.cursor_position(10).unwrap();
        assert!((start.0 - 0.0).abs() < 0.01);
        let mid = animator.cursor_position(80).unwrap();
        assert!(
            mid.0 > 0.0 && mid.0 < 100.0,
            "cursor must not teleport: {mid:?}"
        );
        assert!(
            (mid.0 - 87.5).abs() < 0.05,
            "ease-out cubic midpoint expected 87.5, got {}",
            mid.0
        );
        let end = animator.cursor_position(200).unwrap();
        assert!((end.0 - 100.0).abs() < 0.001);
        assert!(animator.tick(80));
        assert!(animator.is_cursor_visible(1009));
        assert!(!animator.tick(1010));
        assert!(!animator.is_cursor_visible(1010));
        assert!(!animator.tick(1100));

        let mut ripples = OverlayAnimator::new();
        ripples.trigger_click(50, 50, 1000);
        assert!(ripples.tick(1000));
        assert!(ripples.tick(1419));
        assert!(!ripples.tick(1420));

        let mut speech = OverlayAnimator::new();
        speech.set_speech("Ready".to_string(), 100, 500);
        assert!(speech.tick(500));
        assert!(speech.tick(599));
        assert!(!speech.tick(600));

        let mut ink = OverlayAnimator::new();
        ink.add_ink_rect([0, 0, 40, 20], 100, 1000);
        assert!(ink.tick(1050));
        assert!(!ink.tick(1100));
        ink.add_ink_rect([0, 0, 0, 20], 100, 1200);
        assert!(!ink.tick(1300));

        let mut thinking = OverlayAnimator::new();
        thinking.set_status("Thinking".to_string(), OverlayBuddyState::Thinking);
        assert!(thinking.tick(0));
        thinking.set_status("Idle".to_string(), OverlayBuddyState::Idle);
        assert!(!thinking.tick(16));

        let mut recording = OverlayAnimator::new();
        recording.set_status(
            "Listening · Mic".to_string(),
            OverlayBuddyState::Recording,
        );
        assert!(recording.tick(0));
        assert!(recording.tick(500));
        recording.set_status("Transcribing...".to_string(), OverlayBuddyState::Transcribing);
        assert!(recording.tick(1000));
        recording.set_status("Idle".to_string(), OverlayBuddyState::Idle);
        assert!(!recording.tick(1016));
    }

    #[test]
    fn trail_decays_and_is_capped_at_ten_points() {
        let mut animator = OverlayAnimator::new();
        animator.move_cursor(50, 50, 2000, 0);
        animator.move_cursor(150, 50, 2000, 10);
        let early = render_ripple_and_trail_bgra(180, 100, 0, 0, &animator, 20);
        let mid = render_ripple_and_trail_bgra(180, 100, 0, 0, &animator, 200);
        let gone = render_ripple_and_trail_bgra(180, 100, 0, 0, &animator, 400);
        assert_premultiplied_bgra(&early);
        assert_premultiplied_bgra(&mid);
        let early_alpha = pixel_at(&early, 180, 50, 50)[3];
        let mid_alpha = pixel_at(&mid, 180, 50, 50)[3];
        assert!(early_alpha > 0);
        assert!(
            early_alpha > mid_alpha,
            "trail alpha must decay: {early_alpha} -> {mid_alpha}"
        );
        assert!(gone.iter().all(|&byte| byte == 0));

        for step in 0..24 {
            animator.move_cursor(100 + step * 7, 50, 5000, 100 + (step * 20) as u64);
        }
        assert!(animator.trail.len() <= TRAIL_POINTS_MAX);
        assert_eq!(animator.trail.len(), TRAIL_POINTS_MAX);
    }

    #[test]
    fn ripples_expand_over_time_and_fade_out() {
        let mut animator = OverlayAnimator::new();
        animator.trigger_click(100, 100, 1000);
        let early = render_ripple_and_trail_bgra(200, 200, 0, 0, &animator, 1000);
        let mid = render_ripple_and_trail_bgra(200, 200, 0, 0, &animator, 1100);
        let late = render_ripple_and_trail_bgra(200, 200, 0, 0, &animator, 1250);
        let expired = render_ripple_and_trail_bgra(200, 200, 0, 0, &animator, 1420);
        for buffer in [&early, &mid, &late, &expired] {
            assert_eq!(buffer.len(), 200 * 200 * 4);
            assert_premultiplied_bgra(buffer);
        }
        let early_radius = max_nonzero_distance_from(&early, 200, 200, 100.0, 100.0);
        let mid_radius = max_nonzero_distance_from(&mid, 200, 200, 100.0, 100.0);
        let late_radius = max_nonzero_distance_from(&late, 200, 200, 100.0, 100.0);
        assert!(early_radius > 0.0);
        assert!(
            mid_radius > early_radius + 8.0,
            "ripple should expand: {early_radius} -> {mid_radius}"
        );
        assert!(late_radius > mid_radius + 3.0);
        assert!(expired.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn ink_rect_has_rounded_frame_tint_and_alpha_bounds() {
        let pixels = render_ink_rect_bgra(120, 72, CANOPY_ORANGE, 1.0);
        assert_eq!(pixels.len(), 120 * 72 * 4);
        assert_premultiplied_bgra(&pixels);
        let corner = pixel_at(&pixels, 120, 0, 0);
        assert_eq!(corner[3], 0);
        let center = pixel_at(&pixels, 120, 60, 36);
        assert!(
            center[3] > 20 && center[3] < 60,
            "soft interior tint: {center:?}"
        );
        let border = pixel_at(&pixels, 120, 60, 2);
        assert!(border[3] > 180, "crisp frame edge: {border:?}");
        assert!(border[2] > border[1], "accent hue should be Canopy Orange");

        let zero = render_ink_rect_bgra(120, 72, CANOPY_ORANGE, 0.0);
        assert!(zero.iter().all(|&byte| byte == 0));
        let half = render_ink_rect_bgra(120, 72, SKY_BLUE, 0.5);
        assert_premultiplied_bgra(&half);
        let half_border = pixel_at(&half, 120, 60, 2);
        assert!(half_border[3] < border[3]);
        assert!(half_border[3] > 80);
    }

    #[test]
    fn negative_multimonitor_placement_and_rendering() {
        let mut animator = OverlayAnimator::new();
        animator.move_cursor(-400, -200, 2000, 0);
        let bounds = compute_effect_bounds_with_cursor(&animator, 0, 28, animator.cursor_position(0))
            .unwrap();
        assert_eq!(bounds, [-403, -203, 28, 28]);

        animator.trigger_click(-360, -160, 0);
        let union =
            compute_effect_bounds_with_cursor(&animator, 0, 56, animator.cursor_position(0))
                .unwrap();
        assert!(union[0] <= -403);
        assert!(union[1] <= -203);
        assert!(union[0] + union[2] >= -320);
        assert!(union[1] + union[3] >= -120);
        assert!(union[2] > 0 && union[3] > 0);

        let mut clicker = OverlayAnimator::new();
        clicker.trigger_click(-100, -50, 0);
        let local = render_ripple_and_trail_bgra(80, 80, -140, -90, &clicker, 0);
        assert_premultiplied_bgra(&local);
        let mut inside_ring = false;
        for y in 28..52 {
            for x in 28..52 {
                if pixel_at(&local, 80, x, y)[3] > 0 {
                    inside_ring = true;
                }
            }
        }
        assert!(
            inside_ring,
            "ripple must land at translated negative-origin coordinates"
        );
        let outside = render_ripple_and_trail_bgra(80, 80, -200, -100, &clicker, 0);
        assert!(outside.iter().all(|&byte| byte == 0));

        let hud_left = place_hud_top_right([-1920, -200, 0, 880], 368, 48);
        assert_eq!(hud_left, [-376, -192, 368, 48]);
        let hud_primary = place_hud_top_right([0, 0, 1920, 1040], 368, 84);
        assert_eq!(hud_primary, [1544, 8, 368, 84]);

        // Multi-monitor top-center Skydive HUD placement + per-monitor DPI scaling.
        let center_primary = place_hud_top_center([0, 0, 1920, 1200], 600, 141, 1.25);
        assert_eq!(center_primary, [660, 15, 600, 141]);
        let center_left_portrait =
            place_hud_top_center([-4720, -2264, -2560, 1576], 720, 170, 1.5);
        assert_eq!(center_left_portrait, [-4000, -2246, 720, 170]);
        let center_mid = place_hud_top_center([-2560, -949, 0, 491], 480, 113, 1.0);
        assert_eq!(center_mid, [-1520, -937, 480, 113]);
        assert_eq!(scale_hud_i32(480, 1.0), 480);
        assert_eq!(scale_hud_i32(480, 1.25), 600);
        assert_eq!(scale_hud_i32(480, 1.5), 720);
    }

    #[test]
    fn disabled_manager_methods_are_safe_noops() {
        let manager = OverlayManager::new(false).expect("disabled manager");
        manager.set_status("Listening", OverlayBuddyState::Listening);
        manager.set_metrics("test");
        manager.move_cursor(-10, 20, 100);
        manager.trigger_click(0, 0);
        manager.show_ink_rect([0, 0, 10, 10], 100);
        manager.set_speech("hello", 100);
        manager.play_demo();
        // Exercise the multi-monitor Drive border (triggers WM_DPICHANGED
        // re-entrancy inside UpdateLayeredWindow on mixed-DPI setups).
        manager.set_drive_border(true);
        std::thread::sleep(std::time::Duration::from_millis(80));
        manager.set_drive_border(false);
        std::thread::sleep(std::time::Duration::from_millis(40));
        manager.shutdown();
        manager.shutdown();
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_stub_tracks_state_and_shuts_down() {
        let manager = OverlayManager::new(true).expect("stub manager");
        manager.set_status("Listening", OverlayBuddyState::Listening);
        manager.set_metrics("stub");
        manager.move_cursor(10, 20, 500);
        manager.trigger_click(10, 20);
        manager.show_ink_rect([10, 20, 100, 40], 500);
        manager.set_speech("Ready on Windows 11", 500);
        manager.play_demo();
        manager.shutdown();
        manager.move_cursor(0, 0, 100);
    }

    #[cfg(windows)]
    #[test]
    fn windows_overlay_create_use_and_shutdown_smoke() {
        let manager = OverlayManager::new(true).expect("create Windows overlay manager");
        manager.set_status("Listening", OverlayBuddyState::Listening);
        manager.set_metrics("test | 60 fps");
        manager.move_cursor(-24, -16, 400);
        manager.trigger_click(-24, -16);
        manager.show_ink_rect([-120, -80, 64, 40], 300);
        manager.set_speech("Ready on Windows 11", 400);
        std::thread::sleep(std::time::Duration::from_millis(40));
        manager.play_demo();
        std::thread::sleep(std::time::Duration::from_millis(40));
        // Exercise the multi-monitor Drive border (triggers WM_DPICHANGED
        // re-entrancy inside UpdateLayeredWindow on mixed-DPI setups).
        manager.set_drive_border(true);
        std::thread::sleep(std::time::Duration::from_millis(80));
        manager.set_drive_border(false);
        std::thread::sleep(std::time::Duration::from_millis(40));
        manager.shutdown();
        manager.shutdown();

        // Dropping an active manager must also stop the timer, destroy all
        // layered windows, and join the freefall-overlay thread without hanging.
        let dropped = OverlayManager::new(true).expect("create second Windows overlay manager");
        dropped.move_cursor(24, 16, 300);
        dropped.play_demo();
        drop(dropped);
    }

    #[test]
    fn pinned_drive_cursor_yields_to_active_flight_and_stays_canopy_orange_when_listening() {
        let mut animator = OverlayAnimator::new();
        animator.set_status("Listening".to_string(), OverlayBuddyState::Listening);

        // No active flight -> pinned cursor renders in Canopy-Orange (Acting state), not Listening blue.
        let resolved = resolve_effective_cursor(&animator, 100, Some((320, 240)));
        assert_eq!(resolved, Some(((320.0, 240.0), OverlayBuddyState::Acting, true)));
        assert_eq!(state_color(resolved.unwrap().1), CANOPY_ORANGE);

        // While Thinking -> pinned cursor preserves Thinking shimmer (also Canopy-Orange).
        animator.set_status("Thinking".to_string(), OverlayBuddyState::Thinking);
        let thinking = resolve_effective_cursor(&animator, 100, Some((320, 240)));
        assert_eq!(thinking, Some(((320.0, 240.0), OverlayBuddyState::Thinking, true)));

        // Active GhostCursor flight overrides pinned cursor until it expires.
        animator.set_status("Acting".to_string(), OverlayBuddyState::Acting);
        animator.move_cursor(500, 400, 200, 100);
        let during_flight = resolve_effective_cursor(&animator, 150, Some((320, 240)));
        assert_eq!(during_flight, Some(((500.0, 400.0), OverlayBuddyState::Acting, false)));

        // Once the flight expires, pinned cursor seamlessly takes over again.
        let after_flight = resolve_effective_cursor(&animator, 350, Some((320, 240)));
        assert_eq!(after_flight, Some(((320.0, 240.0), OverlayBuddyState::Acting, true)));

        // Unpinned -> nothing rendered when no flight is active.
        assert_eq!(resolve_effective_cursor(&animator, 350, None), None);
    }

    #[test]
    fn drive_cursor_pinning_toggles_cleanly_and_is_ignored_in_border_only_mode() {
        let border_only = OverlayManager::new_border_only(true).expect("border-only manager");
        border_only.set_drive_cursor_pinned(true);
        assert!(!border_only.is_drive_cursor_pinned());
        border_only.shutdown();

        let full = OverlayManager::new(true).expect("full overlay manager");
        assert!(!full.is_drive_cursor_pinned());
        full.set_drive_cursor_pinned(true);
        assert!(full.is_drive_cursor_pinned());
        std::thread::sleep(std::time::Duration::from_millis(40));
        full.set_drive_cursor_pinned(false);
        assert!(!full.is_drive_cursor_pinned());
        std::thread::sleep(std::time::Duration::from_millis(25));
        full.shutdown();
    }

    #[test]
    fn overlay_cursor_sprite_suppressed_when_os_cursor_is_visible() {
        assert!(!should_draw_overlay_cursor_sprite(false));
        assert!(should_draw_overlay_cursor_sprite(true));
    }
}
