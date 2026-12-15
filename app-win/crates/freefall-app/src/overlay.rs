//! Freefall overlay engine for Windows 11.
//!
//! The module is split into a platform-independent animation model and a pure
//! premultiplied-BGRA software rasterizer, plus a Windows layered-window host.
//! The non-Windows build provides a small in-memory stub so Linux CI compiles
//! and tests the animation model without Win32.

use std::collections::VecDeque;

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
    if has_any(&["hold", "confirm", "approv", "wait"]) {
        return OverlayBuddyState::Hold;
    }
    if has_any(&[
        "think",
        "work",
        "plan",
        "reason",
        "transcrib",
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
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn ink_accent_for_state(state: OverlayBuddyState) -> (u8, u8, u8) {
    match state {
        OverlayBuddyState::Listening => SKY_BLUE,
        OverlayBuddyState::Hold => HOLD_AMBER,
        OverlayBuddyState::Error => CUTAWAY_RED,
        OverlayBuddyState::Landed => LANDED_GREEN,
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
            || self.buddy_state == OverlayBuddyState::Thinking
    }

    pub fn is_cursor_visible(&self, now_ms: u64) -> bool {
        self.cursor.is_some_and(|cursor| now_ms < cursor.expires_ms)
    }

    /// Current interpolated cursor position, if visible at `now_ms`.
    pub fn cursor_position(&self, now_ms: u64) -> Option<(f32, f32)> {
        let cursor = self.cursor?;
        (now_ms < cursor.expires_ms).then(|| cursor.position_at(now_ms))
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

fn compute_effect_bounds(
    animator: &OverlayAnimator,
    now_ms: u64,
    sprite_size: u32,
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

    if let Some((cx, cy)) = animator.cursor_position(now_ms) {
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

fn place_hud_top_right(work_area: [i32; 4], width: i32, height: i32) -> [i32; 4] {
    const MARGIN: i32 = 8;
    let [left, top, right, bottom] = work_area;
    let max_x = right.saturating_sub(width).saturating_sub(MARGIN);
    let x = max_x.max(left);
    let max_y = bottom.saturating_sub(height);
    let y = top.saturating_add(MARGIN).min(max_y.max(top));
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
                let sd = sd_rounded_rect(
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
                let sd = sd_rounded_rect(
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
                let sd = sd_rounded_rect(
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

fn sd_rounded_rect(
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
    let qx = (px - cx).abs() - (hx - radius);
    let qy = (py - cy).abs() - (hy - radius);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - radius
}

fn sd_triangle(p: (f32, f32), p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> f32 {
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

    let d0 = (pq0.0 * pq0.0 + pq0.1 * pq0.1, cross(v0, e0));
    let d1 = (pq1.0 * pq1.0 + pq1.1 * pq1.1, cross(v1, e1));
    let d2 = (pq2.0 * pq2.0 + pq2.1 * pq2.1, cross(v2, e2));
    let d = if d0.0 < d1.0 { d0 } else { d1 };
    let d = if d2.0 < d.0 { d2 } else { d };
    if d.1 > 0.0 {
        -d.0.sqrt()
    } else {
        d.0.sqrt()
    }
}

struct TeardropGeometry {
    tip: (f32, f32),
    center: (f32, f32),
    radius: f32,
    tangent_a: (f32, f32),
    tangent_b: (f32, f32),
}

impl TeardropGeometry {
    fn new() -> Self {
        let tip = (3.0_f32, 3.0_f32);
        let center = (16.0_f32, 16.0_f32);
        let radius = 9.0_f32;
        let dx = center.0 - tip.0;
        let dy = center.1 - tip.1;
        let distance = (dx * dx + dy * dy).sqrt();
        let ux = dx / distance;
        let uy = dy / distance;
        let vx = -uy;
        let vy = ux;
        let tangent_length_sq = distance * distance - radius * radius;
        let tangent_length = tangent_length_sq.max(0.0).sqrt();
        let along = tangent_length_sq / distance;
        let across = tangent_length * radius / distance;
        let tangent_a = (
            tip.0 + ux * along + vx * across,
            tip.1 + uy * along + vy * across,
        );
        let tangent_b = (
            tip.0 + ux * along - vx * across,
            tip.1 + uy * along - vy * across,
        );
        Self {
            tip,
            center,
            radius,
            tangent_a,
            tangent_b,
        }
    }

    fn signed_distance(&self, x: f32, y: f32) -> f32 {
        let circle = (x - self.center.0).hypot(y - self.center.1) - self.radius;
        let cone = sd_triangle((x, y), self.tip, self.tangent_a, self.tangent_b);
        circle.min(cone)
    }
}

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

    let geometry = TeardropGeometry::new();
    let scale = size as f32 / 28.0;
    let fill_color = state_color(state);
    let outline_width = 1.8_f32;
    let shadow_offset = (0.9_f32, 1.3_f32);
    let phase = if shimmer_phase.is_finite() {
        shimmer_phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let thinking = state == OverlayBuddyState::Thinking;
    let samples: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];

    for py in 0..size {
        for px in 0..size {
            let mut shadow_sum = 0.0_f32;
            let mut shimmer_sum = 0.0_f32;
            let mut white_sum = 0.0_f32;
            let mut fill_sum = 0.0_f32;

            for (sub_x, sub_y) in samples {
                let lx = (px as f32 + sub_x) / scale;
                let ly = (py as f32 + sub_y) / scale;

                let shadow_sd =
                    geometry.signed_distance(lx - shadow_offset.0, ly - shadow_offset.1) * scale;
                shadow_sum += (0.5 - shadow_sd / 3.2).clamp(0.0, 1.0);

                let sd = geometry.signed_distance(lx, ly);
                let sd_px = sd * scale;
                white_sum += (0.5 - sd_px).clamp(0.0, 1.0);
                fill_sum += (0.5 - (sd_px + outline_width * scale)).clamp(0.0, 1.0);

                if thinking {
                    let dx = lx - geometry.center.0;
                    let dy = ly - geometry.center.1;
                    let distance = dx.hypot(dy);
                    let ring_sd = ((distance - 10.8).abs() - 0.35) * scale;
                    let ring_cov = (0.5 - ring_sd).clamp(0.0, 1.0);
                    let angle = dy.atan2(dx);
                    let arc =
                        0.35 + 0.65 * (0.5 + 0.5 * (angle - phase * std::f32::consts::TAU).cos());
                    shimmer_sum += ring_cov * arc;
                }
            }

            let shadow_alpha = (shadow_sum * 0.25) * 0.30;
            let shimmer_alpha = (shimmer_sum * 0.25) * 0.45;
            let white_alpha = white_sum * 0.25;
            let fill_alpha = fill_sum * 0.25;
            let x = px as i32;
            let y = py as i32;
            canvas.blend_coverage(x, y, (0, 0, 0), shadow_alpha);
            if thinking {
                canvas.blend_coverage(x, y, (255, 255, 255), shimmer_alpha);
            }
            canvas.blend_coverage(x, y, (255, 255, 255), white_alpha);
            canvas.blend_coverage(x, y, fill_color, fill_alpha);
        }
    }

    canvas.into_pixels()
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
            let sd = sd_rounded_rect(px, py, left, top, right, bottom, radius);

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
        CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, DrawTextW,
        GetDC, GetMonitorInfoW, MonitorFromPoint, ReleaseDC, SelectObject, SetBkMode, SetTextColor,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DRAW_TEXT_FORMAT, DT_END_ELLIPSIS, DT_LEFT,
        DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, FF_DONTCARE, FW_SEMIBOLD, HDC, HFONT,
        HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTOPRIMARY, OUT_DEFAULT_PRECIS, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW,
        GetSystemMetrics, KillTimer, PostMessageW, PostQuitMessage, RegisterClassExW, SetTimer,
        SetWindowDisplayAffinity, ShowWindow, SystemParametersInfoW, TranslateMessage,
        UpdateLayeredWindow, MSG, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SW_HIDE,
        SW_SHOWNOACTIVATE, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE,
        WM_APP, WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };

    use super::{
        composite_bgra, compute_effect_bounds, cursor_sprite_origin, ink_accent_for_state,
        place_hud_top_right, render_drop_cursor_bgra, render_ink_rect_bgra,
        render_ripple_and_trail_bgra, state_color, Canvas, OverlayAnimator, OverlayBuddyState,
        HUD_BACKDROP, THINKING_PERIOD_MS,
    };

    const WM_APP_WAKE: u32 = WM_APP + 51;
    const WM_APP_DEMO: u32 = WM_APP + 52;
    const WM_APP_SHUTDOWN: u32 = WM_APP + 53;
    const TIMER_ANIM_ID: usize = 1;
    const TIMER_INTERVAL_MS: u32 = 16;
    const CURSOR_SPRITE_SIZE: u32 = 56;

    const HUD_CANVAS_W: i32 = 368;
    const HUD_MARGIN: i32 = 4;
    const HUD_PILL_H: i32 = 40;
    const HUD_SPEECH_H: i32 = 30;
    const HUD_GAP: i32 = 6;
    const HUD_CANVAS_H: i32 = HUD_MARGIN * 2 + HUD_PILL_H;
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
    }

    impl OverlayShared {
        fn new() -> Self {
            Self {
                origin: Instant::now(),
                animator: Mutex::new(OverlayAnimator::new()),
                shutdown: AtomicBool::new(false),
                hud_hwnd: AtomicIsize::new(0),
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

    struct OverlayThreadUi {
        shared: Arc<OverlayShared>,
        hud_hwnd: HWND,
        effect_hwnd: HWND,
        ink_hwnd: HWND,
        timer_active: bool,
        hud_visible: bool,
        effect_visible: bool,
        ink_visible: bool,
        last_hud_key: Option<HudKey>,
        demo: Option<DemoState>,
    }

    impl OverlayThreadUi {
        fn refresh(&mut self) -> Result<()> {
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

            let should_run = animating || self.demo.is_some();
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

        fn render_effects(&mut self, snapshot: &OverlayAnimator, now_ms: u64) -> Result<()> {
            let Some([bx, by, bw, bh]) =
                compute_effect_bounds(snapshot, now_ms, CURSOR_SPRITE_SIZE)
            else {
                self.hide_effect_window();
                return Ok(());
            };
            if bw <= 0 || bh <= 0 || (bw as u64).saturating_mul(bh as u64) > 16_000_000 {
                self.hide_effect_window();
                return Ok(());
            }

            let width = bw as u32;
            let height = bh as u32;
            let mut pixels = render_ripple_and_trail_bgra(width, height, bx, by, snapshot, now_ms);

            if let Some((cx, cy)) = snapshot.cursor_position(now_ms) {
                let (ox, oy) = cursor_sprite_origin(cx, cy, CURSOR_SPRITE_SIZE);
                let phase = if snapshot.buddy_state() == OverlayBuddyState::Thinking {
                    (now_ms % THINKING_PERIOD_MS) as f32 / THINKING_PERIOD_MS as f32
                } else {
                    0.0
                };
                let sprite =
                    render_drop_cursor_bgra(CURSOR_SPRITE_SIZE, snapshot.buddy_state(), phase);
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
            let phase_step = if snapshot.buddy_state() == OverlayBuddyState::Thinking {
                ((now_ms % THINKING_PERIOD_MS) * 30 / THINKING_PERIOD_MS) as u8
            } else {
                0
            };
            let key = HudKey {
                label: snapshot.status_label().to_string(),
                metrics: snapshot.metrics().to_string(),
                state: snapshot.buddy_state(),
                speech: speech.clone(),
                phase_step,
            };
            if self.last_hud_key.as_ref() == Some(&key) {
                return Ok(());
            }

            let label = if key.label.trim().is_empty() {
                key.state.default_label().to_string()
            } else {
                key.label.clone()
            };
            let (width, height, pixels) =
                build_hud_pixels(&label, &key.metrics, key.state, speech.as_deref(), now_ms);
            let work_area = primary_work_area();
            let [x, y, w, h] = place_hud_top_right(work_area, width as i32, height as i32);
            unsafe {
                update_layered_bgra(self.hud_hwnd, x, y, w, h, &pixels)?;
                if !self.hud_visible {
                    let _ = ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                    self.hud_visible = true;
                }
            }
            self.last_hud_key = Some(key);
            Ok(())
        }

        fn hide_effect_window(&mut self) {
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
                animator.set_status("Listening".to_string(), OverlayBuddyState::Listening);
                animator.set_metrics("demo | 60 fps".to_string());
                animator.move_cursor(start.0.round() as i32, start.1.round() as i32, 420, now);
            }
            self.demo = Some(DemoState {
                start_ms: now,
                start,
                control,
                end,
                ink_rect,
                speech_done: false,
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
                if !demo.acting_done && elapsed >= 780 {
                    animator.set_status("Acting".to_string(), OverlayBuddyState::Acting);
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

        fn shutdown_windows(&mut self) {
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
            }
            self.hud_hwnd = HWND::default();
            self.effect_hwnd = HWND::default();
            self.ink_hwnd = HWND::default();
            self.hud_visible = false;
            self.effect_visible = false;
            self.ink_visible = false;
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

    fn build_hud_pixels(
        label: &str,
        metrics: &str,
        state: OverlayBuddyState,
        speech: Option<&str>,
        now_ms: u64,
    ) -> (u32, u32, Vec<u8>) {
        let has_speech = speech.is_some_and(|text| !text.trim().is_empty());
        let width = HUD_CANVAS_W;
        let height = if has_speech {
            HUD_CANVAS_H_SPEECH
        } else {
            HUD_CANVAS_H
        };
        let mut canvas = Canvas::new(width as u32, height as u32);
        let state_rgb = state_color(state);

        let pill_left = HUD_MARGIN as f32;
        let pill_top = HUD_MARGIN as f32;
        let pill_right = (HUD_CANVAS_W - HUD_MARGIN) as f32;
        let pill_bottom = (HUD_MARGIN + HUD_PILL_H) as f32;
        let pill_radius = 18.0;
        canvas.draw_rounded_shadow(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            2.0,
            4.0,
            0.34,
        );
        canvas.fill_rounded_rect(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            HUD_BACKDROP,
            1.0,
        );
        canvas.stroke_rounded_rect(
            pill_left,
            pill_top,
            pill_right,
            pill_bottom,
            pill_radius,
            1.0,
            HUD_BORDER,
            0.92,
        );

        let dot_x = (HUD_MARGIN + 18) as f32;
        let dot_y = (HUD_MARGIN + HUD_PILL_H / 2) as f32;
        let phase = if state == OverlayBuddyState::Thinking {
            (now_ms % THINKING_PERIOD_MS) as f32 / THINKING_PERIOD_MS as f32
        } else {
            0.0
        };
        let pulse = if state == OverlayBuddyState::Thinking {
            0.5 + 0.5 * (phase * std::f32::consts::TAU).sin()
        } else {
            0.0
        };
        let halo_radius = if state == OverlayBuddyState::Thinking {
            6.2 + 1.7 * pulse
        } else {
            6.4
        };
        let halo_alpha = if state == OverlayBuddyState::Thinking {
            0.16 + 0.30 * pulse
        } else {
            0.22
        };
        canvas.fill_circle(dot_x, dot_y, halo_radius, state_rgb, halo_alpha);
        canvas.fill_circle(dot_x, dot_y, 4.0, state_rgb, 1.0);

        if has_speech {
            let speech_left = HUD_MARGIN as f32;
            let speech_top = (HUD_MARGIN + HUD_PILL_H + HUD_GAP) as f32;
            let speech_right = (HUD_CANVAS_W - HUD_MARGIN) as f32;
            let speech_bottom = speech_top + HUD_SPEECH_H as f32;
            let speech_radius = 12.0;
            canvas.draw_rounded_shadow(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                1.5,
                3.5,
                0.30,
            );
            canvas.fill_rounded_rect(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                HUD_SPEECH_BACKDROP,
                1.0,
            );
            canvas.stroke_rounded_rect(
                speech_left,
                speech_top,
                speech_right,
                speech_bottom,
                speech_radius,
                1.0,
                HUD_BORDER,
                0.88,
            );
            let bar_left = (HUD_MARGIN + 10) as f32;
            let bar_top = speech_top + 8.0;
            let bar_right = bar_left + 3.0;
            let bar_bottom = speech_bottom - 8.0;
            canvas.fill_rounded_rect(
                bar_left, bar_top, bar_right, bar_bottom, 1.5, state_rgb, 0.95,
            );
        }

        let mut pixels = canvas.into_pixels();
        if let Err(err) =
            unsafe { draw_hud_text(&mut pixels, width, height, label, metrics, speech) }
        {
            tracing::warn!("freefall overlay HUD text rendering failed: {err:#}");
        }
        (width as u32, height as u32, pixels)
    }

    fn colorref(rgb: (u8, u8, u8)) -> COLORREF {
        COLORREF((rgb.2 as u32) | ((rgb.1 as u32) << 8) | ((rgb.0 as u32) << 16))
    }

    unsafe fn create_hud_font(height: i32, weight: i32) -> HFONT {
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

    unsafe fn draw_hud_text(
        pixels: &mut [u8],
        width: i32,
        height: i32,
        label: &str,
        metrics: &str,
        speech: Option<&str>,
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

        let label_font = create_hud_font(-14, FW_SEMIBOLD.0 as i32);
        let metrics_font = create_hud_font(-11, 400);
        let speech_font = create_hud_font(-12, 400);

        if !metrics.is_empty() {
            draw_gdi_text(
                mem_dc,
                label,
                RECT {
                    left: 36,
                    top: 4,
                    right: 208,
                    bottom: 44,
                },
                HUD_TEXT_PRIMARY,
                label_font,
                DT_LEFT,
            );
            draw_gdi_text(
                mem_dc,
                metrics,
                RECT {
                    left: 212,
                    top: 4,
                    right: 354,
                    bottom: 44,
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
                    left: 36,
                    top: 4,
                    right: 354,
                    bottom: 44,
                },
                HUD_TEXT_PRIMARY,
                label_font,
                DT_LEFT,
            );
        }

        if let Some(speech) = speech {
            if !speech.trim().is_empty() {
                draw_gdi_text(
                    mem_dc,
                    speech,
                    RECT {
                        left: 27,
                        top: 50,
                        right: 354,
                        bottom: 80,
                    },
                    HUD_TEXT_PRIMARY,
                    speech_font,
                    DT_LEFT,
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

    unsafe fn create_thread_ui(shared: Arc<OverlayShared>) -> Result<OverlayThreadUi> {
        let hinstance: HINSTANCE = GetModuleHandleW(None)
            .context("GetModuleHandleW failed")?
            .into();
        register_overlay_class(hinstance)?;

        let hud_hwnd = create_overlay_window(hinstance, w!("Freefall Overlay HUD"))?;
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

        Ok(OverlayThreadUi {
            shared,
            hud_hwnd,
            effect_hwnd,
            ink_hwnd,
            timer_active: false,
            hud_visible: false,
            effect_visible: false,
            ink_visible: false,
            last_hud_key: None,
            demo: None,
        })
    }

    thread_local! {
        static OVERLAY_THREAD_UI: RefCell<Option<OverlayThreadUi>> = RefCell::new(None);
    }

    fn with_thread_ui<R>(f: impl FnOnce(&mut OverlayThreadUi) -> R) -> Option<R> {
        OVERLAY_THREAD_UI.with(|slot| {
            let mut guard = slot.borrow_mut();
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
            WM_APP_SHUTDOWN => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn overlay_thread_main(shared: Arc<OverlayShared>, ready_tx: SyncSender<Result<(), String>>) {
        let mut ui = match unsafe { create_thread_ui(Arc::clone(&shared)) } {
            Ok(ui) => ui,
            Err(err) => {
                let _ = ready_tx.send(Err(format!("{err:#}")));
                return;
            }
        };
        if let Err(err) = ui.refresh() {
            tracing::warn!("initial freefall overlay render failed: {err:#}");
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
            if !enabled {
                return Ok(Self {
                    shared: Arc::new(OverlayShared::new()),
                    thread: Mutex::new(None),
                    enabled: false,
                });
            }

            let shared = Arc::new(OverlayShared::new());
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
            if !self.enabled || self.shared.shutdown.load(Ordering::SeqCst) {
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
        fn hud_buffer_is_premultiplied_bgra() {
            let (width, height, pixels) = build_hud_pixels(
                "Listening",
                "cap 4.2ms | uia 1.1ms",
                OverlayBuddyState::Listening,
                Some("Ready on Windows 11"),
                0,
            );
            assert_eq!(pixels.len(), width as usize * height as usize * 4);
            for (index, pixel) in pixels.chunks_exact(4).enumerate() {
                let (b, g, r, a) = (pixel[0], pixel[1], pixel[2], pixel[3]);
                assert!(
                    b <= a && g <= a && r <= a,
                    "HUD pixel {index}: {b},{g},{r},{a}"
                );
            }
            assert!(pixels.chunks_exact(4).any(|pixel| pixel[3] == 255));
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
        shutdown: bool,
    }

    /// Cross-platform no-op overlay manager that still tracks animation state
    /// in memory so callers and CI exercise the same API on Linux.
    pub struct OverlayManager {
        enabled: bool,
        clock: Instant,
        state: Mutex<StubState>,
    }

    impl OverlayManager {
        pub fn new(enabled: bool) -> Result<Self> {
            Ok(Self {
                enabled,
                clock: Instant::now(),
                state: Mutex::new(StubState {
                    animator: OverlayAnimator::new(),
                    shutdown: false,
                }),
            })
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
        }

        pub fn play_demo(&self) {
            self.with_state(|stub, now| {
                stub.animator
                    .set_status("Landed".to_string(), OverlayBuddyState::Landed);
                stub.animator.set_metrics("demo | 60 fps".to_string());
                stub.animator
                    .set_speech("Ready on Windows 11".to_string(), 1800, now);
                stub.animator.trigger_click(0, 0, now);
            });
        }

        pub fn shutdown(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
        }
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
            OverlayBuddyState::Thinking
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
    fn drop_cursor_is_premultiplied_and_shaped() {
        let states = [
            OverlayBuddyState::Idle,
            OverlayBuddyState::Listening,
            OverlayBuddyState::Thinking,
            OverlayBuddyState::Acting,
            OverlayBuddyState::Hold,
            OverlayBuddyState::Error,
            OverlayBuddyState::Landed,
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
        let bounds = compute_effect_bounds(&animator, 0, 28).unwrap();
        assert_eq!(bounds, [-403, -203, 28, 28]);

        animator.trigger_click(-360, -160, 0);
        let union = compute_effect_bounds(&animator, 0, 56).unwrap();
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
        manager.shutdown();
        manager.shutdown();

        // Dropping an active manager must also stop the timer, destroy all
        // layered windows, and join the freefall-overlay thread without hanging.
        let dropped = OverlayManager::new(true).expect("create second Windows overlay manager");
        dropped.move_cursor(24, 16, 300);
        dropped.play_demo();
        drop(dropped);
    }
}
