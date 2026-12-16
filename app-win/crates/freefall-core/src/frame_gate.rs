#[cfg(target_endian = "little")]
const RGB_MASK: u32 = 0x00FF_FFFF;
#[cfg(not(target_endian = "little"))]
const RGB_MASK: u32 = 0xFFFF_FF00;

const GATE_STEP: u32 = 4;
/// Long edge of the sample grid `local_region_mad_bgra` walks: at most 48x48
/// probes per call, so local verification stays cheap on any frame size.
const LOCAL_SAMPLE_LONG_EDGE: u32 = 48;

#[derive(Debug, Clone)]
pub struct FrameGate {
    last_w: u32,
    last_h: u32,
    last_grid: Vec<u32>,
    last_sent_ts: Option<f64>,
    active_interval_s: f64,
    idle_interval_s: f64,
    threshold: u8,
}

impl FrameGate {
    pub fn new(active_fps: f64, idle_fps: f64) -> Self {
        Self {
            last_w: 0,
            last_h: 0,
            last_grid: Vec::new(),
            last_sent_ts: None,
            active_interval_s: 1.0 / active_fps.max(0.5),
            idle_interval_s: 1.0 / idle_fps.max(0.1),
            threshold: 6,
        }
    }

    pub fn evaluate(&mut self, rgba: &[u8], width: u32, height: u32, now_ts: f64, working: bool) -> Option<Option<[i32; 4]>> {
        let min_interval = if working { self.active_interval_s } else { self.idle_interval_s };
        self.evaluate_with_interval(rgba, width, height, now_ts, min_interval)
    }

    /// Same decision with the fps throttle lifted. A settle wait or click
    /// verification samples far below the frame period to catch a change that is
    /// only visible for a few dozen milliseconds; the fps gate would drop it.
    pub fn evaluate_unthrottled(&mut self, rgba: &[u8], width: u32, height: u32, now_ts: f64) -> Option<Option<[i32; 4]>> {
        self.evaluate_with_interval(rgba, width, height, now_ts, 0.0)
    }

    fn evaluate_with_interval(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        now_ts: f64,
        min_interval: f64,
    ) -> Option<Option<[i32; 4]>> {
        if let Some(prev_ts) = self.last_sent_ts {
            if now_ts - prev_ts < min_interval {
                return None;
            }
        }
        let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
        let grid_w = (width as usize).div_ceil(GATE_STEP as usize);
        let grid_h = (height as usize).div_ceil(GATE_STEP as usize);
        let grid_len = grid_w * grid_h;

        let changed = if width == 0
            || height == 0
            || rgba.len() < expected
            || self.last_w != width
            || self.last_h != height
            || self.last_grid.len() != grid_len
        {
            Some([0, 0, width as i32, height as i32])
        } else {
            diff_grid_bounding_box(&self.last_grid, rgba, width, height, self.threshold)
        };
        let force_heartbeat = self
            .last_sent_ts
            .map(|ts| now_ts - ts >= self.idle_interval_s)
            .unwrap_or(true);
        if changed.is_none() && !force_heartbeat {
            return None;
        }
        if width > 0 && height > 0 && rgba.len() >= expected {
            sample_grid_into(rgba, width, height, &mut self.last_grid);
            self.last_w = width;
            self.last_h = height;
        } else {
            self.last_w = 0;
            self.last_h = 0;
            self.last_grid.clear();
        }
        self.last_sent_ts = Some(now_ts);
        Some(changed)
    }
}

#[inline]
fn read_u32_pixel(bytes: &[u8], byte_idx: usize) -> u32 {
    u32::from_ne_bytes([
        bytes[byte_idx],
        bytes[byte_idx + 1],
        bytes[byte_idx + 2],
        bytes[byte_idx + 3],
    ])
}

#[inline]
fn rgb_diff_exceeds(p_u32: u32, c_u32: u32, threshold: u8) -> bool {
    if ((p_u32 ^ c_u32) & RGB_MASK) == 0 {
        return false;
    }
    let p = p_u32.to_ne_bytes();
    let c = c_u32.to_ne_bytes();
    p[0].abs_diff(c[0]) > threshold
        || p[1].abs_diff(c[1]) > threshold
        || p[2].abs_diff(c[2]) > threshold
}

fn sample_grid_into(rgba: &[u8], width: u32, height: u32, grid_out: &mut Vec<u32>) {
    let w = width as usize;
    let h = height as usize;
    let step = GATE_STEP as usize;
    let grid_w = w.div_ceil(step);
    let grid_h = h.div_ceil(step);
    grid_out.resize(grid_w * grid_h, 0);

    let px_count = w * h;
    let (head, u32s, _tail) = unsafe { rgba[..px_count * 4].align_to::<u32>() };
    if head.is_empty() && u32s.len() >= px_count {
        for gy in 0..grid_h {
            let src_row = &u32s[gy * step * w..];
            let dst_row = &mut grid_out[gy * grid_w..(gy + 1) * grid_w];
            for gx in 0..grid_w {
                dst_row[gx] = src_row[gx * step];
            }
        }
    } else {
        for gy in 0..grid_h {
            let row_off = gy * step * w * 4;
            let dst_row = &mut grid_out[gy * grid_w..(gy + 1) * grid_w];
            for gx in 0..grid_w {
                dst_row[gx] = read_u32_pixel(rgba, row_off + gx * step * 4);
            }
        }
    }
}

fn diff_grid_bounding_box(
    prev_grid: &[u32],
    curr_rgba: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
) -> Option<[i32; 4]> {
    let w = width as usize;
    let h = height as usize;
    let step = GATE_STEP as usize;
    let grid_w = w.div_ceil(step);
    let grid_h = h.div_ceil(step);
    let px_count = w * h;

    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;

    let (head, u32s, _tail) = unsafe { curr_rgba[..px_count * 4].align_to::<u32>() };
    if head.is_empty() && u32s.len() >= px_count {
        for gy in 0..grid_h {
            let y = (gy * step) as u32;
            let prev_row = &prev_grid[gy * grid_w..(gy + 1) * grid_w];
            let curr_row = &u32s[gy * step * w..];
            for gx in 0..grid_w {
                let p_u32 = prev_row[gx];
                let c_u32 = curr_row[gx * step];
                if rgb_diff_exceeds(p_u32, c_u32, threshold) {
                    let x = (gx * step) as u32;
                    any = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max((x + GATE_STEP).min(width));
                    max_y = max_y.max((y + GATE_STEP).min(height));
                }
            }
        }
    } else {
        for gy in 0..grid_h {
            let y = (gy * step) as u32;
            let row_off = gy * step * w * 4;
            let prev_row = &prev_grid[gy * grid_w..(gy + 1) * grid_w];
            for gx in 0..grid_w {
                let p_u32 = prev_row[gx];
                let c_u32 = read_u32_pixel(curr_rgba, row_off + gx * step * 4);
                if rgb_diff_exceeds(p_u32, c_u32, threshold) {
                    let x = (gx * step) as u32;
                    any = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max((x + GATE_STEP).min(width));
                    max_y = max_y.max((y + GATE_STEP).min(height));
                }
            }
        }
    }

    if !any {
        None
    } else {
        Some([
            min_x as i32,
            min_y as i32,
            (max_x.saturating_sub(min_x)).max(1) as i32,
            (max_y.saturating_sub(min_y)).max(1) as i32,
        ])
    }
}

pub fn diff_bounding_box(
    prev_rgba: &[u8],
    curr_rgba: &[u8],
    width: u32,
    height: u32,
    step_px: u32,
    threshold: u8,
) -> Option<[i32; 4]> {
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if prev_rgba.len() < expected || curr_rgba.len() < expected || width == 0 || height == 0 {
        return Some([0, 0, width as i32, height as i32]);
    }
    let step = step_px.max(1);
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;

    let px_count = (width as usize) * (height as usize);
    let (p_head, p_u32s, _p_tail) = unsafe { prev_rgba[..expected].align_to::<u32>() };
    let (c_head, c_u32s, _c_tail) = unsafe { curr_rgba[..expected].align_to::<u32>() };

    if p_head.is_empty() && c_head.is_empty() && p_u32s.len() >= px_count && c_u32s.len() >= px_count {
        let mut y = 0u32;
        while y < height {
            let row_off = (y as usize) * (width as usize);
            let mut x = 0u32;
            while x < width {
                let idx = row_off + (x as usize);
                if rgb_diff_exceeds(p_u32s[idx], c_u32s[idx], threshold) {
                    any = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max((x + step).min(width));
                    max_y = max_y.max((y + step).min(height));
                }
                x += step;
            }
            y += step;
        }
    } else {
        let mut y = 0u32;
        while y < height {
            let row_off = (y as usize) * (width as usize) * 4;
            let mut x = 0u32;
            while x < width {
                let idx = row_off + (x as usize) * 4;
                if rgb_diff_exceeds(read_u32_pixel(prev_rgba, idx), read_u32_pixel(curr_rgba, idx), threshold) {
                    any = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max((x + step).min(width));
                    max_y = max_y.max((y + step).min(height));
                }
                x += step;
            }
            y += step;
        }
    }

    if !any {
        None
    } else {
        Some([
            min_x as i32,
            min_y as i32,
            (max_x.saturating_sub(min_x)).max(1) as i32,
            (max_y.saturating_sub(min_y)).max(1) as i32,
        ])
    }
}

#[inline]
fn luminance_bgra(bytes: &[u8], byte_idx: usize) -> f64 {
    // BGRA byte order: 0 = B, 1 = G, 2 = R. BT.601 weights, alpha ignored.
    0.114 * bytes[byte_idx] as f64
        + 0.587 * bytes[byte_idx + 1] as f64
        + 0.299 * bytes[byte_idx + 2] as f64
}

/// Mean absolute luminance difference (`0.0..=255.0`) between two BGRA frames
/// inside the clamped box around `(cx, cy)`.
///
/// Only the click target is compared: the box is walked on a strided grid of at
/// most `LOCAL_SAMPLE_LONG_EDGE` probes per axis, so a blinking clock or a video
/// playing elsewhere on screen can neither mask nor fake local action
/// verification. Returns `None` when the frames are empty or shorter than
/// `width * height * 4` bytes.
pub fn local_region_mad_bgra(
    prev: &[u8],
    curr: &[u8],
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    radius_px: u32,
) -> Option<f64> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if prev.len() < expected || curr.len() < expected {
        return None;
    }
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let radius = radius_px.min(i32::MAX as u32) as i32;
    let x0 = cx.saturating_sub(radius).max(0);
    let y0 = cy.saturating_sub(radius).max(0);
    let x1 = cx.saturating_add(radius).min(max_x);
    let y1 = cy.saturating_add(radius).min(max_y);
    if x1 < x0 || y1 < y0 {
        return None;
    }
    let step_x = ((x1 - x0 + 1) as u32).div_ceil(LOCAL_SAMPLE_LONG_EDGE).max(1) as i32;
    let step_y = ((y1 - y0 + 1) as u32).div_ceil(LOCAL_SAMPLE_LONG_EDGE).max(1) as i32;
    let stride = (width as usize) * 4;

    let mut total = 0.0f64;
    let mut samples = 0u32;
    let mut y = y0;
    while y <= y1 {
        let row = (y as usize) * stride;
        let mut x = x0;
        while x <= x1 {
            let idx = row + (x as usize) * 4;
            total += (luminance_bgra(prev, idx) - luminance_bgra(curr, idx)).abs();
            samples += 1;
            x += step_x;
        }
        y += step_y;
    }
    if samples == 0 {
        return None;
    }
    Some((total / samples as f64).clamp(0.0, 255.0))
}

/// `true` when the local region around `(cx, cy)` changed by more than
/// `threshold` mean luminance levels. Unreadable frames never report a change.
pub fn has_local_region_changed(
    prev: &[u8],
    curr: &[u8],
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    radius_px: u32,
    threshold: f64,
) -> bool {
    local_region_mad_bgra(prev, curr, width, height, cx, cy, radius_px)
        .is_some_and(|mad| mad > threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_changed_region_and_skips_identical_frames_until_heartbeat() {
        let mut gate = FrameGate::new(10.0, 1.0);
        let frame_a = vec![10u8; 64 * 64 * 4];
        assert_eq!(gate.evaluate(&frame_a, 64, 64, 0.0, true), Some(Some([0, 0, 64, 64])));
        // Identical immediately after -> skipped
        assert_eq!(gate.evaluate(&frame_a, 64, 64, 0.2, true), None);
        // Heartbeat at idle interval
        assert_eq!(gate.evaluate(&frame_a, 64, 64, 1.1, true), Some(None));
        // Small localized change
        let mut frame_b = frame_a.clone();
        let idx = (20 * 64 + 16) * 4;
        frame_b[idx] = 220;
        let rect = gate.evaluate(&frame_b, 64, 64, 1.25, true).unwrap().unwrap();
        assert!(rect[0] <= 16 && rect[1] <= 20);
    }

    #[test]
    fn ignores_alpha_only_changes_and_works_on_bgra_pixels() {
        let frame_a = vec![100u8; 32 * 32 * 4];
        let mut frame_alpha = frame_a.clone();
        for px in frame_alpha.chunks_exact_mut(4) {
            px[3] = 0; // different alpha only, RGB identical
        }
        assert_eq!(diff_bounding_box(&frame_a, &frame_alpha, 32, 32, 4, 6), None);

        let mut frame_blue = frame_a.clone();
        let idx = (12 * 32 + 8) * 4;
        frame_blue[idx] = 10; // B channel change in BGRA
        let rect = diff_bounding_box(&frame_a, &frame_blue, 32, 32, 4, 6).unwrap();
        assert_eq!(rect, [8, 12, 4, 4]);
    }

    #[test]
    fn frame_gate_matches_diff_bounding_box_on_odd_sizes_and_alpha_only() {
        let (w, h) = (77u32, 53u32);
        let frame_a = vec![80u8; (w * h * 4) as usize];
        let mut gate = FrameGate::new(60.0, 2.0);
        assert_eq!(gate.evaluate(&frame_a, w, h, 0.0, true), Some(Some([0, 0, w as i32, h as i32])));

        // Alpha-only edit on sampled points must be ignored just like diff_bounding_box
        let mut alpha_only = frame_a.clone();
        for px in alpha_only.chunks_exact_mut(4) {
            px[3] = 12;
        }
        assert_eq!(gate.evaluate(&alpha_only, w, h, 0.1, true), None);

        // Two localized edits including bottom-right boundary
        let mut frame_b = frame_a.clone();
        for &(x, y) in &[(16usize, 12usize), (76usize, 52usize)] {
            let idx = (y * (w as usize) + x) * 4;
            frame_b[idx + 1] = 210;
        }
        let expected = diff_bounding_box(&frame_a, &frame_b, w, h, 4, 6);
        let actual = gate.evaluate(&frame_b, w, h, 0.2, true).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn local_region_mad_ignores_far_changes_and_flags_the_click_box() {
        let (w, h) = (200u32, 150u32);
        let base = vec![40u8; (w * h * 4) as usize];
        let (cx, cy, radius) = (100i32, 75i32, 24u32);
        let threshold = 2.0;

        assert_eq!(
            local_region_mad_bgra(&base, &base, w, h, cx, cy, radius),
            Some(0.0)
        );

        // A blinking clock or a playing video far from the click target is not
        // local action: the click box sees zero difference.
        let mut far = base.clone();
        for y in 0..12usize {
            for x in 0..12usize {
                let idx = (y * (w as usize) + x) * 4;
                far[idx] = 250;
                far[idx + 1] = 250;
                far[idx + 2] = 250;
            }
        }
        assert_eq!(
            local_region_mad_bgra(&base, &far, w, h, cx, cy, radius),
            Some(0.0)
        );
        assert!(!has_local_region_changed(
            &base, &far, w, h, cx, cy, radius, threshold
        ));

        // A change inside radius_px is the local change worth verifying.
        let mut near = base.clone();
        for y in 67usize..83usize {
            for x in 92usize..108usize {
                let idx = (y * (w as usize) + x) * 4;
                near[idx] = 220;
                near[idx + 1] = 220;
                near[idx + 2] = 220;
            }
        }
        let mad = local_region_mad_bgra(&base, &near, w, h, cx, cy, radius).unwrap();
        assert!(mad > threshold, "local click MAD {mad} must exceed {threshold}");
        assert!(has_local_region_changed(
            &base, &near, w, h, cx, cy, radius, threshold
        ));

        // Far activity can neither mask the local change...
        let mut both = near.clone();
        for px in both.iter_mut().take(64 * 4) {
            *px = 7;
        }
        let mad_both = local_region_mad_bgra(&base, &both, w, h, cx, cy, radius).unwrap();
        assert!(mad_both > threshold, "far noise must not mask the local MAD");

        // ...nor fake one when the box sits somewhere else.
        assert_eq!(
            local_region_mad_bgra(&base, &near, w, h, cx + 90, cy, radius),
            Some(0.0)
        );

        // Boxes on the frame edge clamp instead of dropping the check.
        let mut corner_block = base.clone();
        for y in (h as usize - 12)..(h as usize) {
            for x in (w as usize - 12)..(w as usize) {
                let idx = (y * (w as usize) + x) * 4;
                corner_block[idx] = 255;
                corner_block[idx + 1] = 255;
                corner_block[idx + 2] = 255;
            }
        }
        assert!(has_local_region_changed(
            &base,
            &corner_block,
            w,
            h,
            w as i32 - 1,
            h as i32 - 1,
            8,
            threshold
        ));

        // Unreadable frames report nothing instead of panicking.
        assert_eq!(local_region_mad_bgra(&base, &base, 0, 0, cx, cy, radius), None);
        assert_eq!(
            local_region_mad_bgra(&base[..16], &base, w, h, cx, cy, radius),
            None
        );
        assert!(!has_local_region_changed(
            &base[..16],
            &base,
            w,
            h,
            cx,
            cy,
            radius,
            threshold
        ));
    }
}
