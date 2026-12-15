#[cfg(target_endian = "little")]
const RGB_MASK: u32 = 0x00FF_FFFF;
#[cfg(not(target_endian = "little"))]
const RGB_MASK: u32 = 0xFFFF_FF00;

const GATE_STEP: u32 = 4;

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
}
