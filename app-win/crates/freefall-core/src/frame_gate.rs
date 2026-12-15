#[derive(Debug, Clone)]
pub struct FrameGate {
    last_w: u32,
    last_h: u32,
    last_rgba: Vec<u8>,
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
            last_rgba: Vec::new(),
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
        let changed = if self.last_w != width || self.last_h != height || self.last_rgba.len() != rgba.len() {
            Some([0, 0, width as i32, height as i32])
        } else {
            diff_bounding_box(&self.last_rgba, rgba, width, height, 4, self.threshold)
        };
        let force_heartbeat = self
            .last_sent_ts
            .map(|ts| now_ts - ts >= self.idle_interval_s)
            .unwrap_or(true);
        if changed.is_none() && !force_heartbeat {
            return None;
        }
        self.last_w = width;
        self.last_h = height;
        self.last_rgba.resize(rgba.len(), 0);
        self.last_rgba.copy_from_slice(rgba);
        self.last_sent_ts = Some(now_ts);
        Some(changed)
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
    const RGB_MASK: u32 = if cfg!(target_endian = "little") {
        0x00FF_FFFF
    } else {
        0xFFFF_FF00
    };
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

    let mut y = 0u32;
    while y < height {
        let row_off = (y as usize) * (width as usize) * 4;
        let mut x = 0u32;
        while x < width {
            let idx = row_off + (x as usize) * 4;
            let p_u32 = u32::from_ne_bytes([
                prev_rgba[idx],
                prev_rgba[idx + 1],
                prev_rgba[idx + 2],
                prev_rgba[idx + 3],
            ]);
            let c_u32 = u32::from_ne_bytes([
                curr_rgba[idx],
                curr_rgba[idx + 1],
                curr_rgba[idx + 2],
                curr_rgba[idx + 3],
            ]);
            if ((p_u32 ^ c_u32) & RGB_MASK) != 0
                && (prev_rgba[idx].abs_diff(curr_rgba[idx]) > threshold
                    || prev_rgba[idx + 1].abs_diff(curr_rgba[idx + 1]) > threshold
                    || prev_rgba[idx + 2].abs_diff(curr_rgba[idx + 2]) > threshold)
            {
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
}
