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
        self.last_rgba.clear();
        self.last_rgba.extend_from_slice(rgba);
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
    let thr = threshold as i16;

    let mut y = 0u32;
    while y < height {
        let row_off = (y as usize) * (width as usize) * 4;
        let mut x = 0u32;
        while x < width {
            let idx = row_off + (x as usize) * 4;
            let dr = (prev_rgba[idx] as i16 - curr_rgba[idx] as i16).abs();
            let dg = (prev_rgba[idx + 1] as i16 - curr_rgba[idx + 1] as i16).abs();
            let db = (prev_rgba[idx + 2] as i16 - curr_rgba[idx + 2] as i16).abs();
            if dr > thr || dg > thr || db > thr {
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
}
