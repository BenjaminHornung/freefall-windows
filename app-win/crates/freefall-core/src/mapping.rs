#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualDesktopBounds {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayMapping {
    pub display_id: u32,
    pub origin_x: f64,
    pub origin_y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub shot_w: u32,
    pub shot_h: u32,
}

impl DisplayMapping {
    pub fn to_global_pt(&self, x: f64, y: f64) -> (f64, f64) {
        let clamped_x = x.clamp(0.0, (self.shot_w.saturating_sub(1)) as f64);
        let clamped_y = y.clamp(0.0, (self.shot_h.saturating_sub(1)) as f64);
        let gx = self.origin_x + (clamped_x + 0.5) * self.width_pt / (self.shot_w.max(1) as f64);
        let gy = self.origin_y + (clamped_y + 0.5) * self.height_pt / (self.shot_h.max(1) as f64);
        ((gx * 10.0).round() / 10.0, (gy * 10.0).round() / 10.0)
    }

    pub fn to_physical_px(&self, x: f64, y: f64) -> (i32, i32) {
        let (gx, gy) = self.to_global_pt(x, y);
        ((gx * self.scale).round() as i32, (gy * self.scale).round() as i32)
    }
}

pub fn to_sendinput_abs(phys_x: i32, phys_y: i32, desktop: VirtualDesktopBounds) -> (i32, i32) {
    let w = desktop.width.max(1) as i64;
    let h = desktop.height.max(1) as i64;
    let nx = (((phys_x as i64 - desktop.left as i64) * 65_535) + (w / 2)) / w;
    let ny = (((phys_y as i64 - desktop.top as i64) * 65_535) + (h / 2)) / h;
    (nx.clamp(0, 65_535) as i32, ny.clamp(0, 65_535) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_negative_origin_scaled_secondary_display_to_sendinput_abs() {
        let left_display = DisplayMapping {
            display_id: 2,
            origin_x: -1280.0,
            origin_y: 0.0,
            width_pt: 1280.0,
            height_pt: 720.0,
            scale: 1.5,
            shot_w: 1280,
            shot_h: 720,
        };
        let (gx, gy) = left_display.to_global_pt(640.0, 360.0);
        assert!(gx < 0.0 && gy > 0.0);
        let (px, py) = left_display.to_physical_px(0.0, 0.0);
        let desktop = VirtualDesktopBounds {
            left: -1920,
            top: 0,
            width: 1920 + 2560,
            height: 1440,
        };
        let (ax, ay) = to_sendinput_abs(px, py, desktop);
        assert!(ax >= 0 && ax < 100);
        assert!(ay >= 0 && ay < 100);
    }
}
