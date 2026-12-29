use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use freefall_core::mapping::{DisplayMapping, VirtualDesktopBounds};
use freefall_core::protocol::DisplayInfo;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DisplayDetail {
    pub id: u32,
    pub device_name: String,
    pub adapter_name: String,
    pub primary: bool,
    pub is_virtual: bool,
    pub virtual_driver: Option<String>,
    pub left: i32,
    pub top: i32,
    pub width_px: i32,
    pub height_px: i32,
    pub scale: f64,
}

struct CachedDisplays {
    generation: u64,
    details: Arc<Vec<DisplayDetail>>,
}

struct CachedMapping {
    generation: u64,
    display_id: u32,
    shot_w: u32,
    shot_h: u32,
    mapping: DisplayMapping,
}

static DISPLAY_CACHE: OnceLock<Mutex<Option<CachedDisplays>>> = OnceLock::new();
static MAPPING_CACHE: OnceLock<Mutex<Option<CachedMapping>>> = OnceLock::new();
static DISPLAY_GENERATION: AtomicU64 = AtomicU64::new(1);
static DISPLAY_ENUMERATIONS: AtomicU64 = AtomicU64::new(0);

pub fn env_scale_hint() -> f64 {
    for var in ["FREEFALL_DISPLAY_SCALE", "GDK_SCALE", "QT_SCALE_FACTOR"] {
        if let Ok(raw) = std::env::var(var) {
            if let Ok(val) = raw.trim().parse::<f64>() {
                if (0.5..=4.0).contains(&val) {
                    return val;
                }
            }
        }
    }
    1.0
}

pub fn classify_virtual_display(adapter_name: &str, device_string: &str) -> Option<String> {
    let hay = format!("{adapter_name} {device_string}").to_ascii_lowercase();
    for (needle, label) in [
        ("xephyr", "Xephyr"),
        ("xvfb", "Xvfb"),
        ("virtual", "Virtual Output"),
        ("dummy", "Dummy Driver"),
        ("gamescope", "Gamescope"),
    ] {
        if hay.contains(needle) {
            return Some(label.to_string());
        }
    }
    None
}

fn fallback_display_detail() -> DisplayDetail {
    DisplayDetail {
        id: 1,
        device_name: "headless-0".to_string(),
        adapter_name: "Linux Headless Fallback".to_string(),
        primary: true,
        is_virtual: true,
        virtual_driver: Some("Headless".to_string()),
        left: 0,
        top: 0,
        width_px: 1920,
        height_px: 1080,
        scale: 1.0,
    }
}

pub fn parse_xrandr_details(text: &str, scale: f64) -> Vec<DisplayDetail> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 || parts[1] != "connected" {
            continue;
        }
        let name = parts[0];
        let primary = parts[2] == "primary";
        let geom_tok = parts.iter().skip(2).find(|tok| {
            tok.contains('x') && tok.contains('+') && tok.chars().next().is_some_and(|c| c.is_ascii_digit())
        });
        let Some(geom) = geom_tok else { continue };
        let Some((wh, xy)) = geom.split_once('+') else { continue };
        let Some((w_s, h_s)) = wh.split_once('x') else { continue };
        let Some((x_s, y_s)) = xy.split_once('+') else { continue };
        let (Ok(w), Ok(h), Ok(x), Ok(y)) = (
            w_s.parse::<i32>(),
            h_s.parse::<i32>(),
            x_s.parse::<i32>(),
            y_s.parse::<i32>(),
        ) else {
            continue;
        };
        if w <= 0 || h <= 0 {
            continue;
        }
        let virtual_driver = classify_virtual_display(name, geom);
        out.push(DisplayDetail {
            id: (out.len() as u32) + 1,
            device_name: name.to_string(),
            adapter_name: "X11 RandR".to_string(),
            primary,
            is_virtual: virtual_driver.is_some(),
            virtual_driver,
            left: x,
            top: y,
            width_px: w,
            height_px: h,
            scale,
        });
    }
    if !out.is_empty() && !out.iter().any(|d| d.primary) {
        out[0].primary = true;
    }
    out.sort_by_key(|d| (!d.primary, d.left, d.top));
    for (i, d) in out.iter_mut().enumerate() {
        d.id = (i as u32) + 1;
    }
    out
}

#[cfg(target_os = "linux")]
fn enumerate_x11_randr(scale: f64) -> Option<Vec<DisplayDetail>> {
    use x11rb::connection::Connection;
    use x11rb::protocol::randr::{ConnectionExt as _, GetCrtcInfoReply};
    use x11rb::protocol::xproto::Screen;

    if std::env::var_os("DISPLAY").is_none() {
        return None;
    }
    let (conn, screen_num) = x11rb::connect(None).ok()?;
    let screen: &Screen = &conn.setup().roots[screen_num];
    let root = screen.root;
    let display_env = std::env::var("DISPLAY").unwrap_or_default();
    let is_xephyr_like = display_env != ":0" && display_env != ":0.0";

    if let Ok(cookie) = conn.randr_get_screen_resources_current(root) {
        if let Ok(res) = cookie.reply() {
            let primary_out = conn
                .randr_get_output_primary(root)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| r.output)
                .unwrap_or(0);
            let mut details = Vec::new();
            for output in res.outputs {
                let Ok(info_cookie) = conn.randr_get_output_info(output, res.config_timestamp) else {
                    continue;
                };
                let Ok(info) = info_cookie.reply() else { continue };
                if info.crtc == 0 {
                    continue;
                }
                let Ok(crtc_cookie) = conn.randr_get_crtc_info(info.crtc, res.config_timestamp) else {
                    continue;
                };
                let Ok(crtc): Result<GetCrtcInfoReply, _> = crtc_cookie.reply() else {
                    continue;
                };
                if crtc.width == 0 || crtc.height == 0 {
                    continue;
                }
                let name = String::from_utf8_lossy(&info.name).to_string();
                let virtual_driver = classify_virtual_display(&name, "")
                    .or_else(|| is_xephyr_like.then(|| "Nested X11".to_string()));
                details.push(DisplayDetail {
                    id: (details.len() as u32) + 1,
                    device_name: name,
                    adapter_name: "X11 RandR".to_string(),
                    primary: output == primary_out,
                    is_virtual: virtual_driver.is_some(),
                    virtual_driver,
                    left: i32::from(crtc.x),
                    top: i32::from(crtc.y),
                    width_px: i32::from(crtc.width),
                    height_px: i32::from(crtc.height),
                    scale,
                });
            }
            if !details.is_empty() {
                if !details.iter().any(|d| d.primary) {
                    details[0].primary = true;
                }
                details.sort_by_key(|d| (!d.primary, d.left, d.top));
                for (i, d) in details.iter_mut().enumerate() {
                    d.id = (i as u32) + 1;
                }
                return Some(details);
            }
        }
    }

    // Fallback to root screen geometry when RandR is absent (e.g. minimal Xvfb).
    let virtual_driver = is_xephyr_like.then(|| "X11 Screen".to_string());
    Some(vec![DisplayDetail {
        id: 1,
        device_name: if display_env.is_empty() {
            "X11-root".to_string()
        } else {
            display_env
        },
        adapter_name: "X11 Core Screen".to_string(),
        primary: true,
        is_virtual: virtual_driver.is_some(),
        virtual_driver,
        left: 0,
        top: 0,
        width_px: i32::from(screen.width_in_pixels.max(1)),
        height_px: i32::from(screen.height_in_pixels.max(1)),
        scale,
    }])
}

#[cfg(not(target_os = "linux"))]
fn enumerate_x11_randr(_scale: f64) -> Option<Vec<DisplayDetail>> {
    None
}

pub fn enumerate_display_details() -> Result<Vec<DisplayDetail>> {
    DISPLAY_ENUMERATIONS.fetch_add(1, Ordering::Relaxed);
    let scale = env_scale_hint();
    if crate::wayland::is_native_wayland_host() {
        if let Some(details) = crate::wayland::wayland_list_displays() {
            return Ok(details);
        }
    }
    if let Some(details) = enumerate_x11_randr(scale) {
        return Ok(details);
    }
    if std::env::var_os("DISPLAY").is_some() {
        if let Ok(out) = Command::new("xrandr").arg("--query").output() {
            if out.status.success() {
                let parsed = parse_xrandr_details(&String::from_utf8_lossy(&out.stdout), scale);
                if !parsed.is_empty() {
                    return Ok(parsed);
                }
            }
        }
    }
    Ok(vec![fallback_display_detail()])
}

fn detail_to_info(d: &DisplayDetail) -> DisplayInfo {
    DisplayInfo {
        id: d.id,
        origin: [d.left as f64, d.top as f64],
        scale: d.scale,
        width_pt: d.width_px as f64 / d.scale,
        height_pt: d.height_px as f64 / d.scale,
    }
}

pub fn enumerate_displays() -> Result<Vec<DisplayInfo>> {
    Ok(enumerate_display_details()?
        .iter()
        .map(detail_to_info)
        .collect())
}

pub fn cached_display_details() -> Result<Arc<Vec<DisplayDetail>>> {
    let gen = DISPLAY_GENERATION.load(Ordering::Acquire);
    let cache = DISPLAY_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.generation == gen {
                return Ok(Arc::clone(&entry.details));
            }
        }
    }
    let details = Arc::new(enumerate_display_details()?);
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(CachedDisplays {
            generation: gen,
            details: Arc::clone(&details),
        });
    }
    Ok(details)
}

pub fn cached_displays() -> Result<Vec<DisplayInfo>> {
    let details = cached_display_details()?;
    Ok(details.iter().map(detail_to_info).collect())
}

pub fn cached_display_mapping(
    display_id: u32,
    shot_w: u32,
    shot_h: u32,
) -> Option<DisplayMapping> {
    let gen = DISPLAY_GENERATION.load(Ordering::Acquire);
    let cache = MAPPING_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.generation == gen
                && entry.display_id == display_id
                && entry.shot_w == shot_w
                && entry.shot_h == shot_h
            {
                return Some(entry.mapping);
            }
        }
    }
    let displays = cached_displays().ok()?;
    let disp = displays
        .iter()
        .find(|d| d.id == display_id)
        .or_else(|| displays.first())
        .cloned()?;
    let mapping = DisplayMapping {
        display_id: disp.id,
        origin_x: disp.origin[0],
        origin_y: disp.origin[1],
        width_pt: disp.width_pt,
        height_pt: disp.height_pt,
        scale: disp.scale,
        shot_w,
        shot_h,
    };
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(CachedMapping {
            generation: gen,
            display_id,
            shot_w,
            shot_h,
            mapping,
        });
    }
    Some(mapping)
}

pub fn invalidate_display_cache() {
    DISPLAY_GENERATION.fetch_add(1, Ordering::AcqRel);
    if let Some(cache) = DISPLAY_CACHE.get() {
        if let Ok(mut guard) = cache.lock() {
            *guard = None;
        }
    }
    if let Some(cache) = MAPPING_CACHE.get() {
        if let Ok(mut guard) = cache.lock() {
            *guard = None;
        }
    }
}

pub fn display_cache_generation() -> u64 {
    DISPLAY_GENERATION.load(Ordering::Acquire)
}

pub fn display_enumeration_count() -> u64 {
    DISPLAY_ENUMERATIONS.load(Ordering::Relaxed)
}

pub fn primary_work_area() -> (i32, i32, i32, i32) {
    if let Ok(details) = cached_display_details() {
        if let Some(primary) = details.iter().find(|d| d.primary).or_else(|| details.first()) {
            return (
                primary.left,
                primary.top,
                primary.left.saturating_add(primary.width_px),
                primary.top.saturating_add(primary.height_px),
            );
        }
    }
    (0, 0, 1920, 1080)
}

pub fn virtual_desktop_bounds() -> VirtualDesktopBounds {
    let Ok(details) = cached_display_details() else {
        return VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        };
    };
    if details.is_empty() {
        return VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        };
    }
    let min_x = details.iter().map(|d| d.left).min().unwrap_or(0);
    let min_y = details.iter().map(|d| d.top).min().unwrap_or(0);
    let max_x = details
        .iter()
        .map(|d| d.left.saturating_add(d.width_px))
        .max()
        .unwrap_or(1920);
    let max_y = details
        .iter()
        .map(|d| d.top.saturating_add(d.height_px))
        .max()
        .unwrap_or(1080);
    VirtualDesktopBounds {
        left: min_x,
        top: min_y,
        width: (max_x - min_x).max(1),
        height: (max_y - min_y).max(1),
    }
}

pub fn cursor_pos() -> Option<(i32, i32)> {
    #[cfg(target_os = "linux")]
    {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::ConnectionExt as _;

        if std::env::var_os("DISPLAY").is_none() {
            return None;
        }
        let (conn, screen_num) = x11rb::connect(None).ok()?;
        let root = conn.setup().roots[screen_num].root;
        let reply = conn.query_pointer(root).ok()?.reply().ok()?;
        return Some((i32::from(reply.root_x), i32::from(reply.root_y)));
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xrandr_primary_and_secondary() {
        let sample = "\
Screen 0: minimum 320 x 200, current 3840 x 1080, maximum 16384 x 16384
DP-1 connected 1920x1080+1920+0 (normal left inverted right) 527mm x 296mm
eDP-1 connected primary 1920x1080+0+0 (normal left inverted right) 309mm x 174mm
HDMI-1 disconnected
";
        let got = parse_xrandr_details(sample, 1.25);
        assert_eq!(got.len(), 2);
        assert!(got[0].primary);
        assert_eq!(got[0].device_name, "eDP-1");
        assert_eq!(got[0].width_px, 1920);
        assert_eq!(got[0].scale, 1.25);
        assert!(!got[1].primary);
        assert_eq!(got[1].left, 1920);
    }
}
