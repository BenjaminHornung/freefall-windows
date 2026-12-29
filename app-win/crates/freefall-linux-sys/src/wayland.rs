//! Native Linux Wayland session detection, compositor adapters (Hyprland / Sway / KDE),
//! `xdg-desktop-portal` ScreenCast + RemoteDesktop (`zbus` pure-Rust D-Bus), `grim`
//! fast-path capture, and non-spamming `org.freedesktop.Notifications` HUD delivery.

#[cfg(target_os = "linux")]
use std::collections::HashMap;
use std::process::{Command, Stdio};
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use freefall_core::commands::{MouseButton, ParsedCommand};
use freefall_core::mapping::{DisplayMapping, VirtualDesktopBounds};
use freefall_core::traits::{PixelFormat, RawFrame, WindowSummary};
use serde_json::Value as JsonValue;

use crate::displays::{classify_virtual_display, DisplayDetail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxSessionBackend {
    X11,
    WaylandWlroots,
    WaylandPortal,
    Headless,
}

impl LinuxSessionBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::X11 => "x11",
            Self::WaylandWlroots => "wayland-wlroots",
            Self::WaylandPortal => "wayland-portal",
            Self::Headless => "headless",
        }
    }

    pub fn input_backend_name(self) -> &'static str {
        match self {
            Self::X11 => "x11-xtest",
            Self::WaylandWlroots => "wayland-portal",
            Self::WaylandPortal => "wayland-portal",
            Self::Headless => "linux-headless",
        }
    }

    pub fn is_wayland(self) -> bool {
        matches!(self, Self::WaylandWlroots | Self::WaylandPortal)
    }
}

pub fn detect_session_backend_from_env(
    freefall_display: Option<&str>,
    xephyr_active: bool,
    wayland_display: Option<&str>,
    xdg_session_type: Option<&str>,
    display: Option<&str>,
    hyprland_sig: Option<&str>,
    swaysock: Option<&str>,
    has_grim: bool,
) -> LinuxSessionBackend {
    if xephyr_active || freefall_display.is_some_and(|s| !s.trim().is_empty()) {
        return LinuxSessionBackend::X11;
    }
    let wayland = wayland_display.is_some_and(|s| !s.trim().is_empty())
        || xdg_session_type
            .map(|s| s.trim().eq_ignore_ascii_case("wayland"))
            .unwrap_or(false);
    if wayland {
        let wlroots = hyprland_sig.is_some_and(|s| !s.trim().is_empty())
            || swaysock.is_some_and(|s| !s.trim().is_empty())
            || has_grim;
        if wlroots {
            return LinuxSessionBackend::WaylandWlroots;
        }
        return LinuxSessionBackend::WaylandPortal;
    }
    if display.is_some_and(|s| !s.trim().is_empty()) {
        return LinuxSessionBackend::X11;
    }
    LinuxSessionBackend::Headless
}

pub fn binary_in_path(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(name).is_file())
}

pub fn detect_session_backend() -> LinuxSessionBackend {
    let xephyr_active = crate::workspace::active_xephyr_display().is_some();
    detect_session_backend_from_env(
        std::env::var("FREEFALL_DISPLAY").ok().as_deref(),
        xephyr_active,
        std::env::var("WAYLAND_DISPLAY").ok().as_deref(),
        std::env::var("XDG_SESSION_TYPE").ok().as_deref(),
        std::env::var("DISPLAY").ok().as_deref(),
        std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok().as_deref(),
        std::env::var("SWAYSOCK").ok().as_deref(),
        binary_in_path("grim"),
    )
}

pub fn input_backend_name() -> &'static str {
    detect_session_backend().input_backend_name()
}

pub fn is_native_wayland_host() -> bool {
    detect_session_backend().is_wayland()
}

/// Format a deterministic D-Bus portal Request path from the unique connection name
/// (e.g. `":1.42"`) and handle token (e.g. `"freefall_123_1"`).
pub fn portal_request_object_path(unique_name: &str, handle_token: &str) -> String {
    let sender = unique_name.trim_start_matches(':').replace('.', "_");
    format!("/org/freedesktop/portal/desktop/request/{sender}/{handle_token}")
}

/// Parse a binary PPM P6 image (`P6\nW H\n255\n<RGB...>`) into packed BGRA pixels.
pub fn parse_ppm_p6_to_bgra(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut idx = 0usize;
    let mut tokens: Vec<String> = Vec::with_capacity(4);
    while tokens.len() < 4 {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            bail!("truncated PPM header");
        }
        if bytes[idx] == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() && bytes[idx] != b'#' {
            idx += 1;
        }
        tokens.push(String::from_utf8_lossy(&bytes[start..idx]).to_string());
    }
    if tokens[0] != "P6" {
        bail!("expected PPM P6 magic, got {:?}", tokens[0]);
    }
    let width: u32 = tokens[1]
        .parse()
        .map_err(|_| anyhow!("invalid PPM width {:?}", tokens[1]))?;
    let height: u32 = tokens[2]
        .parse()
        .map_err(|_| anyhow!("invalid PPM height {:?}", tokens[2]))?;
    let maxval: u32 = tokens[3]
        .parse()
        .map_err(|_| anyhow!("invalid PPM maxval {:?}", tokens[3]))?;
    if width == 0 || height == 0 || maxval != 255 {
        bail!("unsupported PPM dimensions/maxval: {width}x{height} maxval={maxval}");
    }
    // Exactly one whitespace byte separates maxval from raw RGB samples.
    if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    let rgb_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow!("PPM dimensions overflow"))?;
    let rgb = bytes
        .get(idx..idx + rgb_len)
        .ok_or_else(|| anyhow!("truncated PPM pixel data"))?;
    let mut bgra = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for px in rgb.chunks_exact(3) {
        bgra.push(px[2]);
        bgra.push(px[1]);
        bgra.push(px[0]);
        bgra.push(255);
    }
    Ok((width, height, bgra))
}

/// Parse `hyprctl -j monitors` output into normalized `DisplayDetail` records.
pub fn parse_hyprctl_monitors(text: &str) -> Vec<DisplayDetail> {
    let Ok(JsonValue::Array(items)) = serde_json::from_str::<JsonValue>(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if item.get("disabled").and_then(JsonValue::as_bool) == Some(true) {
            continue;
        }
        let width = item.get("width").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let height = item.get("height").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        if width <= 0 || height <= 0 {
            continue;
        }
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("wayland-0")
            .to_string();
        let left = item.get("x").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let top = item.get("y").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let scale = item
            .get("scale")
            .and_then(JsonValue::as_f64)
            .filter(|s| (0.5..=4.0).contains(s))
            .unwrap_or(1.0);
        let primary = item
            .get("focused")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let virtual_driver = classify_virtual_display(&name, "");
        out.push(DisplayDetail {
            id: (out.len() as u32) + 1,
            device_name: name,
            adapter_name: "Wayland Hyprland".to_string(),
            primary,
            is_virtual: virtual_driver.is_some(),
            virtual_driver,
            left,
            top,
            width_px: width,
            height_px: height,
            scale,
        });
    }
    normalize_displays(out)
}

/// Parse `swaymsg -t get_outputs` JSON output into normalized `DisplayDetail` records.
pub fn parse_sway_outputs(text: &str) -> Vec<DisplayDetail> {
    let Ok(JsonValue::Array(items)) = serde_json::from_str::<JsonValue>(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if item.get("active").and_then(JsonValue::as_bool) == Some(false) {
            continue;
        }
        let Some(rect) = item.get("rect").and_then(JsonValue::as_object) else {
            continue;
        };
        let width = rect.get("width").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let height = rect.get("height").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        if width <= 0 || height <= 0 {
            continue;
        }
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("wayland-0")
            .to_string();
        let left = rect.get("x").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let top = rect.get("y").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
        let scale = item
            .get("scale")
            .and_then(JsonValue::as_f64)
            .filter(|s| (0.5..=4.0).contains(s))
            .unwrap_or(1.0);
        let primary = item
            .get("focused")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let virtual_driver = classify_virtual_display(&name, "");
        out.push(DisplayDetail {
            id: (out.len() as u32) + 1,
            device_name: name,
            adapter_name: "Wayland Sway".to_string(),
            primary,
            is_virtual: virtual_driver.is_some(),
            virtual_driver,
            left,
            top,
            width_px: width,
            height_px: height,
            scale,
        });
    }
    normalize_displays(out)
}

fn normalize_displays(mut out: Vec<DisplayDetail>) -> Vec<DisplayDetail> {
    if !out.is_empty() && !out.iter().any(|d| d.primary) {
        out[0].primary = true;
    }
    out.sort_by_key(|d| (!d.primary, d.left, d.top));
    for (i, d) in out.iter_mut().enumerate() {
        d.id = (i as u32) + 1;
    }
    out
}

/// Parse `hyprctl -j clients` JSON into `WindowSummary` entries.
pub fn parse_hyprctl_clients(text: &str) -> Vec<WindowSummary> {
    let Ok(JsonValue::Array(items)) = serde_json::from_str::<JsonValue>(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if item.get("mapped").and_then(JsonValue::as_bool) == Some(false)
            || item.get("hidden").and_then(JsonValue::as_bool) == Some(true)
        {
            continue;
        }
        let addr_str = item
            .get("address")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .trim();
        let id = u64::from_str_radix(addr_str.trim_start_matches("0x"), 16).unwrap_or(0);
        if id == 0 {
            continue;
        }
        let at = item.get("at").and_then(JsonValue::as_array);
        let size = item.get("size").and_then(JsonValue::as_array);
        let (x, y) = match at {
            Some(a) if a.len() >= 2 => (
                a[0].as_i64().unwrap_or(0) as i32,
                a[1].as_i64().unwrap_or(0) as i32,
            ),
            _ => (0, 0),
        };
        let (w, h) = match size {
            Some(s) if s.len() >= 2 => (
                s[0].as_i64().unwrap_or(0) as i32,
                s[1].as_i64().unwrap_or(0) as i32,
            ),
            _ => (0, 0),
        };
        if w <= 0 || h <= 0 {
            continue;
        }
        let pid = item.get("pid").and_then(JsonValue::as_u64).unwrap_or(0) as u32;
        let exe = item
            .get("class")
            .or_else(|| item.get("initialClass"))
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        let title = item
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        out.push(WindowSummary {
            id,
            pid,
            exe,
            title,
            rect: [x, y, w, h],
        });
    }
    out
}

/// Recursively extract leaf windows from `swaymsg -t get_tree` JSON.
pub fn parse_sway_tree_windows(text: &str) -> Vec<WindowSummary> {
    fn walk(node: &JsonValue, out: &mut Vec<WindowSummary>) {
        let node_type = node
            .get("type")
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        let pid = node.get("pid").and_then(JsonValue::as_u64).unwrap_or(0) as u32;
        if matches!(node_type, "con" | "floating_con") && pid > 0 {
            let visible = node
                .get("visible")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            if visible {
                if let Some(rect) = node.get("rect").and_then(JsonValue::as_object) {
                    let x = rect.get("x").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
                    let y = rect.get("y").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
                    let w = rect.get("width").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
                    let h = rect.get("height").and_then(JsonValue::as_i64).unwrap_or(0) as i32;
                    let id = node.get("id").and_then(JsonValue::as_u64).unwrap_or(0);
                    if id > 0 && w > 0 && h > 0 {
                        let exe = node
                            .get("app_id")
                            .and_then(JsonValue::as_str)
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                node.get("window_properties")
                                    .and_then(|wp| wp.get("class"))
                                    .and_then(JsonValue::as_str)
                            })
                            .unwrap_or_default()
                            .to_string();
                        let title = node
                            .get("name")
                            .and_then(JsonValue::as_str)
                            .unwrap_or_default()
                            .to_string();
                        out.push(WindowSummary {
                            id,
                            pid,
                            exe,
                            title,
                            rect: [x, y, w, h],
                        });
                    }
                }
            }
        }
        for key in ["nodes", "floating_nodes"] {
            if let Some(children) = node.get(key).and_then(JsonValue::as_array) {
                for child in children {
                    walk(child, out);
                }
            }
        }
    }
    let Ok(root) = serde_json::from_str::<JsonValue>(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    walk(&root, &mut out);
    out
}

pub fn wayland_list_displays() -> Option<Vec<DisplayDetail>> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl").args(["-j", "monitors"]).output() {
            if out.status.success() {
                let parsed = parse_hyprctl_monitors(&String::from_utf8_lossy(&out.stdout));
                if !parsed.is_empty() {
                    return Some(parsed);
                }
            }
        }
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        if let Ok(out) = Command::new("swaymsg").args(["-t", "get_outputs"]).output() {
            if out.status.success() {
                let parsed = parse_sway_outputs(&String::from_utf8_lossy(&out.stdout));
                if !parsed.is_empty() {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

pub fn wayland_list_windows() -> Option<Vec<WindowSummary>> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl").args(["-j", "clients"]).output() {
            if out.status.success() {
                return Some(parse_hyprctl_clients(&String::from_utf8_lossy(&out.stdout)));
            }
        }
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        if let Ok(out) = Command::new("swaymsg").args(["-t", "get_tree"]).output() {
            if out.status.success() {
                return Some(parse_sway_tree_windows(&String::from_utf8_lossy(&out.stdout)));
            }
        }
    }
    None
}

pub fn wayland_cursor_pos() -> Option<(i32, i32)> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl").arg("cursorpos").output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some((xs, ys)) = s.trim().split_once(',') {
                    if let (Ok(x), Ok(y)) = (xs.trim().parse::<i32>(), ys.trim().parse::<i32>()) {
                        return Some((x, y));
                    }
                }
            }
        }
    }
    None
}

pub fn wayland_focus_window(wid: u64) -> Result<()> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        let arg = format!("address:0x{wid:x}");
        let st = Command::new("hyprctl")
            .args(["dispatch", "focuswindow", &arg])
            .status()?;
        if st.success() {
            return Ok(());
        }
        bail!("hyprctl focuswindow failed for {arg}");
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        let cmd = format!("[con_id={wid}] focus");
        let st = Command::new("swaymsg").arg(&cmd).status()?;
        if st.success() {
            return Ok(());
        }
        bail!("swaymsg focus failed for con_id={wid}");
    }
    if binary_in_path("kdotool") {
        let st = Command::new("kdotool")
            .args(["windowactivate", &wid.to_string()])
            .status()?;
        if st.success() {
            return Ok(());
        }
    }
    bail!("Wayland window focus requires Hyprland (hyprctl), Sway (swaymsg), or KDE (kdotool)")
}

pub fn wayland_set_maximized(wid: u64, maximize: bool) -> Result<()> {
    wayland_focus_window(wid)?;
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        let mode = if maximize { "1" } else { "0" };
        let st = Command::new("hyprctl")
            .args(["dispatch", "fullscreenstate", mode, "0"])
            .status()?;
        if st.success() {
            return Ok(());
        }
        // Fallback for older Hyprland versions supporting `fullscreen 1`.
        let _ = Command::new("hyprctl")
            .args(["dispatch", "fullscreen", "1"])
            .status();
        return Ok(());
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        let state = if maximize { "enable" } else { "disable" };
        let cmd = format!("[con_id={wid}] fullscreen {state}");
        let st = Command::new("swaymsg").arg(&cmd).status()?;
        if st.success() {
            return Ok(());
        }
    }
    bail!("Wayland maximize/restore requires Hyprland or Sway")
}

/// Map a Freefall mouse button to a Linux evdev button code (for Portal RemoteDesktop).
pub fn linux_evdev_button_code(btn: MouseButton) -> i32 {
    match btn {
        MouseButton::Left => 0x110,   // BTN_LEFT
        MouseButton::Right => 0x111,  // BTN_RIGHT
        MouseButton::Middle => 0x112, // BTN_MIDDLE
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn run_dbus_blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::Builder::new()
            .name("freefall-dbus".into())
            .spawn(f)?
            .join()
            .map_err(|_| anyhow!("D-Bus helper thread panicked"))
    } else {
        Ok(f())
    }
}

/// Capture the Wayland desktop via `grim` (wlroots/Hyprland/Sway) or Portal PipeWire/Screenshot.
pub fn capture_wayland_raw(display_id: u32, output_name: Option<&str>) -> Result<RawFrame> {
    if binary_in_path("grim") {
        let mut cmd = Command::new("grim");
        if let Some(out_name) = output_name.filter(|s| !s.is_empty() && *s != "headless-0") {
            cmd.args(["-o", out_name]);
        }
        cmd.args(["-t", "ppm", "-"]);
        let out = cmd
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| anyhow!("grim spawn failed: {e}"))?;
        if out.status.success() {
            let (w, h, pixels) = parse_ppm_p6_to_bgra(&out.stdout)?;
            return Ok(RawFrame {
                width: w,
                height: h,
                format: PixelFormat::Bgra,
                pixels,
                display_id,
                scale: crate::displays::env_scale_hint(),
                region: None,
                windows: None,
                os_changed_rect: None,
            });
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(Ok(frame)) = run_dbus_blocking(move || portal_dbus::capture_via_portal(display_id))
        {
            return Ok(frame);
        }
    }

    bail!(
        "Wayland screen capture requires `grim` (wlroots/Hyprland/Sway) or xdg-desktop-portal + gstreamer (`gst-launch-1.0` with `pipewiresrc`)"
    )
}

/// Execute a Drive input command over the Wayland `xdg-desktop-portal` RemoteDesktop session.
pub fn execute_wayland_drive(
    cmd: &ParsedCommand,
    mapping: &DisplayMapping,
    _desktop: VirtualDesktopBounds,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let cmd_owned = cmd.clone();
        let mapping_owned = mapping.clone();
        run_dbus_blocking(move || portal_dbus::execute_drive(&cmd_owned, &mapping_owned))?
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (cmd, mapping);
        bail!("Wayland RemoteDesktop portal only runs on Linux")
    }
}

/// Release any held keys/buttons on an active Wayland RemoteDesktop portal session.
pub fn release_wayland_inputs(keys: &[String], buttons: &[MouseButton]) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let keys_owned = keys.to_vec();
        let buttons_owned = buttons.to_vec();
        run_dbus_blocking(move || portal_dbus::release_inputs(&keys_owned, &buttons_owned))?
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (keys, buttons);
        Ok(())
    }
}

/// Send or update a single non-spamming desktop notification via `org.freedesktop.Notifications`.
/// Reuses one notification ID per process so status/HUD updates replace in place.
pub fn notify_desktop_hud(summary: &str, body: &str, expire_ms: i32) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let s = summary.to_string();
        let b = body.to_string();
        run_dbus_blocking(move || portal_dbus::notify_desktop_hud(&s, &b, expire_ms))?
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (summary, body, expire_ms);
        Ok(())
    }
}

/// Close the active Freefall desktop HUD notification (if any).
pub fn close_desktop_hud() {
    #[cfg(target_os = "linux")]
    {
        let _ = run_dbus_blocking(portal_dbus::close_desktop_hud);
    }
}

#[cfg(target_os = "linux")]
mod portal_dbus {
    use super::*;
    use std::path::PathBuf;
    use zbus::blocking::{Connection, Proxy};
    use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};

    const PORTAL_DEST: &str = "org.freedesktop.portal.Desktop";
    const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
    const RD_IFACE: &str = "org.freedesktop.portal.RemoteDesktop";
    const SC_IFACE: &str = "org.freedesktop.portal.ScreenCast";
    const REQ_IFACE: &str = "org.freedesktop.portal.Request";

    const NOTIFY_DEST: &str = "org.freedesktop.Notifications";
    const NOTIFY_PATH: &str = "/org/freedesktop/Notifications";
    const NOTIFY_IFACE: &str = "org.freedesktop.Notifications";

    static TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);
    static HUD_NOTIFY_ID: AtomicU32 = AtomicU32::new(0);
    static PORTAL_SESSION: OnceLock<Mutex<Option<PortalSession>>> = OnceLock::new();

    struct PortalSession {
        conn: Connection,
        session_path: OwnedObjectPath,
        stream_node_id: Option<u32>,
    }

    fn next_token(prefix: &str) -> String {
        let n = TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("freefall_{prefix}_{}_{n}", std::process::id())
    }

    fn restore_token_path() -> Option<PathBuf> {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
        Some(base.join("freefall").join("wayland_portal_token"))
    }

    fn load_restore_token() -> Option<String> {
        let path = restore_token_path()?;
        let raw = std::fs::read_to_string(path).ok()?;
        let trimmed = raw.trim().to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    fn save_restore_token(token: &str) {
        if token.trim().is_empty() {
            return;
        }
        let Some(path) = restore_token_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(&path, token.trim()).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }

    fn call_portal_request<F>(
        conn: &Connection,
        handle_token: &str,
        invoke: F,
    ) -> Result<HashMap<String, OwnedValue>>
    where
        F: FnOnce() -> zbus::Result<OwnedObjectPath>,
    {
        let unique = conn
            .unique_name()
            .ok_or_else(|| anyhow!("D-Bus session connection has no unique name"))?
            .as_str()
            .to_string();
        let expected_path = portal_request_object_path(&unique, handle_token);
        let req_proxy = Proxy::new(conn, PORTAL_DEST, expected_path.as_str(), REQ_IFACE)?;
        let mut signals = req_proxy.receive_signal("Response")?;

        let _actual_path = invoke()?;
        let msg = signals
            .next()
            .ok_or_else(|| anyhow!("portal request closed without Response signal"))?;
        let (code, results): (u32, HashMap<String, OwnedValue>) = msg.body().deserialize()?;
        if code != 0 {
            bail!("xdg-desktop-portal request rejected or cancelled (code={code})");
        }
        Ok(results)
    }

    impl PortalSession {
        fn open() -> Result<Self> {
            let conn = Connection::session()
                .map_err(|e| anyhow!("failed to connect to D-Bus session bus: {e}"))?;
            let rd = Proxy::new(&conn, PORTAL_DEST, PORTAL_PATH, RD_IFACE)?;
            let sc = Proxy::new(&conn, PORTAL_DEST, PORTAL_PATH, SC_IFACE)?;

            // 1. CreateSession
            let create_tok = next_token("create");
            let session_tok = next_token("sess");
            let mut create_opts: HashMap<&str, Value<'_>> = HashMap::new();
            create_opts.insert("handle_token", Value::from(create_tok.as_str()));
            create_opts.insert("session_handle_token", Value::from(session_tok.as_str()));
            let created = call_portal_request(&conn, &create_tok, || {
                rd.call("CreateSession", &(create_opts,))
            })?;
            let session_handle_str: String = created
                .get("session_handle")
                .and_then(|v| String::try_from(v.clone()).ok())
                .ok_or_else(|| anyhow!("portal CreateSession omitted session_handle"))?;
            let session_path = OwnedObjectPath::try_from(session_handle_str)
                .map_err(|e| anyhow!("invalid portal session_handle: {e}"))?;

            // 2. SelectDevices (keyboard=1 | pointer=2 -> 3, persist_mode=2)
            let dev_tok = next_token("dev");
            let saved_token = load_restore_token();
            let mut dev_opts: HashMap<&str, Value<'_>> = HashMap::new();
            dev_opts.insert("handle_token", Value::from(dev_tok.as_str()));
            dev_opts.insert("types", Value::from(3u32));
            dev_opts.insert("persist_mode", Value::from(2u32));
            if let Some(ref rt) = saved_token {
                dev_opts.insert("restore_token", Value::from(rt.as_str()));
            }
            let _ = call_portal_request(&conn, &dev_tok, || {
                rd.call("SelectDevices", &(session_path.as_ref(), dev_opts))
            })?;

            // 3. SelectSources on ScreenCast so pointer absolute coords & PipeWire stream work
            let src_tok = next_token("src");
            let mut src_opts: HashMap<&str, Value<'_>> = HashMap::new();
            src_opts.insert("handle_token", Value::from(src_tok.as_str()));
            src_opts.insert("types", Value::from(1u32)); // MONITOR
            src_opts.insert("multiple", Value::from(false));
            src_opts.insert("persist_mode", Value::from(2u32));
            if let Some(ref rt) = saved_token {
                src_opts.insert("restore_token", Value::from(rt.as_str()));
            }
            let _ = call_portal_request(&conn, &src_tok, || {
                sc.call("SelectSources", &(session_path.as_ref(), src_opts))
            });

            // 4. Start session (prompts once if no valid restore_token)
            let start_tok = next_token("start");
            let mut start_opts: HashMap<&str, Value<'_>> = HashMap::new();
            start_opts.insert("handle_token", Value::from(start_tok.as_str()));
            let started = call_portal_request(&conn, &start_tok, || {
                rd.call("Start", &(session_path.as_ref(), "", start_opts))
            })?;

            if let Some(new_tok) = started
                .get("restore_token")
                .and_then(|v| String::try_from(v.clone()).ok())
            {
                save_restore_token(&new_tok);
            }

            let stream_node_id = started
                .get("streams")
                .and_then(|v| {
                    let list: Vec<(u32, HashMap<String, OwnedValue>)> =
                        v.clone().try_into().ok()?;
                    list.first().map(|(node_id, _)| *node_id)
                });

            Ok(Self {
                conn,
                session_path,
                stream_node_id,
            })
        }

        fn rd_proxy(&self) -> Result<Proxy<'_>> {
            Ok(Proxy::new(&self.conn, PORTAL_DEST, PORTAL_PATH, RD_IFACE)?)
        }

        fn move_abs(&self, x: f64, y: f64) -> Result<()> {
            let rd = self.rd_proxy()?;
            let opts: HashMap<&str, Value<'_>> = HashMap::new();
            if let Some(node_id) = self.stream_node_id {
                rd.call::<_, _, ()>(
                    "NotifyPointerMotionAbsolute",
                    &(self.session_path.as_ref(), opts, node_id, x, y),
                )?;
            } else {
                rd.call::<_, _, ()>(
                    "NotifyPointerMotion",
                    &(self.session_path.as_ref(), opts, x, y),
                )?;
            }
            Ok(())
        }

        fn button(&self, btn: MouseButton, pressed: bool) -> Result<()> {
            let rd = self.rd_proxy()?;
            let opts: HashMap<&str, Value<'_>> = HashMap::new();
            let code = linux_evdev_button_code(btn);
            let state: u32 = u32::from(pressed);
            rd.call::<_, _, ()>(
                "NotifyPointerButton",
                &(self.session_path.as_ref(), opts, code, state),
            )?;
            Ok(())
        }

        fn scroll(&self, dy: i32) -> Result<()> {
            let rd = self.rd_proxy()?;
            let opts: HashMap<&str, Value<'_>> = HashMap::new();
            // axis 0 = vertical; positive dy in Freefall scrolls up (negative steps in Wayland).
            let steps = -dy.clamp(-20, 20);
            rd.call::<_, _, ()>(
                "NotifyPointerAxisDiscrete",
                &(self.session_path.as_ref(), opts, 0u32, steps),
            )?;
            Ok(())
        }

        fn key(&self, key: &str, pressed: bool) -> Result<()> {
            let sym = crate::input_drive::keysym_for_key(key)
                .ok_or_else(|| anyhow!("unmapped Wayland portal key: {key:?}"))?;
            let rd = self.rd_proxy()?;
            let opts: HashMap<&str, Value<'_>> = HashMap::new();
            let state: u32 = u32::from(pressed);
            rd.call::<_, _, ()>(
                "NotifyKeyboardKeysym",
                &(self.session_path.as_ref(), opts, sym as i32, state),
            )?;
            Ok(())
        }
    }

    fn with_portal_session<T>(f: impl FnOnce(&PortalSession) -> Result<T>) -> Result<T> {
        let cell = PORTAL_SESSION.get_or_init(|| Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_none() {
            *guard = Some(PortalSession::open()?);
        }
        let res = f(guard.as_ref().unwrap());
        if res.is_err() {
            // Reset broken session so the next attempt can re-establish cleanly.
            *guard = None;
        }
        res
    }

    struct PipeWireStream {
        node_id: u32,
        width: u32,
        height: u32,
        child: std::process::Child,
        latest: std::sync::Arc<(Mutex<Option<Vec<u8>>>, std::sync::Condvar)>,
        alive: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for PipeWireStream {
        fn drop(&mut self) {
            self.alive.store(false, Ordering::Release);
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    static PIPEWIRE_STREAM: OnceLock<Mutex<Option<PipeWireStream>>> = OnceLock::new();

    impl PipeWireStream {
        fn start(node_id: u32, w: u32, h: u32) -> Result<Self> {
            use std::io::Read;
            use std::sync::atomic::AtomicBool;
            use std::sync::{Arc, Condvar};

            let expected = (w as usize) * (h as usize) * 4;
            let mut child = Command::new("gst-launch-1.0")
                .args([
                    "-q",
                    "pipewiresrc",
                    &format!("path={node_id}"),
                    "do-timestamp=true",
                    "keepalive-time=1000",
                    "!",
                    "videoconvert",
                    "!",
                    "videoscale",
                    "!",
                    &format!("video/x-raw,format=BGRA,width={w},height={h}"),
                    "!",
                    "fdsink",
                    "fd=1",
                    "sync=false",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?;
            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| anyhow!("gst-launch-1.0 stdout pipe unavailable"))?;

            let latest: Arc<(Mutex<Option<Vec<u8>>>, Condvar)> =
                Arc::new((Mutex::new(None), Condvar::new()));
            let alive = Arc::new(AtomicBool::new(true));
            let latest_bg = Arc::clone(&latest);
            let alive_bg = Arc::clone(&alive);

            let _ = std::thread::Builder::new()
                .name("freefall-pw-capture".into())
                .spawn(move || {
                    const ALPHA_MASK: u32 = u32::from_le_bytes([0, 0, 0, 0xFF]);
                    let mut buf = vec![0u8; expected];
                    while alive_bg.load(Ordering::Acquire) {
                        let mut filled = 0usize;
                        while filled < expected {
                            match stdout.read(&mut buf[filled..]) {
                                Ok(0) => {
                                    alive_bg.store(false, Ordering::Release);
                                    latest_bg.1.notify_all();
                                    return;
                                }
                                Ok(n) => filled += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(_) => {
                                    alive_bg.store(false, Ordering::Release);
                                    latest_bg.1.notify_all();
                                    return;
                                }
                            }
                        }
                        let (head, body, tail) = unsafe { buf.align_to_mut::<u32>() };
                        if head.is_empty() && tail.is_empty() {
                            for px in body.iter_mut() {
                                *px |= ALPHA_MASK;
                            }
                        } else {
                            for px in buf.chunks_exact_mut(4) {
                                px[3] = 255;
                            }
                        }
                        let (lock, cv) = &*latest_bg;
                        if let Ok(mut guard) = lock.lock() {
                            if let Some(prev) = guard.as_mut() {
                                prev.clear();
                                prev.extend_from_slice(&buf);
                            } else {
                                *guard = Some(buf.clone());
                            }
                            cv.notify_all();
                        }
                    }
                });

            Ok(Self {
                node_id,
                width: w,
                height: h,
                child,
                latest,
                alive,
            })
        }

        fn is_healthy(&self, node_id: u32, w: u32, h: u32) -> bool {
            self.node_id == node_id
                && self.width == w
                && self.height == h
                && self.alive.load(Ordering::Acquire)
        }

        fn take_or_wait_frame(&self, timeout: std::time::Duration) -> Option<Vec<u8>> {
            let (lock, cv) = &*self.latest;
            let guard = lock.lock().ok()?;
            if let Some(frame) = guard.as_ref() {
                return Some(frame.clone());
            }
            let (guard, _) = cv
                .wait_timeout_while(guard, timeout, |slot| {
                    slot.is_none() && self.alive.load(Ordering::Acquire)
                })
                .ok()?;
            guard.clone()
        }
    }

    pub fn capture_via_portal(display_id: u32) -> Result<RawFrame> {
        let node_id = with_portal_session(|sess| {
            sess.stream_node_id
                .ok_or_else(|| anyhow!("portal session has no PipeWire stream node"))
        })?;
        if !binary_in_path("gst-launch-1.0") {
            bail!("gst-launch-1.0 not installed for PipeWire portal capture");
        }
        let displays = crate::displays::cached_displays()?;
        let disp = displays
            .iter()
            .find(|d| d.id == display_id)
            .or_else(|| displays.first())
            .cloned()
            .ok_or_else(|| anyhow!("no display geometry for PipeWire frame"))?;
        let w = (disp.width_pt * disp.scale).round().max(1.0) as u32;
        let h = (disp.height_pt * disp.scale).round().max(1.0) as u32;

        let slot = PIPEWIRE_STREAM.get_or_init(|| Mutex::new(None));
        let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
        let needs_start = !guard
            .as_ref()
            .is_some_and(|s| s.is_healthy(node_id, w, h));
        if needs_start {
            *guard = None;
            *guard = Some(PipeWireStream::start(node_id, w, h)?);
        }
        let pixels = guard
            .as_ref()
            .and_then(|s| s.take_or_wait_frame(std::time::Duration::from_millis(1500)))
            .ok_or_else(|| anyhow!("PipeWire stream produced no frame within timeout"))?;
        Ok(RawFrame {
            width: w,
            height: h,
            format: PixelFormat::Bgra,
            pixels,
            display_id: disp.id,
            scale: disp.scale,
            region: None,
            windows: None,
            os_changed_rect: None,
        })
    }

    pub fn execute_drive(cmd: &ParsedCommand, mapping: &DisplayMapping) -> Result<()> {
        if let ParsedCommand::Wait { ms } = cmd {
            std::thread::sleep(std::time::Duration::from_millis(u64::from(*ms).min(10_000)));
            return Ok(());
        }
        with_portal_session(|sess| {
            let map_xy = |x: i32, y: i32| -> (f64, f64) {
                let (px, py) = mapping.to_physical_px(f64::from(x), f64::from(y));
                (f64::from(px), f64::from(py))
            };
            match cmd {
                ParsedCommand::Move { x, y } => {
                    let (gx, gy) = map_xy(*x, *y);
                    sess.move_abs(gx, gy)?;
                }
                ParsedCommand::Click {
                    x,
                    y,
                    button,
                    count,
                } => {
                    let (gx, gy) = map_xy(*x, *y);
                    sess.move_abs(gx, gy)?;
                    for _ in 0..(*count).max(1) {
                        sess.button(*button, true)?;
                        sess.button(*button, false)?;
                    }
                }
                ParsedCommand::Double { x, y } => {
                    let (gx, gy) = map_xy(*x, *y);
                    sess.move_abs(gx, gy)?;
                    for _ in 0..2 {
                        sess.button(MouseButton::Left, true)?;
                        sess.button(MouseButton::Left, false)?;
                    }
                }
                ParsedCommand::HoldMouse { button } => sess.button(*button, true)?,
                ParsedCommand::ReleaseMouse { button } => sess.button(*button, false)?,
                ParsedCommand::HoldKey { key } => sess.key(key, true)?,
                ParsedCommand::ReleaseKey { key } => sess.key(key, false)?,
                ParsedCommand::Drag { x1, y1, x2, y2 } => {
                    let (sx, sy) = map_xy(*x1, *y1);
                    let (ex, ey) = map_xy(*x2, *y2);
                    sess.move_abs(sx, sy)?;
                    sess.button(MouseButton::Left, true)?;
                    sess.move_abs(ex, ey)?;
                    sess.button(MouseButton::Left, false)?;
                }
                ParsedCommand::Stroke { points } => {
                    if let Some(&(sx, sy)) = points.first() {
                        let (gx, gy) = map_xy(sx, sy);
                        sess.move_abs(gx, gy)?;
                        sess.button(MouseButton::Left, true)?;
                        for &(px, py) in points.iter().skip(1) {
                            let (nx, ny) = map_xy(px, py);
                            sess.move_abs(nx, ny)?;
                        }
                        sess.button(MouseButton::Left, false)?;
                    }
                }
                ParsedCommand::Scroll { x, y, dx, dy } => {
                    let (gx, gy) = map_xy(*x, *y);
                    sess.move_abs(gx, gy)?;
                    if *dy != 0 {
                        sess.scroll(*dy)?;
                    }
                    if *dx != 0 {
                        let rd = sess.rd_proxy()?;
                        let opts: HashMap<&str, Value<'_>> = HashMap::new();
                        let steps = (*dx).clamp(-20, 20);
                        rd.call::<_, _, ()>(
                            "NotifyPointerAxisDiscrete",
                            &(sess.session_path.as_ref(), opts, 1u32, steps),
                        )?;
                    }
                }
                ParsedCommand::Press { keys } => {
                    for k in keys {
                        sess.key(k, true)?;
                    }
                    for k in keys.iter().rev() {
                        let _ = sess.key(k, false);
                    }
                }
                ParsedCommand::TypeText { text } => {
                    for ch in text.chars() {
                        let sym = if ch.is_ascii() {
                            ch as u32
                        } else {
                            // X11 Unicode keysym convention: 0x0100_0000 | codepoint
                            0x0100_0000 | (ch as u32)
                        };
                        let rd = sess.rd_proxy()?;
                        let opts: HashMap<&str, Value<'_>> = HashMap::new();
                        let _ = rd.call::<_, _, ()>(
                            "NotifyKeyboardKeysym",
                            &(sess.session_path.as_ref(), opts.clone(), sym as i32, 1u32),
                        );
                        let _ = rd.call::<_, _, ()>(
                            "NotifyKeyboardKeysym",
                            &(sess.session_path.as_ref(), opts, sym as i32, 0u32),
                        );
                    }
                }
                other => bail!("unsupported Wayland portal command: {other:?}"),
            }
            Ok(())
        })
    }

    pub fn release_inputs(keys: &[String], buttons: &[MouseButton]) -> Result<()> {
        let Some(cell) = PORTAL_SESSION.get() else {
            return Ok(());
        };
        let guard = cell.lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = guard.as_ref() else {
            return Ok(());
        };
        for k in keys {
            let _ = sess.key(k, false);
        }
        for b in buttons {
            let _ = sess.button(*b, false);
        }
        Ok(())
    }

    pub fn notify_desktop_hud(summary: &str, body: &str, expire_ms: i32) -> Result<()> {
        let conn = Connection::session()?;
        let proxy = Proxy::new(&conn, NOTIFY_DEST, NOTIFY_PATH, NOTIFY_IFACE)?;
        let replaces_id = HUD_NOTIFY_ID.load(Ordering::Relaxed);
        let actions: Vec<&str> = Vec::new();
        let mut hints: HashMap<&str, Value<'_>> = HashMap::new();
        hints.insert("urgency", Value::from(0u8)); // low urgency, non-intrusive
        hints.insert("transient", Value::from(true));
        let new_id: u32 = proxy.call(
            "Notify",
            &(
                "Freefall",
                replaces_id,
                "",
                summary,
                body,
                actions,
                hints,
                expire_ms,
            ),
        )?;
        HUD_NOTIFY_ID.store(new_id, Ordering::Relaxed);
        Ok(())
    }

    pub fn close_desktop_hud() {
        let id = HUD_NOTIFY_ID.swap(0, Ordering::Relaxed);
        if id == 0 {
            return;
        }
        if let Ok(conn) = Connection::session() {
            if let Ok(proxy) = Proxy::new(&conn, NOTIFY_DEST, NOTIFY_PATH, NOTIFY_IFACE) {
                let _ = proxy.call::<_, _, ()>("CloseNotification", &(id,));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_session_backends_from_env() {
        assert_eq!(
            detect_session_backend_from_env(Some(":90"), false, Some("wayland-0"), Some("wayland"), Some(":0"), None, None, false),
            LinuxSessionBackend::X11
        );
        assert_eq!(
            detect_session_backend_from_env(None, true, Some("wayland-0"), Some("wayland"), None, Some("sig"), None, true),
            LinuxSessionBackend::X11
        );
        assert_eq!(
            detect_session_backend_from_env(None, false, Some("wayland-0"), Some("wayland"), Some(":0"), Some("sig"), None, false),
            LinuxSessionBackend::WaylandWlroots
        );
        assert_eq!(
            detect_session_backend_from_env(None, false, Some("wayland-0"), Some("wayland"), Some(":0"), None, None, false),
            LinuxSessionBackend::WaylandPortal
        );
        assert_eq!(
            detect_session_backend_from_env(None, false, None, Some("x11"), Some(":0"), None, None, false),
            LinuxSessionBackend::X11
        );
        assert_eq!(
            detect_session_backend_from_env(None, false, None, None, None, None, None, false),
            LinuxSessionBackend::Headless
        );
    }

    #[test]
    fn formats_portal_request_object_path() {
        assert_eq!(
            portal_request_object_path(":1.142", "freefall_create_99_1"),
            "/org/freedesktop/portal/desktop/request/1_142/freefall_create_99_1"
        );
    }

    #[test]
    fn parses_ppm_p6_to_bgra() {
        let mut ppm = b"P6\n# comment\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[10, 20, 30, 200, 150, 100]);
        let (w, h, bgra) = parse_ppm_p6_to_bgra(&ppm).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(bgra, vec![30, 20, 10, 255, 100, 150, 200, 255]);
    }

    #[test]
    fn parses_hyprctl_monitors_and_clients() {
        let monitors_json = r#"[
            {"name":"DP-1","width":2560,"height":1440,"x":0,"y":0,"scale":1.25,"focused":true,"disabled":false},
            {"name":"HDMI-A-1","width":1920,"height":1080,"x":2560,"y":0,"scale":1.0,"focused":false,"disabled":false},
            {"name":"OFF-1","width":800,"height":600,"x":0,"y":0,"scale":1.0,"focused":false,"disabled":true}
        ]"#;
        let disps = parse_hyprctl_monitors(monitors_json);
        assert_eq!(disps.len(), 2);
        assert_eq!(disps[0].device_name, "DP-1");
        assert!(disps[0].primary);
        assert!((disps[0].scale - 1.25).abs() < 1e-6);

        let clients_json = r#"[
            {"address":"0x55a1b2","mapped":true,"hidden":false,"at":[10,20],"size":[1000,700],"pid":1234,"class":"firefox","title":"Docs - Firefox"},
            {"address":"0x99","mapped":false,"hidden":false,"at":[0,0],"size":[500,500],"pid":55,"class":"ghost","title":"Hidden"}
        ]"#;
        let wins = parse_hyprctl_clients(clients_json);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].id, 0x55a1b2);
        assert_eq!(wins[0].exe, "firefox");
        assert_eq!(wins[0].rect, [10, 20, 1000, 700]);
    }

    #[test]
    fn parses_sway_outputs_and_tree() {
        let outputs_json = r#"[
            {"name":"eDP-1","active":true,"focused":true,"scale":2.0,"rect":{"x":0,"y":0,"width":2880,"height":1800}},
            {"name":"DP-2","active":false,"focused":false,"scale":1.0,"rect":{"x":0,"y":0,"width":1920,"height":1080}}
        ]"#;
        let disps = parse_sway_outputs(outputs_json);
        assert_eq!(disps.len(), 1);
        assert_eq!(disps[0].device_name, "eDP-1");
        assert_eq!(disps[0].width_px, 2880);

        let tree_json = r#"{
            "type":"root",
            "nodes":[{
                "type":"workspace",
                "nodes":[{
                    "id":77,
                    "type":"con",
                    "pid":9001,
                    "visible":true,
                    "app_id":"org.gnome.Nautilus",
                    "name":"Files",
                    "rect":{"x":100,"y":50,"width":900,"height":600}
                }],
                "floating_nodes":[]
            }],
            "floating_nodes":[]
        }"#;
        let wins = parse_sway_tree_windows(tree_json);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].id, 77);
        assert_eq!(wins[0].exe, "org.gnome.Nautilus");
        assert_eq!(wins[0].rect, [100, 50, 900, 600]);
    }
}
