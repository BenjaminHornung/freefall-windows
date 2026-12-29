#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{WindowFinder, WindowSummary};

pub const VISIBLE_WINDOWS_TTL_MS: u64 = 250;
#[cfg(target_os = "linux")]
const EXE_CACHE_TTL: Duration = Duration::from_secs(30);

#[cfg(target_os = "linux")]
struct ExeNameCache {
    entries: HashMap<u32, (String, Instant)>,
}

#[cfg(target_os = "linux")]
impl ExeNameCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    fn resolve(&mut self, pid: u32) -> String {
        if pid == 0 {
            return String::new();
        }
        let now = Instant::now();
        if let Some((name, at)) = self.entries.get(&pid) {
            if now.duration_since(*at) < EXE_CACHE_TTL {
                return name.clone();
            }
        }
        let name = std::fs::read_link(format!("/proc/{pid}/exe"))
            .ok()
            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().to_string()))
            .unwrap_or_default();
        self.entries.insert(pid, (name.clone(), now));
        name
    }
}

struct CachedWindows {
    at: Instant,
    windows: Vec<WindowSummary>,
}

static WINDOWS_CACHE: OnceLock<Mutex<Option<CachedWindows>>> = OnceLock::new();
#[cfg(target_os = "linux")]
static EXE_CACHE: OnceLock<Mutex<ExeNameCache>> = OnceLock::new();
static WINDOW_ENUMERATIONS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxWindowFinder;

impl WindowFinder for LinuxWindowFinder {
    fn list_windows(&self) -> Result<Vec<WindowSummary>> {
        list_visible_windows()
    }
}

pub fn invalidate_visible_windows_cache() {
    if let Some(c) = WINDOWS_CACHE.get() {
        if let Ok(mut guard) = c.lock() {
            *guard = None;
        }
    }
}

pub fn visible_window_enumerations() -> u64 {
    WINDOW_ENUMERATIONS.load(Ordering::Relaxed)
}

pub fn is_freefall_pip_window(w: &WindowSummary) -> bool {
    let title = w.title.to_ascii_lowercase();
    title.contains("freefall workspace") || title.contains("freefall pip")
}

pub fn hwnd_matches_target(windows: &[WindowSummary], hwnd: isize, target: &str) -> bool {
    windows
        .iter()
        .find(|w| w.id as isize == hwnd)
        .is_some_and(|w| window_matches_target(w, target))
}

pub fn window_matches_target(w: &WindowSummary, target: &str) -> bool {
    let needle = target.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    let stem = needle.strip_suffix(".exe").unwrap_or(&needle);
    let exe_l = w.exe.to_ascii_lowercase();
    let exe_s = exe_l.strip_suffix(".exe").unwrap_or(&exe_l);
    let title_l = w.title.to_ascii_lowercase();
    exe_l == needle
        || exe_s == stem
        || (!exe_l.is_empty() && exe_l.contains(&needle))
        || title_l.contains(&needle)
}

fn exe_stem_lower(exe: &str) -> String {
    let base = std::path::Path::new(exe)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(exe)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

pub fn display_physical_rect(d: &DisplayInfo) -> [i32; 4] {
    [
        d.origin[0].round() as i32,
        d.origin[1].round() as i32,
        (d.width_pt * d.scale).round() as i32,
        (d.height_pt * d.scale).round() as i32,
    ]
}

pub fn display_for_window_rect<'a>(
    rect: [i32; 4],
    displays: &'a [DisplayInfo],
) -> Option<&'a DisplayInfo> {
    if displays.is_empty() {
        return None;
    }
    let cx = rect[0] + rect[2] / 2;
    let cy = rect[1] + rect[3] / 2;
    displays
        .iter()
        .find(|d| {
            let [x, y, w, h] = display_physical_rect(d);
            cx >= x && cx < x + w && cy >= y && cy < y + h
        })
        .or_else(|| displays.first())
}

#[cfg(target_os = "linux")]
mod x11_ewmh {
    use super::*;
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{
        Atom, AtomEnum, ClientMessageEvent, ConnectionExt as _, EventMask, MapState, Window,
    };
    use x11rb::rust_connection::RustConnection;

    pub fn connect_root() -> Result<(RustConnection, Window)> {
        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            anyhow::bail!("no DISPLAY set for X11 EWMH");
        }
        let (conn, screen_num) = x11rb::connect(display_override.as_deref())?;
        let root = conn.setup().roots[screen_num].root;
        Ok((conn, root))
    }

    pub fn intern(conn: &RustConnection, name: &str) -> Result<Atom> {
        Ok(conn.intern_atom(false, name.as_bytes())?.reply()?.atom)
    }

    fn read_u32_list(conn: &RustConnection, win: Window, atom: Atom) -> Vec<u32> {
        let Ok(cookie) = conn.get_property(false, win, atom, AtomEnum::ANY, 0, 1024) else {
            return Vec::new();
        };
        let Ok(reply) = cookie.reply() else {
            return Vec::new();
        };
        reply
            .value32()
            .map(|iter| iter.collect())
            .unwrap_or_default()
    }

    fn read_string(conn: &RustConnection, win: Window, atom: Atom) -> Option<String> {
        let reply = conn
            .get_property(false, win, atom, AtomEnum::ANY, 0, 1024)
            .ok()?
            .reply()
            .ok()?;
        if reply.value.is_empty() {
            return None;
        }
        let s = String::from_utf8_lossy(&reply.value)
            .trim_end_matches('\0')
            .to_string();
        (!s.is_empty()).then_some(s)
    }

    pub fn active_window() -> Option<u64> {
        let (conn, root) = connect_root().ok()?;
        let atom = intern(&conn, "_NET_ACTIVE_WINDOW").ok()?;
        read_u32_list(&conn, root, atom).first().copied().map(u64::from)
    }

    pub fn is_maximized(wid: u64) -> bool {
        let Ok((conn, _root)) = connect_root() else {
            return false;
        };
        let (Ok(state_atom), Ok(v_atom), Ok(h_atom)) = (
            intern(&conn, "_NET_WM_STATE"),
            intern(&conn, "_NET_WM_STATE_MAXIMIZED_VERT"),
            intern(&conn, "_NET_WM_STATE_MAXIMIZED_HORZ"),
        ) else {
            return false;
        };
        let atoms = read_u32_list(&conn, wid as Window, state_atom);
        atoms.contains(&v_atom) && atoms.contains(&h_atom)
    }

    pub fn list_windows() -> Result<Vec<WindowSummary>> {
        let (conn, root) = connect_root()?;
        let net_client_list = intern(&conn, "_NET_CLIENT_LIST")?;
        let net_wm_name = intern(&conn, "_NET_WM_NAME")?;
        let net_wm_pid = intern(&conn, "_NET_WM_PID")?;
        let ids = read_u32_list(&conn, root, net_client_list);
        let exe_cache = EXE_CACHE.get_or_init(|| Mutex::new(ExeNameCache::new()));
        let mut out = Vec::new();
        for wid in ids {
            let Some(attrs) = conn
                .get_window_attributes(wid)
                .ok()
                .and_then(|c| c.reply().ok())
            else {
                continue;
            };
            if attrs.map_state != MapState::VIEWABLE {
                continue;
            }
            let Some(geom) = conn.get_geometry(wid).ok().and_then(|c| c.reply().ok()) else {
                continue;
            };
            let (rx, ry) = conn
                .translate_coordinates(wid, root, 0, 0)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| (i32::from(r.dst_x), i32::from(r.dst_y)))
                .unwrap_or((i32::from(geom.x), i32::from(geom.y)));
            let w = i32::from(geom.width);
            let h = i32::from(geom.height);
            if w <= 0 || h <= 0 {
                continue;
            }
            let title = read_string(&conn, wid, net_wm_name)
                .or_else(|| read_string(&conn, wid, AtomEnum::WM_NAME.into()))
                .unwrap_or_default();
            let pid = read_u32_list(&conn, wid, net_wm_pid)
                .first()
                .copied()
                .unwrap_or(0);
            let exe = exe_cache
                .lock()
                .map(|mut c| c.resolve(pid))
                .unwrap_or_default();
            out.push(WindowSummary {
                id: u64::from(wid),
                pid,
                exe,
                title,
                rect: [rx, ry, w, h],
            });
        }
        Ok(out)
    }

    pub fn focus(wid: u64) -> Result<()> {
        let (conn, root) = connect_root()?;
        let atom = intern(&conn, "_NET_ACTIVE_WINDOW")?;
        let event = ClientMessageEvent::new(32, wid as Window, atom, [2, 0, 0, 0, 0]);
        conn.send_event(
            false,
            root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            event,
        )?;
        conn.flush()?;
        Ok(())
    }

    pub fn set_maximized(wid: u64, maximize: bool) -> Result<()> {
        let (conn, root) = connect_root()?;
        let state_atom = intern(&conn, "_NET_WM_STATE")?;
        let v_atom = intern(&conn, "_NET_WM_STATE_MAXIMIZED_VERT")?;
        let h_atom = intern(&conn, "_NET_WM_STATE_MAXIMIZED_HORZ")?;
        let action = if maximize { 1 } else { 0 };
        let event = ClientMessageEvent::new(
            32,
            wid as Window,
            state_atom,
            [action, v_atom, h_atom, 2, 0],
        );
        conn.send_event(
            false,
            root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            event,
        )?;
        conn.flush()?;
        Ok(())
    }
}

pub fn list_visible_windows() -> Result<Vec<WindowSummary>> {
    WINDOW_ENUMERATIONS.fetch_add(1, Ordering::Relaxed);
    #[cfg(target_os = "linux")]
    {
        if crate::wayland::is_native_wayland_host() {
            if let Some(wins) = crate::wayland::wayland_list_windows() {
                if !wins.is_empty() {
                    return Ok(wins);
                }
            }
        }
        if crate::workspace::active_xephyr_display().is_none()
            && std::env::var_os("FREEFALL_DISPLAY").is_none()
            && std::env::var_os("DISPLAY").is_none()
        {
            return Ok(Vec::new());
        }
        return x11_ewmh::list_windows().or_else(|_| Ok(Vec::new()));
    }
    #[cfg(not(target_os = "linux"))]
    Ok(Vec::new())
}

pub fn list_visible_windows_cached(ttl: Duration) -> Result<Vec<WindowSummary>> {
    let cache = WINDOWS_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.at.elapsed() < ttl {
                return Ok(entry.windows.clone());
            }
        }
    }
    let windows = list_visible_windows()?;
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(CachedWindows {
            at: Instant::now(),
            windows: windows.clone(),
        });
    }
    Ok(windows)
}

pub fn match_target_window_preferring_display<'a>(
    windows: &'a [WindowSummary],
    target: &str,
    active_display_rect: Option<[i32; 4]>,
    preferred_id: Option<isize>,
) -> Option<&'a WindowSummary> {
    if let Some(pref) = preferred_id {
        if pref > 0 {
            if let Some(w) = windows
                .iter()
                .find(|w| w.id == pref as u64 && window_matches_target(w, target))
            {
                return Some(w);
            }
        }
    }
    let mut matches: Vec<&WindowSummary> = windows
        .iter()
        .filter(|w| window_matches_target(w, target))
        .collect();
    if matches.is_empty() {
        return None;
    }
    matches.sort_by_key(|w| {
        let on_active = active_display_rect.is_some_and(|[dx, dy, dw, dh]| {
            let cx = w.rect[0] + w.rect[2] / 2;
            let cy = w.rect[1] + w.rect[3] / 2;
            cx >= dx && cx < dx + dw && cy >= dy && cy < dy + dh
        });
        (!on_active, is_freefall_pip_window(w))
    });
    matches.into_iter().next()
}

pub fn is_hwnd_foreground(wid: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        return x11_ewmh::active_window() == Some(wid as u64);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = wid;
        false
    }
}

pub fn is_hwnd_or_owned_modal_foreground(wid: usize) -> bool {
    is_hwnd_foreground(wid)
}

pub fn is_window_maximized(wid: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        return x11_ewmh::is_maximized(wid as u64);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = wid;
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowShowState {
    pub maximized: bool,
    pub minimized: bool,
}

#[derive(Debug, Clone)]
pub struct ShownWindow {
    pub window: WindowSummary,
    pub before: WindowShowState,
    pub after: WindowShowState,
}

impl ShownWindow {
    pub fn is_restored(&self) -> bool {
        if self.before.minimized {
            !self.after.minimized
        } else {
            !self.after.maximized && !self.after.minimized
        }
    }
}

pub fn focus_window_preferring_display(
    target: &str,
    active_display_rect: Option<[i32; 4]>,
    preferred_hwnd: Option<isize>,
) -> Result<WindowSummary> {
    let wins = list_visible_windows()?;
    let matched = match_target_window_preferring_display(
        &wins,
        target,
        active_display_rect,
        preferred_hwnd,
    )
    .cloned()
    .ok_or_else(|| anyhow!("window {target:?} not found"))?;
    #[cfg(target_os = "linux")]
    {
        if crate::wayland::is_native_wayland_host() {
            if crate::wayland::wayland_focus_window(matched.id).is_ok() {
                return Ok(matched);
            }
        }
        x11_ewmh::focus(matched.id)?;
    }
    Ok(matched)
}

pub fn maximize_window_preferring_display(
    target: &str,
    active_display: u32,
    displays: &[DisplayInfo],
    preferred_hwnd: Option<isize>,
) -> Result<ShownWindow> {
    let rect = displays
        .iter()
        .find(|d| d.id == active_display)
        .map(display_physical_rect);
    let matched = focus_window_preferring_display(target, rect, preferred_hwnd)?;
    let before = WindowShowState {
        maximized: is_window_maximized(matched.id as usize),
        minimized: false,
    };
    #[cfg(target_os = "linux")]
    {
        if crate::wayland::is_native_wayland_host() {
            if crate::wayland::wayland_set_maximized(matched.id, true).is_ok() {
                return Ok(ShownWindow {
                    window: matched,
                    before,
                    after: WindowShowState {
                        maximized: true,
                        minimized: false,
                    },
                });
            }
        }
        x11_ewmh::set_maximized(matched.id, true)?;
        let _ = x11_ewmh::focus(matched.id);
    }
    let after = WindowShowState {
        maximized: true,
        minimized: false,
    };
    Ok(ShownWindow {
        window: matched,
        before,
        after,
    })
}

pub fn restore_window_preferring_display(
    target: &str,
    active_display: u32,
    displays: &[DisplayInfo],
    preferred_hwnd: Option<isize>,
) -> Result<ShownWindow> {
    let rect = displays
        .iter()
        .find(|d| d.id == active_display)
        .map(display_physical_rect);
    let matched = focus_window_preferring_display(target, rect, preferred_hwnd)?;
    let before = WindowShowState {
        maximized: is_window_maximized(matched.id as usize),
        minimized: false,
    };
    #[cfg(target_os = "linux")]
    {
        if crate::wayland::is_native_wayland_host() {
            if crate::wayland::wayland_set_maximized(matched.id, false).is_ok() {
                return Ok(ShownWindow {
                    window: matched,
                    before,
                    after: WindowShowState {
                        maximized: false,
                        minimized: false,
                    },
                });
            }
        }
        x11_ewmh::set_maximized(matched.id, false)?;
        let _ = x11_ewmh::focus(matched.id);
    }
    let after = WindowShowState {
        maximized: false,
        minimized: false,
    };
    Ok(ShownWindow {
        window: matched,
        before,
        after,
    })
}

pub fn normalize_window_onto_work_area(
    _hwnd_raw: usize,
    _work: (i32, i32, i32, i32),
) -> Option<[i32; 4]> {
    None
}

pub fn launch_app(exe: &str, args: &[String], background: bool) -> Result<u32> {
    launch_app_with_options(exe, args, background, None, false)
}

pub fn launch_app_with_options(
    exe: &str,
    args: &[String],
    background: bool,
    _position: Option<(i32, i32, i32, i32)>,
    _maximize: bool,
) -> Result<u32> {
    launch_app_with_display(exe, args, background, None)
}

pub fn launch_app_with_display(
    exe: &str,
    args: &[String],
    _background: bool,
    display_env: Option<&str>,
) -> Result<u32> {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    cmd.process_group(0);
    if let Some(disp) = display_env {
        cmd.env("DISPLAY", disp);
    }
    let child = cmd.spawn()?;
    Ok(child.id())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSettleOutcome {
    pub window: WindowSummary,
    pub reused_existing: bool,
}

pub fn wait_and_settle_launched_window_with_options(
    pid: u32,
    exe: &str,
    before_ids: &[u64],
    _work: (i32, i32, i32, i32),
    max_wait: Duration,
    maximize: bool,
) -> Option<LaunchSettleOutcome> {
    let wanted_stem = exe_stem_lower(exe);
    let deadline = Instant::now() + max_wait;
    loop {
        invalidate_visible_windows_cache();
        if let Ok(wins) = list_visible_windows() {
            if let Some(win) = wins.iter().find(|w| {
                !before_ids.contains(&w.id)
                    && !is_freefall_pip_window(w)
                    && (w.pid == pid
                        || (!wanted_stem.is_empty()
                            && exe_stem_lower(&w.exe) == wanted_stem))
            }) {
                #[cfg(target_os = "linux")]
                if maximize {
                    let _ = x11_ewmh::set_maximized(win.id, true);
                }
                let _ = maximize;
                return Some(LaunchSettleOutcome {
                    window: win.clone(),
                    reused_existing: false,
                });
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(80));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_target_by_exe_or_title() {
        let w = WindowSummary {
            id: 42,
            pid: 100,
            exe: "gedit".to_string(),
            title: "notes.txt - gedit".to_string(),
            rect: [0, 0, 800, 600],
        };
        assert!(window_matches_target(&w, "gedit"));
        assert!(window_matches_target(&w, "notes.txt"));
        assert!(!window_matches_target(&w, "firefox"));
        assert!(hwnd_matches_target(&[w], 42, "gedit"));
    }
}
