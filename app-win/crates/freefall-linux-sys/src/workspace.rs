use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::displays::{self, DisplayDetail};
use crate::window_find;

const MODE_XEPHYR: &str = "xephyr";
const MODE_XVFB: &str = "xvfb";
const MODE_GAMESCOPE: &str = "gamescope";
const MODE_UNAVAILABLE: &str = "unsupported";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RdpChildSessionInfo {
    pub mstscax_present: bool,
    pub atl_present: bool,
    pub child_sessions_enabled: bool,
    pub active_child_session_id: Option<u32>,
    pub prog_id: Option<String>,
    pub ready: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceStatus {
    pub displays: Vec<DisplayDetail>,
    pub virtual_displays: Vec<DisplayDetail>,
    pub recommended_mode: String,
    pub dwm_pip_supported: bool,
    pub rdp_child_session: RdpChildSessionInfo,
    pub xephyr_available: bool,
    pub xvfb_available: bool,
    pub gamescope_available: bool,
    pub weston_available: bool,
    pub active_pip_open: bool,
    pub active_target_hwnd: Option<isize>,
    pub active_display_id: Option<u32>,
    pub active_xephyr_display: Option<String>,
}

#[derive(Default)]
struct WorkspaceRuntime {
    xephyr_child: Option<Child>,
    xephyr_display: Option<String>,
    active_target_hwnd: Option<isize>,
    active_display_id: Option<u32>,
}

fn runtime() -> &'static Mutex<WorkspaceRuntime> {
    static RT: OnceLock<Mutex<WorkspaceRuntime>> = OnceLock::new();
    RT.get_or_init(|| Mutex::new(WorkspaceRuntime::default()))
}

fn lock_rt() -> MutexGuard<'static, WorkspaceRuntime> {
    runtime().lock().unwrap_or_else(|p| p.into_inner())
}

fn binary_in_path(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| {
        let cand = dir.join(name);
        cand.is_file()
    })
}

fn pick_free_display_num(start: u32) -> u32 {
    for n in start..(start + 64) {
        let sock = format!("/tmp/.X11-unix/X{n}");
        let lock = format!("/tmp/.X{n}-lock");
        if !Path::new(&sock).exists() && !Path::new(&lock).exists() {
            return n;
        }
    }
    start
}

pub fn detect_workspace_status() -> WorkspaceStatus {
    let displays = displays::cached_display_details()
        .map(|d| (*d).clone())
        .unwrap_or_default();
    let virtual_displays: Vec<DisplayDetail> =
        displays.iter().filter(|d| d.is_virtual).cloned().collect();
    let xephyr_available = binary_in_path("Xephyr");
    let xvfb_available = binary_in_path("Xvfb");
    let gamescope_available = binary_in_path("gamescope");
    let weston_available = binary_in_path("weston");
    let recommended_mode = if xephyr_available {
        MODE_XEPHYR
    } else if gamescope_available {
        MODE_GAMESCOPE
    } else if xvfb_available {
        MODE_XVFB
    } else {
        MODE_UNAVAILABLE
    }
    .to_string();

    let rt = lock_rt();
    let active_pip_open = rt.xephyr_display.is_some();
    let active_target_hwnd = rt.active_target_hwnd;
    let active_display_id = rt.active_display_id;
    let active_xephyr_display = rt.xephyr_display.clone();

    WorkspaceStatus {
        displays,
        virtual_displays,
        recommended_mode,
        dwm_pip_supported: false,
        rdp_child_session: RdpChildSessionInfo {
            mstscax_present: false,
            atl_present: false,
            child_sessions_enabled: false,
            active_child_session_id: None,
            prog_id: None,
            ready: false,
            note: "Windows RDP child sessions are Windows-only; use Xephyr/Xvfb on Linux."
                .to_string(),
        },
        xephyr_available,
        xvfb_available,
        gamescope_available,
        weston_available,
        active_pip_open,
        active_target_hwnd,
        active_display_id,
        active_xephyr_display,
    }
}

pub fn is_window_parked(_hwnd: isize) -> bool {
    false
}

pub fn unpark_window(_hwnd: isize) -> Result<Option<[i32; 4]>> {
    Ok(None)
}

pub fn active_offscreen_target_hwnd() -> Option<isize> {
    lock_rt().active_target_hwnd
}

pub fn active_xephyr_display() -> Option<String> {
    lock_rt().xephyr_display.clone()
}

pub fn start_xephyr_workspace(width: i32, height: i32) -> Result<String> {
    if !binary_in_path("Xephyr") {
        bail!("Xephyr is not installed (install xserver-xephyr for isolated Linux workspaces)");
    }
    if std::env::var_os("DISPLAY").is_none() {
        bail!("Xephyr requires DISPLAY (X11 or XWayland)");
    }
    let mut rt = lock_rt();
    if let Some(existing) = rt.xephyr_display.clone() {
        if let Some(child) = rt.xephyr_child.as_mut() {
            if matches!(child.try_wait(), Ok(None)) {
                return Ok(existing);
            }
        }
        rt.xephyr_child = None;
        rt.xephyr_display = None;
    }
    let num = pick_free_display_num(90);
    let display = format!(":{num}");
    let w = width.clamp(320, 3840);
    let h = height.clamp(240, 2160);
    let child = Command::new("Xephyr")
        .args([
            &display,
            "-screen",
            &format!("{w}x{h}"),
            "-title",
            "Freefall Workspace",
            "-resizeable",
            "-ac",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| anyhow!("failed to spawn Xephyr: {e}"))?;

    let sock = format!("/tmp/.X11-unix/X{num}");
    let deadline = Instant::now() + Duration::from_secs(3);
    while !Path::new(&sock).exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    rt.xephyr_child = Some(child);
    rt.xephyr_display = Some(display.clone());
    Ok(display)
}

pub fn close_xephyr_workspace() -> bool {
    let mut rt = lock_rt();
    let had = rt.xephyr_child.is_some() || rt.xephyr_display.is_some();
    if let Some(mut child) = rt.xephyr_child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    rt.xephyr_display = None;
    rt.active_target_hwnd = None;
    rt.active_display_id = None;
    had
}

#[allow(clippy::too_many_arguments)]
pub fn handle_workspace_op_ex(
    op: &str,
    _mode: Option<&str>,
    target: Option<&str>,
    exe: Option<&str>,
    args: &[String],
    display_id: Option<u32>,
    width: Option<i32>,
    height: Option<i32>,
    _offscreen: Option<bool>,
) -> Result<Value> {
    let w = width.unwrap_or(1280);
    let h = height.unwrap_or(800);
    match op {
        "status" => {
            let status = detect_workspace_status();
            Ok(json!({ "ok": true, "workspace": status }))
        }
        "create" | "launch" => {
            let display = start_xephyr_workspace(w, h)?;
            let pid = if let Some(bin) = exe.map(str::trim).filter(|s| !s.is_empty()) {
                Some(window_find::launch_app_with_display(
                    bin,
                    args,
                    true,
                    Some(&display),
                )?)
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "mode": MODE_XEPHYR,
                "display": display,
                "pid": pid,
                "workspace": detect_workspace_status(),
            }))
        }
        "attach" => {
            let mut rt = lock_rt();
            if let Some(id) = display_id {
                rt.active_display_id = Some(id);
            }
            let note = target.unwrap_or_default().to_string();
            Ok(json!({
                "ok": true,
                "attached": true,
                "target": note,
                "display": rt.xephyr_display,
            }))
        }
        "close" => {
            let closed = close_xephyr_workspace();
            Ok(json!({
                "ok": true,
                "closed": closed,
            }))
        }
        other => bail!("unknown Linux workspace op {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_workspace_status_never_panics() {
        let st = detect_workspace_status();
        assert!(!st.recommended_mode.is_empty());
        assert!(!st.dwm_pip_supported);
    }
}
