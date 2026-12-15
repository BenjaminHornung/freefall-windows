//! Workspace orchestration for isolated virtual-display windows, read-only
//! RDP child-session readiness inspection, and DWM PiP preview lifecycle.

use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::traits::WindowSummary;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::displays::{self, DisplayDetail};
use crate::pip_window;
use crate::window_find;

const MODE_VIRTUAL_DISPLAY: &str = "vdd";
const MODE_RDP_CHILD_SESSION: &str = "rdp";
const MODE_DWM_PIP: &str = "pip";
const MODE_UNAVAILABLE: &str = "unsupported";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RdpChildSessionInfo {
    pub mstscax_present: bool,
    pub rdp_enabled: bool,
    pub child_sessions_enabled: bool,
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
    pub active_pip_open: bool,
    pub active_target_hwnd: Option<isize>,
    pub active_display_id: Option<u32>,
}

#[derive(Default)]
struct WorkspaceRuntime {
    active_target_hwnd: Option<isize>,
    active_display_id: Option<u32>,
}

fn runtime() -> &'static Mutex<WorkspaceRuntime> {
    static RUNTIME: OnceLock<Mutex<WorkspaceRuntime>> = OnceLock::new();
    RUNTIME.get_or_init(|| Mutex::new(WorkspaceRuntime::default()))
}

fn lock_runtime() -> MutexGuard<'static, WorkspaceRuntime> {
    runtime()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn recommend_workspace_mode(
    virtual_displays: &[DisplayDetail],
    dwm_pip_supported: bool,
    rdp_child_session: &RdpChildSessionInfo,
) -> String {
    if !virtual_displays.is_empty() {
        MODE_VIRTUAL_DISPLAY.to_string()
    } else if dwm_pip_supported {
        MODE_DWM_PIP.to_string()
    } else if rdp_child_session.ready {
        MODE_RDP_CHILD_SESSION.to_string()
    } else {
        MODE_UNAVAILABLE.to_string()
    }
}

pub fn detect_workspace_status() -> WorkspaceStatus {
    let displays = displays::enumerate_display_details().unwrap_or_default();
    let virtual_displays: Vec<DisplayDetail> = displays
        .iter()
        .filter(|display| display.is_virtual)
        .cloned()
        .collect();
    let dwm_pip_supported = pip_window::dwm_pip_supported();
    let rdp_child_session = inspect_rdp_child_session();
    let recommended_mode =
        recommend_workspace_mode(&virtual_displays, dwm_pip_supported, &rdp_child_session);
    let (stored_target, stored_display) = {
        let runtime = lock_runtime();
        (runtime.active_target_hwnd, runtime.active_display_id)
    };
    let active_pip_open = pip_window::is_pip_open();
    let active_target_hwnd = stored_target.or_else(|| {
        if active_pip_open {
            pip_window::active_source_hwnd()
        } else {
            None
        }
    });
    WorkspaceStatus {
        displays,
        virtual_displays,
        recommended_mode,
        dwm_pip_supported,
        rdp_child_session,
        active_pip_open,
        active_target_hwnd,
        active_display_id: stored_display,
    }
}

#[cfg(windows)]
const TS_REGISTRY_KEY: &str = r"SYSTEM\CurrentControlSet\Control\Terminal Server";
#[cfg(windows)]
const TS_CLIENT_REGISTRY_KEY: &str = r"SOFTWARE\Microsoft\Terminal Server Client";

#[cfg(windows)]
fn read_registry_dword(subkey: &str, value_name: &str) -> Option<u32> {
    use std::ffi::OsStr;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD};

    let subkey_wide: Vec<u16> = OsStr::new(subkey)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let value_wide: Vec<u16> = OsStr::new(value_name)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut data: u32 = 0;
    let mut data_size = size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey_wide.as_ptr()),
            PCWSTR(value_wide.as_ptr()),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut data as *mut u32).cast::<core::ffi::c_void>()),
            Some(&mut data_size),
        )
    };
    if status.0 == 0 && data_size == size_of::<u32>() as u32 {
        Some(data)
    } else {
        None
    }
}

#[cfg(windows)]
fn mstscax_present() -> bool {
    use std::path::PathBuf;

    let root = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    root.join("System32").join("mstscax.dll").exists()
        || root.join("SysWOW64").join("mstscax.dll").exists()
}

fn inspect_rdp_child_session() -> RdpChildSessionInfo {
    #[cfg(windows)]
    {
        let mstscax_present = mstscax_present();
        let deny_connections = read_registry_dword(TS_REGISTRY_KEY, "fDenyTSConnections");
        let rdp_enabled = matches!(deny_connections, Some(0));
        let enable_child_sessions =
            read_registry_dword(TS_CLIENT_REGISTRY_KEY, "EnableChildSessions");
        let child_sessions_enabled = matches!(enable_child_sessions, Some(value) if value != 0);
        let ready = mstscax_present && rdp_enabled && child_sessions_enabled;
        let mut missing = Vec::new();
        if !mstscax_present {
            missing.push("mstscax.dll not found".to_string());
        }
        if !rdp_enabled {
            let detail = match deny_connections {
                Some(value) => format!("fDenyTSConnections={value}"),
                None => "fDenyTSConnections not readable".to_string(),
            };
            missing.push(format!("RDP disabled ({detail})"));
        }
        if !child_sessions_enabled {
            let detail = match enable_child_sessions {
                Some(value) => format!("EnableChildSessions={value}"),
                None => "EnableChildSessions not configured".to_string(),
            };
            missing.push(format!("child sessions disabled ({detail})"));
        }
        let note = if ready {
            "RDP child-session prerequisites detected on Windows Pro/Enterprise (read-only inspection).".to_string()
        } else {
            format!(
                "RDP child-session not ready: {}. Inspection is read-only; explicit administrator configuration on Windows Pro/Enterprise is required and Freefall never modifies the registry or Terminal Services policy.",
                missing.join("; ")
            )
        };
        RdpChildSessionInfo {
            mstscax_present,
            rdp_enabled,
            child_sessions_enabled,
            ready,
            note,
        }
    }
    #[cfg(not(windows))]
    {
        RdpChildSessionInfo {
            mstscax_present: false,
            rdp_enabled: false,
            child_sessions_enabled: false,
            ready: false,
            note: "RDP child-session inspection is only available on Windows (read-only)."
                .to_string(),
        }
    }
}

fn clamp_rect_to_bounds(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    bounds: VirtualDesktopBounds,
) -> (i32, i32, i32, i32) {
    let bounds_width = bounds.width.max(1);
    let bounds_height = bounds.height.max(1);
    let width = width.max(1).min(bounds_width);
    let height = height.max(1).min(bounds_height);
    let max_x = bounds
        .left
        .saturating_add(bounds_width - width)
        .max(bounds.left);
    let max_y = bounds
        .top
        .saturating_add(bounds_height - height)
        .max(bounds.top);
    (
        x.clamp(bounds.left, max_x),
        y.clamp(bounds.top, max_y),
        width,
        height,
    )
}

pub fn move_window_to_rect(
    hwnd: isize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    no_activate: bool,
) -> Result<()> {
    if hwnd == 0 {
        bail!("invalid window handle");
    }
    let (x, y, w, h) = clamp_rect_to_bounds(x, y, w, h, displays::virtual_desktop_bounds());
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            IsIconic, IsWindow, SetWindowPos, ShowWindow, SWP_NOACTIVATE, SWP_NOZORDER,
            SW_SHOWNOACTIVATE,
        };

        let hwnd = HWND(hwnd as usize as *mut core::ffi::c_void);
        unsafe {
            if !IsWindow(hwnd).as_bool() {
                bail!("window handle is not valid");
            }
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            }
            let mut flags = SWP_NOZORDER;
            if no_activate {
                flags |= SWP_NOACTIVATE;
            }
            SetWindowPos(hwnd, HWND::default(), x, y, w, h, flags)?;
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, x, y, w, h, no_activate);
        bail!("move_window_to_rect is only supported on Windows")
    }
}

fn normalize_mode(raw: &str) -> Option<String> {
    let mode = match raw.trim().to_ascii_lowercase().as_str() {
        "vdd" | "virtual_display" | "virtual-display" | "virtual" => MODE_VIRTUAL_DISPLAY,
        "rdp" | "rdp-child" | "rdp_child_session" | "rdp-child-session" | "child_session"
        | "child-session" => MODE_RDP_CHILD_SESSION,
        "pip" | "dwm_pip" | "dwm-pip" | "dwm" => MODE_DWM_PIP,
        "unsupported" | "unavailable" | "none" => MODE_UNAVAILABLE,
        _ => return None,
    };
    Some(mode.to_string())
}

fn parse_mode_hint(raw: Option<&str>) -> Result<Option<String>> {
    let raw = match raw.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => value,
        None => return Ok(None),
    };
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    normalize_mode(raw)
        .map(Some)
        .ok_or_else(|| anyhow!("unknown workspace mode {raw:?}"))
}

fn validate_mode_available(mode: &str, status: &WorkspaceStatus) -> Result<()> {
    match mode {
        MODE_VIRTUAL_DISPLAY => {
            if status.virtual_displays.is_empty() {
                bail!(
                    "no Virtual Display Driver detected; install/configure a signed IddCx VDD (for example Virtual Display Driver, Parsec VDD or MttVDD) and refresh workspace status"
                );
            }
        }
        MODE_RDP_CHILD_SESSION => {
            if !status.rdp_child_session.ready {
                bail!(
                    "RDP child-session mode is not ready: {}",
                    status.rdp_child_session.note
                );
            }
        }
        MODE_DWM_PIP => {
            if !status.dwm_pip_supported {
                bail!("DWM PiP mode is unavailable (desktop composition is disabled)");
            }
        }
        MODE_UNAVAILABLE => bail!("no isolated workspace mode is available"),
        other => bail!("unknown workspace mode {other:?}"),
    }
    Ok(())
}

fn pick_display(
    displays: &[DisplayDetail],
    display_id: Option<u32>,
    active_display_id: Option<u32>,
    mode_hint: Option<&str>,
    target: Option<&WindowSummary>,
) -> Result<DisplayDetail> {
    if let Some(id) = display_id {
        return displays
            .iter()
            .find(|display| display.id == id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown display id {id}"));
    }
    if let Some(id) = active_display_id {
        if let Some(found) = displays.iter().find(|display| display.id == id) {
            return Ok(found.clone());
        }
    }
    match mode_hint {
        Some(MODE_VIRTUAL_DISPLAY) => {
            if let Some(found) = displays.iter().find(|display| display.is_virtual) {
                return Ok(found.clone());
            }
        }
        Some(MODE_DWM_PIP) | Some(MODE_RDP_CHILD_SESSION) => {
            if let Some(found) = displays.iter().find(|display| display.primary) {
                return Ok(found.clone());
            }
        }
        _ => {}
    }
    if let Some(found) = displays.iter().find(|display| display.is_virtual) {
        return Ok(found.clone());
    }
    if let Some(window) = target {
        let center_x = window.rect[0].saturating_add(window.rect[2] / 2);
        let center_y = window.rect[1].saturating_add(window.rect[3] / 2);
        if let Some(found) = displays.iter().find(|display| {
            center_x >= display.left
                && center_x < display.left.saturating_add(display.width_px)
                && center_y >= display.top
                && center_y < display.top.saturating_add(display.height_px)
        }) {
            return Ok(found.clone());
        }
    }
    if let Some(found) = displays.iter().find(|display| display.primary) {
        return Ok(found.clone());
    }
    displays
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("no displays available"))
}

fn fit_window_rect(
    display: &DisplayDetail,
    width: Option<i32>,
    height: Option<i32>,
) -> (i32, i32, i32, i32) {
    let available_width = display.width_px.max(1);
    let available_height = display.height_px.max(1);
    let width = width.unwrap_or(available_width).max(1).min(available_width);
    let height = height
        .unwrap_or(available_height)
        .max(1)
        .min(available_height);
    let x = display.left + (available_width - width) / 2;
    let y = display.top + (available_height - height) / 2;
    (x, y, width, height)
}

fn window_summary_json(window: &WindowSummary) -> Value {
    json!({
        "id": window.id,
        "pid": window.pid,
        "exe": window.exe,
        "title": window.title,
        "rect": window.rect,
    })
}

fn resolve_window_target(target: &str) -> Result<WindowSummary> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        bail!("target must not be empty");
    }
    let windows = window_find::list_visible_windows()?;
    if let Ok(numeric) = trimmed.parse::<u64>() {
        if let Some(found) = windows.iter().find(|window| window.id == numeric) {
            return Ok(found.clone());
        }
    }
    window_find::match_target_window(&windows, trimmed)
        .cloned()
        .ok_or_else(|| anyhow!("window {trimmed:?} not found"))
}

fn resolve_pip_source(
    target: Option<&str>,
    exe: Option<&str>,
    active_target: Option<isize>,
) -> Result<(isize, Option<WindowSummary>)> {
    if let Some(target) = target.map(str::trim).filter(|value| !value.is_empty()) {
        if let Ok(numeric) = target.parse::<isize>() {
            if numeric != 0 {
                return Ok((numeric, None));
            }
        }
        let window = resolve_window_target(target)?;
        return Ok((window.id as isize, Some(window)));
    }
    if let Some(exe) = exe.map(str::trim).filter(|value| !value.is_empty()) {
        let windows = window_find::list_visible_windows()?;
        let window = window_find::match_target_window(&windows, exe)
            .cloned()
            .ok_or_else(|| anyhow!("no visible window found for exe {exe:?}"))?;
        return Ok((window.id as isize, Some(window)));
    }
    if let Some(hwnd) = active_target {
        return Ok((hwnd, None));
    }
    bail!("pip_open requires target or exe (or an active workspace window)")
}

fn wait_for_launched_window(pid: u32, exe: &str, timeout: Duration) -> Option<WindowSummary> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(windows) = window_find::list_visible_windows() {
            if let Some(found) = windows.iter().find(|window| window.pid == pid) {
                return Some(found.clone());
            }
            if Instant::now() >= deadline {
                if let Some(found) = window_find::match_target_window(&windows, exe) {
                    return Some(found.clone());
                }
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub fn handle_workspace_op(
    op: &str,
    mode: Option<&str>,
    target: Option<&str>,
    exe: Option<&str>,
    args: &[String],
    display_id: Option<u32>,
    width: Option<i32>,
    height: Option<i32>,
) -> Result<Value> {
    let normalized_op = op.trim().to_ascii_lowercase();
    match normalized_op.as_str() {
        "status" => Ok(serde_json::to_value(detect_workspace_status())?),
        "create" => {
            let status = detect_workspace_status();
            let requested_mode = match parse_mode_hint(mode)? {
                Some(mode_name) => mode_name,
                None => status.recommended_mode.clone(),
            };
            validate_mode_available(&requested_mode, &status)?;
            let display = pick_display(
                &status.displays,
                display_id,
                None,
                Some(&requested_mode),
                None,
            )?;
            let display_id_value = display.id;
            let workspace_rect = fit_window_rect(&display, width, height);
            {
                let mut runtime = lock_runtime();
                runtime.active_display_id = Some(display_id_value);
                runtime.active_target_hwnd = None;
            }
            let note = match requested_mode.as_str() {
                MODE_VIRTUAL_DISPLAY => {
                    "Isolated virtual display selected for workspace window placement."
                }
                MODE_RDP_CHILD_SESSION => {
                    "RDP child-session mode is ready; window placement targets the active display."
                }
                MODE_DWM_PIP => {
                    "DWM PiP viewport selected; pip_open previews a target window without CPU capture."
                }
                _ => "No isolated workspace mode is available.",
            };
            Ok(json!({
                "op": "create",
                "created": true,
                "mode": requested_mode,
                "display": display,
                "display_id": display_id_value,
                "workspace_rect": [
                    workspace_rect.0,
                    workspace_rect.1,
                    workspace_rect.2,
                    workspace_rect.3
                ],
                "recommended_mode": status.recommended_mode,
                "note": note,
                "status": status,
            }))
        }
        "launch" => {
            let exe_path = exe
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| anyhow!("launch requires exe"))?;
            let status = detect_workspace_status();
            let mode_hint = parse_mode_hint(mode)?;
            if let Some(mode_name) = mode_hint.as_deref() {
                validate_mode_available(mode_name, &status)?;
            }
            let active_display_id = lock_runtime().active_display_id;
            let display = pick_display(
                &status.displays,
                display_id,
                active_display_id,
                mode_hint.as_deref(),
                None,
            )?;
            let (x, y, w, h) = fit_window_rect(&display, width, height);
            let rect = [x, y, w, h];
            let pid = window_find::launch_app(exe_path, args, true)?;
            let window = wait_for_launched_window(pid, exe_path, Duration::from_millis(2000));
            let mut placed = false;
            if let Some(found) = &window {
                let target_hwnd = found.id as isize;
                move_window_to_rect(target_hwnd, x, y, w, h, true)?;
                placed = true;
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = Some(target_hwnd);
                runtime.active_display_id = Some(display.id);
            } else {
                let mut runtime = lock_runtime();
                runtime.active_display_id = Some(display.id);
            }
            let display_id_value = display.id;
            Ok(json!({
                "op": "launch",
                "launched": true,
                "pid": pid,
                "exe": exe_path,
                "display_id": display_id_value,
                "rect": rect,
                "placed": placed,
                "window": window.as_ref().map(window_summary_json),
            }))
        }
        "attach" => {
            let target_value = target
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| anyhow!("attach requires target"))?;
            let window = resolve_window_target(target_value)?;
            let status = detect_workspace_status();
            let mode_hint = parse_mode_hint(mode)?;
            if let Some(mode_name) = mode_hint.as_deref() {
                validate_mode_available(mode_name, &status)?;
            }
            let active_display_id = lock_runtime().active_display_id;
            let display = pick_display(
                &status.displays,
                display_id,
                active_display_id,
                mode_hint.as_deref(),
                Some(&window),
            )?;
            let (x, y, w, h) = fit_window_rect(&display, width, height);
            let target_hwnd = window.id as isize;
            move_window_to_rect(target_hwnd, x, y, w, h, true)?;
            {
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = Some(target_hwnd);
                runtime.active_display_id = Some(display.id);
            }
            let display_id_value = display.id;
            Ok(json!({
                "op": "attach",
                "attached": true,
                "target": target_value,
                "window": window_summary_json(&window),
                "display_id": display_id_value,
                "rect": [x, y, w, h],
            }))
        }
        "pip_open" => {
            let status = detect_workspace_status();
            if let Some(id) = display_id {
                if !status.displays.iter().any(|display| display.id == id) {
                    bail!("unknown display id {id}");
                }
            }
            let active_target = lock_runtime().active_target_hwnd;
            let (source_hwnd, window) = resolve_pip_source(target, exe, active_target)?;
            let pip_width = width.unwrap_or(480).clamp(160, 3840);
            let pip_height = height.unwrap_or(270).clamp(90, 2160);
            let title = window
                .as_ref()
                .map(|found| {
                    if found.title.trim().is_empty() {
                        "Freefall PiP".to_string()
                    } else {
                        found.title.clone()
                    }
                })
                .unwrap_or_else(|| {
                    target
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "Freefall PiP".to_string())
                });
            pip_window::open_pip(source_hwnd, &title, pip_width, pip_height)?;
            let display_id_value = display_id
                .or_else(|| lock_runtime().active_display_id)
                .or_else(|| {
                    status
                        .displays
                        .iter()
                        .find(|display| display.primary)
                        .map(|display| display.id)
                });
            {
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = Some(source_hwnd);
                if runtime.active_display_id.is_none() {
                    runtime.active_display_id = display_id_value;
                }
            }
            Ok(json!({
                "op": "pip_open",
                "open": true,
                "source_hwnd": source_hwnd,
                "title": title,
                "width": pip_width,
                "height": pip_height,
                "display_id": display_id_value,
                "window": window.as_ref().map(window_summary_json),
            }))
        }
        "pip_close" => {
            let was_open = pip_window::is_pip_open();
            pip_window::close_pip()?;
            Ok(json!({
                "op": "pip_close",
                "open": false,
                "closed": was_open,
            }))
        }
        "close" => {
            let was_open = pip_window::is_pip_open();
            pip_window::close_pip()?;
            {
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = None;
                runtime.active_display_id = None;
            }
            Ok(json!({
                "op": "close",
                "closed": true,
                "pip_closed": was_open,
                "status": detect_workspace_status(),
            }))
        }
        other => bail!("unknown workspace op {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pip_window::PipStubState;

    fn sample_display(id: u32, is_virtual: bool) -> DisplayDetail {
        DisplayDetail {
            id,
            device_name: format!("\\\\.\\DISPLAY{id}"),
            adapter_name: if is_virtual {
                "Parsec Virtual Display Adapter".to_string()
            } else {
                "NVIDIA GeForce RTX 4090".to_string()
            },
            primary: !is_virtual,
            is_virtual,
            virtual_driver: is_virtual.then(|| "Parsec Virtual".to_string()),
            left: if is_virtual { 1920 } else { 0 },
            top: 0,
            width_px: 1920,
            height_px: 1080,
            scale: 1.0,
        }
    }

    fn rdp_info(ready: bool) -> RdpChildSessionInfo {
        RdpChildSessionInfo {
            mstscax_present: ready,
            rdp_enabled: ready,
            child_sessions_enabled: ready,
            ready,
            note: String::new(),
        }
    }

    #[test]
    fn recommends_virtual_display_first() {
        let displays = vec![sample_display(2, true)];
        assert_eq!(
            recommend_workspace_mode(&displays, false, &rdp_info(true)),
            "vdd"
        );
        assert_eq!(
            recommend_workspace_mode(&displays, true, &rdp_info(false)),
            "vdd"
        );
    }

    #[test]
    fn recommends_pip_before_opt_in_rdp_then_unsupported() {
        assert_eq!(recommend_workspace_mode(&[], true, &rdp_info(false)), "pip");
        assert_eq!(recommend_workspace_mode(&[], false, &rdp_info(true)), "rdp");
        assert_eq!(
            recommend_workspace_mode(&[], false, &rdp_info(false)),
            "unsupported"
        );
    }

    #[test]
    fn normalizes_workspace_mode_aliases() {
        assert_eq!(parse_mode_hint(Some("auto")).unwrap(), None);
        assert_eq!(parse_mode_hint(None).unwrap(), None);
        assert_eq!(
            parse_mode_hint(Some("vdd")).unwrap().as_deref(),
            Some("vdd")
        );
        assert_eq!(
            parse_mode_hint(Some("pip")).unwrap().as_deref(),
            Some("pip")
        );
        assert_eq!(
            parse_mode_hint(Some("rdp-child")).unwrap().as_deref(),
            Some("rdp")
        );
        assert_eq!(
            parse_mode_hint(Some("virtual_display")).unwrap().as_deref(),
            Some("vdd")
        );
        assert_eq!(
            parse_mode_hint(Some("dwm_pip")).unwrap().as_deref(),
            Some("pip")
        );
        assert!(parse_mode_hint(Some("bogus")).is_err());
    }

    #[test]
    fn status_op_serializes_workspace_status_contract() {
        let value =
            handle_workspace_op("status", Some("auto"), None, None, &[], None, None, None).unwrap();
        assert!(value.get("displays").and_then(Value::as_array).is_some());
        assert!(value
            .get("virtual_displays")
            .and_then(Value::as_array)
            .is_some());
        assert!(value
            .get("recommended_mode")
            .and_then(Value::as_str)
            .is_some());
        assert!(value
            .get("dwm_pip_supported")
            .and_then(Value::as_bool)
            .is_some());
        assert!(value
            .get("rdp_child_session")
            .and_then(Value::as_object)
            .is_some());
        assert!(value.get("active_pip_open").is_some());
        assert!(value.get("active_target_hwnd").is_some());
        assert!(value.get("active_display_id").is_some());
        assert!(handle_workspace_op("not-an-op", None, None, None, &[], None, None, None).is_err());
    }

    #[test]
    fn clamps_rect_to_virtual_desktop_bounds() {
        let bounds = VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        };
        assert_eq!(
            clamp_rect_to_bounds(100, 100, 800, 600, bounds),
            (100, 100, 800, 600)
        );
        assert_eq!(
            clamp_rect_to_bounds(-50, -20, 400, 300, bounds),
            (0, 0, 400, 300)
        );
        assert_eq!(
            clamp_rect_to_bounds(1800, 1000, 400, 300, bounds),
            (1520, 780, 400, 300)
        );
        assert_eq!(
            clamp_rect_to_bounds(-100, -100, 3000, 2000, bounds),
            (0, 0, 1920, 1080)
        );
        assert_eq!(clamp_rect_to_bounds(10, 20, 0, -5, bounds), (10, 20, 1, 1));

        let offset = VirtualDesktopBounds {
            left: -1920,
            top: 0,
            width: 1920,
            height: 1080,
        };
        assert_eq!(
            clamp_rect_to_bounds(100, 50, 400, 300, offset),
            (-400, 50, 400, 300)
        );
    }

    #[test]
    fn pip_stub_lifecycle_tracks_open_window() {
        let mut pip = PipStubState::new();
        assert!(!pip.is_open());
        assert_eq!(pip.active_source_hwnd(), None);
        assert!(pip.retarget(0x1234).is_err());

        pip.open(0x1234).unwrap();
        assert!(pip.is_open());
        assert_eq!(pip.active_source_hwnd(), Some(0x1234));

        pip.retarget(0x5678).unwrap();
        assert_eq!(pip.active_source_hwnd(), Some(0x5678));
        assert!(pip.retarget(0).is_err());
        assert_eq!(pip.active_source_hwnd(), Some(0x5678));

        assert!(pip.close());
        assert!(!pip.is_open());
        assert_eq!(pip.active_source_hwnd(), None);
        assert!(!pip.close());
        assert!(pip.retarget(0x9999).is_err());
    }
}
