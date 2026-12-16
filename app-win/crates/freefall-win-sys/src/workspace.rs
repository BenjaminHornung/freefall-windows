//! Workspace orchestration for isolated virtual-display windows, read-only
//! RDP child-session readiness inspection, and DWM PiP preview lifecycle.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::traits::WindowSummary;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::displays::{self, DisplayDetail};
use crate::pip_window;
use crate::rdp_child;
use crate::window_find;

const MODE_VIRTUAL_DISPLAY: &str = "vdd";
const MODE_RDP_CHILD_SESSION: &str = "rdp-child";
const MODE_DWM_PIP: &str = "pip";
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
    pub active_pip_open: bool,
    pub active_target_hwnd: Option<isize>,
    pub active_display_id: Option<u32>,
}

#[derive(Default)]
struct WorkspaceRuntime {
    active_target_hwnd: Option<isize>,
    active_display_id: Option<u32>,
    saved_rects: HashMap<isize, [i32; 4]>,
    parked_hwnds: HashSet<isize>,
    active_mode: Option<String>,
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

/// Returns the off-screen parking origin used to make a DWM PiP source window
/// invisible on every physical monitor while remaining thumbnail/capturable.
pub fn compute_offscreen_origin(bounds: VirtualDesktopBounds) -> (i32, i32) {
    (
        bounds
            .left
            .saturating_add(bounds.width)
            .saturating_add(200)
            .max(12_000),
        0,
    )
}

#[cfg(windows)]
fn rect_intersects_virtual_desktop(rect: [i32; 4], bounds: VirtualDesktopBounds) -> bool {
    if rect[2] <= 0 || rect[3] <= 0 {
        return false;
    }
    let right = rect[0].saturating_add(rect[2]);
    let bottom = rect[1].saturating_add(rect[3]);
    let bounds_right = bounds.left.saturating_add(bounds.width);
    let bounds_bottom = bounds.top.saturating_add(bounds.height);
    rect[0] < bounds_right
        && right > bounds.left
        && rect[1] < bounds_bottom
        && bottom > bounds.top
}

#[cfg(windows)]
fn primary_center_rect(width: i32, height: i32) -> [i32; 4] {
    let (left, top, right, bottom) = displays::primary_work_area();
    let work_w = (right - left).max(1);
    let work_h = (bottom - top).max(1);
    let w = width.max(1).min(work_w);
    let h = height.max(1).min(work_h);
    [
        left + (work_w - w) / 2,
        top + (work_h - h) / 2,
        w,
        h,
    ]
}

/// Clean landscape desktop dimensions for off-screen parked source windows so
/// complex ribbons (Excel, Word, Paint) never collapse or inherit portrait
/// vertical-monitor dimensions.
pub const MIN_OFFSCREEN_SOURCE_W: i32 = 1440;
pub const MIN_OFFSCREEN_SOURCE_H: i32 = 900;
pub const MAX_OFFSCREEN_SOURCE_W: i32 = 1920;
pub const MAX_OFFSCREEN_SOURCE_H: i32 = 1200;

/// Computes clean landscape off-screen source dimensions (`1440x900..=1920x1200`).
/// Ignores portrait heights inherited from vertical monitors so PiP previews
/// stay crisp landscape without huge black sidebars.
pub fn resolve_offscreen_source_size(
    requested_w: Option<i32>,
    requested_h: Option<i32>,
    current_w: i32,
    current_h: i32,
) -> (i32, i32) {
    let valid_current_landscape = current_w >= MIN_OFFSCREEN_SOURCE_W
        && current_h >= MIN_OFFSCREEN_SOURCE_H
        && current_w >= current_h;
    let base_w = match requested_w {
        Some(w) if w >= MIN_OFFSCREEN_SOURCE_W => w,
        _ if valid_current_landscape => current_w,
        _ => MIN_OFFSCREEN_SOURCE_W,
    };
    let base_h = match requested_h {
        Some(h) if h >= MIN_OFFSCREEN_SOURCE_H => h,
        _ if valid_current_landscape => current_h,
        _ => MIN_OFFSCREEN_SOURCE_H,
    };
    let w = base_w.clamp(MIN_OFFSCREEN_SOURCE_W, MAX_OFFSCREEN_SOURCE_W);
    let h = base_h.clamp(MIN_OFFSCREEN_SOURCE_H, MAX_OFFSCREEN_SOURCE_H);
    if h > w {
        (MIN_OFFSCREEN_SOURCE_W, MIN_OFFSCREEN_SOURCE_H)
    } else {
        (w, h)
    }
}

/// Returns true when `hwnd` is currently parked off-screen by Freefall.
pub fn is_window_parked(hwnd: isize) -> bool {
    hwnd != 0 && lock_runtime().parked_hwnds.contains(&hwnd)
}

/// Parks a window far outside the virtual desktop without clamping to display
/// bounds. The saved pre-park rect is preserved across repeated parks.
#[cfg(windows)]
pub fn park_window_offscreen(
    hwnd: isize,
    width: Option<i32>,
    height: Option<i32>,
) -> Result<[i32; 4]> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowRect, IsIconic, IsWindow, IsZoomed, SetWindowPos, ShowWindow, SWP_NOACTIVATE,
        SWP_NOZORDER, SW_SHOWNOACTIVATE,
    };

    if hwnd == 0 {
        bail!("invalid window handle");
    }
    let target = HWND(hwnd as usize as *mut core::ffi::c_void);
    let current = unsafe {
        if !IsWindow(target).as_bool() {
            bail!("window handle is not valid");
        }
        // A maximized or minimized window (for example Excel remembering a
        // maximized portrait monitor) ignores SetWindowPos dimensions until
        // restored to normal state. SW_SHOWNOACTIVATE restores without stealing focus.
        if IsZoomed(target).as_bool() || IsIconic(target).as_bool() {
            let _ = ShowWindow(target, SW_SHOWNOACTIVATE);
        }
        let mut rect = RECT::default();
        GetWindowRect(target, &mut rect)?;
        [
            rect.left,
            rect.top,
            (rect.right - rect.left).max(1),
            (rect.bottom - rect.top).max(1),
        ]
    };
    let (off_x, off_y) = compute_offscreen_origin(displays::virtual_desktop_bounds());
    let (w, h) = resolve_offscreen_source_size(width, height, current[2], current[3]);
    unsafe {
        SetWindowPos(
            target,
            HWND::default(),
            off_x,
            off_y,
            w,
            h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        )?;
    }
    {
        let mut runtime = lock_runtime();
        if !runtime.parked_hwnds.contains(&hwnd) {
            runtime.saved_rects.insert(hwnd, current);
        }
        runtime.parked_hwnds.insert(hwnd);
    }
    Ok([off_x, off_y, w, h])
}

#[cfg(not(windows))]
pub fn park_window_offscreen(
    _hwnd: isize,
    _width: Option<i32>,
    _height: Option<i32>,
) -> Result<[i32; 4]> {
    bail!("park_window_offscreen is only supported on Windows")
}

/// Restores one parked window to its saved rect (or primary-monitor center if
/// that saved rect was itself off-screen).
#[cfg(windows)]
pub fn unpark_window(hwnd: isize) -> Result<Option<[i32; 4]>> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        IsWindow, SetWindowPos, SWP_NOACTIVATE, SWP_NOZORDER,
    };

    if hwnd == 0 {
        bail!("invalid window handle");
    }
    let (is_parked, saved) = {
        let runtime = lock_runtime();
        (
            runtime.parked_hwnds.contains(&hwnd),
            runtime.saved_rects.get(&hwnd).copied(),
        )
    };
    if !is_parked {
        return Ok(None);
    }
    let target = HWND(hwnd as usize as *mut core::ffi::c_void);
    if !unsafe { IsWindow(target).as_bool() } {
        let mut runtime = lock_runtime();
        runtime.parked_hwnds.remove(&hwnd);
        runtime.saved_rects.remove(&hwnd);
        return Ok(None);
    }
    let bounds = displays::virtual_desktop_bounds();
    let restored_rect = match saved {
        Some(rect) if rect_intersects_virtual_desktop(rect, bounds) => {
            [rect[0], rect[1], rect[2].max(1), rect[3].max(1)]
        }
        Some(rect) => primary_center_rect(rect[2], rect[3]),
        None => primary_center_rect(800, 600),
    };
    unsafe {
        SetWindowPos(
            target,
            HWND::default(),
            restored_rect[0],
            restored_rect[1],
            restored_rect[2],
            restored_rect[3],
            SWP_NOZORDER | SWP_NOACTIVATE,
        )?;
    }
    let mut runtime = lock_runtime();
    runtime.parked_hwnds.remove(&hwnd);
    runtime.saved_rects.remove(&hwnd);
    Ok(Some(restored_rect))
}

#[cfg(not(windows))]
pub fn unpark_window(hwnd: isize) -> Result<Option<[i32; 4]>> {
    if hwnd == 0 {
        bail!("invalid window handle");
    }
    let mut runtime = lock_runtime();
    let was_parked = runtime.parked_hwnds.remove(&hwnd);
    let saved = runtime.saved_rects.remove(&hwnd);
    if was_parked {
        Ok(saved)
    } else {
        Ok(None)
    }
}

pub fn unpark_all() -> usize {
    let parked: Vec<isize> = {
        let runtime = lock_runtime();
        runtime.parked_hwnds.iter().copied().collect()
    };
    let mut restored = 0;
    for hwnd in parked {
        if let Ok(Some(_)) = unpark_window(hwnd) {
            restored += 1;
        }
    }
    restored
}

/// Returns the active workspace target only while it is parked off-screen so
/// the capture thread can stream it with `PrintWindow`.
pub fn active_offscreen_target_hwnd() -> Option<isize> {
    #[cfg(not(windows))]
    {
        return None;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::IsWindow;

        let mut runtime = lock_runtime();
        let hwnd = runtime.active_target_hwnd?;
        if !runtime.parked_hwnds.contains(&hwnd) {
            return None;
        }
        let target = HWND(hwnd as usize as *mut core::ffi::c_void);
        if !unsafe { IsWindow(target).as_bool() } {
            runtime.parked_hwnds.remove(&hwnd);
            runtime.saved_rects.remove(&hwnd);
            return None;
        }
        Some(hwnd)
    }
}

#[cfg(windows)]
pub fn read_window_title(hwnd: isize) -> Option<String> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowTextLengthW, GetWindowTextW, IsWindow,
    };

    if hwnd == 0 {
        return None;
    }
    let target = HWND(hwnd as usize as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(target).as_bool() {
            return None;
        }
        let len = GetWindowTextLengthW(target);
        let mut buffer = vec![0u16; len.max(0) as usize + 1];
        let copied = GetWindowTextW(target, &mut buffer);
        if copied <= 0 {
            return None;
        }
        let title = String::from_utf16_lossy(&buffer[..copied as usize]);
        let trimmed = title.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

#[cfg(not(windows))]
pub fn read_window_title(_hwnd: isize) -> Option<String> {
    None
}

#[cfg(windows)]
fn read_window_rect(hwnd: isize) -> Option<[i32; 4]> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowRect, IsWindow};

    if hwnd == 0 {
        return None;
    }
    let target = HWND(hwnd as usize as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(target).as_bool() {
            return None;
        }
        let mut rect = RECT::default();
        GetWindowRect(target, &mut rect).ok()?;
        Some([
            rect.left,
            rect.top,
            (rect.right - rect.left).max(1),
            (rect.bottom - rect.top).max(1),
        ])
    }
}

#[cfg(not(windows))]
fn read_window_rect(_hwnd: isize) -> Option<[i32; 4]> {
    None
}

fn clean_window_title(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().all(|c| c.is_ascii_digit()) {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn format_pip_title(source_title: &str) -> String {
    match clean_window_title(source_title) {
        Some(title) => format!("Freefall PiP · {title}"),
        None => "Freefall PiP".to_string(),
    }
}

fn resolve_window_title(window: Option<&WindowSummary>, hwnd: isize) -> String {
    window
        .and_then(|found| clean_window_title(&found.title))
        .or_else(|| read_window_title(hwnd).and_then(|title| clean_window_title(&title)))
        .unwrap_or_default()
}

fn isolation_for(mode: &str, parked_offscreen: bool) -> &'static str {
    match mode {
        MODE_VIRTUAL_DISPLAY => "vdd",
        MODE_RDP_CHILD_SESSION => "rdp_child",
        MODE_DWM_PIP => {
            if parked_offscreen {
                "offscreen_pip"
            } else {
                "visible_pip"
            }
        }
        _ => "visible_pip",
    }
}

fn pip_badge_label(mode: &str, parked_offscreen: bool) -> &'static str {
    match isolation_for(mode, parked_offscreen) {
        "vdd" => "PiP · VDD",
        "rdp_child" => "PiP · RDP Child",
        "offscreen_pip" => "PiP · Offscreen",
        _ => "PiP · Visible",
    }
}

fn should_park_offscreen(mode: &str, offscreen: Option<bool>) -> bool {
    mode == MODE_DWM_PIP && offscreen.unwrap_or(true)
}

fn fallback_mode_after_rdp_failure(
    virtual_displays: &[DisplayDetail],
    dwm_pip_supported: bool,
) -> Option<&'static str> {
    if !virtual_displays.is_empty() {
        Some(MODE_VIRTUAL_DISPLAY)
    } else if dwm_pip_supported {
        Some(MODE_DWM_PIP)
    } else {
        None
    }
}

fn insert_rdp_fallback_fields(
    extras: &mut Value,
    fallback_from: Option<&str>,
    fallback_reason: Option<String>,
) {
    if let (Some(from), Some(object)) = (fallback_from, extras.as_object_mut()) {
        object.insert("fallback_from".to_string(), json!(from));
        object.insert("fallback_reason".to_string(), json!(fallback_reason));
    }
}

fn resolve_effective_mode(
    mode_hint: Option<String>,
    active_mode: Option<String>,
    status: &WorkspaceStatus,
) -> String {
    mode_hint
        .or(active_mode)
        .unwrap_or_else(|| status.recommended_mode.clone())
}

fn is_hwnd_parked(hwnd: isize) -> bool {
    lock_runtime().parked_hwnds.contains(&hwnd)
}

fn workspace_response(
    op: &str,
    mode: &str,
    source_hwnd: Option<isize>,
    title: &str,
    parked_offscreen: bool,
    display_id: Option<u32>,
    rect: Option<[i32; 4]>,
) -> Value {
    let pip_open = pip_window::is_pip_open() || rdp_child::is_rdp_child_open();
    let pip_hwnd = pip_window::active_pip_hwnd().or_else(rdp_child::active_rdp_child_hwnd);
    let source_size = pip_window::query_source_size();
    json!({
        "ok": true,
        "op": op,
        "mode": mode,
        "isolation": isolation_for(mode, parked_offscreen),
        "pip_open": pip_open,
        "pip_hwnd": pip_hwnd,
        "source_hwnd": source_hwnd,
        "source_size": source_size,
        "title": title,
        "parked_offscreen": parked_offscreen,
        "display_id": display_id,
        "rect": rect,
    })
}

fn response_with_extras(
    op: &str,
    mode: &str,
    source_hwnd: Option<isize>,
    title: &str,
    parked_offscreen: bool,
    display_id: Option<u32>,
    rect: Option<[i32; 4]>,
    extras: Value,
) -> Value {
    let mut response = workspace_response(
        op,
        mode,
        source_hwnd,
        title,
        parked_offscreen,
        display_id,
        rect,
    );
    if let (Some(target), Some(extra)) = (response.as_object_mut(), extras.as_object()) {
        for (key, value) in extra {
            target.insert(key.clone(), value.clone());
        }
    }
    response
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
    let active_pip_open = pip_window::is_pip_open() || rdp_child::is_rdp_child_open();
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

fn inspect_rdp_child_session() -> RdpChildSessionInfo {
    let probe = rdp_child::probe_wts_child_sessions();
    let child_sessions_enabled = probe.child_sessions_enabled == Some(true);
    let ready = probe.mstscax_present
        && probe.atl_present
        && probe.child_sessions_enabled == Some(true)
        && probe.prog_id.is_some();

    let note = if !cfg!(windows) {
        "RDP child-session inspection is only available on Windows (read-only).".to_string()
    } else if ready {
        format!(
            "RDP child-session prerequisites are ready ({}; WTSIsChildSessionsEnabled=true, read-only). Child sessions are local loopback-only and Freefall never modifies the registry or Terminal Services policy.",
            probe.prog_id.as_deref().unwrap_or("MsTscAx")
        )
    } else {
        let mut missing = Vec::new();
        if !probe.mstscax_present {
            missing.push("mstscax.dll missing from %SystemRoot%\\System32".to_string());
        }
        if !probe.atl_present {
            missing.push("atl.dll missing from %SystemRoot%\\System32".to_string());
        }
        if probe.prog_id.is_none() {
            missing.push("no registered MsTscAx.MsTscAx.* ProgID in HKCR".to_string());
        }
        match probe.child_sessions_enabled {
            Some(true) => {}
            Some(false) => missing.push(
                "Windows child sessions are disabled (WTSIsChildSessionsEnabled=false); run `.\\scripts\\setup-rdp-pip.ps1 -Enable` once as Administrator on Windows Pro/Enterprise".to_string(),
            ),
            None => missing.push(
                "WTSIsChildSessionsEnabled could not be queried (requires Windows Pro/Enterprise with child sessions enabled)".to_string(),
            ),
        }
        format!(
            "RDP child-session not ready: {}. Inspection is read-only; Freefall never enables child sessions, modifies the registry or Terminal Services policy.",
            missing.join("; ")
        )
    };

    RdpChildSessionInfo {
        mstscax_present: probe.mstscax_present,
        atl_present: probe.atl_present,
        child_sessions_enabled,
        active_child_session_id: probe.active_child_session_id,
        prog_id: probe.prog_id,
        ready,
        note,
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
                let window = window_find::list_visible_windows()
                    .ok()
                    .and_then(|windows| {
                        windows
                            .into_iter()
                            .find(|window| window.id as isize == numeric)
                    });
                return Ok((numeric, window));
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

fn launch_window_matches(window: &WindowSummary, exe: &str) -> bool {
    let exe_low = exe.trim().to_ascii_lowercase();
    if exe_low.is_empty() {
        return false;
    }
    let exe_name = exe_low
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_low.as_str());
    let exe_stem = exe_name.strip_suffix(".exe").unwrap_or(exe_name);
    if exe_stem.is_empty() {
        return false;
    }
    let window_exe_low = window.exe.to_ascii_lowercase();
    let window_exe_stem = window_exe_low
        .strip_suffix(".exe")
        .unwrap_or(window_exe_low.as_str());
    let title_low = window.title.to_ascii_lowercase();
    if window_exe_low == exe_name || window_exe_stem == exe_stem {
        return true;
    }
    if window_exe_low.contains(exe_stem) || window_exe_stem.contains(exe_stem) {
        return true;
    }
    if title_low.contains(exe_stem) {
        return true;
    }
    // Windows 11 Store app execution aliases can launch a different process
    // and window title (for example mspaint.exe -> Paint).
    matches!(exe_stem, "mspaint")
        && (window_exe_low.contains("paint") || title_low.contains("paint"))
}

fn find_launched_window(
    windows: &[WindowSummary],
    pid: u32,
    exe: &str,
    before_ids: &HashSet<u64>,
) -> Option<WindowSummary> {
    if pid != 0 {
        if let Some(found) = windows.iter().find(|window| window.pid == pid) {
            return Some(found.clone());
        }
    }
    windows
        .iter()
        .find(|window| !before_ids.contains(&window.id) && launch_window_matches(window, exe))
        .cloned()
}

fn wait_for_launched_window(
    pid: u32,
    exe: &str,
    before_ids: &HashSet<u64>,
    timeout: Duration,
) -> Option<WindowSummary> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(windows) = window_find::list_visible_windows() {
            if let Some(found) = find_launched_window(&windows, pid, exe, before_ids) {
                return Some(found);
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(10));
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
    handle_workspace_op_ex(
        op, mode, target, exe, args, display_id, width, height, None,
    )
}

pub fn handle_workspace_op_ex(
    op: &str,
    mode: Option<&str>,
    target: Option<&str>,
    exe: Option<&str>,
    args: &[String],
    display_id: Option<u32>,
    width: Option<i32>,
    height: Option<i32>,
    offscreen: Option<bool>,
) -> Result<Value> {
    let normalized_op = op.trim().to_ascii_lowercase();
    match normalized_op.as_str() {
        "status" => {
            let status = detect_workspace_status();
            let (active_mode, stored_target, stored_display, active_parked) = {
                let runtime = lock_runtime();
                let active_parked = runtime
                    .active_target_hwnd
                    .map(|hwnd| runtime.parked_hwnds.contains(&hwnd))
                    .unwrap_or(false);
                (
                    runtime.active_mode.clone(),
                    runtime.active_target_hwnd,
                    runtime.active_display_id,
                    active_parked,
                )
            };
            let mode = active_mode.unwrap_or_else(|| status.recommended_mode.clone());
            let source_hwnd = stored_target.or_else(|| {
                if status.active_pip_open {
                    pip_window::active_source_hwnd()
                } else {
                    None
                }
            });
            let title = source_hwnd
                .map(|hwnd| resolve_window_title(None, hwnd))
                .unwrap_or_default();
            let rect = source_hwnd.and_then(read_window_rect);
            let extras = serde_json::to_value(&status)?;
            Ok(response_with_extras(
                "status",
                &mode,
                source_hwnd,
                &title,
                active_parked,
                stored_display.or(status.active_display_id),
                rect,
                extras,
            ))
        }
        "create" => {
            let mut status = detect_workspace_status();
            let mode_hint = parse_mode_hint(mode)?;
            let is_auto = mode_hint.is_none();
            let mut requested_mode = match mode_hint {
                Some(mode_name) => mode_name,
                None => status.recommended_mode.clone(),
            };
            validate_mode_available(&requested_mode, &status)?;
            let mut display = pick_display(
                &status.displays,
                display_id,
                None,
                Some(&requested_mode),
                None,
            )?;
            let mut workspace_rect = fit_window_rect(&display, width, height);
            let mut rdp_handle: Option<rdp_child::RdpChildHandleInfo> = None;
            let mut fallback_from: Option<&str> = None;
            let mut fallback_reason: Option<String> = None;
            if requested_mode == MODE_RDP_CHILD_SESSION {
                let rdp_width = width.unwrap_or(960);
                let rdp_height = height.unwrap_or(600);
                match rdp_child::open_rdp_child(
                    rdp_width,
                    rdp_height,
                    rdp_child::DEFAULT_RDP_CHILD_TITLE,
                ) {
                    Ok(handle) => rdp_handle = Some(handle),
                    Err(err) => {
                        if !is_auto {
                            return Err(err.context("failed to open RDP child-session window"));
                        }
                        let reason = err.to_string();
                        let Some(fallback) = fallback_mode_after_rdp_failure(
                            &status.virtual_displays,
                            status.dwm_pip_supported,
                        ) else {
                            return Err(anyhow!(
                                "RDP child-session window failed ({reason}) and no fallback workspace mode is available"
                            ));
                        };
                        requested_mode = fallback.to_string();
                        fallback_from = Some("rdp-child");
                        fallback_reason = Some(reason);
                        display = pick_display(
                            &status.displays,
                            display_id,
                            None,
                            Some(&requested_mode),
                            None,
                        )?;
                        workspace_rect = fit_window_rect(&display, width, height);
                    }
                }
            }
            let display_id_value = display.id;
            let _ = unpark_all();
            {
                let mut runtime = lock_runtime();
                runtime.active_display_id = Some(display_id_value);
                runtime.active_target_hwnd = None;
                runtime.active_mode = Some(requested_mode.clone());
            }
            let note = match requested_mode.as_str() {
                MODE_VIRTUAL_DISPLAY => {
                    "Isolated virtual display selected for workspace window placement."
                }
                MODE_RDP_CHILD_SESSION => {
                    "RDP child-session loopback window opened."
                }
                MODE_DWM_PIP => {
                    "DWM PiP viewport selected; pip_open previews a target window without CPU capture."
                }
                _ => "No isolated workspace mode is available.",
            };
            let mut extras = json!({
                "created": true,
                "display": display,
                "workspace_rect": [
                    workspace_rect.0,
                    workspace_rect.1,
                    workspace_rect.2,
                    workspace_rect.3
                ],
                "recommended_mode": status.recommended_mode,
                "note": note,
                "status": status,
            });
            if let Some(handle) = &rdp_handle {
                status.active_pip_open =
                    pip_window::is_pip_open() || rdp_child::is_rdp_child_open();
                if let Some(object) = extras.as_object_mut() {
                    object.insert("rdp_child_open".to_string(), json!(true));
                    object.insert("rdp_child_hwnd".to_string(), json!(handle.hwnd));
                    object.insert("rdp_child_prog_id".to_string(), json!(handle.prog_id));
                    object.insert(
                        "rdp_child_session_id".to_string(),
                        json!(handle.child_session_id),
                    );
                }
            }
            insert_rdp_fallback_fields(&mut extras, fallback_from, fallback_reason);
            Ok(response_with_extras(
                "create",
                &requested_mode,
                None,
                "",
                false,
                Some(display_id_value),
                Some([
                    workspace_rect.0,
                    workspace_rect.1,
                    workspace_rect.2,
                    workspace_rect.3,
                ]),
                extras,
            ))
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
            let (active_display_id, active_mode) = {
                let runtime = lock_runtime();
                (runtime.active_display_id, runtime.active_mode.clone())
            };
            let effective_mode = resolve_effective_mode(mode_hint, active_mode, &status);
            let display = pick_display(
                &status.displays,
                display_id,
                active_display_id,
                Some(&effective_mode),
                None,
            )?;
            let (x, y, w, h) = fit_window_rect(&display, width, height);
            let display_rect = [x, y, w, h];
            let should_park = should_park_offscreen(&effective_mode, offscreen);
            // Off-screen source windows always use a spacious desktop size (>=1440x900)
            // so responsive ribbons (Excel, Word, Paint) never collapse, even when callers
            // pass smaller PiP preview dimensions like 640x400 or 960x600.
            let (src_w, src_h) = resolve_offscreen_source_size(width, height, 0, 0);
            let park_w = Some(src_w);
            let park_h = Some(src_h);
            let launch_pos = if should_park {
                let (off_x, off_y) = compute_offscreen_origin(displays::virtual_desktop_bounds());
                Some((off_x, off_y, src_w, src_h))
            } else {
                Some((x, y, w, h))
            };
            let before_ids: HashSet<u64> = window_find::list_visible_windows()
                .map(|windows| windows.into_iter().map(|window| window.id).collect())
                .unwrap_or_default();
            let pid = window_find::launch_app_at(exe_path, args, true, launch_pos)?;
            let window =
                wait_for_launched_window(pid, exe_path, &before_ids, Duration::from_millis(5000));
            let mut placed = false;
            let mut parked = false;
            let mut rect = display_rect;
            let mut title = String::new();
            if let Some(found) = &window {
                let target_hwnd = found.id as isize;
                title = resolve_window_title(Some(found), target_hwnd);
                if should_park {
                    rect = park_window_offscreen(target_hwnd, park_w, park_h)?;
                    parked = true;
                } else {
                    let _ = unpark_window(target_hwnd);
                    move_window_to_rect(target_hwnd, x, y, w, h, true)?;
                }
                placed = true;
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = Some(target_hwnd);
                runtime.active_display_id = Some(display.id);
                runtime.active_mode = Some(effective_mode.clone());
            } else {
                let mut runtime = lock_runtime();
                runtime.active_display_id = Some(display.id);
                runtime.active_mode = Some(effective_mode.clone());
            }
            let display_id_value = display.id;
            let extras = json!({
                "launched": true,
                "pid": pid,
                "exe": exe_path,
                "placed": placed,
                "window": window.as_ref().map(window_summary_json),
            });
            Ok(response_with_extras(
                "launch",
                &effective_mode,
                window.as_ref().map(|found| found.id as isize),
                &title,
                parked,
                Some(display_id_value),
                Some(rect),
                extras,
            ))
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
            let (active_display_id, active_mode) = {
                let runtime = lock_runtime();
                (runtime.active_display_id, runtime.active_mode.clone())
            };
            let effective_mode = resolve_effective_mode(mode_hint, active_mode, &status);
            let display = pick_display(
                &status.displays,
                display_id,
                active_display_id,
                Some(&effective_mode),
                Some(&window),
            )?;
            let (x, y, w, h) = fit_window_rect(&display, width, height);
            let target_hwnd = window.id as isize;
            let title = resolve_window_title(Some(&window), target_hwnd);
            let should_park = should_park_offscreen(&effective_mode, offscreen);
            let (rect, parked) = if should_park {
                (park_window_offscreen(target_hwnd, width, height)?, true)
            } else {
                let _ = unpark_window(target_hwnd);
                move_window_to_rect(target_hwnd, x, y, w, h, true)?;
                ([x, y, w, h], false)
            };
            {
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = Some(target_hwnd);
                runtime.active_display_id = Some(display.id);
                runtime.active_mode = Some(effective_mode.clone());
            }
            let display_id_value = display.id;
            let extras = json!({
                "attached": true,
                "target": target_value,
                "window": window_summary_json(&window),
            });
            Ok(response_with_extras(
                "attach",
                &effective_mode,
                Some(target_hwnd),
                &title,
                parked,
                Some(display_id_value),
                Some(rect),
                extras,
            ))
        }
        "pip_open" => {
            let status = detect_workspace_status();
            if let Some(id) = display_id {
                if !status.displays.iter().any(|display| display.id == id) {
                    bail!("unknown display id {id}");
                }
            }
            let mode_hint = parse_mode_hint(mode)?;
            let is_auto = mode_hint.is_none();
            let (active_target, active_display_id, active_mode) = {
                let runtime = lock_runtime();
                (
                    runtime.active_target_hwnd,
                    runtime.active_display_id,
                    runtime.active_mode.clone(),
                )
            };
            let mut effective_mode = resolve_effective_mode(mode_hint, active_mode, &status);
            let mut fallback_from: Option<&str> = None;
            let mut fallback_reason: Option<String> = None;
            if effective_mode == MODE_RDP_CHILD_SESSION {
                let rdp_width = width.unwrap_or(960);
                let rdp_height = height.unwrap_or(600);
                match rdp_child::open_rdp_child(
                    rdp_width,
                    rdp_height,
                    rdp_child::DEFAULT_RDP_CHILD_TITLE,
                ) {
                    Ok(handle) => {
                        let display_id_value = display_id
                            .or(active_display_id)
                            .or_else(|| {
                                status
                                    .displays
                                    .iter()
                                    .find(|display| display.primary)
                                    .map(|display| display.id)
                            });
                        {
                            let mut runtime = lock_runtime();
                            runtime.active_target_hwnd = None;
                            runtime.active_mode = Some(effective_mode.clone());
                            if runtime.active_display_id.is_none() {
                                runtime.active_display_id = display_id_value;
                            }
                        }
                        let extras = json!({
                            "open": true,
                            "width": handle.width,
                            "height": handle.height,
                            "window": Value::Null,
                            "rdp_child_open": true,
                            "rdp_child_hwnd": handle.hwnd,
                            "rdp_child_prog_id": handle.prog_id,
                            "rdp_child_session_id": handle.child_session_id,
                        });
                        return Ok(response_with_extras(
                            "pip_open",
                            &effective_mode,
                            None,
                            &handle.title,
                            false,
                            display_id_value,
                            None,
                            extras,
                        ));
                    }
                    Err(err) => {
                        if !is_auto {
                            return Err(err.context("failed to open RDP child-session window"));
                        }
                        let reason = err.to_string();
                        let Some(fallback) = fallback_mode_after_rdp_failure(
                            &status.virtual_displays,
                            status.dwm_pip_supported,
                        ) else {
                            return Err(anyhow!(
                                "RDP child-session window failed ({reason}) and no fallback workspace mode is available"
                            ));
                        };
                        effective_mode = fallback.to_string();
                        fallback_from = Some("rdp-child");
                        fallback_reason = Some(reason);
                    }
                }
            }
            let (source_hwnd, window) = resolve_pip_source(target, exe, active_target)?;
            let source_title = resolve_window_title(window.as_ref(), source_hwnd);
            let title = format_pip_title(&source_title);
            let pip_width = width.unwrap_or(720).clamp(320, 1280);
            let pip_height = height.unwrap_or(450).clamp(200, 800);
            let should_park = should_park_offscreen(&effective_mode, offscreen);
            let parked = if should_park {
                park_window_offscreen(source_hwnd, None, None)?;
                true
            } else {
                let _ = unpark_window(source_hwnd);
                false
            };
            let badge = pip_badge_label(&effective_mode, parked);
            if let Err(err) =
                pip_window::open_pip_with_badge(source_hwnd, &title, badge, pip_width, pip_height)
            {
                if parked {
                    let _ = unpark_window(source_hwnd);
                }
                return Err(err);
            }
            let display_id_value = display_id
                .or(active_display_id)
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
                runtime.active_mode = Some(effective_mode.clone());
                if runtime.active_display_id.is_none() {
                    runtime.active_display_id = display_id_value;
                }
            }
            let rect = read_window_rect(source_hwnd)
                .or_else(|| window.as_ref().map(|found| found.rect));
            let mut extras = json!({
                "open": true,
                "width": pip_width,
                "height": pip_height,
                "window": window.as_ref().map(window_summary_json),
            });
            insert_rdp_fallback_fields(&mut extras, fallback_from, fallback_reason);
            Ok(response_with_extras(
                "pip_open",
                &effective_mode,
                Some(source_hwnd),
                &title,
                parked,
                display_id_value,
                rect,
                extras,
            ))
        }
        "pip_close" => {
            let mode_hint = parse_mode_hint(mode)?;
            let status = detect_workspace_status();
            let was_pip_open = pip_window::is_pip_open();
            let was_rdp_open = rdp_child::is_rdp_child_open();
            let was_open = was_pip_open || was_rdp_open;
            let pip_close_result = pip_window::close_pip();
            // Hide the RDP child viewer instead of disconnecting so the user's
            // authenticated Windows Child Session stays alive across reopen.
            // Explicit `workspace close` still performs a full disconnect.
            let rdp_hide_result = rdp_child::hide_rdp_child();
            let restored = unpark_all();
            pip_close_result?;
            rdp_hide_result?;
            let (active_target, active_display_id, active_mode) = {
                let runtime = lock_runtime();
                (
                    runtime.active_target_hwnd,
                    runtime.active_display_id,
                    runtime.active_mode.clone(),
                )
            };
            let mode = mode_hint
                .or(active_mode)
                .unwrap_or_else(|| status.recommended_mode.clone());
            let title = active_target
                .map(|hwnd| resolve_window_title(None, hwnd))
                .unwrap_or_default();
            let rect = active_target.and_then(read_window_rect);
            let parked = active_target.map(is_hwnd_parked).unwrap_or(false);
            let extras = json!({
                "open": false,
                "closed": was_open,
                "pip_closed": was_pip_open,
                "rdp_child_closed": was_rdp_open,
                "rdp_child_hidden": was_rdp_open,
                "rdp_child_session_preserved": rdp_child::has_persistent_rdp_child(),
                "unparked": restored,
            });
            Ok(response_with_extras(
                "pip_close",
                &mode,
                active_target,
                &title,
                parked,
                active_display_id,
                rect,
                extras,
            ))
        }
        "close" => {
            let mode_hint = parse_mode_hint(mode)?;
            let status_before = detect_workspace_status();
            let previous_mode = {
                let runtime = lock_runtime();
                mode_hint
                    .or(runtime.active_mode.clone())
                    .unwrap_or_else(|| status_before.recommended_mode.clone())
            };
            let was_pip_open = pip_window::is_pip_open();
            let was_rdp_open =
                rdp_child::is_rdp_child_open() || rdp_child::has_persistent_rdp_child();
            let was_open = was_pip_open || was_rdp_open;
            let pip_close_result = pip_window::close_pip();
            let rdp_close_result = rdp_child::close_rdp_child();
            let restored = unpark_all();
            {
                let mut runtime = lock_runtime();
                runtime.active_target_hwnd = None;
                runtime.active_display_id = None;
                runtime.active_mode = None;
            }
            pip_close_result?;
            rdp_close_result?;
            let extras = json!({
                "closed": true,
                "pip_closed": was_open,
                "rdp_child_closed": was_rdp_open,
                "unparked": restored,
                "status": detect_workspace_status(),
            });
            Ok(response_with_extras(
                "close",
                &previous_mode,
                None,
                "",
                false,
                None,
                None,
                extras,
            ))
        }
        "unpark" => {
            let mode_hint = parse_mode_hint(mode)?;
            let status = detect_workspace_status();
            let (active_target, active_display_id, active_mode) = {
                let runtime = lock_runtime();
                (
                    runtime.active_target_hwnd,
                    runtime.active_display_id,
                    runtime.active_mode.clone(),
                )
            };
            let effective_mode = resolve_effective_mode(mode_hint, active_mode, &status);
            let target_hwnd = match target.map(str::trim).filter(|value| !value.is_empty()) {
                Some(raw) => {
                    if let Ok(numeric) = raw.parse::<isize>() {
                        if numeric == 0 {
                            bail!("invalid window handle");
                        }
                        Some(numeric)
                    } else {
                        Some(resolve_window_target(raw)?.id as isize)
                    }
                }
                None => None,
            };
            let (restored_rect, restored_count) = match target_hwnd {
                Some(hwnd) => {
                    let restored = unpark_window(hwnd)?;
                    (restored, usize::from(restored.is_some()))
                }
                None => {
                    let count = unpark_all();
                    (active_target.and_then(read_window_rect), count)
                }
            };
            let source_hwnd = target_hwnd.or(active_target);
            let title = source_hwnd
                .map(|hwnd| resolve_window_title(None, hwnd))
                .unwrap_or_default();
            let parked = source_hwnd.map(is_hwnd_parked).unwrap_or(false);
            let extras = json!({
                "unparked": restored_count,
            });
            Ok(response_with_extras(
                "unpark",
                &effective_mode,
                source_hwnd,
                &title,
                parked,
                active_display_id,
                restored_rect,
                extras,
            ))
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
            atl_present: ready,
            child_sessions_enabled: ready,
            active_child_session_id: None,
            prog_id: ready.then(|| "MsTscAx.MsTscAx.13".to_string()),
            ready,
            note: if ready {
                "ready".to_string()
            } else {
                r"run .\scripts\setup-rdp-pip.ps1 -Enable".to_string()
            },
        }
    }

    #[test]
    fn recommends_vdd_first_then_pip_then_rdp_child_then_unsupported() {
        let displays = vec![sample_display(2, true)];
        assert_eq!(
            recommend_workspace_mode(&displays, false, &rdp_info(true)),
            "vdd"
        );
        assert_eq!(
            recommend_workspace_mode(&displays, true, &rdp_info(true)),
            "vdd"
        );
        assert_eq!(
            recommend_workspace_mode(&[], true, &rdp_info(true)),
            "pip"
        );
        assert_eq!(
            recommend_workspace_mode(&[], false, &rdp_info(true)),
            "rdp-child"
        );
        assert_eq!(
            recommend_workspace_mode(&displays, false, &rdp_info(false)),
            "vdd"
        );
        assert_eq!(recommend_workspace_mode(&[], true, &rdp_info(false)), "pip");
        assert_eq!(
            recommend_workspace_mode(&[], false, &rdp_info(false)),
            "unsupported"
        );
    }

    #[test]
    fn rdp_child_failure_falls_back_to_vdd_then_pip() {
        let displays = vec![sample_display(2, true)];
        assert_eq!(
            fallback_mode_after_rdp_failure(&displays, false),
            Some("vdd")
        );
        assert_eq!(
            fallback_mode_after_rdp_failure(&displays, true),
            Some("vdd")
        );
        assert_eq!(fallback_mode_after_rdp_failure(&[], true), Some("pip"));
        assert_eq!(fallback_mode_after_rdp_failure(&[], false), None);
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
            Some("rdp-child")
        );
        assert_eq!(
            parse_mode_hint(Some("rdp")).unwrap().as_deref(),
            Some("rdp-child")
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
    fn inspect_rdp_child_session_uses_read_only_wts_probe() {
        let info = inspect_rdp_child_session();
        let probe = rdp_child::probe_wts_child_sessions();
        assert_eq!(info.mstscax_present, probe.mstscax_present);
        assert_eq!(info.atl_present, probe.atl_present);
        assert_eq!(
            info.child_sessions_enabled,
            probe.child_sessions_enabled == Some(true)
        );
        assert_eq!(info.active_child_session_id, probe.active_child_session_id);
        assert_eq!(info.prog_id, probe.prog_id);
        assert_eq!(
            info.ready,
            probe.mstscax_present
                && probe.atl_present
                && probe.child_sessions_enabled == Some(true)
                && probe.prog_id.is_some()
        );
        if !cfg!(windows) {
            assert!(!info.ready);
            assert!(info.note.contains("only available on Windows"));
        } else if probe.child_sessions_enabled != Some(true) {
            assert!(
                info.note.contains("setup-rdp-pip.ps1 -Enable"),
                "note should mention explicit opt-in script: {}",
                info.note
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn explicit_rdp_child_create_refuses_when_child_sessions_disabled() {
        let probe = rdp_child::probe_wts_child_sessions();
        if probe.child_sessions_enabled != Some(true) {
            let err = handle_workspace_op_ex(
                "create",
                Some("rdp-child"),
                None,
                None,
                &[],
                None,
                None,
                None,
                None,
            )
            .expect_err("explicit rdp-child mode must refuse when not ready");
            let message = err.to_string();
            assert!(
                message.contains("RDP child-session mode is not ready"),
                "unexpected error: {message}"
            );
            assert!(
                message.contains("setup-rdp-pip.ps1 -Enable"),
                "unexpected error: {message}"
            );
        }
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
        for key in [
            "ok",
            "op",
            "mode",
            "isolation",
            "pip_open",
            "pip_hwnd",
            "source_hwnd",
            "source_size",
            "title",
            "parked_offscreen",
            "display_id",
            "rect",
        ] {
            assert!(value.get(key).is_some(), "status missing unified field {key}");
        }
        assert_eq!(value["ok"], json!(true));
        assert_eq!(value["op"], json!("status"));
        assert!(handle_workspace_op("not-an-op", None, None, None, &[], None, None, None).is_err());
    }

    #[test]
    fn computes_offscreen_origin_for_positive_and_negative_virtual_desktops() {
        let positive = VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 3840,
            height: 1080,
        };
        assert_eq!(compute_offscreen_origin(positive), (12_000, 0));

        let negative = VirtualDesktopBounds {
            left: -1920,
            top: -1080,
            width: 1920,
            height: 1080,
        };
        assert_eq!(compute_offscreen_origin(negative), (12_000, 0));

        let wide = VirtualDesktopBounds {
            left: 100,
            top: 0,
            width: 15_000,
            height: 1080,
        };
        assert_eq!(compute_offscreen_origin(wide), (15_300, 0));

        let negative_wide = VirtualDesktopBounds {
            left: -1920,
            top: 0,
            width: 15_000,
            height: 1080,
        };
        assert_eq!(compute_offscreen_origin(negative_wide), (13_280, 0));
    }

    #[test]
    fn formats_pip_title_without_leaking_raw_hwnd() {
        assert_eq!(format_pip_title("Paint"), "Freefall PiP · Paint");
        assert_eq!(
            format_pip_title("  Untitled - Notepad  "),
            "Freefall PiP · Untitled - Notepad"
        );
        assert_eq!(format_pip_title(""), "Freefall PiP");
        assert_eq!(format_pip_title("   "), "Freefall PiP");
        assert_eq!(format_pip_title("29758520"), "Freefall PiP");
    }

    #[test]
    fn parking_is_default_only_for_pip_mode() {
        assert!(should_park_offscreen("pip", None));
        assert!(should_park_offscreen("pip", Some(true)));
        assert!(!should_park_offscreen("pip", Some(false)));
        assert!(!should_park_offscreen("vdd", None));
        assert!(!should_park_offscreen("rdp-child", None));
        assert_eq!(isolation_for("vdd", false), "vdd");
        assert_eq!(isolation_for("pip", true), "offscreen_pip");
        assert_eq!(isolation_for("pip", false), "visible_pip");
        assert_eq!(isolation_for("rdp-child", false), "rdp_child");
    }

    #[test]
    fn pip_badge_matches_mode_and_parking_isolation() {
        assert_eq!(pip_badge_label("pip", true), "PiP · Offscreen");
        assert_eq!(pip_badge_label("pip", false), "PiP · Visible");
        assert_eq!(pip_badge_label("vdd", false), "PiP · VDD");
        assert_eq!(
            pip_badge_label("rdp-child", false),
            "PiP · RDP Child"
        );
    }

    #[test]
    fn unified_pip_open_response_fields_are_complete() {
        let value = workspace_response(
            "pip_open",
            "pip",
            Some(42),
            "Freefall PiP · Paint",
            true,
            Some(1),
            Some([12_000, 0, 320, 200]),
        );
        assert_eq!(value["ok"], json!(true));
        assert_eq!(value["op"], json!("pip_open"));
        assert_eq!(value["mode"], json!("pip"));
        assert_eq!(value["isolation"], json!("offscreen_pip"));
        assert_eq!(value["source_hwnd"], json!(42));
        assert_eq!(value["title"], json!("Freefall PiP · Paint"));
        assert_eq!(value["parked_offscreen"], json!(true));
        assert_eq!(value["display_id"], json!(1));
        assert_eq!(value["rect"], json!([12_000, 0, 320, 200]));
        for key in [
            "pip_open",
            "pip_hwnd",
            "source_size",
        ] {
            assert!(value.get(key).is_some(), "pip_open missing unified field {key}");
        }
    }

    #[test]
    fn launch_matching_uses_pid_or_newly_appeared_window() {
        let existing = WindowSummary {
            id: 1,
            pid: 10,
            exe: "notepad.exe".to_string(),
            title: "Old - Notepad".to_string(),
            rect: [0, 0, 640, 480],
        };
        let paint = WindowSummary {
            id: 2,
            pid: 20,
            exe: "PaintApp.exe".to_string(),
            title: "Paint".to_string(),
            rect: [0, 0, 800, 600],
        };
        let before_ids: HashSet<u64> = [existing.id].into_iter().collect();
        let windows = vec![existing.clone(), paint.clone()];

        assert_eq!(
            find_launched_window(&windows, 0, "mspaint.exe", &before_ids).map(|w| w.id),
            Some(2)
        );
        assert_eq!(
            find_launched_window(&windows, 10, "unrelated.exe", &before_ids).map(|w| w.id),
            Some(1)
        );
        assert!(find_launched_window(&windows, 0, "calc.exe", &before_ids).is_none());
        assert!(launch_window_matches(&paint, "C:\\Windows\\System32\\mspaint.exe"));
        assert!(launch_window_matches(&existing, "notepad.exe"));
    }

    #[test]
    fn unpark_op_returns_unified_fields() {
        let value = handle_workspace_op_ex(
            "unpark",
            Some("pip"),
            None,
            None,
            &[],
            None,
            None,
            None,
            Some(true),
        )
        .unwrap();
        assert_eq!(value["ok"], json!(true));
        assert_eq!(value["op"], json!("unpark"));
        assert_eq!(value["mode"], json!("pip"));
        assert_eq!(value["isolation"], json!("visible_pip"));
        assert_eq!(value["parked_offscreen"], json!(false));
        assert_eq!(value["unparked"], json!(0));
        for key in [
            "pip_open",
            "pip_hwnd",
            "source_hwnd",
            "source_size",
            "title",
            "display_id",
            "rect",
        ] {
            assert!(value.get(key).is_some(), "unpark missing unified field {key}");
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn stub_pip_open_returns_unified_fields() {
        let opened = handle_workspace_op_ex(
            "pip_open",
            Some("pip"),
            Some("1234"),
            None,
            &[],
            None,
            Some(320),
            Some(180),
            Some(false),
        )
        .unwrap();
        assert_eq!(opened["ok"], json!(true));
        assert_eq!(opened["op"], json!("pip_open"));
        assert_eq!(opened["mode"], json!("pip"));
        assert_eq!(opened["isolation"], json!("visible_pip"));
        assert_eq!(opened["pip_open"], json!(true));
        assert_eq!(opened["source_hwnd"], json!(1234));
        assert_eq!(opened["parked_offscreen"], json!(false));
        for key in [
            "pip_hwnd",
            "source_size",
            "title",
            "display_id",
            "rect",
        ] {
            assert!(opened.get(key).is_some(), "pip_open missing unified field {key}");
        }
        let closed = handle_workspace_op_ex(
            "close",
            Some("pip"),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(closed["ok"], json!(true));
        assert_eq!(closed["pip_open"], json!(false));
        assert_eq!(closed["parked_offscreen"], json!(false));
    }

    #[cfg(not(windows))]
    #[test]
    fn stub_rdp_child_pip_open_reports_rdp_isolation_and_closes() {
        let opened = handle_workspace_op_ex(
            "pip_open",
            Some("rdp-child"),
            Some("1234"),
            None,
            &[],
            None,
            Some(960),
            Some(600),
            Some(false),
        )
        .unwrap();
        assert_eq!(opened["ok"], json!(true));
        assert_eq!(opened["mode"], json!("rdp-child"));
        assert_eq!(opened["isolation"], json!("rdp_child"));
        assert_eq!(opened["pip_open"], json!(true));
        assert!(opened["pip_hwnd"].is_number());
        assert_eq!(opened["rdp_child_open"], json!(true));
        for key in [
            "pip_hwnd",
            "source_hwnd",
            "source_size",
            "title",
            "display_id",
            "rect",
        ] {
            assert!(opened.get(key).is_some(), "pip_open missing unified field {key}");
        }
        let closed = handle_workspace_op_ex(
            "close",
            Some("rdp-child"),
            None,
            None,
            &[],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(closed["ok"], json!(true));
        assert_eq!(closed["pip_open"], json!(false));
        assert_eq!(closed["rdp_child_closed"], json!(true));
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
