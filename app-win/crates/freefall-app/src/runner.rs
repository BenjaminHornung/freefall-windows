use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use bytes::Bytes;
use freefall_core::activity::ActivityGate;
use freefall_core::client::{unix_ts_now, InboundEvent, SessionClient, SessionHandle};
use freefall_core::commands::{
    parse_command_line, ExpectTarget, MouseButton, ParsedCommand, SemanticTarget,
};
use freefall_core::frame_gate::{local_region_mad_bgra, FrameGate};
use freefall_core::mapping::DisplayMapping;
use freefall_core::media::HEADER_LEN;
use freefall_core::ocr_index::{scale_ocr_lines_to_space, scale_ocr_rect_to_space};
use freefall_core::protocol::{
    encode_base64, AxActResultData, AxElement, AxResultData, BrainEvent, CaptureCropResultData,
    ClipboardResultData, CommandResultItem, DisplayInfo, MediaFrameMetaData, OcrResultData,
    RemoteCommand, SessionCreateData, VoiceModeData, VoicePttEventData, WindowOpResultData,
    WorkspaceResultData,
};
use freefall_core::safety::{HeldTracker, InputInterrupt, PendingConfirm};
use freefall_core::traits::{
    AxActOutcome, AxProvider, AxSnapshot, CaptureTick, Capturer,
    CredentialStore, InputActuator, KeepAwakeGuard, KeepAwakeProvider, PixelFormat, RawFrame,
    WindowSummary,
};
use crate::platform::capture::{
    downscale_4ch_max_edge, encode_jpeg_append, scale_rect_outward, LastNativeFrame,
};
#[cfg(windows)]
use crate::platform::capture::capture_gdi_region_raw;
use crate::platform::dpi::ensure_per_monitor_dpi_aware;
use crate::platform::hooks::start_interrupt_hooks_with_activity;
use crate::platform::input_bg::{
    find_element_fuzzy, WindowEventWatcher, AX_QUERY_MAX_AGE_MS, FUZZY_THRESHOLD_DEFAULT,
};
use crate::platform::input_drive::{
    read_clipboard_text, write_clipboard_text, SessionHeldInputGuard,
};
use crate::platform::ocr::OcrWorker;
use crate::platform::session::is_session_locked;
use crate::platform::thread_priority::boost_capture_thread;
use crate::platform::win_events::{effective_windows_ttl, WinEventMonitor, WinEventNotice};
use crate::platform::window_find::{
    display_for_window_rect, display_physical_rect, focus_window_preferring_display,
    hwnd_matches_target, invalidate_visible_windows_cache, is_hwnd_foreground,
    is_hwnd_or_owned_modal_foreground, is_window_maximized, launch_app, launch_app_with_options,
    list_visible_windows, list_visible_windows_cached, match_target_window_preferring_display,
    maximize_window_preferring_display, normalize_window_onto_work_area,
    restore_window_preferring_display, wait_and_settle_launched_window_with_options, ShownWindow,
    VISIBLE_WINDOWS_TTL_MS,
};
use crate::platform::{
    PlatformBackgroundActuator as WinBackgroundActuator, PlatformCapturer as WinCapturer,
    PlatformCredentialStore as WinCredentialStore, PlatformDriveActuator as WinDriveActuator,
    PlatformKeepAwake as WinKeepAwake,
};
use serde_json::json;
use tokio::sync::{mpsc, Notify, Semaphore};

pub const KNOWN_CREDENTIAL_KEYS: &[&str] = &[
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "FREEFALL_DEXTER_KEY",
];

trait SessionHandleUiEvent {
    /// Best-effort non-blocking push of a real-time WinEvent notice onto the
    /// Brain UI event stream. Returns `Ok(false)` when the outbound queue is
    /// full so a popup storm or stalled websocket can never block Escape and
    /// interrupt handling.
    fn try_send_ui_event(&self, notice: &WinEventNotice) -> Result<bool>;
}

impl SessionHandleUiEvent for SessionHandle {
    fn try_send_ui_event(&self, notice: &WinEventNotice) -> Result<bool> {
        self.try_send_event(
            "window.event",
            json!({
                "kind": notice.kind,
                "title": notice.title,
                "exe": notice.exe,
            }),
        )
    }
}

/// Structural window/dialog/menu transitions that make a cached UIA snapshot
/// stale immediately, instead of waiting for its TTL to expire.
fn should_invalidate_uia_cache(kind: &str) -> bool {
    matches!(
        kind,
        "window_focus"
            | "dialog_opened"
            | "dialog_closed"
            | "dialog_end"
            | "menu_opened"
            | "menu_closed"
            | "window_create"
            | "window_destroy"
            | "window_show"
            | "window_hide"
    )
}

fn invalidate_uia_cache(bg_act: &SharedBgActuator) {
    bg_act.invalidate_cache();
}

const GHOST_CURSOR_TTL_MS: u64 = 2600;
const AX_INK_TTL_MS: u64 = 1200;
const SETTLE_QUIET_MS: u64 = 120;
const SETTLE_NO_CHANGE_EARLY_MS: u64 = 150;
const SETTLE_MAX_MS: u64 = 1200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleOutcome {
    Waiting,
    Unchanged,
    Settled,
    TimedOut { changed: bool },
}

/// Pure wait_settle state machine. Tracks capture frame sequence changes without any OS deps.
#[derive(Debug, Clone)]
pub struct SettleTracker {
    quiet_ms: u64,
    no_change_early_ms: u64,
    max_ms: u64,
    saw_change: bool,
    last_change_ms: Option<u64>,
}

impl Default for SettleTracker {
    fn default() -> Self {
        Self {
            quiet_ms: SETTLE_QUIET_MS,
            no_change_early_ms: SETTLE_NO_CHANGE_EARLY_MS,
            max_ms: SETTLE_MAX_MS,
            saw_change: false,
            last_change_ms: None,
        }
    }
}

impl SettleTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_timings(quiet_ms: u64, no_change_early_ms: u64, max_ms: u64) -> Self {
        Self {
            quiet_ms,
            no_change_early_ms,
            max_ms,
            ..Self::default()
        }
    }

    pub fn saw_change(&self) -> bool {
        self.saw_change
    }

    pub fn last_change_ms(&self) -> Option<u64> {
        self.last_change_ms
    }

    pub fn update(&mut self, elapsed_ms: u64, frame_seq_changed: bool) -> SettleOutcome {
        if frame_seq_changed {
            self.saw_change = true;
            self.last_change_ms = Some(elapsed_ms);
        }
        if !self.saw_change && elapsed_ms >= self.no_change_early_ms {
            return SettleOutcome::Unchanged;
        }
        if self.saw_change {
            if let Some(last_change_ms) = self.last_change_ms {
                if elapsed_ms.saturating_sub(last_change_ms) >= self.quiet_ms {
                    return SettleOutcome::Settled;
                }
            }
        }
        if elapsed_ms >= self.max_ms {
            return SettleOutcome::TimedOut {
                changed: self.saw_change,
            };
        }
        SettleOutcome::Waiting
    }
}

#[derive(Debug, Clone)]
pub struct SessionRunConfig {
    pub url: String,
    pub mode: String,
    pub drive_consent: bool,
    pub approval_mode: Option<String>,
    pub target_app: Option<String>,
    pub keep_awake: bool,
    pub fps: f64,
    pub max_edge: Option<u32>,
    pub initial_text: Option<String>,
    pub activity: Arc<ActivityGate>,
}

/// Post-OK grace settle duration (ms) during which `user-input` KillSwitch
/// events are suppressed so clicking OK never immediately pauses Drive mode.
pub const DRIVE_PROMPT_GRACE_MS: u64 = 350;

pub type DrivePromptFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// Optional headless Drive UX controls. `Default` leaves all headless prompts
/// disabled so `freefall-win.exe`, `dry-run` and `background` sessions stay
/// completely unaffected.
#[derive(Clone)]
pub struct SessionDriveOptions {
    pub prompt_before_drive: bool,
    pub drive_prompt_fn: Option<DrivePromptFn>,
    pub grace_ms: u64,
}

impl Default for SessionDriveOptions {
    fn default() -> Self {
        Self {
            prompt_before_drive: false,
            drive_prompt_fn: None,
            grace_ms: DRIVE_PROMPT_GRACE_MS,
        }
    }
}

impl std::fmt::Debug for SessionDriveOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionDriveOptions")
            .field("prompt_before_drive", &self.prompt_before_drive)
            .field("has_drive_prompt_fn", &self.drive_prompt_fn.is_some())
            .field("grace_ms", &self.grace_ms)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrivePromptDecision {
    /// No dialog was needed (disabled or already approved in this active run).
    Proceed,
    /// User clicked OK on the pre-drive confirmation dialog.
    Approved,
    /// User clicked Cancel (or closed the dialog); do not inject any input.
    Cancelled,
}

/// Pure state machine gating live Drive action batches behind a once-per-run
/// confirmation dialog that resets whenever the session pauses or is interrupted.
#[derive(Debug, Clone, Default)]
pub struct DrivePromptGate {
    enabled: bool,
    approved: bool,
}

impl DrivePromptGate {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            approved: false,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn needs_prompt(&self) -> bool {
        self.enabled && !self.approved
    }

    /// Resets approval after a `Paused` interruption or user cancellation so
    /// resuming live Drive input prompts again.
    pub fn reset_on_pause(&mut self) {
        self.approved = false;
    }

    pub fn evaluate<F>(&mut self, prompt_fn: F) -> DrivePromptDecision
    where
        F: FnOnce() -> bool,
    {
        if !self.enabled || self.approved {
            return DrivePromptDecision::Proceed;
        }
        if prompt_fn() {
            self.approved = true;
            DrivePromptDecision::Approved
        } else {
            self.approved = false;
            DrivePromptDecision::Cancelled
        }
    }

    pub async fn evaluate_async<F, Fut>(&mut self, prompt_fn: F) -> DrivePromptDecision
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        if !self.enabled || self.approved {
            return DrivePromptDecision::Proceed;
        }
        if prompt_fn().await {
            self.approved = true;
            DrivePromptDecision::Approved
        } else {
            self.approved = false;
            DrivePromptDecision::Cancelled
        }
    }
}

/// Determines whether the Canopy-Orange headless Drive screen border should be
/// visible for a given session status label.
pub fn is_headless_drive_border_active(label: &str) -> bool {
    let normalized = label.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    const INACTIVE: &[&str] = &[
        "listening",
        "paused",
        "idle",
        "stopped",
        "disconnected",
        "offline",
        "waiting",
        "hold",
        "confirm",
        "error",
        "failed",
        "done",
        "landed",
        "thinking",
    ];
    if INACTIVE.iter().any(|needle| normalized.contains(needle)) {
        return false;
    }
    const ACTIVE: &[&str] = &[
        "acting",
        "working",
        "clicking",
        "typing",
        "executing",
        "driving",
        "pointing",
        "running",
    ];
    ACTIVE.iter().any(|needle| normalized.contains(needle))
}

/// Sticky state machine for headless Drive visual indicators (continuous
/// Canopy-Orange screen border + pinned Freefall Drop cursor).
///
/// Once Drive control is approved and active, `drive_active` stays continuously
/// ON across inter-batch `"Listening"` / `"Thinking"` labels until an explicit
/// pause, wait, stop, error, disconnect or interrupt hands control back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriveVisualState {
    prompt_before_drive: bool,
    drive_active: bool,
}

impl DriveVisualState {
    pub fn new(prompt_before_drive: bool) -> Self {
        Self {
            prompt_before_drive,
            drive_active: false,
        }
    }

    pub fn is_drive_active(&self) -> bool {
        self.drive_active
    }

    /// Called once the session connects. When pre-Drive prompting is disabled,
    /// Drive indicators turn ON immediately; otherwise they stay OFF until
    /// Drive is approved.
    pub fn on_connected(&mut self) -> bool {
        if !self.prompt_before_drive {
            self.drive_active = true;
        }
        self.drive_active
    }

    /// Updates active visual state from a session status label.
    pub fn on_label(&mut self, label: &str) -> bool {
        let normalized = label.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return self.drive_active;
        }
        const DEACTIVATE: &[&str] = &[
            "paused",
            "waiting",
            "stopped",
            "error",
            "failed",
            "disconnected",
            "offline",
            "hold",
            "confirm",
        ];
        if DEACTIVATE.iter().any(|needle| normalized.contains(needle)) {
            self.drive_active = false;
            return false;
        }
        if is_headless_drive_border_active(&normalized) {
            self.drive_active = true;
        }
        self.drive_active
    }

    /// Pointer feedback (`GhostCursor` / `GhostClick`) proves live Drive control.
    pub fn on_pointer_activity(&mut self) -> bool {
        self.drive_active = true;
        true
    }

    /// Interrupt logs immediately hand control back to the user.
    pub fn on_log(&mut self, message: &str) -> bool {
        if message.starts_with("Interrupt:") {
            self.drive_active = false;
        }
        self.drive_active
    }

    pub fn on_error(&mut self) -> bool {
        self.drive_active = false;
        false
    }

    pub fn on_disconnected(&mut self) -> bool {
        self.drive_active = false;
        false
    }
}

/// Resolves whether a `window.op` `"launch"` should maximize the launched app window.
///
/// Background launches never maximize. Visible foreground launches default to `true`,
/// while allowing callers to opt out with `Some(false)`.
pub(crate) fn should_maximize_launch(
    visible_launch: bool,
    explicit_maximize: Option<bool>,
) -> bool {
    visible_launch && explicit_maximize.unwrap_or(true)
}

/// Shows the native top-most Windows 11 Dark Fluent confirmation dialog before
/// headless Drive mode takes control of mouse and keyboard. Always invoke via
/// `spawn_blocking`.
pub fn show_pre_drive_confirmation_dialog() -> bool {
    crate::drive_dialog::show_pre_drive_confirmation_dialog()
}

#[derive(Debug, Clone)]
pub enum UiBridgeEvent {
    Connected { session_id: String, provider: String },
    Label(String),
    Say(String),
    InkRect { rect: [i32; 4], ttl_ms: u64 },
    GhostCursor { x: i32, y: i32, ttl_ms: u64 },
    GhostClick { x: i32, y: i32 },
    Metrics(String),
    Confirm(PendingConfirm),
    Log(String),
    Error(String),
    Disconnected,
    WorkspaceStatus(serde_json::Value),
    VoiceState {
        state: String,
        mode: String,
        detail: String,
    },
    VoiceAudioPcm24k(Vec<u8>),
    /// Stop agent speech now and drop all speech audio received so far.
    VoiceFlush,
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendPrompt(String),
    StopTask,
    ConfirmReply { confirm_id: String, approved: bool },
    Disconnect,
    WorkspaceOp {
        op: String,
        mode: Option<String>,
        target: Option<String>,
        offscreen: Option<bool>,
        width: Option<i32>,
        height: Option<i32>,
    },
    VoicePttStart,
    VoicePttStop,
    VoiceSetMode {
        mode: String,
        profile: String,
    },
    VoiceAudioPcm(Vec<u8>),
    SetApprovalMode(String),
}

pub fn find_freefall_brain_executable() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [dir.join("freefall.exe"), dir.join("freefall")] {
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for rel in [
        "brain/.venv/Scripts/freefall.exe",
        "../brain/.venv/Scripts/freefall.exe",
        "../../brain/.venv/Scripts/freefall.exe",
        "brain/.venv/bin/freefall",
        "../brain/.venv/bin/freefall",
        "../../brain/.venv/bin/freefall",
    ] {
        let p = cwd.join(rel);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("freefall")
}

pub fn spawn_brain_process(
    port: u16,
    provider: &str,
    decider: &str,
    pointer: Option<&str>,
    dexter_url: Option<&str>,
    creds: &dyn CredentialStore,
) -> Result<Child> {
    let bin = find_freefall_brain_executable();
    let mut cmd = Command::new(&bin);
    cmd.args([
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--provider",
        provider,
        "--decider",
        decider,
    ]);
    if let Some(p) = pointer {
        if !p.trim().is_empty() {
            cmd.env("FREEFALL_POINTER", p.trim());
        }
    }
    if let Some(u) = dexter_url {
        if !u.trim().is_empty() {
            cmd.env("FREEFALL_DEXTER_URL", u.trim());
        }
    }
    for &key in KNOWN_CREDENTIAL_KEYS {
        if let Ok(Some(val)) = creds.read_secret(key) {
            if !val.trim().is_empty() {
                cmd.env(key, val);
            }
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    cmd.spawn()
        .map_err(|e| anyhow!("failed launching Brain ({}): {e}", bin.display()))
}

pub fn read_all_credential_statuses() -> Vec<(&'static str, bool)> {
    let store = WinCredentialStore::default();
    KNOWN_CREDENTIAL_KEYS
        .iter()
        .map(|&k| {
            let present = store
                .read_secret(k)
                .ok()
                .flatten()
                .is_some_and(|v| !v.trim().is_empty())
                || std::env::var(k).is_ok_and(|v| !v.trim().is_empty());
            (k, present)
        })
        .collect()
}

fn effective_capture_screen_rect(
    screen_rect: Option<[i32; 4]>,
    fallback: &DisplayMapping,
) -> [i32; 4] {
    if let Some(sr) = screen_rect {
        if sr[2] > 0 && sr[3] > 0 {
            return sr;
        }
    }
    let scale = fallback.scale.max(0.1);
    [
        (fallback.origin_x * scale).round() as i32,
        (fallback.origin_y * scale).round() as i32,
        (fallback.width_pt * scale).round().max(1.0) as i32,
        (fallback.height_pt * scale).round().max(1.0) as i32,
    ]
}

/// Builds a `DisplayMapping` whose origin and physical dimensions match the exact
/// screen rect covered by the current captured frame (`[0..shot_w, 0..shot_h]`).
/// When `target_app` window capture is active (`screen_rect = Some(win_rect)`),
/// Drive clicks and Deixis `point` clicks map directly into that window rect
/// instead of the full monitor.
fn mapping_for_captured_frame(
    active_display_id: u32,
    screen_rect: Option<[i32; 4]>,
    fallback: DisplayMapping,
    shot_w: u32,
    shot_h: u32,
) -> DisplayMapping {
    if let Some([sx, sy, sw, sh]) = screen_rect {
        if sw > 0 && sh > 0 {
            return DisplayMapping {
                display_id: active_display_id,
                origin_x: f64::from(sx),
                origin_y: f64::from(sy),
                width_pt: f64::from(sw),
                height_pt: f64::from(sh),
                scale: 1.0,
                shot_w: shot_w.max(1),
                shot_h: shot_h.max(1),
            };
        }
    }
    DisplayMapping {
        shot_w: shot_w.max(1),
        shot_h: shot_h.max(1),
        ..fallback
    }
}

/// Scales physical window-relative UIA element boxes into the current captured
/// frame's pixel space (`shot_w x shot_h`) so UIA, OCR, Set-of-Mark, `click ui:`,
/// and Deixis-0.8B all share one exact coordinate space.
fn scale_ax_elements_to_frame(
    elements: &mut [AxElement],
    win_origin: [i32; 4],
    screen_rect: [i32; 4],
    shot_w: u32,
    shot_h: u32,
) {
    if screen_rect[2] <= 0 || screen_rect[3] <= 0 || shot_w == 0 || shot_h == 0 {
        return;
    }
    let scale_x = f64::from(shot_w) / f64::from(screen_rect[2]);
    let scale_y = f64::from(shot_h) / f64::from(screen_rect[3]);
    let offset_x = win_origin[0] - screen_rect[0];
    let offset_y = win_origin[1] - screen_rect[1];
    for el in elements.iter_mut() {
        let fx = (f64::from(offset_x + el.x) * scale_x).round() as i32;
        let fy = (f64::from(offset_y + el.y) * scale_y).round() as i32;
        let fw = if el.w > 0 {
            (f64::from(el.w) * scale_x).round().max(1.0) as i32
        } else {
            0
        };
        let fh = if el.h > 0 {
            (f64::from(el.h) * scale_y).round().max(1.0) as i32
        } else {
            0
        };
        el.x = fx;
        el.y = fy;
        el.w = fw;
        el.h = fh;
    }
}

/// Existing visible user windows must never be moved or resized by `focus`.
/// Only a window Freefall itself parked off-screen is corrected after unpark.
fn should_normalize_on_focus(was_parked: bool) -> bool {
    was_parked
}

/// Returns the display id that active capture/OCR/UIA should switch to for a
/// focused or launched window rect, or `None` when it is already on the active
/// display.
fn auto_follow_display_id(
    rect: [i32; 4],
    displays: &[DisplayInfo],
    active_display_id: u32,
) -> Option<u32> {
    display_for_window_rect(rect, displays)
        .map(|display| display.id)
        .filter(|id| *id != active_display_id)
}

/// Switches active capture/OCR/UIA to the display containing `rect` when it
/// differs from the active display. Invalidates the UIA cache and triggers an
/// immediate capture so DXGI, OCR and UIA follow the focused/launched window.
fn follow_active_display_for_window(
    rect: [i32; 4],
    fallback_displays: &[DisplayInfo],
    active_display: &mut DisplayInfo,
    shared_cap: &SharedCapture,
    bg_act: &SharedBgActuator,
) -> (u32, bool) {
    let current_displays = crate::platform::displays::cached_displays()
        .unwrap_or_else(|_| fallback_displays.to_vec());
    let Some(target_id) = auto_follow_display_id(rect, &current_displays, active_display.id) else {
        return (active_display.id, false);
    };
    let Some(target) = current_displays
        .iter()
        .find(|display| display.id == target_id)
        .cloned()
    else {
        return (active_display.id, false);
    };
    *active_display = target;
    shared_cap.set_display_id(target_id);
    bg_act.invalidate_cache();
    shared_cap.trigger_now();
    (active_display.id, true)
}

/// Pure planning step for `window.op="set_target"`: find the visible window
/// matching `target` (never moving or resizing it), preferring one launched in
/// this session over older twins, and decide whether its monitor differs from
/// the active display. The caller executes the actual switch with
/// [`follow_active_display_for_window`].
fn plan_set_target_auto_follow<'a>(
    target: &str,
    windows: &'a [WindowSummary],
    launched_hwnds: &[LaunchedWindow],
    displays: &[DisplayInfo],
    active_display: &DisplayInfo,
) -> Option<(&'a WindowSummary, u32, bool)> {
    let matched = match_target_window_preferring_display(
        windows,
        target,
        Some(display_physical_rect(active_display)),
        preferred_launched_hwnd(target, windows, launched_hwnds),
    )?;
    match auto_follow_display_id(matched.rect, displays, active_display.id) {
        Some(id) => Some((matched, id, true)),
        None => Some((matched, active_display.id, false)),
    }
}

/// Reply of `window.op` `focus`, `maximize` and `restore`. `focused` is also true
/// while a modal dialog of `window` holds the foreground, because activating a
/// window that its dialog disabled activates that dialog.
fn focused_window_json(
    window: &WindowSummary,
    display_id: u32,
    display_switched: bool,
) -> serde_json::Value {
    json!({
        "id": window.id,
        "pid": window.pid,
        "exe": window.exe,
        "title": window.title,
        "rect": window.rect,
        "focused": is_hwnd_or_owned_modal_foreground(window.id as usize),
        "display_id": display_id,
        "display_switched": display_switched,
    })
}

/// Newest window launched in this session that is still visible and matches
/// `target`. Launching another app in between must not lose the preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaunchedWindow {
    hwnd: isize,
    pid: u32,
}

/// Rejects a recycled HWND: the live window at `hwnd` must still belong to
/// the PID that was launched.
fn launched_entry_matches_window(windows: &[WindowSummary], launched: LaunchedWindow) -> bool {
    windows
        .iter()
        .any(|w| w.id as isize == launched.hwnd && w.pid == launched.pid)
}

fn prune_launched_hwnds(windows: &[WindowSummary], launched_hwnds: &mut Vec<LaunchedWindow>) {
    launched_hwnds.retain(|launched| launched_entry_matches_window(windows, *launched));
}

fn preferred_launched_hwnd(
    target: &str,
    windows: &[WindowSummary],
    launched_hwnds: &[LaunchedWindow],
) -> Option<isize> {
    launched_hwnds
        .iter()
        .rev()
        .find(|launched| {
            launched_entry_matches_window(windows, **launched)
                && hwnd_matches_target(windows, launched.hwnd, target)
        })
        .map(|launched| launched.hwnd)
}

/// Brings a window Freefall parked off-screen back onto its monitor. A window
/// that was never parked stays exactly where the user put it.
fn unpark_target_window(
    window: &WindowSummary,
    fallback_displays: &[DisplayInfo],
    active_display_id: u32,
) {
    let was_parked = crate::platform::workspace::is_window_parked(window.id as isize);
    if !should_normalize_on_focus(was_parked) {
        return;
    }
    let Ok(restored) = crate::platform::workspace::unpark_window(window.id as isize) else {
        return;
    };
    let restored_rect = restored.unwrap_or(window.rect);
    let current_displays = crate::platform::displays::cached_displays()
        .unwrap_or_else(|_| fallback_displays.to_vec());
    let work_display_id = display_for_window_rect(restored_rect, &current_displays)
        .map(|display| display.id)
        .unwrap_or(active_display_id);
    let work = display_work_area(Some(work_display_id), active_display_id);
    let _ = normalize_window_onto_work_area(window.id as usize, work);
}

/// Native `window.op` that changes the show state of a window. Never sent as
/// `Win+Up` / `Win+Down`, which open Windows 11 Snap Assist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowShowOp {
    Maximize,
    Restore,
}

impl WindowShowOp {
    fn parse(op: &str) -> Option<Self> {
        match op {
            "maximize" => Some(Self::Maximize),
            "restore" => Some(Self::Restore),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowShowPlan {
    Show,
    UnparkThenShow,
    /// Showing the window would pull a background workspace onto the user's
    /// screen, so the op fails instead.
    KeepParked,
}

/// Pure planning step for `window.op="maximize"` / `"restore"`.
fn plan_window_show(mode: &str, is_parked: bool) -> WindowShowPlan {
    if !is_parked {
        WindowShowPlan::Show
    } else if mode == "background" {
        WindowShowPlan::KeepParked
    } else {
        WindowShowPlan::UnparkThenShow
    }
}

fn show_target_window_native(
    show_op: WindowShowOp,
    target: &str,
    mode: &str,
    launched_hwnds: &mut Vec<LaunchedWindow>,
    fallback_displays: &[DisplayInfo],
    active_display: &DisplayInfo,
) -> Result<ShownWindow> {
    let windows = list_visible_windows()?;
    prune_launched_hwnds(&windows, launched_hwnds);
    let preferred_hwnd = preferred_launched_hwnd(target, &windows, launched_hwnds);
    if let Some(matched) = match_target_window_preferring_display(
        &windows,
        target,
        Some(display_physical_rect(active_display)),
        preferred_hwnd,
    ) {
        let is_parked = crate::platform::workspace::is_window_parked(matched.id as isize);
        match plan_window_show(mode, is_parked) {
            WindowShowPlan::Show => {}
            WindowShowPlan::UnparkThenShow => {
                unpark_target_window(matched, fallback_displays, active_display.id)
            }
            WindowShowPlan::KeepParked => {
                return Err(anyhow!(
                    "window {:?} is parked off-screen in background mode; unpark it or switch to Drive first",
                    matched.title
                ));
            }
        }
    }

    let displays = crate::platform::displays::cached_displays()
        .unwrap_or_else(|_| fallback_displays.to_vec());
    match show_op {
        WindowShowOp::Maximize => maximize_window_preferring_display(
            target,
            active_display.id,
            &displays,
            preferred_hwnd,
        ),
        WindowShowOp::Restore => restore_window_preferring_display(
            target,
            active_display.id,
            &displays,
            preferred_hwnd,
        ),
    }
}

/// Focuses `target`, first bringing `unpark` back on screen. The Win32 calls wait
/// for the UI thread of the target, so this must run off the select loop.
fn focus_target_window_native(
    target: &str,
    unpark: Option<&WindowSummary>,
    preferred_hwnd: Option<isize>,
    fallback_displays: &[DisplayInfo],
    active_display: &DisplayInfo,
) -> Result<WindowSummary> {
    if let Some(parked) = unpark {
        unpark_target_window(parked, fallback_displays, active_display.id);
    }
    focus_window_preferring_display(
        target,
        Some(display_physical_rect(active_display)),
        preferred_hwnd,
    )
}

fn display_work_area(display_id: Option<u32>, active_display_id: u32) -> (i32, i32, i32, i32) {
    let target_id = display_id.unwrap_or(active_display_id);
    if let Some(d) = crate::platform::displays::cached_display_details()
        .unwrap_or_default()
        .iter()
        .find(|d| d.id == target_id)
    {
        if d.primary {
            return crate::platform::displays::primary_work_area();
        }
        return (d.left, d.top, d.left + d.width_px, d.top + d.height_px);
    }
    crate::platform::displays::primary_work_area()
}

fn dispatch_workspace_op(
    op: &str,
    mode: Option<&str>,
    target: Option<&str>,
    exe: Option<&str>,
    args: &[String],
    display_id: Option<u32>,
    width: Option<i32>,
    height: Option<i32>,
    offscreen: Option<bool>,
) -> Result<serde_json::Value> {
    crate::platform::workspace::handle_workspace_op_ex(
        op,
        mode,
        target,
        exe,
        args,
        display_id,
        width,
        height,
        offscreen,
    )
}

fn workspace_status_value() -> serde_json::Value {
    serde_json::to_value(crate::platform::workspace::detect_workspace_status()).unwrap_or_default()
}

fn workspace_op_triggers_capture(op: &str) -> bool {
    matches!(
        op.trim().to_ascii_lowercase().as_str(),
        "attach" | "launch" | "pip_open" | "pip_close" | "unpark" | "close"
    )
}

/// Keep PrintWindow single-HWND capture for background/off-screen modes only.
/// In live Drive mode, desktop DXGI capture must stay active so owned modal
/// dialogs, Office Ribbon galleries, dropdowns, tooltips and KeyTips remain
/// visible in screenshots, OCR and local click verification.
fn capture_target_for_mode(mode: &str, target_app: Option<&str>) -> Option<String> {
    if mode == "drive" {
        None
    } else {
        target_app
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    }
}

/// Makes the app that a Drive `launch` or `focus` brought to the front the target
/// of later UIA queries. Returns the new target, or `None` when it stays as it is.
fn retarget_drive_app(
    config: &mut SessionRunConfig,
    exe: &str,
    shared_cap: &SharedCapture,
    bg_act: &SharedBgActuator,
) -> Option<String> {
    let exe = exe.trim();
    if config.mode != "drive" || exe.is_empty() {
        return None;
    }
    config.target_app = Some(exe.to_string());
    shared_cap.set_target_app(capture_target_for_mode(
        &config.mode,
        config.target_app.as_deref(),
    ));
    bg_act.invalidate_cache();
    config.target_app.clone()
}

fn format_workspace_op_summary(op: &str, result: &Result<serde_json::Value>) -> String {
    match result {
        Ok(value) => {
            let mode = value
                .get("mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            let pip_open = value
                .get("pip_open")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let parked = value
                .get("parked_offscreen")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            format!(
                "workspace.op {op} ok (mode={mode}, pip_open={pip_open}, parked_offscreen={parked})"
            )
        }
        Err(err) => format!("workspace.op {op} failed: {err}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScreenPoint {
    x: i32,
    y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct PointerFeedback {
    cursor: Option<ScreenPoint>,
    click: Option<ScreenPoint>,
}

fn physical_point(mapping: &DisplayMapping, x: i32, y: i32) -> ScreenPoint {
    let (px, py) = mapping.to_physical_px(x as f64, y as f64);
    ScreenPoint { x: px, y: py }
}

fn pointer_feedback_for_command(
    parsed: &ParsedCommand,
    mapping: &DisplayMapping,
) -> PointerFeedback {
    match parsed {
        ParsedCommand::Move { x, y } | ParsedCommand::Scroll { x, y, .. } => PointerFeedback {
            cursor: Some(physical_point(mapping, *x, *y)),
            click: None,
        },
        ParsedCommand::Click { x, y, .. } | ParsedCommand::Double { x, y } => {
            let point = physical_point(mapping, *x, *y);
            PointerFeedback {
                cursor: Some(point),
                click: Some(point),
            }
        }
        ParsedCommand::Drag { x1, y1, x2, y2 } => PointerFeedback {
            cursor: Some(physical_point(mapping, *x2, *y2)),
            click: Some(physical_point(mapping, *x1, *y1)),
        },
        ParsedCommand::Stroke { points } => match (points.first(), points.last()) {
            (Some(&(x1, y1)), Some(&(x2, y2))) => PointerFeedback {
                cursor: Some(physical_point(mapping, x2, y2)),
                click: Some(physical_point(mapping, x1, y1)),
            },
            _ => PointerFeedback::default(),
        },
        _ => PointerFeedback::default(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AxTargetBox {
    rect: [i32; 4],
}

impl AxTargetBox {
    fn new(window_origin: [i32; 4], x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            rect: [window_origin[0] + x, window_origin[1] + y, width, height],
        }
    }

    fn center(&self) -> ScreenPoint {
        ScreenPoint {
            x: self.rect[0] + self.rect[2] / 2,
            y: self.rect[1] + self.rect[3] / 2,
        }
    }

    fn ink_rect(&self) -> Option<[i32; 4]> {
        (self.rect[2] > 0 && self.rect[3] > 0).then_some(self.rect)
    }
}

struct CaptureControl {
    display_id: u32,
    target_app: Option<String>,
    working: bool,
    trigger: bool,
    stop: bool,
    /// A settle wait or click verification is sampling for a short-lived change.
    urgent: bool,
}

/// Capture tick period while a settle wait or click verification is running.
/// 4 FPS misses a change that is only visible for a few dozen milliseconds.
const URGENT_CAPTURE_PERIOD_MS: u64 = 25;

/// Only caret-like thin strips (shortest side <= 4 px) are treated as noise
/// when the sampled pixel grid did not flag a change. Any larger small rect is
/// a real visual change worth emitting even when it falls between grid probes.
const OS_DIRTY_RECT_NOISE_MAX_SHORTEST_SIDE: i32 = 4;

fn is_noisy_os_dirty_rect(rect: [i32; 4], frame_w: u32, frame_h: u32) -> bool {
    if frame_w == 0 || frame_h == 0 {
        return true;
    }
    let frame_w = i32::try_from(frame_w).unwrap_or(i32::MAX);
    let frame_h = i32::try_from(frame_h).unwrap_or(i32::MAX);
    let left = rect[0].max(0);
    let top = rect[1].max(0);
    let right = rect[0]
        .saturating_add(rect[2].max(0))
        .clamp(0, frame_w);
    let bottom = rect[1]
        .saturating_add(rect[3].max(0))
        .clamp(0, frame_h);
    let width = right.saturating_sub(left).max(0);
    let height = bottom.saturating_sub(top).max(0);
    width.min(height) <= OS_DIRTY_RECT_NOISE_MAX_SHORTEST_SIDE
}

fn union_os_rects(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    let ax1 = a[0].saturating_add(a[2].max(0));
    let ay1 = a[1].saturating_add(a[3].max(0));
    let bx1 = b[0].saturating_add(b[2].max(0));
    let by1 = b[1].saturating_add(b[3].max(0));
    let x0 = a[0].min(b[0]);
    let y0 = a[1].min(b[1]);
    let x1 = ax1.max(bx1);
    let y1 = ay1.max(by1);
    [
        x0,
        y0,
        x1.saturating_sub(x0).max(1),
        y1.saturating_sub(y0).max(1),
    ]
}

/// Accumulates OS dirty rectangles across throttled ticks. A frame-size change
/// invalidates the old coordinate space; callers clear the pending rect once
/// the union is published.
fn accumulate_pending_os_rect(
    pending: Option<[i32; 4]>,
    incoming: Option<[i32; 4]>,
    frame_changed: bool,
) -> Option<[i32; 4]> {
    let base = if frame_changed { None } else { pending };
    match (base, incoming) {
        (Some(a), Some(b)) => Some(union_os_rects(a, b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Combines the pixel-level `FrameGate` decision with an optional OS dirty
/// rect. The gate is always evaluated so its previous-frame reference stays
/// current even while OS dirty rects are present. Tiny/thin OS dirty rects are
/// suppressed when the grid saw no change so blinking carets or marching ants
/// cannot keep a settle wait alive; any non-caret dirty rect is preserved
/// regardless of urgency because DXGI already consumed that frame.
fn filter_os_changed_rect(
    os_rect: Option<[i32; 4]>,
    gate_result: Option<Option<[i32; 4]>>,
    frame_w: u32,
    frame_h: u32,
) -> Option<Option<[i32; 4]>> {
    if let Some(gate_rect) = gate_result {
        if gate_rect.is_some() {
            // Real sampled pixel change: keep OS dirty rect precision when
            // present, otherwise use the gate's bounding box.
            return Some(os_rect.or(gate_rect));
        }
        // Heartbeat with no sampled change: preserve a non-caret dirty rect
        // but never turn caret noise into a dirty-rect encode.
        return Some(os_rect.filter(|rect| !is_noisy_os_dirty_rect(*rect, frame_w, frame_h)));
    }
    let Some(rect) = os_rect else {
        return None;
    };
    if is_noisy_os_dirty_rect(rect, frame_w, frame_h) {
        return None;
    }
    Some(Some(rect))
}

/// Capture thread tick period: the configured frame period, shortened while a
/// wait is actively sampling for a change.
fn capture_tick_period(urgent: bool, period: Duration) -> Duration {
    if urgent {
        Duration::from_millis(URGENT_CAPTURE_PERIOD_MS).min(period)
    } else {
        period
    }
}

struct CapturedWireFrame {
    framed: Vec<u8>,
    meta: MediaFrameMetaData,
    shot_dims: (u32, u32),
    capture_ms: f64,
}

#[derive(Debug, Clone)]
struct LastFrameForOcr {
    pixels: Arc<[u8]>,
    width: u32,
    height: u32,
    is_bgra: bool,
    /// Screen-space rect the pixels cover. `None` when the capture does not
    /// report one, which makes click-box verification impossible.
    screen_rect: Option<[i32; 4]>,
}

/// Screen-space half-size of the box verified around a click target.
const CLICK_VERIFY_RADIUS_PX: u32 = 40;
/// Mean luminance delta inside the click box that counts as visible action.
const CLICK_VERIFY_MAD_THRESHOLD: f64 = 2.0;
/// Upper bound for waiting on a capture that reflects a click.
const CLICK_VERIFY_WAIT_MS: u64 = 240;

/// Whether the click box itself changed between two captures.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ClickRegionVerdict {
    Changed { mad: f64 },
    Unchanged { mad: f64 },
    Unreadable,
}

/// Frame-local center and radius of the click box, or `None` when the click
/// lands outside the captured pixels or the geometry is unusable.
fn frame_click_box(
    frame: &LastFrameForOcr,
    screen_rect: [i32; 4],
    click: ScreenPoint,
) -> Option<(i32, i32, u32)> {
    if screen_rect[2] <= 0 || screen_rect[3] <= 0 || frame.width == 0 || frame.height == 0 {
        return None;
    }
    let scale_x = f64::from(frame.width) / f64::from(screen_rect[2]);
    let scale_y = f64::from(frame.height) / f64::from(screen_rect[3]);
    let x = (f64::from(click.x - screen_rect[0]) * scale_x).round() as i32;
    let y = (f64::from(click.y - screen_rect[1]) * scale_y).round() as i32;
    if x < 0 || y < 0 || x >= frame.width as i32 || y >= frame.height as i32 {
        return None;
    }
    let radius = (f64::from(CLICK_VERIFY_RADIUS_PX) * scale_x.max(scale_y))
        .round()
        .max(4.0) as u32;
    Some((x, y, radius))
}

/// Compare the click box around `click` (absolute screen px) between two
/// captures. Only pixels near the click are compared, so a blinking clock or a
/// video playing elsewhere on screen can neither fake nor mask the local action
/// a click should produce.
fn verify_click_region_changed(
    prev: &LastFrameForOcr,
    curr: &LastFrameForOcr,
    click: ScreenPoint,
) -> ClickRegionVerdict {
    if !prev.is_bgra || !curr.is_bgra || (prev.width, prev.height) != (curr.width, curr.height) {
        return ClickRegionVerdict::Unreadable;
    }
    let (Some(prev_rect), Some(curr_rect)) = (prev.screen_rect, curr.screen_rect) else {
        return ClickRegionVerdict::Unreadable;
    };
    if prev_rect != curr_rect {
        return ClickRegionVerdict::Unreadable;
    }
    let Some((x, y, radius)) = frame_click_box(prev, prev_rect, click) else {
        return ClickRegionVerdict::Unreadable;
    };
    match local_region_mad_bgra(&prev.pixels, &curr.pixels, prev.width, prev.height, x, y, radius) {
        Some(mad) if mad > CLICK_VERIFY_MAD_THRESHOLD => ClickRegionVerdict::Changed { mad },
        Some(mad) => ClickRegionVerdict::Unchanged { mad },
        None => ClickRegionVerdict::Unreadable,
    }
}

struct SharedCapture {
    ctrl: (Mutex<CaptureControl>, Condvar),
    latest_wire: Mutex<Option<CapturedWireFrame>>,
    latest_event: Mutex<Option<(String, String, String)>>,
    latest_raw_for_ocr: Mutex<Option<LastFrameForOcr>>,
    wire_notify: Notify,
    changed_seq: std::sync::atomic::AtomicU64,
    start_instant: Instant,
    activity: Arc<ActivityGate>,
}

impl SharedCapture {
    fn trigger_now(&self) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.trigger = true;
            cv.notify_all();
        }
    }

    fn set_working(&self, working: bool) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            if guard.working != working {
                guard.working = working;
                cv.notify_all();
            }
        }
    }

    fn set_target_app(&self, target: Option<String>) {
        invalidate_visible_windows_cache();
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.target_app = target;
            guard.trigger = true;
            cv.notify_all();
        }
    }

    fn set_display_id(&self, display_id: u32) {
        invalidate_visible_windows_cache();
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.display_id = display_id;
            guard.trigger = true;
            cv.notify_all();
        }
    }

    fn set_urgent(&self, urgent: bool) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            if guard.urgent != urgent {
                guard.urgent = urgent;
                cv.notify_all();
            }
        }
    }

    fn stop(&self) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.stop = true;
            cv.notify_all();
        }
        self.activity.pulse();
    }

    fn stop_requested(&self) -> bool {
        self.ctrl
            .0
            .lock()
            .map(|guard| guard.stop)
            .unwrap_or(true)
    }
}

/// Samples the screen below the frame period for as long as it lives, so a
/// change that is only visible for a few dozen milliseconds is still captured.
struct UrgentCapture<'a> {
    shared: &'a SharedCapture,
}

impl<'a> UrgentCapture<'a> {
    fn new(shared: &'a SharedCapture) -> Self {
        shared.set_urgent(true);
        Self { shared }
    }
}

impl Drop for UrgentCapture<'_> {
    fn drop(&mut self) {
        self.shared.set_urgent(false);
    }
}

struct SessionActivityGuard {
    activity: Arc<ActivityGate>,
    lock_monitor: tokio::task::JoinHandle<()>,
}

impl Drop for SessionActivityGuard {
    fn drop(&mut self) {
        self.lock_monitor.abort();
        self.activity.end_session();
        self.activity.pulse();
    }
}

struct CaptureThreadManager {
    shared: Arc<SharedCapture>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for CaptureThreadManager {
    fn drop(&mut self) {
        self.shared.stop();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

type SharedBgActuator = Arc<WinBackgroundActuator>;

/// Native-resolution source of `capture.crop`. Written only by the capture
/// thread and always from the same capture as the newest wire frame.
type SharedNativeFrame = Arc<Mutex<Option<LastNativeFrame>>>;

/// Clone of the newest capture, ready for click-box verification. Frames
/// without BGRA pixels or a known screen rect cannot be verified.
fn snapshot_click_frame(shared_cap: &SharedCapture) -> Option<LastFrameForOcr> {
    let slot = shared_cap.latest_raw_for_ocr.lock().ok()?;
    let frame = slot.as_ref()?;
    (frame.is_bgra && frame.screen_rect.is_some()).then(|| frame.clone())
}

/// Pre-click probe for local verification. Dry runs never touch the screen, so
/// they skip the frame clone entirely.
fn snapshot_click_probe(
    shared_cap: &SharedCapture,
    point: ScreenPoint,
    mode: &str,
) -> Option<(ScreenPoint, LastFrameForOcr)> {
    if mode == "dry-run" {
        return None;
    }
    snapshot_click_frame(shared_cap).map(|frame| (point, frame))
}

/// Post-click observability: wait for a capture newer than the click, then log
/// whether the click box itself changed. Runs detached so clicks stay on the
/// fast path, and never gates command results or the wire protocol.
async fn report_click_region_change(
    shared_cap: Arc<SharedCapture>,
    before: LastFrameForOcr,
    click: ScreenPoint,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
) {
    let _urgent = UrgentCapture::new(&shared_cap);
    let deadline = Instant::now() + Duration::from_millis(CLICK_VERIFY_WAIT_MS);
    let last_seq = shared_cap.changed_seq.load(Ordering::Acquire);
    while Instant::now() < deadline && shared_cap.changed_seq.load(Ordering::Acquire) == last_seq {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let Some(after) = snapshot_click_frame(&shared_cap) else {
        return;
    };
    let verdict = match verify_click_region_changed(&before, &after, click) {
        ClickRegionVerdict::Changed { mad } => format!("changed mad={mad:.2}"),
        ClickRegionVerdict::Unchanged { mad } => format!("unchanged mad={mad:.2}"),
        ClickRegionVerdict::Unreadable => return,
    };
    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
        "click_region at ({}, {}) {verdict}",
        click.x, click.y
    )));
}

/// Resolves an optional configured target into the string passed to the UIA
/// actuator. `""` means "use the active foreground window".
fn resolved_ui_target(target_app: Option<&str>) -> String {
    match target_app.map(str::trim) {
        None => String::new(),
        Some(target)
            if target.is_empty()
                || target.eq_ignore_ascii_case("foreground")
                || target.eq_ignore_ascii_case("active") =>
        {
            String::new()
        }
        Some(target) => target.to_string(),
    }
}

async fn run_uia_blocking<T, F>(actuator: &SharedBgActuator, job: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce(&WinBackgroundActuator) -> Result<T> + Send + 'static,
{
    let actuator = Arc::clone(actuator);
    tokio::task::spawn_blocking(move || job(&actuator))
    .await
    .map_err(|err| anyhow!("UIA blocking task failed: {err}"))?
}

/// Spawns a read-only query lane on its own task so UIA/OCR work never stalls
/// the main `select!` loop. The semaphore keeps one query of a lane in flight
/// at a time without blocking the caller, and failures are reported to the UI
/// instead of tearing down the session loop.
fn spawn_read_lane<F>(
    lane: Arc<Semaphore>,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
    label: &'static str,
    job: F,
) -> tokio::task::JoinHandle<()>
where
    F: std::future::Future<Output = Result<()>> + Send + 'static,
{
    tokio::spawn(async move {
        let Ok(_permit) = lane.acquire_owned().await else {
            return;
        };
        if let Err(err) = job.await {
            let _ = ui_tx.send(UiBridgeEvent::Log(format!("{label} failed: {err}")));
        }
    })
}

/// Which interrupt cancels running work: Escape always, human input only while
/// Drive mode is really driving the machine and not suppressed by a post-prompt
/// grace settle window.
fn effective_interrupt_scope(
    intr: &InputInterrupt,
    mode: &str,
    working: bool,
    suppress_user_input: bool,
) -> Option<&'static str> {
    match intr {
        InputInterrupt::Escape => Some(intr.scope()),
        InputInterrupt::UserInput { .. } if suppress_user_input => None,
        InputInterrupt::UserInput { .. } if mode == "drive" && working => Some(intr.scope()),
        InputInterrupt::UserInput { .. } => None,
    }
}

/// Which interrupt cancels running work: Escape always, human input only while
/// Drive mode is really driving the machine.
#[cfg(test)]
fn interrupt_scope(intr: &InputInterrupt, mode: &str, working: bool) -> Option<&'static str> {
    effective_interrupt_scope(intr, mode, working, false)
}

fn command_injects_drive_input(parsed: &ParsedCommand) -> bool {
    !matches!(
        parsed,
        ParsedCommand::Wait { .. }
            | ParsedCommand::WaitChange { .. }
            | ParsedCommand::WaitUi { .. }
            | ParsedCommand::WaitSettle { .. }
            | ParsedCommand::Expect { .. }
            | ParsedCommand::Inspect { .. }
            | ParsedCommand::NonInput { .. }
    )
}

fn batch_requires_drive_input(
    cmds: &[RemoteCommand],
    default_mode: &str,
    drive_consent: bool,
) -> bool {
    if !drive_consent {
        return false;
    }
    cmds.iter().any(|cmd| {
        let mode = cmd.mode.as_deref().unwrap_or(default_mode);
        mode == "drive"
            && parse_command_line(&cmd.line)
                .map(|parsed| command_injects_drive_input(&parsed))
                .unwrap_or(false)
    })
}

/// Returns `true` when a `window.op` takes visible foreground control in Drive
/// mode (`"launch"`, `"focus"`, `"maximize"` or `"restore"`) and must therefore
/// pass through the pre-drive confirmation prompt before it touches any window.
pub fn window_op_requires_drive_prompt(op: &str, mode: &str, background: bool) -> bool {
    if mode != "drive" {
        return false;
    }
    match op {
        // Drive mode promotes every `"launch"` to a visible foreground launch
        // (`is_visible_launch = !background || mode == "drive"`).
        "launch" => !background || mode == "drive",
        "focus" => true,
        _ => WindowShowOp::parse(op).is_some(),
    }
}

fn aborted_batch_results(cmds: &[RemoteCommand], reason: &str) -> Vec<CommandResultItem> {
    cmds.iter()
        .map(|cmd| CommandResultItem {
            cmd_id: cmd.cmd_id.clone(),
            at: unix_ts_now(),
            ok: false,
            error: reason.to_string(),
            elapsed_ms: Some(0.0),
            aborted: Some(true),
        })
        .collect()
}

fn drain_all_interrupts(interrupt_rx: &mut mpsc::UnboundedReceiver<InputInterrupt>) {
    while interrupt_rx.try_recv().is_ok() {}
}

/// Waits until `deadline` while suppressing and discarding any `UserInput`
/// events caused by clicking OK in the pre-drive confirmation dialog. Returns
/// `true` if the user pressed `Escape` during the grace window.
async fn wait_drive_prompt_grace(
    deadline: Instant,
    interrupt_rx: &mut mpsc::UnboundedReceiver<InputInterrupt>,
) -> bool {
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        tokio::select! {
            _ = tokio::time::sleep(remaining) => break,
            maybe_intr = interrupt_rx.recv() => {
                match maybe_intr {
                    Some(InputInterrupt::Escape) => return true,
                    Some(InputInterrupt::UserInput { .. }) => {}
                    None => {
                        tokio::time::sleep(remaining).await;
                        break;
                    }
                }
            }
        }
    }
    while let Ok(intr) = interrupt_rx.try_recv() {
        if matches!(intr, InputInterrupt::Escape) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreDrivePromptOutcome {
    /// Proceed with the Drive action (already approved/disabled, or newly approved & settled).
    Proceed,
    /// Aborted during the post-OK grace window by pressing Escape.
    AbortedByEscape,
    /// Cancelled by the user in the confirmation dialog.
    Cancelled,
}

/// Runs the shared pre-drive confirmation dialog, interrupt drain, and post-OK
/// grace settle sequence before live Drive input or visible Drive window ops.
#[allow(clippy::too_many_arguments)]
async fn ensure_pre_drive_confirmation(
    drive_prompt_gate: &mut DrivePromptGate,
    drive_opts: &SessionDriveOptions,
    interrupt_rx: &mut mpsc::UnboundedReceiver<InputInterrupt>,
    suppress_user_input_until: &mut Option<Instant>,
    held: &mut HeldTracker,
    drive_act: &mut WinDriveActuator,
    handle: &SessionHandle,
    ui_tx: &mpsc::UnboundedSender<UiBridgeEvent>,
    approved_log: &str,
) -> PreDrivePromptOutcome {
    if !drive_prompt_gate.needs_prompt() {
        return PreDrivePromptOutcome::Proceed;
    }
    let _ = ui_tx.send(UiBridgeEvent::Label("Waiting for you".into()));
    let _ = ui_tx.send(UiBridgeEvent::Log(
        "Pre-drive confirmation required before live input...".into(),
    ));
    let prompt_fn = drive_opts.drive_prompt_fn.clone();
    let decision = drive_prompt_gate
        .evaluate_async(|| async move {
            tokio::task::spawn_blocking(move || match prompt_fn {
                Some(f) => f(),
                None => show_pre_drive_confirmation_dialog(),
            })
            .await
            .unwrap_or(false)
        })
        .await;
    drain_all_interrupts(interrupt_rx);
    match decision {
        DrivePromptDecision::Proceed => PreDrivePromptOutcome::Proceed,
        DrivePromptDecision::Approved => {
            let grace_deadline = Instant::now() + Duration::from_millis(drive_opts.grace_ms);
            let aborted_by_esc = wait_drive_prompt_grace(grace_deadline, interrupt_rx).await;
            if aborted_by_esc {
                drive_prompt_gate.reset_on_pause();
                *suppress_user_input_until = None;
                let (keys, btns) = held.drain_all();
                let _ = drive_act.release_all(&keys, &btns);
                let _ = handle.send_client_state(&held.snapshot(), None).await;
                let _ = ui_tx.send(UiBridgeEvent::Label("Paused".into()));
                let _ = ui_tx.send(UiBridgeEvent::Log(
                    "Pre-drive grace period aborted by Escape".into(),
                ));
                return PreDrivePromptOutcome::AbortedByEscape;
            }
            // Keep a short cushion after grace so any hook message
            // already crossing the channel never trips user-input.
            *suppress_user_input_until =
                (drive_opts.grace_ms > 0).then(|| Instant::now() + Duration::from_millis(50));
            let _ = ui_tx.send(UiBridgeEvent::Log(approved_log.into()));
            let _ = ui_tx.send(UiBridgeEvent::Label("Acting".into()));
            PreDrivePromptOutcome::Proceed
        }
        DrivePromptDecision::Cancelled => {
            drive_prompt_gate.reset_on_pause();
            *suppress_user_input_until = None;
            let _ = ui_tx.send(UiBridgeEvent::Label("Paused".into()));
            let _ = ui_tx.send(UiBridgeEvent::Log(
                "Pre-drive confirmation cancelled by user -> Paused".into(),
            ));
            PreDrivePromptOutcome::Cancelled
        }
    }
}

/// Reacts to an interrupt that arrived while slow work was in flight: drop held
/// input and tell the Brain to stop. The envelope sends are spawned because this
/// runs from the synchronous callback that fires while a blocking job is awaited.
/// Returns `true` when an interrupt actually triggered.
#[allow(clippy::too_many_arguments)]
fn respond_to_interrupt(
    intr: InputInterrupt,
    mode: &str,
    working: bool,
    suppress_user_input: bool,
    held: &mut HeldTracker,
    drive: &mut WinDriveActuator,
    ui_tx: &mpsc::UnboundedSender<UiBridgeEvent>,
    handle: &SessionHandle,
) -> bool {
    let Some(scope) = effective_interrupt_scope(&intr, mode, working, suppress_user_input) else {
        return false;
    };
    let (keys, btns) = held.drain_all();
    let _ = drive.release_all(&keys, &btns);
    let held_now = held.snapshot();
    let _ = ui_tx.send(UiBridgeEvent::Log(format!("Interrupt: {scope}")));
    let handle = handle.clone();
    tokio::spawn(async move {
        let _ = handle.send_client_state(&held_now, None).await;
        let _ = handle.send_nack(scope, Vec::new()).await;
    });
    true
}

/// The lanes that stay live while slow work runs: voice audio is forwarded
/// immediately, every other UI command is queued for the main loop.
struct VoiceLane<'a> {
    cmd_rx: &'a mut mpsc::UnboundedReceiver<UiCommand>,
    deferred: &'a mut VecDeque<UiCommand>,
    handle: &'a SessionHandle,
}

/// Yields queued UI commands before blocking on the channel, so commands that
/// arrived while a long job held the loop keep their order.
async fn next_ui_command(
    cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    deferred: &mut VecDeque<UiCommand>,
) -> Option<UiCommand> {
    match deferred.pop_front() {
        Some(cmd) => Some(cmd),
        None => cmd_rx.recv().await,
    }
}

/// Awaits `job` while input interrupts keep flowing. Blocking Win32 work runs on
/// the blocking pool, but the select loop would not look at `interrupt_rx` again
/// until that work returned: Escape, the release-all path and voice audio would
/// silently queue behind a slow workspace op, drag or wait.
async fn keep_responsive<T, F>(
    job: F,
    interrupt_rx: &mut mpsc::UnboundedReceiver<InputInterrupt>,
    mut voice: Option<VoiceLane<'_>>,
    mut on_interrupt: impl FnMut(InputInterrupt),
) -> T
where
    F: std::future::Future<Output = T>,
{
    let mut job = std::pin::pin!(job);
    loop {
        tokio::select! {
            out = &mut job => return out,
            Some(intr) = interrupt_rx.recv() => on_interrupt(intr),
            Some(cmd) = async { voice.as_mut()?.cmd_rx.recv().await }, if voice.is_some() => {
                match cmd {
                    UiCommand::VoiceAudioPcm(pcm) => {
                        if let Some(lane) = voice.as_mut() {
                            if !pcm.is_empty() {
                                let _ = lane.handle.send_pcm16_audio(Bytes::from(pcm)).await;
                            }
                        }
                    }
                    other => {
                        if let Some(lane) = voice.as_mut() {
                            lane.deferred.push_back(other);
                        }
                    }
                }
            }
        }
    }
}

/// Awaits a blocking Win32 job on the blocking pool while interrupts stay live.
async fn run_blocking_responsive<T, F>(
    job: F,
    interrupt_rx: &mut mpsc::UnboundedReceiver<InputInterrupt>,
    voice: Option<VoiceLane<'_>>,
    on_interrupt: impl FnMut(InputInterrupt),
) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    keep_responsive(
        tokio::task::spawn_blocking(job),
        interrupt_rx,
        voice,
        on_interrupt,
    )
    .await
    .map_err(|err| anyhow!("blocking task failed: {err}"))
}

async fn query_ax_cached_async(
    actuator: &SharedBgActuator,
    target_app: String,
    max_age_ms: u64,
    fresh: bool,
) -> Result<(AxSnapshot, u64, u64)> {
    run_uia_blocking(actuator, move |bg| {
        let cached = bg.query_cached(Some(target_app.as_str()), max_age_ms, fresh)?;
        let state_id = cached.state_id.clone();
        let root_hwnd = cached.root_hwnd;
        let mut windows: Vec<[i32; 4]> = Vec::new();
        if let Some(target_rect) = cached.target_rect {
            if target_rect[2] > 0 && target_rect[3] > 0 {
                windows.push(target_rect);
            }
        }
        for w in list_visible_windows_cached(Duration::from_millis(VISIBLE_WINDOWS_TTL_MS))
            .unwrap_or_default()
            .into_iter()
            .filter(|w| !crate::platform::window_find::is_freefall_pip_window(w))
            .filter(|w| !w.title.starts_with("Freefall Overlay"))
            .filter(|w| {
                target_app.trim().is_empty() || {
                    let tl = target_app.trim().to_ascii_lowercase();
                    w.exe.to_ascii_lowercase().contains(&tl)
                        || w.title.to_ascii_lowercase().contains(&tl)
                }
            })
        {
            if windows.first() != Some(&w.rect) {
                windows.push(w.rect);
            }
        }
        let frame = windows.first().map(|r| [r[2], r[3]]);
        Ok((
            AxSnapshot {
                windows,
                frame,
                elements: cached.elements,
                state_id,
                root_hwnd,
            },
            cached.age_ms,
            cached.seq,
        ))
    })
    .await
}

async fn query_ax_async(
    actuator: &SharedBgActuator,
    target_app: String,
) -> Result<AxSnapshot> {
    query_ax_cached_async(actuator, target_app, 250, false)
        .await
        .map(|(snap, _, _)| snap)
}

async fn act_element_async(
    actuator: &SharedBgActuator,
    id: String,
    action: String,
    value: Option<String>,
    state_id: Option<String>,
) -> Result<AxActOutcome> {
    run_uia_blocking(actuator, move |bg| {
        bg.act_element_with_state(&id, &action, value.as_deref(), state_id.as_deref())
    })
    .await
}

async fn execute_background_async(
    actuator: &SharedBgActuator,
    parsed: ParsedCommand,
    target_app: String,
    mapping: DisplayMapping,
) -> Result<()> {
    run_uia_blocking(actuator, move |bg| {
        bg.execute_background(&parsed, &target_app, &mapping)
    })
    .await
}

#[allow(clippy::too_many_arguments)]
async fn respond_ax_query(
    query_id: String,
    fresh: bool,
    max_age_ms: Option<u64>,
    target_app: String,
    bg_act: SharedBgActuator,
    shared_cap: Arc<SharedCapture>,
    active_display: DisplayInfo,
    shot_dims: (u32, u32),
    last_ax_targets: Arc<Mutex<HashMap<String, AxTargetBox>>>,
    handle: SessionHandle,
) -> Result<()> {
    let (snap, age_ms, seq, query_error) =
        match query_ax_cached_async(
            &bg_act,
            target_app,
            max_age_ms.unwrap_or(AX_QUERY_MAX_AGE_MS),
            fresh,
        )
        .await
        {
            Ok((snap, age_ms, seq)) => (snap, age_ms, seq, None),
            Err(err) => (
                AxSnapshot {
                    windows: Vec::new(),
                    frame: None,
                    elements: Vec::new(),
                    state_id: None,
                    root_hwnd: None,
                },
                0,
                0,
                Some(err.to_string()),
            ),
        };
    let win_origin = snap.windows.first().copied().unwrap_or([0, 0, 0, 0]);
    if let Ok(mut targets) = last_ax_targets.lock() {
        targets.clear();
        for el in &snap.elements {
            if !el.id.is_empty() {
                targets.insert(
                    el.id.clone(),
                    AxTargetBox::new(win_origin, el.x, el.y, el.w, el.h),
                );
            }
        }
    }
    let mut wire_elements = snap.elements;
    if shot_dims.0 > 0 && shot_dims.1 > 0 && !wire_elements.is_empty() {
        let display_fallback = crate::platform::displays::cached_display_mapping(
            active_display.id,
            shot_dims.0,
            shot_dims.1,
        )
        .unwrap_or_else(|| DisplayMapping {
            display_id: active_display.id,
            origin_x: active_display.origin[0],
            origin_y: active_display.origin[1],
            width_pt: active_display.width_pt,
            height_pt: active_display.height_pt,
            scale: active_display.scale,
            shot_w: shot_dims.0.max(1),
            shot_h: shot_dims.1.max(1),
        });
        let captured_rect = shared_cap
            .latest_raw_for_ocr
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().and_then(|f| f.screen_rect));
        let sr = effective_capture_screen_rect(captured_rect, &display_fallback);
        scale_ax_elements_to_frame(
            &mut wire_elements,
            win_origin,
            sr,
            shot_dims.0,
            shot_dims.1,
        );
    }
    let mut payload = serde_json::to_value(AxResultData {
        query_id,
        windows: snap.windows,
        frame: snap.frame,
        elements: wire_elements,
        age_ms: Some(age_ms),
        seq: Some(seq),
        state_id: snap.state_id,
        root_hwnd: snap.root_hwnd,
    })?;
    if let Some(error) = query_error {
        if let Some(object) = payload.as_object_mut() {
            object.insert("error".to_string(), json!(error));
        }
    }
    handle.send_event("ax.result", payload).await
}

async fn respond_ocr_query(
    query_id: String,
    query: Option<String>,
    rect: Option<[i32; 4]>,
    shared_cap: Arc<SharedCapture>,
    ocr_worker: Arc<OcrWorker>,
    destination: (u32, u32),
    handle: SessionHandle,
) -> Result<()> {
    // Snapshot under the lock, then release it: OCR is a blocking WinRT call
    // and must not hold the capture frame lock for its duration.
    let fallback = shared_cap.latest_raw_for_ocr.lock().ok().and_then(|slot| slot.clone());
    let ocr_space = if rect.is_some() {
        fallback
            .as_ref()
            .map(|f| (f.width, f.height))
            .or_else(|| {
                ocr_worker
                    .frame_size()
                    .map(|[w, h]| (w.max(0) as u32, h.max(0) as u32))
            })
    } else {
        ocr_worker
            .frame_size()
            .map(|[w, h]| (w.max(0) as u32, h.max(0) as u32))
            .or_else(|| fallback.as_ref().map(|f| (f.width, f.height)))
    };
    let worker_rect = match (rect, ocr_space) {
        (Some(r), Some((ocr_w, ocr_h))) if destination.0 > 0 && destination.1 > 0 => {
            Some(scale_ocr_rect_to_space(
                r,
                destination.0,
                destination.1,
                ocr_w,
                ocr_h,
            ))
        }
        (r, _) => r,
    };
    let worker = Arc::clone(&ocr_worker);
    let queried = tokio::task::spawn_blocking(move || {
        let fallback_ref = fallback
            .as_ref()
            .map(|f| (&*f.pixels, f.width, f.height, f.is_bgra));
        worker.query(query.as_deref(), worker_rect, fallback_ref)
    })
    .await;
    let (mut frame, mut lines, elapsed_ms) = match queried {
        Ok(Ok(result)) => (result.0, result.1, result.2),
        Ok(Err(_)) | Err(_) => (None, Vec::new(), 0.0),
    };
    let source_space = frame
        .map(|[w, h]| (w.max(0) as u32, h.max(0) as u32))
        .or(ocr_space);
    if let Some((src_w, src_h)) = source_space {
        if src_w > 0
            && src_h > 0
            && destination.0 > 0
            && destination.1 > 0
            && (src_w, src_h) != destination
        {
            lines = scale_ocr_lines_to_space(lines, src_w, src_h, destination.0, destination.1);
            frame = Some([destination.0 as i32, destination.1 as i32]);
        }
    }
    let refusal_query_id = query_id.clone();
    let payload = serde_json::to_value(OcrResultData {
        query_id,
        frame,
        lines,
        elapsed_ms,
    })?;
    if !shared_cap.activity.is_active() {
        ocr_worker.clear();
        return handle
            .send_event(
                "ocr.result",
                json!({
                    "query_id": refusal_query_id,
                    "lines": [],
                    "elapsed_ms": 0.0,
                    "error": "session inactive or screen locked; OCR result withheld",
                }),
            )
            .await;
    }
    handle.send_event("ocr.result", payload).await
}

/// Cuts and encodes the native pixels behind `wire_box`. Refuses without a
/// cached capture so the caller can fall back to the wire frame it already has.
fn crop_latest_native_frame(
    latest_native: &SharedNativeFrame,
    id: String,
    wire_box: Option<[i32; 4]>,
    quality: u8,
    max_edge: u32,
) -> CaptureCropResultData {
    // Only the pixel copy runs under the lock; encoding must not stall capture.
    let (crop, native_size) = {
        let slot = latest_native
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(frame) = slot.as_ref() else {
            return CaptureCropResultData::refused(id, "no_native_frame");
        };
        (
            wire_box.and_then(|wire_box| frame.crop(wire_box)),
            [frame.width, frame.height],
        )
    };
    let Some(crop) = crop else {
        return CaptureCropResultData::refused(id, "invalid_box");
    };
    match crop.encode_jpeg(quality, max_edge) {
        Ok((jpeg, width, height)) => CaptureCropResultData {
            id,
            ok: true,
            error: None,
            jpeg_b64: Some(encode_base64(&jpeg)),
            width: Some(width),
            height: Some(height),
            native_box: Some(crop.native_box),
            wire_box,
            native_size: Some(native_size),
        },
        Err(err) => CaptureCropResultData::refused(id, format!("encode_failed: {err}")),
    }
}

async fn respond_capture_crop(
    id: String,
    wire_box: Option<[i32; 4]>,
    quality: u8,
    max_edge: u32,
    latest_native: SharedNativeFrame,
    activity: Arc<ActivityGate>,
    handle: SessionHandle,
) -> Result<()> {
    let refused_id = id.clone();
    let result = tokio::task::spawn_blocking(move || {
        crop_latest_native_frame(&latest_native, id, wire_box, quality, max_edge)
    })
    .await?;
    let result = if activity.is_active() {
        result
    } else {
        CaptureCropResultData::refused(refused_id, "session inactive or screen locked")
    };
    handle
        .send_event("capture.crop.result", serde_json::to_value(result)?)
        .await
}

async fn wait_for_settle(
    shared_cap: &SharedCapture,
    quiet_ms: u64,
    no_change_early_ms: u64,
    max_ms: u64,
) -> SettleOutcome {
    let started = Instant::now();
    let mut tracker = SettleTracker::with_timings(quiet_ms, no_change_early_ms, max_ms);
    let mut last_seq = shared_cap.changed_seq.load(Ordering::Acquire);
    // A change that is only visible for a few dozen milliseconds is invisible at
    // 4 FPS, so sample far below the frame period while the wait runs.
    let _urgent = UrgentCapture::new(shared_cap);
    shared_cap.trigger_now();
    loop {
        let elapsed_ms = started.elapsed().as_millis() as u64;
        let seq = shared_cap.changed_seq.load(Ordering::Acquire);
        let frame_seq_changed = seq != last_seq;
        if frame_seq_changed {
            last_seq = seq;
        }
        let outcome = tracker.update(elapsed_ms, frame_seq_changed);
        if outcome != SettleOutcome::Waiting {
            return outcome;
        }
        let wait_ms = max_ms.saturating_sub(elapsed_ms).clamp(1, 20);
        let _ = tokio::time::timeout(
            Duration::from_millis(wait_ms),
            shared_cap.wire_notify.notified(),
        )
        .await;
    }
}

async fn flush_latest_wire(
    shared_cap: &SharedCapture,
    handle: &SessionHandle,
    ui_tx: &mpsc::UnboundedSender<UiBridgeEvent>,
    last_shot: &mut (u32, u32),
    last_cap_ms: &mut f64,
) {
    if !shared_cap.activity.is_active() {
        *shared_cap.latest_wire.lock().unwrap() = None;
        return;
    }
    let wire_ev = shared_cap.latest_wire.lock().unwrap().take();
    if let Some(wire) = wire_ev {
        *last_shot = wire.shot_dims;
        *last_cap_ms = wire.capture_ms;
        let _ = ui_tx.send(UiBridgeEvent::Metrics(format!("cap {:.1}ms", *last_cap_ms)));
        let _ = handle.send_jpeg_framed(wire.framed, Some(wire.meta)).await;
    }
}

#[cfg(windows)]
fn fast_initial_capture(display: &DisplayInfo) -> Option<RawFrame> {
    let left = (display.origin[0] * display.scale).round() as i32;
    let top = (display.origin[1] * display.scale).round() as i32;
    let width = (display.width_pt * display.scale).round().max(1.0) as u32;
    let height = (display.height_pt * display.scale).round().max(1.0) as u32;
    capture_gdi_region_raw(display.id, display.scale, left, top, width, height).ok()
}

#[cfg(not(windows))]
fn fast_initial_capture(_display: &DisplayInfo) -> Option<RawFrame> {
    None
}

#[allow(clippy::too_many_arguments)]
async fn send_initial_frame(
    handle: &SessionHandle,
    ocr_worker: &OcrWorker,
    ocr_bg_enabled: bool,
    max_edge: Option<u32>,
    quality: u8,
    scale_buf: &mut Vec<u8>,
    last_shot: &mut (u32, u32),
    raw: RawFrame,
) {
    let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = max_edge.and_then(|m|
        downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, scale_buf)
    ) {
        (scale_buf.as_slice(), nw, nh)
    } else {
        (raw.pixels.as_slice(), raw.width, raw.height)
    };
    *last_shot = (send_w, send_h);
    if ocr_bg_enabled {
        // OCR runs on the native capture, not the downscaled wire frame.
        ocr_worker.submit_frame(
            &raw.pixels,
            raw.width,
            raw.height,
            raw.format == PixelFormat::Bgra,
            None,
        );
    }
    let mut framed = Vec::with_capacity(HEADER_LEN + (send_w as usize * send_h as usize) / 4);
    framed.resize(HEADER_LEN, 0);
    if encode_jpeg_append(
        send_pixels,
        send_w,
        send_h,
        raw.format,
        quality,
        &mut framed,
    )
    .is_ok()
    {
        let _ = handle
            .send_jpeg_framed(
                framed,
                Some(MediaFrameMetaData {
                    seq: 0,
                    display: Some(raw.display_id),
                    scale: Some(raw.scale),
                    changed_rect: Some([0, 0, send_w as i32, send_h as i32]),
                    region: raw.region,
                    windows: raw.windows,
                }),
            )
            .await;
    }
}

async fn execute_wait_settle(
    shared_cap: &SharedCapture,
    handle: &SessionHandle,
    ui_tx: &mpsc::UnboundedSender<UiBridgeEvent>,
    last_shot: &mut (u32, u32),
    last_cap_ms: &mut f64,
    quiet_ms: u64,
    max_ms: u64,
) -> Result<()> {
    let outcome = wait_for_settle(shared_cap, quiet_ms, SETTLE_NO_CHANGE_EARLY_MS, max_ms).await;
    flush_latest_wire(shared_cap, handle, ui_tx, last_shot, last_cap_ms).await;
    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
        "wait_settle quiet_ms={quiet_ms} max_ms={max_ms} outcome={outcome:?}"
    )));
    Ok(())
}

fn semantic_ax_label(element: &AxElement) -> String {
    [
        &element.title,
        &element.value,
        &element.description,
        &element.id,
    ]
    .into_iter()
    .map(|field| field.trim())
    .find(|field| !field.is_empty())
    .unwrap_or("")
    .to_string()
}

/// Resolve a semantic AX target relative to the AX snapshot's window-local coordinate space.
/// Returns (center_x, center_y, [x, y, w, h], matched_label). Caller adds window origin for screen px.
///
/// `by_id` keeps the byte-exact `ui#e12` lookup unchanged. Name lookups go
/// through `find_element_fuzzy` first, so a unique Tier 1 exact or Tier 2 fuzzy
/// match resolves with no LLM and no GPU work. An ambiguous label (several
/// distinct slots) is an error instead of a blind click on the first duplicate,
/// which lets the caller fall back to visual grounding.
pub fn resolve_semantic_point_from_ax(
    elements: &[AxElement],
    query: &str,
    by_id: bool,
) -> Result<(i32, i32, [i32; 4], String)> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return Err(anyhow!("ui target not found: {query:?}"));
    }
    let needle = needle.as_str();
    let hit = |element: &AxElement| -> (i32, i32, [i32; 4], String) {
        let rect = [element.x, element.y, element.w, element.h];
        (
            element.x + element.w / 2,
            element.y + element.h / 2,
            rect,
            semantic_ax_label(element),
        )
    };
    if by_id {
        return elements
            .iter()
            .filter(|element| element.w > 0 && element.h > 0)
            .find(|element| element.id.trim().eq_ignore_ascii_case(needle))
            .map(hit)
            .ok_or_else(|| anyhow!("ui target not found: {query:?}"));
    }
    if let Some(found) = find_element_fuzzy(elements, needle, None, FUZZY_THRESHOLD_DEFAULT)
        .filter(|found| found.element.w > 0 && found.element.h > 0)
    {
        if !found.unique {
            return Err(anyhow!(
                "ui target ambiguous: {query:?} matches {} distinct slots ({} at {:.2}); \
                 ground visually or disambiguate instead",
                found.candidate_count,
                found.tier,
                found.score
            ));
        }
        return Ok(hit(&found.element));
    }
    let mut exact_hit: Option<&AxElement> = None;
    let mut substring_hit: Option<&AxElement> = None;
    for element in elements {
        if element.w <= 0 || element.h <= 0 {
            continue;
        }
        let title = element.title.trim().to_ascii_lowercase();
        let value = element.value.trim().to_ascii_lowercase();
        let description = element.description.trim().to_ascii_lowercase();
        if title == needle || value == needle || description == needle {
            exact_hit = Some(element);
            break;
        }
        if substring_hit.is_none()
            && (title.contains(needle) || value.contains(needle) || description.contains(needle))
        {
            substring_hit = Some(element);
        }
    }
    exact_hit
        .or(substring_hit)
        .map(hit)
        .ok_or_else(|| anyhow!("ui target not found: {query:?}"))
}

pub fn check_expect_window(windows: &[WindowSummary], pattern: &str) -> bool {
    let needle = pattern.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    windows.iter().any(|window| {
        window.title.to_ascii_lowercase().contains(&needle)
            || window.exe.to_ascii_lowercase().contains(&needle)
    })
}

pub fn check_expect_ax(elements: &[AxElement], pattern: &str) -> bool {
    let needle = pattern.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    elements.iter().any(|element| {
        element.title.to_ascii_lowercase().contains(&needle)
            || element.value.to_ascii_lowercase().contains(&needle)
            || element.description.to_ascii_lowercase().contains(&needle)
    })
}

fn window_diff_entry(window: &WindowSummary) -> serde_json::Value {
    json!({
        "id": window.id,
        "title": window.title,
        "exe": window.exe,
    })
}

pub fn compute_window_diff(before: &[WindowSummary], after: &[WindowSummary]) -> serde_json::Value {
    let opened: Vec<_> = after
        .iter()
        .filter(|window| !before.iter().any(|old| old.id == window.id))
        .map(window_diff_entry)
        .collect();
    let closed: Vec<_> = before
        .iter()
        .filter(|window| !after.iter().any(|new| new.id == window.id))
        .map(window_diff_entry)
        .collect();
    json!({ "opened": opened, "closed": closed })
}

trait CaptureSource: Send {
    fn capture_raw_tick(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CaptureTick>;
    fn capture_hwnd_raw(&mut self, hwnd: isize) -> Result<RawFrame>;
    /// See [`WinCapturer::read_native_pixels`].
    fn read_native_pixels(&mut self, out: &mut Vec<u8>) -> Result<Option<(u32, u32)>>;
    fn max_edge(&self) -> Option<u32>;
    fn quality(&self) -> u8;
    fn prepare_for_fresh_capture(&mut self) {}
    fn recycle_pixels(&mut self, _buf: Vec<u8>) {}
}

impl CaptureSource for WinCapturer {
    fn capture_raw_tick(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CaptureTick> {
        Capturer::capture_raw_tick(self, display_id, target_app)
    }

    fn capture_hwnd_raw(&mut self, hwnd: isize) -> Result<RawFrame> {
        WinCapturer::capture_hwnd_raw(self, hwnd)
    }

    fn read_native_pixels(&mut self, out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
        WinCapturer::read_native_pixels(self, out)
    }

    fn max_edge(&self) -> Option<u32> {
        WinCapturer::max_edge(self)
    }

    fn quality(&self) -> u8 {
        WinCapturer::quality(self)
    }

    fn prepare_for_fresh_capture(&mut self) {
        WinCapturer::prepare_for_fresh_capture(self);
    }

    fn recycle_pixels(&mut self, buf: Vec<u8>) {
        WinCapturer::recycle_pixels(self, buf);
    }
}

/// Replaces the crop source with the native pixels of `raw`, the capture behind
/// the wire frame of size `wire_size`. The slot stays empty when they cannot be
/// read: wire-sized pixels must never be served as native detail.
fn refresh_native_frame<C: CaptureSource>(
    capturer: &mut C,
    raw: RawFrame,
    wire_size: (u32, u32),
    slot: &mut Option<LastNativeFrame>,
) {
    let mut pixels = slot.take().map(|frame| frame.pixels).unwrap_or_default();
    let (width, height) = match capturer.read_native_pixels(&mut pixels) {
        Ok(Some(native_size)) => {
            capturer.recycle_pixels(raw.pixels);
            native_size
        }
        Ok(None) => {
            if pixels.capacity() > 0 {
                capturer.recycle_pixels(pixels);
            }
            pixels = raw.pixels;
            (raw.width, raw.height)
        }
        Err(_) => {
            capturer.recycle_pixels(raw.pixels);
            if pixels.capacity() > 0 {
                capturer.recycle_pixels(pixels);
            }
            return;
        }
    };
    *slot = Some(LastNativeFrame {
        pixels,
        width,
        height,
        format: raw.format,
        send_w: wire_size.0,
        send_h: wire_size.1,
    });
}

fn spawn_capture_thread<C: CaptureSource + 'static>(
    mut capturer: C,
    shared: Arc<SharedCapture>,
    latest_native: SharedNativeFrame,
    ocr: Arc<OcrWorker>,
    fps: f64,
    ocr_bg_enabled: bool,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("freefall-capture".into())
        .spawn(move || {
            let _boost = boost_capture_thread();
            let fps = fps.clamp(1.0, 30.0);
            let mut gate = FrameGate::new(fps, 1.0);
            let mut watcher = WindowEventWatcher::default();
            let mut scale_buf: Vec<u8> = Vec::new();
            let period = Duration::from_millis((1000.0 / fps).round() as u64);
            let mut first = true;
            let mut fresh_after_resume = false;
            let mut pending_os_rect: Option<[i32; 4]> = None;
            let mut pending_os_frame: Option<(u32, u32)> = None;

            loop {
                if !shared.activity.is_active() {
                    ocr.clear();
                    *shared.latest_wire.lock().unwrap() = None;
                    *shared.latest_raw_for_ocr.lock().unwrap() = None;
                    *latest_native.lock().unwrap() = None;
                    *shared.latest_event.lock().unwrap() = None;
                    while !shared.activity.is_active() {
                        if shared.stop_requested() {
                            return;
                        }
                        let observed = shared.activity.generation();
                        if !shared.activity.is_active() {
                            let _ = shared.activity.wait_for_change_timeout(
                                observed,
                                Duration::from_millis(200),
                            );
                        }
                    }
                    fresh_after_resume = true;
                    first = true;
                }
                if fresh_after_resume {
                    fresh_after_resume = false;
                    ocr.clear();
                    capturer.prepare_for_fresh_capture();
                    gate = FrameGate::new(fps, 1.0);
                    pending_os_rect = None;
                    first = true;
                }
                let (display_id, target_app, working, triggered, urgent) = {
                    let (lock, cv) = &shared.ctrl;
                    let mut guard = lock.lock().unwrap();
                    if !first && !guard.trigger && !guard.stop {
                        let tick = capture_tick_period(guard.urgent, period);
                        let (g, _) = cv.wait_timeout(guard, tick).unwrap();
                        guard = g;
                    }
                    if guard.stop {
                        return;
                    }
                    let trig = guard.trigger;
                    guard.trigger = false;
                    (
                        guard.display_id,
                        guard.target_app.clone(),
                        guard.working,
                        trig,
                        guard.urgent,
                    )
                };
                first = false;
                if !shared.activity.is_active() {
                    continue;
                }

                if let Some(ev) = watcher.poll(target_app.as_deref()) {
                    *shared.latest_event.lock().unwrap() = Some(ev);
                    shared.wire_notify.notify_one();
                }

                let t_cap = Instant::now();
                let offscreen_hwnd = if target_app.is_none() {
                    crate::platform::workspace::active_offscreen_target_hwnd()
                } else {
                    None
                };
                let tick = if let Some(hwnd) = offscreen_hwnd {
                    match capturer.capture_hwnd_raw(hwnd) {
                        Ok(mut raw) => {
                            raw.display_id = display_id;
                            Ok(CaptureTick::Frame(raw))
                        }
                        Err(_) => Ok(CaptureTick::Unchanged),
                    }
                } else {
                    capturer.capture_raw_tick(display_id, target_app.as_deref())
                };
                let mut raw = match tick {
                    Ok(CaptureTick::Unchanged) => continue,
                    Ok(CaptureTick::Frame(raw)) => raw,
                    Err(_) => continue,
                };
                if !shared.activity.is_active() {
                    capturer.recycle_pixels(raw.pixels);
                    continue;
                }

                let ts = shared.start_instant.elapsed().as_secs_f64();
                let frame_dims = (raw.width, raw.height);
                let frame_changed = pending_os_frame != Some(frame_dims);
                pending_os_rect = accumulate_pending_os_rect(
                    pending_os_rect,
                    raw.os_changed_rect,
                    frame_changed,
                );
                pending_os_frame = Some(frame_dims);
                let gate_result = if urgent || triggered || pending_os_rect.is_some() {
                    gate.evaluate_unthrottled(&raw.pixels, raw.width, raw.height, ts)
                } else {
                    gate.evaluate(&raw.pixels, raw.width, raw.height, ts, working)
                };
                if raw.os_changed_rect.is_none() {
                    // GDI frames and the first frame of another monitor carry no OS
                    // rect. The gate's rect is the change then; a caret rect that is
                    // still pending may widen it but never replace it.
                    pending_os_rect = accumulate_pending_os_rect(
                        pending_os_rect,
                        gate_result.flatten(),
                        false,
                    );
                }
                let changed_rect =
                    filter_os_changed_rect(pending_os_rect, gate_result, raw.width, raw.height);

                if let Some(gate_rect) = changed_rect {
                    let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = capturer
                        .max_edge()
                        .and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
                    {
                        (scale_buf.as_slice(), nw, nh)
                    } else {
                        (raw.pixels.as_slice(), raw.width, raw.height)
                    };

                    let scaled_changed = gate_rect
                        .and_then(|rect| scale_rect_outward(rect, (raw.width, raw.height), (send_w, send_h)));

                    let is_bgra = raw.format == PixelFormat::Bgra;
                    if gate_rect.is_some() {
                        if ocr_bg_enabled {
                            // Keep OCR in the native capture space; gate_rect is
                            // already expressed in raw.width x raw.height coords.
                            let frame_seq = shared
                                .changed_seq
                                .load(Ordering::Acquire)
                                .saturating_add(1);
                            ocr.submit_frame_with_seq(
                                &raw.pixels,
                                raw.width,
                                raw.height,
                                is_bgra,
                                gate_rect,
                                frame_seq,
                            );
                        }
                        {
                            let mut slot = shared.latest_raw_for_ocr.lock().unwrap();
                            *slot = Some(LastFrameForOcr {
                                pixels: Arc::from(raw.pixels.as_slice()),
                                width: raw.width,
                                height: raw.height,
                                is_bgra,
                                screen_rect: raw.region,
                            });
                        }
                    }
                    if !shared.activity.is_active() {
                        capturer.recycle_pixels(raw.pixels);
                        continue;
                    }

                    let mut framed = Vec::with_capacity(
                        HEADER_LEN + (send_w as usize * send_h as usize) / 4,
                    );
                    framed.resize(HEADER_LEN, 0);
                    if encode_jpeg_append(
                        send_pixels,
                        send_w,
                        send_h,
                        raw.format,
                        capturer.quality(),
                        &mut framed,
                    )
                    .is_ok()
                    {
                        pending_os_rect = None;
                        let capture_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
                        let wire = CapturedWireFrame {
                            framed,
                            meta: MediaFrameMetaData {
                                seq: 0,
                                display: Some(raw.display_id),
                                scale: Some(raw.scale),
                                changed_rect: scaled_changed,
                                region: raw.region,
                                windows: raw.windows.take(),
                            },
                            shot_dims: (send_w, send_h),
                            capture_ms,
                        };
                        // The wire frame goes out before the native readback, so
                        // crops add no frame latency. Holding the slot meanwhile
                        // makes a crop wait for the matching native pixels.
                        let mut native_slot = latest_native.lock().unwrap();
                        *shared.latest_wire.lock().unwrap() = Some(wire);
                        shared.changed_seq.fetch_add(1, Ordering::Release);
                        shared.wire_notify.notify_one();
                        refresh_native_frame(
                            &mut capturer,
                            raw,
                            (send_w, send_h),
                            &mut native_slot,
                        );
                    } else {
                        capturer.recycle_pixels(raw.pixels);
                    }
                } else {
                    capturer.recycle_pixels(raw.pixels);
                }
            }
        })
        .expect("spawn capture thread")
}

pub async fn run_client_session(
    config: SessionRunConfig,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
    cmd_rx: mpsc::UnboundedReceiver<UiCommand>,
) -> Result<()> {
    run_client_session_with_drive_options(config, SessionDriveOptions::default(), ui_tx, cmd_rx)
        .await
}

pub async fn run_client_session_with_drive_options(
    mut config: SessionRunConfig,
    drive_opts: SessionDriveOptions,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
    mut cmd_rx: mpsc::UnboundedReceiver<UiCommand>,
) -> Result<()> {
    let _ = ensure_per_monitor_dpi_aware();
    let activity = Arc::clone(&config.activity);
    let capturer = WinCapturer::with_max_edge(72, config.max_edge);
    let displays = capturer.displays()?;
    let desktop = capturer.virtual_desktop()?;
    let mut active_display: DisplayInfo = displays
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("no display"))?;

    let ocr_worker = Arc::new(OcrWorker::new());
    let ocr_bg_enabled = std::env::var("FREEFALL_OCR_BG").as_deref() != Ok("0");
    // COM UIA calls run on spawn_blocking workers and never block the Tokio select loop.
    let bg_act: SharedBgActuator = Arc::new(WinBackgroundActuator::with_activity(
        Arc::clone(&activity),
    ));
    bg_act.warm_up();
    let (_hook_handle, mut interrupt_rx) =
        start_interrupt_hooks_with_activity(Some(Arc::clone(&activity)))?;
    let win_event_monitor = WinEventMonitor::start();
    let win_event_bus = win_event_monitor.bus();
    let mut last_win_event_gen = win_event_bus.generation();
    let mut voice_mode = String::from("ptt");
    let shared_cap = Arc::new(SharedCapture {
        ctrl: (
            Mutex::new(CaptureControl {
                display_id: active_display.id,
                target_app: capture_target_for_mode(&config.mode, config.target_app.as_deref()),
                working: false,
                trigger: false,
                stop: false,
                urgent: false,
            }),
            Condvar::new(),
        ),
        latest_wire: Mutex::new(None),
        latest_event: Mutex::new(None),
        latest_raw_for_ocr: Mutex::new(None),
        wire_notify: Notify::new(),
        changed_seq: std::sync::atomic::AtomicU64::new(0),
        start_instant: Instant::now(),
        activity: Arc::clone(&activity),
    });
    let latest_native = SharedNativeFrame::default();
    let cap_thread = spawn_capture_thread(
        capturer,
        Arc::clone(&shared_cap),
        Arc::clone(&latest_native),
        Arc::clone(&ocr_worker),
        config.fps,
        ocr_bg_enabled,
    );
    let _capture_manager = CaptureThreadManager {
        shared: Arc::clone(&shared_cap),
        handle: Some(cap_thread),
    };

    let create = SessionCreateData {
        client: if cfg!(target_os = "linux") {
            "freefall-linux/0.2".into()
        } else {
            "freefall-win/0.2".into()
        },
        displays: displays.clone(),
        modes: vec!["dry-run".into(), "background".into(), "drive".into()],
        mode: config.mode.clone(),
        input_backend: {
            #[cfg(target_os = "linux")]
            {
                crate::platform::wayland::input_backend_name().into()
            }
            #[cfg(not(target_os = "linux"))]
            {
                "windows".into()
            }
        },
        drive_consent: config.drive_consent,
        approval_mode: config.approval_mode.clone(),
        target_app: config.target_app.clone(),
        capabilities: Some(vec![
            "ax.query".into(),
            "ax.act".into(),
            "ocr.query".into(),
            "capture.crop".into(),
            "window.op".into(),
            "clipboard.op".into(),
            "workspace.vdd_pip".into(),
        ]),
    };

    let (handle, mut rx) = SessionClient::connect(&config.url, create).await?;
    activity.set_locked(is_session_locked());
    activity.begin_session();
    let lock_activity = Arc::clone(&activity);
    let lock_monitor = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(150));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            lock_activity.set_locked(is_session_locked());
        }
    });
    let _activity_guard = SessionActivityGuard {
        activity: Arc::clone(&activity),
        lock_monitor,
    };
    let _ = ui_tx.send(UiBridgeEvent::Connected {
        session_id: handle.session_id.clone(),
        provider: handle.provider.clone(),
    });
    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
        "Connected session {} (provider={}, decider={}, mode={})",
        handle.session_id, handle.provider, handle.decider, config.mode
    )));

    let mut drive_act = WinDriveActuator;
    let held_input_guard = SessionHeldInputGuard;
    let keep_awake_provider = WinKeepAwake;
    let mut awake_guard: Option<Box<dyn KeepAwakeGuard>> = None;
    let mut held = HeldTracker::default();
    let working_flag = Arc::new(AtomicBool::new(false));
    let mut last_shot = (
        (active_display.width_pt * active_display.scale).round() as u32,
        (active_display.height_pt * active_display.scale).round() as u32,
    );
    let last_ax_targets: Arc<Mutex<HashMap<String, AxTargetBox>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let ax_read_lane = Arc::new(Semaphore::new(1));
    let ocr_read_lane = Arc::new(Semaphore::new(1));
    let crop_read_lane = Arc::new(Semaphore::new(1));
    let mut scale_buf: Vec<u8> = Vec::new();
    if activity.is_active() && config.target_app.is_none() {
        if let Some(raw) = fast_initial_capture(&active_display) {
            send_initial_frame(
                &handle,
                &ocr_worker,
                ocr_bg_enabled,
                config.max_edge,
                72,
                &mut scale_buf,
                &mut last_shot,
                raw,
            )
            .await;
        }
    }
    let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));

    if let Some(prompt) = config.initial_text.as_deref() {
        if !prompt.trim().is_empty() {
            handle.send_text_task(prompt).await?;
        }
    }

    let mut last_cap_ms = 0.0f64;
    // UI commands seen while long blocking work ran, replayed before the loop
    // blocks on the channel again.
    let mut deferred_cmds: VecDeque<UiCommand> = VecDeque::new();
    let mut drive_prompt_gate = DrivePromptGate::new(
        drive_opts.prompt_before_drive && config.mode == "drive" && config.drive_consent,
    );
    let mut suppress_user_input_until: Option<Instant> = None;
    // Windows this session launched visibly, newest last.
    let mut launched_hwnds: Vec<LaunchedWindow> = Vec::new();

    loop {
        tokio::select! {
            new_gen = win_event_bus.wait_change(last_win_event_gen, Duration::from_secs(3600)) => {
                if new_gen != last_win_event_gen {
                    last_win_event_gen = new_gen;
                    let (notices, structural_dirty) = win_event_bus.drain_pending_with_structural();
                    let mut invalidate_uia = structural_dirty;
                    if shared_cap.activity.is_active() {
                        for notice in notices {
                            let _ = handle.try_send_ui_event(&notice);
                            invalidate_uia |= should_invalidate_uia_cache(&notice.kind);
                        }
                        // Trigger an immediate frame capture on foreground/dialog/menu
                        // transitions instead of waiting for the next capture tick.
                        shared_cap.trigger_now();
                    }
                    if invalidate_uia {
                        invalidate_uia_cache(&bg_act);
                    }
                }
            }
            _ = shared_cap.wire_notify.notified() => {
                if shared_cap.activity.is_active() {
                    let win_ev = shared_cap.latest_event.lock().unwrap().take();
                    if let Some((kind, title, exe)) = win_ev {
                        let _ = handle.try_send_event(
                            "window.event",
                            json!({ "kind": kind, "title": title, "exe": exe }),
                        );
                    }
                    flush_latest_wire(&shared_cap, &handle, &ui_tx, &mut last_shot, &mut last_cap_ms).await;
                }
            }
            Some(intr) = interrupt_rx.recv() => {
                // In background/dry-run mode the agent does not drive the user's
                // physical mouse or keyboard, so normal human input must NOT cancel
                // off-screen/PiP work — only Escape still cancels immediately.
                let suppress_user_input = suppress_user_input_until
                    .is_some_and(|until| Instant::now() < until);
                let scope = effective_interrupt_scope(
                    &intr,
                    &config.mode,
                    working_flag.load(Ordering::Relaxed),
                    suppress_user_input,
                );
                if let Some(scope) = scope {
                    drive_prompt_gate.reset_on_pause();
                    let (keys, btns) = held.drain_all();
                    let _ = drive_act.release_all(&keys, &btns);
                    let _ = handle.send_client_state(&held.snapshot(), None).await;
                    let _ = handle.send_nack(scope, Vec::new()).await;
                    let _ = ui_tx.send(UiBridgeEvent::Log(format!("Interrupt: {scope}")));
                }
            }
            Some(ui_cmd) = next_ui_command(&mut cmd_rx, &mut deferred_cmds) => {
                match ui_cmd {
                    UiCommand::SendPrompt(text) => {
                        handle.send_text_task(&text).await?;
                    }
                    UiCommand::StopTask => {
                        drive_prompt_gate.reset_on_pause();
                        let (keys, btns) = held.drain_all();
                        let _ = drive_act.release_all(&keys, &btns);
                        let _ = handle.send_nack("escape", Vec::new()).await;
                    }
                    UiCommand::ConfirmReply { confirm_id, approved } => {
                        handle.send_confirm_reply(&confirm_id, approved).await?;
                    }
                    UiCommand::WorkspaceOp {
                        op,
                        mode,
                        target,
                        offscreen,
                        width,
                        height,
                    } => {
                        let op_name = op.clone();
                        let res = run_blocking_responsive(
                            move || {
                                dispatch_workspace_op(
                                    &op,
                                    mode.as_deref(),
                                    target.as_deref(),
                                    None,
                                    &[],
                                    None,
                                    width,
                                    height,
                                    offscreen,
                                )
                            },
                            &mut interrupt_rx,
                            Some(VoiceLane {
                                cmd_rx: &mut cmd_rx,
                                deferred: &mut deferred_cmds,
                                handle: &handle,
                            }),
                            |intr| {
                                let suppress_user_input = suppress_user_input_until
                                    .is_some_and(|until| Instant::now() < until);
                                if respond_to_interrupt(
                                    intr,
                                    &config.mode,
                                    working_flag.load(Ordering::Relaxed),
                                    suppress_user_input,
                                    &mut held,
                                    &mut drive_act,
                                    &ui_tx,
                                    &handle,
                                ) {
                                    drive_prompt_gate.reset_on_pause();
                                }
                            },
                        )
                        .await
                        .and_then(|res| res);
                        let _ = ui_tx.send(UiBridgeEvent::Log(format_workspace_op_summary(
                            &op_name,
                            &res,
                        )));
                        if workspace_op_triggers_capture(&op_name) {
                            shared_cap.trigger_now();
                        }
                        let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));
                    }
                    UiCommand::Disconnect => {
                        let _ = handle.close().await;
                        break;
                    }
                    UiCommand::VoicePttStart => {
                        handle
                            .send_event(
                                "voice.ptt",
                                serde_json::to_value(VoicePttEventData {
                                    active: true,
                                    mode: voice_mode.clone(),
                                })?,
                            )
                            .await?;
                        let _ = ui_tx.send(UiBridgeEvent::VoiceState {
                            state: "recording".to_string(),
                            mode: voice_mode.clone(),
                            detail: "Push-to-talk active".to_string(),
                        });
                    }
                    UiCommand::VoicePttStop => {
                        handle
                            .send_event(
                                "voice.ptt",
                                serde_json::to_value(VoicePttEventData {
                                    active: false,
                                    mode: voice_mode.clone(),
                                })?,
                            )
                            .await?;
                        let _ = ui_tx.send(UiBridgeEvent::VoiceState {
                            state: "transcribing".to_string(),
                            mode: voice_mode.clone(),
                            detail: "Push-to-talk released".to_string(),
                        });
                    }
                    UiCommand::VoiceSetMode { mode, profile } => {
                        handle
                            .send_event(
                                "voice.mode",
                                serde_json::to_value(VoiceModeData {
                                    mode: mode.clone(),
                                    profile: profile.clone(),
                                })?,
                            )
                            .await?;
                        voice_mode = mode.clone();
                        let detail = if profile.is_empty() {
                            format!("Voice mode set to {mode}")
                        } else {
                            format!("Voice mode set to {mode} ({profile})")
                        };
                        let _ = ui_tx.send(UiBridgeEvent::VoiceState {
                            state: "idle".to_string(),
                            mode,
                            detail,
                        });
                    }
                    UiCommand::VoiceAudioPcm(pcm) => {
                        if !pcm.is_empty() {
                            handle.send_pcm16_audio(Bytes::from(pcm)).await?;
                        }
                    }
                    UiCommand::SetApprovalMode(approval_mode) => {
                        let _ = handle
                            .send_event(
                                "client.state",
                                json!({
                                    "held": held.snapshot(),
                                    "approval_mode": approval_mode,
                                }),
                            )
                            .await;
                    }
                }
            }
            inbound = rx.recv() => {
                match inbound {
                    Some(InboundEvent::Json(ev, _raw)) => match ev {
                        BrainEvent::SessionCreated { .. } => {
                            let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));
                        }
                        BrainEvent::LabelUpdated { label, .. } => {
                            let is_work = label == "Working" || label == "Thinking";
                            if label.trim().eq_ignore_ascii_case("paused") {
                                drive_prompt_gate.reset_on_pause();
                                // A batch runs on after an interrupt and may have
                                // pressed something again since then.
                                let (keys, btns) = held.drain_all();
                                let _ = drive_act.release_all(&keys, &btns);
                                let _ = handle.send_client_state(&held.snapshot(), None).await;
                            }
                            working_flag.store(is_work, Ordering::Relaxed);
                            shared_cap.set_working(is_work);
                            if config.keep_awake && is_work {
                                if awake_guard.is_none() {
                                    awake_guard = Some(keep_awake_provider.acquire());
                                }
                            } else {
                                awake_guard = None;
                            }
                            let _ = ui_tx.send(UiBridgeEvent::Label(label));
                        }
                        BrainEvent::Commands { cmds, .. } => {
                            if activity.is_active()
                                && drive_prompt_gate.needs_prompt()
                                && batch_requires_drive_input(&cmds, &config.mode, config.drive_consent)
                            {
                                match ensure_pre_drive_confirmation(
                                    &mut drive_prompt_gate,
                                    &drive_opts,
                                    &mut interrupt_rx,
                                    &mut suppress_user_input_until,
                                    &mut held,
                                    &mut drive_act,
                                    &handle,
                                    &ui_tx,
                                    "Pre-drive confirmation approved; starting Drive batch",
                                )
                                .await
                                {
                                    PreDrivePromptOutcome::Proceed => {}
                                    PreDrivePromptOutcome::AbortedByEscape => {
                                        let results = aborted_batch_results(
                                            &cmds,
                                            "interrupted: escape during pre-drive grace",
                                        );
                                        handle.send_command_results(results).await?;
                                        let _ = handle.send_nack("escape", Vec::new()).await;
                                        continue;
                                    }
                                    PreDrivePromptOutcome::Cancelled => {
                                        let results = aborted_batch_results(
                                            &cmds,
                                            "interrupted: user cancelled pre-drive prompt",
                                        );
                                        handle.send_command_results(results).await?;
                                        let _ = handle.send_nack("user-cancel", Vec::new()).await;
                                        continue;
                                    }
                                }
                            }
                            let display_fallback = crate::platform::displays::cached_display_mapping(
                                active_display.id,
                                last_shot.0,
                                last_shot.1,
                            )
                            .unwrap_or_else(|| DisplayMapping {
                                display_id: active_display.id,
                                origin_x: active_display.origin[0],
                                origin_y: active_display.origin[1],
                                width_pt: active_display.width_pt,
                                height_pt: active_display.height_pt,
                                scale: active_display.scale,
                                shot_w: last_shot.0.max(1),
                                shot_h: last_shot.1.max(1),
                            });
                            let captured_rect = shared_cap
                                .latest_raw_for_ocr
                                .lock()
                                .ok()
                                .and_then(|slot| slot.as_ref().and_then(|f| f.screen_rect));
                            let mapping = mapping_for_captured_frame(
                                active_display.id,
                                captured_rect,
                                display_fallback,
                                last_shot.0,
                                last_shot.1,
                            );
                            let mut results = Vec::with_capacity(cmds.len());
                            let mut any_input = false;
                            for cmd in cmds {
                                if !activity.is_active() {
                                    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
                                        "{} skipped: session locked or paused",
                                        cmd.cmd_id
                                    )));
                                    results.push(CommandResultItem {
                                        cmd_id: cmd.cmd_id,
                                        at: unix_ts_now(),
                                        ok: false,
                                        error: "session locked or paused".into(),
                                        elapsed_ms: Some(0.0),
                                        aborted: Some(true),
                                    });
                                    continue;
                                }
                                let mode = cmd.mode.as_deref().unwrap_or(&config.mode);
                                let _ = ui_tx.send(UiBridgeEvent::Log(format!("[{mode}] {}", cmd.line)));
                                let step_started = Instant::now();
                                let mut explicit_wait = false;
                                let mut click_probe: Option<(ScreenPoint, LastFrameForOcr)> = None;
                                let exec_res_and_abort = match parse_command_line(&cmd.line) {
                                    Ok(parsed) => {
                                        explicit_wait = matches!(
                                            &parsed,
                                            ParsedCommand::Wait { .. }
                                                | ParsedCommand::WaitChange { .. }
                                                | ParsedCommand::WaitSettle { .. }
                                                | ParsedCommand::WaitUi { .. }
                                        );
                                        held.observe(&parsed);
                                        let feedback = pointer_feedback_for_command(&parsed, &mapping);
                                        if let Some(point) = feedback.click {
                                            click_probe =
                                                snapshot_click_probe(&shared_cap, point, mode);
                                        }
                                        if let Some(point) = feedback.cursor {
                                            let _ = ui_tx.send(UiBridgeEvent::GhostCursor {
                                                x: point.x,
                                                y: point.y,
                                                ttl_ms: GHOST_CURSOR_TTL_MS,
                                            });
                                        }
                                        if let Some(point) = feedback.click {
                                            let _ = ui_tx.send(UiBridgeEvent::GhostClick {
                                                x: point.x,
                                                y: point.y,
                                            });
                                        }
                                        let mut abort_batch = false;
                                        let exec_res = match &parsed {
                                            ParsedCommand::Wait { ms } => {
                                                // Sleep asynchronously: the actuators used to
                                                // block their thread here, which in Drive mode is
                                                // a runtime worker, so Escape and voice waited.
                                                keep_responsive(
                                                    tokio::time::sleep(Duration::from_millis(
                                                        *ms as u64,
                                                    )),
                                                    &mut interrupt_rx,
                                                    Some(VoiceLane {
                                                        cmd_rx: &mut cmd_rx,
                                                        deferred: &mut deferred_cmds,
                                                        handle: &handle,
                                                    }),
                                                    |intr| {
                                                        let suppress_user_input = suppress_user_input_until
                                                            .is_some_and(|until| Instant::now() < until);
                                                        if respond_to_interrupt(
                                                            intr,
                                                            &config.mode,
                                                            working_flag.load(Ordering::Relaxed),
                                                            suppress_user_input,
                                                            &mut held,
                                                            &mut drive_act,
                                                            &ui_tx,
                                                            &handle,
                                                        ) {
                                                            drive_prompt_gate.reset_on_pause();
                                                        }
                                                    },
                                                )
                                                .await;
                                                Ok(())
                                            }
                                            ParsedCommand::WaitChange { ms } => {
                                                execute_wait_settle(
                                                    &shared_cap,
                                                    &handle,
                                                    &ui_tx,
                                                    &mut last_shot,
                                                    &mut last_cap_ms,
                                                    SETTLE_QUIET_MS,
                                                    *ms as u64,
                                                )
                                                .await
                                            }
                                            ParsedCommand::WaitSettle { quiet_ms, max_ms } => {
                                                execute_wait_settle(
                                                    &shared_cap,
                                                    &handle,
                                                    &ui_tx,
                                                    &mut last_shot,
                                                    &mut last_cap_ms,
                                                    *quiet_ms,
                                                    *max_ms,
                                                )
                                                .await
                                            }
                                            ParsedCommand::WaitUi { text, ms } => {
                                                let deadline =
                                                    Instant::now() + Duration::from_millis(*ms as u64);
                                                let ocr_index = ocr_worker.index();
                                                let q_low = text.to_ascii_lowercase();
                                                let mut matched = false;
                                                let mut ev_gen = win_event_bus.generation();
                                                while Instant::now() < deadline {
                                                    if !ocr_index.lock().unwrap().find(text).is_empty() {
                                                        matched = true;
                                                        break;
                                                    }
                                                    if let Ok(snap) = query_ax_async(
                                                        &bg_act,
                                                        resolved_ui_target(
                                                            config.target_app.as_deref(),
                                                        ),
                                                    )
                                                    .await
                                                    {
                                                        if snap.elements.iter().any(|e| {
                                                            e.title
                                                                .to_ascii_lowercase()
                                                                .contains(&q_low)
                                                                || e.value
                                                                    .to_ascii_lowercase()
                                                                    .contains(&q_low)
                                                        }) {
                                                            matched = true;
                                                            break;
                                                        }
                                                    }
                                                    let remaining = deadline
                                                        .saturating_duration_since(Instant::now());
                                                    if remaining.is_zero() {
                                                        break;
                                                    }
                                                    let step = remaining.min(Duration::from_millis(60));
                                                    tokio::select! {
                                                        next_gen = win_event_bus.wait_change(ev_gen, step) => {
                                                            if next_gen != ev_gen {
                                                                ev_gen = next_gen;
                                                                let (notices, structural_dirty) =
                                                                    win_event_bus.drain_pending_with_structural();
                                                                let mut invalidate_uia = structural_dirty;
                                                                for notice in notices {
                                                                    let _ = handle.try_send_ui_event(&notice);
                                                                    invalidate_uia |= should_invalidate_uia_cache(&notice.kind);
                                                                }
                                                                if invalidate_uia {
                                                                    invalidate_uia_cache(&bg_act);
                                                                }
                                                                shared_cap.trigger_now();
                                                            }
                                                        }
                                                        _ = shared_cap.wire_notify.notified() => {}
                                                    }
                                                }
                                                if matched {
                                                    Ok(())
                                                } else {
                                                    Err(anyhow!(
                                                        "wait_ui timed out waiting for {:?}",
                                                        text
                                                    ))
                                                }
                                            }
                                            ParsedCommand::Expect { target, timeout_ms } => {
                                                let visual = matches!(target, ExpectTarget::Visual(_));
                                                let deadline = Instant::now()
                                                    + Duration::from_millis(*timeout_ms);
                                                let ocr_index = ocr_worker.index();
                                                let mut ev_gen = win_event_bus.generation();
                                                let mut satisfied;
                                                loop {
                                                    satisfied = match target {
                                                        ExpectTarget::Window(pat) => {
                                                            let wins = list_visible_windows_cached(
                                                                effective_windows_ttl(
                                                                    win_event_bus.is_active(),
                                                                ),
                                                            )
                                                            .unwrap_or_default();
                                                            check_expect_window(&wins, pat)
                                                        }
                                                        ExpectTarget::Text(pat) => !ocr_index
                                                            .lock()
                                                            .unwrap()
                                                            .find(pat)
                                                            .is_empty(),
                                                        ExpectTarget::Ui(pat) => query_ax_async(
                                                            &bg_act,
                                                            resolved_ui_target(
                                                                config.target_app.as_deref(),
                                                            ),
                                                        )
                                                        .await
                                                        .map(|snap| {
                                                            check_expect_ax(&snap.elements, pat)
                                                        })
                                                        .unwrap_or(false),
                                                        ExpectTarget::Visual(_) => false,
                                                    };
                                                    if satisfied
                                                        || visual
                                                        || *timeout_ms == 0
                                                        || Instant::now() >= deadline
                                                    {
                                                        break;
                                                    }
                                                    let remaining = deadline
                                                        .saturating_duration_since(Instant::now());
                                                    let step = remaining.min(Duration::from_millis(50));
                                                    tokio::select! {
                                                        next_gen = win_event_bus.wait_change(ev_gen, step) => {
                                                            if next_gen != ev_gen {
                                                                ev_gen = next_gen;
                                                                let (notices, structural_dirty) =
                                                                    win_event_bus.drain_pending_with_structural();
                                                                let mut invalidate_uia = structural_dirty;
                                                                for notice in notices {
                                                                    let _ = handle.try_send_ui_event(&notice);
                                                                    invalidate_uia |= should_invalidate_uia_cache(&notice.kind);
                                                                }
                                                                if invalidate_uia {
                                                                    invalidate_uia_cache(&bg_act);
                                                                }
                                                                shared_cap.trigger_now();
                                                            }
                                                        }
                                                        _ = shared_cap.wire_notify.notified() => {}
                                                    }
                                                }
                                                if satisfied {
                                                    Ok(())
                                                } else {
                                                    abort_batch = true;
                                                    if visual {
                                                        Err(anyhow!(
                                                            "expect visual requires the Brain d1-2B verifier and cannot run in the native runner"
                                                        ))
                                                    } else {
                                                        Err(anyhow!("expect failed: {target:?}"))
                                                    }
                                                }
                                            }
                                            ParsedCommand::ClickSemantic { target }
                                            | ParsedCommand::TypeSemantic { target, .. } => {
                                                let type_text = match &parsed {
                                                    ParsedCommand::TypeSemantic { text, .. } => {
                                                        Some(text.clone())
                                                    }
                                                    _ => None,
                                                };
                                                let resolved: Result<(i32, i32, Option<[i32; 4]>, Option<String>)> =
                                                    match target {
                                                        SemanticTarget::OcrText(pat) => {
                                                            let (frame_size, hits) = {
                                                                let ocr_index = ocr_worker.index();
                                                                let index = ocr_index.lock().unwrap();
                                                                (index.frame_size, index.find(pat))
                                                            };
                                                            if let Some(hit) = hits.first() {
                                                                let rect = if frame_size[0] > 0
                                                                    && frame_size[1] > 0
                                                                    && last_shot.0 > 0
                                                                    && last_shot.1 > 0
                                                                    && (
                                                                        frame_size[0] as u32,
                                                                        frame_size[1] as u32,
                                                                    ) != last_shot
                                                                {
                                                                    scale_ocr_rect_to_space(
                                                                        [hit.x, hit.y, hit.w, hit.h],
                                                                        frame_size[0] as u32,
                                                                        frame_size[1] as u32,
                                                                        last_shot.0,
                                                                        last_shot.1,
                                                                    )
                                                                } else {
                                                                    [hit.x, hit.y, hit.w, hit.h]
                                                                };
                                                                let cx = rect[0] + rect[2] / 2;
                                                                let cy = rect[1] + rect[3] / 2;
                                                                Ok((
                                                                    cx,
                                                                    cy,
                                                                    Some(rect),
                                                                    None,
                                                                ))
                                                            } else {
                                                                Err(anyhow!(
                                                                    "ocr target not found: {pat:?}"
                                                                ))
                                                            }
                                                        }
                                                        SemanticTarget::UiId(id)
                                                        | SemanticTarget::UiName(id) => {
                                                            let by_id = matches!(
                                                                target,
                                                                SemanticTarget::UiId(_)
                                                            );
                                                            let snap = query_ax_async(
                                                                &bg_act,
                                                                resolved_ui_target(
                                                                    config.target_app.as_deref(),
                                                                ),
                                                            )
                                                            .await?;
                                                            match resolve_semantic_point_from_ax(
                                                                &snap.elements,
                                                                id,
                                                                by_id,
                                                            ) {
                                                                Ok((cx, cy, bbox, matched_id)) => {
                                                                    let origin = snap
                                                                        .windows
                                                                        .first()
                                                                        .copied()
                                                                        .unwrap_or([0, 0, 0, 0]);
                                                                    let abs_x = origin[0] + cx;
                                                                    let abs_y = origin[1] + cy;
                                                                    let abs_box = [
                                                                        origin[0] + bbox[0],
                                                                        origin[1] + bbox[1],
                                                                        bbox[2],
                                                                        bbox[3],
                                                                    ];
                                                                    Ok((
                                                                        abs_x,
                                                                        abs_y,
                                                                        Some(abs_box),
                                                                        Some(matched_id),
                                                                    ))
                                                                }
                                                                Err(err) => Err(err),
                                                            }
                                                        }
                                                    };
                                                match resolved {
                                                    Ok((px, py, bbox, matched_id)) => {
                                                        any_input = true;
                                                        click_probe = snapshot_click_probe(
                                                            &shared_cap,
                                                            ScreenPoint { x: px, y: py },
                                                            mode,
                                                        );
                                                        let _ = ui_tx.send(
                                                            UiBridgeEvent::GhostCursor {
                                                                x: px,
                                                                y: py,
                                                                ttl_ms: GHOST_CURSOR_TTL_MS,
                                                            },
                                                        );
                                                        let _ = ui_tx.send(
                                                            UiBridgeEvent::GhostClick {
                                                                x: px,
                                                                y: py,
                                                            },
                                                        );
                                                        if let Some(rect) = bbox {
                                                            let _ = ui_tx.send(
                                                                UiBridgeEvent::InkRect {
                                                                    rect,
                                                                    ttl_ms: AX_INK_TTL_MS,
                                                                },
                                                            );
                                                        }
                                                        let click_cmd = ParsedCommand::Click {
                                                            x: px,
                                                            y: py,
                                                            button: MouseButton::Left,
                                                            count: 1,
                                                        };
                                                        let type_cmd = type_text
                                                            .as_ref()
                                                            .map(|t| ParsedCommand::TypeText {
                                                                text: t.clone(),
                                                            });
                                                        match mode {
                                                            "dry-run" => Ok(()),
                                                            "background" => {
                                                                if let Some(el_id) =
                                                                    matched_id.filter(|s| !s.is_empty())
                                                                {
                                                                    if let Some(t) = type_text {
                                                                        act_element_async(
                                                                            &bg_act,
                                                                            el_id,
                                                                            "set_value".to_string(),
                                                                            Some(t),
                                                                            None,
                                                                        )
                                                                        .await
                                                                        .map(|_| ())
                                                                    } else {
                                                                        act_element_async(
                                                                            &bg_act,
                                                                            el_id,
                                                                            "invoke".to_string(),
                                                                            None,
                                                                            None,
                                                                        )
                                                                        .await
                                                                        .map(|_| ())
                                                                    }
                                                                } else if let Some(target_app) =
                                                                    config.target_app.as_deref()
                                                                {
                                                                    execute_background_async(
                                                                        &bg_act,
                                                                        click_cmd,
                                                                        target_app.to_string(),
                                                                        mapping,
                                                                    )
                                                                    .await?;
                                                                    if let Some(tc) = type_cmd {
                                                                        execute_background_async(
                                                                            &bg_act,
                                                                            tc,
                                                                            target_app.to_string(),
                                                                            mapping,
                                                                        )
                                                                        .await
                                                                    } else {
                                                                        Ok(())
                                                                    }
                                                                } else {
                                                                    Err(anyhow!(
                                                                        "background mode requires target_app"
                                                                    ))
                                                                }
                                                            }
                                                            "drive" => {
                                                                if config.drive_consent {
                                                                    let click = click_cmd.clone();
                                                                    let typed = type_cmd.clone();
                                                                    run_blocking_responsive(
                                                                        move || {
                                                                            let mut drive = WinDriveActuator;
                                                                            drive.execute_drive(
                                                                                &click,
                                                                                &mapping,
                                                                                desktop,
                                                                            )?;
                                                                            match typed {
                                                                                Some(tc) => drive.execute_drive(
                                                                                    &tc,
                                                                                    &mapping,
                                                                                    desktop,
                                                                                ),
                                                                                None => Ok(()),
                                                                            }
                                                                        },
                                                                        &mut interrupt_rx,
                                                                        Some(VoiceLane {
                                                                            cmd_rx: &mut cmd_rx,
                                                                            deferred: &mut deferred_cmds,
                                                                            handle: &handle,
                                                                        }),
                                                                        |intr| {
                                                                            let suppress_user_input = suppress_user_input_until
                                                                                .is_some_and(|until| Instant::now() < until);
                                                                            if respond_to_interrupt(
                                                                                intr,
                                                                                &config.mode,
                                                                                working_flag.load(Ordering::Relaxed),
                                                                                suppress_user_input,
                                                                                &mut held,
                                                                                &mut drive_act,
                                                                                &ui_tx,
                                                                                &handle,
                                                                            ) {
                                                                                drive_prompt_gate.reset_on_pause();
                                                                            }
                                                                        },
                                                                    )
                                                                    .await
                                                                    .and_then(|res| res)
                                                                } else {
                                                                    Err(anyhow!(
                                                                        "drive mode without explicit consent"
                                                                    ))
                                                                }
                                                            }
                                                            other => Err(anyhow!(
                                                                "unknown mode {other:?}"
                                                            )),
                                                        }
                                                    }
                                                    Err(err) => Err(err),
                                                }
                                            }
                                            _ => {
                                                any_input = true;
                                                match mode {
                                                    "dry-run" => Ok(()),
                                                    "background" => {
                                                        if let Some(target) = config.target_app.as_deref() {
                                                            execute_background_async(
                                                                &bg_act,
                                                                parsed.clone(),
                                                                target.to_string(),
                                                                mapping,
                                                            )
                                                            .await
                                                        } else {
                                                            Err(anyhow!(
                                                                "background mode requires target_app"
                                                            ))
                                                        }
                                                    }
                                                    "drive" => {
                                                        if config.drive_consent {
                                                            let job_cmd = parsed.clone();
                                                            run_blocking_responsive(
                                                                move || {
                                                                    let mut drive = WinDriveActuator;
                                                                    drive.execute_drive(&job_cmd, &mapping, desktop)
                                                                },
                                                                &mut interrupt_rx,
                                                                Some(VoiceLane {
                                                                    cmd_rx: &mut cmd_rx,
                                                                    deferred: &mut deferred_cmds,
                                                                    handle: &handle,
                                                                }),
                                                                |intr| {
                                                                    let suppress_user_input = suppress_user_input_until
                                                                        .is_some_and(|until| Instant::now() < until);
                                                                    if respond_to_interrupt(
                                                                        intr,
                                                                        &config.mode,
                                                                        working_flag.load(Ordering::Relaxed),
                                                                        suppress_user_input,
                                                                        &mut held,
                                                                        &mut drive_act,
                                                                        &ui_tx,
                                                                        &handle,
                                                                    ) {
                                                                        drive_prompt_gate.reset_on_pause();
                                                                    }
                                                                },
                                                            )
                                                            .await
                                                            .and_then(|res| res)
                                                        } else {
                                                            Err(anyhow!(
                                                                "drive mode without explicit consent"
                                                            ))
                                                        }
                                                    }
                                                    other => Err(anyhow!("unknown mode {other:?}")),
                                                }
                                            }
                                        };
                                        (exec_res, abort_batch)
                                    }
                                    Err(e) => (Err(anyhow!("{e}")), false),
                                };
                                let (exec_res, abort_batch) = exec_res_and_abort;
                                let probe = click_probe.filter(|_| exec_res.is_ok());
                                if let Some((click, before)) = probe {
                                    tokio::spawn(report_click_region_change(
                                        Arc::clone(&shared_cap),
                                        before,
                                        click,
                                        ui_tx.clone(),
                                    ));
                                }
                                let total_ms = step_started.elapsed().as_secs_f64() * 1000.0;
                                let (exec_ms, wait_ms) = if explicit_wait {
                                    (0.0, total_ms)
                                } else {
                                    (total_ms, 0.0)
                                };
                                let (ok, error) = match exec_res {
                                    Ok(()) => (true, String::new()),
                                    Err(err) => (false, err.to_string()),
                                };
                                let _ = ui_tx.send(UiBridgeEvent::Log(format!(
                                    "step {} [{mode}] {} exec_ms={exec_ms:.1} wait_ms={wait_ms:.1}",
                                    cmd.cmd_id,
                                    if ok { "ok" } else { "error" },
                                )));
                                let _ = ui_tx.send(UiBridgeEvent::Metrics(format!(
                                    "exec_ms={exec_ms:.1} | wait_ms={wait_ms:.1}"
                                )));
                                results.push(CommandResultItem {
                                    cmd_id: cmd.cmd_id,
                                    at: unix_ts_now(),
                                    ok,
                                    error,
                                    elapsed_ms: Some(total_ms),
                                    aborted: if abort_batch { Some(true) } else { None },
                                });
                                if abort_batch {
                                    break;
                                }
                            }
                            let _ = handle.send_client_state(&held.snapshot(), None).await;
                            handle.send_command_results(results).await?;
                            if any_input {
                                invalidate_visible_windows_cache();
                                shared_cap.trigger_now();
                                bg_act.invalidate_cache();
                                bg_act.trigger_background_refresh(config.target_app.clone());
                            }
                        }
                        BrainEvent::AxQuery {
                            query_id,
                            fresh,
                            max_age_ms,
                        } => {
                            let target_app = resolved_ui_target(config.target_app.as_deref());
                            let bg_act = Arc::clone(&bg_act);
                            let shared_cap = Arc::clone(&shared_cap);
                            let last_ax_targets = Arc::clone(&last_ax_targets);
                            let active_display = active_display.clone();
                            let shot_dims = last_shot;
                            let handle = handle.clone();
                            spawn_read_lane(
                                Arc::clone(&ax_read_lane),
                                ui_tx.clone(),
                                "ax.query",
                                async move {
                                    respond_ax_query(
                                        query_id,
                                        fresh,
                                        max_age_ms,
                                        target_app,
                                        bg_act,
                                        shared_cap,
                                        active_display,
                                        shot_dims,
                                        last_ax_targets,
                                        handle,
                                    )
                                    .await
                                },
                            );
                        }
                        BrainEvent::AxAct {
                            req_id,
                            id,
                            action,
                            value,
                            state_id,
                        } => {
                            let t0 = Instant::now();
                            // Element ids come from the last UIA query cache, which is keyed by
                            // the resolved foreground HWND when no target_app is configured.
                            let res =
                                act_element_async(&bg_act, id.clone(), action, value, state_id)
                                    .await;
                            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let (ok, error, readback, stale_state) = match res {
                                Ok(outcome) => (
                                    true,
                                    String::new(),
                                    outcome.readback,
                                    outcome.stale_state.then_some(true),
                                ),
                                Err(err) => {
                                    let message = err.to_string();
                                    let stale = message.starts_with("stale_state:");
                                    (false, message, None, stale.then_some(true))
                                }
                            };
                            if ok {
                                let ax_target = last_ax_targets
                                    .lock()
                                    .ok()
                                    .and_then(|targets| targets.get(&id).copied());
                                if let Some(target) = ax_target {
                                    let point = target.center();
                                    let _ = ui_tx.send(UiBridgeEvent::GhostCursor {
                                        x: point.x,
                                        y: point.y,
                                        ttl_ms: GHOST_CURSOR_TTL_MS,
                                    });
                                    let _ = ui_tx.send(UiBridgeEvent::GhostClick {
                                        x: point.x,
                                        y: point.y,
                                    });
                                    if let Some(rect) = target.ink_rect() {
                                        let _ = ui_tx.send(UiBridgeEvent::InkRect {
                                            rect,
                                            ttl_ms: AX_INK_TTL_MS,
                                        });
                                    }
                                }
                                shared_cap.trigger_now();
                            }
                            let _ = ui_tx.send(UiBridgeEvent::Metrics(format!("uia {:.1}ms", elapsed_ms)));
                            handle
                                .send_ax_act_result(AxActResultData {
                                    req_id,
                                    ok,
                                    error,
                                    elapsed_ms,
                                    readback,
                                    stale_state,
                                })
                                .await?;
                        }
                        BrainEvent::OcrQuery { query_id, query, rect } => {
                            let shared_cap = Arc::clone(&shared_cap);
                            let ocr_worker = Arc::clone(&ocr_worker);
                            let destination = last_shot;
                            let handle = handle.clone();
                            spawn_read_lane(
                                Arc::clone(&ocr_read_lane),
                                ui_tx.clone(),
                                "ocr.query",
                                async move {
                                    respond_ocr_query(
                                        query_id,
                                        query,
                                        rect,
                                        shared_cap,
                                        ocr_worker,
                                        destination,
                                        handle,
                                    )
                                    .await
                                },
                            );
                        }
                        BrainEvent::CaptureCrop {
                            id,
                            wire_box,
                            quality,
                            max_edge,
                        } => {
                            spawn_read_lane(
                                Arc::clone(&crop_read_lane),
                                ui_tx.clone(),
                                "capture.crop",
                                respond_capture_crop(
                                    id,
                                    wire_box,
                                    quality,
                                    max_edge,
                                    Arc::clone(&latest_native),
                                    Arc::clone(&activity),
                                    handle.clone(),
                                ),
                            );
                        }
                        BrainEvent::WindowOp {
                            req_id,
                            op,
                            target,
                            exe,
                            args,
                            background,
                            display_id,
                        } => {
                            if drive_prompt_gate.needs_prompt()
                                && window_op_requires_drive_prompt(&op, &config.mode, background)
                            {
                                match ensure_pre_drive_confirmation(
                                    &mut drive_prompt_gate,
                                    &drive_opts,
                                    &mut interrupt_rx,
                                    &mut suppress_user_input_until,
                                    &mut held,
                                    &mut drive_act,
                                    &handle,
                                    &ui_tx,
                                    "Pre-drive confirmation approved; starting Drive window op",
                                )
                                .await
                                {
                                    PreDrivePromptOutcome::Proceed => {}
                                    PreDrivePromptOutcome::AbortedByEscape => {
                                        handle
                                            .send_window_op_result(WindowOpResultData {
                                                req_id,
                                                ok: false,
                                                error: "interrupted: escape during pre-drive grace"
                                                    .into(),
                                                data: json!({}),
                                            })
                                            .await?;
                                        let _ = handle.send_nack("escape", Vec::new()).await;
                                        continue;
                                    }
                                    PreDrivePromptOutcome::Cancelled => {
                                        handle
                                            .send_window_op_result(WindowOpResultData {
                                                req_id,
                                                ok: false,
                                                error: "interrupted: user cancelled pre-drive prompt"
                                                    .into(),
                                                data: json!({}),
                                            })
                                            .await?;
                                        let _ = handle.send_nack("user-cancel", Vec::new()).await;
                                        continue;
                                    }
                                }
                            }
                            let res: Result<serde_json::Value> = match op.as_str() {
                                "list" => list_visible_windows().map(|wins| {
                                    json!({
                                        "windows": wins.into_iter().map(|w| json!({
                                            "id": w.id,
                                            "pid": w.pid,
                                            "exe": w.exe,
                                            "title": w.title,
                                            "rect": w.rect,
                                            "focused": is_hwnd_foreground(w.id as usize),
                                        })).collect::<Vec<_>>()
                                    })
                                }),
                                "launch" => {
                                    let exe_str = exe.as_deref().unwrap_or_default().to_string();
                                    let launch_args = args.clone();
                                    let is_visible_launch = !background || config.mode == "drive";
                                    let maximize_launch =
                                        should_maximize_launch(is_visible_launch, None);
                                    let work = display_work_area(display_id, active_display.id);
                                    bg_act.set_preferred_hwnd(0);
                                    if is_visible_launch {
                                        let before_ids: Vec<u64> = list_visible_windows()
                                            .unwrap_or_default()
                                            .into_iter()
                                            .map(|w| w.id)
                                            .collect();
                                        match launch_app_with_options(
                                            &exe_str,
                                            &launch_args,
                                            false,
                                            None,
                                            maximize_launch,
                                        ) {
                                            Ok(pid) => {
                                                let exe_for_wait = exe_str.clone();
                                                let settled = tokio::task::spawn_blocking(move || {
                                                    wait_and_settle_launched_window_with_options(
                                                        pid,
                                                        &exe_for_wait,
                                                        &before_ids,
                                                        work,
                                                        Duration::from_millis(2500),
                                                        maximize_launch,
                                                    )
                                                })
                                                .await
                                                .ok()
                                                .flatten();
                                                let launched_exe = settled
                                                    .as_ref()
                                                    .map(|outcome| outcome.window.exe.as_str())
                                                    .filter(|exe| !exe.trim().is_empty())
                                                    .or_else(|| {
                                                        std::path::Path::new(&exe_str)
                                                            .file_name()
                                                            .and_then(|name| name.to_str())
                                                    })
                                                    .unwrap_or_default();
                                                let pinned_target = retarget_drive_app(
                                                    &mut config,
                                                    launched_exe,
                                                    &shared_cap,
                                                    &bg_act,
                                                );
                                                if let Some(outcome) = settled {
                                                    let w = outcome.window;
                                                    if !outcome.reused_existing {
                                                        launched_hwnds.push(LaunchedWindow {
                                                            hwnd: w.id as isize,
                                                            pid: w.pid,
                                                        });
                                                    }
                                                    bg_act.set_preferred_hwnd(w.id as isize);
                                                    let (display_id_now, display_switched) =
                                                        follow_active_display_for_window(
                                                            w.rect,
                                                            &displays,
                                                            &mut active_display,
                                                            &shared_cap,
                                                            &bg_act,
                                                        );
                                                    Ok(json!({
                                                        "pid": w.pid,
                                                        "id": w.id,
                                                        "exe": w.exe,
                                                        "title": w.title,
                                                        "rect": w.rect,
                                                        "focused": is_hwnd_foreground(w.id as usize),
                                                        "maximized": is_window_maximized(w.id as usize),
                                                        "reused_existing": outcome.reused_existing,
                                                        "target_app": pinned_target,
                                                        "display_id": display_id_now,
                                                        "display_switched": display_switched,
                                                    }))
                                                } else {
                                                    Ok(json!({
                                                        "pid": pid,
                                                        "reused_existing": false,
                                                        "target_app": pinned_target,
                                                        "display_id": active_display.id,
                                                        "display_switched": false,
                                                    }))
                                                }
                                            }
                                            Err(err) => Err(err),
                                        }
                                    } else {
                                        launch_app(&exe_str, &launch_args, true).map(|pid| {
                                            json!({
                                                "pid": pid,
                                                "display_id": active_display.id,
                                                "display_switched": false,
                                            })
                                        })
                                    }
                                }
                                "focus" => {
                                    let t = target.as_deref().unwrap_or_default();
                                    let is_background = config.mode == "background";
                                    let active_display_rect =
                                        display_physical_rect(&active_display);
                                    let windows = list_visible_windows().unwrap_or_default();
                                    prune_launched_hwnds(&windows, &mut launched_hwnds);
                                    let preferred_hwnd =
                                        preferred_launched_hwnd(t, &windows, &launched_hwnds);
                                    let matched = match_target_window_preferring_display(
                                        &windows,
                                        t,
                                        Some(active_display_rect),
                                        preferred_hwnd,
                                    );
                                    let focus_preferred_hwnd =
                                        matched.map(|w| w.id as isize).or(preferred_hwnd);
                                    bg_act.set_preferred_hwnd(focus_preferred_hwnd.unwrap_or(0));
                                    match matched {
                                        Some(matched)
                                            if is_background
                                                && crate::platform::workspace::is_window_parked(
                                                    matched.id as isize,
                                                ) =>
                                        {
                                            let next_target = Some(matched.title.clone());
                                            config.target_app = next_target.clone();
                                            shared_cap.set_target_app(next_target);
                                            let _ = ui_tx.send(UiBridgeEvent::Log(format!(
                                                "Kept keyboard focus untouched in Background mode (target {:?} is parked off-screen)",
                                                matched.title
                                            )));
                                            Ok(json!({
                                                "id": matched.id,
                                                "pid": matched.pid,
                                                "exe": matched.exe,
                                                "title": matched.title,
                                                "rect": matched.rect,
                                                "focused": false,
                                                "parked_offscreen": true,
                                                "display_id": active_display.id,
                                                "display_switched": false,
                                                "note": "window is parked off-screen; kept keyboard focus untouched in background mode (switch to Drive or unpark to focus)"
                                            }))
                                        }
                                        matched => {
                                            // Drive mode: auto-unpark a parked off-screen target window only.
                                            // Existing visible user windows are NEVER moved or resized by focus.
                                            let unpark = matched.filter(|_| !is_background).cloned();
                                            let target_str = t.to_string();
                                            let fallback_displays = displays.clone();
                                            let active_for_focus = active_display.clone();
                                            run_blocking_responsive(
                                                move || {
                                                    focus_target_window_native(
                                                        &target_str,
                                                        unpark.as_ref(),
                                                        focus_preferred_hwnd,
                                                        &fallback_displays,
                                                        &active_for_focus,
                                                    )
                                                },
                                                &mut interrupt_rx,
                                                Some(VoiceLane {
                                                    cmd_rx: &mut cmd_rx,
                                                    deferred: &mut deferred_cmds,
                                                    handle: &handle,
                                                }),
                                                |intr| {
                                                    let suppress_user_input =
                                                        suppress_user_input_until.is_some_and(
                                                            |until| Instant::now() < until,
                                                        );
                                                    if respond_to_interrupt(
                                                        intr,
                                                        &config.mode,
                                                        working_flag.load(Ordering::Relaxed),
                                                        suppress_user_input,
                                                        &mut held,
                                                        &mut drive_act,
                                                        &ui_tx,
                                                        &handle,
                                                    ) {
                                                        drive_prompt_gate.reset_on_pause();
                                                    }
                                                },
                                            )
                                            .await
                                            .and_then(|res| res)
                                            .map(|window| {
                                                let (display_id_now, display_switched) =
                                                    follow_active_display_for_window(
                                                        window.rect,
                                                        &displays,
                                                        &mut active_display,
                                                        &shared_cap,
                                                        &bg_act,
                                                    );
                                                let pinned_target = retarget_drive_app(
                                                    &mut config,
                                                    &window.exe,
                                                    &shared_cap,
                                                    &bg_act,
                                                );
                                                let mut data = focused_window_json(
                                                    &window,
                                                    display_id_now,
                                                    display_switched,
                                                );
                                                data["target_app"] = json!(pinned_target);
                                                data
                                            })
                                        }
                                    }
                                }
                                "set_target" => {
                                    let next = target
                                        .as_deref()
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .map(ToString::to_string);
                                    config.target_app = next.clone();
                                    shared_cap.set_target_app(capture_target_for_mode(
                                        &config.mode,
                                        next.as_deref(),
                                    ));
                                    bg_act.invalidate_cache();
                                    let windows = list_visible_windows().unwrap_or_default();
                                    prune_launched_hwnds(&windows, &mut launched_hwnds);
                                    let matched = next
                                        .as_deref()
                                        .and_then(|needle| {
                                            plan_set_target_auto_follow(
                                                needle,
                                                &windows,
                                                &launched_hwnds,
                                                &displays,
                                                &active_display,
                                            )
                                        })
                                        .map(|(window, _, _)| window);
                                    bg_act.set_preferred_hwnd(matched.map_or(0, |w| w.id as isize));
                                    let (display_id, display_switched) = match matched {
                                        Some(window) => follow_active_display_for_window(
                                            window.rect,
                                            &displays,
                                            &mut active_display,
                                            &shared_cap,
                                            &bg_act,
                                        ),
                                        None => (active_display.id, false),
                                    };
                                    Ok(json!({
                                        "target_app": next,
                                        "display_id": display_id,
                                        "display_switched": display_switched,
                                    }))
                                }
                                "set_display" => {
                                    let did = display_id.unwrap_or(1);
                                    let current = crate::platform::displays::cached_displays()
                                        .unwrap_or_else(|_| displays.clone());
                                    if let Some(found) = current.iter().find(|d| d.id == did).cloned() {
                                        active_display = found;
                                        shared_cap.set_display_id(did);
                                        Ok(json!({ "display_id": did }))
                                    } else {
                                        Err(anyhow!("unknown display id {did}"))
                                    }
                                }
                                other => match WindowShowOp::parse(other) {
                                    Some(show_op) => {
                                        let target_str = target.clone().unwrap_or_default();
                                        let mode_str = config.mode.clone();
                                        let launched_for_show = launched_hwnds.clone();
                                        let fallback_displays = displays.clone();
                                        let active_for_show = active_display.clone();
                                        let (shown_res, pruned_opt) = match run_blocking_responsive(
                                            move || {
                                                let mut launched = launched_for_show;
                                                let res = show_target_window_native(
                                                    show_op,
                                                    &target_str,
                                                    &mode_str,
                                                    &mut launched,
                                                    &fallback_displays,
                                                    &active_for_show,
                                                );
                                                (res, launched)
                                            },
                                            &mut interrupt_rx,
                                            Some(VoiceLane {
                                                cmd_rx: &mut cmd_rx,
                                                deferred: &mut deferred_cmds,
                                                handle: &handle,
                                            }),
                                            |intr| {
                                                let suppress_user_input =
                                                    suppress_user_input_until.is_some_and(|until| {
                                                        Instant::now() < until
                                                    });
                                                if respond_to_interrupt(
                                                    intr,
                                                    &config.mode,
                                                    working_flag.load(Ordering::Relaxed),
                                                    suppress_user_input,
                                                    &mut held,
                                                    &mut drive_act,
                                                    &ui_tx,
                                                    &handle,
                                                ) {
                                                    drive_prompt_gate.reset_on_pause();
                                                }
                                            },
                                        )
                                        .await
                                        {
                                            Ok((res, launched)) => (res, Some(launched)),
                                            Err(err) => (Err(err), None),
                                        };
                                        if let Some(launched) = pruned_opt {
                                            launched_hwnds = launched;
                                        }
                                        if let Ok(shown) = &shown_res {
                                            bg_act.set_preferred_hwnd(shown.window.id as isize);
                                        }
                                        // Also after an error: the show request is asynchronous
                                        // and a busy app may still apply it after the timeout.
                                        bg_act.invalidate_cache();
                                        shared_cap.trigger_now();
                                        shown_res.map(|shown| {
                                            let (display_id_now, display_switched) =
                                                follow_active_display_for_window(
                                                    shown.window.rect,
                                                    &displays,
                                                    &mut active_display,
                                                    &shared_cap,
                                                    &bg_act,
                                                );
                                            let mut data = focused_window_json(
                                                &shown.window,
                                                display_id_now,
                                                display_switched,
                                            );
                                            data["hwnd"] = json!(shown.window.id);
                                            data["maximized"] = json!(shown.after.maximized);
                                            if show_op == WindowShowOp::Restore {
                                                data["restored"] = json!(shown.is_restored());
                                            }
                                            data
                                        })
                                    }
                                    None => Err(anyhow!("unknown window.op {other:?}")),
                                },
                            };
                            let (ok, error, data) = match res {
                                Ok(v) => (true, String::new(), v),
                                Err(e) => (false, e.to_string(), json!({})),
                            };
                            handle
                                .send_window_op_result(WindowOpResultData {
                                    req_id,
                                    ok,
                                    error,
                                    data,
                                })
                                .await?;
                        }
                        BrainEvent::ClipboardOp { req_id, op, text } => {
                            let res = match op.as_str() {
                                "read" => read_clipboard_text().map(|t| (true, Some(t), String::new())),
                                "write" => {
                                    let txt = text.as_deref().unwrap_or("");
                                    write_clipboard_text(txt).map(|()| (true, None, String::new()))
                                }
                                other => Err(anyhow!("unknown clipboard.op {other:?}")),
                            };
                            let (ok, out_text, error) = match res {
                                Ok(v) => v,
                                Err(e) => (false, None, e.to_string()),
                            };
                            handle
                                .send_clipboard_result(ClipboardResultData {
                                    req_id,
                                    ok,
                                    text: out_text,
                                    error,
                                })
                                .await?;
                        }
                        BrainEvent::WorkspaceOp {
                            req_id,
                            op,
                            mode,
                            target,
                            exe,
                            args,
                            display_id,
                            width,
                            height,
                            offscreen,
                        } => {
                            let op_name = op.clone();
                            let res = run_blocking_responsive(
                                move || {
                                    dispatch_workspace_op(
                                        &op,
                                        mode.as_deref(),
                                        target.as_deref(),
                                        exe.as_deref(),
                                        &args,
                                        display_id,
                                        width,
                                        height,
                                        offscreen,
                                    )
                                },
                                &mut interrupt_rx,
                                Some(VoiceLane {
                                    cmd_rx: &mut cmd_rx,
                                    deferred: &mut deferred_cmds,
                                    handle: &handle,
                                }),
                                |intr| {
                                    let suppress_user_input = suppress_user_input_until
                                        .is_some_and(|until| Instant::now() < until);
                                    if respond_to_interrupt(
                                        intr,
                                        &config.mode,
                                        working_flag.load(Ordering::Relaxed),
                                        suppress_user_input,
                                        &mut held,
                                        &mut drive_act,
                                        &ui_tx,
                                        &handle,
                                    ) {
                                        drive_prompt_gate.reset_on_pause();
                                    }
                                },
                            )
                            .await
                            .and_then(|res| res);
                            if workspace_op_triggers_capture(&op_name) {
                                shared_cap.trigger_now();
                            }
                            let (ok, error, data) = match res {
                                Ok(v) => (true, String::new(), v),
                                Err(e) => (false, e.to_string(), json!({})),
                            };
                            handle
                                .send_event(
                                    "workspace.result",
                                    serde_json::to_value(WorkspaceResultData {
                                        req_id,
                                        ok,
                                        error,
                                        data,
                                    })?,
                                )
                                .await?;
                            let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));
                        }
                        BrainEvent::ClockReport { obs, inf, app, .. } => {
                            let mut parts = Vec::new();
                            if last_cap_ms > 0.0 {
                                parts.push(format!("cap {:.0}ms", last_cap_ms));
                            } else if let Some(o) = obs {
                                parts.push(format!("obs {:.0}ms", o * 1000.0));
                            }
                            if let Some(i) = inf {
                                parts.push(format!("inf {:.0}ms", i * 1000.0));
                            }
                            if let Some(a) = app {
                                parts.push(format!("app {:.0}ms", a * 1000.0));
                            }
                            if !parts.is_empty() {
                                let _ = ui_tx.send(UiBridgeEvent::Metrics(parts.join(" | ")));
                            }
                        }
                        BrainEvent::ConfirmRequest { confirm_id, cmd_id, summary, countdown_s } => {
                            let _ = ui_tx.send(UiBridgeEvent::Confirm(PendingConfirm {
                                confirm_id,
                                cmd_id,
                                summary,
                                countdown_s,
                            }));
                        }
                        BrainEvent::InkDraw { params, ttl_ms, .. } => {
                            let x = params.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                            let y = params.get("y").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                            let w = params.get("w").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                            let h = params.get("h").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                            let _ = ui_tx.send(UiBridgeEvent::InkRect {
                                rect: [x, y, w, h],
                                ttl_ms,
                            });
                        }
                        BrainEvent::Say { text } => {
                            let _ = ui_tx.send(UiBridgeEvent::Say(text));
                        }
                        BrainEvent::Error { code, message } => {
                            let _ = ui_tx.send(UiBridgeEvent::Error(format!("{code}: {message}")));
                        }
                        BrainEvent::TaskUpdated { task_id, state, title, .. } => {
                            let _ = ui_tx.send(UiBridgeEvent::Log(format!("Task {task_id}: [{state}] {title}")));
                        }
                        BrainEvent::VoiceState { state, mode, detail } => {
                            let _ = ui_tx.send(UiBridgeEvent::VoiceState { state, mode, detail });
                        }
                        BrainEvent::VoiceFlush => {
                            let _ = ui_tx.send(UiBridgeEvent::VoiceFlush);
                        }
                        _ => {}
                    }
                    Some(InboundEvent::VoicePcm24k(frame)) => {
                        let _ = ui_tx.send(UiBridgeEvent::VoiceAudioPcm24k(frame.payload.to_vec()));
                    }
                    Some(InboundEvent::Closed) | None => {
                        let _ = ui_tx.send(UiBridgeEvent::Disconnected);
                        break;
                    }
                }
            }
        }
    }

    shared_cap.stop();
    drop(awake_guard);
    drop(held_input_guard);
    let _ = handle.send_event("client.state", json!({ "held": [] })).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_core::commands::MouseButton;

    fn test_mapping() -> DisplayMapping {
        DisplayMapping {
            display_id: 1,
            origin_x: 100.0,
            origin_y: 50.0,
            width_pt: 100.0,
            height_pt: 100.0,
            scale: 2.0,
            shot_w: 100,
            shot_h: 100,
        }
    }

    fn ax_element(
        id: &str,
        title: &str,
        value: &str,
        description: &str,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> AxElement {
        AxElement {
            id: id.into(),
            role: "Button".into(),
            title: title.into(),
            description: description.into(),
            value: value.into(),
            state: None,
            x,
            y,
            w,
            h,
            patterns: vec!["invoke".into()],
            enabled: Some(true),
            is_password: None,
            occluded: None,
        }
    }

    fn window_summary(id: u64, title: &str, exe: &str) -> WindowSummary {
        WindowSummary {
            id,
            pid: id as u32,
            exe: exe.into(),
            title: title.into(),
            rect: [0, 0, 800, 600],
        }
    }

    #[test]
    fn win_event_kinds_invalidate_uia_cache_for_focus_dialog_and_menu_transitions() {
        for kind in [
            "window_focus",
            "dialog_opened",
            "dialog_closed",
            "dialog_end",
            "menu_opened",
            "menu_closed",
            "window_create",
            "window_destroy",
            "window_show",
            "window_hide",
        ] {
            assert!(
                should_invalidate_uia_cache(kind),
                "{kind:?} must invalidate the stale UIA cache"
            );
        }
        assert!(!should_invalidate_uia_cache("title"));
        assert!(!should_invalidate_uia_cache("foreground"));
    }

    #[test]
    fn ui_target_resolution_maps_missing_and_foreground_aliases_to_empty_target() {
        assert_eq!(resolved_ui_target(None), "");
        assert_eq!(resolved_ui_target(Some("")), "");
        assert_eq!(resolved_ui_target(Some("   ")), "");
        assert_eq!(resolved_ui_target(Some("foreground")), "");
        assert_eq!(resolved_ui_target(Some(" ACTIVE ")), "");
        assert_eq!(resolved_ui_target(Some("  Notepad.EXE ")), "Notepad.EXE");
    }

    #[test]
    fn pointer_feedback_maps_move_click_and_drag_to_physical_points() {
        let mapping = test_mapping();
        let move_point = ScreenPoint { x: 221, y: 141 };
        let drag_end = ScreenPoint { x: 261, y: 181 };

        assert_eq!(
            pointer_feedback_for_command(&ParsedCommand::Move { x: 10, y: 20 }, &mapping),
            PointerFeedback {
                cursor: Some(move_point),
                click: None,
            }
        );
        assert_eq!(
            pointer_feedback_for_command(
                &ParsedCommand::Click {
                    x: 10,
                    y: 20,
                    button: MouseButton::Right,
                    count: 2,
                },
                &mapping,
            ),
            PointerFeedback {
                cursor: Some(move_point),
                click: Some(move_point),
            }
        );
        assert_eq!(
            pointer_feedback_for_command(&ParsedCommand::Double { x: 10, y: 20 }, &mapping),
            PointerFeedback {
                cursor: Some(move_point),
                click: Some(move_point),
            }
        );
        assert_eq!(
            pointer_feedback_for_command(
                &ParsedCommand::Drag {
                    x1: 10,
                    y1: 20,
                    x2: 30,
                    y2: 40,
                },
                &mapping,
            ),
            PointerFeedback {
                cursor: Some(drag_end),
                click: Some(move_point),
            }
        );
        assert_eq!(
            pointer_feedback_for_command(
                &ParsedCommand::TypeText {
                    text: "hello".into()
                },
                &mapping,
            ),
            PointerFeedback::default()
        );
    }

    #[test]
    fn ax_target_box_derives_center_and_ink_rect_for_non_empty_bounds() {
        let target = AxTargetBox::new([100, 200, 1280, 720], 10, 20, 40, 30);
        assert_eq!(target.center(), ScreenPoint { x: 130, y: 235 });
        assert_eq!(target.ink_rect(), Some([110, 220, 40, 30]));

        let point = AxTargetBox::new([0, 0, 0, 0], 5, 6, 0, 0);
        assert_eq!(point.center(), ScreenPoint { x: 5, y: 6 });
        assert_eq!(point.ink_rect(), None);
    }

    #[test]
    fn workspace_helpers_classify_capture_ops_and_summarize_results() {
        assert!(workspace_op_triggers_capture(" PiP_Open "));
        assert!(!workspace_op_triggers_capture("status"));

        let ok = Ok(json!({
            "mode": "pip",
            "pip_open": true,
            "parked_offscreen": false
        }));
        assert_eq!(
            format_workspace_op_summary("pip_open", &ok),
            "workspace.op pip_open ok (mode=pip, pip_open=true, parked_offscreen=false)"
        );

        let err: Result<serde_json::Value> = Err(anyhow!("boom"));
        assert_eq!(
            format_workspace_op_summary("close", &err),
            "workspace.op close failed: boom"
        );
    }

    #[test]
    fn settle_tracker_settles_after_quiet_period_following_change() {
        let mut tracker = SettleTracker::new();
        assert_eq!(tracker.update(0, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(60, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(119, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(120, false), SettleOutcome::Settled);
        assert!(tracker.saw_change());
        assert_eq!(tracker.last_change_ms(), Some(0));
    }

    #[test]
    fn settle_tracker_does_not_settle_while_changes_keep_arriving() {
        let mut tracker = SettleTracker::new();
        assert_eq!(tracker.update(0, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(100, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(200, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(319, false), SettleOutcome::Waiting);
        assert_eq!(tracker.last_change_ms(), Some(200));
        assert_eq!(tracker.update(320, false), SettleOutcome::Settled);
    }

    #[test]
    fn settle_tracker_returns_early_unchanged_without_any_change() {
        let mut tracker = SettleTracker::new();
        assert_eq!(tracker.update(0, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(149, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(150, false), SettleOutcome::Unchanged);
        assert!(!tracker.saw_change());
        assert_eq!(tracker.last_change_ms(), None);
    }

    #[test]
    fn settle_tracker_respects_max_ms_cap() {
        let mut tracker = SettleTracker::new();
        assert_eq!(tracker.update(0, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(100, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(200, true), SettleOutcome::Waiting);
        assert_eq!(
            tracker.update(1200, true),
            SettleOutcome::TimedOut { changed: true }
        );

        let mut no_change = SettleTracker::with_timings(120, 1500, 1000);
        assert_eq!(no_change.update(999, false), SettleOutcome::Waiting);
        assert_eq!(
            no_change.update(1000, false),
            SettleOutcome::TimedOut { changed: false }
        );
    }

    #[test]
    fn semantic_resolution_matches_by_id_and_name_with_centers_and_bboxes() {
        let elements = vec![
            ax_element("e1", "Save As", "", "FileSaveAs", 10, 20, 100, 40),
            ax_element("e2", "Cancel", "", "CancelButton", 200, 10, 80, 30),
            ax_element("e3", "", "Open", "OpenDocument", 30, 80, 60, 20),
        ];

        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "e2", true).unwrap(),
            (240, 25, [200, 10, 80, 30], "Cancel".into())
        );
        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "SAVE AS", false).unwrap(),
            (60, 40, [10, 20, 100, 40], "Save As".into())
        );
        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "cancelbutton", false).unwrap(),
            (240, 25, [200, 10, 80, 30], "Cancel".into())
        );
        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "open", false).unwrap(),
            (60, 90, [30, 80, 60, 20], "Open".into())
        );
        assert!(resolve_semantic_point_from_ax(&elements, "e9", true).is_err());
        assert!(resolve_semantic_point_from_ax(&elements, "Print", false).is_err());
        assert!(resolve_semantic_point_from_ax(&elements, "   ", false).is_err());
    }

    #[test]
    fn semantic_resolution_takes_a_unique_fuzzy_label_without_grounding() {
        let elements = vec![
            ax_element("e1", "Speichern unter...", "", "FileSaveAs", 10, 20, 100, 40),
            ax_element("e2", "Abbrechen", "", "CancelButton", 200, 10, 80, 30),
        ];
        // Ellipsis and case variants normalize to the same label (exact tier).
        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "speichern unter", false).unwrap(),
            (60, 40, [10, 20, 100, 40], "Speichern unter...".into())
        );
        // A typo still resolves through the fuzzy tier without any grounding.
        assert_eq!(
            resolve_semantic_point_from_ax(&elements, "Speichern untr", false).unwrap(),
            (60, 40, [10, 20, 100, 40], "Speichern unter...".into())
        );
    }

    #[test]
    fn semantic_resolution_refuses_an_ambiguous_label_instead_of_clicking_the_first() {
        // Two separate "Speichern" buttons are two slots: never click the first.
        let duplicates = vec![
            ax_element("e1", "Speichern", "", "", 10, 20, 100, 40),
            ax_element("e2", "Speichern", "", "", 300, 200, 100, 40),
        ];
        let err = resolve_semantic_point_from_ax(&duplicates, "Speichern", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ambiguous"), "unexpected error: {err}");
        assert!(err.contains('2'), "candidate count missing: {err}");

        // A label and its coincident cell are one slot, so they still resolve.
        let coincident = vec![
            ax_element("e1", "Speichern", "", "", 10, 20, 100, 40),
            ax_element("e2", "Speichern", "", "", 12, 22, 100, 40),
        ];
        assert_eq!(
            resolve_semantic_point_from_ax(&coincident, "Speichern", false).unwrap(),
            (60, 40, [10, 20, 100, 40], "Speichern".into())
        );
    }

    #[test]
    fn click_region_verification_ignores_far_changes_and_flags_the_click_box() {
        let (w, h) = (160u32, 120u32);
        let frame = |pixels: Vec<u8>| LastFrameForOcr {
            pixels: Arc::from(pixels),
            width: w,
            height: h,
            is_bgra: true,
            screen_rect: Some([0, 0, w as i32, h as i32]),
        };
        let click = ScreenPoint { x: 80, y: 60 };
        let base_pixels = vec![40u8; (w * h * 4) as usize];
        let base = frame(base_pixels.clone());

        assert_eq!(
            verify_click_region_changed(&base, &base, click),
            ClickRegionVerdict::Unchanged { mad: 0.0 }
        );

        // A distant repaint (blinking clock, playing video) is not local action.
        let mut far_pixels = base_pixels.clone();
        for y in 0..10usize {
            for x in 0..10usize {
                let idx = (y * w as usize + x) * 4;
                far_pixels[idx] = 255;
                far_pixels[idx + 1] = 255;
                far_pixels[idx + 2] = 255;
            }
        }
        let far = frame(far_pixels);
        assert!(matches!(
            verify_click_region_changed(&base, &far, click),
            ClickRegionVerdict::Unchanged { .. }
        ));

        // A change inside the click box is exactly what a click should produce.
        let mut near_pixels = base_pixels;
        for y in 52usize..68 {
            for x in 72usize..88 {
                let idx = (y * w as usize + x) * 4;
                near_pixels[idx] = 220;
                near_pixels[idx + 1] = 220;
                near_pixels[idx + 2] = 220;
            }
        }
        let near = frame(near_pixels);
        match verify_click_region_changed(&base, &near, click) {
            ClickRegionVerdict::Changed { mad } => assert!(mad > CLICK_VERIFY_MAD_THRESHOLD),
            other => panic!("expected a local change, got {other:?}"),
        }

        // Screen px map onto frames that were scaled down for the wire.
        let mut half = base.clone();
        half.screen_rect = Some([0, 0, (w * 2) as i32, (h * 2) as i32]);
        let mut half_near = near.clone();
        half_near.screen_rect = half.screen_rect;
        assert!(matches!(
            verify_click_region_changed(&half, &half_near, ScreenPoint { x: 160, y: 120 }),
            ClickRegionVerdict::Changed { .. }
        ));

        // Unusable frames report nothing instead of guessing.
        let mut no_rect = base.clone();
        no_rect.screen_rect = None;
        assert_eq!(
            verify_click_region_changed(&base, &no_rect, click),
            ClickRegionVerdict::Unreadable
        );
        let mut rgba = base.clone();
        rgba.is_bgra = false;
        assert_eq!(
            verify_click_region_changed(&base, &rgba, click),
            ClickRegionVerdict::Unreadable
        );
        assert_eq!(
            verify_click_region_changed(&base, &near, ScreenPoint { x: 900, y: 900 }),
            ClickRegionVerdict::Unreadable
        );
    }

    #[test]
    fn expect_checks_match_windows_and_ax_text_case_insensitively() {
        let windows = vec![
            window_summary(1, "Untitled - Notepad", "notepad.exe"),
            window_summary(2, "Calculator", "calc.exe"),
        ];
        assert!(check_expect_window(&windows, "notepad"));
        assert!(check_expect_window(&windows, "CALC.EXE"));
        assert!(!check_expect_window(&windows, "paint"));
        assert!(!check_expect_window(&windows, "  "));

        let elements = vec![
            ax_element("e1", "Save As", "", "FileSaveAs", 0, 0, 10, 10),
            ax_element("e2", "", "ready", "StatusText", 0, 0, 10, 10),
        ];
        assert!(check_expect_ax(&elements, "save as"));
        assert!(check_expect_ax(&elements, "READY"));
        assert!(check_expect_ax(&elements, "filesaveas"));
        assert!(!check_expect_ax(&elements, "missing"));
        assert!(!check_expect_ax(&elements, ""));
    }

    #[test]
    fn window_diff_reports_opened_and_closed_windows_compactly() {
        let before = vec![
            window_summary(1, "Untitled - Notepad", "notepad.exe"),
            window_summary(2, "Calculator", "calc.exe"),
        ];
        let after = vec![
            window_summary(2, "Calculator", "calc.exe"),
            window_summary(3, "Paint", "mspaint.exe"),
        ];
        assert_eq!(
            compute_window_diff(&before, &after),
            json!({
                "opened": [{ "id": 3, "title": "Paint", "exe": "mspaint.exe" }],
                "closed": [{ "id": 1, "title": "Untitled - Notepad", "exe": "notepad.exe" }],
            })
        );
        assert_eq!(
            compute_window_diff(&before, &before),
            json!({ "opened": [], "closed": [] })
        );
    }

    struct MockCaptureSource {
        frames: Arc<std::sync::atomic::AtomicU64>,
        fresh_calls: Arc<std::sync::atomic::AtomicU64>,
        marker: Arc<Mutex<u8>>,
    }

    impl CaptureSource for MockCaptureSource {
        fn capture_raw_tick(&mut self, display_id: u32, _target_app: Option<&str>) -> Result<CaptureTick> {
            self.frames.fetch_add(1, Ordering::Relaxed);
            let marker = *self.marker.lock().unwrap();
            Ok(CaptureTick::Frame(RawFrame {
                width: 16,
                height: 16,
                format: PixelFormat::Bgra,
                pixels: vec![marker; 16 * 16 * 4],
                display_id,
                scale: 1.0,
                region: Some([0, 0, 16, 16]),
                windows: Some(Vec::new()),
                os_changed_rect: None,
            }))
        }

        fn capture_hwnd_raw(&mut self, _hwnd: isize) -> Result<RawFrame> {
            Err(anyhow!("not used"))
        }

        /// Behaves like a 2x GPU downscale of a 32x32 desktop.
        fn read_native_pixels(&mut self, out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
            *out = vec![*self.marker.lock().unwrap(); 32 * 32 * 4];
            Ok(Some((32, 32)))
        }

        fn max_edge(&self) -> Option<u32> {
            None
        }

        fn quality(&self) -> u8 {
            72
        }

        fn prepare_for_fresh_capture(&mut self) {
            self.fresh_calls.fetch_add(1, Ordering::Relaxed);
            *self.marker.lock().unwrap() = 77;
        }
    }

    fn mock_shared_capture(activity: Arc<ActivityGate>) -> Arc<SharedCapture> {
        Arc::new(SharedCapture {
            ctrl: (
                Mutex::new(CaptureControl {
                    display_id: 1,
                    target_app: None,
                    working: false,
                    trigger: false,
                    stop: false,
                    urgent: false,
                }),
                Condvar::new(),
            ),
            latest_wire: Mutex::new(None),
            latest_event: Mutex::new(None),
            latest_raw_for_ocr: Mutex::new(None),
            wire_notify: Notify::new(),
            changed_seq: std::sync::atomic::AtomicU64::new(0),
            start_instant: Instant::now(),
            activity,
        })
    }

    fn wait_for(predicate: impl Fn() -> bool, timeout: Duration) -> Option<Duration> {
        let started = Instant::now();
        while started.elapsed() < timeout {
            if predicate() {
                return Some(started.elapsed());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        predicate().then(|| started.elapsed())
    }

    #[test]
    fn drive_focus_retargets_uia_and_other_modes_keep_their_target() {
        let shared_cap = mock_shared_capture(Arc::new(ActivityGate::new()));
        let bg_act: SharedBgActuator = Arc::new(WinBackgroundActuator::new());
        let session_on_word = |mode: &str| SessionRunConfig {
            url: String::new(),
            mode: mode.into(),
            drive_consent: true,
            approval_mode: None,
            target_app: Some("winword.exe".into()),
            keep_awake: false,
            fps: 4.0,
            max_edge: None,
            initial_text: None,
            activity: Arc::new(ActivityGate::new()),
        };

        let mut drive = session_on_word("drive");
        let generation = bg_act.invalidation_generation();
        assert_eq!(
            retarget_drive_app(&mut drive, "mspaint.exe", &shared_cap, &bg_act).as_deref(),
            Some("mspaint.exe")
        );
        assert_eq!(resolved_ui_target(drive.target_app.as_deref()), "mspaint.exe");
        assert!(bg_act.invalidation_generation() > generation, "cached Paint tree may be old");
        assert_eq!(
            shared_cap.ctrl.0.lock().unwrap().target_app,
            None,
            "Drive must keep capturing the whole desktop"
        );

        // A window without a known exe must not clear the target.
        assert_eq!(retarget_drive_app(&mut drive, " ", &shared_cap, &bg_act), None);
        assert_eq!(drive.target_app.as_deref(), Some("mspaint.exe"));

        let mut background = session_on_word("background");
        assert_eq!(
            retarget_drive_app(&mut background, "mspaint.exe", &shared_cap, &bg_act),
            None
        );
        assert_eq!(background.target_app.as_deref(), Some("winword.exe"));
    }

    #[test]
    fn no_session_pauses_capture_until_connected_then_resumes_within_bound() {
        let activity = Arc::new(ActivityGate::new());
        let shared = mock_shared_capture(Arc::clone(&activity));
        let frames = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let fresh_calls = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let handle = spawn_capture_thread(
            MockCaptureSource {
                frames: Arc::clone(&frames),
                fresh_calls,
                marker: Arc::new(Mutex::new(11)),
            },
            Arc::clone(&shared),
            SharedNativeFrame::default(),
            Arc::new(OcrWorker::new()),
            30.0,
            false,
        );
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(frames.load(Ordering::Relaxed), 0, "capture must pause without a hub session");
        assert_eq!(shared.changed_seq.load(Ordering::Acquire), 0);

        activity.set_session_connected(true);
        let elapsed = wait_for(
            || shared.changed_seq.load(Ordering::Acquire) > 0,
            Duration::from_millis(1000),
        )
        .expect("connect must deliver a captured frame within 1s");
        assert!(elapsed < Duration::from_millis(1000));
        shared.stop();
        handle.join().expect("capture thread exits");
    }

    const SCRIPT_FRAME_SIDE: i32 = 64;

    /// One captured frame: a flat gray level plus the dirty rect the OS reported.
    struct ScriptedFrame {
        gray: u8,
        os_changed_rect: Option<[i32; 4]>,
    }

    /// Plays queued frames and reports an unchanged screen once it runs dry.
    struct ScriptedCaptureSource {
        script: Arc<Mutex<VecDeque<ScriptedFrame>>>,
    }

    impl CaptureSource for ScriptedCaptureSource {
        fn capture_raw_tick(&mut self, display_id: u32, _target_app: Option<&str>) -> Result<CaptureTick> {
            let Some(frame) = self.script.lock().unwrap().pop_front() else {
                return Ok(CaptureTick::Unchanged);
            };
            let side = SCRIPT_FRAME_SIDE as u32;
            Ok(CaptureTick::Frame(RawFrame {
                width: side,
                height: side,
                format: PixelFormat::Bgra,
                pixels: vec![frame.gray; (side * side * 4) as usize],
                display_id,
                scale: 1.0,
                region: Some([0, 0, SCRIPT_FRAME_SIDE, SCRIPT_FRAME_SIDE]),
                windows: Some(Vec::new()),
                os_changed_rect: frame.os_changed_rect,
            }))
        }

        fn capture_hwnd_raw(&mut self, _hwnd: isize) -> Result<RawFrame> {
            Err(anyhow!("not used"))
        }

        fn read_native_pixels(&mut self, _out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
            Ok(None)
        }

        fn max_edge(&self) -> Option<u32> {
            None
        }

        fn quality(&self) -> u8 {
            72
        }
    }

    #[test]
    fn suppressed_caret_rect_never_replaces_a_later_change_or_outlives_a_lock() {
        const CARET: [i32; 4] = [31, 10, 1, 20];
        const FULL_FRAME: [i32; 4] = [0, 0, SCRIPT_FRAME_SIDE, SCRIPT_FRAME_SIDE];
        let activity = Arc::new(ActivityGate::new());
        activity.set_session_connected(true);
        let shared = mock_shared_capture(Arc::clone(&activity));
        let script = Arc::new(Mutex::new(VecDeque::new()));
        let handle = spawn_capture_thread(
            ScriptedCaptureSource {
                script: Arc::clone(&script),
            },
            Arc::clone(&shared),
            SharedNativeFrame::default(),
            Arc::new(OcrWorker::new()),
            30.0,
            false,
        );
        let play = |frames: &[(u8, Option<[i32; 4]>)]| {
            script
                .lock()
                .unwrap()
                .extend(frames.iter().map(|&(gray, os_changed_rect)| ScriptedFrame {
                    gray,
                    os_changed_rect,
                }));
        };
        let published_after = |seq: u64| {
            wait_for(
                || shared.changed_seq.load(Ordering::Acquire) > seq,
                Duration::from_secs(2),
            )
            .expect("the scripted change is published");
            let wire = shared.latest_wire.lock().unwrap();
            wire.as_ref().expect("wire frame").meta.changed_rect
        };

        play(&[(10, None)]);
        assert_eq!(published_after(0), Some(FULL_FRAME));

        // A blinking caret is suppressed and stays pending. Then the whole screen
        // changes on a frame without an OS rect (GDI, equal-size monitor switch).
        let seq = shared.changed_seq.load(Ordering::Acquire);
        play(&[(10, Some(CARET)), (200, None)]);
        assert_eq!(published_after(seq), Some(FULL_FRAME));

        // The caret is pending again when the session locks. The first rect after
        // the unlock must not include it.
        play(&[(200, Some(CARET))]);
        wait_for(|| script.lock().unwrap().is_empty(), Duration::from_secs(2))
            .expect("the caret frame is captured");
        std::thread::sleep(Duration::from_millis(80));
        activity.set_locked(true);
        wait_for(
            || shared.latest_wire.lock().unwrap().is_none(),
            Duration::from_secs(2),
        )
        .expect("the lock clears the queued frame");
        let seq = shared.changed_seq.load(Ordering::Acquire);
        play(&[(50, Some([40, 40, 10, 10]))]);
        activity.set_locked(false);
        assert_eq!(published_after(seq), Some([40, 40, 10, 10]));

        shared.stop();
        handle.join().expect("capture thread exits");
    }

    #[test]
    fn unlock_resumes_capture_with_a_fresh_frame_within_bound() {
        let activity = Arc::new(ActivityGate::new());
        activity.set_session_connected(true);
        let shared = mock_shared_capture(Arc::clone(&activity));
        let latest_native = SharedNativeFrame::default();
        let frames = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let fresh_calls = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let handle = spawn_capture_thread(
            MockCaptureSource {
                frames: Arc::clone(&frames),
                fresh_calls: Arc::clone(&fresh_calls),
                marker: Arc::new(Mutex::new(11)),
            },
            Arc::clone(&shared),
            Arc::clone(&latest_native),
            Arc::new(OcrWorker::new()),
            30.0,
            false,
        );
        assert!(
            wait_for(
                || shared.changed_seq.load(Ordering::Acquire) > 0,
                Duration::from_millis(1000)
            )
            .is_some(),
            "initial active session captures a frame"
        );
        let crop = crop_latest_native_frame(&latest_native, "c1".into(), Some([0, 0, 12, 16]), 88, 640);
        assert!(crop.ok, "a crop follows the first wire frame: {:?}", crop.error);
        assert_eq!(crop.native_box, Some([0, 0, 24, 32]), "native pixels, not the 16x16 wire frame");
        assert_eq!((crop.width, crop.height), (Some(24), Some(32)));

        activity.set_locked(true);
        assert!(
            wait_for(
                || shared.latest_wire.lock().unwrap().is_none(),
                Duration::from_millis(1000)
            )
            .is_some(),
            "lock must pause capture and clear queued stale frames"
        );
        std::thread::sleep(Duration::from_millis(80));
        let frames_while_locked = frames.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(
            frames.load(Ordering::Relaxed),
            frames_while_locked,
            "no capture ticks may run while locked"
        );
        assert_eq!(
            serde_json::to_value(crop_latest_native_frame(
                &latest_native,
                "c2".into(),
                Some([0, 0, 12, 16]),
                88,
                640
            ))
            .unwrap(),
            json!({ "id": "c2", "ok": false, "error": "no_native_frame" }),
            "screen content must not outlive the lock"
        );

        let before_resume = shared.changed_seq.load(Ordering::Acquire);
        activity.set_locked(false);
        let resumed_at = Instant::now();
        let elapsed = wait_for(
            || shared.changed_seq.load(Ordering::Acquire) > before_resume,
            Duration::from_millis(1000),
        )
        .expect("unlock must deliver a frame within 1s");
        assert!(resumed_at.elapsed() < Duration::from_millis(1000));
        assert_eq!(fresh_calls.load(Ordering::Relaxed), 1, "resume must reset capture caches");
        let raw = shared
            .latest_raw_for_ocr
            .lock()
            .unwrap()
            .clone()
            .expect("fresh frame retained for OCR/click checks");
        assert_eq!(raw.pixels[0], 77, "first frame after unlock must be freshly captured");
        assert!(elapsed < Duration::from_millis(1000));
        shared.stop();
        handle.join().expect("capture thread exits");
    }

    struct RecyclingCaptureSource {
        script: Arc<Mutex<VecDeque<u8>>>,
        emitted_ptrs: Arc<Mutex<Vec<usize>>>,
        recycled_ptrs: Arc<Mutex<Vec<usize>>>,
    }

    impl CaptureSource for RecyclingCaptureSource {
        fn capture_raw_tick(&mut self, display_id: u32, _target_app: Option<&str>) -> Result<CaptureTick> {
            let Some(gray) = self.script.lock().unwrap().pop_front() else {
                return Ok(CaptureTick::Unchanged);
            };
            let side = 16u32;
            let pixels = vec![gray; (side * side * 4) as usize];
            self.emitted_ptrs.lock().unwrap().push(pixels.as_ptr() as usize);
            Ok(CaptureTick::Frame(RawFrame {
                width: side,
                height: side,
                format: PixelFormat::Bgra,
                pixels,
                display_id,
                scale: 1.0,
                region: Some([0, 0, side as i32, side as i32]),
                windows: Some(Vec::new()),
                os_changed_rect: None,
            }))
        }

        fn capture_hwnd_raw(&mut self, _hwnd: isize) -> Result<RawFrame> {
            Err(anyhow!("not used"))
        }

        fn read_native_pixels(&mut self, _out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
            Ok(None)
        }

        fn max_edge(&self) -> Option<u32> {
            None
        }

        fn quality(&self) -> u8 {
            72
        }

        fn recycle_pixels(&mut self, buf: Vec<u8>) {
            self.recycled_ptrs.lock().unwrap().push(buf.as_ptr() as usize);
        }
    }

    #[test]
    fn changed_frames_recycle_previous_buffer_and_share_ocr_snapshot_arc() {
        let activity = Arc::new(ActivityGate::new());
        activity.set_session_connected(true);
        let shared = mock_shared_capture(Arc::clone(&activity));
        let script = Arc::new(Mutex::new(VecDeque::from([10u8])));
        let emitted_ptrs = Arc::new(Mutex::new(Vec::new()));
        let recycled_ptrs = Arc::new(Mutex::new(Vec::new()));
        let handle = spawn_capture_thread(
            RecyclingCaptureSource {
                script: Arc::clone(&script),
                emitted_ptrs: Arc::clone(&emitted_ptrs),
                recycled_ptrs: Arc::clone(&recycled_ptrs),
            },
            Arc::clone(&shared),
            SharedNativeFrame::default(),
            Arc::new(OcrWorker::new()),
            30.0,
            false,
        );

        wait_for(
            || shared.changed_seq.load(Ordering::Acquire) >= 1,
            Duration::from_secs(2),
        )
        .expect("first frame published");
        let seq1 = shared.changed_seq.load(Ordering::Acquire);
        let first_ptr = *emitted_ptrs.lock().unwrap().first().expect("first buffer emitted");

        script.lock().unwrap().push_back(220u8);
        shared.trigger_now();
        wait_for(
            || shared.changed_seq.load(Ordering::Acquire) > seq1,
            Duration::from_secs(2),
        )
        .expect("second changed frame published");
        wait_for(
            || !recycled_ptrs.lock().unwrap().is_empty(),
            Duration::from_secs(2),
        )
        .expect("previous native buffer recycled after second changed frame");
        assert!(
            recycled_ptrs.lock().unwrap().contains(&first_ptr),
            "replaced frame 1 buffer must be returned to recycle_pixels"
        );

        let snap1 = snapshot_click_frame(&shared).expect("first click snapshot");
        let snap2 = snapshot_click_frame(&shared).expect("second click snapshot");
        assert!(
            Arc::ptr_eq(&snap1.pixels, &snap2.pixels),
            "consecutive click snapshots without a new frame must share Arc storage"
        );

        shared.stop();
        handle.join().expect("capture thread exits");
    }
}

/// Responsiveness of the select loop while slow Win32 work is in flight.
#[cfg(test)]
mod responsiveness_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn interrupt_scope_cancels_always_on_escape_and_only_driving_user_input() {
        assert_eq!(
            interrupt_scope(&InputInterrupt::Escape, "dry-run", false),
            Some("escape")
        );
        assert_eq!(
            interrupt_scope(&InputInterrupt::Escape, "background", false),
            Some("escape")
        );
        assert_eq!(
            interrupt_scope(
                &InputInterrupt::UserInput { kind: "mouse".into() },
                "background",
                true
            ),
            None
        );
        assert_eq!(
            interrupt_scope(&InputInterrupt::UserInput { kind: "mouse".into() }, "drive", false),
            None
        );
        assert_eq!(
            interrupt_scope(&InputInterrupt::UserInput { kind: "mouse".into() }, "drive", true),
            Some("user-input")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn long_blocking_job_still_delivers_interrupts_quickly() {
        const JOB_MS: u64 = 1500;
        const INTERRUPT_AFTER_MS: u64 = 50;
        const MAX_LATENCY_MS: u128 = 300;

        let (tx, mut interrupt_rx) = mpsc::unbounded_channel::<InputInterrupt>();
        let pushed_at = Arc::new(Mutex::new(Instant::now()));
        let observed_latency = Arc::new(Mutex::new(None::<Duration>));
        let seen = Arc::new(AtomicU64::new(0));

        let pusher = {
            let pushed_at = Arc::clone(&pushed_at);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(INTERRUPT_AFTER_MS)).await;
                *pushed_at.lock().unwrap() = Instant::now();
                let _ = tx.send(InputInterrupt::Escape);
            })
        };

        let job_started = Instant::now();
        let result = run_blocking_responsive(
            || std::thread::sleep(Duration::from_millis(JOB_MS)),
            &mut interrupt_rx,
            None,
            {
                let pushed_at = Arc::clone(&pushed_at);
                let observed_latency = Arc::clone(&observed_latency);
                let seen = Arc::clone(&seen);
                move |intr| {
                    assert_eq!(intr, InputInterrupt::Escape);
                    seen.fetch_add(1, Ordering::Relaxed);
                    let pushed = *pushed_at.lock().unwrap();
                    let mut slot = observed_latency.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(pushed.elapsed());
                    }
                }
            },
        )
        .await;
        let job_ms = job_started.elapsed().as_secs_f64() * 1000.0;

        result.expect("blocking job joins");
        pusher.await.expect("pusher task");
        let latency = observed_latency
            .lock()
            .unwrap()
            .expect("interrupt observed while the job ran");
        assert_eq!(seen.load(Ordering::Relaxed), 1);
        assert!(
            job_ms >= (JOB_MS - 100) as f64,
            "job must really run for its duration, took {job_ms:.0}ms"
        );
        eprintln!(
            "interrupt latency: {:.1}ms during a {:.0}ms blocking job",
            latency.as_secs_f64() * 1000.0,
            job_ms
        );
        assert!(
            latency.as_millis() < MAX_LATENCY_MS,
            "interrupt observed after {:.1}ms, expected < {MAX_LATENCY_MS}ms while a {JOB_MS}ms job runs",
            latency.as_secs_f64() * 1000.0
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cache_invalidation_increments_while_uia_job_runs() {
        let actuator = Arc::new(WinBackgroundActuator::new());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let job = tokio::spawn({
            let actuator = Arc::clone(&actuator);
            async move {
                run_uia_blocking(&actuator, move |_bg| {
                    let _ = started_tx.send(());
                    let _ = release_rx.recv();
                    Ok(())
                })
                .await
            }
        });
        tokio::task::spawn_blocking(move || {
            started_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("UIA job started")
        })
        .await
        .expect("startup wait joins");

        let before = actuator.invalidation_generation();
        let invalidator = {
            let actuator = Arc::clone(&actuator);
            tokio::task::spawn_blocking(move || {
                actuator.invalidate_cache();
                actuator.invalidation_generation()
            })
        };
        let after = tokio::time::timeout(Duration::from_millis(500), invalidator)
            .await
            .expect("invalidation must not wait for an in-flight UIA walk")
            .expect("invalidator joins");
        assert_eq!(after, before + 1, "generation increments mid-walk");

        let _ = release_tx.send(());
        job.await.expect("job joins").expect("UIA job succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn deferred_commands_survive_a_long_job_in_order() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiCommand>();
        let mut deferred: VecDeque<UiCommand> = VecDeque::new();

        cmd_tx
            .send(UiCommand::SendPrompt("first".into()))
            .expect("queue first");
        cmd_tx
            .send(UiCommand::SendPrompt("second".into()))
            .expect("queue second");

        let mut received: Vec<String> = Vec::new();
        for _ in 0..2 {
            let cmd = next_ui_command(&mut cmd_rx, &mut deferred)
                .await
                .expect("command available");
            match cmd {
                UiCommand::SendPrompt(text) => received.push(text),
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert_eq!(received, vec!["first".to_string(), "second".to_string()]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn read_lane_helper_serializes_jobs_and_reports_errors() {
        let lane = Arc::new(Semaphore::new(1));
        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let release_first = Arc::new(Notify::new());
        let first_started = Arc::new(Notify::new());
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let completed = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let mut jobs = Vec::new();
        for index in 0..2 {
            let lane = Arc::clone(&lane);
            let release_first = Arc::clone(&release_first);
            let started = Arc::clone(&first_started);
            let active = Arc::clone(&active);
            let max_active = Arc::clone(&max_active);
            let completed = Arc::clone(&completed);
            jobs.push(spawn_read_lane(
                lane,
                ui_tx.clone(),
                "test.read",
                async move {
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_active.fetch_max(now, Ordering::SeqCst);
                    if index == 0 {
                        started.notify_one();
                        release_first.notified().await;
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                    completed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            ));
            if index == 0 {
                // The second job may only compete once the first holds the permit;
                // two workers could otherwise start them in either order.
                first_started.notified().await;
            }
        }

        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(
            max_active.load(Ordering::SeqCst),
            1,
            "read lane must allow only one job at a time"
        );
        assert_eq!(
            completed.load(Ordering::SeqCst),
            0,
            "second job must wait for the permit"
        );
        release_first.notify_one();
        for job in jobs {
            job.await.expect("read lane task joins");
        }
        assert_eq!(completed.load(Ordering::SeqCst), 2);
        assert_eq!(max_active.load(Ordering::SeqCst), 1);

        spawn_read_lane(Arc::clone(&lane), ui_tx, "ocr.query", async {
            Err(anyhow!("boom"))
        })
        .await
        .expect("failing read lane task joins");
        match ui_rx.try_recv() {
            Ok(UiBridgeEvent::Log(message)) => {
                assert!(message.contains("ocr.query failed: boom"), "log: {message}")
            }
            _ => panic!("read lane failure must be logged to the UI"),
        }
    }
}

/// Settle and click verification must see changes shorter than one 4 FPS frame.
#[cfg(test)]
mod settle_sampling_tests {
    use super::*;
    use freefall_core::frame_gate::FrameGate;

    const W: u32 = 64;
    const H: u32 = 64;
    const CHANGE_FROM_MS: f64 = 300.0;
    const CHANGE_TO_MS: f64 = 360.0;

    fn pixels_at(t_ms: f64) -> Vec<u8> {
        let value = if (CHANGE_FROM_MS..CHANGE_TO_MS).contains(&t_ms) {
            255
        } else {
            0
        };
        vec![value; (W as usize) * (H as usize) * 4]
    }

    /// One capture tick the way `spawn_capture_thread` drives it: sample, then
    /// let the gate decide whether the change goes on the wire.
    fn tick(gate: &mut FrameGate, urgent: bool, t_ms: f64, pixels: &[u8]) -> bool {
        let emitted = if urgent {
            gate.evaluate_unthrottled(pixels, W, H, t_ms / 1000.0)
        } else {
            gate.evaluate(pixels, W, H, t_ms / 1000.0, true)
        };
        matches!(emitted, Some(Some(_)))
    }

    fn gate_sent_something(urgent: bool) -> bool {
        let period_ms = if urgent { 25.0 } else { 250.0 };
        let mut gate = FrameGate::new(4.0, 1.0);
        let mut t = 0.0;
        let mut emitted = false;
        while t <= 600.0 {
            if tick(&mut gate, urgent, t, &pixels_at(t)) {
                emitted = true;
            }
            t += period_ms;
        }
        emitted
    }

    fn ticks_inside_change_window(urgent: bool) -> Vec<f64> {
        let period_ms = if urgent { 25.0 } else { 250.0 };
        let mut gate = FrameGate::new(4.0, 1.0);
        let mut inside = Vec::new();
        let mut t = 0.0;
        while t <= 600.0 {
            let in_window = (CHANGE_FROM_MS..CHANGE_TO_MS).contains(&t);
            if in_window && tick(&mut gate, urgent, t, &pixels_at(t)) {
                inside.push(t);
            }
            t += period_ms;
        }
        // The gate must still emit the surrounding frames, otherwise the sampling
        // loop above proves nothing.
        assert!(gate_sent_something(urgent), "gate emitted no frame at all");
        inside
    }

    #[test]
    fn capture_tick_period_shortens_only_while_waiting() {
        assert_eq!(
            capture_tick_period(false, Duration::from_millis(250)),
            Duration::from_millis(250)
        );
        let urgent = capture_tick_period(true, Duration::from_millis(250));
        assert_eq!(urgent, Duration::from_millis(URGENT_CAPTURE_PERIOD_MS));
        assert!(urgent >= Duration::from_millis(20) && urgent <= Duration::from_millis(33));
        // A 30 FPS capture is already faster than the urgent tick.
        assert_eq!(
            capture_tick_period(true, Duration::from_millis(33)),
            Duration::from_millis(URGENT_CAPTURE_PERIOD_MS)
        );
    }

    /// A 60 ms change falls between two 250 ms frames and is dropped; the 25 ms
    /// sampling a settle wait or click verification turns on keeps it.
    #[test]
    fn sixty_millisecond_change_is_missed_at_4_fps_and_seen_while_waiting() {
        let baseline = ticks_inside_change_window(false);
        assert!(
            baseline.is_empty(),
            "4 FPS sampling is expected to miss the 60ms change, saw {baseline:?}"
        );
        let waiting = ticks_inside_change_window(true);
        assert!(
            !waiting.is_empty(),
            "urgent sampling must see the 60ms change"
        );
    }

    /// A change that just ended must not be reported as settled before the whole
    /// quiet window elapsed.
    #[test]
    fn settled_is_not_reported_before_the_quiet_window_elapsed() {
        let mut tracker =
            SettleTracker::with_timings(SETTLE_QUIET_MS, SETTLE_NO_CHANGE_EARLY_MS, SETTLE_MAX_MS);
        assert_eq!(tracker.update(30, true), SettleOutcome::Waiting);
        assert_eq!(tracker.update(60, true), SettleOutcome::Waiting);
        // The last change was at 60 ms, so the quiet window runs until 180 ms.
        assert_eq!(tracker.update(150, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(179, false), SettleOutcome::Waiting);
        assert_eq!(tracker.update(181, false), SettleOutcome::Settled);
    }

    #[test]
    fn caret_noise_is_suppressed_while_small_real_rects_and_pending_survive() {
        let mut gate = FrameGate::new(4.0, 1.0);
        let baseline = vec![40u8; (W as usize) * (H as usize) * 4];
        let first = gate.evaluate_unthrottled(&baseline, W, H, 0.0);
        assert!(matches!(first, Some(Some(_))), "first frame establishes reference");

        // Blinking caret: 1 px column at x=31 falls between the 4 px grid samples.
        let mut caret = baseline.clone();
        for y in 10..30usize {
            let idx = (y * (W as usize) + 31) * 4;
            caret[idx] = 220;
            caret[idx + 1] = 220;
            caret[idx + 2] = 220;
        }
        let gate_result = gate.evaluate_unthrottled(&caret, W, H, 0.025);
        assert_eq!(gate_result, None, "1 px caret must not trip the sampled grid");
        assert_eq!(
            filter_os_changed_rect(Some([31, 10, 1, 20]), gate_result, W, H),
            None
        );
        assert_eq!(
            filter_os_changed_rect(Some([31, 10, 1, 20]), Some(None), W, H),
            Some(None),
            "heartbeat suppresses caret dirty-rect noise but still sends the frame"
        );

        // Marching-ant strip across the selection border: 1 px tall.
        let marching_ant = Some([4, 4, 56, 1]);
        assert_eq!(
            filter_os_changed_rect(marching_ant, None, W, H),
            None
        );
        // Any non-caret rect is real, even when the 4 px grid missed it: no
        // 1600 px^2 area cutoff and no urgency requirement.
        let small10 = Some([10, 10, 10, 10]);
        let small20 = Some([10, 10, 20, 20]);
        let thirty = Some([10, 10, 30, 30]);
        assert_eq!(filter_os_changed_rect(small10, None, W, H), Some(small10));
        assert_eq!(filter_os_changed_rect(small20, None, W, H), Some(small20));
        assert_eq!(filter_os_changed_rect(thirty, None, W, H), Some(thirty));

        // A real sampled change keeps the OS dirty rect precision.
        let changed = Some([10, 12, 20, 16]);
        assert_eq!(
            filter_os_changed_rect(changed, Some(Some([0, 0, W as i32, H as i32])), W, H),
            Some(changed)
        );
        // Without an OS rect the gate bounding box is used.
        assert_eq!(
            filter_os_changed_rect(None, Some(Some([4, 8, 20, 16])), W, H),
            Some(Some([4, 8, 20, 16]))
        );
        // Heartbeat (gate Some(None)) preserves the outer frame.
        assert_eq!(
            filter_os_changed_rect(changed, Some(None), W, H),
            Some(changed)
        );
        // Substantial OS dirty rect survives even when the grid missed it.
        let large = Some([8, 8, 40, 40]);
        assert_eq!(filter_os_changed_rect(large, None, W, H), Some(large));

        // Pending dirty rects survive filter suppression and union across ticks;
        // a frame-size change drops the stale coordinate space.
        let mut pending = None;
        pending = accumulate_pending_os_rect(pending, Some([31, 10, 1, 20]), false);
        assert_eq!(pending, Some([31, 10, 1, 20]));
        assert_eq!(
            filter_os_changed_rect(pending, gate_result, W, H),
            None,
            "caret noise leaves the pending rect for the next tick"
        );
        pending = accumulate_pending_os_rect(pending, small20, false);
        assert_eq!(pending, Some([10, 10, 22, 20]));
        assert_eq!(
            filter_os_changed_rect(pending, None, W, H),
            Some(pending),
            "the unioned pending rect is published once it is non-caret"
        );
        assert_eq!(
            accumulate_pending_os_rect(Some([1, 1, 5, 5]), Some([2, 2, 10, 10]), true),
            Some([2, 2, 10, 10]),
            "frame-size change clears the old pending geometry"
        );
        assert_eq!(accumulate_pending_os_rect(Some([1, 1, 5, 5]), None, true), None);
    }

    #[test]
    fn real_checkbox_toggle_still_emits_small_dirty_rect() {
        let mut gate = FrameGate::new(4.0, 1.0);
        let mut pixels = vec![20u8; (W as usize) * (H as usize) * 4];
        let first = gate.evaluate_unthrottled(&pixels, W, H, 0.0);
        let os_rect = Some([16, 16, 12, 12]);
        assert_eq!(
            filter_os_changed_rect(os_rect, first, W, H),
            Some(os_rect)
        );

        // 12x12 checkbox toggle aligned to the 4 px sampling grid.
        for y in 16..28usize {
            for x in 16..28usize {
                let idx = (y * (W as usize) + x) * 4;
                pixels[idx] = 220;
                pixels[idx + 1] = 220;
                pixels[idx + 2] = 220;
            }
        }
        let second = gate.evaluate_unthrottled(&pixels, W, H, 0.025);
        assert!(
            matches!(second, Some(Some(_))),
            "12x12 checkbox change must trip the pixel gate"
        );
        assert_eq!(
            filter_os_changed_rect(os_rect, second, W, H),
            Some(os_rect),
            "real small UI change keeps its OS dirty rect"
        );
    }

    #[test]
    fn window_scoped_capture_maps_drive_clicks_into_window_rect_not_full_display() {
        let display_fallback = DisplayMapping {
            display_id: 1,
            origin_x: 0.0,
            origin_y: 0.0,
            width_pt: 1536.0,
            height_pt: 960.0,
            scale: 1.25,
            shot_w: 1024,
            shot_h: 640,
        };
        let win_rect = [240, 126, 1440, 900];
        let mapping = mapping_for_captured_frame(1, Some(win_rect), display_fallback, 1024, 640);

        // Top-left of window-captured frame must land at window origin (240, 126), not display (0, 0).
        let (tl_x, tl_y) = mapping.to_physical_px(0.0, 0.0);
        assert!((tl_x - 241).abs() <= 2, "expected ~240, got {tl_x}");
        assert!((tl_y - 127).abs() <= 2, "expected ~126, got {tl_y}");

        // Center of 1024x640 frame must land at window center (240 + 720 = 960, 126 + 450 = 576).
        let (cx, cy) = mapping.to_physical_px(512.0, 320.0);
        assert!((cx - 960).abs() <= 2, "expected ~960, got {cx}");
        assert!((cy - 576).abs() <= 2, "expected ~576, got {cy}");

        // Full-display capture (screen_rect = None) retains display mapping.
        let full_mapping = mapping_for_captured_frame(1, None, display_fallback, 1024, 640);
        let (fx, fy) = full_mapping.to_physical_px(512.0, 320.0);
        assert!((fx - 960).abs() <= 2, "expected ~960, got {fx}");
        assert!((fy - 600).abs() <= 2, "expected ~600, got {fy}");
    }

    #[test]
    fn ax_query_scales_physical_uia_boxes_into_frame_space_and_roundtrips_drive_click() {
        let mut el = AxElement {
            id: "e1".into(),
            role: "Button".into(),
            title: "Als Tabelle formatieren".into(),
            description: String::new(),
            value: String::new(),
            state: None,
            x: 914,
            y: 134,
            w: 60,
            h: 48,
            patterns: vec!["invoke".into()],
            enabled: Some(true),
            is_password: None,
            occluded: None,
        };
        let win_rect = [240, 126, 1440, 900];
        let full_screen = [0, 0, 1920, 1200];

        // Case 1: full-display capture (1920x1200 -> 1024x640) with centered Excel window.
        let mut full_els = vec![el.clone()];
        scale_ax_elements_to_frame(&mut full_els, win_rect, full_screen, 1024, 640);
        let full_cx = full_els[0].x + full_els[0].w / 2;
        let full_cy = full_els[0].y + full_els[0].h / 2;
        let full_mapping = DisplayMapping {
            display_id: 1,
            origin_x: 0.0,
            origin_y: 0.0,
            width_pt: 1536.0,
            height_pt: 960.0,
            scale: 1.25,
            shot_w: 1024,
            shot_h: 640,
        };
        let (phys_x, phys_y) = full_mapping.to_physical_px(f64::from(full_cx), f64::from(full_cy));
        let expected_phys_x = win_rect[0] + el.x + el.w / 2;
        let expected_phys_y = win_rect[1] + el.y + el.h / 2;
        assert!((phys_x - expected_phys_x).abs() <= 3, "full roundtrip x: {phys_x} vs {expected_phys_x}");
        assert!((phys_y - expected_phys_y).abs() <= 3, "full roundtrip y: {phys_y} vs {expected_phys_y}");

        // Case 2: window-scoped capture (1920x1140 -> 1024x608) scales by 1024/1920 = 0.5333.
        let xl_rect = [0, 0, 1920, 1140];
        scale_ax_elements_to_frame(std::slice::from_mut(&mut el), xl_rect, xl_rect, 1024, 608);
        assert!((el.x - 487).abs() <= 1, "expected ~487, got {}", el.x);
        assert!((el.y - 71).abs() <= 1, "expected ~71, got {}", el.y);
        assert!((el.w - 32).abs() <= 1, "expected ~32, got {}", el.w);
        assert!((el.h - 26).abs() <= 1, "expected ~26, got {}", el.h);
    }

    #[test]
    fn capture_target_for_mode_keeps_dxgi_in_drive_and_window_in_background() {
        assert_eq!(capture_target_for_mode("drive", Some("excel.exe")), None);
        assert_eq!(
            capture_target_for_mode("background", Some(" excel.exe ")),
            Some("excel.exe".to_string())
        );
        assert_eq!(capture_target_for_mode("background", Some("   ")), None);
        assert_eq!(
            capture_target_for_mode("dry-run", Some("notepad.exe")),
            Some("notepad.exe".to_string())
        );
    }

    #[test]
    fn should_normalize_on_focus_never_touches_existing_visible_windows() {
        assert!(
            !should_normalize_on_focus(false),
            "focus must NEVER move or resize an existing visible user window"
        );
        assert!(
            should_normalize_on_focus(true),
            "only a window Freefall parked off-screen may be normalized on focus"
        );
    }

    #[test]
    fn preferred_launched_hwnd_survives_launching_another_app_in_between() {
        let window = |id: u64, exe: &str| WindowSummary {
            id,
            pid: id as u32,
            exe: exe.into(),
            title: "Untitled".into(),
            rect: [0, 0, 1200, 800],
        };
        let windows = vec![
            window(10, "mspaint.exe"),
            window(20, "mspaint.exe"),
            window(30, "winword.exe"),
        ];
        // Paint 20, then Word 30, then Paint 40, which the user closed again.
        let launched = [
            LaunchedWindow {
                hwnd: 20,
                pid: 20,
            },
            LaunchedWindow {
                hwnd: 30,
                pid: 30,
            },
            LaunchedWindow {
                hwnd: 40,
                pid: 40,
            },
        ];
        assert_eq!(preferred_launched_hwnd("Paint", &windows, &launched), Some(20));
        assert_eq!(preferred_launched_hwnd("winword", &windows, &launched), Some(30));
        // Apps Freefall did not launch have no preferred window.
        assert_eq!(preferred_launched_hwnd("excel", &windows, &launched), None);

        // HWND 20 was closed and recycled by another process: it must neither
        // be preferred nor survive pruning.
        let recycled_windows = vec![
            WindowSummary {
                id: 20,
                pid: 999,
                exe: "mspaint.exe".into(),
                title: "Untitled".into(),
                rect: [0, 0, 1200, 800],
            },
            window(10, "mspaint.exe"),
        ];
        let mut to_prune = launched.to_vec();
        prune_launched_hwnds(&recycled_windows, &mut to_prune);
        assert!(to_prune.is_empty(), "recycled HWND with a different PID must be pruned");
        assert_eq!(
            preferred_launched_hwnd("Paint", &recycled_windows, &launched),
            None,
            "a recycled HWND must never hijack the launched-window preference"
        );
    }

    #[test]
    fn window_show_ops_are_recognized_and_never_unpark_in_background_mode() {
        assert_eq!(WindowShowOp::parse("maximize"), Some(WindowShowOp::Maximize));
        assert_eq!(WindowShowOp::parse("restore"), Some(WindowShowOp::Restore));
        assert_eq!(WindowShowOp::parse("minimize"), None);

        assert_eq!(plan_window_show("drive", false), WindowShowPlan::Show);
        assert_eq!(plan_window_show("background", false), WindowShowPlan::Show);
        assert_eq!(plan_window_show("drive", true), WindowShowPlan::UnparkThenShow);
        assert_eq!(plan_window_show("background", true), WindowShowPlan::KeepParked);
    }

    #[test]
    fn auto_follow_display_id_switches_only_when_window_is_on_another_monitor() {
        let displays = vec![
            DisplayInfo {
                id: 1,
                width_pt: 1536.0,
                height_pt: 960.0,
                scale: 1.25,
                origin: [0.0, 0.0],
            },
            DisplayInfo {
                id: 3,
                width_pt: 2560.0,
                height_pt: 1440.0,
                scale: 1.0,
                origin: [-2560.0, -949.0],
            },
        ];
        assert_eq!(
            auto_follow_display_id([-2560, -949, 2560, 1440], &displays, 1),
            Some(3)
        );
        assert_eq!(
            auto_follow_display_id([-2560, -949, 2560, 1440], &displays, 3),
            None
        );
        assert_eq!(
            auto_follow_display_id([100, 100, 1200, 800], &displays, 1),
            None
        );
    }

    #[test]
    fn set_target_auto_follow_switches_to_target_window_display_only_when_different() {
        let displays = vec![
            DisplayInfo {
                id: 1,
                width_pt: 2560.0,
                height_pt: 1440.0,
                scale: 1.0,
                origin: [0.0, 0.0],
            },
            DisplayInfo {
                id: 2,
                width_pt: 2160.0,
                height_pt: 3768.0,
                scale: 1.0,
                origin: [-4720.0, -2264.0],
            },
        ];
        let active = &displays[0];
        let settings_on_display2 = WindowSummary {
            id: 10,
            pid: 100,
            exe: "SystemSettings.exe".into(),
            title: "Einstellungen".into(),
            rect: [-4720, -2264, 2160, 3768],
        };
        let windows = [settings_on_display2];
        let (window, display_id, display_switched) =
            plan_set_target_auto_follow("Einstellungen", &windows, &[], &displays, active)
                .expect("target window must match");
        assert_eq!(window.rect, [-4720, -2264, 2160, 3768]);
        assert_eq!(display_id, 2);
        assert!(display_switched, "target on Display 2 must switch capture");

        let notepad_on_display1 = WindowSummary {
            id: 11,
            pid: 101,
            exe: "notepad.exe".into(),
            title: "Notes".into(),
            rect: [100, 100, 1200, 800],
        };
        // An older twin on the active display outranks this window on its own,
        // but the one launched in this session is the one the agent works in.
        let launched_on_display2 = WindowSummary {
            id: 12,
            pid: 102,
            rect: [-4000, -1000, 1200, 800],
            ..notepad_on_display1.clone()
        };
        let windows = [notepad_on_display1, launched_on_display2];
        let (window, display_id, display_switched) =
            plan_set_target_auto_follow("notepad.exe", &windows, &[], &displays, active)
                .expect("target window must match");
        assert_eq!((window.id, display_id), (11, 1));
        assert!(!display_switched, "target on active Display 1 must not switch");

        let launched = [LaunchedWindow { hwnd: 12, pid: 102 }];
        let (window, display_id, display_switched) =
            plan_set_target_auto_follow("notepad.exe", &windows, &launched, &displays, active)
                .expect("target window must match");
        assert_eq!((window.id, display_id), (12, 2));
        assert!(display_switched, "the launched window's display must be followed");

        assert!(
            plan_set_target_auto_follow("missing-app", &[], &[], &displays, active).is_none(),
            "unmatched target must leave display untouched"
        );
    }

    #[test]
    fn negative_origin_display3_uia_boxes_project_cleanly_into_frame_space() {
        let display_rect = [-2560, -949, 2560, 1440];
        let win_rect = display_rect;
        let (shot_w, shot_h) = (1024u32, 576u32);
        let original = AxElement {
            id: "e1".into(),
            role: "Button".into(),
            title: "Save".into(),
            description: String::new(),
            value: String::new(),
            state: None,
            x: 914,
            y: 134,
            w: 60,
            h: 48,
            patterns: vec!["invoke".into()],
            enabled: Some(true),
            is_password: None,
            occluded: None,
        };
        let mut el = original.clone();
        scale_ax_elements_to_frame(
            std::slice::from_mut(&mut el),
            win_rect,
            display_rect,
            shot_w,
            shot_h,
        );
        assert_eq!(el.x, 366);
        assert_eq!(el.y, 54);
        assert_eq!(el.w, 24);
        assert_eq!(el.h, 19);
        assert!(el.x >= 0 && el.y >= 0);
        assert!(el.x + el.w <= shot_w as i32 && el.y + el.h <= shot_h as i32);

        let fallback = DisplayMapping {
            display_id: 3,
            origin_x: -2560.0,
            origin_y: -949.0,
            width_pt: 2560.0,
            height_pt: 1440.0,
            scale: 1.0,
            shot_w,
            shot_h,
        };
        let mapping = mapping_for_captured_frame(3, Some(display_rect), fallback, shot_w, shot_h);
        let cx = el.x + el.w / 2;
        let cy = el.y + el.h / 2;
        let (phys_x, phys_y) = mapping.to_physical_px(f64::from(cx), f64::from(cy));
        let expected_x = win_rect[0] + original.x + original.w / 2;
        let expected_y = win_rect[1] + original.y + original.h / 2;
        assert!(
            (phys_x - expected_x).abs() <= 3,
            "negative-origin roundtrip x: {phys_x} vs {expected_x}"
        );
        assert!(
            (phys_y - expected_y).abs() <= 3,
            "negative-origin roundtrip y: {phys_y} vs {expected_y}"
        );

        let full_mapping = mapping_for_captured_frame(3, None, fallback, shot_w, shot_h);
        let (full_x, full_y) = full_mapping.to_physical_px(f64::from(cx), f64::from(cy));
        assert!(
            (full_x - expected_x).abs() <= 3,
            "full-display negative-origin roundtrip x: {full_x} vs {expected_x}"
        );
        assert!(
            (full_y - expected_y).abs() <= 3,
            "full-display negative-origin roundtrip y: {full_y} vs {expected_y}"
        );

        let abs_box = AxTargetBox::new(win_rect, original.x, original.y, original.w, original.h);
        assert_eq!(
            abs_box.center(),
            ScreenPoint {
                x: expected_x,
                y: expected_y
            }
        );
    }
}

#[cfg(test)]
mod headless_drive_ux_tests {
    use super::*;

    #[test]
    fn headless_drive_border_label_state_machine_matches_active_and_inactive_labels() {
        for active in [
            "Acting",
            "Working",
            "Clicking",
            "Typing",
            "Executing",
            "Driving",
            "Acting · click",
        ] {
            assert!(
                is_headless_drive_border_active(active),
                "expected active drive border for label {active:?}"
            );
        }
        for inactive in [
            "",
            "Listening",
            "Paused",
            "Idle",
            "Stopped",
            "Waiting for you",
            "Disconnected",
            "Offline",
            "Thinking",
            "Error",
            "Landed",
            "Listening · Mic",
        ] {
            assert!(
                !is_headless_drive_border_active(inactive),
                "expected inactive drive border for label {inactive:?}"
            );
        }
    }

    #[test]
    fn drive_prompt_gate_prompts_once_refuses_cancel_and_reprompts_after_pause() {
        let mut gate = DrivePromptGate::new(true);
        let mut prompt_calls = 0usize;

        // First Drive action: user cancels -> refuses execution and stays unapproved.
        assert!(gate.needs_prompt());
        let first = gate.evaluate(|| {
            prompt_calls += 1;
            false
        });
        assert_eq!(first, DrivePromptDecision::Cancelled);
        assert_eq!(prompt_calls, 1);
        assert!(gate.needs_prompt());

        // Retry after cancel: prompts again; user approves -> proceeds.
        let second = gate.evaluate(|| {
            prompt_calls += 1;
            true
        });
        assert_eq!(second, DrivePromptDecision::Approved);
        assert_eq!(prompt_calls, 2);
        assert!(!gate.needs_prompt());

        // Subsequent Drive action mid-burst: proceeds without re-prompting.
        let mid_burst = gate.evaluate(|| {
            prompt_calls += 1;
            panic!("must not re-prompt once approved in the active run");
        });
        assert_eq!(mid_burst, DrivePromptDecision::Proceed);
        assert_eq!(prompt_calls, 2);

        // After a Paused interruption, gate resets and prompts again before resuming.
        gate.reset_on_pause();
        assert!(gate.needs_prompt());
        let after_pause = gate.evaluate(|| {
            prompt_calls += 1;
            true
        });
        assert_eq!(after_pause, DrivePromptDecision::Approved);
        assert_eq!(prompt_calls, 3);
    }

    #[test]
    fn drive_prompt_gate_disabled_skips_prompt_completely() {
        let mut gate = DrivePromptGate::new(false);
        assert!(!gate.is_enabled());
        assert!(!gate.needs_prompt());
        let decision = gate.evaluate(|| panic!("disabled gate must never prompt"));
        assert_eq!(decision, DrivePromptDecision::Proceed);
        gate.reset_on_pause();
        assert!(!gate.needs_prompt());
    }

    #[test]
    fn batch_requires_drive_input_respects_mode_consent_and_command_kind() {
        let mk = |line: &str, mode: Option<&str>| RemoteCommand {
            cmd_id: "c1".into(),
            line: line.into(),
            target: None,
            mode: mode.map(str::to_string),
            seq: None,
            frame_seq: None,
        };
        let click = vec![mk("click 100 200", None)];
        let wait_only = vec![mk("wait 200", None), mk("expect window \"Notepad\"", None)];

        assert!(batch_requires_drive_input(&click, "drive", true));
        assert!(!batch_requires_drive_input(&click, "drive", false));
        assert!(!batch_requires_drive_input(&click, "dry-run", true));
        assert!(!batch_requires_drive_input(&click, "background", true));
        assert!(!batch_requires_drive_input(&wait_only, "drive", true));
        assert!(batch_requires_drive_input(
            &[mk("type \"hello\"", Some("drive"))],
            "background",
            true
        ));
    }

    #[test]
    fn user_input_suppression_blocks_mouse_click_during_grace_but_keeps_escape() {
        let click = InputInterrupt::UserInput {
            kind: "mouse".into(),
        };
        assert_eq!(
            effective_interrupt_scope(&click, "drive", true, true),
            None,
            "popup OK click and grace window must not trigger user-input interrupt"
        );
        assert_eq!(
            effective_interrupt_scope(&click, "drive", true, false),
            Some("user-input")
        );
        assert_eq!(
            effective_interrupt_scope(&InputInterrupt::Escape, "drive", true, true),
            Some("escape"),
            "Escape must still cancel immediately during grace window"
        );
    }

    #[tokio::test]
    async fn wait_drive_prompt_grace_suppresses_user_input_and_aborts_on_escape() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        tx.send(InputInterrupt::UserInput {
            kind: "mouse".into(),
        })
        .unwrap();
        let aborted =
            wait_drive_prompt_grace(Instant::now() + Duration::from_millis(30), &mut rx).await;
        assert!(!aborted, "UserInput during grace must be suppressed");
        assert!(rx.try_recv().is_err(), "suppressed UserInput must be drained");

        tx.send(InputInterrupt::Escape).unwrap();
        let aborted_esc =
            wait_drive_prompt_grace(Instant::now() + Duration::from_millis(200), &mut rx).await;
        assert!(aborted_esc, "Escape during grace must abort immediately");
    }

    #[test]
    fn drive_visual_state_stays_continuous_between_batches_and_clears_on_pause_or_interrupt() {
        // With pre-drive prompt enabled: border/cursor stay OFF on connect & while waiting.
        let mut prompted = DriveVisualState::new(true);
        assert!(!prompted.on_connected());
        assert!(!prompted.on_label("Listening"));
        assert!(!prompted.on_label("Waiting for you"));

        // Approving Drive activates continuous indicators, which survive inter-batch Listening/Thinking.
        assert!(prompted.on_label("Acting"));
        assert!(prompted.on_label("Listening"));
        assert!(prompted.on_label("Thinking"));
        assert!(prompted.is_drive_active());

        // Interrupt immediately turns indicators OFF and they stay OFF on Listening until re-approved.
        assert!(!prompted.on_log("Interrupt: user-input"));
        assert!(!prompted.on_label("Listening"));

        // Pointer feedback activates again; Paused/Waiting/Stopped/Error/Disconnected all clear it.
        for stop_label in ["Paused", "Waiting for you", "Stopped", "Error", "Disconnected"] {
            assert!(prompted.on_pointer_activity());
            assert!(
                !prompted.on_label(stop_label),
                "label {stop_label:?} must turn Drive visuals OFF"
            );
        }

        // Without pre-drive prompt: activates immediately on connect and clears on disconnect/error.
        let mut immediate = DriveVisualState::new(false);
        assert!(immediate.on_connected());
        assert!(immediate.on_label("Listening"));
        assert!(!immediate.on_error());
        assert!(immediate.on_label("Working"));
        assert!(!immediate.on_disconnected());
    }

    #[test]
    fn should_maximize_launch_defaults_on_for_foreground_and_off_for_background() {
        assert!(should_maximize_launch(true, None));
        assert!(should_maximize_launch(true, Some(true)));
        assert!(!should_maximize_launch(true, Some(false)));
        assert!(!should_maximize_launch(false, None));
        assert!(!should_maximize_launch(false, Some(true)));
    }

    #[test]
    fn window_op_requires_drive_prompt_gates_every_foreground_op_only() {
        assert!(window_op_requires_drive_prompt("launch", "drive", false));
        assert!(window_op_requires_drive_prompt("launch", "drive", true));
        assert!(window_op_requires_drive_prompt("focus", "drive", false));
        assert!(window_op_requires_drive_prompt("focus", "drive", true));
        assert!(window_op_requires_drive_prompt("maximize", "drive", false));
        assert!(window_op_requires_drive_prompt("restore", "drive", false));

        assert!(!window_op_requires_drive_prompt("list", "drive", false));
        assert!(!window_op_requires_drive_prompt("set_target", "drive", false));
        assert!(!window_op_requires_drive_prompt("set_display", "drive", false));

        for mode in ["dry-run", "background"] {
            assert!(!window_op_requires_drive_prompt("launch", mode, false));
            assert!(!window_op_requires_drive_prompt("launch", mode, true));
            assert!(!window_op_requires_drive_prompt("focus", mode, false));
            assert!(!window_op_requires_drive_prompt("maximize", mode, false));
            assert!(!window_op_requires_drive_prompt("list", mode, false));
        }
    }

    #[test]
    fn drive_prompt_gate_approved_on_launch_proceeds_on_subsequent_act_batch() {
        let mut gate = DrivePromptGate::new(true);
        let mut prompt_calls = 0usize;

        // First visible Drive launch: user cancels -> stays unapproved.
        assert!(window_op_requires_drive_prompt("launch", "drive", false));
        let cancelled = gate.evaluate(|| {
            prompt_calls += 1;
            false
        });
        assert_eq!(cancelled, DrivePromptDecision::Cancelled);
        assert_eq!(prompt_calls, 1);
        assert!(gate.needs_prompt());

        // Retry launch: user approves -> gate becomes approved for this burst.
        let launch_decision = gate.evaluate(|| {
            prompt_calls += 1;
            true
        });
        assert_eq!(launch_decision, DrivePromptDecision::Approved);
        assert_eq!(prompt_calls, 2);
        assert!(!gate.needs_prompt());

        // Subsequent live Drive `act` batch proceeds immediately with zero second popup.
        let click_batch = vec![RemoteCommand {
            cmd_id: "c1".into(),
            line: "click 100 200".into(),
            target: None,
            mode: None,
            seq: None,
            frame_seq: None,
        }];
        assert!(batch_requires_drive_input(&click_batch, "drive", true));
        let act_decision = gate.evaluate(|| {
            prompt_calls += 1;
            panic!("act batch after approved launch must not re-prompt");
        });
        assert_eq!(act_decision, DrivePromptDecision::Proceed);
        assert_eq!(prompt_calls, 2);

        // Subsequent focus in the same burst also proceeds without re-prompting.
        assert!(window_op_requires_drive_prompt("focus", "drive", false));
        let focus_decision = gate.evaluate(|| {
            prompt_calls += 1;
            panic!("focus after approved launch must not re-prompt");
        });
        assert_eq!(focus_decision, DrivePromptDecision::Proceed);
        assert_eq!(prompt_calls, 2);
    }
}

#[cfg(test)]
#[path = "settle_race_tests.rs"]
mod settle_race_tests;
