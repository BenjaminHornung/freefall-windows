use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use freefall_core::client::{unix_ts_now, InboundEvent, SessionClient};
use freefall_core::commands::{parse_command_line, ParsedCommand};
use freefall_core::frame_gate::FrameGate;
use freefall_core::mapping::DisplayMapping;
use freefall_core::media::HEADER_LEN;
use freefall_core::protocol::{
    AxActResultData, AxResultData, BrainEvent, ClipboardResultData, CommandResultItem, DisplayInfo,
    MediaFrameMetaData, OcrResultData, SessionCreateData, WindowOpResultData, WorkspaceResultData,
};
use freefall_core::safety::{HeldTracker, InputInterrupt, PendingConfirm};
use freefall_core::traits::{
    AxProvider, BackgroundActuator, CaptureTick, Capturer, CredentialStore, InputActuator,
    KeepAwakeGuard, KeepAwakeProvider, PixelFormat,
};
use freefall_win_sys::capture::{downscale_4ch_max_edge, encode_jpeg_append, WinCapturer};
use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
use freefall_win_sys::hooks::start_interrupt_hooks;
use freefall_win_sys::input_bg::{WinBackgroundActuator, WindowEventWatcher};
use freefall_win_sys::input_drive::{read_clipboard_text, write_clipboard_text, WinDriveActuator};
use freefall_win_sys::ocr::OcrWorker;
use freefall_win_sys::window_find::{focus_window, launch_app, list_visible_windows};
use freefall_win_sys::{WinCredentialStore, WinKeepAwake};
use serde_json::json;
use tokio::sync::{mpsc, Notify};

pub const KNOWN_CREDENTIAL_KEYS: &[&str] = &[
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "FREEFALL_DEXTER_KEY",
];

const GHOST_CURSOR_TTL_MS: u64 = 2600;
const AX_INK_TTL_MS: u64 = 1200;

#[derive(Debug, Clone)]
pub struct SessionRunConfig {
    pub url: String,
    pub mode: String,
    pub drive_consent: bool,
    pub target_app: Option<String>,
    pub keep_awake: bool,
    pub fps: f64,
    pub max_edge: Option<u32>,
    pub initial_text: Option<String>,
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
    freefall_win_sys::workspace::handle_workspace_op_ex(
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
    serde_json::to_value(freefall_win_sys::workspace::detect_workspace_status()).unwrap_or_default()
}

fn workspace_op_triggers_capture(op: &str) -> bool {
    matches!(
        op.trim().to_ascii_lowercase().as_str(),
        "attach" | "launch" | "pip_open" | "pip_close" | "unpark" | "close"
    )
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
}

struct CapturedWireFrame {
    framed: Vec<u8>,
    meta: MediaFrameMetaData,
    shot_dims: (u32, u32),
    capture_ms: f64,
}

struct LastFrameForOcr {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    is_bgra: bool,
}

struct SharedCapture {
    ctrl: (Mutex<CaptureControl>, Condvar),
    latest_wire: Mutex<Option<CapturedWireFrame>>,
    latest_event: Mutex<Option<(String, String, String)>>,
    latest_raw_for_ocr: Mutex<Option<LastFrameForOcr>>,
    wire_notify: Notify,
    changed_seq: std::sync::atomic::AtomicU64,
    start_instant: Instant,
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
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.target_app = target;
            guard.trigger = true;
            cv.notify_all();
        }
    }

    fn set_display_id(&self, display_id: u32) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.display_id = display_id;
            guard.trigger = true;
            cv.notify_all();
        }
    }

    fn stop(&self) {
        let (lock, cv) = &self.ctrl;
        if let Ok(mut guard) = lock.lock() {
            guard.stop = true;
            cv.notify_all();
        }
    }
}

fn spawn_capture_thread(
    mut capturer: WinCapturer,
    shared: Arc<SharedCapture>,
    ocr: Arc<OcrWorker>,
    fps: f64,
    ocr_bg_enabled: bool,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("freefall-capture".into())
        .spawn(move || {
            let mut gate = FrameGate::new(fps.max(1.0), 1.0);
            let mut watcher = WindowEventWatcher::default();
            let mut scale_buf: Vec<u8> = Vec::new();
            let period = Duration::from_millis((1000.0 / fps.clamp(1.0, 15.0)).round() as u64);
            let mut first = true;

            loop {
                let (display_id, target_app, working, triggered) = {
                    let (lock, cv) = &shared.ctrl;
                    let mut guard = lock.lock().unwrap();
                    if !first && !guard.trigger && !guard.stop {
                        let (g, _) = cv.wait_timeout(guard, period).unwrap();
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
                    )
                };
                first = false;

                if let Some(ev) = watcher.poll(target_app.as_deref()) {
                    *shared.latest_event.lock().unwrap() = Some(ev);
                    shared.wire_notify.notify_one();
                }

                let t_cap = Instant::now();
                let offscreen_hwnd = if target_app.is_none() {
                    freefall_win_sys::workspace::active_offscreen_target_hwnd()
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
                let raw = match tick {
                    Ok(CaptureTick::Unchanged) => continue,
                    Ok(CaptureTick::Frame(raw)) => raw,
                    Err(_) => continue,
                };

                let ts = shared.start_instant.elapsed().as_secs_f64();
                let os_rect = raw.os_changed_rect;
                let changed_rect = if let Some(rect) = os_rect {
                    Some(Some(rect))
                } else {
                    gate.evaluate(&raw.pixels, raw.width, raw.height, ts, working || triggered)
                };

                if let Some(gate_rect) = changed_rect {
                    let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = capturer
                        .max_edge()
                        .and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
                    {
                        (scale_buf.as_slice(), nw, nh)
                    } else {
                        (raw.pixels.as_slice(), raw.width, raw.height)
                    };

                    let scaled_changed = gate_rect.map(|[cx, cy, cw, ch]| {
                        // DXGI GPU downscaler already emitted scaled dirty rects in output space.
                        if (send_w, send_h) == (raw.width, raw.height) {
                            [cx, cy, cw, ch]
                        } else {
                            let sx = send_w as f64 / raw.width.max(1) as f64;
                            let sy = send_h as f64 / raw.height.max(1) as f64;
                            [
                                (cx as f64 * sx).floor() as i32,
                                (cy as f64 * sy).floor() as i32,
                                ((cw as f64 * sx).ceil() as i32).max(1),
                                ((ch as f64 * sy).ceil() as i32).max(1),
                            ]
                        }
                    });

                    let is_bgra = raw.format == PixelFormat::Bgra;
                    if ocr_bg_enabled {
                        ocr.submit_frame(send_pixels, send_w, send_h, is_bgra, scaled_changed);
                    }
                    {
                        let mut slot = shared.latest_raw_for_ocr.lock().unwrap();
                        *slot = Some(LastFrameForOcr {
                            pixels: send_pixels.to_vec(),
                            width: send_w,
                            height: send_h,
                            is_bgra,
                        });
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
                        let capture_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
                        let wire = CapturedWireFrame {
                            framed,
                            meta: MediaFrameMetaData {
                                seq: 0,
                                display: Some(raw.display_id),
                                scale: Some(raw.scale),
                                changed_rect: scaled_changed,
                                region: raw.region,
                                windows: raw.windows,
                            },
                            shot_dims: (send_w, send_h),
                            capture_ms,
                        };
                        *shared.latest_wire.lock().unwrap() = Some(wire);
                        shared.changed_seq.fetch_add(1, Ordering::Release);
                        shared.wire_notify.notify_one();
                    }
                }
            }
        })
        .expect("spawn capture thread")
}

pub async fn run_client_session(
    mut config: SessionRunConfig,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
    mut cmd_rx: mpsc::UnboundedReceiver<UiCommand>,
) -> Result<()> {
    let _ = ensure_per_monitor_dpi_aware();
    let mut capturer = WinCapturer::with_max_edge(72, config.max_edge);
    let displays = capturer.displays()?;
    let desktop = capturer.virtual_desktop()?;
    let mut active_display: DisplayInfo = displays
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("no display"))?;

    let create = SessionCreateData {
        client: "freefall-win/0.2".into(),
        displays: displays.clone(),
        modes: vec!["dry-run".into(), "background".into(), "drive".into()],
        mode: config.mode.clone(),
        input_backend: "windows".into(),
        drive_consent: config.drive_consent,
        target_app: config.target_app.clone(),
        capabilities: Some(vec![
            "ax.query".into(),
            "ax.act".into(),
            "ocr.query".into(),
            "window.op".into(),
            "clipboard.op".into(),
            "workspace.vdd_pip".into(),
        ]),
    };

    let (handle, mut rx) = SessionClient::connect(&config.url, create).await?;
    let _ = ui_tx.send(UiBridgeEvent::Connected {
        session_id: handle.session_id.clone(),
        provider: handle.provider.clone(),
    });
    let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));
    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
        "Connected session {} (provider={}, decider={}, mode={})",
        handle.session_id, handle.provider, handle.decider, config.mode
    )));

    let mut drive_act = WinDriveActuator;
    let mut bg_act = WinBackgroundActuator::new();
    let keep_awake_provider = WinKeepAwake;
    let mut awake_guard: Option<Box<dyn KeepAwakeGuard>> = None;
    let mut held = HeldTracker::default();
    let working_flag = Arc::new(AtomicBool::new(false));
    let mut last_shot = (
        (active_display.width_pt * active_display.scale).round() as u32,
        (active_display.height_pt * active_display.scale).round() as u32,
    );
    let mut last_ax_targets: HashMap<String, AxTargetBox> = HashMap::new();
    let mut scale_buf: Vec<u8> = Vec::new();
    let (_hook_handle, mut interrupt_rx) = start_interrupt_hooks()?;

    let ocr_worker = Arc::new(OcrWorker::new());
    let ocr_bg_enabled = std::env::var("FREEFALL_OCR_BG").as_deref() != Ok("0");

    // Send initial frame immediately before handing WinCapturer to the dedicated capture thread.
    if let Ok(raw) = capturer.capture_raw(active_display.id, config.target_app.as_deref()) {
        let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = capturer
            .max_edge()
            .and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
        {
            (scale_buf.as_slice(), nw, nh)
        } else {
            (raw.pixels.as_slice(), raw.width, raw.height)
        };
        last_shot = (send_w, send_h);
        if ocr_bg_enabled {
            ocr_worker.submit_frame(
                send_pixels,
                send_w,
                send_h,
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
            capturer.quality(),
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

    let shared_cap = Arc::new(SharedCapture {
        ctrl: (
            Mutex::new(CaptureControl {
                display_id: active_display.id,
                target_app: config.target_app.clone(),
                working: false,
                trigger: false,
                stop: false,
            }),
            Condvar::new(),
        ),
        latest_wire: Mutex::new(None),
        latest_event: Mutex::new(None),
        latest_raw_for_ocr: Mutex::new(None),
        wire_notify: Notify::new(),
        changed_seq: std::sync::atomic::AtomicU64::new(0),
        start_instant: Instant::now(),
    });
    let _cap_thread = spawn_capture_thread(
        capturer,
        Arc::clone(&shared_cap),
        Arc::clone(&ocr_worker),
        config.fps,
        ocr_bg_enabled,
    );

    if let Some(prompt) = config.initial_text.as_deref() {
        if !prompt.trim().is_empty() {
            handle.send_text_task(prompt).await?;
        }
    }

    let mut last_cap_ms = 0.0f64;

    loop {
        tokio::select! {
            _ = shared_cap.wire_notify.notified() => {
                let win_ev = shared_cap.latest_event.lock().unwrap().take();
                if let Some((kind, title, exe)) = win_ev {
                    let _ = handle.send_window_event(&kind, &title, &exe).await;
                }
                let wire_ev = shared_cap.latest_wire.lock().unwrap().take();
                if let Some(wire) = wire_ev {
                    last_shot = wire.shot_dims;
                    last_cap_ms = wire.capture_ms;
                    let _ = ui_tx.send(UiBridgeEvent::Metrics(format!("cap {:.1}ms", last_cap_ms)));
                    let _ = handle.send_jpeg_framed(wire.framed, Some(wire.meta)).await;
                }
            }
            Some(intr) = interrupt_rx.recv() => {
                if working_flag.load(Ordering::Relaxed) || matches!(intr, InputInterrupt::Escape) {
                    let (keys, btns) = held.drain_all();
                    let _ = drive_act.release_all(&keys, &btns);
                    let _ = handle.send_client_state(&held.snapshot(), None).await;
                    let _ = handle.send_nack(intr.scope(), Vec::new()).await;
                    let _ = ui_tx.send(UiBridgeEvent::Log(format!("Interrupt: {}", intr.scope())));
                }
            }
            Some(ui_cmd) = cmd_rx.recv() => {
                match ui_cmd {
                    UiCommand::SendPrompt(text) => {
                        handle.send_text_task(&text).await?;
                    }
                    UiCommand::StopTask => {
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
                        let res = dispatch_workspace_op(
                            &op,
                            mode.as_deref(),
                            target.as_deref(),
                            None,
                            &[],
                            None,
                            width,
                            height,
                            offscreen,
                        );
                        let _ = ui_tx.send(UiBridgeEvent::Log(format_workspace_op_summary(&op, &res)));
                        if workspace_op_triggers_capture(&op) {
                            shared_cap.trigger_now();
                        }
                        let _ = ui_tx.send(UiBridgeEvent::WorkspaceStatus(workspace_status_value()));
                    }
                    UiCommand::Disconnect => {
                        let _ = handle.close().await;
                        break;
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
                            let mapping = DisplayMapping {
                                display_id: active_display.id,
                                origin_x: active_display.origin[0],
                                origin_y: active_display.origin[1],
                                width_pt: active_display.width_pt,
                                height_pt: active_display.height_pt,
                                scale: active_display.scale,
                                shot_w: last_shot.0.max(1),
                                shot_h: last_shot.1.max(1),
                            };
                            let mut results = Vec::with_capacity(cmds.len());
                            let mut any_input = false;
                            for cmd in cmds {
                                let mode = cmd.mode.as_deref().unwrap_or(&config.mode);
                                let _ = ui_tx.send(UiBridgeEvent::Log(format!("[{mode}] {}", cmd.line)));
                                let exec_res = match parse_command_line(&cmd.line) {
                                    Ok(parsed) => {
                                        held.observe(&parsed);
                                        let feedback = pointer_feedback_for_command(&parsed, &mapping);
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
                                        match &parsed {
                                            ParsedCommand::WaitChange { ms } => {
                                                let before = shared_cap.changed_seq.load(Ordering::Acquire);
                                                shared_cap.trigger_now();
                                                let deadline = Instant::now() + Duration::from_millis(*ms as u64);
                                                while shared_cap.changed_seq.load(Ordering::Acquire) == before
                                                    && Instant::now() < deadline
                                                {
                                                    let rem = deadline.saturating_duration_since(Instant::now());
                                                    let _ = tokio::time::timeout(
                                                        rem.min(Duration::from_millis(60)),
                                                        shared_cap.wire_notify.notified(),
                                                    )
                                                    .await;
                                                }
                                                let wire_ev = shared_cap.latest_wire.lock().unwrap().take();
                                                if let Some(wire) = wire_ev {
                                                    last_shot = wire.shot_dims;
                                                    last_cap_ms = wire.capture_ms;
                                                    let _ = ui_tx.send(UiBridgeEvent::Metrics(format!(
                                                        "cap {:.1}ms",
                                                        last_cap_ms
                                                    )));
                                                    let _ = handle.send_jpeg_framed(wire.framed, Some(wire.meta)).await;
                                                }
                                                Ok(())
                                            }
                                            ParsedCommand::WaitUi { text, ms } => {
                                                let deadline = Instant::now() + Duration::from_millis(*ms as u64);
                                                let mut matched = false;
                                                while Instant::now() < deadline {
                                                    if ocr_worker.contains_text(text) {
                                                        matched = true;
                                                        break;
                                                    }
                                                    if let Ok(snap) = bg_act.query(config.target_app.as_deref()) {
                                                        let q_low = text.to_ascii_lowercase();
                                                        if snap.elements.iter().any(|e| {
                                                            e.title.to_ascii_lowercase().contains(&q_low)
                                                                || e.value.to_ascii_lowercase().contains(&q_low)
                                                        }) {
                                                            matched = true;
                                                            break;
                                                        }
                                                    }
                                                    tokio::time::sleep(Duration::from_millis(60)).await;
                                                }
                                                if matched {
                                                    Ok(())
                                                } else {
                                                    Err(anyhow!("wait_ui timed out waiting for {:?}", text))
                                                }
                                            }
                                            _ => {
                                                any_input = true;
                                                match mode {
                                                    "dry-run" => Ok(()),
                                                    "background" => {
                                                        if let Some(target) = config.target_app.as_deref() {
                                                            bg_act.execute_background(&parsed, target, &mapping)
                                                        } else {
                                                            Err(anyhow!("background mode requires target_app"))
                                                        }
                                                    }
                                                    "drive" => {
                                                        if config.drive_consent {
                                                            drive_act.execute_drive(&parsed, &mapping, desktop)
                                                        } else {
                                                            Err(anyhow!("drive mode without explicit consent"))
                                                        }
                                                    }
                                                    other => Err(anyhow!("unknown mode {other:?}")),
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => Err(anyhow!("{e}")),
                                };
                                results.push(CommandResultItem {
                                    cmd_id: cmd.cmd_id,
                                    at: unix_ts_now(),
                                    ok: exec_res.is_ok(),
                                    error: exec_res.err().map(|e| e.to_string()).unwrap_or_default(),
                                });
                            }
                            let _ = handle.send_client_state(&held.snapshot(), None).await;
                            handle.send_command_results(results).await?;
                            if any_input {
                                shared_cap.trigger_now();
                            }
                        }
                        BrainEvent::AxQuery { query_id } => {
                            let snap = bg_act.query(config.target_app.as_deref()).unwrap_or_else(|_| {
                                freefall_core::traits::AxSnapshot {
                                    windows: Vec::new(),
                                    frame: None,
                                    elements: Vec::new(),
                                }
                            });
                            last_ax_targets.clear();
                            let win_origin = snap.windows.first().copied().unwrap_or([0, 0, 0, 0]);
                            for el in &snap.elements {
                                if !el.id.is_empty() {
                                    last_ax_targets.insert(
                                        el.id.clone(),
                                        AxTargetBox::new(win_origin, el.x, el.y, el.w, el.h),
                                    );
                                }
                            }
                            handle.send_ax_result(AxResultData {
                                query_id,
                                windows: snap.windows,
                                frame: snap.frame,
                                elements: snap.elements,
                            }).await?;
                        }
                        BrainEvent::AxAct { req_id, id, action, value } => {
                            let t0 = Instant::now();
                            let res = bg_act.act_element(&id, &action, value.as_deref());
                            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if res.is_ok() {
                                if let Some(target) = last_ax_targets.get(&id) {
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
                                    ok: res.is_ok(),
                                    error: res.err().map(|e| e.to_string()).unwrap_or_default(),
                                    elapsed_ms,
                                })
                                .await?;
                        }
                        BrainEvent::OcrQuery { query_id, query, rect } => {
                            let (frame, lines, elapsed_ms) = {
                                let fallback_guard = shared_cap.latest_raw_for_ocr.lock().unwrap();
                                let fallback_ref = fallback_guard
                                    .as_ref()
                                    .map(|f| (f.pixels.as_slice(), f.width, f.height, f.is_bgra));
                                ocr_worker
                                    .query(query.as_deref(), rect, fallback_ref)
                                    .unwrap_or((None, Vec::new(), 0.0))
                            };
                            handle
                                .send_ocr_result(OcrResultData {
                                    query_id,
                                    frame,
                                    lines,
                                    elapsed_ms,
                                })
                                .await?;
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
                            let res: Result<serde_json::Value> = match op.as_str() {
                                "list" => list_visible_windows().map(|wins| {
                                    json!({
                                        "windows": wins.into_iter().map(|w| json!({
                                            "id": w.id,
                                            "pid": w.pid,
                                            "exe": w.exe,
                                            "title": w.title,
                                            "rect": w.rect,
                                        })).collect::<Vec<_>>()
                                    })
                                }),
                                "launch" => {
                                    let exe_str = exe.as_deref().unwrap_or_default();
                                    launch_app(exe_str, &args, background).map(|pid| json!({ "pid": pid }))
                                }
                                "focus" => {
                                    let t = target.as_deref().unwrap_or_default();
                                    focus_window(t).map(|w| json!({
                                        "id": w.id, "pid": w.pid, "exe": w.exe, "title": w.title, "rect": w.rect
                                    }))
                                }
                                "set_target" => {
                                    let next = target
                                        .as_deref()
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .map(ToString::to_string);
                                    config.target_app = next.clone();
                                    shared_cap.set_target_app(next.clone());
                                    Ok(json!({ "target_app": next }))
                                }
                                "set_display" => {
                                    let did = display_id.unwrap_or(1);
                                    if let Some(found) = displays.iter().find(|d| d.id == did).cloned() {
                                        active_display = found;
                                        shared_cap.set_display_id(did);
                                        Ok(json!({ "display_id": did }))
                                    } else {
                                        Err(anyhow!("unknown display id {did}"))
                                    }
                                }
                                other => Err(anyhow!("unknown window.op {other:?}")),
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
                            let res = dispatch_workspace_op(
                                &op,
                                mode.as_deref(),
                                target.as_deref(),
                                exe.as_deref(),
                                &args,
                                display_id,
                                width,
                                height,
                                offscreen,
                            );
                            if workspace_op_triggers_capture(&op) {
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
                        _ => {}
                    }
                    Some(InboundEvent::VoicePcm24k(frame)) => {
                        let _ = ui_tx.send(UiBridgeEvent::Log(format!("Voice audio packet: {} bytes", frame.payload.len())));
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
}
