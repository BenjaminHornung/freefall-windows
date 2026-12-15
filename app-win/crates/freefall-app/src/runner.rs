use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{anyhow, Result};
use freefall_core::client::{unix_ts_now, InboundEvent, SessionClient};
use freefall_core::commands::parse_command_line;
use freefall_core::frame_gate::FrameGate;
use freefall_core::mapping::DisplayMapping;
use freefall_core::media::HEADER_LEN;
use freefall_core::protocol::{
    AxResultData, BrainEvent, CommandResultItem, MediaFrameMetaData, SessionCreateData,
};
use freefall_core::safety::{HeldTracker, InputInterrupt, PendingConfirm};
use freefall_core::traits::{
    AxProvider, BackgroundActuator, Capturer, CredentialStore, InputActuator, KeepAwakeGuard,
    KeepAwakeProvider,
};
use freefall_win_sys::capture::{downscale_4ch_max_edge, encode_jpeg_append, WinCapturer};
use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
use freefall_win_sys::hooks::start_interrupt_hooks;
use freefall_win_sys::input_bg::WinBackgroundActuator;
use freefall_win_sys::input_drive::WinDriveActuator;
use freefall_win_sys::{WinCredentialStore, WinKeepAwake};
use serde_json::json;
use tokio::sync::mpsc;

pub const KNOWN_CREDENTIAL_KEYS: &[&str] = &[
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENCODE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "FREEFALL_DEXTER_KEY",
];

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
    Confirm(PendingConfirm),
    Log(String),
    Error(String),
    Disconnected,
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendPrompt(String),
    StopTask,
    ConfirmReply { confirm_id: String, approved: bool },
    Disconnect,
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
    // Inject secrets strictly into the child process environment (never CLI args or files).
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

pub async fn run_client_session(
    config: SessionRunConfig,
    ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
    mut cmd_rx: mpsc::UnboundedReceiver<UiCommand>,
) -> Result<()> {
    let _ = ensure_per_monitor_dpi_aware();
    let mut capturer = WinCapturer::with_max_edge(72, config.max_edge);
    let displays = capturer.displays()?;
    let active_display = displays.first().cloned().ok_or_else(|| anyhow!("no display"))?;

    let create = SessionCreateData {
        client: "freefall-win/0.1".into(),
        displays: displays.clone(),
        modes: vec!["dry-run".into(), "background".into(), "drive".into()],
        mode: config.mode.clone(),
        input_backend: "windows".into(),
        drive_consent: config.drive_consent,
        target_app: config.target_app.clone(),
        capabilities: Some(vec!["ax.query".into()]),
    };

    let (handle, mut rx) = SessionClient::connect(&config.url, create).await?;
    let _ = ui_tx.send(UiBridgeEvent::Connected {
        session_id: handle.session_id.clone(),
        provider: handle.provider.clone(),
    });
    let _ = ui_tx.send(UiBridgeEvent::Log(format!(
        "Connected session {} (provider={}, decider={}, mode={})",
        handle.session_id, handle.provider, handle.decider, config.mode
    )));

    let mut gate = FrameGate::new(config.fps.max(1.0), 1.0);
    let mut drive_act = WinDriveActuator;
    let mut bg_act = WinBackgroundActuator::new();
    let keep_awake_provider = WinKeepAwake;
    let mut awake_guard: Option<Box<dyn KeepAwakeGuard>> = None;
    let mut held = HeldTracker::default();
    let mut working = false;
    let mut last_shot = (
        (active_display.width_pt * active_display.scale).round() as u32,
        (active_display.height_pt * active_display.scale).round() as u32,
    );
    let mut scale_buf: Vec<u8> = Vec::new();
    let (_hook_handle, mut interrupt_rx) = start_interrupt_hooks()?;

    // Send initial frame immediately so Brain has visual context before any prompt.
    if let Ok(raw) = capturer.capture_raw(active_display.id, config.target_app.as_deref()) {
        let _ = gate.evaluate(&raw.pixels, raw.width, raw.height, handle.ts(), false);
        let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = capturer
            .max_edge()
            .and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
        {
            (scale_buf.as_slice(), nw, nh)
        } else {
            (raw.pixels.as_slice(), raw.width, raw.height)
        };
        last_shot = (send_w, send_h);
        let mut framed = Vec::with_capacity(HEADER_LEN + (send_w as usize * send_h as usize) / 4);
        framed.resize(HEADER_LEN, 0);
        if encode_jpeg_append(send_pixels, send_w, send_h, raw.format, capturer.quality(), &mut framed).is_ok() {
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

    if let Some(prompt) = config.initial_text.as_deref() {
        if !prompt.trim().is_empty() {
            handle.send_text_task(prompt).await?;
        }
    }

    let period = Duration::from_millis((1000.0 / config.fps.clamp(1.0, 15.0)).round() as u64);
    let mut tick = tokio::time::interval(period);

    loop {
        tokio::select! {
            _ = tick.tick() => {
                if let Ok(raw) = capturer.capture_raw(active_display.id, config.target_app.as_deref()) {
                    if let Some(changed) = gate.evaluate(&raw.pixels, raw.width, raw.height, handle.ts(), working) {
                        let (send_pixels, send_w, send_h) = if let Some((nw, nh)) = capturer
                            .max_edge()
                            .and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
                        {
                            (scale_buf.as_slice(), nw, nh)
                        } else {
                            (raw.pixels.as_slice(), raw.width, raw.height)
                        };
                        last_shot = (send_w, send_h);
                        let scaled_changed = changed.map(|[cx, cy, cw, ch]| {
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
                        let mut framed = Vec::with_capacity(HEADER_LEN + (send_w as usize * send_h as usize) / 4);
                        framed.resize(HEADER_LEN, 0);
                        if encode_jpeg_append(send_pixels, send_w, send_h, raw.format, capturer.quality(), &mut framed).is_ok() {
                            let _ = handle.send_jpeg_framed(
                                framed,
                                Some(MediaFrameMetaData {
                                    seq: 0,
                                    display: Some(raw.display_id),
                                    scale: Some(raw.scale),
                                    changed_rect: scaled_changed,
                                    region: raw.region,
                                    windows: raw.windows,
                                }),
                            ).await;
                        }
                    }
                }
            }
            Some(intr) = interrupt_rx.recv() => {
                if working || matches!(intr, InputInterrupt::Escape) {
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
                    UiCommand::Disconnect => {
                        let _ = handle.close().await;
                        break;
                    }
                }
            }
            inbound = rx.recv() => {
                match inbound {
                    Some(InboundEvent::Json(ev, _raw)) => match ev {
                        BrainEvent::LabelUpdated { label, .. } => {
                            working = label == "Working" || label == "Thinking";
                            if config.keep_awake && working {
                                if awake_guard.is_none() {
                                    awake_guard = Some(keep_awake_provider.acquire());
                                }
                            } else {
                                awake_guard = None;
                            }
                            let _ = ui_tx.send(UiBridgeEvent::Label(label));
                        }
                        BrainEvent::Commands { cmds, .. } => {
                            let desktop = capturer.virtual_desktop()?;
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
                            for cmd in cmds {
                                let mode = cmd.mode.as_deref().unwrap_or(&config.mode);
                                let _ = ui_tx.send(UiBridgeEvent::Log(format!("[{mode}] {}", cmd.line)));
                                let exec_res = match parse_command_line(&cmd.line) {
                                    Ok(parsed) => {
                                        held.observe(&parsed);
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
                        }
                        BrainEvent::AxQuery { query_id } => {
                            let snap = bg_act.query(config.target_app.as_deref()).unwrap_or_else(|_| {
                                freefall_core::traits::AxSnapshot {
                                    windows: Vec::new(),
                                    frame: None,
                                    elements: Vec::new(),
                                }
                            });
                            handle.send_ax_result(AxResultData {
                                query_id,
                                windows: snap.windows,
                                frame: snap.frame,
                                elements: snap.elements,
                            }).await?;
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

    drop(awake_guard);
    let _ = handle.send_event("client.state", json!({ "held": [] })).await;
    Ok(())
}
