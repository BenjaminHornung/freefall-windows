use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use freefall_app::cursor_hide::{
    parse_restore_cursor_args, run_restore_cursor_on_exit, OsCursorHider,
    RESTORE_CURSOR_SUBCOMMAND,
};
use freefall_app::hotkey::{HotkeyConfig, HotkeyEvent, PttHotkeyHook};
use freefall_app::mic::{LiveVadGate, PcmMicCapture, VadAction};
use freefall_app::overlay::{state_from_label, OverlayBuddyState, OverlayManager};
use freefall_app::speaker::{
    should_suppress_mic_for_echo, PcmAudioPlayer, ANTI_ECHO_TAIL_MS,
};
use freefall_app::{
    find_freefall_brain_executable, read_all_credential_statuses,
    run_client_session_with_drive_options, DriveVisualState, SessionDriveOptions, SessionRunConfig,
    UiBridgeEvent, UiCommand,
};
use freefall_core::activity::ActivityGate;
use freefall_core::frame_gate::FrameGate;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::traits::{Capturer, PixelFormat};
use freefall_app::platform::capture::{
    bgra_to_rgba_in_place, downscale_4ch_max_edge, encode_jpeg_into, encode_jpeg_rgba,
};
use freefall_app::platform::displays::{
    enumerate_display_details, enumerate_displays, virtual_desktop_bounds, DisplayDetail,
};
use freefall_app::platform::dpi::ensure_per_monitor_dpi_aware;
use freefall_app::platform::window_find::list_visible_windows;
use freefall_app::platform::PlatformCapturer as WinCapturer;
use serde_json::json;
use tokio::sync::mpsc;

// Keep the shared local-STT readiness probe usable from this binary without
// changing the library module list in this change.
#[path = "../voice_stt.rs"]
mod voice_stt;

fn print_help() {
    println!(
        "freefall-client — Freefall headless client\n\n\
         USAGE:\n\
         \tfreefall-client doctor [--json]\n\
         \tfreefall-client workspace\n\
         \tfreefall-client bench-capture [--frames 30] [--display 1] [--target-app APP] [--quality 72] [--width W --height H] [--max-edge M]\n\
         \tfreefall-client connect [--url ws://127.0.0.1:8765/v1/session] [--mode dry-run|background|drive] [--drive-consent] [--approval-mode auto|per-task|per-action] [--no-overlay] [--no-drive-prompt] [--target-app APP] [--keep-awake] [--fps 4] [--max-edge 1366] [--text PROMPT] [--reconnect] [--reconnect-max-delay-ms 10000] [--voice off|ptt|live] [--no-audio-out]\n\n\
         ENV (connect):\n\
         \tFREEFALL_NO_OVERLAY=1       Disable Drive HUD, Canopy-Orange border and Drop cursor overlay\n\
         \tFREEFALL_NO_DRIVE_PROMPT=1  Skip pre-Drive confirmation dialog (for CI/benchmarks)\n\
         \tFREEFALL_RECONNECT=1        Reconnect automatically after transient Brain disconnects\n\
         \tFREEFALL_VOICE_MODE=live|ptt|off  Voice input mode (default: off)\n\
         \tFREEFALL_NO_AUDIO_OUT=1     Mute incoming 24 kHz TTS audio playback"
    );
}

const DOCTOR_PROBE_TIMEOUT_MS: u64 = 150;
const DOCTOR_PROBE_HOST: &str = "127.0.0.1";

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ServiceProbe {
    reachable: bool,
    latency_ms: Option<f64>,
}

impl ServiceProbe {
    fn round2(latency_ms: f64) -> f64 {
        (latency_ms * 100.0).round() / 100.0
    }

    fn to_json(&self, port: u16) -> serde_json::Value {
        json!({
            "reachable": self.reachable,
            "host": DOCTOR_PROBE_HOST,
            "port": port,
            "latency_ms": self.latency_ms.map(Self::round2),
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct LocalServiceStatus {
    brain_8765: ServiceProbe,
    grounder_8771: ServiceProbe,
    verifier_8782: ServiceProbe,
    microplanner_8082: ServiceProbe,
}

fn probe_local_tcp(port: u16) -> ServiceProbe {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let started = Instant::now();
    match TcpStream::connect_timeout(&addr, Duration::from_millis(DOCTOR_PROBE_TIMEOUT_MS)) {
        Ok(_) => ServiceProbe {
            reachable: true,
            latency_ms: Some(started.elapsed().as_secs_f64() * 1000.0),
        },
        Err(_) => ServiceProbe {
            reachable: false,
            latency_ms: None,
        },
    }
}

fn probe_local_services() -> LocalServiceStatus {
    LocalServiceStatus {
        brain_8765: probe_local_tcp(8765),
        grounder_8771: probe_local_tcp(8771),
        verifier_8782: probe_local_tcp(8782),
        microplanner_8082: probe_local_tcp(8082),
    }
}

#[derive(Debug, Clone, PartialEq)]
struct DoctorDisplay {
    id: u32,
    origin: [f64; 2],
    scale: f64,
    width_pt: f64,
    height_pt: f64,
    rect_px: [i32; 4],
}

impl DoctorDisplay {
    fn from_detail(detail: &DisplayDetail) -> Self {
        let scale = detail.scale.max(0.1);
        let width_px = detail.width_px.max(1) as f64;
        let height_px = detail.height_px.max(1) as f64;
        Self {
            id: detail.id,
            origin: [
                (detail.left as f64) / scale,
                (detail.top as f64) / scale,
            ],
            scale,
            width_pt: (width_px / scale).round(),
            height_pt: (height_px / scale).round(),
            rect_px: [detail.left, detail.top, detail.width_px, detail.height_px],
        }
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "id": self.id,
            "origin": self.origin,
            "scale": self.scale,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "rect_px": self.rect_px,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_doctor_json(
    dpi_v2_enabled: bool,
    virtual_desktop: &VirtualDesktopBounds,
    displays: &[DoctorDisplay],
    visible_windows: usize,
    brain_binary: &Path,
    services: &LocalServiceStatus,
    credentials: &[(&str, bool)],
    voice_stt_ready: bool,
) -> serde_json::Value {
    let mut credential_map = serde_json::Map::new();
    for (name, present) in credentials {
        credential_map.insert((*name).to_string(), json!(*present));
    }
    let display_entries: Vec<serde_json::Value> =
        displays.iter().map(DoctorDisplay::to_json).collect();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "dpi_v2_enabled": dpi_v2_enabled,
        "virtual_desktop": {
            "left": virtual_desktop.left,
            "top": virtual_desktop.top,
            "width": virtual_desktop.width,
            "height": virtual_desktop.height,
        },
        "displays": display_entries,
        "voice_stt_ready": voice_stt_ready,
        "visible_windows": visible_windows,
        "brain_binary": brain_binary.display().to_string(),
        "services": {
            "brain_8765": services.brain_8765.to_json(8765),
            "grounder_8771": services.grounder_8771.to_json(8771),
            "verifier_8782": services.verifier_8782.to_json(8782),
            "microplanner_8082": services.microplanner_8082.to_json(8082),
        },
        "credentials": credential_map,
    })
}

fn run_doctor(args: &[String]) -> Result<()> {
    let mut json_output = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_output = true,
            other => bail!("unknown flag {other} for doctor"),
        }
    }

    let dpi_ok = ensure_per_monitor_dpi_aware();
    let display_details = enumerate_display_details()?;
    let displays: Vec<DoctorDisplay> = display_details
        .iter()
        .map(DoctorDisplay::from_detail)
        .collect();
    let desktop = virtual_desktop_bounds();
    let windows = list_visible_windows()?;
    let brain_bin = find_freefall_brain_executable();
    let services = probe_local_services();
    let credentials = read_all_credential_statuses();
    let voice_stt_ready = voice_stt::is_local_stt_available();

    if json_output {
        let payload = build_doctor_json(
            dpi_ok,
            &desktop,
            &displays,
            windows.len(),
            &brain_bin,
            &services,
            &credentials,
            voice_stt_ready,
        );
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("freefall-client doctor");
    #[cfg(target_os = "linux")]
    println!(
        "  linux backend:      {} (input={})",
        freefall_app::platform::wayland::detect_session_backend().as_str(),
        freefall_app::platform::wayland::input_backend_name(),
    );
    println!("  per-monitor DPI v2: {}", if dpi_ok { "enabled" } else { "stub/non-win" });
    println!(
        "  virtual desktop:    {}x{} at ({}, {})",
        desktop.width, desktop.height, desktop.left, desktop.top
    );
    println!("  displays ({}):", displays.len());
    for d in &displays {
        println!(
            "    - id={} {:.0}x{:.0}pt scale={:.2} origin=({:.0},{:.0}) rect_px=[{},{},{},{}]",
            d.id,
            d.width_pt,
            d.height_pt,
            d.scale,
            d.origin[0],
            d.origin[1],
            d.rect_px[0],
            d.rect_px[1],
            d.rect_px[2],
            d.rect_px[3]
        );
    }
    println!(
        "  voice STT ready:    {}",
        if voice_stt_ready { "yes" } else { "no" }
    );
    println!("  visible windows:    {}", windows.len());
    println!("  brain binary:       {}", brain_bin.display());
    match services.brain_8765.latency_ms {
        Some(ms) if services.brain_8765.reachable => {
            println!("  brain 127.0.0.1:8765: reachable ({ms:.2} ms)");
        }
        _ => println!("  brain 127.0.0.1:8765: not running"),
    }
    println!("  credentials (names only, never secrets):");
    for (name, present) in &credentials {
        println!("    - {:<22} {}", name, if *present { "set" } else { "missing" });
    }
    Ok(())
}

fn run_workspace() -> Result<()> {
    let _ = ensure_per_monitor_dpi_aware();
    let displays = enumerate_displays()?;
    let workspace_status = freefall_app::platform::workspace::detect_workspace_status();
    let payload = json!({
        "displays": displays,
        "workspace": workspace_status,
    });
    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

fn run_bench_capture(args: &[String]) -> Result<()> {
    let mut frames = 30usize;
    let mut display_id = 1u32;
    let mut quality = 72u8;
    let mut target_app: Option<String> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut max_edge: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                frames = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(30);
            }
            "--display" => {
                i += 1;
                display_id = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            "--quality" => {
                i += 1;
                quality = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(72);
            }
            "--target-app" => {
                i += 1;
                target_app = args.get(i).cloned();
            }
            "--width" => {
                i += 1;
                width = args.get(i).and_then(|s| s.parse().ok());
            }
            "--height" => {
                i += 1;
                height = args.get(i).and_then(|s| s.parse().ok());
            }
            "--max-edge" => {
                i += 1;
                max_edge = args.get(i).and_then(|s| s.parse().ok());
            }
            other => bail!("unknown flag {other}"),
        }
        i += 1;
    }

    let _ = ensure_per_monitor_dpi_aware();
    let mut cap = WinCapturer::with_max_edge(quality, max_edge);
    let _ = (width, height);
    #[cfg(not(windows))]
    if width.is_some() || height.is_some() {
        cap = cap.with_mock_size(width.unwrap_or(1920), height.unwrap_or(1080));
    }

    let n = frames.max(1);
    let mut opt_ms = Vec::with_capacity(n);
    let mut legacy_ms = Vec::with_capacity(n);
    let mut gated_skip_ms = Vec::with_capacity(n);
    let mut jpeg_buf = Vec::with_capacity(128 * 1024);
    let mut scale_buf = Vec::new();
    let mut gate = FrameGate::new(1000.0, 1000.0);
    let mut leg_gate = FrameGate::new(1000.0, 1000.0);
    let mut static_gate = FrameGate::new(1000.0, 60.0);
    let mut last_bytes = 0usize;
    let mut last_dim = (0u32, 0u32);
    let mut raw = cap.capture_raw(display_id, target_app.as_deref())?;
    let raw_dim = (raw.width, raw.height);
    let mut leg_pixels = raw.pixels.clone();
    let _ = static_gate.evaluate(&raw.pixels, raw.width, raw.height, 0.0, true);

    for step in 0..n {
        // Ensure a localized change each step so both paths pay worst-case changed-frame encode cost
        if !raw.pixels.is_empty() {
            let val = (step as u8).wrapping_mul(17);
            raw.pixels[0] = val;
            leg_pixels[0] = val;
        }

        // Optimized path: zero-swap FrameGate(u32 mask) + optional downscale + native ColorType::Bgra AVX2 + reused jpeg_buf
        let t0 = Instant::now();
        let _ = gate.evaluate(&raw.pixels, raw.width, raw.height, step as f64 * 0.05, true);
        let (send_px, sw, sh) = if let Some((nw, nh)) =
            max_edge.and_then(|m| downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, m, &mut scale_buf))
        {
            (scale_buf.as_slice(), nw, nh)
        } else {
            (raw.pixels.as_slice(), raw.width, raw.height)
        };
        encode_jpeg_into(send_px, sw, sh, raw.format, quality, &mut jpeg_buf)?;
        opt_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_bytes = jpeg_buf.len();
        last_dim = (sw, sh);

        // Static-screen gate check (typical idle/unchanged tick): skips JPEG encode completely
        let t_idle = Instant::now();
        let skipped = static_gate.evaluate(&raw.pixels, raw.width, raw.height, 0.02, true);
        std::hint::black_box(skipped);
        gated_skip_ms.push(t_idle.elapsed().as_secs_f64() * 1000.0);

        // Legacy baseline: clone -> bgra_to_rgba_in_place -> fresh Vec encode_jpeg_rgba -> FrameGate
        let t1 = Instant::now();
        let mut rgba = leg_pixels.clone();
        if raw.format == PixelFormat::Bgra {
            bgra_to_rgba_in_place(&mut rgba);
        }
        let leg_jpg = encode_jpeg_rgba(&rgba, raw_dim.0, raw_dim.1, quality)?;
        let _ = leg_gate.evaluate(&rgba, raw_dim.0, raw_dim.1, step as f64 * 0.05, true);
        legacy_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(leg_jpg);
    }

    opt_ms.sort_by(|a, b| a.total_cmp(b));
    legacy_ms.sort_by(|a, b| a.total_cmp(b));
    gated_skip_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = opt_ms[opt_ms.len() / 2];
    let p95 = opt_ms[((opt_ms.len() - 1) * 95) / 100];
    let max = *opt_ms.last().unwrap_or(&0.0);
    let idle_p50 = gated_skip_ms[gated_skip_ms.len() / 2];
    let leg_p50 = legacy_ms[legacy_ms.len() / 2];
    let leg_p95 = legacy_ms[((legacy_ms.len() - 1) * 95) / 100];
    let speedup_pct = if leg_p50 > 0.0 {
        (1.0 - p50 / leg_p50) * 100.0
    } else {
        0.0
    };
    println!(
        "bench-capture {} frames ({}x{} -> {}x{}, {} bytes JPEG): opt_p50={:.2}ms p95={:.2}ms max={:.2}ms (idle_gate p50={:.3}ms) | legacy p50={:.2}ms p95={:.2}ms ({:.1}% faster)",
        n, raw_dim.0, raw_dim.1, last_dim.0, last_dim.1, last_bytes, p50, p95, max, idle_p50, leg_p50, leg_p95, speedup_pct
    );

    let t_ocr = Instant::now();
    let mut idx = freefall_core::ocr_index::OcrIndex::new();
    idx.update_full(
        [last_dim.0 as i32, last_dim.1 as i32],
        vec![freefall_core::protocol::OcrLine {
            text: "Apply Changes".into(),
            x: 100,
            y: 200,
            w: 90,
            h: 22,
            words: Vec::new(),
        }],
    );
    let _ = std::hint::black_box(idx.find("apply"));
    println!(
        "bench-ocr-index lookup: {:.3}ms",
        t_ocr.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn env_flag_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

const DEFAULT_RECONNECT_BASE_MS: u64 = 500;
const DEFAULT_RECONNECT_MAX_DELAY_MS: u64 = 10_000;
/// Reconnect backoff only resets after a session that stayed connected at
/// least this long, so instant connect-then-drop flapping keeps backing off.
const RECONNECT_STABLE_SESSION_SECS: u64 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReconnectErrorKind {
    Transient,
    Terminal,
}

/// Classifies a session/connect error as transient (safe to retry) or terminal
/// (configuration, auth, policy or protocol failure that retrying cannot fix).
fn classify_reconnect_error(err: &anyhow::Error) -> ReconnectErrorKind {
    let message = format!("{err:#}").to_ascii_lowercase();
    const TERMINAL_PATTERNS: &[&str] = &[
        "invalid websocket url",
        "websocket url without host",
        "unsupported url scheme",
        "unsupported scheme",
        "scheme not supported",
        "brain refused session",
        "unauthorized",
        "forbidden",
        "authentication",
        "auth failed",
        "policy",
        "protocol error",
        "malformed",
        "invalid message",
        "invalid frame",
        "failed to parse",
    ];
    if TERMINAL_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        ReconnectErrorKind::Terminal
    } else {
        ReconnectErrorKind::Transient
    }
}

fn reconnect_should_reset_backoff(connected_elapsed: Option<Duration>) -> bool {
    matches!(
        connected_elapsed,
        Some(elapsed) if elapsed >= Duration::from_secs(RECONNECT_STABLE_SESSION_SECS)
    )
}

/// Measures how long the current session has been *connected* (since the
/// `UiBridgeEvent::Connected` event), or `None` if it never connected.
fn connected_uptime(connected_at: &Mutex<Option<Instant>>) -> Option<Duration> {
    connected_at
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .map(|connected_at| connected_at.elapsed())
}

/// Pure exponential-backoff state machine for automatic reconnect.
///
/// The first consecutive failure waits `base_ms`; each later failure doubles
/// the delay until it is capped at `max_ms`. A healthy connection that stayed
/// connected for the stability window calls [`reset`](Self::reset) so the next
/// failure starts at `base_ms` again. `base_ms` is clamped to `max_ms` so a
/// user-supplied cap below the default base is always honored.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReconnectBackoff {
    base_ms: u64,
    max_ms: u64,
    current_ms: u64,
}

impl ReconnectBackoff {
    fn new(base_ms: u64, max_ms: u64) -> Self {
        let max_ms = max_ms.max(1);
        let base_ms = base_ms.max(1).min(max_ms);
        Self {
            base_ms,
            max_ms,
            current_ms: base_ms,
        }
    }

    /// Records one consecutive failure and returns the delay to wait before
    /// the next attempt. The delay doubles for the following failure.
    fn register_failure(&mut self) -> Duration {
        let delay_ms = self.current_ms;
        self.current_ms = self
            .current_ms
            .saturating_mul(2)
            .min(self.max_ms);
        Duration::from_millis(delay_ms)
    }

    fn reset(&mut self) {
        self.current_ms = self.base_ms;
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ConnectCliConfig {
    url: String,
    mode: String,
    drive_consent: bool,
    approval_mode: Option<String>,
    target_app: Option<String>,
    keep_awake: bool,
    fps: f64,
    max_edge: Option<u32>,
    initial_text: Option<String>,
    no_overlay: bool,
    no_drive_prompt: bool,
    reconnect: bool,
    reconnect_max_delay_ms: u64,
    voice_mode: String,
    no_audio_out: bool,
}

impl ConnectCliConfig {
    fn overlay_enabled(&self) -> bool {
        self.mode == "drive" && !self.no_overlay
    }

    fn drive_prompt_enabled(&self) -> bool {
        self.mode == "drive" && self.drive_consent && !self.no_drive_prompt
    }
}

const HEADLESS_DRIVE_APPROVAL_NOTICE: &str = "note: headless Drive mode has no per-action confirm popup; pass --approval-mode auto (or FREEFALL_APPROVAL_MODE=auto) for drag/paste actions.";

fn headless_drive_approval_notice(cli_cfg: &ConnectCliConfig) -> Option<&'static str> {
    if cli_cfg.mode == "drive"
        && cli_cfg.drive_consent
        && cli_cfg.approval_mode.as_deref() != Some("auto")
    {
        Some(HEADLESS_DRIVE_APPROVAL_NOTICE)
    } else {
        None
    }
}

fn should_hide_os_cursor(_drive_active: bool, _overlay_active: bool) -> bool {
    // Disabled: global SetSystemCursor is unsafe under Windows Job Objects where
    // a hard job kill terminates both freefall-client and its watchdog child at once,
    // leaving the user without a visible mouse pointer.
    false
}

/// Only pin the custom overlay pointer when the OS cursor is actually hidden,
/// preventing a duplicate mouse cursor on top of the real Windows pointer.
fn should_pin_drive_cursor(drive_active: bool, overlay_active: bool) -> bool {
    should_hide_os_cursor(drive_active, overlay_active)
}

fn parse_approval_mode(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "auto" | "auto-approve" | "all" | "allow-all" => Some("auto"),
        "per-task" | "once" | "once-per-task" | "task" => Some("per-task"),
        "per-action" | "action" | "always" => Some("per-action"),
        _ => None,
    }
}

fn parse_voice_mode(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Some("off"),
        "ptt" => Some("ptt"),
        "live" => Some("live"),
        _ => None,
    }
}

fn parse_connect_args(
    args: &[String],
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<ConnectCliConfig> {
    let env_max_edge = env_lookup("FREEFALL_MAX_EDGE")
        .and_then(|v| v.parse::<u32>().ok())
        .map(|v| (v > 0).then_some(v))
        .unwrap_or(Some(1366));
    let env_voice_raw = env_lookup("FREEFALL_VOICE_MODE").unwrap_or_else(|| "off".to_string());
    let Some(env_voice_mode) = parse_voice_mode(&env_voice_raw) else {
        bail!("invalid FREEFALL_VOICE_MODE value {env_voice_raw:?}: expected off, ptt, or live");
    };
    let env_approval_mode = match env_lookup("FREEFALL_APPROVAL_MODE") {
        Some(raw) if !raw.trim().is_empty() => {
            let Some(norm) = parse_approval_mode(&raw) else {
                bail!(
                    "invalid FREEFALL_APPROVAL_MODE value {raw:?}: expected auto, per-task, or per-action"
                );
            };
            Some(norm.to_string())
        }
        _ => None,
    };
    let mut cfg = ConnectCliConfig {
        url: "ws://127.0.0.1:8765/v1/session".into(),
        mode: "dry-run".into(),
        drive_consent: false,
        approval_mode: env_approval_mode,
        target_app: None,
        keep_awake: false,
        fps: 4.0,
        max_edge: env_max_edge,
        initial_text: None,
        no_overlay: env_flag_enabled(env_lookup("FREEFALL_NO_OVERLAY").as_deref()),
        no_drive_prompt: env_flag_enabled(env_lookup("FREEFALL_NO_DRIVE_PROMPT").as_deref()),
        reconnect: env_flag_enabled(env_lookup("FREEFALL_RECONNECT").as_deref()),
        reconnect_max_delay_ms: DEFAULT_RECONNECT_MAX_DELAY_MS,
        voice_mode: env_voice_mode.to_string(),
        no_audio_out: env_flag_enabled(env_lookup("FREEFALL_NO_AUDIO_OUT").as_deref()),
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--url" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.url = v.clone();
                }
            }
            "--mode" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.mode = v.clone();
                }
            }
            "--drive-consent" => cfg.drive_consent = true,
            "--approval-mode" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    bail!("--approval-mode requires a value: auto, per-task, or per-action");
                };
                let Some(norm) = parse_approval_mode(raw) else {
                    bail!(
                        "invalid --approval-mode value {raw:?}: expected auto, per-task, or per-action"
                    );
                };
                cfg.approval_mode = Some(norm.to_string());
            }
            "--no-overlay" => cfg.no_overlay = true,
            "--no-drive-prompt" => cfg.no_drive_prompt = true,
            "--keep-awake" => cfg.keep_awake = true,
            "--reconnect" => cfg.reconnect = true,
            "--reconnect-max-delay-ms" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    bail!("--reconnect-max-delay-ms requires a positive integer value");
                };
                let Ok(value) = raw.parse::<u64>() else {
                    bail!(
                        "invalid --reconnect-max-delay-ms value {raw:?}: expected a positive integer"
                    );
                };
                if value == 0 {
                    bail!("--reconnect-max-delay-ms must be greater than 0");
                }
                cfg.reconnect_max_delay_ms = value;
            }
            "--voice" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    bail!("--voice requires a value: off, ptt, or live");
                };
                let Some(mode) = parse_voice_mode(raw) else {
                    bail!("invalid --voice value {raw:?}: expected off, ptt, or live");
                };
                cfg.voice_mode = mode.to_string();
            }
            "--no-audio-out" => cfg.no_audio_out = true,
            "--target-app" => {
                i += 1;
                cfg.target_app = args.get(i).cloned();
            }
            "--fps" => {
                i += 1;
                cfg.fps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4.0);
            }
            "--max-edge" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) {
                    cfg.max_edge = (v > 0).then_some(v);
                }
            }
            "--text" => {
                i += 1;
                cfg.initial_text = args.get(i).cloned();
            }
            other => bail!("unknown flag {other}"),
        }
        i += 1;
    }

    Ok(cfg)
}

static CTRL_C_REQUESTED: AtomicBool = AtomicBool::new(false);

fn shutdown_requested() -> bool {
    CTRL_C_REQUESTED.load(Ordering::SeqCst)
}

#[cfg(windows)]
fn install_ctrl_c_handler() {
    use std::sync::Once;
    static INSTALL: Once = Once::new();

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn ctrl_handler(ctrl_type: u32) -> i32 {
        // CTRL_C_EVENT (0) and CTRL_BREAK_EVENT (1).
        if matches!(ctrl_type, 0 | 1) {
            CTRL_C_REQUESTED.store(true, Ordering::SeqCst);
            1
        } else {
            0
        }
    }

    INSTALL.call_once(|| unsafe {
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), 1);
    });
}

#[cfg(not(windows))]
fn install_ctrl_c_handler() {}

async fn wait_before_reconnect(delay: Duration) -> bool {
    let deadline = Instant::now() + delay;
    loop {
        if shutdown_requested() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let remaining = deadline.saturating_duration_since(now);
        tokio::time::sleep(remaining.min(Duration::from_millis(50))).await;
    }
}

fn create_drive_overlay(cli_cfg: &ConnectCliConfig) -> Option<OverlayManager> {
    if cli_cfg.overlay_enabled() {
        match OverlayManager::new(true) {
            Ok(ov) => Some(ov),
            Err(err) => {
                eprintln!("warning: drive overlay unavailable: {err:#}");
                None
            }
        }
    } else {
        None
    }
}

fn session_run_config(cli_cfg: &ConnectCliConfig) -> SessionRunConfig {
    SessionRunConfig {
        url: cli_cfg.url.clone(),
        mode: cli_cfg.mode.clone(),
        drive_consent: cli_cfg.drive_consent,
        approval_mode: cli_cfg.approval_mode.clone(),
        target_app: cli_cfg.target_app.clone(),
        keep_awake: cli_cfg.keep_awake,
        fps: cli_cfg.fps,
        max_edge: cli_cfg.max_edge,
        initial_text: cli_cfg.initial_text.clone(),
        activity: Arc::new(ActivityGate::new()),
    }
}

type SharedAudioPlayer = Arc<Mutex<Option<PcmAudioPlayer>>>;

fn lock_audio_player(
    state: &SharedAudioPlayer,
) -> std::sync::MutexGuard<'_, Option<PcmAudioPlayer>> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn mic_suppressed_for_echo(audio_state: &SharedAudioPlayer) -> bool {
    let guard = lock_audio_player(audio_state);
    let Some(player) = guard.as_ref() else {
        return false;
    };
    let is_playing = player.is_playing_flag().load(Ordering::SeqCst);
    let last_ended = *player
        .last_ended_at()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    should_suppress_mic_for_echo(is_playing, last_ended, Instant::now(), ANTI_ECHO_TAIL_MS)
}

/// Silences agent speech at once, for a superseded `say` or a user interrupt.
fn flush_agent_speech(audio_state: &SharedAudioPlayer) {
    if let Some(player) = lock_audio_player(audio_state).as_ref() {
        player.flush();
    }
}

struct VoiceInputHandle {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl VoiceInputHandle {
    fn spawn(
        voice_mode: String,
        cmd_tx: mpsc::UnboundedSender<UiCommand>,
        audio_state: SharedAudioPlayer,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let join = match std::thread::Builder::new()
            .name(format!("freefall-voice-{voice_mode}"))
            .spawn(move || match voice_mode.as_str() {
                "live" => run_live_voice_input(cmd_tx, audio_state, thread_stop),
                "ptt" => run_ptt_voice_input(cmd_tx, audio_state, thread_stop),
                _ => {}
            }) {
            Ok(join) => Some(join),
            Err(err) => {
                eprintln!("warning: failed to start voice input thread: {err:#}");
                None
            }
        };
        Self { stop, join }
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn run_live_voice_input(
    cmd_tx: mpsc::UnboundedSender<UiCommand>,
    audio_state: SharedAudioPlayer,
    stop: Arc<AtomicBool>,
) {
    let (mut capture, mic_rx) = match PcmMicCapture::start() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("warning: live microphone capture unavailable: {err:#}");
            return;
        }
    };
    let mut vad = LiveVadGate::new();
    while !stop.load(Ordering::SeqCst) {
        let mut received_any = false;
        while let Ok(chunk) = mic_rx.try_recv() {
            received_any = true;
            if mic_suppressed_for_echo(&audio_state) {
                if vad.is_speaking() {
                    let _ = cmd_tx.send(UiCommand::VoicePttStop);
                }
                vad.reset();
                continue;
            }
            match vad.push_chunk(chunk) {
                VadAction::Idle => {}
                VadAction::SpeechStarted(pre_chunks) => {
                    let _ = cmd_tx.send(UiCommand::VoicePttStart);
                    for chunk in pre_chunks {
                        let _ = cmd_tx.send(UiCommand::VoiceAudioPcm(chunk));
                    }
                }
                VadAction::SpeechChunk(chunk) => {
                    let _ = cmd_tx.send(UiCommand::VoiceAudioPcm(chunk));
                }
                VadAction::SpeechEnded => {
                    let _ = cmd_tx.send(UiCommand::VoicePttStop);
                }
            }
        }
        if !received_any {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    if vad.is_speaking() {
        let _ = cmd_tx.send(UiCommand::VoicePttStop);
    }
    capture.stop();
}

fn run_ptt_voice_input(
    cmd_tx: mpsc::UnboundedSender<UiCommand>,
    audio_state: SharedAudioPlayer,
    stop: Arc<AtomicBool>,
) {
    let (mut hook, hotkey_rx) = match PttHotkeyHook::start(HotkeyConfig::default()) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("warning: push-to-talk hotkey unavailable: {err:#}");
            return;
        }
    };
    let mut capture: Option<PcmMicCapture> = None;
    let mut mic_rx: Option<std::sync::mpsc::Receiver<Vec<u8>>> = None;
    let mut recording = false;
    while !stop.load(Ordering::SeqCst) {
        let mut idle = true;
        while let Ok(event) = hotkey_rx.try_recv() {
            idle = false;
            match event {
                HotkeyEvent::PttDown => {
                    if !recording {
                        match PcmMicCapture::start() {
                            Ok((new_capture, new_rx)) => {
                                capture = Some(new_capture);
                                mic_rx = Some(new_rx);
                                recording = true;
                                let _ = cmd_tx.send(UiCommand::VoicePttStart);
                            }
                            Err(err) => {
                                eprintln!("warning: push-to-talk microphone unavailable: {err:#}");
                            }
                        }
                    }
                }
                HotkeyEvent::PttUp => {
                    if recording {
                        if let Some(rx) = mic_rx.as_ref() {
                            while let Ok(chunk) = rx.try_recv() {
                                let _ = cmd_tx.send(UiCommand::VoiceAudioPcm(chunk));
                            }
                        }
                        if let Some(mut active_capture) = capture.take() {
                            active_capture.stop();
                        }
                        mic_rx = None;
                        recording = false;
                        let _ = cmd_tx.send(UiCommand::VoicePttStop);
                    }
                }
                HotkeyEvent::ToggleLiveVoice => {}
                HotkeyEvent::Cancel => {
                    // The session may defer StopTask behind blocking work.
                    flush_agent_speech(&audio_state);
                    if recording {
                        if let Some(mut active_capture) = capture.take() {
                            active_capture.stop();
                        }
                        mic_rx = None;
                        recording = false;
                        let _ = cmd_tx.send(UiCommand::VoicePttStop);
                    }
                    let _ = cmd_tx.send(UiCommand::StopTask);
                }
            }
        }
        if recording {
            if let Some(rx) = mic_rx.as_ref() {
                while let Ok(chunk) = rx.try_recv() {
                    idle = false;
                    let _ = cmd_tx.send(UiCommand::VoiceAudioPcm(chunk));
                }
            }
        }
        if idle {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    if recording {
        let _ = cmd_tx.send(UiCommand::VoicePttStop);
    }
    if let Some(mut active_capture) = capture.take() {
        active_capture.stop();
    }
    hook.stop();
}

fn spawn_ui_logger(
    cli_cfg: &ConnectCliConfig,
    overlay: Option<OverlayManager>,
    mut ui_rx: mpsc::UnboundedReceiver<UiBridgeEvent>,
    cmd_tx: mpsc::UnboundedSender<UiCommand>,
    connected_at: Arc<Mutex<Option<Instant>>>,
    audio_state: SharedAudioPlayer,
) -> tokio::task::JoinHandle<Option<OverlayManager>> {
    let drive_consent = cli_cfg.drive_consent;
    let prompt_before_drive = cli_cfg.drive_prompt_enabled();
    let voice_mode = cli_cfg.voice_mode.clone();
    let no_audio_out = cli_cfg.no_audio_out;
    tokio::spawn(async move {
        let mut drive_visual = DriveVisualState::new(prompt_before_drive);
        let mut cursor_hider = OsCursorHider::new();
        let mut last_drive_active = false;
        let mut voice_input: Option<VoiceInputHandle> = None;
        let mut audio_out_failed = false;
        let sync_drive_visuals = |overlay: &Option<OverlayManager>,
                                  cursor_hider: &mut OsCursorHider,
                                  last: &mut bool,
                                  active: bool| {
            if *last != active {
                *last = active;
                let hide_os = should_hide_os_cursor(active, overlay.is_some());
                let pin_cursor = should_pin_drive_cursor(active, overlay.is_some());
                if let Some(ov) = overlay.as_ref() {
                    ov.set_drive_border(active);
                    ov.set_drive_cursor_pinned(pin_cursor);
                }
                cursor_hider.set_hidden(hide_os);
            }
        };

        while let Some(ev) = ui_rx.recv().await {
            match ev {
                UiBridgeEvent::Connected { session_id, provider } => {
                    *connected_at
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(Instant::now());
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_status("Listening", OverlayBuddyState::Listening);
                    }
                    if voice_mode != "off" {
                        let _ = cmd_tx.send(UiCommand::VoiceSetMode {
                            mode: voice_mode.clone(),
                            profile: "fastlane-only".to_string(),
                        });
                        if voice_input.is_none() {
                            voice_input = Some(VoiceInputHandle::spawn(
                                voice_mode.clone(),
                                cmd_tx.clone(),
                                Arc::clone(&audio_state),
                            ));
                        }
                    }
                    if drive_consent {
                        let active = drive_visual.on_connected();
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    }
                    println!("connected: session={session_id} provider={provider}");
                }
                UiBridgeEvent::Label(l) => {
                    if l.trim().eq_ignore_ascii_case("paused") {
                        flush_agent_speech(&audio_state);
                    }
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_status(&l, state_from_label(&l));
                    }
                    if drive_consent {
                        let active = drive_visual.on_label(&l);
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    }
                    println!("label: {l}");
                }
                UiBridgeEvent::Say(t) => {
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_speech(&t, 7500);
                    }
                    println!("say: {t}");
                }
                UiBridgeEvent::InkRect { rect, ttl_ms } => {
                    if let Some(ov) = overlay.as_ref() {
                        ov.show_ink_rect(rect, ttl_ms);
                    }
                    println!("ink.draw: rect={rect:?} ttl={ttl_ms}ms");
                }
                UiBridgeEvent::GhostCursor { x, y, ttl_ms } => {
                    if drive_consent {
                        let active = drive_visual.on_pointer_activity();
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    }
                    if let Some(ov) = overlay.as_ref() {
                        ov.move_cursor(x, y, ttl_ms);
                    }
                }
                UiBridgeEvent::GhostClick { x, y } => {
                    if drive_consent {
                        let active = drive_visual.on_pointer_activity();
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    }
                    if let Some(ov) = overlay.as_ref() {
                        ov.trigger_click(x, y);
                    }
                }
                UiBridgeEvent::Metrics(metrics) => {
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_metrics(&metrics);
                    }
                }
                UiBridgeEvent::WorkspaceStatus(_) => {}
                UiBridgeEvent::VoiceState {
                    state,
                    mode: _,
                    detail,
                } => {
                    if let Some(ov) = overlay.as_ref() {
                        match state.as_str() {
                            "recording" => {
                                ov.set_status("Mic · Live", OverlayBuddyState::Recording);
                            }
                            "transcribing" => {
                                ov.set_status("Transcribing", OverlayBuddyState::Transcribing);
                            }
                            "idle" | "done" => {
                                ov.set_status("Listening", OverlayBuddyState::Listening);
                                let detail = detail.trim();
                                if !detail.is_empty()
                                    && !detail.starts_with("Voice mode set to")
                                {
                                    ov.set_speech(&format!("Du: {detail}"), 6500);
                                }
                            }
                            "armed" | "listening" => {
                                ov.set_status("Listening", OverlayBuddyState::Listening);
                            }
                            "error" => {
                                ov.set_status("Error", OverlayBuddyState::Error);
                            }
                            _ => {}
                        }
                    }
                }
                UiBridgeEvent::VoiceAudioPcm24k(bytes) => {
                    if no_audio_out || bytes.is_empty() || audio_out_failed {
                        continue;
                    }
                    let needs_start = lock_audio_player(&audio_state).is_none();
                    if needs_start {
                        match PcmAudioPlayer::start() {
                            Ok(player) => {
                                *lock_audio_player(&audio_state) = Some(player);
                            }
                            Err(err) => {
                                eprintln!("warning: audio output unavailable: {err:#}");
                                audio_out_failed = true;
                                continue;
                            }
                        }
                    }
                    if let Some(player) = lock_audio_player(&audio_state).as_ref() {
                        player.enqueue(bytes);
                    }
                }
                UiBridgeEvent::VoiceFlush => flush_agent_speech(&audio_state),
                UiBridgeEvent::Confirm(c) => {
                    println!("confirm.request ({}): {} -> auto-denying in headless mode", c.confirm_id, c.summary);
                    let _ = cmd_tx.send(UiCommand::ConfirmReply {
                        confirm_id: c.confirm_id,
                        approved: false,
                    });
                }
                UiBridgeEvent::Log(msg) => {
                    if msg.starts_with("Interrupt:") {
                        flush_agent_speech(&audio_state);
                        let active = drive_visual.on_log(&msg);
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                        if let Some(ov) = overlay.as_ref() {
                            ov.set_status("Paused", OverlayBuddyState::Idle);
                        }
                    }
                    println!("{msg}");
                }
                UiBridgeEvent::Error(e) => {
                    let active = drive_visual.on_error();
                    sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_status("Error", OverlayBuddyState::Error);
                    }
                    eprintln!("error: {e}");
                }
                UiBridgeEvent::Disconnected => {
                    let active = drive_visual.on_disconnected();
                    sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_status("Paused", OverlayBuddyState::Idle);
                    }
                    break;
                }
            }
        }
        if let Some(mut voice) = voice_input.take() {
            voice.stop();
        }
        let player = lock_audio_player(&audio_state).take();
        if let Some(mut player) = player {
            player.stop();
        }
        cursor_hider.set_hidden(false);
        if let Some(ov) = overlay.as_ref() {
            ov.set_drive_border(false);
            ov.set_drive_cursor_pinned(false);
        }
        drop(cursor_hider);
        overlay
    })
}

async fn run_one_session(
    cli_cfg: &ConnectCliConfig,
    overlay: Option<OverlayManager>,
    connected_at: Arc<Mutex<Option<Instant>>>,
) -> (Option<OverlayManager>, Result<()>) {
    let drive_opts = SessionDriveOptions {
        prompt_before_drive: cli_cfg.drive_prompt_enabled(),
        ..SessionDriveOptions::default()
    };
    let cfg = session_run_config(cli_cfg);
    let (ui_tx, ui_rx) = mpsc::unbounded_channel();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let audio_state: SharedAudioPlayer = Arc::new(Mutex::new(None));
    let logger = spawn_ui_logger(
        cli_cfg,
        overlay,
        ui_rx,
        cmd_tx,
        connected_at,
        Arc::clone(&audio_state),
    );
    let session_res = run_client_session_with_drive_options(cfg, drive_opts, ui_tx, cmd_rx).await;
    let overlay = logger.await.unwrap_or(None);
    let player = lock_audio_player(&audio_state).take();
    if let Some(mut player) = player {
        player.stop();
    }
    (overlay, session_res)
}

async fn run_connect_once(cli_cfg: &ConnectCliConfig) -> Result<()> {
    let overlay = create_drive_overlay(cli_cfg);
    let connected_at = Arc::new(Mutex::new(None));
    let (overlay, session_res) = run_one_session(cli_cfg, overlay, connected_at).await;
    drop(overlay);
    session_res
}

fn set_overlay_reconnecting(overlay: Option<&OverlayManager>) {
    if let Some(ov) = overlay {
        ov.set_drive_border(false);
        ov.set_drive_cursor_pinned(false);
        ov.set_status("Reconnecting", OverlayBuddyState::Idle);
    }
}

async fn run_connect_reconnecting(cli_cfg: &ConnectCliConfig) -> Result<()> {
    install_ctrl_c_handler();
    let mut overlay = create_drive_overlay(cli_cfg);
    let mut backoff =
        ReconnectBackoff::new(DEFAULT_RECONNECT_BASE_MS, cli_cfg.reconnect_max_delay_ms);
    let mut failure_count: u64 = 0;

    loop {
        if shutdown_requested() {
            freefall_app::drive_dialog::close_active_dialog();
            eprintln!("shutdown requested; exiting");
            drop(overlay);
            return Ok(());
        }

        let connected_at = Arc::new(Mutex::new(None));
        let session = run_one_session(cli_cfg, overlay.take(), Arc::clone(&connected_at));
        tokio::pin!(session);
        let outcome = loop {
            tokio::select! {
                out = &mut session => break Some(out),
                _ = tokio::time::sleep(Duration::from_millis(100)) => {
                    if shutdown_requested() {
                        freefall_app::drive_dialog::close_active_dialog();
                        break None;
                    }
                }
            }
        };
        let Some((overlay_back, session_res)) = outcome else {
            // Ctrl+C while a session was active: close a modal pre-drive
            // dialog if one is open, then do not reconnect. Dropping the
            // in-flight session future closes its capture/UI resources.
            eprintln!("shutdown requested; exiting");
            return Ok(());
        };
        overlay = overlay_back;

        if shutdown_requested() {
            freefall_app::drive_dialog::close_active_dialog();
            eprintln!("shutdown requested; exiting");
            drop(overlay);
            return Ok(());
        }

        match session_res {
            Ok(()) => eprintln!("brain connection closed"),
            Err(err) => {
                if classify_reconnect_error(&err) == ReconnectErrorKind::Terminal {
                    eprintln!("terminal session error, not reconnecting: {err:#}");
                    drop(overlay);
                    return Err(err);
                }
                eprintln!("session error: {err:#}");
            }
        }

        if reconnect_should_reset_backoff(connected_uptime(&connected_at)) {
            backoff.reset();
            failure_count = 0;
        }

        set_overlay_reconnecting(overlay.as_ref());
        failure_count += 1;
        let delay = backoff.register_failure();
        eprintln!(
            "reconnecting in {} ms (attempt {}, max {} ms)",
            delay.as_millis(),
            failure_count,
            backoff.max_ms
        );

        if wait_before_reconnect(delay).await {
            freefall_app::drive_dialog::close_active_dialog();
            eprintln!("shutdown requested during reconnect wait; exiting");
            drop(overlay);
            return Ok(());
        }
    }
}

async fn run_connect(args: &[String]) -> Result<()> {
    let cli_cfg = parse_connect_args(args, |key| std::env::var(key).ok())?;
    if let Some(notice) = headless_drive_approval_notice(&cli_cfg) {
        eprintln!("{notice}");
    }
    if cli_cfg.reconnect {
        run_connect_reconnecting(&cli_cfg).await
    } else {
        run_connect_once(&cli_cfg).await
    }
}

fn run_restore_cursor_watchdog(args: &[String]) -> Result<()> {
    let pid = parse_restore_cursor_args(args)?;
    run_restore_cursor_on_exit(pid)
}

fn main() -> Result<()> {
    // Enable Per-Monitor DPI Awareness v2 before any subcommand (especially `connect`)
    // creates overlay windows, queries monitor rects, or injects coordinates across
    // mixed-DPI monitors (e.g. 100%, 125%, 150% 4K).
    let _ = ensure_per_monitor_dpi_aware();

    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(RESTORE_CURSOR_SUBCOMMAND) {
        return run_restore_cursor_watchdog(&args[2..]);
    }

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    match args.get(1).map(String::as_str) {
        Some("doctor") => run_doctor(&args[2..]),
        Some("workspace") => run_workspace(),
        Some("bench-capture") => run_bench_capture(&args[2..]),
        Some("connect") => {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            let result = runtime.block_on(run_connect(&args[2..]));
            if shutdown_requested() {
                freefall_app::drive_dialog::close_active_dialog();
            }
            runtime.shutdown_timeout(Duration::from_millis(500));
            result
        }
        Some("-h") | Some("--help") | None => {
            print_help();
            Ok(())
        }
        Some(other) => bail!("unknown subcommand {other:?} (try --help)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn display_detail(
        id: u32,
        left: i32,
        top: i32,
        width_px: i32,
        height_px: i32,
        scale: f64,
    ) -> DisplayDetail {
        DisplayDetail {
            id,
            device_name: format!("\\\\.\\DISPLAY{id}"),
            adapter_name: "Test Display".to_string(),
            primary: id == 1,
            is_virtual: false,
            virtual_driver: None,
            left,
            top,
            width_px,
            height_px,
            scale,
        }
    }

    #[test]
    fn connect_flags_and_env_control_overlay_and_drive_prompt() {
        let no_env = |_: &str| None;

        // Default dry-run: neither drive overlay nor pre-drive prompt is active.
        let dry = parse_connect_args(&to_args(&[]), no_env).unwrap();
        assert!(!dry.overlay_enabled());
        assert!(!dry.drive_prompt_enabled());

        // Background mode (even with --drive-consent): never prompts or shows drive border.
        let bg = parse_connect_args(
            &to_args(&["--mode", "background", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        assert!(!bg.overlay_enabled());
        assert!(!bg.drive_prompt_enabled());

        // Drive without --drive-consent: no pre-drive prompt (live drive commands refused).
        let drive_no_consent = parse_connect_args(&to_args(&["--mode", "drive"]), no_env).unwrap();
        assert!(drive_no_consent.overlay_enabled());
        assert!(!drive_no_consent.drive_prompt_enabled());

        // Drive with --drive-consent: both overlay and prompt enabled by default.
        let drive = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        assert!(drive.overlay_enabled());
        assert!(drive.drive_prompt_enabled());

        // CLI opt-outs work independently.
        let no_ov = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent", "--no-overlay"]),
            no_env,
        )
        .unwrap();
        assert!(!no_ov.overlay_enabled());
        assert!(no_ov.drive_prompt_enabled());

        let no_prompt = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent", "--no-drive-prompt"]),
            no_env,
        )
        .unwrap();
        assert!(no_prompt.overlay_enabled());
        assert!(!no_prompt.drive_prompt_enabled());

        // Env opt-outs (`FREEFALL_NO_OVERLAY=1`, `FREEFALL_NO_DRIVE_PROMPT=1`).
        let env_disabled = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            |k| match k {
                "FREEFALL_NO_OVERLAY" => Some("1".into()),
                "FREEFALL_NO_DRIVE_PROMPT" => Some("1".into()),
                _ => None,
            },
        )
        .unwrap();
        assert!(!env_disabled.overlay_enabled());
        assert!(!env_disabled.drive_prompt_enabled());

        // Explicit `0` env values keep features enabled.
        let env_zero = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            |k| match k {
                "FREEFALL_NO_OVERLAY" => Some("0".into()),
                "FREEFALL_NO_DRIVE_PROMPT" => Some("0".into()),
                _ => None,
            },
        )
        .unwrap();
        assert!(env_zero.overlay_enabled());
        assert!(env_zero.drive_prompt_enabled());
    }

    #[test]
    fn reconnect_backoff_doubles_caps_and_resets_after_healthy_session() {
        let mut backoff = ReconnectBackoff::new(500, 10_000);
        assert_eq!(backoff.current_ms, 500);

        assert_eq!(backoff.register_failure(), Duration::from_millis(500));
        assert_eq!(backoff.register_failure(), Duration::from_millis(1_000));
        assert_eq!(backoff.register_failure(), Duration::from_millis(2_000));
        assert_eq!(backoff.register_failure(), Duration::from_millis(4_000));
        assert_eq!(backoff.register_failure(), Duration::from_millis(8_000));
        assert_eq!(backoff.register_failure(), Duration::from_millis(10_000));
        assert_eq!(backoff.register_failure(), Duration::from_millis(10_000));
        assert_eq!(backoff.current_ms, 10_000);

        // A successful handshake / clean session resets the backoff to base.
        backoff.reset();
        assert_eq!(backoff.current_ms, 500);
        assert_eq!(backoff.register_failure(), Duration::from_millis(500));
        assert_eq!(backoff.register_failure(), Duration::from_millis(1_000));
    }

    #[test]
    fn parse_connect_args_reads_voice_mode_and_audio_output_flags() {
        let no_env = |_: &str| None;

        let defaults = parse_connect_args(&to_args(&[]), no_env).unwrap();
        assert_eq!(defaults.voice_mode, "off");
        assert!(!defaults.no_audio_out);

        for mode in ["off", "ptt", "live"] {
            let cfg = parse_connect_args(&to_args(&["--voice", mode]), no_env).unwrap();
            assert_eq!(cfg.voice_mode, mode);
        }

        let env_live = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_VOICE_MODE" => Some("LIVE".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(env_live.voice_mode, "live");

        let cli_override = parse_connect_args(&to_args(&["--voice", "ptt"]), |k| match k {
            "FREEFALL_VOICE_MODE" => Some("live".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cli_override.voice_mode, "ptt");

        let no_audio = parse_connect_args(&to_args(&["--no-audio-out"]), no_env).unwrap();
        assert!(no_audio.no_audio_out);
        let env_no_audio = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_NO_AUDIO_OUT" => Some("1".into()),
            _ => None,
        })
        .unwrap();
        assert!(env_no_audio.no_audio_out);
        let env_audio_on = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_NO_AUDIO_OUT" => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert!(!env_audio_on.no_audio_out);

        for bad in [
            vec!["--voice"],
            vec!["--voice", "bogus"],
            vec!["--voice", "hands-free"],
            vec!["--voice", ""],
        ] {
            let err = parse_connect_args(&to_args(&bad), no_env)
                .expect_err("must reject invalid --voice");
            assert!(
                format!("{err:#}").contains("--voice"),
                "unexpected error: {err:#}"
            );
        }

        let env_err = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_VOICE_MODE" => Some("bogus".into()),
            _ => None,
        })
        .expect_err("must reject invalid FREEFALL_VOICE_MODE");
        assert!(format!("{env_err:#}").contains("FREEFALL_VOICE_MODE"));
    }

    #[test]
    fn reconnect_error_classification_separates_terminal_from_transient_failures() {
        for terminal in [
            anyhow::anyhow!("invalid websocket url: relative URL without a base"),
            anyhow::anyhow!("websocket url without host: ws:///v1/session"),
            anyhow::anyhow!("failed connecting: URL scheme not supported"),
            anyhow::anyhow!("brain refused session: {{\"code\":\"auth\"}}"),
            anyhow::anyhow!("brain refused session: policy denied"),
            anyhow::anyhow!("protocol error: unexpected envelope"),
        ] {
            assert_eq!(
                classify_reconnect_error(&terminal),
                ReconnectErrorKind::Terminal,
                "{terminal:#}"
            );
        }
        for transient in [
            anyhow::anyhow!(
                "failed connecting to Freefall Brain at 127.0.0.1:8765: Connection refused (os error 10061)"
            ),
            anyhow::anyhow!(
                "failed connecting to Freefall Brain at 127.0.0.1:8765: connection timed out"
            ),
            anyhow::anyhow!("websocket error during handshake: Connection reset by peer"),
            anyhow::anyhow!("brain closed stream before session.created"),
            anyhow::anyhow!("session websocket closed"),
        ] {
            assert_eq!(
                classify_reconnect_error(&transient),
                ReconnectErrorKind::Transient,
                "{transient:#}"
            );
        }
    }

    #[test]
    fn reconnect_backoff_resets_only_after_a_stable_connected_session() {
        assert_eq!(RECONNECT_STABLE_SESSION_SECS, 5);
        assert!(!reconnect_should_reset_backoff(None));
        assert!(!reconnect_should_reset_backoff(Some(Duration::from_millis(10))));
        assert!(!reconnect_should_reset_backoff(Some(Duration::from_secs(4))));
        assert!(reconnect_should_reset_backoff(Some(Duration::from_secs(5))));

        // Flapping connect-then-drop must keep growing the backoff.
        let mut backoff =
            ReconnectBackoff::new(DEFAULT_RECONNECT_BASE_MS, DEFAULT_RECONNECT_MAX_DELAY_MS);
        let mut failure_count = 0u64;
        for _ in 0..3 {
            if reconnect_should_reset_backoff(Some(Duration::from_millis(5))) {
                backoff.reset();
                failure_count = 0;
            }
            failure_count += 1;
            let _ = backoff.register_failure();
        }
        assert_eq!(failure_count, 3);
        assert_eq!(backoff.current_ms, 4_000);

        // A session that stayed healthy for the stability window resets the state.
        if reconnect_should_reset_backoff(Some(Duration::from_secs(
            RECONNECT_STABLE_SESSION_SECS,
        ))) {
            backoff.reset();
            failure_count = 0;
        }
        assert_eq!(failure_count, 0);
        assert_eq!(backoff.current_ms, DEFAULT_RECONNECT_BASE_MS);
    }

    #[test]
    fn reconnect_stability_measures_connected_uptime_not_total_attempt_duration() {
        // A slow handshake can take a long time before `Connected`; once
        // connected for only <5s the backoff must not reset.
        let attempt_started = Instant::now() - Duration::from_secs(120);
        assert!(attempt_started.elapsed() >= Duration::from_secs(120));
        let recently_connected = Mutex::new(Some(Instant::now()));
        let connected_elapsed = connected_uptime(&recently_connected);
        assert!(connected_elapsed.is_some_and(|d| d < Duration::from_secs(5)));
        assert!(!reconnect_should_reset_backoff(connected_elapsed));

        // Never reaching Connected also never resets.
        assert!(!reconnect_should_reset_backoff(connected_uptime(&Mutex::new(
            None
        ))));

        // Genuine connected uptime of >=5s resets.
        let stable_connection = Mutex::new(Some(Instant::now() - Duration::from_secs(5)));
        let stable_elapsed = connected_uptime(&stable_connection);
        assert!(stable_elapsed.is_some_and(|d| d >= Duration::from_secs(5)));
        assert!(reconnect_should_reset_backoff(stable_elapsed));
    }

    #[test]
    fn reconnect_backoff_honors_max_delay_below_default_base() {
        let mut backoff = ReconnectBackoff::new(DEFAULT_RECONNECT_BASE_MS, 100);
        assert_eq!(backoff.base_ms, 100);
        assert_eq!(backoff.max_ms, 100);
        for _ in 0..6 {
            let delay = backoff.register_failure();
            assert!(
                delay <= Duration::from_millis(100),
                "delay {delay:?} exceeded --reconnect-max-delay-ms 100"
            );
        }
        assert_eq!(backoff.register_failure(), Duration::from_millis(100));
        backoff.reset();
        assert_eq!(backoff.current_ms, 100);
        assert_eq!(backoff.register_failure(), Duration::from_millis(100));

        // CLI accepts a cap below the default base; 0 remains rejected.
        let cfg = parse_connect_args(
            &to_args(&["--reconnect", "--reconnect-max-delay-ms", "100"]),
            |_| None,
        )
        .unwrap();
        assert_eq!(cfg.reconnect_max_delay_ms, 100);
    }

    #[test]
    fn reconnect_max_delay_flag_rejects_missing_non_numeric_and_zero_values() {
        let no_env = |_: &str| None;
        for bad in [
            vec!["--reconnect", "--reconnect-max-delay-ms"],
            vec!["--reconnect", "--reconnect-max-delay-ms", "abc"],
            vec!["--reconnect", "--reconnect-max-delay-ms", "0"],
            vec!["--reconnect", "--reconnect-max-delay-ms", "-5"],
            vec!["--reconnect", "--reconnect-max-delay-ms", ""],
        ] {
            let err = parse_connect_args(&to_args(&bad), no_env)
                .expect_err("must reject invalid --reconnect-max-delay-ms");
            assert!(
                format!("{err:#}").contains("--reconnect-max-delay-ms"),
                "unexpected error: {err:#}"
            );
        }
    }

    #[test]
    fn parse_connect_args_reads_reconnect_flag_env_and_max_delay() {
        let no_env = |_: &str| None;

        let defaults = parse_connect_args(&to_args(&[]), no_env).unwrap();
        assert!(!defaults.reconnect);
        assert_eq!(defaults.reconnect_max_delay_ms, 10_000);

        let flag = parse_connect_args(&to_args(&["--reconnect"]), no_env).unwrap();
        assert!(flag.reconnect);
        assert_eq!(flag.reconnect_max_delay_ms, 10_000);

        let env_on = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_RECONNECT" => Some("1".into()),
            _ => None,
        })
        .unwrap();
        assert!(env_on.reconnect);

        let env_off = parse_connect_args(&to_args(&[]), |k| match k {
            "FREEFALL_RECONNECT" => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert!(!env_off.reconnect);

        let custom_max = parse_connect_args(
            &to_args(&["--reconnect", "--reconnect-max-delay-ms", "2500"]),
            no_env,
        )
        .unwrap();
        assert!(custom_max.reconnect);
        assert_eq!(custom_max.reconnect_max_delay_ms, 2500);
    }

    #[test]
    fn build_doctor_json_has_expected_schema_and_no_secret_values() {
        let desktop = VirtualDesktopBounds {
            left: -1920,
            top: 0,
            width: 3840,
            height: 1080,
        };
        let displays = vec![
            DoctorDisplay::from_detail(&display_detail(1, -4720, -2264, 2160, 3840, 1.5)),
            DoctorDisplay::from_detail(&display_detail(2, 0, 0, 1920, 1080, 1.0)),
        ];
        let services = LocalServiceStatus {
            brain_8765: ServiceProbe {
                reachable: true,
                latency_ms: Some(1.2345),
            },
            grounder_8771: ServiceProbe {
                reachable: false,
                latency_ms: None,
            },
            verifier_8782: ServiceProbe {
                reachable: true,
                latency_ms: Some(0.5),
            },
            microplanner_8082: ServiceProbe {
                reachable: false,
                latency_ms: None,
            },
        };
        let credentials = [
            ("OPENROUTER_API_KEY", true),
            ("DEEPSEEK_API_KEY", false),
        ];
        let payload = build_doctor_json(
            true,
            &desktop,
            &displays,
            7,
            Path::new("C:\\Freefall\\freefall.exe"),
            &services,
            &credentials,
            true,
        );

        assert_eq!(payload["version"], json!(env!("CARGO_PKG_VERSION")));
        assert_eq!(payload["os"], json!(std::env::consts::OS));
        assert_eq!(payload["dpi_v2_enabled"], json!(true));
        assert_eq!(payload["virtual_desktop"]["width"], json!(3840));
        assert_eq!(payload["displays"].as_array().unwrap().len(), 2);
        let first = payload["displays"][0]
            .as_object()
            .expect("display entry object");
        for key in ["id", "origin", "scale", "width_pt", "height_pt", "rect_px"] {
            assert!(first.contains_key(key), "display entry missing {key}");
        }
        assert_eq!(first.len(), 6);
        let rect_px = first["rect_px"].as_array().expect("rect_px array");
        assert_eq!(rect_px.len(), 4);
        assert!(
            rect_px.iter().all(serde_json::Value::is_i64),
            "rect_px must contain 4 integers"
        );
        assert_eq!(first["rect_px"], json!([-4720, -2264, 2160, 3840]));
        assert_eq!(first["id"], json!(1));
        assert_eq!(first["width_pt"], json!(1440.0));
        assert_eq!(first["height_pt"], json!(2560.0));
        assert_eq!(first["scale"], json!(1.5));
        assert_eq!(payload["voice_stt_ready"], json!(true));
        assert!(
            payload["voice_stt_ready"].is_boolean(),
            "voice_stt_ready must be strictly boolean"
        );
        assert_eq!(payload["visible_windows"], json!(7));
        assert_eq!(
            payload["brain_binary"],
            json!("C:\\Freefall\\freefall.exe")
        );

        let service_keys: Vec<&str> = payload["services"]
            .as_object()
            .expect("services object")
            .keys()
            .map(String::as_str)
            .collect();
        let expected_services = [
            ("brain_8765", 8765u16, true),
            ("grounder_8771", 8771, false),
            ("verifier_8782", 8782, true),
            ("microplanner_8082", 8082, false),
        ];
        for (key, port, reachable) in expected_services {
            let entry = payload["services"]
                .get(key)
                .unwrap_or_else(|| panic!("missing service key {key}"));
            assert_eq!(entry["reachable"], json!(reachable), "reachable for {key}");
            assert_eq!(entry["host"], json!("127.0.0.1"), "host for {key}");
            assert_eq!(entry["port"], json!(port), "port for {key}");
            let latency = entry
                .get("latency_ms")
                .unwrap_or_else(|| panic!("missing latency_ms for {key}"));
            if reachable {
                let ms = latency
                    .as_f64()
                    .unwrap_or_else(|| panic!("latency_ms for {key} must be numeric"));
                assert!(ms >= 0.0, "latency_ms for {key} must be non-negative");
                assert_eq!(
                    (ms * 100.0).round() / 100.0,
                    ms,
                    "latency_ms for {key} must be rounded to 2 decimals"
                );
            } else {
                assert!(latency.is_null(), "failed probe latency_ms must be null");
            }
        }
        assert_eq!(service_keys.len(), expected_services.len());
        assert_eq!(payload["services"]["brain_8765"]["latency_ms"], json!(1.23));
        assert_eq!(payload["services"]["verifier_8782"]["latency_ms"], json!(0.5));

        let creds = payload["credentials"]
            .as_object()
            .expect("credentials object");
        assert_eq!(creds.len(), credentials.len());
        for (name, present) in credentials {
            let value = creds.get(name).expect("credential name present");
            assert!(value.is_boolean(), "credential {name} must be boolean-only");
            assert_eq!(value, &json!(present));
        }
        assert!(
            creds.values().all(serde_json::Value::is_boolean),
            "credentials must never contain secret values"
        );
    }

    #[test]
    fn build_doctor_json_serializes_voice_stt_readiness_as_boolean_only() {
        let desktop = VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        };
        let services = LocalServiceStatus::default();
        for ready in [true, false] {
            let payload = build_doctor_json(
                true,
                &desktop,
                &[],
                0,
                Path::new("C:\\Freefall\\freefall.exe"),
                &services,
                &[],
                ready,
            );
            assert_eq!(payload["voice_stt_ready"], json!(ready));
            assert!(
                payload["voice_stt_ready"].is_boolean(),
                "voice_stt_ready must be strictly boolean"
            );
        }
    }

    #[test]
    fn headless_drive_approval_notice_triggers_only_for_drive_consent_without_auto() {
        let no_env = |_: &str| None;
        let expected = "note: headless Drive mode has no per-action confirm popup; pass --approval-mode auto (or FREEFALL_APPROVAL_MODE=auto) for drag/paste actions.";

        let drive = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        assert_eq!(headless_drive_approval_notice(&drive), Some(expected));

        let per_action = parse_connect_args(
            &to_args(&[
                "--mode",
                "drive",
                "--drive-consent",
                "--approval-mode",
                "per-action",
            ]),
            no_env,
        )
        .unwrap();
        assert_eq!(headless_drive_approval_notice(&per_action), Some(expected));

        let auto_flag = parse_connect_args(
            &to_args(&[
                "--mode",
                "drive",
                "--drive-consent",
                "--approval-mode",
                "auto",
            ]),
            no_env,
        )
        .unwrap();
        assert_eq!(headless_drive_approval_notice(&auto_flag), None);

        let auto_env = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            |key| (key == "FREEFALL_APPROVAL_MODE").then(|| "auto".to_string()),
        )
        .unwrap();
        assert_eq!(headless_drive_approval_notice(&auto_env), None);

        let dry_run = parse_connect_args(&to_args(&["--drive-consent"]), no_env).unwrap();
        assert_eq!(headless_drive_approval_notice(&dry_run), None);

        let background = parse_connect_args(
            &to_args(&["--mode", "background", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        assert_eq!(headless_drive_approval_notice(&background), None);

        let drive_without_consent =
            parse_connect_args(&to_args(&["--mode", "drive"]), no_env).unwrap();
        assert_eq!(headless_drive_approval_notice(&drive_without_consent), None);
    }

    #[test]
    fn os_cursor_hiding_stays_disabled_for_job_object_crash_safety() {
        let no_env = |_: &str| None;

        for args in [
            vec![],
            vec!["--mode", "background", "--drive-consent"],
            vec!["--mode", "drive", "--drive-consent", "--no-overlay"],
            vec!["--mode", "drive", "--drive-consent"],
        ] {
            let cfg = parse_connect_args(&to_args(&args), no_env).unwrap();
            assert!(!should_hide_os_cursor(true, cfg.overlay_enabled()));
            assert!(!should_hide_os_cursor(false, cfg.overlay_enabled()));
            assert!(!should_pin_drive_cursor(true, cfg.overlay_enabled()));
            assert!(!should_pin_drive_cursor(false, cfg.overlay_enabled()));
        }
    }

    #[test]
    fn parse_connect_args_reads_and_validates_approval_mode_flag_and_env() {
        let no_env = |_: &str| None;
        let cli = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent", "--approval-mode", "auto"]),
            no_env,
        )
        .unwrap();
        assert_eq!(cli.approval_mode.as_deref(), Some("auto"));

        let env_cfg = parse_connect_args(&to_args(&["--mode", "drive"]), |k| {
            (k == "FREEFALL_APPROVAL_MODE").then(|| "per_task".to_string())
        })
        .unwrap();
        assert_eq!(env_cfg.approval_mode.as_deref(), Some("per-task"));

        assert!(parse_connect_args(&to_args(&["--approval-mode", "bogus"]), no_env).is_err());
        assert!(parse_connect_args(&to_args(&[]), |k| {
            (k == "FREEFALL_APPROVAL_MODE").then(|| "bogus".to_string())
        })
        .is_err());
    }
}
