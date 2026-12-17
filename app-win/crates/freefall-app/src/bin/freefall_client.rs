use std::net::TcpStream;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use freefall_app::cursor_hide::{
    parse_restore_cursor_args, run_restore_cursor_on_exit, OsCursorHider,
    RESTORE_CURSOR_SUBCOMMAND,
};
use freefall_app::overlay::{state_from_label, OverlayBuddyState, OverlayManager};
use freefall_app::{
    find_freefall_brain_executable, read_all_credential_statuses,
    run_client_session_with_drive_options, DriveVisualState, SessionDriveOptions, SessionRunConfig,
    UiBridgeEvent, UiCommand,
};
use freefall_core::frame_gate::FrameGate;
use freefall_core::activity::ActivityGate;
use freefall_core::traits::{Capturer, PixelFormat};
use freefall_win_sys::capture::{
    bgra_to_rgba_in_place, downscale_4ch_max_edge, encode_jpeg_into, encode_jpeg_rgba, WinCapturer,
};
use freefall_win_sys::displays::{enumerate_displays, virtual_desktop_bounds};
use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
use freefall_win_sys::window_find::list_visible_windows;
use serde_json::json;
use tokio::sync::mpsc;

fn print_help() {
    println!(
        "freefall-client — Windows headless client for Freefall Brain\n\n\
         USAGE:\n\
         \tfreefall-client doctor\n\
         \tfreefall-client workspace\n\
         \tfreefall-client bench-capture [--frames 30] [--display 1] [--target-app APP] [--quality 72] [--width W --height H] [--max-edge M]\n\
         \tfreefall-client connect [--url ws://127.0.0.1:8765/v1/session] [--mode dry-run|background|drive] [--drive-consent] [--no-overlay] [--no-drive-prompt] [--target-app APP] [--keep-awake] [--fps 4] [--max-edge 1366] [--text PROMPT]\n\n\
         ENV (connect):\n\
         \tFREEFALL_NO_OVERLAY=1       Disable Drive HUD, Canopy-Orange border and Drop cursor overlay\n\
         \tFREEFALL_NO_DRIVE_PROMPT=1  Skip pre-Drive confirmation dialog (for CI/benchmarks)"
    );
}

fn run_doctor() -> Result<()> {
    let dpi_ok = ensure_per_monitor_dpi_aware();
    let displays = enumerate_displays()?;
    let desktop = virtual_desktop_bounds();
    let windows = list_visible_windows()?;
    let brain_bin = find_freefall_brain_executable();
    let brain_reachable = TcpStream::connect_timeout(
        &"127.0.0.1:8765".parse().unwrap(),
        Duration::from_millis(250),
    )
    .is_ok();

    println!("freefall-client doctor");
    println!("  per-monitor DPI v2: {}", if dpi_ok { "enabled" } else { "stub/non-win" });
    println!(
        "  virtual desktop:    {}x{} at ({}, {})",
        desktop.width, desktop.height, desktop.left, desktop.top
    );
    println!("  displays ({}):", displays.len());
    for d in &displays {
        println!(
            "    - id={} {:.0}x{:.0}pt scale={:.2} origin=({:.0},{:.0})",
            d.id, d.width_pt, d.height_pt, d.scale, d.origin[0], d.origin[1]
        );
    }
    println!("  visible windows:    {}", windows.len());
    println!("  brain binary:       {}", brain_bin.display());
    println!(
        "  brain 127.0.0.1:8765: {}",
        if brain_reachable { "reachable" } else { "not running" }
    );
    println!("  credentials (names only, never secrets):");
    for (name, present) in read_all_credential_statuses() {
        println!("    - {:<22} {}", name, if present { "set" } else { "missing" });
    }
    Ok(())
}

fn run_workspace() -> Result<()> {
    let _ = ensure_per_monitor_dpi_aware();
    let displays = enumerate_displays()?;
    let workspace_status = freefall_win_sys::workspace::detect_workspace_status();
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
}

impl ConnectCliConfig {
    fn overlay_enabled(&self) -> bool {
        self.mode == "drive" && !self.no_overlay
    }

    fn drive_prompt_enabled(&self) -> bool {
        self.mode == "drive" && self.drive_consent && !self.no_drive_prompt
    }
}

fn should_hide_os_cursor(drive_active: bool, overlay_active: bool) -> bool {
    drive_active && overlay_active
}

fn parse_connect_args(
    args: &[String],
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<ConnectCliConfig> {
    let env_max_edge = env_lookup("FREEFALL_MAX_EDGE")
        .and_then(|v| v.parse::<u32>().ok())
        .map(|v| (v > 0).then_some(v))
        .unwrap_or(Some(1366));
    let mut cfg = ConnectCliConfig {
        url: "ws://127.0.0.1:8765/v1/session".into(),
        mode: "dry-run".into(),
        drive_consent: false,
        approval_mode: env_lookup("FREEFALL_APPROVAL_MODE"),
        target_app: None,
        keep_awake: false,
        fps: 4.0,
        max_edge: env_max_edge,
        initial_text: None,
        no_overlay: env_flag_enabled(env_lookup("FREEFALL_NO_OVERLAY").as_deref()),
        no_drive_prompt: env_flag_enabled(env_lookup("FREEFALL_NO_DRIVE_PROMPT").as_deref()),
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
            "--no-overlay" => cfg.no_overlay = true,
            "--no-drive-prompt" => cfg.no_drive_prompt = true,
            "--keep-awake" => cfg.keep_awake = true,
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

async fn run_connect(args: &[String]) -> Result<()> {
    let cli_cfg = parse_connect_args(args, |key| std::env::var(key).ok())?;
    let overlay = if cli_cfg.overlay_enabled() {
        match OverlayManager::new(true) {
            Ok(ov) => Some(ov),
            Err(err) => {
                eprintln!("warning: drive overlay unavailable: {err:#}");
                None
            }
        }
    } else {
        None
    };

    let drive_consent = cli_cfg.drive_consent;
    let prompt_before_drive = cli_cfg.drive_prompt_enabled();
    let drive_opts = SessionDriveOptions {
        prompt_before_drive,
        ..SessionDriveOptions::default()
    };
    let cfg = SessionRunConfig {
        url: cli_cfg.url,
        mode: cli_cfg.mode,
        drive_consent: cli_cfg.drive_consent,
        approval_mode: cli_cfg.approval_mode,
        target_app: cli_cfg.target_app,
        keep_awake: cli_cfg.keep_awake,
        fps: cli_cfg.fps,
        max_edge: cli_cfg.max_edge,
        initial_text: cli_cfg.initial_text,
        activity: std::sync::Arc::new(ActivityGate::new()),
    };

    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

    let logger = tokio::spawn(async move {
        let mut drive_visual = DriveVisualState::new(prompt_before_drive);
        let mut cursor_hider = OsCursorHider::new();
        let mut last_drive_active = false;
        let sync_drive_visuals = |overlay: &Option<OverlayManager>,
                                  cursor_hider: &mut OsCursorHider,
                                  last: &mut bool,
                                  active: bool| {
            if *last != active {
                *last = active;
                if let Some(ov) = overlay.as_ref() {
                    ov.set_drive_border(active);
                    ov.set_drive_cursor_pinned(active);
                }
                cursor_hider.set_hidden(should_hide_os_cursor(active, overlay.is_some()));
            }
        };

        while let Some(ev) = ui_rx.recv().await {
            match ev {
                UiBridgeEvent::Connected { session_id, provider } => {
                    if let Some(ov) = overlay.as_ref() {
                        ov.set_status("Listening", OverlayBuddyState::Listening);
                    }
                    if drive_consent {
                        let active = drive_visual.on_connected();
                        sync_drive_visuals(&overlay, &mut cursor_hider, &mut last_drive_active, active);
                    }
                    println!("connected: session={session_id} provider={provider}");
                }
                UiBridgeEvent::Label(l) => {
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
                        ov.set_speech(&t, 4200);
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
                UiBridgeEvent::WorkspaceStatus(_) | UiBridgeEvent::VoiceState { .. } => {}
                UiBridgeEvent::Confirm(c) => {
                    println!("confirm.request ({}): {} -> auto-denying in headless mode", c.confirm_id, c.summary);
                    let _ = cmd_tx.send(UiCommand::ConfirmReply {
                        confirm_id: c.confirm_id,
                        approved: false,
                    });
                }
                UiBridgeEvent::Log(msg) => {
                    if msg.starts_with("Interrupt:") {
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
        cursor_hider.set_hidden(false);
        if let Some(ov) = overlay.as_ref() {
            ov.set_drive_border(false);
            ov.set_drive_cursor_pinned(false);
        }
        drop(cursor_hider);
        drop(overlay);
    });

    let session_res = run_client_session_with_drive_options(cfg, drive_opts, ui_tx, cmd_rx).await;
    let _ = logger.await;
    session_res
}

fn run_restore_cursor_watchdog(args: &[String]) -> Result<()> {
    let pid = parse_restore_cursor_args(args)?;
    run_restore_cursor_on_exit(pid)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(RESTORE_CURSOR_SUBCOMMAND) {
        return run_restore_cursor_watchdog(&args[2..]);
    }

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    match args.get(1).map(String::as_str) {
        Some("doctor") => run_doctor(),
        Some("workspace") => run_workspace(),
        Some("bench-capture") => run_bench_capture(&args[2..]),
        Some("connect") => tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?
            .block_on(run_connect(&args[2..])),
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
    fn os_cursor_hiding_requires_active_drive_and_enabled_overlay() {
        let no_env = |_: &str| None;

        // Dry-run and background never enable overlay -> never hide OS cursor.
        let dry = parse_connect_args(&to_args(&[]), no_env).unwrap();
        assert!(!should_hide_os_cursor(true, dry.overlay_enabled()));

        let bg = parse_connect_args(
            &to_args(&["--mode", "background", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        assert!(!should_hide_os_cursor(true, bg.overlay_enabled()));

        // Drive with --no-overlay must NEVER hide the real OS cursor.
        let no_ov = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent", "--no-overlay"]),
            no_env,
        )
        .unwrap();
        assert!(!should_hide_os_cursor(true, no_ov.overlay_enabled()));

        // Drive with overlay active hides only while drive_active is true, and restores immediately on pause/wait/interrupt/disconnect.
        let drive = parse_connect_args(
            &to_args(&["--mode", "drive", "--drive-consent"]),
            no_env,
        )
        .unwrap();
        let mut visual = DriveVisualState::new(drive.drive_prompt_enabled());
        assert!(!should_hide_os_cursor(visual.on_connected(), drive.overlay_enabled()));
        assert!(should_hide_os_cursor(visual.on_label("Acting"), drive.overlay_enabled()));
        assert!(!should_hide_os_cursor(visual.on_label("Paused"), drive.overlay_enabled()));
        assert!(should_hide_os_cursor(visual.on_pointer_activity(), drive.overlay_enabled()));
        assert!(!should_hide_os_cursor(visual.on_label("Waiting for you"), drive.overlay_enabled()));
        assert!(should_hide_os_cursor(visual.on_pointer_activity(), drive.overlay_enabled()));
        assert!(!should_hide_os_cursor(visual.on_log("Interrupt: user-input"), drive.overlay_enabled()));
        assert!(should_hide_os_cursor(visual.on_pointer_activity(), drive.overlay_enabled()));
        assert!(!should_hide_os_cursor(visual.on_disconnected(), drive.overlay_enabled()));
    }
}
