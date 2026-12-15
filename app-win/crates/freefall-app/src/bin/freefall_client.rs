use std::net::TcpStream;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use freefall_app::{
    find_freefall_brain_executable, read_all_credential_statuses, run_client_session,
    SessionRunConfig, UiBridgeEvent, UiCommand,
};
use freefall_core::traits::Capturer;
use freefall_win_sys::capture::WinCapturer;
use freefall_win_sys::displays::{enumerate_displays, virtual_desktop_bounds};
use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
use freefall_win_sys::window_find::list_visible_windows;
use tokio::sync::mpsc;

fn print_help() {
    println!(
        "freefall-client — Windows headless client for Freefall Brain\n\n\
         USAGE:\n\
         \tfreefall-client doctor\n\
         \tfreefall-client bench-capture [--frames 30] [--display 1] [--target-app APP] [--quality 72]\n\
         \tfreefall-client connect [--url ws://127.0.0.1:8765/v1/session] [--mode dry-run|background|drive] [--drive-consent] [--target-app APP] [--keep-awake] [--fps 4] [--text PROMPT]"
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

fn run_bench_capture(args: &[String]) -> Result<()> {
    let mut frames = 30usize;
    let mut display_id = 1u32;
    let mut quality = 72u8;
    let mut target_app: Option<String> = None;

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
            other => bail!("unknown flag {other}"),
        }
        i += 1;
    }

    let _ = ensure_per_monitor_dpi_aware();
    let mut cap = WinCapturer::new(quality);
    let mut times_ms = Vec::with_capacity(frames);
    let mut last_bytes = 0usize;
    let mut last_dim = (0u32, 0u32);

    for _ in 0..frames.max(1) {
        let t0 = Instant::now();
        let f = cap.capture(display_id, target_app.as_deref())?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_bytes = f.jpeg.len();
        last_dim = (f.width, f.height);
    }

    times_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = times_ms[times_ms.len() / 2];
    let p95 = times_ms[((times_ms.len() - 1) * 95) / 100];
    let max = *times_ms.last().unwrap_or(&0.0);
    println!(
        "bench-capture {} frames ({}x{}, {} bytes JPEG): p50={:.2}ms p95={:.2}ms max={:.2}ms",
        frames, last_dim.0, last_dim.1, last_bytes, p50, p95, max
    );
    Ok(())
}

async fn run_connect(args: &[String]) -> Result<()> {
    let mut cfg = SessionRunConfig {
        url: "ws://127.0.0.1:8765/v1/session".into(),
        mode: "dry-run".into(),
        drive_consent: false,
        target_app: None,
        keep_awake: false,
        fps: 4.0,
        initial_text: None,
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
            "--keep-awake" => cfg.keep_awake = true,
            "--target-app" => {
                i += 1;
                cfg.target_app = args.get(i).cloned();
            }
            "--fps" => {
                i += 1;
                cfg.fps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4.0);
            }
            "--text" => {
                i += 1;
                cfg.initial_text = args.get(i).cloned();
            }
            other => bail!("unknown flag {other}"),
        }
        i += 1;
    }

    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

    let logger = tokio::spawn(async move {
        while let Some(ev) = ui_rx.recv().await {
            match ev {
                UiBridgeEvent::Connected { session_id, provider } => {
                    println!("connected: session={session_id} provider={provider}");
                }
                UiBridgeEvent::Label(l) => println!("label: {l}"),
                UiBridgeEvent::Say(t) => println!("say: {t}"),
                UiBridgeEvent::InkRect { rect, ttl_ms } => {
                    println!("ink.draw: rect={rect:?} ttl={ttl_ms}ms");
                }
                UiBridgeEvent::Confirm(c) => {
                    println!("confirm.request ({}): {} -> auto-denying in headless mode", c.confirm_id, c.summary);
                    let _ = cmd_tx.send(UiCommand::ConfirmReply {
                        confirm_id: c.confirm_id,
                        approved: false,
                    });
                }
                UiBridgeEvent::Log(msg) => println!("{msg}"),
                UiBridgeEvent::Error(e) => eprintln!("error: {e}"),
                UiBridgeEvent::Disconnected => break,
            }
        }
    });

    run_client_session(cfg, ui_tx, cmd_rx).await?;
    let _ = logger.await;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("doctor") => run_doctor(),
        Some("bench-capture") => run_bench_capture(&args[2..]),
        Some("connect") => run_connect(&args[2..]).await,
        Some("-h") | Some("--help") | None => {
            print_help();
            Ok(())
        }
        Some(other) => bail!("unknown subcommand {other:?} (try --help)"),
    }
}
