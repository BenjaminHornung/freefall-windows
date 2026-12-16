use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use bytes::Bytes;
use freefall_core::client::{InboundEvent, SessionClient};
use freefall_core::protocol::{BrainEvent, DisplayInfo, MediaFrameMetaData, SessionCreateData};
use jpeg_encoder::{ColorType, Encoder};

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn freefall_binary() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");

    let posix_venv = repo_root.join("brain/.venv/bin/freefall");
    if posix_venv.is_file() {
        return posix_venv;
    }
    let win_venv = repo_root.join("brain/.venv/Scripts/freefall.exe");
    if win_venv.is_file() {
        return win_venv;
    }
    PathBuf::from("freefall")
}

fn reserve_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

fn make_test_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 3;
            rgb[idx] = ((x * 2) % 256) as u8;
            rgb[idx + 1] = ((y * 3) % 256) as u8;
            rgb[idx + 2] = 96;
        }
    }
    let mut out = Vec::new();
    let enc = Encoder::new(&mut out, 80);
    enc.encode(&rgb, w, h, ColorType::Rgb).expect("encode jpeg");
    out
}

#[tokio::test]
async fn rust_client_talks_to_python_brain_over_websocket() {
    if std::env::var("FREEFALL_SKIP_BRAIN_INTEROP").as_deref() == Ok("1")
        && std::env::var("FREEFALL_REQUIRE_BRAIN_INTEROP").as_deref() != Ok("1")
    {
        return;
    }
    let port = reserve_port();
    let temp_home = std::env::temp_dir().join(format!("freefall_interop_{port}"));
    let _ = std::fs::create_dir_all(&temp_home);

    let bin = freefall_binary();
    let child = Command::new(&bin)
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--provider",
            "fake:demo",
            "--decider",
            "local",
        ])
        .env("HOME", &temp_home)
        .env("USERPROFILE", &temp_home)
        .env("LOCALAPPDATA", &temp_home)
        .env("APPDATA", &temp_home)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn freefall serve");
    let _guard = ChildGuard(child);

    let url = format!("ws://127.0.0.1:{port}/v1/session");
    let create = SessionCreateData {
        client: "freefall-rust-interop-test".into(),
        displays: vec![DisplayInfo {
            id: 1,
            width_pt: 1280.0,
            height_pt: 720.0,
            scale: 1.0,
            origin: [0.0, 0.0],
        }],
        modes: vec!["dry-run".into(), "background".into(), "drive".into()],
        mode: "dry-run".into(),
        input_backend: "windows".into(),
        drive_consent: false,
        approval_mode: None,
        target_app: None,
        capabilities: Some(vec!["ax.query".into()]),
    };

    let deadline = Instant::now() + Duration::from_secs(12);
    let (handle, mut rx) = loop {
        match SessionClient::connect(&url, create.clone()).await {
            Ok(pair) => break pair,
            Err(_) if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(120)).await;
            }
            Err(e) => panic!("failed connecting to freefall serve at {url}: {e:#}"),
        }
    };

    assert!(!handle.session_id.is_empty());
    assert_eq!(handle.provider, "fake:demo");

    let jpeg = make_test_jpeg(320, 240);
    handle
        .send_jpeg_frame(
            Bytes::from(jpeg),
            Some(MediaFrameMetaData {
                seq: 0,
                display: Some(1),
                scale: Some(1.0),
                changed_rect: Some([0, 0, 320, 240]),
                region: None,
                windows: None,
            }),
        )
        .await
        .expect("send jpeg frame");

    handle
        .send_text_task("Open notepad and test")
        .await
        .expect("send text task");

    let mut saw_label = false;
    let mut saw_task_or_cmd = false;
    let wait_until = Instant::now() + Duration::from_secs(10);
    while Instant::now() < wait_until && !(saw_label && saw_task_or_cmd) {
        match tokio::time::timeout(Duration::from_millis(500), rx.recv()).await {
            Ok(Some(InboundEvent::Json(ev, _))) => match ev {
                BrainEvent::LabelUpdated { .. } => saw_label = true,
                BrainEvent::TaskUpdated { .. }
                | BrainEvent::Commands { .. }
                | BrainEvent::Say { .. } => saw_task_or_cmd = true,
                BrainEvent::Error { code, message } => {
                    panic!("brain sent unexpected error {code}: {message}")
                }
                _ => {}
            },
            Ok(Some(InboundEvent::Closed)) | Ok(None) => break,
            Ok(Some(_)) | Err(_) => {}
        }
    }

    let _ = handle.close().await;
    let _ = std::fs::remove_dir_all(&temp_home);
    assert!(saw_label, "expected computer.label.updated from Brain");
    assert!(saw_task_or_cmd, "expected task.updated or computer.commands from Brain");
}
