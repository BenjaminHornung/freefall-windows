//! Loopback command round-trip harness for the session transport.
//!
//! The measurement prints p50/p95 of a command round trip over a local echo
//! server; assertions stay structural (all commands answered, percentiles
//! ordered) so the suite never depends on wall-clock thresholds.

use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

use freefall_core::client::{InboundEvent, SessionClient};
use freefall_core::protocol::{BrainEvent, DisplayInfo, Envelope, SessionCreateData};

const COMMANDS: usize = 200;

fn create_data() -> SessionCreateData {
    SessionCreateData {
        client: "freefall-rust-latency-test".into(),
        displays: vec![DisplayInfo {
            id: 1,
            width_pt: 1280.0,
            height_pt: 720.0,
            scale: 1.0,
            origin: [0.0, 0.0],
        }],
        modes: vec!["dry-run".into()],
        mode: "dry-run".into(),
        input_backend: "windows".into(),
        drive_consent: false,
        approval_mode: None,
        target_app: None,
        capabilities: None,
    }
}

fn label_envelope(text: &str) -> String {
    serde_json::to_string(&Envelope::new(
        "computer.label.updated",
        Some("sess_latency".into()),
        0.0,
        serde_json::json!({ "label": text }),
    ))
    .expect("encode label envelope")
}

/// Echo server: answers `session.create`, mirrors every later text message.
async fn spawn_echo_server() -> (String, tokio::task::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let mut ws = tokio_tungstenite::accept_async(stream).await.expect("ws accept");
        let mut echoed = 0usize;
        while let Some(msg) = ws.next().await {
            let Ok(msg) = msg else { break };
            match msg {
                Message::Text(text) => {
                    let env: Envelope = serde_json::from_str(&text).expect("client envelope");
                    if env.kind == "session.create" {
                        let created = Envelope::new(
                            "session.created",
                            Some("sess_latency".into()),
                            0.0,
                            serde_json::json!({
                                "session": "sess_latency",
                                "brain": "freefall/0.2",
                                "provider": "echo",
                                "decider": "local",
                            }),
                        );
                        let out = serde_json::to_string(&created).expect("encode created");
                        if ws.send(Message::Text(out.into())).await.is_err() {
                            break;
                        }
                        continue;
                    }
                    echoed += 1;
                    let text = env
                        .data
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let reply = label_envelope(&text);
                    if ws.send(Message::Text(reply.into())).await.is_err() {
                        break;
                    }
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
        echoed
    });
    (format!("ws://{addr}/v1/session"), handle)
}

fn percentile(sorted: &[Duration], pct: f64) -> Duration {
    let idx = (((sorted.len() as f64) * pct).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn report(label: &str, mut samples: Vec<Duration>) -> (Duration, Duration) {
    samples.sort();
    let p50 = percentile(&samples, 0.50);
    let p95 = percentile(&samples, 0.95);
    let max = *samples.last().unwrap();
    eprintln!(
        "{label}: n={} p50={:.3}ms p95={:.3}ms max={:.3}ms",
        samples.len(),
        p50.as_secs_f64() * 1000.0,
        p95.as_secs_f64() * 1000.0,
        max.as_secs_f64() * 1000.0
    );
    (p50, p95)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn command_round_trip_stays_answered_and_ordered() {
    let (url, server) = spawn_echo_server().await;
    let (handle, mut rx) = SessionClient::connect(&url, create_data())
        .await
        .expect("connect to echo server");

    // Sequential round trips: send one command, wait for its answer.
    let mut sequential = Vec::with_capacity(COMMANDS);
    for seq in 0..COMMANDS {
        let sent = Instant::now();
        handle
            .send_event("input.text.append", serde_json::json!({ "text": format!("c{seq}") }))
            .await
            .expect("send command");
        let answered = wait_for_label(&mut rx).await;
        assert!(answered.is_some(), "command {seq} was never answered");
        sequential.push(sent.elapsed());
    }

    // Pipelined burst: a frame write followed by a small envelope is the shape
    // that Nagle delays, so measure completion of a back-to-back burst too. Send
    // and receive run concurrently, otherwise the bounded client channels fill.
    let burst_started = Instant::now();
    let sender = async {
        for seq in 0..COMMANDS {
            handle
                .send_event("input.text.append", serde_json::json!({ "text": format!("b{seq}") }))
                .await
                .expect("send burst command");
        }
    };
    let receiver = async {
        let mut burst = Vec::with_capacity(COMMANDS);
        for seq in 0..COMMANDS {
            let answered = wait_for_label(&mut rx).await;
            assert!(answered.is_some(), "burst command {seq} was never answered");
            burst.push(burst_started.elapsed());
        }
        burst
    };
    let (_, burst) = tokio::join!(sender, receiver);

    let (p50, p95) = report("sequential command round trip", sequential);
    report("pipelined burst completion", burst);
    assert!(p50 <= p95, "percentiles must be ordered");

    let _ = handle.close().await;
    let echoed = server.await.expect("echo server join");
    assert_eq!(echoed, COMMANDS * 2, "echo server answered every command");
}

async fn wait_for_label(rx: &mut tokio::sync::mpsc::Receiver<InboundEvent>) -> Option<String> {
    loop {
        match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
            Ok(Some(InboundEvent::Json(BrainEvent::LabelUpdated { label, .. }, _))) => {
                return Some(label)
            }
            Ok(Some(_)) => continue,
            Ok(None) | Err(_) => return None,
        }
    }
}

#[test]
fn label_envelope_helper_roundtrips() {
    let env: Envelope = serde_json::from_str(&label_envelope("Ping3")).expect("decode");
    assert_eq!(env.kind, "computer.label.updated");
}
