use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::Uri;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{client_async, connect_async, MaybeTlsStream, WebSocketStream};

use crate::media::{write_header_at, MediaFrame, MediaKind, HEADER_LEN};
use crate::protocol::{
    build_client_state, AxActResultData, AxResultData, BrainEvent, ClipboardResultData,
    CommandResultItem, Envelope, MediaFrameMetaData, OcrResultData, SessionCreateData,
    WindowOpResultData,
};

pub fn unix_ts_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone)]
pub enum OutboundWs {
    Text(String),
    Binary(Vec<u8>),
    Close,
}

#[derive(Debug, Clone)]
pub enum InboundEvent {
    Json(BrainEvent, Envelope),
    VoicePcm24k(MediaFrame),
    Closed,
}

#[derive(Debug, Clone)]
pub struct SessionHandle {
    pub session_id: String,
    pub brain: String,
    pub provider: String,
    pub decider: String,
    tx: mpsc::Sender<OutboundWs>,
    seq: std::sync::Arc<AtomicU32>,
    started: Instant,
}

impl SessionHandle {
    pub fn ts(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn next_seq(&self) -> u32 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    pub async fn send_event(&self, kind: &str, data: serde_json::Value) -> Result<()> {
        let env = Envelope::new(kind, Some(self.session_id.clone()), self.ts(), data);
        let text = serde_json::to_string(&env)?;
        self.tx
            .send(OutboundWs::Text(text))
            .await
            .map_err(|_| anyhow!("session websocket closed"))
    }

    /// Non-blocking variant of [`send_event`](Self::send_event) for
    /// best-effort real-time pushes (such as WinEvent notices during a popup
    /// storm): returns `Ok(false)` when the bounded outbound queue is full and
    /// only errors when the websocket writer is gone.
    pub fn try_send_event(&self, kind: &str, data: serde_json::Value) -> Result<bool> {
        let env = Envelope::new(kind, Some(self.session_id.clone()), self.ts(), data);
        let text = serde_json::to_string(&env)?;
        match self.tx.try_send(OutboundWs::Text(text)) {
            Ok(()) => Ok(true),
            Err(mpsc::error::TrySendError::Full(_)) => Ok(false),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(anyhow!("session websocket closed"))
            }
        }
    }

    pub async fn send_jpeg_frame(&self, jpeg: Bytes, meta: Option<MediaFrameMetaData>) -> Result<u32> {
        let seq = self.next_seq();
        let ts = self.ts();
        let frame = MediaFrame {
            kind: MediaKind::Jpeg,
            ts,
            seq,
            payload: jpeg,
        };
        let encoded = frame.encode()?;
        self.tx
            .send(OutboundWs::Binary(encoded))
            .await
            .map_err(|_| anyhow!("session websocket closed"))?;

        let meta_payload = match meta {
            Some(mut m) => {
                m.seq = seq;
                serde_json::to_value(m)?
            }
            None => json!({ "seq": seq }),
        };
        self.send_event("media.frame.meta", meta_payload).await?;
        Ok(seq)
    }

    /// Zero-copy binary send where `framed[..HEADER_LEN]` is reserved for the 13-byte header
    /// and `framed[HEADER_LEN..]` already holds the encoded JPEG payload.
    pub async fn send_jpeg_framed(&self, mut framed: Vec<u8>, meta: Option<MediaFrameMetaData>) -> Result<u32> {
        anyhow::ensure!(
            framed.len() >= HEADER_LEN,
            "framed JPEG buffer shorter than header ({} < {HEADER_LEN})",
            framed.len()
        );
        let seq = self.next_seq();
        let ts = self.ts();
        write_header_at(MediaKind::Jpeg, ts, seq, &mut framed)?;
        self.tx
            .send(OutboundWs::Binary(framed))
            .await
            .map_err(|_| anyhow!("session websocket closed"))?;

        let meta_payload = match meta {
            Some(mut m) => {
                m.seq = seq;
                serde_json::to_value(m)?
            }
            None => json!({ "seq": seq }),
        };
        self.send_event("media.frame.meta", meta_payload).await?;
        Ok(seq)
    }

    pub async fn send_pcm16_audio(&self, pcm16: Bytes) -> Result<()> {
        let seq = self.next_seq();
        let frame = MediaFrame {
            kind: MediaKind::Pcm16,
            ts: self.ts(),
            seq,
            payload: pcm16,
        };
        self.tx
            .send(OutboundWs::Binary(frame.encode()?))
            .await
            .map_err(|_| anyhow!("session websocket closed"))
    }

    pub async fn send_audio_end(&self) -> Result<()> {
        self.send_event("input.audio.end", json!({})).await
    }

    pub async fn send_text_task(&self, text: &str) -> Result<()> {
        self.send_event("input.text.append", json!({ "text": text })).await
    }

    pub async fn send_client_state(&self, held: &[String], drive_consent: Option<bool>) -> Result<()> {
        self.send_event("client.state", build_client_state(held, drive_consent)).await
    }

    pub async fn send_command_results(&self, results: Vec<CommandResultItem>) -> Result<()> {
        self.send_event("computer.command.results", json!({ "results": results })).await
    }

    pub async fn send_nack(&self, scope: &str, cmd_ids: Vec<String>) -> Result<()> {
        self.send_event("computer.input.nack", json!({ "scope": scope, "cmd_ids": cmd_ids })).await
    }

    pub async fn send_confirm_reply(&self, confirm_id: &str, approved: bool) -> Result<()> {
        self.send_event(
            "confirm.reply",
            json!({ "confirm_id": confirm_id, "approved": approved }),
        )
        .await
    }

    pub async fn send_ax_result(&self, result: AxResultData) -> Result<()> {
        self.send_event("ax.result", serde_json::to_value(result)?).await
    }

    pub async fn send_ax_act_result(&self, result: AxActResultData) -> Result<()> {
        self.send_event("ax.act.result", serde_json::to_value(result)?).await
    }

    pub async fn send_ocr_result(&self, result: OcrResultData) -> Result<()> {
        self.send_event("ocr.result", serde_json::to_value(result)?).await
    }

    pub async fn send_window_op_result(&self, result: WindowOpResultData) -> Result<()> {
        self.send_event("window.op.result", serde_json::to_value(result)?).await
    }

    pub async fn send_clipboard_result(&self, result: ClipboardResultData) -> Result<()> {
        self.send_event("clipboard.result", serde_json::to_value(result)?).await
    }

    pub async fn send_window_event(&self, kind: &str, title: &str, exe: &str) -> Result<()> {
        self.send_event(
            "window.event",
            json!({ "kind": kind, "title": title, "exe": exe }),
        )
        .await
    }

    pub async fn close(&self) -> Result<()> {
        let _ = self.tx.send(OutboundWs::Close).await;
        Ok(())
    }
}

pub struct SessionClient;

/// Dial the plaintext session endpoint so `TCP_NODELAY` is already set when the
/// WebSocket handshake runs. `tokio-tungstenite`'s own connector leaves Nagle at
/// the OS default, which holds a small envelope back until the previous write is
/// acknowledged: every media frame is followed by its `media.frame.meta`
/// envelope, and a busy Brain delays that ACK by a full round trip.
async fn dial_plaintext(uri: &Uri) -> Result<TcpStream> {
    let host = uri
        .host()
        .ok_or_else(|| anyhow!("websocket url without host: {uri}"))?;
    let port = uri.port_u16().unwrap_or(80);
    let tcp = TcpStream::connect((host, port)).await.with_context(|| {
        format!("failed connecting to Freefall Brain at {host}:{port}")
    })?;
    tcp.set_nodelay(true).context("failed enabling TCP_NODELAY")?;
    Ok(tcp)
}

impl SessionClient {
    pub async fn connect(
        url: &str,
        create_data: SessionCreateData,
    ) -> Result<(SessionHandle, mpsc::Receiver<InboundEvent>)> {
        let mut req = url.into_client_request().context("invalid websocket url")?;
        // Freefall Brain serves with origins=[None], so explicitly ensure no Origin header is sent.
        req.headers_mut().remove("Origin");

        let (ws_stream, _) = if req.uri().scheme_str() == Some("ws") {
            let tcp = dial_plaintext(req.uri()).await?;
            client_async(req, MaybeTlsStream::Plain(tcp))
                .await
                .with_context(|| format!("failed connecting to Freefall Brain at {url}"))?
        } else {
            // TLS endpoints keep the library connector: the TLS wrapper owns the
            // socket, so the option is not reachable before the handshake.
            connect_async(req)
                .await
                .with_context(|| format!("failed connecting to Freefall Brain at {url}"))?
        };

        Self::handshake(ws_stream, create_data).await
    }

    async fn handshake(
        mut ws: WebSocketStream<MaybeTlsStream<TcpStream>>,
        create_data: SessionCreateData,
    ) -> Result<(SessionHandle, mpsc::Receiver<InboundEvent>)> {
        let started = Instant::now();
        let create_env = Envelope::new(
            "session.create",
            None,
            0.0,
            serde_json::to_value(&create_data)?,
        );
        ws.send(Message::Text(serde_json::to_string(&create_env)?.into()))
            .await
            .context("failed sending session.create")?;

        let first = loop {
            match ws.next().await {
                Some(Ok(Message::Text(txt))) => {
                    let env: Envelope = serde_json::from_str(&txt)?;
                    if env.kind == "session.created" {
                        break env;
                    }
                    if env.kind == "error" {
                        return Err(anyhow!("brain refused session: {}", env.data));
                    }
                }
                Some(Ok(Message::Close(frame))) => {
                    return Err(anyhow!("brain closed during handshake: {frame:?}"));
                }
                Some(Ok(_)) => continue,
                Some(Err(e)) => return Err(anyhow!("websocket error during handshake: {e}")),
                None => return Err(anyhow!("brain closed stream before session.created")),
            }
        };

        let created = BrainEvent::from_envelope(&first)?;
        let (session_id, brain, provider, decider) = match created {
            BrainEvent::SessionCreated {
                session,
                brain,
                provider,
                decider,
            } => (session, brain, provider, decider),
            _ => unreachable!(),
        };

        let (out_tx, mut out_rx) = mpsc::channel::<OutboundWs>(64);
        let (in_tx, in_rx) = mpsc::channel::<InboundEvent>(64);

        let (mut sink, mut stream) = ws.split();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    outbound = out_rx.recv() => {
                        match outbound {
                            Some(OutboundWs::Text(t)) => {
                                if sink.send(Message::Text(t.into())).await.is_err() {
                                    break;
                                }
                            }
                            Some(OutboundWs::Binary(b)) => {
                                if sink.send(Message::Binary(b.into())).await.is_err() {
                                    break;
                                }
                            }
                            Some(OutboundWs::Close) | None => {
                                let _ = sink.send(Message::Close(None)).await;
                                break;
                            }
                        }
                    }
                    inbound = stream.next() => {
                        match inbound {
                            Some(Ok(Message::Text(txt))) => {
                                if let Ok(env) = serde_json::from_str::<Envelope>(&txt) {
                                    if let Ok(ev) = BrainEvent::from_envelope(&env) {
                                        if in_tx.send(InboundEvent::Json(ev, env)).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            Some(Ok(Message::Binary(bin))) => {
                                if let Ok(mf) = MediaFrame::decode(&bin) {
                                    if mf.kind == MediaKind::Voice {
                                        if in_tx.send(InboundEvent::VoicePcm24k(mf)).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                                let _ = in_tx.send(InboundEvent::Closed).await;
                                break;
                            }
                            Some(Ok(_)) => {}
                        }
                    }
                }
            }
        });

        Ok((
            SessionHandle {
                session_id,
                brain,
                provider,
                decider,
                tx: out_tx,
                seq: std::sync::Arc::new(AtomicU32::new(1)),
                started,
            },
            in_rx,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dialed_session_socket_enables_tcp_nodelay() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let uri: Uri = format!("ws://{addr}/v1/session").parse().unwrap();

        let dialed = dial_plaintext(&uri).await.unwrap();
        assert!(dialed.nodelay().unwrap(), "session socket must have TCP_NODELAY set");

        // A plain connect keeps the OS default, so the assertion above proves a difference.
        let default_socket = TcpStream::connect(addr).await.unwrap();
        assert!(!default_socket.nodelay().unwrap());
    }

    #[tokio::test]
    async fn try_send_event_reports_full_without_blocking_and_closed_as_error() {
        let (tx, rx) = mpsc::channel::<OutboundWs>(1);
        let handle = SessionHandle {
            session_id: "s_test".into(),
            brain: "test".into(),
            provider: "test".into(),
            decider: "test".into(),
            tx,
            seq: std::sync::Arc::new(AtomicU32::new(1)),
            started: Instant::now(),
        };

        assert!(handle
            .try_send_event("window.event", json!({ "n": 1 }))
            .unwrap());
        // Queue is saturated; the next push must return Ok(false) immediately
        // instead of awaiting capacity.
        let started = Instant::now();
        assert!(!handle
            .try_send_event("window.event", json!({ "n": 2 }))
            .unwrap());
        assert!(started.elapsed() < std::time::Duration::from_millis(100));

        // A closed outbound channel is reported as an error.
        drop(rx);
        assert!(handle
            .try_send_event("window.event", json!({ "n": 3 }))
            .is_err());
    }
}
