use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Envelope {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    pub ts: f64,
    pub data: Value,
}

impl Envelope {
    pub fn new(kind: impl Into<String>, session: Option<String>, ts: f64, data: Value) -> Self {
        Self {
            kind: kind.into(),
            id: format!("evt_{}", uuid::Uuid::new_v4().simple()),
            session,
            ts,
            data,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DisplayInfo {
    pub id: u32,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub origin: [f64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionCreateData {
    pub client: String,
    pub displays: Vec<DisplayInfo>,
    pub modes: Vec<String>,
    pub mode: String,
    pub input_backend: String,
    pub drive_consent: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approval_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MediaFrameMetaData {
    pub seq: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_rect: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub windows: Option<Vec<[i32; 4]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CommandTarget {
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub display: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RemoteCommand {
    pub cmd_id: String,
    pub line: String,
    #[serde(default)]
    pub target: Option<CommandTarget>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub seq: Option<u64>,
    #[serde(default)]
    pub frame_seq: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CommandResultItem {
    pub cmd_id: String,
    pub at: f64,
    pub ok: bool,
    pub error: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aborted: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxElement {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub role: String,
    pub title: String,
    pub description: String,
    pub value: String,
    /// Toggle, selection or expand/collapse state, e.g. `"selected"` or `"unchecked"`.
    /// Reported separately because a control with its own `value` hides it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patterns: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_password: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluded: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxResultData {
    pub query_id: String,
    pub windows: Vec<[i32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<[i32; 2]>,
    pub elements: Vec<AxElement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub age_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_hwnd: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxActResultData {
    pub req_id: String,
    pub ok: bool,
    pub error: String,
    pub elapsed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readback: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_state: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OcrWord {
    pub text: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OcrLine {
    pub text: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<OcrWord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrResultData {
    pub query_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<[i32; 2]>,
    pub lines: Vec<OcrLine>,
    pub elapsed_ms: f64,
}

/// JPEG quality of a `capture.crop` reply when the request names none.
pub const CAPTURE_CROP_DEFAULT_QUALITY: u8 = 88;
/// Longest edge of a `capture.crop` reply when the request names none. An
/// explicit `max_edge` of 0 keeps the full native resolution.
pub const CAPTURE_CROP_DEFAULT_MAX_EDGE: u32 = 640;

/// Reply to `capture.crop`. A refusal carries only `id`, `ok` and `error`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CaptureCropResultData {
    pub id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jpeg_b64: Option<String>,
    /// Pixel size of the encoded JPEG.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// `[x, y, w, h]` that was cropped, in native capture pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_box: Option<[u32; 4]>,
    /// `[x, y, w, h]` as requested, in wire-frame pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_box: Option<[i32; 4]>,
    /// `[w, h]` of the whole native capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_size: Option<[u32; 2]>,
}

impl CaptureCropResultData {
    pub fn refused(id: String, error: impl Into<String>) -> Self {
        Self {
            id,
            error: Some(error.into()),
            ..Self::default()
        }
    }
}

/// Standard base64 (RFC 4648, padded) for binary payloads inside JSON events.
pub fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = (u32::from(chunk[0]) << 16)
            | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(chunk.get(2).copied().unwrap_or(0));
        for position in 0..4 {
            if position <= chunk.len() {
                let sextet = (group >> (18 - 6 * position)) & 0x3F;
                out.push(char::from(ALPHABET[sextet as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WindowOpResultData {
    pub req_id: String,
    pub ok: bool,
    pub error: String,
    pub data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClipboardResultData {
    pub req_id: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkspaceResultData {
    pub req_id: String,
    pub ok: bool,
    pub error: String,
    pub data: Value,
}

/// Push-to-talk edge event sent by a client to Brain on `voice.ptt` envelopes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoicePttEventData {
    pub active: bool,
    pub mode: String,
}

/// Voice mode/profile selection sent by a client to Brain on `voice.mode` envelopes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoiceModeData {
    pub mode: String,
    pub profile: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BrainEvent {
    SessionCreated {
        session: String,
        brain: String,
        provider: String,
        decider: String,
    },
    LabelUpdated {
        label: String,
        detail: Option<String>,
    },
    Commands {
        cmds: Vec<RemoteCommand>,
        turn: Option<u64>,
        frame_seq: Option<u64>,
    },
    ConfirmRequest {
        confirm_id: String,
        cmd_id: String,
        summary: String,
        countdown_s: u64,
    },
    InkDraw {
        shape: String,
        params: Value,
        color: String,
        ttl_ms: u64,
    },
    Say {
        text: String,
    },
    TaskUpdated {
        task_id: Value,
        state: String,
        title: String,
        notes: Value,
    },
    AxQuery {
        query_id: String,
        #[serde(default, skip_serializing_if = "is_false")]
        fresh: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_age_ms: Option<u64>,
    },
    AxAct {
        req_id: String,
        id: String,
        action: String,
        value: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state_id: Option<String>,
    },
    OcrQuery {
        query_id: String,
        query: Option<String>,
        rect: Option<[i32; 4]>,
    },
    /// Native-resolution detail of one region of the latest wire frame.
    CaptureCrop {
        id: String,
        /// `[x, y, w, h]` in wire-frame pixels; `None` when missing or malformed.
        wire_box: Option<[i32; 4]>,
        quality: u8,
        max_edge: u32,
    },
    WindowOp {
        req_id: String,
        op: String,
        target: Option<String>,
        exe: Option<String>,
        args: Vec<String>,
        background: bool,
        display_id: Option<u32>,
    },
    ClipboardOp {
        req_id: String,
        op: String,
        text: Option<String>,
    },
    WorkspaceOp {
        req_id: String,
        op: String,
        mode: Option<String>,
        target: Option<String>,
        exe: Option<String>,
        args: Vec<String>,
        display_id: Option<u32>,
        width: Option<i32>,
        height: Option<i32>,
        #[serde(default)]
        offscreen: Option<bool>,
    },
    ClockReport {
        cmd_id: String,
        obs: Option<f64>,
        inf: Option<f64>,
        disp: Option<f64>,
        app: Option<f64>,
    },
    SafetyStarted {
        cmd_id: String,
    },
    SafetyFinished {
        cmd_id: String,
        outcome: String,
    },
    VoiceState {
        state: String,
        mode: String,
        detail: String,
    },
    /// Stop agent speech now and drop all speech audio received so far.
    VoiceFlush,
    Error {
        code: String,
        message: String,
    },
    Other {
        kind: String,
        data: Value,
    },
}

impl BrainEvent {
    pub fn from_envelope(env: &Envelope) -> Result<Self, serde_json::Error> {
        let d = &env.data;
        Ok(match env.kind.as_str() {
            "session.created" => Self::SessionCreated {
                session: d.get("session").and_then(Value::as_str).unwrap_or_default().to_string(),
                brain: d.get("brain").and_then(Value::as_str).unwrap_or_default().to_string(),
                provider: d.get("provider").and_then(Value::as_str).unwrap_or_default().to_string(),
                decider: d.get("decider").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            "computer.label.updated" => Self::LabelUpdated {
                label: d.get("label").and_then(Value::as_str).unwrap_or("Listening").to_string(),
                detail: d.get("detail").and_then(Value::as_str).map(ToString::to_string),
            },
            "computer.commands" => {
                #[derive(Deserialize)]
                struct CmdsPayload {
                    cmds: Vec<RemoteCommand>,
                    #[serde(default)]
                    turn: Option<u64>,
                    #[serde(default)]
                    frame_seq: Option<u64>,
                }
                let parsed: CmdsPayload = serde_json::from_value(d.clone())?;
                Self::Commands {
                    cmds: parsed.cmds,
                    turn: parsed.turn,
                    frame_seq: parsed.frame_seq,
                }
            }
            "confirm.request" => Self::ConfirmRequest {
                confirm_id: d.get("confirm_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                cmd_id: d.get("cmd_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                summary: d.get("summary").and_then(Value::as_str).unwrap_or_default().to_string(),
                countdown_s: d.get("countdown_s").and_then(Value::as_u64).unwrap_or(60),
            },
            "ink.draw" => Self::InkDraw {
                shape: d.get("shape").and_then(Value::as_str).unwrap_or("rect").to_string(),
                params: d.get("params").cloned().unwrap_or(Value::Null),
                color: d.get("color").and_then(Value::as_str).unwrap_or("#4285ff").to_string(),
                ttl_ms: d.get("ttl_ms").and_then(Value::as_u64).unwrap_or(1200),
            },
            "say" => Self::Say {
                text: d.get("text").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            "task.updated" => Self::TaskUpdated {
                task_id: d.get("task_id").cloned().unwrap_or(Value::Null),
                state: d.get("state").and_then(Value::as_str).unwrap_or_default().to_string(),
                title: d.get("title").and_then(Value::as_str).unwrap_or_default().to_string(),
                notes: d.get("notes").cloned().unwrap_or_else(|| json!([])),
            },
            "ax.query" => Self::AxQuery {
                query_id: d.get("query_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                fresh: d.get("fresh").and_then(Value::as_bool).unwrap_or(false),
                max_age_ms: d.get("max_age_ms").and_then(Value::as_u64),
            },
            "ax.act" => Self::AxAct {
                req_id: d.get("req_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                id: d.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                action: d.get("action").and_then(Value::as_str).unwrap_or("invoke").to_string(),
                value: d.get("value").and_then(Value::as_str).map(ToString::to_string),
                state_id: d.get("state_id").and_then(Value::as_str).map(ToString::to_string),
            },
            "ocr.query" => Self::OcrQuery {
                query_id: d.get("query_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                query: d.get("query").and_then(Value::as_str).map(ToString::to_string),
                rect: d.get("rect").and_then(|v| serde_json::from_value::<[i32; 4]>(v.clone()).ok()),
            },
            "capture.crop" => Self::CaptureCrop {
                id: d.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                wire_box: d.get("box").and_then(|v| serde_json::from_value::<[i32; 4]>(v.clone()).ok()),
                quality: d
                    .get("quality")
                    .and_then(Value::as_u64)
                    .map_or(CAPTURE_CROP_DEFAULT_QUALITY, |quality| quality.min(100) as u8),
                max_edge: d
                    .get("max_edge")
                    .and_then(Value::as_u64)
                    .map_or(CAPTURE_CROP_DEFAULT_MAX_EDGE, |edge| {
                        u32::try_from(edge).unwrap_or(u32::MAX)
                    }),
            },
            "window.op" => Self::WindowOp {
                req_id: d.get("req_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                op: d.get("op").and_then(Value::as_str).unwrap_or_default().to_string(),
                target: d.get("target").and_then(Value::as_str).map(ToString::to_string),
                exe: d.get("exe").and_then(Value::as_str).map(ToString::to_string),
                args: d
                    .get("args")
                    .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
                    .unwrap_or_default(),
                background: d.get("background").and_then(Value::as_bool).unwrap_or(true),
                display_id: d.get("display_id").and_then(Value::as_u64).map(|v| v as u32),
            },
            "clipboard.op" => Self::ClipboardOp {
                req_id: d.get("req_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                op: d.get("op").and_then(Value::as_str).unwrap_or("read").to_string(),
                text: d.get("text").and_then(Value::as_str).map(ToString::to_string),
            },
            "workspace.op" => Self::WorkspaceOp {
                req_id: d.get("req_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                op: d.get("op").and_then(Value::as_str).unwrap_or_default().to_string(),
                mode: d.get("mode").and_then(Value::as_str).map(ToString::to_string),
                target: d.get("target").and_then(Value::as_str).map(ToString::to_string),
                exe: d.get("exe").and_then(Value::as_str).map(ToString::to_string),
                args: d
                    .get("args")
                    .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
                    .unwrap_or_default(),
                display_id: d.get("display_id").and_then(Value::as_u64).map(|v| v as u32),
                width: d.get("width").and_then(Value::as_i64).map(|v| v as i32),
                height: d.get("height").and_then(Value::as_i64).map(|v| v as i32),
                offscreen: d.get("offscreen").and_then(Value::as_bool),
            },
            "clock.report" => Self::ClockReport {
                cmd_id: d.get("cmd_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                obs: d.get("obs").and_then(Value::as_f64),
                inf: d.get("inf").and_then(Value::as_f64),
                disp: d.get("disp").and_then(Value::as_f64),
                app: d.get("app").and_then(Value::as_f64),
            },
            "computer.safety.started" => Self::SafetyStarted {
                cmd_id: d.get("cmd_id").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            "computer.safety.finished" => Self::SafetyFinished {
                cmd_id: d.get("cmd_id").and_then(Value::as_str).unwrap_or_default().to_string(),
                outcome: d.get("outcome").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            "voice.state" => Self::VoiceState {
                state: d.get("state").and_then(Value::as_str).unwrap_or("idle").to_string(),
                mode: d.get("mode").and_then(Value::as_str).unwrap_or_default().to_string(),
                detail: d.get("detail").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            "voice.flush" => Self::VoiceFlush,
            "error" => Self::Error {
                code: d.get("code").and_then(Value::as_str).unwrap_or("error").to_string(),
                message: d.get("message").and_then(Value::as_str).unwrap_or_default().to_string(),
            },
            other => Self::Other {
                kind: other.to_string(),
                data: d.clone(),
            },
        })
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

pub fn build_client_state(held: &[String], drive_consent: Option<bool>) -> Value {
    match drive_consent {
        Some(consent) => json!({ "held": held, "drive_consent": consent }),
        None => json!({ "held": held }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_session_created_and_commands_without_turn() {
        let env = Envelope {
            kind: "computer.commands".to_string(),
            id: "evt_1".to_string(),
            session: Some("s_abc".to_string()),
            ts: 1.25,
            data: json!({
                "cmds": [{
                    "cmd_id": "c_0001",
                    "line": "click 100 200 left",
                    "seq": 3,
                    "frame_seq": 3,
                    "mode": "drive",
                    "target": {"x": 100, "y": 200, "display": 1}
                }]
            }),
        };
        let ev = BrainEvent::from_envelope(&env).unwrap();
        match ev {
            BrainEvent::Commands { cmds, turn, frame_seq } => {
                assert_eq!(cmds.len(), 1);
                assert_eq!(cmds[0].cmd_id, "c_0001");
                assert_eq!(turn, None);
                assert_eq!(frame_seq, None);
            }
            _ => panic!("expected Commands variant"),
        }
    }

    #[test]
    fn parses_workspace_op_and_roundtrips_result() {
        let env = Envelope {
            kind: "workspace.op".to_string(),
            id: "evt_ws_1".to_string(),
            session: Some("s_abc".to_string()),
            ts: 2.5,
            data: json!({
                "req_id": "ws_1",
                "op": "status",
                "mode": "vdd_pip",
                "target": "desktop",
                "exe": "notepad.exe",
                "args": ["--new-window"],
                "display_id": 2,
                "width": 1920,
                "height": 1080
            }),
        };
        let wire = serde_json::to_string(&env).unwrap();
        let decoded: Envelope = serde_json::from_str(&wire).unwrap();
        assert_eq!(decoded, env);

        match BrainEvent::from_envelope(&decoded).unwrap() {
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
                assert_eq!(req_id, "ws_1");
                assert_eq!(op, "status");
                assert_eq!(mode.as_deref(), Some("vdd_pip"));
                assert_eq!(target.as_deref(), Some("desktop"));
                assert_eq!(exe.as_deref(), Some("notepad.exe"));
                assert_eq!(args, vec!["--new-window".to_string()]);
                assert_eq!(display_id, Some(2));
                assert_eq!(width, Some(1920));
                assert_eq!(height, Some(1080));
                assert_eq!(offscreen, None);
            }
            other => panic!("expected WorkspaceOp variant, got {other:?}"),
        }

        let result = WorkspaceResultData {
            req_id: "ws_1".to_string(),
            ok: true,
            error: String::new(),
            data: json!({ "available": true, "displays": [] }),
        };
        let encoded = serde_json::to_value(&result).unwrap();
        assert_eq!(
            encoded,
            json!({
                "req_id": "ws_1",
                "ok": true,
                "error": "",
                "data": { "available": true, "displays": [] }
            })
        );
        let roundtrip: WorkspaceResultData = serde_json::from_value(encoded).unwrap();
        assert_eq!(roundtrip, result);
    }

    #[test]
    fn parses_workspace_op_offscreen_flag_and_defaults_to_none() {
        let make_envelope = |data: Value| Envelope {
            kind: "workspace.op".to_string(),
            id: "evt_ws_offscreen".to_string(),
            session: Some("s_abc".to_string()),
            ts: 3.0,
            data,
        };

        let with_true = make_envelope(json!({
            "req_id": "ws_true",
            "op": "pip_open",
            "mode": "pip",
            "target": "notepad",
            "offscreen": true
        }));
        match BrainEvent::from_envelope(&with_true).unwrap() {
            BrainEvent::WorkspaceOp { req_id, offscreen, .. } => {
                assert_eq!(req_id, "ws_true");
                assert_eq!(offscreen, Some(true));
            }
            other => panic!("expected WorkspaceOp variant, got {other:?}"),
        }

        let with_false = make_envelope(json!({
            "req_id": "ws_false",
            "op": "attach",
            "mode": "pip",
            "offscreen": false
        }));
        match BrainEvent::from_envelope(&with_false).unwrap() {
            BrainEvent::WorkspaceOp { req_id, offscreen, .. } => {
                assert_eq!(req_id, "ws_false");
                assert_eq!(offscreen, Some(false));
            }
            other => panic!("expected WorkspaceOp variant, got {other:?}"),
        }

        let without = make_envelope(json!({
            "req_id": "ws_missing",
            "op": "status",
            "mode": "auto"
        }));
        match BrainEvent::from_envelope(&without).unwrap() {
            BrainEvent::WorkspaceOp { req_id, offscreen, .. } => {
                assert_eq!(req_id, "ws_missing");
                assert_eq!(offscreen, None);
            }
            other => panic!("expected WorkspaceOp variant, got {other:?}"),
        }
    }

    #[test]
    fn parses_ax_query_optional_fresh_and_max_age() {
        let make_envelope = |data: Value| Envelope {
            kind: "ax.query".to_string(),
            id: "evt_ax_query".to_string(),
            session: Some("s_abc".to_string()),
            ts: 4.0,
            data,
        };

        match BrainEvent::from_envelope(&make_envelope(json!({
            "query_id": "q_legacy"
        })))
        .unwrap()
        {
            BrainEvent::AxQuery {
                query_id,
                fresh,
                max_age_ms,
            } => {
                assert_eq!(query_id, "q_legacy");
                assert!(!fresh);
                assert_eq!(max_age_ms, None);
            }
            other => panic!("expected AxQuery variant, got {other:?}"),
        }

        match BrainEvent::from_envelope(&make_envelope(json!({
            "query_id": "q_fresh",
            "fresh": true,
            "max_age_ms": 250
        })))
        .unwrap()
        {
            BrainEvent::AxQuery {
                query_id,
                fresh,
                max_age_ms,
            } => {
                assert_eq!(query_id, "q_fresh");
                assert!(fresh);
                assert_eq!(max_age_ms, Some(250));
            }
            other => panic!("expected AxQuery variant, got {other:?}"),
        }

        let event = BrainEvent::AxQuery {
            query_id: "q_roundtrip".to_string(),
            fresh: true,
            max_age_ms: Some(300),
        };
        let encoded = serde_json::to_value(&event).unwrap();
        assert_eq!(
            encoded,
            json!({
                "AxQuery": {
                    "query_id": "q_roundtrip",
                    "fresh": true,
                    "max_age_ms": 300
                }
            })
        );
        let decoded: BrainEvent = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, event);

        let legacy_event = BrainEvent::AxQuery {
            query_id: "q_legacy_roundtrip".to_string(),
            fresh: false,
            max_age_ms: None,
        };
        let encoded = serde_json::to_value(&legacy_event).unwrap();
        assert_eq!(
            encoded,
            json!({ "AxQuery": { "query_id": "q_legacy_roundtrip" } })
        );
        let decoded: BrainEvent = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, legacy_event);
    }

    #[test]
    fn parses_capture_crop_defaults_overrides_and_malformed_box() {
        let parse = |data: Value| {
            BrainEvent::from_envelope(&Envelope::new("capture.crop", None, 1.0, data)).unwrap()
        };

        assert_eq!(
            parse(json!({ "id": "crop_1", "box": [500, 60, 546, 342] })),
            BrainEvent::CaptureCrop {
                id: "crop_1".to_string(),
                wire_box: Some([500, 60, 546, 342]),
                quality: 88,
                max_edge: 640,
            }
        );
        assert_eq!(
            parse(json!({ "id": "crop_2", "box": [1, 2, 3], "quality": 400, "max_edge": 0 })),
            BrainEvent::CaptureCrop {
                id: "crop_2".to_string(),
                wire_box: None,
                quality: 100,
                max_edge: 0,
            }
        );
    }

    #[test]
    fn base64_matches_rfc4648_vectors_for_every_padding_length() {
        for (plain, encoded) in [
            (&b""[..], ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foobar", "Zm9vYmFy"),
            (&[0xFB, 0xFF, 0xFE], "+//+"),
        ] {
            assert_eq!(encode_base64(plain), encoded);
        }
    }

    #[test]
    fn roundtrips_ax_result_optional_metadata_with_legacy_compatibility() {
        let legacy_json = json!({
            "query_id": "q_legacy",
            "windows": [[0, 0, 100, 100]],
            "elements": []
        });
        let legacy: AxResultData = serde_json::from_value(legacy_json.clone()).unwrap();
        assert_eq!(legacy.frame, None);
        assert_eq!(legacy.age_ms, None);
        assert_eq!(legacy.seq, None);
        assert_eq!(legacy.state_id, None);
        assert_eq!(legacy.root_hwnd, None);
        assert_eq!(serde_json::to_value(&legacy).unwrap(), legacy_json);

        let result = AxResultData {
            query_id: "q_metadata".to_string(),
            windows: vec![[0, 0, 100, 100]],
            frame: Some([10, 20]),
            elements: vec![AxElement {
                id: "e1".to_string(),
                role: "Button".to_string(),
                title: "Save".to_string(),
                description: String::new(),
                value: String::new(),
                state: None,
                x: 10,
                y: 20,
                w: 30,
                h: 40,
                patterns: vec![],
                enabled: Some(true),
                is_password: None,
                occluded: None,
            }],
            age_ms: Some(42),
            seq: Some(7),
            state_id: Some("st_7_100_g2".to_string()),
            root_hwnd: Some(0x100),
        };
        let encoded = serde_json::to_value(&result).unwrap();
        assert_eq!(encoded["age_ms"], json!(42));
        assert_eq!(encoded["seq"], json!(7));
        assert_eq!(encoded["state_id"], json!("st_7_100_g2"));
        assert_eq!(encoded["root_hwnd"], json!(0x100));
        let decoded: AxResultData = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, result);
    }

    #[test]
    fn parses_and_roundtrips_ax_act_optional_state_id_and_result_fields() {
        let make_envelope = |data: Value| Envelope {
            kind: "ax.act".to_string(),
            id: "evt_ax_act".to_string(),
            session: Some("s_abc".to_string()),
            ts: 5.0,
            data,
        };

        match BrainEvent::from_envelope(&make_envelope(json!({
            "req_id": "act_legacy",
            "id": "e1",
            "action": "invoke"
        })))
        .unwrap()
        {
            BrainEvent::AxAct {
                req_id,
                id,
                action,
                value,
                state_id,
            } => {
                assert_eq!(req_id, "act_legacy");
                assert_eq!(id, "e1");
                assert_eq!(action, "invoke");
                assert_eq!(value, None);
                assert_eq!(state_id, None);
            }
            other => panic!("expected AxAct variant, got {other:?}"),
        }

        match BrainEvent::from_envelope(&make_envelope(json!({
            "req_id": "act_bound",
            "id": "e2",
            "action": "set_value",
            "value": "hello",
            "state_id": "st_9_100_g2"
        })))
        .unwrap()
        {
            BrainEvent::AxAct {
                req_id,
                id,
                action,
                value,
                state_id,
            } => {
                assert_eq!(req_id, "act_bound");
                assert_eq!(id, "e2");
                assert_eq!(action, "set_value");
                assert_eq!(value.as_deref(), Some("hello"));
                assert_eq!(state_id.as_deref(), Some("st_9_100_g2"));
            }
            other => panic!("expected AxAct variant, got {other:?}"),
        }

        let bound = BrainEvent::AxAct {
            req_id: "act_roundtrip".to_string(),
            id: "e3".to_string(),
            action: "toggle".to_string(),
            value: None,
            state_id: Some("st_10_200_g3".to_string()),
        };
        let encoded = serde_json::to_value(&bound).unwrap();
        assert_eq!(encoded["AxAct"]["state_id"], json!("st_10_200_g3"));
        let decoded: BrainEvent = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, bound);

        let legacy = BrainEvent::AxAct {
            req_id: "act_legacy_roundtrip".to_string(),
            id: "e4".to_string(),
            action: "invoke".to_string(),
            value: None,
            state_id: None,
        };
        let encoded = serde_json::to_value(&legacy).unwrap();
        assert!(encoded["AxAct"].get("state_id").is_none());
        let decoded: BrainEvent = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, legacy);

        let legacy_result_json = json!({
            "req_id": "act_legacy",
            "ok": true,
            "error": "",
            "elapsed_ms": 1.5
        });
        let legacy_result: AxActResultData =
            serde_json::from_value(legacy_result_json.clone()).unwrap();
        assert_eq!(legacy_result.readback, None);
        assert_eq!(legacy_result.stale_state, None);
        assert_eq!(serde_json::to_value(&legacy_result).unwrap(), legacy_result_json);

        let result_with_metadata = AxActResultData {
            req_id: "act_bound".to_string(),
            ok: false,
            error: "stale_state: look not found or expired".to_string(),
            elapsed_ms: 0.25,
            readback: Some("checked".to_string()),
            stale_state: Some(true),
        };
        let encoded = serde_json::to_value(&result_with_metadata).unwrap();
        assert_eq!(encoded["readback"], json!("checked"));
        assert_eq!(encoded["stale_state"], json!(true));
        let decoded: AxActResultData = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, result_with_metadata);
    }

    #[test]
    fn ax_element_password_and_occlusion_fields_are_optional_and_omitted_when_none() {
        let legacy_json = json!({
            "id": "e1",
            "role": "Button",
            "title": "Save",
            "description": "",
            "value": "",
            "x": 10,
            "y": 20,
            "w": 30,
            "h": 40
        });
        let legacy: AxElement = serde_json::from_value(legacy_json.clone()).unwrap();
        assert_eq!(legacy.state, None);
        assert_eq!(legacy.is_password, None);
        assert_eq!(legacy.occluded, None);

        let encoded = serde_json::to_value(&legacy).unwrap();
        assert!(encoded.get("is_password").is_none());
        assert!(encoded.get("occluded").is_none());
        assert_eq!(encoded, legacy_json);

        let flagged = AxElement {
            state: Some("selected".to_string()),
            is_password: Some(true),
            occluded: Some(true),
            ..legacy
        };
        let encoded = serde_json::to_value(&flagged).unwrap();
        assert_eq!(encoded["state"], json!("selected"));
        assert_eq!(encoded["is_password"], json!(true));
        assert_eq!(encoded["occluded"], json!(true));
        let decoded: AxElement = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, flagged);
    }

    #[test]
    fn roundtrips_command_result_optional_metadata_with_legacy_compatibility() {
        let legacy_json = json!({
            "cmd_id": "c_legacy",
            "at": 123.5,
            "ok": true,
            "error": ""
        });
        let legacy: CommandResultItem = serde_json::from_value(legacy_json.clone()).unwrap();
        assert_eq!(legacy.elapsed_ms, None);
        assert_eq!(legacy.aborted, None);
        assert_eq!(serde_json::to_value(&legacy).unwrap(), legacy_json);

        let item = CommandResultItem {
            cmd_id: "c_metadata".to_string(),
            at: 124.25,
            ok: false,
            error: "timed out".to_string(),
            elapsed_ms: Some(37.5),
            aborted: Some(true),
        };
        let encoded = serde_json::to_value(&item).unwrap();
        assert_eq!(encoded["elapsed_ms"], json!(37.5));
        assert_eq!(encoded["aborted"], json!(true));
        let decoded: CommandResultItem = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, item);
    }

    #[test]
    fn ocr_line_serializes_words_and_stays_backward_compatible() {
        let legacy_json = json!({
            "text": "Datei Start",
            "x": 10,
            "y": 20,
            "w": 80,
            "h": 22
        });
        let legacy: OcrLine = serde_json::from_value(legacy_json.clone()).unwrap();
        assert!(legacy.words.is_empty());
        // Empty words must be omitted so legacy peers see the exact old shape.
        assert_eq!(serde_json::to_value(&legacy).unwrap(), legacy_json);

        let line = OcrLine {
            text: "I Seitenlayout".to_string(),
            x: 0,
            y: 10,
            w: 200,
            h: 20,
            words: vec![
                OcrWord {
                    text: "I".to_string(),
                    x: 0,
                    y: 10,
                    w: 4,
                    h: 20,
                },
                OcrWord {
                    text: "Seitenlayout".to_string(),
                    x: 20,
                    y: 10,
                    w: 180,
                    h: 20,
                },
            ],
        };
        let encoded = serde_json::to_value(&line).unwrap();
        assert_eq!(encoded["words"][0]["text"], json!("I"));
        assert_eq!(encoded["words"][1]["w"], json!(180));
        let decoded: OcrLine = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, line);
    }

    #[test]
    fn parses_voice_state_and_roundtrips_voice_payloads() {
        let env = Envelope {
            kind: "voice.state".to_string(),
            id: "evt_voice_1".to_string(),
            session: Some("s_abc".to_string()),
            ts: 5.5,
            data: json!({
                "state": "transcribing",
                "mode": "ptt",
                "detail": "3.2s utterance"
            }),
        };
        match BrainEvent::from_envelope(&env).unwrap() {
            BrainEvent::VoiceState { state, mode, detail } => {
                assert_eq!(state, "transcribing");
                assert_eq!(mode, "ptt");
                assert_eq!(detail, "3.2s utterance");
            }
            other => panic!("expected VoiceState variant, got {other:?}"),
        }

        let legacy = Envelope {
            kind: "voice.state".to_string(),
            id: "evt_voice_legacy".to_string(),
            session: None,
            ts: 6.0,
            data: json!({}),
        };
        match BrainEvent::from_envelope(&legacy).unwrap() {
            BrainEvent::VoiceState { state, mode, detail } => {
                assert_eq!(state, "idle");
                assert!(mode.is_empty());
                assert!(detail.is_empty());
            }
            other => panic!("expected VoiceState variant, got {other:?}"),
        }

        // An unrecognized flush would be ignored and stale speech would play on.
        let flush = Envelope {
            kind: "voice.flush".to_string(),
            id: "evt_voice_flush".to_string(),
            session: Some("s_abc".to_string()),
            ts: 6.5,
            data: json!({ "reason": "superseded" }),
        };
        assert_eq!(
            BrainEvent::from_envelope(&flush).unwrap(),
            BrainEvent::VoiceFlush
        );

        let ptt = VoicePttEventData {
            active: true,
            mode: "ptt".to_string(),
        };
        let encoded = serde_json::to_value(&ptt).unwrap();
        assert_eq!(encoded, json!({ "active": true, "mode": "ptt" }));
        let decoded: VoicePttEventData = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, ptt);

        let mode = VoiceModeData {
            mode: "dictation".to_string(),
            profile: "nano".to_string(),
        };
        let encoded = serde_json::to_value(&mode).unwrap();
        assert_eq!(
            encoded,
            json!({ "mode": "dictation", "profile": "nano" })
        );
        let decoded: VoiceModeData = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, mode);
    }
}
