# Voice, Top-HUD Narration & Pluggable TTS

Freefall supports real-time two-way interaction while it works:

- **Agent -> you:** the agent writes short status lines into the Skydive-style top HUD and, when a TTS backend is configured, speaks them through **your own** local TTS model.
- **You -> agent:** you can speak live while Freefall runs. Freefall transcribes in German by default, shows your words in the HUD as **`Du: ...`**, and steers the running task or queued action.

Everything is optional and local-first: with no TTS configured you still get the full top HUD; with TTS configured speech streams asynchronously and never blocks `act`, `ui`, or `observe`.

---

## 1. Quick start

Start the native client in Drive mode with simultaneous voice steering:

```powershell
# Live open-mic STT steering (PTT hotkey also supported)
freefall-client.exe connect --mode drive --drive-consent --voice live

# Or push-to-talk (Ctrl+Shift+Space by default)
freefall-client.exe connect --mode drive --drive-consent --voice ptt
```

Enable German-aware STT and pick a TTS backend:

```powershell
$env:FREEFALL_VOICE_LANG = "de"          # default; forwarded to STT as language="de"
$env:FREEFALL_TTS = "off"                # off = HUD-only; set a backend spec to speak
# $env:FREEFALL_TTS = "local:http:http://127.0.0.1:8880/v1/audio/speech"
```

Or in `~\.config\freefall\config.toml` / `%APPDATA%\freefall\config.toml`:

```toml
[voice]
mode = "live"                  # "live" | "ptt" | "off"
stt = "local:cohere-cpp"       # or "local:faster-whisper", etc.
lang = "de"                    # STT language forwarding (default: de)
tts = "off"                    # "off" = HUD-only, or any backend spec below
```

`FREEFALL_TTS` (or `FREEFALL_VOICE_TTS`) overrides `[voice] tts`; `FREEFALL_VOICE_LANG` overrides the language. Cleartext / non-loopback network endpoints should not receive microphone or text data; keep speech endpoints on `127.0.0.1`.

---

## 2. Simultaneous Live-STT steering

- **Live mode** (`--voice live`) listens while Freefall runs and pushes VAD-gated utterances through the local STT router.
- **PTT mode** (`--voice ptt`) records only while the hotkey is held (`Ctrl+Shift+Space` by default).
- **Language:** `FREEFALL_VOICE_LANG` / `[voice] lang` defaults to `de`. The configured language is forwarded to adapters that accept a `language=` keyword argument (for example Cohere Nano / transcribe.cpp and faster-whisper). Adapters without that keyword still work.
- **Free choice of STT:** set `stt` / `FREEFALL_VOICE_STT` to whatever local or OpenAI-compatible recognizer you prefer:
  - `local:cohere-cpp` (Cohere Transcribe 2 via local transcribe.cpp)
  - `local:cohere-nano` (Cohere Transcribe 2 Nano, 450M CPU)
  - `local:faster-whisper[:model]` (CTranslate2 CPU int8, e.g. `small`)
  - any local OpenAI-compatible `/audio/transcriptions` endpoint
- **Routing:** simple German/English commands ("Klick auf Speichern", "Scroll runter", "Öffne Notepad") execute locally with zero LLM calls. Everything else is queued as a steering instruction for the host agent or running batch.
- **HUD confirmation:** every recognized utterance is echoed immediately in the top HUD as **`Du: <transcript>`** (Sky-Blue). That echo is **never** sent to TTS, preventing audio feedback loops.

---

## 3. Top HUD narration for the agent

The native client renders a Skydive-style top HUD:

- **Agent lines** use **Canopy-Orange** accents.
- **User lines** are prefixed **`Du: `** and use **Sky-Blue** accents.

Three ways the agent writes to it:

1. **Explicit MCP tool** `freefall_say(text, speak=True)` — show a short status line and optionally speak it through the configured TTS backend:
   ```json
   {"text": "Fenster ist offen, ich klicke jetzt Speichern.", "speak": true}
   ```
   Use `speak=False` for silent HUD-only messages.
2. **Per-batch narration** on `freefall_act`:
   ```json
   {"lines": ["click ui:\"Speichern\"", "wait_settle 120 1000"], "say": "Ich klicke auf Speichern."}
   ```
   `say=` is emitted **before** the batch runs and is the only auto-narrated path that is spoken by TTS by default.
3. **Automatic concise narration** — even without `say=`, Freefall emits short HUD-only summaries (no TTS chatter on every micro-click) for:
   - `act`: `Aktion: click ui:"Seitenlayout" (+2)`
   - `window` launch/focus: `Oeffne calc.exe`, `Fokus: Einstellungen`
   - `ui` actions and `plan` goals

HUD text is trimmed to one line and capped at 240 characters. Empty text returns `{"ok": false, "error": "empty text"}`.

---

## 4. Choose your own TTS (zero lock-in)

Freefall does not require a vendor or cloud TTS account. Set `FREEFALL_TTS` / `[voice] tts` to any adapter spec understood by `freefall.audio.tts.make_tts(spec, cfg)`. The adapter contract is tiny:

```python
result = await adapter.synthesize(text, language="de", voice=None)
pcm24k: bytes = result.pcm24k   # mono PCM16 @ 24 kHz
```

Rules:

- When `tts` is `off` (or no adapter is installed / available), Freefall still shows the top HUD and logs a debug message; actions never fail because of TTS.
- Synthesis and WebSocket binary streaming run in a single serialized background task (`self._tts_task`). A newer queued line supersedes stale queued lines, and `say` returns immediately so `act` / `ui` / `observe` stay fast.
- PCM24k is chunked into **9600-byte** chunks (200 ms at 24 kHz mono PCM16) and sent as binary WebSocket frames with the exact 13-byte big-endian header used by the Rust client:
  `struct.pack(">BdI", 3, ts, seq) + pcm24k_chunk` (`MediaKind::Voice = 3`).

### Recommended natural German neural models (CPU-friendly, open)

| Backend / model | Spec | Why choose it |
|---|---|---|
| **KittenTTS 2 Mini + Iris** | `local:kittentts:mini/Iris` | `pip install kittenml`, `KittenML/kitten-tts-2-mini` (~48 MB ONNX, 0 MB VRAM, native German, calm `Iris` voice; also `nano` / `pico`) |
| **Kokoro-82M** | `local:kokoro` or `local:http:...` | Expressive 82M Apache-2.0 neural TTS on CPU; easy to serve via `kokoro-fastapi` |
| **Supertone Supertonic 3** | `local:supertonic` | Fast on-device ONNX multilingual TTS (31 languages incl. German) |
| **Kyutai Pocket TTS v2** | `local:pocket` | Natural German neural voices + CPU voice cloning (~200 ms TTFB) |

Example with **KittenTTS 2 Mini + Iris** (German):

```powershell
pip install kittenml
$env:FREEFALL_VOICE_LANG = "de"
$env:FREEFALL_TTS = "local:kittentts:mini/Iris"
```

You can also run any other model through a local OpenAI-compatible server or custom CLI without changing Freefall code.

### Universal adapters (any model or voice)

- **OpenAI-compatible local server:** `local:http:<base_url>` — point at any local server exposing `POST /v1/audio/speech` (for example a Kokoro, Pocket TTS v2, Supertonic 3, Qwen3-TTS, or KittenTTS 2 wrapper). Example:
  ```powershell
  $env:FREEFALL_TTS = "local:http:http://127.0.0.1:8880/v1/audio/speech"
  ```
- **Custom CLI:** `local:cmd:<command>` — run any command-line TTS binary; Freefall captures its audio, resamples to 24 kHz mono PCM16, and streams it to the client. Useful for bespoke voices or any future GitHub TTS project.

### Lightweight fallbacks (zero/minimal download)

- **Piper** (`local:piper`) — optional fast CPU ONNX TTS with downloadable German voices (for example `de_DE-thorsten-high`).
- **Windows SAPI** (`local:windows`) — built into Windows (0 MB extra model download) via `System.Speech`, automatically preferring an installed German (`de-DE`) voice when `FREEFALL_VOICE_LANG=de`.

### How speech reaches the client

```text
freefall_say(text, speak=True) / freefall_act(say="...")
        │
        ▼
say_and_speak() ──► JSON event {"type":"say","data":{"text":...}}  (instant HUD)
        │                           (Canopy-Orange agent line)
        ▼ (background task, never blocks act/ui/observe)
make_tts(spec, cfg).synthesize(text, language="de", voice=...)
        │  result.pcm24k (24 kHz mono PCM16)
        ▼
9600-byte chunks -> struct.pack(">BdI", 3, ts, seq) + chunk
        │
        ▼
WebSocket binary frames ──► native client audio output
```

When you speak, the reverse path is:

```text
mic / PTT audio ──► STT (language=FREEFALL_VOICE_LANG or "de")
        │
        ▼
HUD {"type":"say","data":{"text":"Du: ..."}} (Sky-Blue, HUD-only)
        │
        ▼
fast-lane local action OR queued steering -> host agent
```

---

## 5. Anti-echo and feedback protection

- **`--no-audio-out`** disables client playback entirely (use when you only want the HUD or an external audio path).
- **Automatic 250 ms mic mute tail:** while TTS audio is playing, the client mutes microphone capture and holds a short tail after playback so speaker echo never re-triggers STT.
- **`Du: ...` echoes are never spoken:** user transcripts are HUD-only, and `speak=False` / `speaker="user"` paths never call the TTS backend. This prevents the agent from transcribing and repeating your own voice.
- **Headphones recommended** for open-mic `--voice live` use; PTT (`--voice ptt`) is the most echo-safe option.
- **Barge-in:** saying **Stopp** / **Stop** / **Abbrechen** / **Cancel** interrupts the active batch by design; other utterances are queued for the next observation/step.

---

## 6. Open Voice-to-Host Push (Paseo, Pi standalone, Claude Code, Codex CLI)

While a `freefall_act` or `freefall_run` tool call is actively executing, spoken corrections return **in-band** inside the tool response (`steering: [...]`) with zero extra turns.

When your host agent is **idle** or **thinking between tool calls**, the MCP standard alone cannot push a new prompt into the chat. Freefall closes this gap with a pluggable **`VoiceHostBridge`** (`FREEFALL_VOICE_BRIDGE`, default `auto`) and a **loopback-only subscriber bus** on the Hub (`:8765`), with zero lock-in to any single coding agent:

```text
mic / PTT audio ──► STT ──► HUD "Du: ..." (Sky-Blue)
                               │
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
     Tool call in flight?            Host idle / thinking
     YES: in-band `steering`         NO: VoiceHostBridge (`auto`)
     (zero extra turn)                 1. Live subscriber on /v1/voice/subscribe
                                          or /v1/voice/poll (Pi, Claude, Codex)
                                       2. Registered Paseo agent (`paseo send --behavior steer`)
                                       3. Custom `http:<loopback>` or `cmd:<template>`
                                       Fallback: stays queued in `_pending_steer` + ledger
```

**Zero-duplicate rule:** only after the host bridge or subscriber confirms delivery (`voice.ack` / `delivered=True`) is the utterance removed from `_pending_steer`. If delivery fails or no host is connected, the utterance stays queued in `_pending_steer` and `freefall://activity` so nothing is lost.

### Supported hosts out of the box

| Host | Setup | How it works |
|---|---|---|
| **Paseo** (Claude, Codex, Antigravity, Pi) | **Zero-Config** (`FREEFALL_VOICE_BRIDGE=auto`) | Freefall MCP automatically reads `PASEO_AGENT_ID` and registers it on the Hub. Idle utterances run `paseo send --behavior steer --no-wait --json <id> --prompt-file <utf8>` (no shell invocation). |
| **Pi standalone** (`@earendil-works/pi-coding-agent`) | `pi -e integrations/pi/freefall-voice.ts` (or copy to `~/.pi/agent/extensions/`) | Zero-dependency extension connects to `ws://127.0.0.1:8765/v1/voice/subscribe?host=pi`, calls `pi.sendUserMessage(text, { deliverAs: "steer" })`, and sends `voice.ack`. Includes `/freefall-voice` slash command. See [integrations/pi/README.md](../integrations/pi/README.md). |
| **Claude Code** (standalone CLI) | `python integrations/claude-code/freefall-voice-hook.py --once` | Stdlib-only hook long-polls `GET http://127.0.0.1:8765/v1/voice/poll?host=claude-code&timeout=25&ack=1` and exits with code `2` on utterance to trigger Claude Code `asyncRewake`. |
| **Codex CLI** (standalone or Paseo) | Paseo Zero-Config, `/v1/voice/subscribe?host=codex`, or `http:`/`cmd:` bridge | See [integrations/codex/README.md](../integrations/codex/README.md). |
| **Any custom host** | `FREEFALL_VOICE_BRIDGE=http:http://127.0.0.1:...` or `cmd:<template>` | Loopback HTTP POST JSON or `shell=False` command with `FREEFALL_VOICE_TEXT` env var and `{text}`/`{id}`/`{mode}`/`{target}` argv placeholders. |

### Loopback wire protocol (open for any client)

- **WebSocket push:** `ws://127.0.0.1:8765/v1/voice/subscribe?host=<name>&target=<optional>` (non-loopback peers are rejected with close code `1008`).
  - Hub -> Client on connect: `{"type": "voice.subscribed", "host": "<name>", "target": "", "session_online": true}`
  - Hub -> Client on speech: `{"type": "voice.utterance", "id": "vu_<hex>", "text": "...", "mode": "steer"|"interrupt", "stop": false, "ts": 1734879000.0, "source": "voice"}`
  - Client -> Hub acknowledgement: `{"type": "voice.ack", "id": "vu_<hex>", "ok": true}`
- **HTTP long-poll:** `GET http://127.0.0.1:8765/v1/voice/poll?host=<name>&timeout=25&ack=1` (non-loopback peers receive HTTP `403`).
  - Returns `{"ok": true, "session_online": true, "utterances": [...]}`.

Security: `voice_bridge` and `voice_bridge_target` are blocked in project-local `./freefall.toml` files (`CWD_CONFIG_UNTRUSTED`). Configure them only in user config or environment variables.

---

## 7. Environment & config reference

| Setting | Env var | Default | Meaning |
|---|---|---|---|
| `[voice] mode` | `FREEFALL_VOICE_MODE` | `off` | `live`, `ptt`, `dictate-to-chat`, or `off` |
| `[voice] stt` | `FREEFALL_VOICE_STT` | `local:cohere-nano` | Any STT spec (`local:cohere-cpp`, `local:faster-whisper`, OpenAI-compatible) |
| `[voice] lang` | `FREEFALL_VOICE_LANG` | `de` | Forwarded to STT `language=` when supported |
| `[voice] tts` | `FREEFALL_TTS` / `FREEFALL_VOICE_TTS` | `off` | `off` = HUD-only, or any TTS backend spec |
| `[voice] bridge` | `FREEFALL_VOICE_BRIDGE` | `auto` | `off`, `auto`, `paseo`, `subscribe`, `http:<loopback>`, `cmd:<template>` |
| `[voice] bridge_target` | `FREEFALL_VOICE_BRIDGE_TARGET` | *(auto)* | Optional Paseo agent ID or subscriber target filter |
| `[voice] hotkey` | `FREEFALL_VOICE_HOTKEY` | `ctrl+shift+space` | PTT hotkey |

---

## 8. Troubleshooting

- **No speech, but the HUD updates:** verify `FREEFALL_TTS` is not `off`, the adapter module is installed, and check the Brain log for `TTS synthesis failed` / `TTS backend ... unavailable`. Freefall falls back to HUD-only rather than failing the action.
- **No `Du: ...` echo:** confirm the client was started with `--voice live` or `--voice ptt` and the `voice.mode` event reached the Brain. Check STT availability and `FREEFALL_VOICE_LANG`.
- **Wrong language recognition:** set `FREEFALL_VOICE_LANG=de` (or `en`) and pick an STT model that supports it, e.g. `local:cohere-cpp` or `local:faster-whisper:small`.
- **Audio cuts out or lags:** use a streaming/lightweight local model first (Pocket TTS v2, KittenTTS 2, Supertonic 3, Kokoro-82M, Piper, or SAPI). Synthesis runs off the action path and large buffers are chunked at 200 ms, but a very slow model still delays playback.
- **Echo loop:** switch to `--voice ptt`, use `--no-audio-out`, or wear headphones; the client's 250 ms mic mute tail suppresses ordinary speaker echo automatically.

