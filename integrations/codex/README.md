# Freefall Voice Push with Codex CLI

Freefall supports voice-to-chat push for **Codex CLI** in three ways, with zero vendor lock-in:

## 1. Codex inside Paseo (Zero-Config, Recommended)

When you run Codex through Paseo, Paseo injects `PASEO_AGENT_ID` into the Freefall MCP server environment. Freefall automatically registers that agent ID with the local Hub and delivers spoken utterances whenever Codex is idle or thinking between tool calls using:

```text
paseo send --behavior steer --no-wait --json <PASEO_AGENT_ID> --prompt-file <temp_utf8>
```

No extra config is required (`FREEFALL_VOICE_BRIDGE=auto` is the default).

## 2. Standalone Codex via `codex app-server` + Loopback Bus

Connect any local bridge process to Freefall's loopback WebSocket stream:

```text
ws://127.0.0.1:8765/v1/voice/subscribe?host=codex
```

When Freefall sends:

```json
{"type": "voice.utterance", "id": "vu_...", "text": "Speichere die Tabelle als CSV", "mode": "steer", "stop": false, "ts": 1734879000.0}
```

forward `text` to `codex app-server` via JSON-RPC (`turn/steer` if a turn is active, or `turn/start` if idle), then reply on the WebSocket with:

```json
{"type": "voice.ack", "id": "vu_...", "ok": true}
```

Once `ok: true` is acknowledged, Freefall clears the utterance from its in-band queue so Codex never receives the same spoken sentence twice.

## 3. Custom CLI or Loopback HTTP Adapter

If you drive Codex through a wrapper script or local daemon, point Freefall directly at it:

```powershell
# Loopback HTTP POST (receives the JSON voice.utterance payload)
$env:FREEFALL_VOICE_BRIDGE = "http:http://127.0.0.1:9191/voice"

# Or custom CLI command (executed with shell=False; also sets FREEFALL_VOICE_TEXT)
$env:FREEFALL_VOICE_BRIDGE = "cmd:python C:\path\to\codex_voice_bridge.py --text {text}"
```

Security note: `voice_bridge` and `voice_bridge_target` are blocked in project-local `./freefall.toml` files; configure them via environment variables or your user config (`%APPDATA%\freefall\config.toml` / `~/.config/freefall/config.toml`).
