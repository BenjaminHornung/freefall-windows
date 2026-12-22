# Freefall Voice Extension for Pi Standalone

Zero-dependency extension for `@earendil-works/pi-coding-agent` (`pi`) that receives spoken utterances directly from the local Freefall Hub over loopback WebSocket and injects them into your live Pi session via `pi.sendUserMessage(text, { deliverAs })`.

## How it works

1. Start the Freefall Hub (`freefall serve`) and native client (`freefall-client.exe connect --mode drive --drive-consent --voice ptt` or `--voice live`).
2. Load this extension in Pi standalone:
   ```powershell
   pi -e C:\IFI_SourceCode\freefall-windows\integrations\pi\freefall-voice.ts
   ```
   Or copy `freefall-voice.ts` into `~/.pi/agent/extensions/freefall-voice.ts` for automatic loading on every Pi session.
3. The extension connects to `ws://127.0.0.1:8765/v1/voice/subscribe?host=pi` (loopback only).
4. When you speak while Pi is idle or thinking between tool calls, Freefall pushes `voice.utterance` -> Pi calls `pi.sendUserMessage(text, { deliverAs: "steer" })` and replies with `voice.ack`.
5. When a `freefall_act` or `freefall_run` tool call is actively executing, Freefall delivers your correction in-band via `steering` so nothing is ever sent twice.

## Slash command

Inside Pi:

- `/freefall-voice status` — show connection state, delivery mode, and delivered count
- `/freefall-voice pause` — disconnect and pause voice push
- `/freefall-voice resume` / `/freefall-voice reconnect` — reconnect immediately
- `/freefall-voice mode steer` — steer running turns and wake idle sessions (default)
- `/freefall-voice mode followUp` — queue utterances until the current turn finishes

## Configuration

| Env var | Default | Description |
|---|---|---|
| `FREEFALL_PORT` | `8765` | Local Freefall Hub port |
| `FREEFALL_VOICE_WS_URL` | `ws://127.0.0.1:8765/v1/voice/subscribe?host=pi` | Explicit loopback WebSocket URL (non-loopback URLs are rejected) |
| `FREEFALL_VOICE_DELIVER_AS` | `steer` | `steer` or `followUp` |
| `FREEFALL_VOICE_TARGET` | *(empty)* | Optional target filter when running multiple Pi instances |
