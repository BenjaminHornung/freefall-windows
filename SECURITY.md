# Security Policy

`freefall-windows` can observe your screen and, when explicitly enabled (`--live`, Background mode, or Drive mode), interact with applications via Windows UI Automation, window messages, or `SendInput`. Treat it with the same caution as any automation tool with input capabilities.

## Guarantees

- **Dry-run by default.** Nothing is clicked or typed unless you explicitly switch to `background` / `drive` in the app or pass `--live` (and confirm) on the CLI.
- **Kill switch and human priority.** Pressing `Esc` twice within 1 second immediately stops active runs and releases held keys/buttons. Real user mouse/keyboard input pauses Drive/Dry-run mode. All agent-injected events are tagged with `dwExtraInfo = 0x05C7D1FE` so low-level hooks distinguish them from your own input.
- **Confirmation before irreversible actions.** Sends, deletes, purchases, and high-risk actions trigger a confirmation countdown (`confirm.request` / terminal confirmation).
- **No secrets on disk in config files.** API keys are read from environment variables or stored in the Windows Credential Manager (`FreefallWindows/<env_var>`) and passed strictly via process environment variables to the local Brain process.
- **Local-only authenticated IPC & MCP.** Windows local control IPC binds strictly to `127.0.0.1` on an ephemeral port and requires a per-session 256-bit bearer token (`hmac.compare_digest`). HTTP MCP binds to `127.0.0.1` and requires `FREEFALL_MCP_TOKEN`.
- **No OS security bypasses.** `freefall-windows` strictly uses documented Windows APIs on unlocked user sessions. Lock-screen (Winlogon/Secure Desktop) and UAC prompt bypasses are explicitly out of scope and will not be implemented. Optional Keep-Awake uses `SetThreadExecutionState` only while an active task is running and restores normal sleep policy as soon as the task stops or finishes.

## Operational Guidance

- Screenshots are sent only to the planner and multimodal decision providers you configure. Use local providers (`ollama:`, `lmstudio:`, `vllm:`) and local `dexter-server` if screen contents must stay on your machine or LAN.
- Do not run the remote `dexter-server` over unencrypted `ws://` across untrusted networks; use localhost, an SSH tunnel, or `wss://` with `DEXTER_SERVER_KEY` / `FREEFALL_DEXTER_KEY`.
- Timing logs under `runs/` may contain prompts and typed text; keep them out of version control.

## Reporting Vulnerabilities

Please report security issues via a private GitHub Security Advisory on the repository rather than opening a public issue.
