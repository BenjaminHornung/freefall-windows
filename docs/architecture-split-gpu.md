# Split-GPU Architecture

Freefall runs every fast path on this machine with **zero cloud API keys**: an MCP-capable agent is the high-level planner, Brain (`brain/`) orchestrates tools and safety, three local models are split across the discrete RTX GPU and the Intel Arc iGPU, and the native Rust host (`freefall-client.exe`) owns capture, UI Automation, OCR, input, and event push.

## System Diagram

```mermaid
flowchart LR
    AGENT["MCP Agent<br/>(OpenCode / Pi / Claude Code / Codex)"]
    BRAIN["Brain<br/>freefall mcp / serve :8765<br/>tools, safety gate, EchoPath, micro-planner loop"]
    RCTX["RTX PRO 500 (CUDA0)<br/>:8771 Holo-3.1-0.8B v2 GRPO Q8_0<br/>ground-only (one-shot click grounding)"]
    ARC1["Intel Arc Pro 140T (Vulkan1)<br/>:8782 d1-2B Q8_0<br/>visual verifier (1024-tok image prefill)"]
    ARC2["RTX PRO 500 (CUDA0) / Vulkan1 / CPU<br/>:8082 LFM3-1.7B Micro-Planner v5 Q4_K_M<br/>GBNF-constrained batch planner"]
    RUST["Rust Native Host<br/>freefall-client.exe<br/>DXGI capture + UIA/MSAA + per-word Windows OCR + WinEvent push"]

    AGENT <-->|"MCP stdio / 127.0.0.1 HTTP"| BRAIN
    AGENT -->|"freefall_browser (CDP :9222)"| BROWSER["Chrome / Edge / Lightpanda"]
    BRAIN <-->|"WebSocket /v1/session :8765"| RUST
    BRAIN -->|"FREEFALL_GROUND_URL"| RCTX
    BRAIN -->|"FREEFALL_VERIFIER_URL"| ARC1
    BRAIN -->|"FREEFALL_MICROPLANNER_URL"| ARC2
    RUST -->|"HTTP /v1/systemone visual asserts"| ARC1
```

## Ports & Hardware Split

| Port | Endpoint | Hardware | Model / Role | Env / Flag |
|---:|---|---|---|---|
| `8765` | Brain HTTP + WebSocket `/v1/session` | CPU | `freefall serve` / `freefall-client connect` session hub (default `ws://127.0.0.1:8765/v1/session`) | `--url` (client), `--port` (serve) |
| `8770` | dexter-server WebSocket `/ws` | CPU bridge | Optional Dexter servo lane (legacy/auto pointer profile) | `FREEFALL_DEXTER_URL`, `-DexterWsPort` |
| `8771` | `llama-server` `/v1/chat/completions`, `/health` (or `dexter-server` `/v1/ground`) | **RTX PRO 500** `CUDA0` (or `Vulkan1` / `CPU`) | **Holo-3.1-0.8B Grounder v2 (`a0.7` `Q8_0` / portable `Q4_K_M`)** + `mmproj-F16.gguf`, zero-PyTorch one-shot click grounding | `FREEFALL_GROUND_URL`; `scripts/start-local-models.ps1 -GrounderQuant Q8_0\|Q4_K_M -GrounderDevice auto\|cuda\|vulkan\|cpu` |
| `8782` | `llama-server` `/v1/systemone`, `/health` | **Intel Arc Pro 140T** `Vulkan1` | **LiquidAI d1-2B Q8_0** (1024-token image prefill, `--mmproj`, `ctx-size 4096`) visual verifier + inline transition assert | `FREEFALL_VERIFIER_URL`; `-VerifierPort 8782` |
| `8082` | `llama-server` `/v1/chat/completions`, `/health` | **RTX PRO 500** `CUDA0` (or `Vulkan1` / `CPU`) | **LFM3-1.7B Micro-Planner v5 Q4_K_M** (or `Q6_K`) with GBNF (`batch_grammar.gbnf`) constrained decoding | `FREEFALL_MICROPLANNER_URL`, `FREEFALL_MICROPLANNER_MIN_CONFIDENCE`; `-MicroPlannerPort 8082`, `-MicroPlannerOnly`, `-MicroPlannerQuant Q4_K_M\|Q6_K`, `-MicroPlannerDevice auto\|cuda\|vulkan\|cpu` |
| `9222` | CDP `/json/list` + WS | CPU / browser | Chrome / Edge / Lightpanda zero-dependency browser lane (cleartext CDP restricted to loopback) | `FREEFALL_CDP_URL` or `freefall_browser(op="launch")` |

The RTX card is reserved for one-shot visual grounding; the Intel Arc Pro 140T iGPU hosts both the visual verifier and the text-only Micro-Planner so they never consume RTX VRAM. Brain defaults `ground_url` to `http://127.0.0.1:8771`; verifier and micro-planner stay disabled until their env URLs are set.

## Fast Channels Decision Matrix

| Priority | Channel | Entry Point | Best For | LLM Calls / Vision |
|---:|---|---|---|---|
| 1 | **WinCOM Office** | `freefall_ui(op="office", params={"subop": ...})` | Excel ranges, tables, sheets, auto-fit, formulas, themes; Word inspect/read/insert. Allowlist: `excel_inspect`, `excel_read_range`, `excel_write_range`, `excel_format_table`, `excel_list_sheets`, `excel_auto_fit`, `excel_add_formula`, `excel_apply_theme`, `word_inspect`, `word_read_paragraphs`, `word_insert_text` | 0 vision, no LLM; mutating ops blocked in `dry-run`; never saves or runs VBA |
| 2 | **EchoPath replay** | `freefall_ui(op="macro", params={"subop": "auto_replay", "goal": "..."})` | Replaying learned multi-step batches (`list`, `match`, `save`, `replay`, `auto_replay`). Only `verified` macros match; selector gate fails closed; `candidate` -> `verified` after 2 clean passes; `quarantined` after 2 consecutive failures | 0 LLM calls; deterministic |
| 3 | **Browser CDP** | `freefall_browser` | Web pages (`tabs`, `launch`, `navigate`, `snapshot`, `click`, `fill`, `press`, `eval`, `screenshot`) | 0 vision tokens; O(1) compact AX snapshot with `@eN` refs |
| 4 | **Local Micro-Planner Fast-Loop** | `freefall_ui(op="plan", query="<goal>", params={"loop": true, "max_steps": 5, "done_visual": "..."})` | Multi-step local UI sub-tasks; EchoPath 0-LLM fast path first, then local LFM3-1.7B (`compact_a11y_for_planner`) | 0 LLM on EchoPath hit; local LFM3-1.7B (`:8082`), Holo v2 ground, d1-2B verify with adaptive 2x ROI zoom; fail-closed `escalate_cloud` |
| 5 | **Bundled GUI batches** | `freefall_act` | Mixed desktop UI work: adaptive mid-batch wait (`MIDBATCH_UI_WAIT_S=0.65`), Ribbon-role disambiguation + destructive-title guard, per-word OCR centers, idempotent `already_selected` tabs, substantial `changed_rect` (`>=2500 px²`) verification, known-clipboard `ctrl+v`, local `d1-2B` visual asserts | Local verification (`PASS`/`VETO`/`ABSTAIN`), 0 cloud vision tokens |
| 6+ | **Keyboard / semantic / point / raw pixels** | `press`, `click ui:"..."`, `click text:"..."`, `point "..."`, `click X Y` | Shortcuts, self-healing UIA -> OCR -> ground clicks (GroundCascade 50% crop confirmation), unlabelled icons/canvas | Ground lane local on `:8771` |

## Safety Invariants

| Invariant | Enforcement Point | Behavior |
|---|---|---|
| **`DENY_TEXT`** | `brain/src/freefall/safety/gate.py` | Hard-denies dangerous shell payloads (`rm -rf`, `sudo`, `mkfs`, `dd if=`, `curl \| sh`, PowerShell download-and-execute, registry/system wipes) in `type` and `clipboard` text; session clipboard writes containing denied text clear trusted-clipboard status. |
| **Formula Injection Guard** | `brain/src/freefall/server/office_com.py` | `excel_add_formula` requires `=` formula, `<=8192` chars, `<=500` cells, single cell/column; rejects `WEBSERVICE`, `FILTERXML`, `HYPERLINK`, `CALL`, `EXEC`, `RTD`, `REGISTER`, `SQL.REQUEST`, DDE `\|`, external workbook `[]`, URLs, and backslash paths. Office COM never auto-saves or runs VBA. |
| **URL Allowlist** | `brain/src/freefall/browser/cdp.py` | Browser navigation permits only `http://`, `https://`, `about:blank` (bare host -> `https://`); rejects `javascript:`, `file:`, `data:`, `chrome://`, `edge://`. Cleartext `http://`/`ws://` CDP endpoints are restricted to loopback. Transient navigation-reset errors retry once. |
| **`ui_epoch`** | `brain/src/freefall/server/session.py`, `dispatch.py` | Monotonic UI epoch returned by `freefall_observe`; `base_epoch` (and `expected_window`) abort batches cleanly if a popup or focus hijack shifts UI state; Micro-Planner batches carry the epoch from the snapshot they planned against. |
| **CANDID / LocalLSTC** | `brain/src/freefall/server/candid_control.py`, `local_loop.py` | Tracks action-state transitions and hard-blocks repeated no-op batches after `stagnation_limit` (default 2), returning `candid_blocked` with `alternative_hint`. `LocalLstcState` carries verified facts/failed paths between loop steps and escalates to cloud on stagnation, safety deny, pause, or error. |
| **KillSwitch** | `brain/src/freefall/safety/killswitch.py`, native hooks | Escape pressed twice within 1.0 s stops everything; a single Escape interrupts pre-drive grace and active batches. Input injection is tagged `0x05C7D1FE` so Freefall never mistakes its own events for user interrupts. |
| **Canopy Pre-Drive Popup** | `app-win/crates/freefall-app/src/runner.rs`, `drive_dialog.rs` | In Drive mode with `--drive-consent`, a Canopy Fluent confirmation dialog gates the first live input batch and visible `window(op="launch"\|"focus")` actions; approval resets on Pause/Interrupt, Cancel injects nothing and marks Paused. After approval, continuous Canopy-Orange border + Listening HUD + pinned Freefall Drop cursor stay on until Pause/Stop/Error/Disconnect/Interrupt. `--no-drive-prompt` / `--no-overlay` (or `FREEFALL_NO_DRIVE_PROMPT=1` / `FREEFALL_NO_OVERLAY=1`) disable them for CI. |

## Developer Commands

| Command | Purpose |
|---|---|
| `.\scripts\setup-windows.ps1 -RunTests` | Install/update Brain, Rust client, and environment on Windows. |
| `.\scripts\start-local-models.ps1` | Start the split-GPU model stack: RTX `CUDA0` Holo v2 grounder (`:8771`), Arc `Vulkan1` d1-2B verifier (`:8782`), and LFM3-1.7B Micro-Planner v5 Q4_K_M (`:8082`, CUDA0/Vulkan1/CPU). Add `-MicroPlannerOnly` on laptops without optional models. |
| `.\scripts\start-local-models.ps1 -Action status` | Health-check all three local model endpoints. |
| `.\scripts\start-local-models.ps1 -Action stop` | Stop processes recorded in the PID file (`C:\IFI_SourceCode\tmp\freefall-stack-logs\local-models.pids.json`). |
| `.\scripts\test-all.ps1` | Run Brain, Dexter (CPU-forced via `CUDA_VISIBLE_DEVICES=-1`), and Rust workspace suites with a PASS/FAIL summary. |
| `.\scripts\test-all.ps1 -Suite Brain` | Run one suite (`All`, `Brain`, `Dexter`, `Rust`). |
| `.\brain\.venv\Scripts\python.exe scripts\bench_offline_pipeline.py` | Run deterministic CPU-offline 6-section pipeline benchmark (A11y, UIA, OCR word boxes, Dim-the-Chrome, EchoPath/CANDID, Fast-Loop). |
| `freefall-client.exe connect --mode drive --drive-consent --reconnect` | Headless native client with Canopy Pre-Drive popup, live Drive indicators, and bounded reconnect backoff (`--reconnect-max-s`, `FREEFALL_RECONNECT=1`). |
| `freefall-client.exe doctor --json` | Machine-readable JSON (or human-readable without `--json`) probe of DPI, displays, visible windows, Brain binary, ports `8765`/`8771`/`8782`/`8082`, and boolean-only credential presence. |
| `freefall-client.exe bench-capture --frames 30 --max-edge 1366` | Measure DXGI capture + JPEG + FrameGate + OCR-index latency. |
