# Freefall Windows

A Windows-native, high-speed port of [**Freefall**](https://github.com/walidboulanouar/freefall) paired with a GPU-tuned [**Dexter-1-0.8B**](https://github.com/Steelman-Labs/dexter) pointer server — built around **Zero-API MCP + Local Dexter**.

**Zero-API Design:** Your own local or CLI coding agent (**OpenCode**, **Pi**, **Claude Code**, **Codex**, or any MCP-capable client) *is* the high-level Brain/Planner. **No external OpenAI, DeepSeek, or OpenRouter API keys are needed.** Freefall provides live vision (`freefall_observe`), local rule-based safety (`FREEFALL_DECIDER=local`), 16 hybrid MCP tools (cross-lane `freefall_run` programs, UI Automation/OCR, CDP browser, clipboard, parallel Windows workspaces, top-HUD narration), sub-step pixel pointing via the local Grounder/Dexter pointer lane (`freefall_point`), and native Windows capture & input via Rust (`freefall-win.exe` / `freefall-client.exe`).

---

## Architecture (Zero-API MCP + Local Dexter)

```mermaid
flowchart LR
    AGENT["Your Agent (OpenCode / Pi / Claude Code / Codex)<br/>Serves as the Brain / Planner"]
    BRAIN["brain/ Freefall MCP & Session Bridge<br/>freefall mcp (16 tools, decider=local, zero API keys)"]
    DEXTER["dexter-server/ Local Dexter-1-0.8B GPU Server<br/>WebSocket /ws (MsgPack pooled, BF16 / FP8 / INT8 / INT4 / NVFP4)"]
    WIN["app-win Native Rust Client<br/>freefall-win.exe / freefall-client.exe (DXGI / PrintWindow + AVX2 JPEG)"]
    WS["Windows Workspaces & Hybrid Lanes<br/>UIA / OCR / DWM PiP / VDD / RDP"]
    BROWSER["CDP Browser Lane<br/>Chrome / Edge / Lightpanda"]

    AGENT <-- "MCP (stdio or 127.0.0.1 HTTP)" --> BRAIN
    BRAIN <-- "WebSocket /ws (MsgPack)" --> DEXTER
    BRAIN <-- "WebSocket /v1/session (Zero-Copy JPEG + JSON)" --> WIN
    BRAIN <-- "Loopback CDP / browser tool" --> BROWSER
    WIN --> WS
```

### Repository Layout

| Directory | Role |
|---|---|
| [`brain/`](brain/) | Python Freefall MCP server (`freefall mcp`), Session bridge, rule-based safety gate (`decider=local`, Zero-API fallback on `act`/`point`), Windows capture/input backends, Pillow fast paths, and hybrid MCP lanes (UIA/OCR, clipboard, CDP browser, workspaces) |
| [`dexter-server/`](dexter-server/) | Dexter-1-0.8B pointer model & WebSocket server tuned for CUDA 12.8 Blackwell, AMD ROCm, GTX 1080 FP16, and CPU, with `solve_triangular` Gated Delta Net, NVFP4/INT8/FP8/INT4 quantization, `--compile`, `--idle-unload-s` auto-sleep, and `dexter-server doctor` diagnostics |
| [`app-win/`](app-win/) | Native Rust workspace (`freefall-core`, `freefall-win-sys`, `freefall-app`) building `freefall-win.exe` (Tray + Control Panel + HUD + Confirm Pill) and `freefall-client.exe` |
| [`scripts/`](scripts/) | Automated setup scripts for Windows Python/Rust, NVIDIA CUDA 12.8 Blackwell, AMD ROCm (Windows & Linux), MCP registration, and read-only VDD/PiP/RDP readiness checks plus manual VDD install guidance (`scripts/setup-vdd.ps1`) |
| [`docs/`](docs/) | Architecture specs: [Split-GPU Architecture](docs/architecture-split-gpu.md), [Parallel Workspace, Live PiP & VDD](docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md), [Skyfall Dictation Mode](docs/SPEC_VOICE_SKYFALL_COHERE.md), and [Voice, Top-HUD Narration, TTS & Host Push](docs/voice-and-tts.md) |
| [`integrations/`](integrations/) | Open voice-to-host push adapters: zero-dep [Pi standalone extension](integrations/pi/freefall-voice.ts), stdlib [Claude Code asyncRewake hook](integrations/claude-code/freefall-voice-hook.py), and [Codex CLI guide](integrations/codex/README.md) |

---

## MCP Tools (16 Tools)

`freefall mcp` exposes 16 tools over stdio or authenticated `127.0.0.1` Streamable HTTP. All tools run through the local Zero-API MCP + Local Dexter stack; no cloud API keys are required.

### Core Session & Action Tools (11)

| Tool | Behavior |
|---|---|
| `freefall_observe` | Return screen state plus unread `voice_events`/`ledger_seq` and timings; `mode="auto"` (default) is text-first, `mode="diff"` sends only the changed-region crop, `mode="image"` sends the frame; options `crop`, `zoom=1.0`, Set-of-Mark `annotate_ui`, `include_ui_tree`, `include_ocr`, `max_edge`, `detail`, `fresh`, `since`. |
| `freefall_act` | Run a multi-step command batch (`lines`) through the safety gate in the current mode; `return_frame` accepts `False`/`True`/`"diff"`/`"image"`/`"text"`/`"auto"`; `wait_change_ms=800`, `verify_inline`, `base_epoch`, `expected_window`, `compact=True`, optional `say="..."` for a pre-batch HUD/TTS status line. |
| `freefall_run` | Run allowlisted cross-lane program steps in one round-trip: each step is `{"op": <lane>, "args": {...}, "label": "...", "on_fail": "stop"}` (`on_fail` also accepts `"skip"` or `"retry"`) across `window`, `ui`, `office`, `act`, `browser`, `point`, `say`, `observe`, `clipboard`; `return_final` is `"text"` (default), `"image"`, or `"none"`; `max_steps=32`. On failure returns `failed_step_index`, `remaining_steps`, and a compact state snapshot. |
| `freefall_say` | Show a short status line in the Skydive-style top HUD and optionally speak it through the configured TTS backend (`speak=False` for HUD-only). |
| `freefall_point` | Hand one short mouse instruction (for example `Click the "Apply" button`) to the pointer lane (`lane` is `"auto"`, `"ground"`, or `"dexter"`, default `"auto"`; `wait_change_ms=800`, `return_frame=False`). In the default `auto` lane, clicks use the local Grounder with 2-stage native-resolution `capture.crop` zoom confirmation (`cascade_stage`, `cascade_probes`); drags/servo route to Dexter. |
| `freefall_decide` | Ask `predicate`, `choice`, or `score` questions about the screen without acting. |
| `freefall_stop` | Cancel the current task and pending commands; a fresh frame is required to resume. |
| `freefall_set_mode` | Select a supported input mode (`dry-run`, `background`, `drive`) while idle; only the app grants drive consent. |
| `freefall_run_task` | Start a task with `mode`, optional `provider`/`decider`; poll progress with `freefall_task_status`. |
| `freefall_task_status` | Look up one task by numeric ID, including notes and completion state. |
| `freefall_tasks` | List this session's active, queued, done, and stopped tasks. |

### v2 Hybrid & Parallel Workspace Tools (5)

| Tool | Operations / behavior |
|---|---|
| `freefall_ui` | Zero-GPU X-Ray UI Automation + offline Windows OCR. Ops: `tree`, `act`, `find_text`, `office` (allowlisted WinCOM Excel/Word subops, formula-injection guarded, never saves), `macro` (EchoPath `list`/`match`/`save`/`save_program`/`replay`/`replay_program`/`auto_replay`), and `plan` (local Micro-Planner v5 single-step and `loop` fast-loop with `done_visual`, CANDID, and fail-closed `escalate_cloud`). Actions: `invoke`, `click`, `set_value`, `set_text`, `toggle`, `expand`, `collapse`, `select`, `scroll`, `focus`, `increment`, `decrement`. |
| `freefall_window` | Ops: `list`, `launch` (`background=True` default launches without stealing focus; visible Drive launches normalize, maximize, and pin `target_app`), `focus`, `maximize`, `restore` (native Win32; prefer over `press win+up`), `set_target`, `set_display`. When an app has several windows, focus/maximize/restore prefer the window this session launched last. |
| `freefall_workspace` | Parallel Windows workspaces without stealing focus. Ops: `status`, `create`, `launch`, `attach`, `pip_open`, `pip_close`, `unpark`, `close`; `mode` is `auto`, `vdd`, `pip`, or `rdp-child`. Default immediate mode is the zero-admin DWM thumbnail PiP viewport; optional IddCx VDD and read-only RDP loopback child-session readiness. See [the workspace spec](docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md). |
| `freefall_clipboard` | Read or write plain text in the Windows clipboard (`read`, `write`) without extra roundtrips. |
| `freefall_browser` | Zero-dependency CDP DOM/AX lane for Chrome, Edge, and Lightpanda. Ops: `tabs`, `launch`, `navigate`, `snapshot`, `click`, `fill`, `press`, `eval`, `screenshot`; O(1) compact AX `snapshot` -> `@eN` refs -> `click`/`fill`, navigation allowlist `http`/`https`/`about:blank`, loopback-only cleartext CDP, and one automatic retry on transient navigation resets. |

**Cross-lane and native fast paths:** `freefall_run` batches mixed lanes (`window`, `ui`, `office`, `act`, `browser`, `point`, `say`, `observe`, `clipboard`) in one cloud round-trip with per-step `on_fail` and failure diagnostics. `freefall_window(op="maximize"|"restore")` uses native Win32 `ShowWindow` instead of `press win+up` (which opens Windows 11 Snap Assist). `freefall_point` and semantic clicks use the local Grounder's 2-stage native-resolution `capture.crop` zoom cascade (`cascade_stage`, `cascade_probes`); semantic clicks additionally snap Grounder/Dexter hits to UIA and return top-5 UIA candidates on a miss. Grounder v3 training: [`colab/freefall_grounder_v3_native_crop.ipynb`](colab/freefall_grounder_v3_native_crop.ipynb) · [Open in Colab](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v3_native_crop.ipynb); see [colab/README.md](colab/README.md).

### Voice, Top-HUD Narration, TTS & Open Host Push

Freefall supports real-time two-way voice alongside desktop work: concise automatic HUD narration plus optional spoken messages via `freefall_say(text, speak=True)` and `freefall_act(..., say="...")`, live German-aware STT steering with a `Du: ...` HUD echo, and async non-blocking PCM24k TTS streaming to **any** local backend you choose (natural German neural models such as Pocket TTS v2, Supertonic 3, KittenTTS 2, or Kokoro-82M; any OpenAI-compatible local `/v1/audio/speech` server via `local:http:`; custom CLI via `local:cmd:`; plus Piper and 0-MB Windows SAPI fallbacks). While an MCP tool call runs, spoken corrections return in-band via `steering`; when the host is idle or thinking between tool calls, the pluggable `VoiceHostBridge` (`FREEFALL_VOICE_BRIDGE=auto`) pushes utterances over the loopback subscriber bus (`/v1/voice/subscribe` for Pi standalone, `/v1/voice/poll` for Claude Code hooks) or Paseo (`PASEO_AGENT_ID` via `paseo send --behavior steer`), plus custom `http:` / `cmd:` adapters. Configure `FREEFALL_VOICE_LANG=de`, `FREEFALL_TTS=<spec>`, and `FREEFALL_VOICE_BRIDGE=<spec>`. See [docs/voice-and-tts.md](docs/voice-and-tts.md) for setup, anti-echo behavior, host adapters, and model options.

---

## Key Features & macOS Parity

| Capability | macOS Original | Freefall Windows |
|---|---|---|
| High-speed display capture | ScreenCaptureKit / CGDisplayStream | DXGI Desktop Duplication (`IDXGIOutputDuplication`) + GDI `BitBlt` fallback |
| Scoped per-app background capture | `CGWindowListCreateImage` | `PrintWindow(..., PW_RENDERFULLCONTENT)` + DWM bounds |
| Full desktop injection (Drive Mode) | `CGEvent` tagged `0x05C7D1FE` | `SendInput` (`MOUSEEVENTF_VIRTUALDESK`, `KEYEVENTF_UNICODE`) tagged `0x05C7D1FE` |
| True Background Mode (per-app) | Accessibility (`AXUIElement`) + `CGEventPostToPid` | Dedicated COM `IUIAutomation` thread (`ax.query` + patterns) + `PostMessageW` fallback |
| Instant human/Esc abort | `CGEventTap` | `WH_KEYBOARD_LL` & `WH_MOUSE_LL` hooks filtering `OUR_TAG` |
| Task execution keep-awake | `caffeinate` | RAII `SetThreadExecutionState` (active task only) |
| Secret storage | macOS Keychain | Windows Credential Manager (`CredWriteW` / `CredReadW`) |
| Standalone / Client IPC | Unix domain socket `~/.freefall/*.sock` | Atomic JSON + 256-bit bearer-authenticated `127.0.0.1` loopback (`control-<port>.json`) |
| Click-through Companion HUD | SwiftUI transparent NSPanel | Layered `WS_EX_TRANSPARENT \| WS_EX_NOACTIVATE` overlay + separate interactive Confirmation Pill |
| Zero-GPU UI/OCR & CDP browser lanes | - | `freefall_ui` (`tree`/`act`/`find_text`), `freefall_clipboard`, and zero-dependency `freefall_browser` CDP for Chrome/Edge/Lightpanda |
| Cross-lane programs & native window state | - | `freefall_run` mixed-lane programs, EchoPath program macros, native `window` maximize/restore without Snap Assist |
| Parallel workspaces without focus theft | - | `freefall_workspace`: zero-admin DWM thumbnail PiP (default), optional IddCx VDD, optional RDP loopback child session |
| Dexter GPU Turbo | - | NVFP4/INT8/FP8/INT4 quantization, `--compile` (`torch.compile`), `--idle-unload-s` auto-sleep, and `dexter-server doctor` |
| Optional local PTT voice | - | Skyfall Dictation Mode: local Cohere Transcribe 2 (Nano/2B) + deterministic fast lane; complex requests go to the Host MCP Main Brain |
| Top-HUD narration & pluggable TTS | - | Concise HUD narration (`freefall_say`, `freefall_act(say=...)`), async PCM24k TTS streaming to any local backend, and German-aware live STT steering with `Du: ...` echo ([docs](docs/voice-and-tts.md)) |

### Security & Windows OS Boundaries

- **Zero External API Leakage in MCP Mode**: `Session.brain(planning=False)` runs `freefall_act` / `freefall_point` locally (`FREEFALL_DECIDER=local`) without contacting external LLM APIs even if provider defaults aren't customized.
- **Background Mode without hijacking your cursor**: Targeting a single declared application (`target_app`) uses UI Automation patterns and window messages (`PostMessageW`) while capturing that window via `PrintWindow`.
- **Keep-Awake without lock-screen bypass**: `--keep-awake` calls documented `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)` strictly while a task runs, clearing on drop. **Freefall never attempts Winlogon / lock-screen or UAC bypasses.**
- **MCP Safe Defaults**: `freefall mcp` defaults to `dry-run` unless attached to a live client session or explicitly opted into `FREEFALL_MCP_ALLOW_LIVE=1` (ideally scoped with `FREEFALL_TARGET_APP`).
- **Non-activating workspaces**: `freefall_workspace` defaults to the zero-admin DWM thumbnail PiP viewport; `scripts/setup-vdd.ps1` is a read-only readiness check and manual installation guide (it never elevates, installs, or writes the registry), and RDP child sessions require explicit Pro/Enterprise opt-in. **No lock-screen bypass, Winlogon injection, UAC bypass, or silent registry mutation.** See [the workspace spec](docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md).
- **Local optional voice**: Skyfall Dictation Mode keeps microphone audio and transcripts on the local machine using Cohere Transcribe 2 and the Zero-API host brain; no cloud speech or LLM keys are required. Top-HUD narration and pluggable TTS are also local-first and degrade to HUD-only when TTS is off. See [the voice spec](docs/SPEC_VOICE_SKYFALL_COHERE.md) and [Voice, Top-HUD Narration & TTS](docs/voice-and-tts.md).

---

## Agent Local Setup Prompt (Pi / OpenCode / Claude Code / Codex / Any CLI Agent)

Copy and paste the prompt below directly into **any** local coding agent (**Pi**, **OpenCode**, **Claude Code**, **Codex CLI**, etc.) to inspect your hardware, build/install Freefall + Dexter-1-0.8B, configure Zero-API MCP for that agent, and verify everything locally. It uses plain shell/file steps only and makes no ACP- or CLI-specific tool assumptions.

````text
Set up `BenjaminHornung/freefall-windows` locally on this machine in **Zero-API MCP + Local Dexter-1-0.8B** mode (do NOT ask for or configure external OpenAI, DeepSeek, Anthropic, Gemini, or OpenRouter API keys — you, the host coding/MCP agent, are the planner/brain).

Use only standard shell commands and direct config file edits available in your current environment. Do not assume proprietary slash commands or agent-specific plugins.

### 1. Inspect OS, Toolchain, and GPU Hardware
Run detection commands appropriate for this OS (PowerShell on Windows, bash on Linux/WSL):
- Detect OS/arch and working directory.
- Check installed tools: `git`, `uv` (or Python 3.12), `cargo`/`rustc`, `gh` (optional).
- Detect GPU & VRAM:
  - NVIDIA: `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`
  - Windows WMI fallback: `Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM`
  - AMD ROCm: `rocminfo` or `rocm-smi`
- Pick the best Dexter-1-0.8B runtime profile:
  - **NVIDIA RTX Blackwell (e.g. RTX PRO 500 6 GB) or RTX 30xx/40xx/50xx (< 8 GB VRAM)**: `cu128` wheels, `--dtype bf16`, `--quantize nvfp4` on Blackwell or `int8`/`fp8` fallback (~1.5-1.6 GB VRAM), optional `--compile`
  - **NVIDIA RTX >= 8 GB VRAM**: `cu128` wheels, `--dtype bf16`, `--quantize none` (or `int8` for extra speed; ~2.2 GB VRAM)
  - **NVIDIA GTX 1080 / Pascal (`sm_61`, 8 GB)**: `--dtype fp16 --quantize int8` (avoids slow BF16 emulation; `pointer_head` stays FP32)
  - **AMD Radeon RX 7900 XTX / RDNA3**: ROCm PyTorch wheels, `--dtype bf16` (SDPA auto-enabled)
  - **Low VRAM GPU (<= 4 GB)**: `--dtype bf16 --quantize int4` (~1.2–1.3 GB VRAM)
  - **CPU-only / No local GPU**: ask whether to run CPU `--dtype fp32 --quantize int8` or tunnel `ws://127.0.0.1:8770/ws` over SSH to a GPU machine on the LAN.

### 2. Clone & Install Components
- Clone `https://github.com/BenjaminHornung/freefall-windows.git` (or pull latest `main` if already cloned).
- On Windows, run `scripts/setup-windows.ps1` (if `cargo` is missing on Windows and the user prefers prebuilt binaries over installing MSVC Build Tools + Rustup, offer to download the latest `freefall-win-x86_64-msvc` artifact via `gh run download` or GitHub Actions).
- Install Dexter server dependencies into `dexter-server/server/.venv`:
  - Windows NVIDIA: run `scripts/setup-dexter-nvidia.ps1 -Dtype <chosen> -Quantize <chosen>`
  - Windows AMD ROCm: run `scripts/setup-dexter-rocm-win.ps1 -Dtype bf16 -Quantize <chosen>`
  - Linux AMD ROCm: run `scripts/setup-dexter-rocm-linux.sh`
  - CPU / Generic: create `.venv` in `dexter-server/server` with `uv venv --python 3.12 && uv pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision -e . pytest pytest-asyncio`

### 3. Verify Locally Before Wiring MCP
Run and report pass/fail & numbers:
1. `brain`: `.venv/Scripts/freefall.exe doctor` (or `.venv/bin/freefall doctor`); note the `Recommended profile:` line for the portable local-model stack.
2. `dexter-server/server`: run `dexter-server doctor`, then `dexter-server bench --synthetic --device auto --dtype <chosen> --quantize <chosen> --runs 10 --warmup 2 --json`
3. `app-win` (if built): run `freefall-client.exe doctor` and `freefall-client.exe bench-capture --frames 30 --width 1920 --height 1080 --max-edge 1366`; run `freefall workspace status` to confirm the zero-admin DWM PiP workspace backend is available

### 4. Configure Local Dexter Service & Zero-API Env
Never commit secrets or `.env`. Create `.env` locally (ignored by git) or configure MCP `env` with ONLY:
- `FREEFALL_DECIDER=local`
- `FREEFALL_POINTER=dexter`
- `FREEFALL_DEXTER_URL=ws://127.0.0.1:8770/ws`
- `FREEFALL_MAX_EDGE=1366`
Keep `FREEFALL_MCP_ALLOW_LIVE=0` (`dry-run`) by default unless the user explicitly asks for `FREEFALL_MCP_ALLOW_LIVE=1` (if enabling live standalone MCP without the GUI client, ask which `FREEFALL_TARGET_APP` executable name like `notepad.exe` to scope to).
Start Dexter server (in background/separate terminal) on `127.0.0.1:8770`:
`dexter-server serve --host 127.0.0.1 --port 8770 --device <cuda:0|cpu> --dtype <chosen> --quantize <chosen> [--compile] [--idle-unload-s <sec>]`
`--compile` enables `torch.compile` on the prefix encoder; optional `--idle-unload-s <sec>` unloads weights after idle time and reloads on demand (useful when sharing a 6 GB or 8 GB GPU with optional local voice).
For the portable local Grounder/Micro-Planner/Verifier stack instead of Dexter, run `.\scripts\start-local-models.ps1 -Profile auto|cpu-only|igpu|rtx4gb` (use the profile `freefall doctor` recommends; see [Portable Local Model Profiles](#portable-local-model-profiles--tests)).

### 5. Register MCP Automatically for This Agent
Detect which MCP client configuration applies to our active agent/environment and write/register the server using **absolute paths** to `<repo>/brain/.venv/Scripts/freefall.exe` (Windows) or `<repo>/brain/.venv/bin/freefall` (Linux/macOS):
- Or use the built-in installer: `freefall install-mcp --client claude|codex|cursor|project|all --dry-run`, then rerun without `--dry-run` to update only the `freefall` entry (backs up existing files to `.bak`).
- **Claude Code**: `claude mcp add --scope user freefall -e FREEFALL_DECIDER=local -e FREEFALL_POINTER=dexter -e FREEFALL_DEXTER_URL=ws://127.0.0.1:8770/ws -- <abs_freefall_exe> mcp` (or edit `~/.claude.json` `mcpServers.freefall`).
- **OpenCode**: add `"freefall": { "type": "local", "command": ["<abs_freefall_exe>", "mcp"], "environment": { "FREEFALL_DECIDER": "local", "FREEFALL_POINTER": "dexter", "FREEFALL_DEXTER_URL": "ws://127.0.0.1:8770/ws" } }` under `"mcp"` in `opencode.json` / `~/.config/opencode/opencode.json`.
- **Codex CLI**: add `[mcp_servers.freefall]` with `command = "<abs_freefall_exe>"`, `args = ["mcp"]`, and `[mcp_servers.freefall.env]` (`FREEFALL_DECIDER = "local"`, `FREEFALL_POINTER = "dexter"`, `FREEFALL_DEXTER_URL = "ws://127.0.0.1:8770/ws"`) in `~/.codex/config.toml`.
- **Pi / Other Stdio or HTTP MCP Agents**: configure stdio `["<abs_freefall_exe>", "mcp"]` with the same `FREEFALL_DECIDER` / `FREEFALL_POINTER` / `FREEFALL_DEXTER_URL` env vars, or start `freefall mcp --http 127.0.0.1:8766` with a locally generated 32+ char `FREEFALL_MCP_TOKEN` Bearer header (never commit the token).

### 6. Smoke Test & Final Report
- Verify the Dexter WebSocket `/ws` responds (e.g., `freefall doctor` / probe) and verify the MCP server exposes all 16 tools (`freefall_observe`, `freefall_act`, `freefall_run`, `freefall_say`, `freefall_point`, `freefall_decide`, `freefall_stop`, `freefall_set_mode`, `freefall_run_task`, `freefall_task_status`, `freefall_tasks`, `freefall_ui`, `freefall_window`, `freefall_workspace`, `freefall_clipboard`, `freefall_browser`).
- If the Windows client is running, verify `freefall workspace status` and `freefall workspace pip-open` work without Administrator rights; optional VDD installation is manual via `scripts/setup-vdd.ps1 -HelpInstall` and is never automatic.
- Summarize: GPU profile selected, exact command lines to start `dexter-server`, `freefall-win.exe`, and `freefall mcp`, where MCP config was written, and safety boundaries (`dry-run` default, per-app `background` vs explicit `drive` consent, RAII keep-awake, non-activating workspaces).
````

---

## Quick Start (Zero-API Dexter + MCP)

### 1. Install Freefall Brain + Rust Native Client on Windows
```powershell
.\scripts\setup-windows.ps1 -RunTests
```

### 2. Start Your Local Dexter-1-0.8B Server

For the portable local Grounder/Micro-Planner/verifier stack, run `freefall doctor` for the recommended profile and start it with `.\scripts\start-local-models.ps1 -Profile auto|cpu-only|igpu|rtx4gb` (see [Portable Local Model Profiles & Tests](#portable-local-model-profiles--tests)).

| GPU | VRAM | Recommended Command | Notes |
|---|---|---|---|
| **NVIDIA RTX PRO 500 Blackwell** (Laptop) | 6 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16 --quantize nvfp4 --compile` | CUDA 12.8 (`cu128`, [`scripts/setup-dexter-nvidia.ps1`](scripts/setup-dexter-nvidia.ps1)); `nvfp4` is Blackwell-native (use `int8`/`fp8` fallback); `~1.5 GB` VRAM with `int8`/`fp8`, `~1.2 GB` with `int4`, `~2.2 GB` unquantized `bf16`; `--compile` enables `torch.compile`. |
| **AMD Radeon RX 7900 XTX** | 24 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16` | ROCm uses native PyTorch SDPA automatically (`supports_flash_attention()` guards `torch.version.hip`). |
| **NVIDIA GTX 1080** | 8 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype fp16 --quantize int8` | Avoids slow BF16 emulation on Pascal (`sm_61`); `int8` halves weight traffic while `pointer_head` stays FP32. |
| **CPU Fallback / CI Benchmark** | — | `dexter-server serve --host 127.0.0.1 --port 8770 --device cpu --dtype bf16 --quantize int8` | Uses PyTorch `_weight_int8pack_mm` (`pointer_head` stays FP32). |

### Dexter Phase 3 GPU Turbo & Diagnostics

```powershell
dexter-server doctor
dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16 --quantize nvfp4 --compile --idle-unload-s 300
```

- `--quantize nvfp4|int4|int8|fp8|none` selects weight quantization. `nvfp4` is Blackwell-native; `int4`/`int8`/`fp8` provide portable fallbacks for lower-VRAM GPUs, AMD ROCm, GTX 1080 Pascal, and CPU where supported; `none` keeps full precision. Sensitive heads (including `pointer_head`) remain unquantized.
- `--compile` enables `torch.compile` optimize mode on the prefix encoder.
- `--idle-unload-s <sec>` (or `DEXTER_IDLE_UNLOAD_S`, default `0` = disabled) unloads CUDA model weights from VRAM after the configured idle period and reloads them on demand (idle auto-sleep); omit it to keep weights resident. This is useful on 6 GB and 8 GB GPUs shared with optional local models such as Skyfall voice.
- `dexter-server doctor` reports the Python/PyTorch and CUDA/GPU/VRAM environment, BF16/quantization/NVJPEG capabilities, supported quantize modes, and an optional synthetic latency probe; it supports `--device`, `--no-probe`, and `--json`.

### 3. Connect Your Coding Agent via MCP (No API Keys)

Set these environment variables (no OpenAI/DeepSeek/OpenRouter keys needed):
```powershell
$env:FREEFALL_DECIDER = "local"
$env:FREEFALL_POINTER = "dexter"
$env:FREEFALL_DEXTER_URL = "ws://127.0.0.1:8770/ws"
```

- **Claude Code** (auto script):
  ```powershell
  .\scripts\install-claude-mcp.ps1 -TargetApp "notepad.exe"
  ```
  (Add `-AllowLive` to set `FREEFALL_MCP_ALLOW_LIVE=1` if you want standalone MCP without launching `freefall-win.exe` first.)

- **OpenCode** (`opencode.json`):
  ```json
  {
    "mcp": {
      "freefall": {
        "type": "local",
        "command": ["C:\\path\\to\\freefall-windows\\brain\\.venv\\Scripts\\freefall.exe", "mcp"],
        "environment": {
          "FREEFALL_DECIDER": "local",
          "FREEFALL_POINTER": "dexter",
          "FREEFALL_DEXTER_URL": "ws://127.0.0.1:8770/ws"
        }
      }
    }
  }
  ```

- **Codex CLI** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.freefall]
  command = "C:\\path\\to\\freefall-windows\\brain\\.venv\\Scripts\\freefall.exe"
  args = ["mcp"]

  [mcp_servers.freefall.env]
  FREEFALL_DECIDER = "local"
  FREEFALL_POINTER = "dexter"
  FREEFALL_DEXTER_URL = "ws://127.0.0.1:8770/ws"
  ```

#### One-command MCP install

```powershell
freefall install-mcp --client claude|codex|cursor|project|all --dry-run
```
`--client` defaults to `all`; run without `--dry-run` to update only the `freefall` entry in Claude Code, Codex CLI, Cursor, and project `.mcp.json` configs (`--target-path` requires a single client), backing up existing configs to `.bak` and preserving other servers/settings. It writes `FREEFALL_DECIDER=local` and `FREEFALL_POINTER=auto` plus any optional flags: `--approval-mode auto|per-task|per-action`, `--microplanner-url`, `--ground-url`, `--tts`, `--lang`.

- **Pi / Any Generic Stdio or Streamable-HTTP MCP Agent**:
  - Stdio: run `<repo>\brain\.venv\Scripts\freefall.exe mcp` with `FREEFALL_DECIDER=local`, `FREEFALL_POINTER=dexter`, `FREEFALL_DEXTER_URL=ws://127.0.0.1:8770/ws`.
  - Local authenticated HTTP: set a random 32+ char `FREEFALL_MCP_TOKEN` and run `freefall mcp --http 127.0.0.1:8766`.

<details>
<summary>Optional: Standalone Autonomous Planner Mode (when running <code>freefall run</code> / GUI without an external MCP host)</summary>

If you run `freefall serve` + `freefall-win.exe` directly without OpenCode/Pi/Claude/Codex driving it over MCP, you can point the standalone planner at an OpenAI-compatible, DeepSeek, OpenCode Go, or OpenRouter endpoint:
```powershell
$env:DEEPSEEK_API_KEY = "replace-me"
freefall serve --provider deepseek:deepseek-chat --decider local
```
</details>

### 4. Windows VDD & Live PiP Workspaces

From the repository root after `scripts/setup-windows.ps1`:

```powershell
# Zero-admin DWM thumbnail PiP (default immediate mode): no Administrator rights or kernel driver
.\brain\.venv\Scripts\freefall.exe workspace status
.\brain\.venv\Scripts\freefall.exe workspace pip-open

# Optional: read-only VDD/PiP/RDP readiness check (no changes, no elevation)
.\scripts\setup-vdd.ps1 -Status

# Print manual MikeTheTech VDD installation guidance (script never downloads or installs)
.\scripts\setup-vdd.ps1 -HelpInstall
```

- **Default - DWM PiP viewport:** `DwmRegisterThumbnail` / `DwmUpdateThumbnailProperties` renders a live floating preview (60 fps target) using `SW_SHOWNOACTIVATE` / `SetWindowPos(SWP_NOACTIVATE)` and background UIA/`PrintWindow` binding. Works immediately without Administrator rights or kernel drivers.
- **Optional - IddCx VDD:** recommended `1366x768` virtual monitor (MikeTheTech VDD or Parsec VDD) for full DXGI/WGC capture without a physical monitor. `scripts/setup-vdd.ps1` only reports readiness and prints manual installation guidance; actual driver installation is a separate explicit elevated step by the user. Target the virtual display through `freefall_workspace` (`mode="vdd"`).
- **Optional - RDP loopback PiP:** Windows Pro/Enterprise only; `mstscax.dll` + `EnableChildSessions` local loopback child session for full independent mouse/keyboard/focus isolation. Readiness inspection is read-only; enabling RDP/child sessions requires explicit administrator opt-in and never happens silently.
- **MCP & CLI surface:** `freefall_workspace` ops `status`, `create`, `launch`, `attach`, `pip_open`, `pip_close`, `unpark`, `close` with `mode` `auto|vdd|pip|rdp-child`; `freefall workspace` provides `status`, `pip-open`, `pip-close`, `unpark`, and `vdd` CLI helpers. Full comparison matrix: [docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md](docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md).

---

## Performance Optimizations

### 1. Dexter-1-0.8B Inference, Quantization & Why Cross-Step Caching Replaces KV-Cache Quantization

- **No autoregressive KV cache in Dexter-1**: [`Qwen3_5Backbone.forward()`](dexter-server/server/src/dexter_model/prefix.py) performs a single-pass prefix prefill (`past_key_values=None`, `use_cache=False`) and predicts action chunks directly via `StepExpert`—there is no token-by-token autoregressive KV cache to quantize.
- **Vectorized Gated Delta Rule (`fast_chunk_gated_delta_rule`)**: Replaces the 63-iteration sequential Python solver loop in `transformers`' `torch_chunk_gated_delta_rule` with one fused 3D `torch.linalg.solve_triangular` call, cached identity matrices, precomputed chunk tensors, and L2-friendly 32-token chunks on CPU (while keeping native Triton `fla` intact whenever installed on CUDA).
- **Maskless Causal Fast Path & Cached Pixel Normalization**: [`build_native_prefix()`](dexter-server/server/src/dexter_model/prefix.py) detects unpadded causal layouts on CPU (zero CUDA sync) so [`Qwen3_5Backbone.forward()`](dexter-server/server/src/dexter_model/prefix.py) passes `attention_mask=None` straight to PyTorch SDPA (`is_causal=True`) without materializing an `L x L` float bias matrix or running 24 redundant `.where()` masks, [`PointerHead.compute_scores()`](dexter-server/server/src/dexter_model/policy.py) slices prompt tokens without `argsort`+`gather`, and `normalize_pixels()` caches channel mean/std tensors on device.
- **Cross-step caching (`dexter_model.cache`)**: [`FrameDecodeCache`](dexter-server/server/src/dexter_model/cache.py) (decode + per-frame native resize before stacking), [`VisionEmbedCache`](dexter-server/server/src/dexter_model/cache.py), and [`PromptTokenCache`](dexter-server/server/src/dexter_model/cache.py) eliminate redundant work across consecutive GUI agent steps.
- **Selective Weight Quantization & Native CPU/CUDA Kernels (`--quantize` / `DEXTER_QUANTIZE`)**: [`quantize_policy()`](dexter-server/server/src/dexter_model/quantize.py) supports `nvfp4` (Blackwell CUDA), `int8`, `int8-dynamic`, `fp8`, `fp8-dynamic`, and `int4`—using `torchao` on CUDA when installed, and native `torch._weight_int8pack_mm` / `torch._weight_int4pack_mm_for_cpu` / post-scaled FP8 & guarded CUDA `torch._scaled_mm` in the built-in wrappers. Sensitive heads (`pointer_head` in FP32, `task_status_head`, `step_expert`, `state_proj`, `patch_embed`, `embed_tokens`, `lm_head`) always stay unquantized to preserve click accuracy. The Phase 3 flags `--quantize nvfp4|int4|int8|fp8|none`, `--compile`, `--idle-unload-s <sec>`, and `dexter-server doctor` are summarized under **Dexter Phase 3 GPU Turbo & Diagnostics** above.

### 2. Freefall Brain & Rust Native Client

- **Rust Native Client (`app-win/`)**: Compiles with `opt-level=3`, `lto="thin"`, `codegen-units=1`, enables **`jpeg-encoder` `simd` (AVX2 YCbCr conversion + AVX2 FDCT)**, evaluates screen diffs *before* encoding on a **16x-smaller L2-resident `u32` subsampled grid** inside [`FrameGate`](app-win/crates/freefall-core/src/frame_gate.rs) (~518 KB vs 8.3 MB at 1080p), downscales via stack-allocated `x_map` + aligned `u32` pixel copies, encodes directly after the 13-byte wire header (`encode_jpeg_append` -> [`send_jpeg_framed`](app-win/crates/freefall-core/src/client.rs) zero-copy send), defaults `--max-edge` / `FREEFALL_MAX_EDGE` to `1366`, and uses non-blocking `AcquireNextFrame(0)` + empty-frame skip in [`DxgiState`](app-win/crates/freefall-win-sys/src/capture.rs).
- **Brain (`brain/`)**: [`lit_bbox()`](brain/src/freefall/point/dexter.py) checks exact ITU-R 601-2 opposite corners in O(1) before falling back to a precomputed LUT, [`DexterPointer`](brain/src/freefall/point/dexter.py) caches decoded frames AND cropped base images (`is img` identity check + localized cursor patch restore), and [`gate.py`](brain/src/freefall/capture/gate.py) uses `Image.Resampling.BOX` + `reducing_gap=2.0` + thread-local `BytesIO` + `subsampling=2`.

### Measured Speedups & Memory Savings (2-vCPU CI Devbox)

| Component / Benchmark | Original Baseline | Previous Round | Latest Optimized | Total Improvement |
|---|---|---|---|---|
| **Rust** `bench-capture` (`1920x1080 -> 1366x768`, `--max-edge 1366`) | `38.69 ms` (`33.3 KB`) | `22.09 ms` | **`11.90 ms`** (`17.1 KB`) | **-69.2%** latency (**-46.1%** vs R1) / **-48.5%** bytes |
| **Rust** `bench-capture` (`1920x1080 -> 1920x1080`, changed frame) | `38.08 ms` | `36.34 ms` | **`19.64 ms`** | **-48.4%** latency (**-46.0%** vs R1) |
| **Rust** `FrameGate` static idle tick (`1920x1080`) | `38.08 ms` | `0.001 ms` | **`0.001 ms`** | **>99.9%** idle encode skip |
| **Dexter** `fast_chunk_gated_delta_rule` (`seq=137` / `seq=256`) | `15.46 ms` / `24.14 ms` | — | **`10.45 ms`** / **`17.72 ms`** | **-32.4%** / **-26.6%** (`-18.9%` at 512, `-12.7%` at 1024) |
| **Dexter** `tiny_policy` end-to-end (`240x180`, cached / sliding) | `64.34 ms` | `38.21 ms` / `62.90 ms` | **`18.10 ms`** / **`26.84 ms`** | **-71.9%** cached / **-57.3%** sliding |
| **Dexter** `tiny_policy` BF16 quantized (`int8` / `int4` / `fp8` sliding) | `146.69` / `68.28` / `137.86 ms` | — | **`35.97`** / **`39.74`** / **`56.50 ms`** | **-75.5%** (`int8` 4.08x) / **-41.8%** (`int4`) / **-59.0%** (`fp8`) |
| **Dexter** BF16 linear probe (`int8` / `int4` compute & mem) | `8.04 ms` (`2.002 MB`) | — | **`3.60 ms`** (`1.005 MB`) / **`3.89 ms`** (`0.533 MB`) | **-55.2%** (`int8`) / **-51.6%** (`int4`) compute; **-49.8% / -73.4%** mem |
| **Brain** `lit_bbox` (`1920x1080` full screen) | `7.74 ms` | `7.74 ms` | **`0.004 ms`** | **-99.9%** |
| **Brain** `DexterPointer._encode` (`1366x768` cropped, cursor patch) | `9.36 ms` | `5.13 ms` | **`3.76 ms`** | **-59.8%** vs orig (**-26.7%** vs R1) |
| **Brain** `downscale` & `thumbnail` (`1920x1080 -> 1366` / `96x60`) | `25.69 ms` / `6.82 ms` | — | **`19.67 ms`** / **`3.21 ms`** | **-23.4%** / **-52.9%** |

### Measured on Windows 11 + NVIDIA RTX PRO 500 Blackwell Laptop (6 GB, CUDA 12.8)

Fresh local measurements (`PyTorch 2.10.0+cu128`, `nvJPEG CUDA` enabled, without optional `torchao`/`fla` kernels; Rust MSVC `--release`):

| Component / Benchmark | Mode / Config | Weights | Peak VRAM | Latency (p50 / p95) | Notes |
|---|---|---:|---:|---:|---|
| **Rust** `bench-capture` (`1920x1200 -> 1366x854`) | DXGI + D3D11 downscale | — | — | **`8.11 ms` / `9.20 ms`** | `-60.2%` vs legacy `20.37 ms`; idle gate `0.001 ms` |
| **Rust** UIA hot-cache query (`n=200`, 64 elements) | Always-hot COM cache | — | — | **`0.014 ms` / `0.019 ms`** | `<0.06 ms` max vs `50–500 ms` cold COM walk |
| **Rust** `bench-ocr-index` lookup | Spatial OCR index | — | — | **`0.028 ms`** | Sub-millisecond cached lookup |
| **Brain** Live CDP browser snapshot (persistent domains) | Zero-dep Chrome CDP | — | — | **`8.7 ms`** | `fill + click + eval` roundtrip `103.4 ms` |
| **Brain** Live DWM PiP open (`DwmRegisterThumbnail`) | Zero-admin `pip` mode | — | — | **`15.8 ms`** | Hardware-composited thumbnail preview |
| **Dexter** `doctor` synthetic probe (`cuda:0`) | `bf16` | — | — | **`0.53 ms` / `1.44 ms`** | `sm_120`, `nvjpeg_cuda=true` |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 15 runs) | `bf16`, `quantize=none`, `--cuda-graphs` | `2116.0 MB` | `2366.9 MB` | **`211.0 ms` / `216.6 ms`** | Fastest (`-20.3%` vs prior `264.7 ms` eager) |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 15 runs) | `bf16`, `quantize=fp8_w8a8`, `--cuda-graphs` | `1548.4 MB` (`-26.8%`) | `1807.1 MB` | **`218.1 ms` / `241.0 ms`** | Best 6 GB laptop balance (`-29.8%` faster than `int8`, bit-exact vs eager FP8) |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 15 runs) | `bf16`, `quantize=none` (eager) | `2116.0 MB` | `2356.2 MB` | **`246.5 ms` / `258.2 ms`** | Unquantized eager baseline |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 15 runs) | `bf16`, `quantize=fp8_w8a8` (eager) | `1548.4 MB` (`-26.8%`) | `1797.3 MB` | **`257.6 ms` / `272.2 ms`** | `torch._scaled_mm` FP8 Tensor Cores (`-53 ms` vs `int8`) |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 10 runs) | `bf16`, `quantize=int8` (PyTorch) | `1549.4 MB` (`-26.8%`) | `1792.8 MB` | **`310.8 ms` / `365.7 ms`** | Weight-only dequant overhead on compute-bound prefill |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 10 runs) | `bf16`, `quantize=int4` (PyTorch) | `1273.5 MB` (`-39.8%`) | `1511.5 MB` | **`340.3 ms` / `381.0 ms`** | `-35.8%` peak VRAM |
| **Dexter-1-0.8B** checkpoint (`1366x768`, 10 runs) | `bf16`, `quantize=nvfp4` (PyTorch E2M1) | `1300.1 MB` (`-38.6%`) | `1570.6 MB` | **`421.4 ms` / `434.9 ms`** | `-33.3%` peak VRAM; hardware FP4 speedup requires `torchao` |

---

## Architecture Specifications

- [Split-GPU Architecture](docs/architecture-split-gpu.md) - MCP Agent -> Brain (`:8765`) -> RTX `CUDA0` Holo v2 grounder (`:8771`) + Intel Arc `Vulkan1` d1-2B verifier (`:8782`) and Micro-Planner v5 (`:8082`) -> Rust native host; Fast Channels decision matrix, safety invariants, and developer commands.
- [Parallel Workspace, Live PiP & VDD](docs/SPEC_PARALLEL_WORKSPACE_PIP_VDD.md) - Option A IddCx VDD, Option B RDP loopback child-session PiP, Option C zero-admin DWM thumbnail PiP (default immediate mode), comparison matrix, `freefall_workspace` / `freefall workspace` surface, and security non-goals.
- [Skyfall Dictation Mode (PTT + Cohere Transcribe 2)](docs/SPEC_VOICE_SKYFALL_COHERE.md) - optional local Push-to-Talk dual-path voice: Cohere Transcribe 2 (2B) / Nano (450M), deterministic fast-lane single-step commands, complex requests to the Host MCP Main Brain, and single-host VRAM/RAM budgets.
- [Voice, Top-HUD Narration & TTS](docs/voice-and-tts.md) - real-time two-way voice while Freefall runs: `freefall_say` / `freefall_act(say=...)` HUD + TTS messages, automatic concise action narration, pluggable local TTS (Pocket TTS v2, Supertonic 3, KittenTTS 2, Kokoro-82M, local HTTP/CLI, Piper, SAPI), German-aware live STT steering, and anti-echo protection.

### Portable Local Model Profiles & Tests

On Windows, `freefall doctor` prints the GPU recommendation as `Recommended profile: <profile> (<reason>)` using the same rules as `scripts/start-local-models.ps1 -Profile`:

| Profile | Resident local models |
|---|---|
| `auto` (default) | Picks `rtx4gb` for an NVIDIA GPU with at least 3.5 GB VRAM, `igpu` for Intel/AMD, otherwise `cpu-only` |
| `cpu-only` | No resident models; UIA, OCR, EchoPath, and the fuzzy matcher need no GPU. Optional on-demand CPU grounder: `-GrounderDevice cpu -GrounderQuant Q4_K_M` |
| `igpu` | Grounder `Q4_K_M` on the Intel/AMD GPU through Vulkan (nothing else) |
| `rtx4gb` | Grounder `Q8_0` on the NVIDIA GPU; d1-2B verifier only when a separate Intel Arc GPU is present. Micro-Planner is opt-in (`-MicroPlannerDevice cuda` or `-MicroPlannerOnly`) |

```powershell
.\scripts\start-local-models.ps1 -Action start|stop|status -Profile auto|cpu-only|igpu|rtx4gb
```

Explicit `-GrounderQuant`, `-GrounderDevice`, `-MicroPlannerQuant`, `-MicroPlannerDevice`, and `-MicroPlannerOnly` override the profile; ports default to `8770`/`8771`/`8782`/`8082` (`-DexterWsPort`, `-DexterPort`, `-VerifierPort`, `-MicroPlannerPort`).

- Training and evaluation: [colab/README.md](colab/README.md) — Grounder v3 [`colab/freefall_grounder_v3_native_crop.ipynb`](colab/freefall_grounder_v3_native_crop.ipynb), Micro-Planner v5 [`colab/freefall_microplanner_v5_sft_dpo.ipynb`](colab/freefall_microplanner_v5_sft_dpo.ipynb), plus `scripts/harvest_gui_traces.py` and `scripts/eval_grounder_gguf.py`.
- Run Brain + Dexter + Rust suites with a PASS/FAIL summary via `.\scripts\test-all.ps1` (`-Suite All|Brain|Dexter|Rust`).

---

## Linux Support (X11, Wayland & Xephyr)

Freefall also runs natively on Linux via the shared pure-Rust workspace (`crates/freefall-linux-sys`, zero C `-dev` build headers required), Python Brain/MCP (`freefall mcp` over private Unix sockets), and local GPU model scripts:

| Capability | Linux Implementation |
|---|---|
| **Display & Capture** | X11 **MIT-SHM** (single-pass aligned `u32` copy + zero-copy `LastNativeFrame` buffer recycling + stack-allocated `x_map` downscaler) + **XDamage** dirty-rect tracking (`GetImage` fallback); native Wayland via persistent **PipeWire** stream (`xdg-desktop-portal` ScreenCast) or **`grim`** |
| **Input, KillSwitch & PTT** | Persistent pooled X11 **XTest** connection with cached shifted/unshifted keymap (ASCII, German umlauts `äöüß`, `€`, numpad, horizontal scroll, held-input cleanup) + **XInput2** global Escape/user-input & **Push-to-Talk** raw keyboard monitor (filters XTest virtual devices); native Wayland via **`xdg-desktop-portal` RemoteDesktop** (persistent `restore_token`) |
| **Accessibility (`freefall_ui`)** | Pure-Rust **AT-SPI2 D-Bus** (`zbus`) with pooled D-Bus connection, coalesced low-priority background `warm_up()`/refresh, canonical UIA-compatible roles/states, and direct `Action`/`EditableText`/`Value`/`Component` actions (works on X11 & Wayland) |
| **Window Events, Ops & OCR** | Event-driven **`WinEventMonitor`** (Hyprland `.socket2.sock` & X11 `PropertyNotify`/`SubstructureNotify`), pooled EWMH + `_NET_WORKAREA` + cached `/proc/<pid>/exe`, Wayland adapters for **Hyprland** (`hyprctl`), **Sway** (`swaymsg`), and **KDE** (`kdotool`); dirty-rect cropped 1-byte **PGM** offline **Tesseract** OCR (`OMP_THREAD_LIMIT=1`) with per-thread Linux `nice` priorities |
| **Parallel Workspaces** | Zero-admin isolated **`Xephyr`** live PiP workspace (runs on X11 and on Wayland via XWayland with independent mouse/focus) plus `Xvfb`/`gamescope`/`weston` readiness checks |
| **Audio, Clipboard & HUD** | **PipeWire** (`pw-record`/`pw-play`) with PulseAudio/ALSA fallback; `wl-copy`/`wl-paste` or `xclip`/`xsel`; `systemd-inhibit` RAII keep-awake; fail-closed `zenity`/`kdialog` Drive consent; non-spamming `org.freedesktop.Notifications` HUD |

```bash
# Non-destructive Linux setup (Brain .venv + native release freefall-client + optional tool check)
./scripts/setup-linux.sh --run-tests

# Or inspect / benchmark manually
./app-win/target/release/freefall-client doctor --json
./app-win/target/release/freefall-client workspace
./app-win/target/release/freefall-client bench-capture --frames 15 --max-edge 1366

# Optional: start local GGUF model stack on Linux (ports 8771 / 8782 / 8082)
./scripts/start-local-models.sh status

# Register Freefall MCP (including OpenCode)
brain/.venv/bin/freefall install-mcp --client opencode --dry-run
```

Measured native Linux `--release` `freefall-client` benchmarks (2-vCPU Linux VM, live X11 `1280x1024`):
- Live X11 capture (`1280x1024 -> 1280x1024`): **`12.38 ms`** p50 (`0.001 ms` static `FrameGate` idle tick, `0.011 ms` spatial OCR index lookup)
- Mock capture (`1280x720 -> 1280x720`): **`9.55 ms`** p50; (`1920x1080 -> 1366x768`): **`16.25 ms`** p50 (**47.9% faster** than legacy `31.20 ms`)

---

## Running Tests & Cross-Compiling

```bash
# 1. Freefall Brain + Zero-API MCP tests
cd brain && uv venv && uv pip install -e ".[dev]" && .venv/bin/pytest -q

# 2. Dexter Server tests & synthetic benchmarks (CPU)
cd dexter-server/server && uv venv && uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision -e . pytest pytest-asyncio
.venv/bin/pytest -q tests/test_cli.py tests/test_prompt.py tests/test_optimizations.py tests/test_serve.py tests/test_quantize_nvfp4.py tests/test_gpu_turbo.py tests/test_autosleep_doctor.py
.venv/bin/pytest -q ../interfaces/tests/test_protocol.py ../interfaces/tests/test_session.py
.venv/bin/dexter-server doctor --device cpu --no-probe --json
.venv/bin/dexter-server bench --synthetic --device cpu --dtype bf16 --quantize int8 --runs 10 --warmup 2 --json

# 3. Rust Workspace + Live Rust<->Python WebSocket Interop + Linux native & Windows .exe builds
cd app-win
FREEFALL_REQUIRE_BRAIN_INTEROP=1 cargo test --workspace
cargo build --release --bin freefall-client
cargo build --release --target x86_64-pc-windows-gnu
```

## License & Notices

MIT License (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). [`dexter-server/`](dexter-server/) retains its upstream Apache-2.0 [`LICENSE`](dexter-server/LICENSE).
