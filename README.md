# Freefall Windows

A Windows-native, performance-optimized port of [**Freefall**](https://github.com/walidboulanouar/freefall) paired with a GPU-tuned [**Dexter-1-0.8B**](https://github.com/Steelman-Labs/dexter) pointer server.

Freefall Windows gives local and remote AI agents **live visual observation**, **per-app Background Mode** (`IUIAutomation` + `PostMessageW` + `PrintWindow`), **full-desktop Drive Mode** (`SendInput` + `WH_KEYBOARD_LL`/`WH_MOUSE_LL` interrupt guard), **Claude Code MCP integration**, and a **native Rust Windows desktop app** (`freefall-win.exe`).

---

## Architecture

```mermaid
flowchart LR
    WIN["app-win Rust Client (freefall-win.exe / freefall-client.exe)"]
    BRAIN["brain/ Python Brain (freefall serve / freefall mcp)"]
    PLAN["Planner (DeepSeek / OpenCode Go / OpenRouter / Claude Code MCP)"]
    DECIDE["Safety Decider (local / decisions:openrouter:...)"]
    DEXTER["dexter-server/ (Dexter-1-0.8B CUDA/ROCm)"]

    WIN <-- "WebSocket /v1/session (Binary JPEG + JSON)" --> BRAIN
    BRAIN <--> PLAN
    BRAIN --> DECIDE
    BRAIN <-- "WebSocket /ws (MsgPack pooled)" --> DEXTER
```

### Repository Layout

| Directory | Role |
|---|---|
| [`brain/`](brain/) | Python Freefall Brain, safety gate, MCP server (`freefall mcp`), Windows capture/input backends, DeepSeek & OpenCode Go providers, OpenRouter multimodal deciders |
| [`dexter-server/`](dexter-server/) | Dexter-1-0.8B pointer model & WebSocket server tuned for 6 GB NVIDIA Blackwell (`--dtype bf16`), 24 GB AMD ROCm (`sdpa`), GTX 1080 (`--dtype fp16`), plus `dexter-server bench` |
| [`app-win/`](app-win/) | Native Rust workspace (`freefall-core`, `freefall-win-sys`, `freefall-app`) building `freefall-win.exe` (Tray + Control Panel + HUD + Confirm Pill) and `freefall-client.exe` |
| [`scripts/`](scripts/) | Setup helpers for Windows Python/Rust, CUDA 12.8 Blackwell, AMD ROCm (Windows & Linux), and Claude Code MCP registration |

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

### Security & Windows OS Boundaries

- **Background Mode without hijacking your cursor**: Freefall targets a single declared application (`target_app`) via UI Automation patterns (`Invoke`, `Value`, `SelectionItem`) and window messages (`PostMessageW`) while capturing that window with `PrintWindow`.
- **Keep-Awake without lock-screen bypass**: Enabling `--keep-awake` (or the GUI Keep Awake toggle) calls Windows' documented `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)` strictly while a task is actively running, and clears it immediately via RAII `Drop` when idle. **Freefall never attempts Winlogon / lock-screen or UAC bypasses.**
- **MCP Safe Defaults**: `freefall mcp` defaults to `dry-run` against a running GUI client. Passing `--target-app` / `FREEFALL_TARGET_APP` or opting into `FREEFALL_MCP_ALLOW_LIVE=1` scopes standalone execution cleanly.

---

## Performance Optimizations

1. **Dexter-1-0.8B Precision & VRAM Scaling (`dexter-server`)**:
   - Auto-selects `bfloat16` on Blackwell/Ada/Ampere/ROCm (~**2.2 GB VRAM** instead of 4.43 GB FP32) or `float16` on Pascal GTX 1080 while keeping `pointer_head` in **FP32** (`pointer_fp32=True`).
   - Direct `torchvision.io.decode_jpeg` C++ JPEG decoding + zero-allocation pure-bytes SOF header parsing (`read_jpeg_hw` ~0.01 ms).
   - Cached `action_stats` device tensors per `(device, dtype)`, TF32/cuDNN tuning, automatic PyTorch SDPA vision attention on Windows CUDA & AMD ROCm (no `flash-attn` compilation required), plus optional `--compile` and `--quantize int8|fp8`.
   - Dexter Issue `#6` fix: quote-safe normalization rewriting `"Left-click"` -> `"Click"` on both client and server.
   - Persistent WebSocket connection pooling in Freefall Brain (`self._pointer`), avoiding per-step handshake/warmup overhead.
2. **Freefall Brain & Rust Client**:
   - Pure-bytes JPEG SOF dimension parser (`freefall._jpeg.jpeg_size`) eliminating PIL overhead on every incoming media frame.
   - Native compiled Rust `freefall-win.exe` & `freefall-client.exe` with `FrameGate` pixel-diff bounding-rect filtering and pure-Rust `jpeg-encoder`.

---

## Local GPU Recommendations

| GPU | VRAM | Recommended Command | Notes |
|---|---|---|---|
| **NVIDIA RTX PRO 500 Blackwell** (Laptop) | 6 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16` | Requires CUDA 12.8 (`cu128`, see [`scripts/setup-dexter-nvidia.ps1`](scripts/setup-dexter-nvidia.ps1)); uses ~2.2 GB VRAM. |
| **AMD Radeon RX 7900 XTX** | 24 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16` | ROCm uses native PyTorch SDPA fallback automatically (`supports_flash_attention()` guards `torch.version.hip`). |
| **NVIDIA GTX 1080** | 8 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype fp16` | Avoids slow BF16 emulation on Pascal (`sm_61`) while staying fast in ~2.2 GB VRAM. |

Benchmark locally with synthetic tensors or a downloaded checkpoint:
```bash
dexter-server bench --synthetic --device auto --dtype auto
```

---

## Quick Start

### 1. Set Up Freefall Brain + Rust Client on Windows
```powershell
.\scripts\setup-windows.ps1 -RunTests
```
Copy `.env.example` to `.env` (never commit `.env`!) or store API keys in **Windows Credential Manager** inside `freefall-win.exe` -> **Credentials...**.

### 2. Recommended Model Stacks (Planner + Decider + Pointer)
- **DeepSeek Planner (Vision + non-thinking fast mode)**:
  ```powershell
  $env:DEEPSEEK_API_KEY = "replace-me"
  freefall serve --provider deepseek:deepseek-chat --decider local
  ```
- **OpenCode Go Endpoint**:
  ```powershell
  $env:OPENCODE_API_KEY = "replace-me"
  freefall serve --provider opencode-go:glm-5 --decider local
  ```
- **Cheap Multimodal Safety Decider via OpenRouter**:
  ```powershell
  $env:OPENROUTER_API_KEY = "replace-me"
  freefall serve --provider deepseek:deepseek-chat --decider decisions:openrouter:qwen/qwen-2.5-vl-7b-instruct
  ```
- **Pair with local Dexter-1 Pointer Lane**:
  ```powershell
  $env:FREEFALL_POINTER = "dexter"
  $env:FREEFALL_DEXTER_URL = "ws://127.0.0.1:8770/ws"
  ```

### 3. Use with Claude Code (MCP)
```powershell
.\scripts\install-claude-mcp.ps1 -TargetApp "notepad.exe"
```
To allow MCP actions without launching the desktop client first, opt in explicitly with `-AllowLive` (`FREEFALL_MCP_ALLOW_LIVE=1`).

---

## Running Tests & Cross-Compiling

```bash
# 1. Freefall Brain tests
cd brain && uv venv && uv pip install -e ".[dev]" && .venv/bin/pytest -q

# 2. Dexter Server tests & synthetic benchmark (CPU)
cd dexter-server/server && uv venv && uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision -e . pytest pytest-asyncio
.venv/bin/pytest -q
.venv/bin/dexter-server bench --synthetic --device cpu --runs 5 --warmup 1

# 3. Rust Workspace + Live Rust<->Python WebSocket Interop + Windows .exe cross-build
cd app-win
FREEFALL_REQUIRE_BRAIN_INTEROP=1 cargo test --workspace
cargo build --release --target x86_64-pc-windows-gnu
```

## License & Notices

MIT License (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). [`dexter-server/`](dexter-server/) retains its upstream Apache-2.0 [`LICENSE`](dexter-server/LICENSE).
