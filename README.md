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

### 1. Dexter-1-0.8B Inference, Quantization & Why Cross-Step Caching Replaces KV-Cache Quantization

- **No autoregressive KV cache in Dexter-1**: [`Qwen3_5Backbone.forward()`](dexter-server/server/src/dexter_model/prefix.py) runs a single-pass prefix prefill (`past_key_values=None`, `use_cache=False`) and predicts action chunks in one shot via `StepExpert`—there is no token-by-token autoregressive KV cache to quantize.
- **Cross-step caching (`dexter_model.cache`)**: Instead, [`FrameDecodeCache`](dexter-server/server/src/dexter_model/cache.py) (reusing decoded + resized native frames across the 2-frame sliding window without pre-resize stacking), [`VisionEmbedCache`](dexter-server/server/src/dexter_model/cache.py), [`PromptTokenCache`](dexter-server/server/src/dexter_model/cache.py), cached `vision_position_block`, and direct-device `gather_slots` eliminate redundant vision, resize, and tokenizer overhead across consecutive GUI steps.
- **Model weight quantization (`--quantize` / `DEXTER_QUANTIZE`)**: [`quantize_policy()`](dexter-server/server/src/dexter_model/quantize.py) supports `int8`, `int8-dynamic`, `fp8`, `fp8-dynamic`, and packed `int4` weight-only linear layers—dispatching to native `torchao` kernels on CUDA when installed and falling back to zero-dependency PyTorch wrappers (`Int8WeightOnlyLinear`, `Int4WeightOnlyLinear`, `Float8WeightOnlyLinear`) across CUDA, AMD ROCm, and CPU. Sensitive heads (`pointer_head` in FP32, plus `task_status_head`, `step_expert`, `state_proj`, `patch_embed`, `embed_tokens`, `lm_head`) always stay unquantized to preserve click coordinate accuracy.
- **Precision, JPEG decode & Dexter `#6` parity**: Auto-selects `bfloat16` (~2.2 GB VRAM) on Blackwell/Ada/Ampere/ROCm or `float16` on Pascal GTX 1080, decodes JPEGs via C++ `torchvision.io.decode_jpeg`, parses dimensions with zero-alloc `read_jpeg_hw`, and keeps quote-safe `"Left-click"` -> `"Click"` normalization.

### 2. Freefall Brain & Rust Native Client

- **Brain (`brain/`)**: [`DexterPointer`](brain/src/freefall/point/dexter.py) caches decoded RGB frames in an LRU (guard always runs first), skips redundant `.convert("RGB")`, draws/restores only the cursor bounding patch instead of cloning the full screenshot, reuses `BytesIO` (`subsampling=2`), and reuses pooled HTTP keep-alive/HTTP2 (`httpx.Limits`) + persistent WebSocket connections. [`thumbnail()`](brain/src/freefall/capture/gate.py) uses `reducing_gap=2.0` + resize-before-luma, and [`stale()`](brain/src/freefall/server/dispatch.py) short-circuits JPEG decoding when consecutive `changed_rect` metadata does not intersect the target click box.
- **Rust Client (`app-win/`)**: Compiles with `opt-level=3`, `lto="thin"`, `codegen-units=1`, captures raw `PixelFormat::Bgra` via [`Capturer::capture_raw`](app-win/crates/freefall-core/src/traits.rs), runs `u32`-masked pixel diffs inside [`FrameGate`](app-win/crates/freefall-core/src/frame_gate.rs) *before* any encoding (skipping idle encoding completely), and encodes directly with `jpeg-encoder` native SIMD `ColorType::Bgra` + `SamplingFactor::F_2_2` + reusable buffers (zero BGRA->RGBA swap), plus optional [`downscale_4ch_max_edge`](app-win/crates/freefall-win-sys/src/capture.rs).

### Measured Speedups & Memory Savings

| Component / Benchmark | Baseline | Optimized | Improvement |
|---|---|---|---|
| Dexter `1366x768` frame prep (`FrameDecodeCache` sliding 1/2) | `59.88 ms` (uncached) | `32.49 ms` | **-45.7%** (static repeat: `4.89 ms`, **-91.8%**) |
| Dexter `tiny_policy` end-to-end step (`240x180`, cached) | `64.34 ms` | `38.21 ms` | **-40.6%** |
| Dexter linear probe weights (`bf16` -> `int8` / `fp8` / `int4`) | `2.002 MB` | `1.005 MB` / `0.518 MB` | **-49.8%** (`int8`/`fp8`), **-74.1%** (`int4`) |
| Brain `DexterPointer` (`1366x768` decode + cursor + JPEG) | `9.36 ms` | `3.96 ms` (cached) / `8.14 ms` (cold) | **-57.6%** (cached) / **-13.0%** (cold) |
| Brain `ChangeGate.thumbnail` (`1920x1080`) | `6.82 ms` | `2.99 ms` | **-56.1%** |
| Rust `bench-capture` (`1920x1080` -> `1366x768` `--max-edge 1366`) | `38.69 ms` (`33.3 KB`) | `22.09 ms` (`17.1 KB`) | **-42.9% latency** / **-48.5% JPEG bytes** |
| Rust `FrameGate` static idle tick (`1920x1080`) | `38.08 ms` (encode every tick) | `0.001 ms` | **>99.9%** idle encode skip |

---

## Local GPU Recommendations

| GPU | VRAM | Recommended Command | Notes |
|---|---|---|---|
| **NVIDIA RTX PRO 500 Blackwell** (Laptop) | 6 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16` | Requires CUDA 12.8 (`cu128`, [`scripts/setup-dexter-nvidia.ps1`](scripts/setup-dexter-nvidia.ps1)); `~2.2 GB` VRAM in BF16, `~1.5–1.6 GB` with `--quantize int8` or `--quantize fp8`, `~1.2–1.3 GB` with `--quantize int4`. |
| **AMD Radeon RX 7900 XTX** | 24 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype bf16` | ROCm uses native PyTorch SDPA fallback automatically (`supports_flash_attention()` guards `torch.version.hip`). |
| **NVIDIA GTX 1080** | 8 GB | `dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype fp16 --quantize int8` | Avoids slow BF16 emulation on Pascal (`sm_61`); `int8` halves weight bandwidth cleanly while keeping `pointer_head` FP32. |

Benchmark locally with synthetic tensors or a downloaded checkpoint:
```bash
dexter-server bench --synthetic --device auto --dtype bf16 --quantize int8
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
