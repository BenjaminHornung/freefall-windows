# Skyfall Dictation Mode - Push-to-Talk Dual-Path Voice with Cohere Transcribe 2

Status: Phase 4 architecture specification for optional local voice input.
Related documents: [README](../README.md), [SECURITY.md](../SECURITY.md), [Parallel Workspace, Live PiP & VDD](SPEC_PARALLEL_WORKSPACE_PIP_VDD.md).

## 1. Purpose

**Skyfall Dictation Mode** adds an optional Push-to-Talk (PTT) voice path to Freefall on Windows. It combines:

- **local speech-to-text** using Cohere Transcribe 2 (2B) or Cohere Transcribe 2 Nano (450M);
- a **deterministic fast-lane** that turns short, single-step utterances into direct UI Automation / Dexter / clipboard actions with a target latency of about 300 ms after PTT release;
- a **Main Brain lane** that hands complex, multi-step or ambiguous requests to the user's Host MCP LLM agent, preserving Freefall's **Zero-API MCP + Local Dexter** design.

Skyfall is opt-in. When it is disabled, the existing Freefall voice pipelines and MCP tools are unchanged. When it is enabled, no cloud speech or LLM API keys are required.

## 2. Models

| Model | Parameters | Published WER | Quantized artifact footprint | License | Languages | Decoding mode |
|---|---|---|---|---|---|---|
| `CohereLabs/cohere-transcribe-2.0` | 2B | **4.39% WER** | **~2.3 GB GGUF** | Apache 2.0 | German + English (DE+EN) | **Non-streaming, utterance-based**, `transcript_mode="clean"` |
| `CohereLabs/cohere-transcribe-2.0-nano` | 450M | **5.22% WER** | **~504-560 MB GGUF / 8-bit (~0.55 GB)** | Apache 2.0 | German + English (DE+EN) | **Non-streaming, utterance-based**, `transcript_mode="clean"` |

WER figures are the published Cohere model-card evaluation numbers, and the footprint figures are approximate quantized artifact sizes; neither is a Freefall benchmark. Both models accept a complete utterance buffer and return clean text with punctuation/casing through `transcript_mode="clean"`.

**Non-streaming consequence.** Neither model emits useful incremental partial transcripts. Skyfall therefore **must not** fire actions while the user is still speaking: the PTT controller waits for key release / end-of-utterance, sends the bounded utterance to the local STT worker, and only then routes the final transcript. The UI should expose explicit `recording`, `transcribing`, and `acting` states rather than pretending to stream.

## 3. Architecture and Dual-Path Routing

```mermaid
flowchart LR
    PTT["PTT key hold / release"] --> AUD["Local microphone buffer<br/>mono PCM utterance"]
    AUD --> STT["Local Cohere Transcribe 2 sidecar<br/>Nano or 2B, transcript_mode=clean"]
    STT --> PARSE{"Deterministic fast-lane<br/>parser match?"}
    PARSE -->|"single-step command, high confidence"| FAST["Fast lane<br/>~300 ms target after PTT release"]
    PARSE -->|"dictation only"| DICT["Insert clean text<br/>clipboard + paste / set_value"]
    PARSE -->|"complex, multi-step, ambiguous, low confidence"| BRAIN["Host MCP LLM Main Brain<br/>OpenCode / Pi / Claude Code / Codex"]
    FAST --> SAFE["Safety gate + mode consent"]
    DICT --> SAFE
    SAFE --> TOOLS["freefall_ui / freefall_act / freefall_point<br/>freefall_window / freefall_workspace / freefall_browser"]
    BRAIN --> TOOLS
    TOOLS --> DEX["Local Dexter-1-0.8B pointer server"]
```

### 3.1 PTT controller

- Activation is explicit: the user holds a configurable PTT hotkey to record and releases it to finish the utterance. There is no always-on microphone capture while Skyfall is idle.
- The controller buffers one utterance, trims leading/trailing silence, and discards the buffer if the utterance is empty or cancelled with `Esc` / `freefall_stop`.
- The PTT state machine is: `idle` -> `recording` -> `transcribing` -> `routing` -> `acting` / `dictating` -> `idle`. A new PTT press cancels any non-actionable pending transcription, but never interrupts an already executing safety-gated action.
- Because the STT model is utterance-based, all routing decisions happen after the final transcript arrives. Existing partial-transcript voice pipelines remain separate and are not used by Skyfall.

### 3.2 Local Cohere STT sidecar

- Runs on the same Windows host as Freefall, Dexter and the MCP host; it loads the selected Cohere model from the local Hugging Face cache (or a user-specified local directory).
- Decodes with `transcript_mode="clean"` and German/English models; output is a single clean transcript string plus timing metadata.
- Uses the same idle-unload naming and semantics as `dexter-server`: `--idle-unload-s <sec>` releases model weights from VRAM after the configured idle period and reloads them on the next PTT request; `0` or omitting the flag keeps the model resident.
- The Nano model is the default on 6 GB and 8 GB GPUs. The 2B model is used only on hosts with comfortable VRAM headroom (for example the 24 GB RX 7900 XTX).

### 3.3 Deterministic fast-lane parser

The fast-lane parser is local, deterministic and LLM-free. It recognizes short German and English command forms by grammar/pattern matching and emits a structured intent with an explicit confidence result. Initial target intents:

| Example utterance | Fast-lane intent | Execution path |
|---|---|---|
| `"Klick Speichern"` / `"Click Save"` | Click a visible UI element by label | `freefall_ui(find_text -> act)`; fall back to `freefall_point` (Dexter) when no matching UIA element exists |
| `"Schreibe Hallo Welt"` / `"Type Hallo Welt"` | Type or set text in the focused edit control | `freefall_ui(act, set_value)` when an edit element is identified; otherwise clipboard write + `freefall_act` paste through the safety gate |
| Simple single-step window/clipboard verbs | Focus/launch/open target or clear clipboard intent | Existing `freefall_window` / `freefall_clipboard` tools |

Rules:

- A fast-lane match requires an unambiguous verb and target (or focused edit target) and must fully match the configured grammar. Unrecognized words, multiple clauses, conjunctions, questions, or uncertainty are not fast-lane material.
- Destructive or high-risk actions (send, delete, purchase, format, shutdown, credential changes) are never auto-executed by the parser. They either route to the Main Brain lane or reach the existing safety gate confirmation path; the fast lane never grants extra risk permission.
- The parser performs no network access and no model inference; it only maps text to existing MCP tool calls.
- Safety gating is identical to manual MCP calls: `dry-run` remains non-injecting, `background` requires a target app, `drive` requires explicit consent, and the double-`Esc` kill switch remains active.

### 3.4 Main Brain lane

When the utterance is multi-step, cross-application, conditional, open-ended, or fails fast-lane matching, Skyfall delivers the clean transcript (plus the current workspace/window/frame context) to the **Host MCP LLM Main Brain** - the user's local coding/MCP agent. The host agent plans with its normal MCP loop over the 14 Freefall tools, calls `freefall_point` for Dexter pointing when needed, and remains the only high-level planner. No separate cloud planner or cloud STT key is introduced; Zero-API MCP operation is preserved.

### 3.5 Dictation fallback

When the transcript is plain prose rather than a command (or the user explicitly uses dictation mode), Skyfall inserts the clean transcript into the focused editable control. It prefers `freefall_ui(op="act", action="set_value")` for identified UIA edit controls and otherwise uses `freefall_clipboard` write + `freefall_act` paste, restoring the previous clipboard contents where possible. Clipboard contents and transcripts are treated as sensitive data.

## 4. Latency Contract

- **Fast-lane target: approximately 300 ms** measured from PTT key release to the first action dispatch for a single-step command (for example `"Klick Speichern"` or `"Schreibe ..."`), under the assumptions that the Cohere model is already resident, the target window is bound, and no confirmation prompt is required.
- The 300 ms figure is a **design target, not a measured benchmark**. It excludes utterance duration before key release, cold model load after `--idle-unload-s`, slow Dexter re-planning, and user confirmation time.
- The Main Brain lane has no fixed latency target because it depends on the host agent and the number of planning/action turns required.
- If the fast lane cannot meet its target or confidence threshold, correctness wins: the request falls back to the Main Brain lane or dictation rather than firing an uncertain action.

## 5. Single-Host Hardware Budgets

All budgets below are **planning envelopes**, not measured benchmark results. They combine the published approximate model artifact sizes, the existing verified Dexter footprints in the [README](../README.md), and reserved Windows desktop/compositor headroom. Phase 5 benchmarks may replace these targets with measured host numbers.

| Host GPU | VRAM | Dexter profile | Cohere profile | Host RAM budget (sidecars) | Peak VRAM budget (sidecars + desktop reserve) | Residency / idle unload |
|---|---|---|---|---|---|---|
| **NVIDIA RTX PRO 500 Blackwell (Laptop)** | **6 GB** | `--dtype bf16 --quantize nvfp4` or `int8`: **~1.1-1.5 GB** | **Cohere Transcribe 2 Nano** 450M: ~504-560 MB weights, **~0.9-1.2 GB peak** incl. runtime/activations | **~1.5-2.5 GB** | **~2.8-3.9 GB** (Dexter ~1.1-1.5 + Nano ~0.9-1.2 + desktop reserve ~0.8-1.2) - fits 6 GB with headroom | Use `--idle-unload-s <sec>` on the Nano sidecar (and Dexter when desired) to release VRAM between PTT bursts; reload on next press |
| **AMD Radeon RX 7900 XTX** | **24 GB** | `--dtype bf16`: **~2.2 GB** unquantized | **Cohere Transcribe 2.0 (2B)**: ~2.3 GB weights, **~3.5-4.5 GB peak** incl. runtime/activations | **~3.5-5.5 GB** | **~6.5-8.0 GB** (Dexter ~2.2 + 2B ~3.5-4.5 + desktop reserve ~0.8-1.3) - fits 24 GB comfortably | Keep both models resident concurrently; `--idle-unload-s` is optional |
| **NVIDIA GTX 1080 (Pascal, `sm_61`)** | **8 GB** | `--dtype fp16 --quantize int8`: **~1.5 GB** | **Cohere Transcribe 2 Nano** 450M: ~504-560 MB weights, **~0.9-1.2 GB peak** | **~1.5-2.5 GB** | **~3.2-3.9 GB** (Dexter ~1.5 + Nano ~0.9-1.2 + desktop reserve ~0.8-1.2) - fits 8 GB | Use `--idle-unload-s <sec>` when idle; avoid loading the 2B model on this GPU |

### 5.1 Budget notes

- **RTX PRO 500 Blackwell (6 GB laptop).** The Blackwell target uses Dexter `bf16` with native `nvfp4` (or `int8` fallback) at ~1.1-1.5 GB, leaving room for Nano alongside it. The `--idle-unload-s` policy is still recommended because freeing the Nano footprint between bursts keeps at least ~2 GB of VRAM available to Windows, browsers and the user's own applications. Do not load the 2B model on this 6 GB host.
- **AMD RX 7900 XTX (24 GB).** With 24 GB VRAM both Dexter `bf16` (~2.2 GB) and Cohere 2B achieve their best quality concurrently; the 2B model is preferred for German/English accuracy when the host has this headroom. Both sidecars must select the same ROCm GPU device and use compatible PyTorch/ROCm allocators.
- **NVIDIA GTX 1080 (8 GB).** Pascal does not provide native BF16, FP8 or NVFP4 tensor paths. Dexter uses `fp16 + int8` (avoiding slow BF16 emulation), and the Cohere Nano sidecar must use a supported FP16/INT8 runtime path; an explicitly unsupported `nvfp4` request on this GPU should return an error or documented fallback, never silently mislead. The 2B model is not a target for this 8 GB card.
- **Single-GPU serialization.** On the 6 GB and 8 GB hosts, STT transcription and Dexter pointing should be scheduled so their transient activation peaks do not overlap; the 24 GB host can keep both resident and serve them concurrently. In all cases the budgets assume one local GPU shared by the sidecars on the same machine.
- **Host RAM.** The sidecar RAM envelope covers model weights, audio buffers, Python/CUDA/ROCm runtime and transient activations; normal Windows/application memory is additional. The 6 GB and 8 GB hosts should stay near the lower end by using the Nano model and idle auto-sleep.

## 6. Deployment Boundary and Non-Goals

- **Single-machine deployment only.** Skyfall Dictation Mode runs microphone capture, Cohere STT, the fast-lane parser, Dexter, and the Host MCP agent on the same Windows host. Audio and transcripts stay on that host.
- **Explicit non-goal: NO 2-tier battery/LAN GPU routing.** Skyfall does not split STT and Dexter across machines, does not route microphone audio to a LAN/SSH/cloud GPU host, does not use a low-power battery mode paired with a remote GPU tier, and does not silently fall back to a network endpoint when local VRAM is constrained. The optional general-purpose remote Dexter tunnel described in the README is outside Skyfall Dictation Mode.
- **No streaming partial-intent action.** The Cohere models are non-streaming and utterance-based; Skyfall does not claim partial transcripts or act before the utterance ends.
- **No cloud API dependency.** No OpenAI, DeepSeek, OpenRouter or cloud STT keys are needed in Skyfall Dictation Mode.
- **No OS security bypasses.** Skyfall inherits [SECURITY.md](../SECURITY.md): no lock-screen bypass, no Winlogon injection, no UAC bypass, no silent registry mutation, and no automation of secure-desktop prompts.

## 7. Privacy and Safety

- Microphone buffers exist only for the active PTT utterance and are discarded after transcription or cancellation. No rolling audio archive is kept by default.
- Transcripts can contain sensitive text typed by the user; do not write them to logs, telemetry or benchmark artifacts by default. Existing timing logs must remain opt-in and local.
- Every fast-lane, dictation and Main Brain action passes through the same safety gate, risk confirmations and tagged-input protections as manual MCP calls. Fast-lane classification never weakens `dry-run`, `background`, `drive` consent or the kill switch.
- Model files are loaded from the official `CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` repositories under Apache 2.0; local cache integrity and license notices follow the repository's third-party notices process.

## 8. Phase 5 Verification Checklist

This specification intentionally contains no locally measured performance claims. Before publishing benchmark numbers, Phase 5 should measure on the target hosts:

1. German and English WER on a representative command/dictation set for Nano (450M) and 2B, with `transcript_mode="clean"`.
2. Warm fast-lane end-to-end latency from PTT release to first action dispatch, and cold reload latency after `--idle-unload-s` expires.
3. Peak VRAM and host RAM for Dexter + Cohere Nano on RTX PRO 500 Blackwell (6 GB), Dexter + 2B on RX 7900 XTX (24 GB), and Dexter `fp16 + int8` + Nano on GTX 1080 (8 GB).
4. Fast-lane routing accuracy (correct single-step parse vs. handoff to the Host MCP Main Brain) and safety-gate refusal behavior for high-risk utterances.

