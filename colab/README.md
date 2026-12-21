# Freefall All-in-One Colab Pipeline (Micro-Planner v5 + Grounder v2)

Run both small, portable Freefall models sequentially in one Google Colab **L4** or **A100** session (`bf16` required; T4 is refused):

- **Notebook:** `colab/freefall_all_in_one_v5_and_grounder.ipynb`
- **Colab Direct Link:** https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_all_in_one_v5_and_grounder.ipynb
- **Stage 1 (`RUN_STAGE_1_MICROPLANNER_V5 = True`):** `LiquidAI/LFM3-1.7B` -> `microplanner-v5-Q4_K_M.gguf` (~1.0 GB) + `microplanner-v5-Q6_K.gguf` (~1.4 GB)
- **Stage Barrier:** Releases GPU VRAM + Stage 1 temp HF scratch files after verifying Drive exports.
- **Stage 2 (`RUN_STAGE_2_GROUNDER_V2 = True`):** `Hcompany/Holo-3.1-0.8B` (or `eschatialabs/Deixis-0.8B`) -> `grounder-Q8_0-a<alpha>.gguf` (~1.45 GB) + portable `grounder-Q4_K_M-a<alpha>.gguf` (~0.60 GB) + `mmproj-F16.gguf`
- **Shared `llama.cpp`:** Compiled once and reused across both stages. Set `AUTO_DISCONNECT_AT_END = True` for unattended overnight runs.

### Standalone Crash-Proof Grounder v2 Resume Notebook

When Micro-Planner v5 is already finished on Drive (or if Grounder v2 was interrupted by a Colab disconnect), run the dedicated resume notebook instead:

- **Notebook:** `colab/freefall_grounder_v2_resume.ipynb`
- **Colab Direct Link:** https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v2_resume.ipynb
- **Anti-abort fixes:** `dataloader_num_workers=0` (prevents `/dev/shm` SIGBUS crashes on Colab VMs), `TOTAL_SAMPLES=4800` (~300 SFT steps), Drive checkpoints every `50` SFT steps and every `25` GRPO steps, full automatic resume across SFT -> GRPO -> WiSE-FT -> Dual GGUF (`Q8_0` + portable `Q4_K_M`).

---

# Freefall Universal Grounder — Colab Training & Deployment

Universal, app-agnostic, multilingual (`960x600`) GUI grounder pipeline (`LoRA-SFT` -> `GRPO` -> `WiSE-FT` -> `GGUF`).

## 1. Harvest Local Traces (Optional, 20% Mix)

Run `scripts/harvest_gui_traces.py` either offline from recorded session directories or live against Freefall Bridge:

```powershell
# Offline from recorded sessions
python scripts/harvest_gui_traces.py `
  --offline-dir C:\path\to\recorded_sessions `
  --output-dir C:\temp\harvested_traces `
  --eval-hashes C:\path\to\eval_hashes.json `
  --zip

# Live via Freefall Bridge
python scripts/harvest_gui_traces.py `
  --bridge-url http://127.0.0.1:8765 `
  --num-frames 50 `
  --interval 1.0 `
  --output-dir C:\temp\harvested_traces `
  --zip
```

This generates `train.jsonl`, `val.jsonl`, `manifest.json`, `images/`, and `harvested_traces.zip` with:
- Normalized `0..1000` coordinates at `960x600` preserving all native UI languages
- 3-stage hard negatives (`50%` Same-App Tab-Swap, `30%` Erased-Box Inpainting, `20%` Modal Occlusion)
- Secret redaction and SHA-256 / perceptual dHash eval deduplication

## 2. Upload to Google Drive

Upload `harvested_traces.zip` to:
`MyDrive/freefall/harvested_traces.zip`

*(If omitted, Notebook #1 v2 automatically loads verified 2025/2026 direct-Parquet desktop/browser mixes: `cua-lite/ScaleCUA` (`desktop.grounding.point`, `desktop.grounding.bbox`, `browser.grounding.point`) + `mlfoundations-cua-dev/agentnet-clicks` with exact Holo-3.1/Deixis native prompting, aspect-preserving resize, 15% hard-negative synthesis, `HongxinLi/ScreenSpot_v2` dedup/eval, and multi-alpha WiSE-FT winner selection. Notebook #2 v2 loads 2026 desktop action trajectories from `cua-lite/OpenCUA` and `cua-lite/ScaleCUA` `desktop.use`.)*

## 3. Run in Google Colab (L4 or A100)

1. Open `colab/freefall_grounder_sft_grpo.ipynb` in Google Colab.
2. Set Runtime -> Change runtime type -> **L4** or **A100** (T4 is explicitly refused because `bf16` is required).
3. Choose `BASE_MODEL`:
   - `Hcompany/Holo-3.1-0.8B` (`Q8_0` + `mmproj-F16`, ~1.39 GB VRAM)
   - `inclusionAI/UI-Venus-1.5-2B` (`Q6_K` + `mmproj-F16`, ~3.00 GB VRAM)
   - `mPLUG/GUI-Owl-1.5-2B-Instruct` (`Q6_K` + `mmproj-F16`)
4. Run all cells. The notebook trains LoRA-SFT, runs GRPO abstention-tuning, exports WiSE-FT (`alpha=1.0` and `alpha=0.6`), evaluates on holdout, quantizes to `Q8_0`/`Q6_K`, smoke-tests with `llama-mtmd-cli`, saves artifacts to Google Drive, and calls `runtime.unassign()` automatically.

## 4. Deploy Locally

Download `grounder-Q8_0.gguf` (or `grounder-Q6_K.gguf`) and `mmproj-F16.gguf` from `MyDrive/freefall/grounder_runs/<model>/` into:

```text
C:\IFI_SourceCode\models\
```

---

# Freefall Universal Micro-Planner (Notebook #2)

Text-only, app-agnostic, multilingual action-batch planner & cloud-escalation router (`Completion-Only LoRA-SFT` -> `Execution-Verified DPO` -> `GGUF` + `GBNF`).

## When to Use Notebook #2

Use `colab/freefall_microplanner_sft_dpo.ipynb` when training or updating the local text-only micro-planner that converts `[Compressed A11y Tree + Active Window + ui_epoch + Task Goal]` into either a grounded Freefall DSL batch (`{"action": "batch", "lines": [...], "confidence": ...}`) or a cloud handoff (`{"action": "escalate_cloud", "reason": "..."}`) across **all languages** and **all desktop apps**.

- **Runtime:** Google Colab **L4** or **A100** (`bf16` required; T4 is refused).
- **Estimated L4 Credit Cost:** ~5–12 Colab compute units (~30–45 min run, ~$0.50–$1.50; calls `runtime.unassign()` automatically on completion).
- **Supported `BASE_MODEL` options:**
  - `LiquidAI/LFM3-1.7B` (recommended for Intel Arc Pro 140T Vulkan1, exports `Q6_K` ~1.67 GB)
  - `Qwen/Qwen3.5-0.8B` (ultra-compact text-only option, exports `Q8_0` ~1.00 GB)

## Deploy & Launch on Intel Arc Vulkan1 (`llama-server --grammar-file`)

Download `microplanner-Q6_K.gguf` (or `microplanner-Q8_0.gguf`) from `MyDrive/freefall/FreefallModels/microplanner/<model>/` into:

```text
C:\IFI_SourceCode\models\microplanner\
```

Launch `llama-server` on Intel Arc Pro 140T (Vulkan1) with strict GBNF grammar enforcement:

```powershell
llama-server.exe `
  -m C:\IFI_SourceCode\models\microplanner\microplanner-Q6_K.gguf `
  --grammar-file brain\src\freefall\server\batch_grammar.gbnf `
  --device Vulkan1 `
  -ngl 99 `
  -c 2048 `
  --host 127.0.0.1 `
  --port 8082
```
