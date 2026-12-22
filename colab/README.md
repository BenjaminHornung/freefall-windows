# Freefall Colab Training: Grounder v4 Clean + Grounder v3 + Micro-Planner v5

Train the portable Freefall models on Google Colab **L4** or **A100** (`bf16` required, `sm_80+`; T4 is refused). All notebooks run with `dataloader_num_workers=0` and Drive checkpoints so a disconnect can be resumed with **Run All**.

## 1. Grounder v4 - Clean Data & Real-Desktop Gate (Recommended for Next Run)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v4_clean.ipynb)

- **Notebook:** `colab/freefall_grounder_v4_clean.ipynb`
- **Colab Direct Link:** https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v4_clean.ipynb
- **Key v4 upgrades over v3:**
  - Filters out broken ScaleCUA sub-sources (`windows_cropping` and `windows_aug`) from both train and eval (`EXCLUDE_SCALECUA_SUBSOURCES`).
  - Rebalanced data mix (40% harvested Windows traces + 25% GroundCUA + 20% clean ScaleCUA + 15% synthetic, automatically rescaled to 100% when no harvested zip is present).
  - Short natural UI instructions alongside descriptive prompts, plus sibling hard negatives and visible German Office/Paint controls.
  - Honest eval gate judged strictly on **Real Desktop** cases (separate from synthetic scores), with SFT evaluated first and GRPO opt-in only when it beats SFT on paired cases.
  - Matches runtime `--image-min-tokens 256` in the GGUF smoke check and preserves all A100/L4 OOM fixes (`completion_only_sft_loss` with `logits_to_keep`).

## 1b. Grounder v3 - Native-Crop (Deployed Baseline)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v3_native_crop.ipynb)

- **Notebook:** `colab/freefall_grounder_v3_native_crop.ipynb`
- **Colab Direct Link:** https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v3_native_crop.ipynb
- **Runtime:** Colab **L4** or **A100** (`bf16` required; T4 is refused)
- **Base models:** `Hcompany/Holo-3.1-0.8B` (default), `eschatialabs/Deixis-0.8B`, `inclusionAI/UI-Venus-1.5-2B`, `mPLUG/GUI-Owl-1.5-2B-Instruct` (override with `FREEFALL_BASE_MODEL`)
- **Pipeline:** LoRA-SFT -> GRPO -> WiSE-FT -> independent eval gate -> GGUF export (`Q8_0` + `Q4_K_M` + `mmproj-F16`)
- **Drive output:** `MyDrive/freefall/grounder_runs_v3/<base-model>/<RUN_TAG>/` (`RUN_TAG` default `native_crop`). Exports `grounder-v3-Q8_0-<winner>.gguf`, `grounder-v3-Q4_K_M-<winner>.gguf`, `mmproj-F16.gguf`, and `eval_metrics.json`; a failed gate prefixes the GGUF names with `REJECTED-`.

### What v3 fixes over v2

- **Dynamic hybrid LoRA discovery:** `discover_hybrid_lora_targets` walks the real linear modules instead of assuming `q/k/v/o_proj`, covering all **18 linear-attention + 6 full-attention** decoder layers (`in_proj_*`/`out_proj` and MLP) plus the **last 3 vision blocks + merger**; training aborts if any decoder layer would miss an attention or MLP adapter.
- **Native-resolution crop pairs:** small targets (and a random share of larger ones) get jittered native-resolution 40% crop pairs (minimum 320 px, q88 4:2:0) whose geometry matches runtime `_zoom_crop_box` / `capture.crop` for the Stage-2 Grounder probe.
- **Small targets and German UI:** 20% synthetic mix for `<= 24 px` hard-twin targets (18-px color swatches, toggles, sliders, toolbar icons with same-family hard neighbors) plus 10% German UI with real umlauts (TrueType font glyph check).
- **Real annotated boxes only:** `agentnet-clicks` (click +-12 px pseudo-boxes) is removed; point rows and pseudo-boxes are rejected.
- **Exact KL GRPO:** full-vocabulary token KL against the merged **SFT reference** model (not the gradient-free sampled shortcut used in v2).
- **WiSE-FT with cache isolation:** alpha sweep `(1.0, 0.7, 0.5)`; merged and eval cache paths include `ADAPTERS_ID` (digests of the SFT and GRPO adapter weights) so a second run in the same runtime cannot reuse stale artifacts.
- **Independent eval gate:** a 120 positive + 50 negative tune split picks the winner; an untouched **400 positive + 150 verified-absent** gate with Wilson 95% CIs judges base, SFT, and the best GRPO candidate. Gate failures still export (training is expensive) but under the `REJECTED-` prefix.
- **Crash-proof Drive resume:** `dataloader_num_workers=0`, SFT checkpoints every 50 steps, GRPO every 25 steps, atomic `_COMPLETE.json` markers (partial checkpoint folders are ignored), and skipped finished stages on **Run All**. Change `FREEFALL_RUN_TAG` for a fresh run.

**Data mix** (`TOTAL_SAMPLES=30000`, `VAL_RATIO=0.12`, `NEGATIVE_RATIO=0.18`):

- **40%** ScaleCUA desktop (Windows only) + browser rows, only rows with real boxes
- **30%** harvested UIA traces (`harvested_traces.zip` if present), completed from `ServiceNow/GroundCUA` desktop screenshots with element lists
- **20%** synthetic small-target scenes, **10%** German UI
- Holdout dedup uses Screenshot SHA-256/dHash against ScreenSpot-v2 plus an out-of-distribution ScreenSpot-v2 desktop eval

### Feed Real Native-Resolution Windows Traces (`harvest_gui_traces.py`)

Use `scripts/harvest_gui_traces.py` with `--preserve-native --zip` to save original native-resolution screenshots and pixel boxes (without `--preserve-native` images are normalized to 960x600 and cannot provide native crops):

```powershell
# Offline from recorded sessions
python scripts/harvest_gui_traces.py `
  --offline-dir <recorded-sessions-dir> `
  --output-dir <harvested-traces-dir> `
  --eval-hashes <eval-hashes.json> `
  --preserve-native `
  --zip

# Live via Freefall Hub Bridge (requires a running freefall serve + connected app)
python scripts/harvest_gui_traces.py `
  --live `
  --num-frames 50 `
  --interval 1.0 `
  --output-dir <harvested-traces-dir> `
  --preserve-native `
  --zip
```

Outputs `train.jsonl`, `val.jsonl`, `manifest.json`, `images/`, and `harvested_traces.zip` (3-stage hard negatives, text-only secret redaction, SHA-256/dHash eval dedup).

> **Review the images before uploading.** `redact_secrets` only cleans text metadata such as labels, instructions, and OCR/UIA strings. It does not change screenshot pixels: passwords, mail, or customer data visible in `images/` stay readable in the zip.

Upload the zip to `MyDrive/freefall/harvested_traces.zip`. Options include `--val-ratio`, `--neg-ratio`, `--image-format png|jpg`, `--num-frames` (default 10), `--interval` (default 1.0), and `--seed` (default 42).

### Honest Local GGUF Evaluation (`eval_grounder_gguf.py`)

`scripts/eval_grounder_gguf.py` evaluates a live llama-server Grounder through the real `freefall.point.grounder.GroundPointer` runtime (HTTP + logprobs + PACE 2-stage zoom cascade), with deterministic manifest dedup (max one sample per screenshot) and at least 400 positives + 150 verified-absent negatives:

```powershell
python scripts/eval_grounder_gguf.py `
  --url http://127.0.0.1:8771 `
  --dataset-dir <eval-cache-dir> `
  --source auto `
  --compare-cascade `
  --out report.json
```

`--compare-cascade` runs single-shot and 2-stage cascade on the exact same manifest and reports `single`, `cascade`, and `zoom_delta`. Other useful flags: `--cascade` (default true), `--no-cascade`, `--compare-url` (baseline URL), `--n-positive` (default 400), `--n-negative` (default 150), `--limit`, `--source auto|screenspot|synthetic`, `--seed` (default 42), `--min-confidence`, and `--timeout-s` (default 30).

---

## 2. Micro-Planner v5 (Current Recommended Micro-Planner)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_microplanner_v5_sft_dpo.ipynb)

- **Notebook:** `colab/freefall_microplanner_v5_sft_dpo.ipynb`
- **Colab Direct Link:** https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_microplanner_v5_sft_dpo.ipynb
- **Runtime:** Colab **L4** or **A100** (`bf16` required; T4 is refused)
- **Base model:** `LiquidAI/LFM3-1.7B` (portable sub-2B model for CPU, iGPU, and RTX)
- **Exports:** `microplanner-v5-Q4_K_M.gguf` (~1.0 GB, primary laptop target) and `microplanner-v5-Q6_K.gguf` (~1.4 GB)
- **Drive output:** `/content/drive/MyDrive/freefall/FreefallModels/microplanner_v5/LFM3-1.7B`
- **Key v5 upgrades:** high-signal ~14k SFT mix (6,000 real 2026 OpenCUA/ScaleCUA grounded trajectories + 5,000 bilingual DE/EN Windows UIA rows + 30% hard-negative/risky `escalate_cloud` records), realistic Windows 11 Settings / Office ribbon / browser / dialog UIA coverage, 2,400 Contrastive-ID DPO pairs, and a strict 20-case exact-ID + escalation gate through `llama-server` selecting the winner by `0.45 * exact_id_acc + 0.30 * escalate_f1 + 0.15 * validity + 0.10 * (1 - hallucination_rate)`.

### Deploy Micro-Planner v5

Download `microplanner-v5-Q4_K_M.gguf` (or `Q6_K`) into `models\microplanner\` and launch `llama-server` with GBNF grammar enforcement:

```powershell
llama-server.exe `
  -m .\models\microplanner\microplanner-v5-Q4_K_M.gguf `
  --grammar-file brain\src\freefall\server\batch_grammar.gbnf `
  --device Vulkan1 `
  -ngl 99 `
  -c 2048 `
  --host 127.0.0.1 `
  --port 8082
```

Set `FREEFALL_MICROPLANNER_URL=http://127.0.0.1:8082` (or pass `--microplanner-url` to `freefall install-mcp`). The earlier v4 notebook (`colab/freefall_microplanner_sft_dpo.ipynb`) remains available for the ultra-compact `Qwen/Qwen3.5-0.8B` option.

### Earlier Notebooks (Legacy)

- `colab/freefall_all_in_one_v5_and_grounder.ipynb` - [Open in Colab](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_all_in_one_v5_and_grounder.ipynb): chained Micro-Planner v5 + Grounder v2 in one session (use the standalone Grounder v3 notebook above for the current Grounder).
- `colab/freefall_grounder_v2_resume.ipynb` - [Open in Colab](https://colab.research.google.com/github/BenjaminHornung/freefall-windows/blob/main/colab/freefall_grounder_v2_resume.ipynb): standalone crash-proof resume for Grounder v2.
- `colab/freefall_grounder_sft_grpo.ipynb`: earlier universal Grounder v1/v2 notebook.
