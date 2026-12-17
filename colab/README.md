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

*(If omitted, the notebook automatically re-normalizes the public MIT/Apache-2.0 mix: `GroundCUA`, `Jedi`, `OS-Atlas-data`, `ShowUI`.)*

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
