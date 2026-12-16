# Performance smoke harness

`scripts/perf_smoke.py` measures the local hot-path costs that do not need a
GPU, model weights, a running app, or a running dexter/brain stack. HTTP and
CDP use in-process doubles; image, serialization, and frame-ring checks use the
repo-owned tests/fixtures/ground screenshots and a small synthetic session.

## Run

From the repository root, use the dexter-server virtualenv because the harness
imports both `dexter_server` and `freefall` source trees:

```powershell
dexter-server/server/.venv/Scripts/python.exe scripts/perf_smoke.py
dexter-server/server/.venv/Scripts/python.exe scripts/perf_smoke.py --json
dexter-server/server/.venv/Scripts/python.exe scripts/perf_smoke.py --json --check-baseline
dexter-server/server/.venv/Scripts/python.exe scripts/perf_smoke.py --update-baseline
```

Linux/macOS use `dexter-server/server/.venv/bin/python`. The table prints
`name value unit (baseline)` where the baseline is read from
`scripts/perf_baseline.json`; `--json` prints the same rows as JSON.
`--baseline PATH` compares against or updates a different baseline file.
The table and `--json` exit 0 by default; add `--check-baseline` to enforce the
regression rule.

### CI regression gate

The `perf-smoke` job in `.github/workflows/ci.yml` runs
`scripts/perf_smoke.py --json --check-baseline` on `ubuntu-latest` with CPU
dependencies only, independent of the brain and GPU dexter suites. It fails
with exit code 1 and prints lines to stderr naming the metric, measured value,
baseline and tolerance when:

- a timing row (`ms`) is more than 100% slower than its baseline
  (`value > baseline * 2`); the wide relative tolerance absorbs CPU
  microbenchmark noise on shared runners while still catching real stalls;
- a size row (`observe_payload_bytes`, `bytes`) is more than 25% larger than
  its baseline (`value > baseline * 1.25`);
- a count row (`cdp_json_list_requests`, `safety_gate_decider_calls`) exceeds
  its baseline with zero tolerance (exact baseline for zero-valued rows);
- a metric has no baseline entry.

### Updating the baseline deliberately

1. Make and verify the intended improvement on the current tree.
2. Run `scripts/perf_smoke.py --update-baseline` (or update
   `scripts/perf_baseline.json` deliberately) on a quiet representative machine
   and copy the new baseline column into this document.
3. Review and commit `scripts/perf_baseline.json` together with the change.
   Never lower a baseline just to make the CI gate pass.

Regression test (CPU-only): from `dexter-server/server`, run
`pytest -q tests/test_perf_smoke_harness.py`.

The checked-in screenshots under `dexter-server/server/tests/fixtures/ground/`
are synthetic Pillow drawings (paint, dialog with two buttons, settings form)
with a JSON target manifest each. Expected points in the manifests are
approximate control centers; a point inside the target's bbox counts as a hit.
Regenerate them with `python scripts/generate_ground_fixtures.py`.

## Metrics

Baseline values were regenerated on this Windows machine on 2026-12-16 from
main @ 57c33e7 with the merged perf work. They are host-dependent snapshots,
not fixed budgets.

| Metric | Unit | Baseline | Meaning |
| --- | ---: | ---: | --- |
| `ground_http_roundtrip_ms` | ms | 0.322 | Median POST `/v1/chat/completions` round trip to an in-process loopback stub child on the reused `http_json` socket, with a 1280x800 frame payload. |
| `prepare_image_passthrough_ms` | ms | 0.013 | Median `prepare_image` cost for an already-capped 1280x800 JPEG; the header-only passthrough must return the same bytes without decoding. |
| `click_region_mad_ms` | ms | 6.954 | Median `local_click_region_mad` cost on two 1280x800 JPEG frames (paint before, dialog after) in the 48 px click box. |
| `cdp_json_list_requests` | requests | 1 | `/json/list` GET count across 8 `CdpBrowser.eval` RPCs against a fake CDP HTTP/WebSocket endpoint; the warm tab cache should list once. |
| `safety_gate_decider_calls` | calls | 0 | Risk-decider calls made by `SafetyGate` in live `auto` approval mode across 4 allowed click commands. |
| `observe_payload_bytes` | bytes | 18009 | `json.dumps(...).encode()` size of a text `observe` payload (`include_ui_tree`, `include_ocr`) for a seeded 86-element, 60-OCR-line, 6-window, 21-task session. |
| `frame_ring_wake_p50_ms` | ms | 0.145 | Median latency from a capture-thread `FrameRing.push` to `wait_for` returning. |
| `frame_ring_wake_p95_ms` | ms | 0.337 | 95th-percentile latency for the same 32-sample wake measurement. |

## Where the time goes (click path stages)

1. **Frame acquisition and ring wake.** The capture thread pushes a frame into
   `FrameRing`; `FrameRing.wait_for` is woken by `call_soon_threadsafe` on the
   registered event instead of polling on a 15 ms timer. The two
   `frame_ring_wake_*` rows cover this handoff.
2. **Pre-click ground request.** Before a ground click the router gathers the
   newest frame and the UI snapshot concurrently. Brain encodes the JPEG and
   POSTs it to the dexter ground lane; dexter reuses one HTTP socket per
   `(host, port)` in `http_json`, and `prepare_image` reads only the JPEG header
   to pass through a frame the capturer already capped at 1280 px. The
   `ground_http_roundtrip_ms` and `prepare_image_passthrough_ms` rows cover
   these stages.
3. **Ground inference.** The actual model prefill/decode runs on the GPU or
   CPU in dexter/llama-server and is not part of this CPU-only harness; measure
   it with `dexter-server ground-bench` and the fixture manifests. Ground HTTP
   transport and image preparation are the local costs around it.
4. **Dispatch and local click verification.** The safety gate checks rules
   first; in live `auto` mode (or after per-task approval) it skips the risk
   decider call entirely. After dispatch, verification decodes the before/after
   JPEGs on a worker thread and computes the luma MAD in the clamped click box;
   JPEG decode dominates `click_region_mad_ms`.
5. **Next observe turn.** `observe` serializes UI summaries/trees, OCR lines,
   diffs, windows and a windowed task list; payload size drives downstream model
   tokens (`observe_payload_bytes`). Browser work reuses the warm CDP tab
   cache instead of fetching `/json/list` on every RPC
   (`cdp_json_list_requests`).

## Optional grounding model shootout

Measured 2026-12-16 on RTX PRO 500 under the 4 GB VRAM cap, sequential
`llama-server` runs on the same 8 positive + 2 absent targets at 960x600:

| Model (Q4_K_M) | Hits | Mean error | New-frame p50 | Same-frame p50 | Peak VRAM delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deixis-0.8B (default) | 6/8 | 41.7 px | 476.9 ms | 453.1 ms | +1089 MB |
| GUI-Owl-1.5-2B-Instruct (opt-in) | 8/8 | 5.5 px | 1025.7 ms | 226.4 ms | +2583 MB |

Both models refused neither absent-target probe in this run (`0/2`); a clean
coordinate parse sets `confidence=1.0`, so `min_confidence` cannot replace
real refusals. Deixis remains the `auto` default; enable GUI-Owl with
`--ground-model gui-owl-1.5-2b` (or `gui-owl`) when accuracy matters more
than VRAM headroom and first-frame latency.
