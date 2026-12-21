---
name: freefall-computer-use
description: Operate Windows desktop applications cleanly, fast, and with minimal vision-token quota through Freefall MCP tools (Drive/Background modes, Windowless Office COM, EchoPath replay, local Micro-Planner fast-loop, CDP browser, bundled batches, self-healing UIA/OCR/Deixis clicks, diff-crops, and live steering). Use whenever driving Windows GUI apps via Freefall MCP.
---

# Freefall Computer Use (Windows MCP)

Use this workflow whenever a task controls Windows desktop apps through the `freefall_*` MCP tools. The goal is minimal LLM turns, minimal vision-token usage, and zero blind retry loops.

## 1. Preflight Mode Check (First Call)

Before acting on any app, check the current mode with `freefall_observe(mode="text")` (0 vision tokens) or `freefall_window(op="list")`:

- **`drive` mode**: Full live desktop control via `SendInput`. Required for Microsoft Office (Excel, Word, PowerPoint), modifier shortcuts (`ctrl+v`, `ctrl+t`, `ctrl+shift+l`, `f5`), drag selections, and complex canvas apps. Never open off-screen PiP in Drive mode; launch apps visibly with `freefall_window(op="launch", exe="excel.exe", background=False)`.
- **`background` mode**: Hands-free mode via UIA (`freefall_ui`) and `PostMessageW`. Great for standard UIA buttons (`invoke`), text fields (`set_value`), and CDP browser automation (`freefall_browser`). **Cannot** deliver modifier shortcuts (`ctrl+...`, `shift+...`, `alt+...`) reliably to Office or WinUI3 apps.
- **`dry-run` mode**: Simulation only; nothing reaches the desktop. Mutating Office COM ops return `dry_run_only`.
- **Headless MCP Mode**: Start with `freefall mcp --headless` or `FREEFALL_HEADLESS=1` to run with zero GUI, tray, or overlay—auto-bootstraps headless Brain + `freefall-client.exe`.

### Headless Drive UX (`freefall-client connect`)

Start the native client directly against Brain (default `ws://127.0.0.1:8765/v1/session`):

```powershell
freefall-client.exe connect --mode drive --drive-consent
```

- **Canopy Pre-Drive confirmation popup**: In Drive mode with `--drive-consent`, the Fluent Canopy dialog appears once per active run before the first live input batch and before visible `window(op="launch"|"focus")` actions. Approval resets after Pause/Interrupt; Cancel leaves the session Paused and injects nothing.
- **Live indicators**: After approval, a continuous Canopy-Orange screen border, the Listening HUD, and the pinned Freefall Drop cursor stay active across inter-batch `Listening`/`Thinking` labels and turn off on Pause, Stop, Error, Disconnect, or Interrupt.
- **CI / unattended opt-outs**: `--no-drive-prompt` skips the confirmation dialog; `--no-overlay` disables the border, HUD, and Drop cursor. Equivalent env vars: `FREEFALL_NO_DRIVE_PROMPT=1`, `FREEFALL_NO_OVERLAY=1`.
- **Other connect flags**: `--url`, `--mode dry-run|background|drive`, `--drive-consent`, `--reconnect`, `--reconnect-max-s 10`, `--target-app APP`, `--keep-awake`, `--fps 4`, `--max-edge 1366`, `--text PROMPT` (env: `FREEFALL_RECONNECT=1`).
- **Top HUD & pluggable voice**: during live runs, agent status lines appear in the Canopy-Orange top HUD and user speech echoes as Sky-Blue `Du: ...`. Use `freefall_say(text, speak=True)` (or `speak=False` for silent HUD) and `freefall_act(..., say="...")` for short high-value status updates; `freefall_act` already emits concise HUD-only auto-narration for batches, `window` launch/focus, `ui`, and `plan`, and TTS speaks only explicit `say`/`freefall_say` messages when a backend is configured (`FREEFALL_TTS`). See [docs/voice-and-tts.md](../../docs/voice-and-tts.md).
- **Live voice steering**: when connected with `--voice live` or `--voice ptt`, user utterances spoken while you work arrive in the `steering` list of `freefall_observe` / `freefall_act` responses (and are echoed in the HUD as `Du: ...`). Treat every `steering` entry as immediate, high-priority user guidance and adjust the next action before continuing.
- **Client diagnostics**: `freefall-client.exe doctor` (or `doctor --json` for machine-readable CI/health output) reports DPI awareness, virtual desktop bounds, displays, visible windows, Brain binary path, local service probes (`brain_8765`, `grounder_8771`, `verifier_8782`, `microplanner_8082`), and boolean-only credential presence.

**Fail-fast rule on wrong mode:** If the task needs `drive` mode (Office shortcuts, canvas, drag) and `mode != "drive"`, **stop immediately** after checking and ask the user in one sentence to click **Drive (Full Control)** in the Freefall app. Never burn multiple turns trying to work around `background` or `dry-run` mode.

## 2. Fast Channels Priority Ladder (Fastest & Cheapest First)

Always pick the highest reliable tier:

0. **Cross-Lane Workflows -> `freefall_run(steps=[...], return_final="text")`** (cuts 10-40 Cloud turns down to 1-3!). Chain heterogeneous steps (`window`, `ui` incl. `office`, `act`, `browser`, `point`, `say`, `observe`, `clipboard`) in ONE single round-trip with per-step `on_fail: "stop" | "retry" | "skip"`. On any failure, `freefall_run` returns `failed_step_index`, `remaining_steps`, and a compact UI/window snapshot so you never waste a follow-up `observe` turn.
1. **WinCOM Office -> `freefall_ui(op="office", params={"subop": "...", ...})`** (0 vision tokens, atomic COM + deterministic verification). Allowlisted subops:
   - Excel: `excel_inspect`, `excel_read_range`, `excel_write_range`, `excel_format_table`, `excel_list_sheets`, `excel_auto_fit`, `excel_add_formula` (formula-injection guarded), `excel_apply_theme`, `excel_set_layout` (`column_width`/`column_widths`, `wrap_text`, `auto_fit_rows`), `excel_copy_range` (`cell_range="..."`, `as_picture=True` for instant crisp bitmap copy with 0 Ribbon clicks).
   - Word: `word_inspect`, `word_read_paragraphs`, `word_insert_text`.
   - Never auto-saves, never runs VBA; writes are bounded (`MAX_CELLS=5000`, formula writes `<=500` cells / `8192` chars). Mutating ops (`excel_write_range`, `excel_format_table`, `excel_auto_fit`, `excel_add_formula`, `excel_apply_theme`, `excel_set_layout`, `word_insert_text`) are blocked in `dry-run`.
2. **EchoPath Zero-LLM Replay -> `freefall_ui(op="macro", params={"subop": "...", ...})`**. Clean verified multi-step batches auto-learn into the macro store. Use `params={"subop": "auto_replay", "goal": "...", "process_name": "..."}` to replay only a `verified` macro with **0 LLM calls** and a fail-closed live UIA selector gate. Other subops: `list`, `match`, `save`, `replay`. Lifecycle: `candidate` -> `verified` after 2 clean passes; `quarantined` after 2 consecutive failures and never auto-matched. Secrets and raw-coordinate-only batches are not recorded.
3. **Web / Browser pages -> `freefall_browser`** (CDP `tabs`, `launch`, `navigate`, `snapshot`, `click`, `fill`, `press`, `eval`, `screenshot`). O(1) compact AX snapshot with `@eN` refs, deterministic, 0 vision tokens. Navigation allowlist accepts only `http://`, `https://`, and `about:blank` (bare hostnames normalize to `https://`); dangerous schemes (`javascript:`, `file:`, `data:`, `chrome://`, `edge://`) are rejected. Cleartext CDP endpoints (`http://`, `ws://`) must be loopback. Transient navigation-reset errors retry once automatically.
4. **Local Micro-Planner Fast-Loop -> `freefall_ui(op="plan", query="<goal>", params={"execute": true})` or `params={"loop": true, "max_steps": 5, "done_visual": "..."}`** (when `FREEFALL_MICROPLANNER_URL` is configured). **Use this for 2-to-6-step local UI sub-flows** (menus, Settings pages, dialogs, ribbon navigation, form steps) instead of burning 10-15 sequential cloud turns: send one call with `freefall_ui(op="plan", query="<sub-goal>", params={"loop": true, "max_steps": 6})`. Resolution runs Tier 0 EchoPath replay (**0 LLM calls**), then Tier 1 Local Fast-Router (**<5 ms**), then Tier 2 LFM3-1.7B Micro-Planner v4 (**~250 ms/step**) with Smart-UIA pattern dispatch and Smart Inline-Verify, and fails closed with `escalate_cloud` back to the cloud planner when local confidence or verification is insufficient. In loop mode, Freefall first checks EchoPath `auto_replay` (**0 LLM calls**) before invoking the local LFM3-1.7B Micro-Planner v4 on Intel Arc (`Vulkan1`, GBNF-constrained) against a compacted A11y tree (`compact_a11y_for_planner`) and `ui_epoch`; grounded batches still flow through `act` with all safety, epoch, Holo v2 grounding, and d1-2B verification guards intact. Loop options: `max_steps` 1-10 (default 5), `stagnation_limit` (default 2), `min_confidence`, `verify_inline` (default true in loop), `use_echopath` (default true), `fresh`/`fresh_tree`, `max_elements`. Runs multi-step UI sub-tasks locally with `LocalLstcState` step memory, per-step latency telemetry, and CANDID stagnation blocking until `done_visual` passes, `max_steps` completes, or a fail-closed `escalate_cloud` returns control to the cloud planner.
5. **Bundled GUI Batches -> `freefall_act`** with:
   - **Adaptive mid-batch UI wait**: when a UIA lookup misses right after a recent mutating step, Freefall waits up to `MIDBATCH_UI_WAIT_S` (0.65 s, 80 ms polls) for just-opened dropdowns/menus/dialogs; ambiguity and cold first steps stay fast-path.
   - **UIA Ribbon-role disambiguation + safety guard**: duplicate UIA matches are ranked by exact title, role priority (TabItem/MenuItem/SplitButton first), and vertical region; destructive titles (`Close`, `Delete`, `Exit`, `Minimize`, `Maximize`, `Remove`, German equivalents) are **never** auto-disambiguated and return `ambiguous`.
   - **Per-word Windows OCR centers**: `click text:"..."` resolves the exact union-box center of matching OCR words (e.g. `"Filter"` inside `"Apply Filter"`), with punctuation-normalized token matching.
   - **Idempotent Ribbon tabs**: clicking an already-selected UIA tab/control that produces no pixel change verifies as `already_selected` instead of failing.
   - **Substantial `changed_rect` verification**: a changed frame region of at least `2500 px²` (dropdown/ribbon/menu) counts as real off-target UI transition; tiny cursor blinks do not.
   - **Known-clipboard `ctrl+v`**: `clipboard "..."` inside a batch or `freefall_clipboard(op="write", text=...)` marks clipboard contents known-safe so `press ctrl+v` skips the unknown-clipboard confirmation; dangerous shell text clears trust and unknown clipboard still confirms.
   - **Local `d1-2B` visual assertions with adaptive 2x ROI zoom**: `expect visual:"Claim A && Claim B" 4000` and `verify_inline=True` run locally when `FREEFALL_VERIFIER_URL` is configured (0 cloud vision tokens). When a small visual detail (such as filter arrows or checkboxes) lands in the uncertain band (`0.38 <= prob < threshold`), `d1-2B` automatically re-checks a high-resolution 2x ROI crop (`build_roi_zoom_crop`) before failing.

Then for lower-tier GUI work:

6. **Bulk GUI data / tables -> `clipboard` + `press ctrl+v`** inside one `freefall_act` batch (escaped `\t`/`\n` and multiline strings work, or call `freefall_clipboard(op="write", text=...)` first). Never type spreadsheets cell-by-cell.
7. **Keyboard navigation & shortcuts -> `press`** inside a bundled `freefall_act` (`f5` / `ctrl+g` in Excel to select ranges like `A1:D11`, `ctrl+t` for Excel Tables, `ctrl+shift+l` for Autofilter, `ctrl+b` for bold, `alt+f4` to close). `press delete` sends Windows `Entf` (`VK_DELETE`); `press backspace` sends Backspace. Prefer keyboard over fragile mouse drags.
8. **Named buttons, tabs, menu items -> `click ui:"Name"` or `click text:"Label"`** inside `freefall_act` (or `freefall_ui(op="act")` for known UIA IDs). Semantic clicks self-heal locally through **UIA -> Windows OCR (~25 ms) -> local ground lane (~150 ms, 0 cloud tokens)** with **GroundCascade (PACE + UI-Zoomer)** automatic 50% crop confirmation and refusal on uncertain targets. The ground lane defaults to Deixis-0.8B / Holo v2 (`FREEFALL_GROUND_URL`); `--ground-model gui-owl-1.5-2b` opts into the slower, more accurate GUI-Owl-1.5-2B.
9. **Unlabelled icons / ribbon swatches / canvas targets -> `point "Click the ..."`** (local ground lane + GroundCascade 50% crop confirmation). Use short, visual descriptions. Do not guess raw pixel coordinates when a semantic or `point` target is clearer.
10. **Raw pixel clicks (`click X Y`) & `stroke x1 y1 x2 y2 [x3 y3 ...]` -> last resort.** Use `stroke` to draw smooth multi-point freehand curves/polylines in one single command. `observe`, `return_frame`, `ui(tree)`, and `act` share one **1:1 unified coordinate space** (`full_width x full_height`): with `detail="normal"` they use identical frame pixels, so coordinates read from one work unchanged in another (default `detail="brief"` is 1:1 at `960x600`). If an image ever reports `crop_rect` or `coord_note`, follow that note or use `click ui:"..."` / `point "..."` instead of manual scaling.
11. **Checkboxes, tabs & expandable controls -> read UIA `value` first (`0` vision tokens).** Use `freefall_ui(op="tree", query="keyword")` to return only matching controls instead of dumping the whole ribbon. `freefall_ui(op="tree")` reports `"checked"`, `"unchecked"`, `"indeterminate"`, `"selected"`, `"expanded"`, and `"collapsed"` directly in each element's `value` field, and automatically follows active owned modal dialogs even when `target_app` is pinned. Modal dialog buttons (like `"Weitere Farben..."` or `"Formatieren..."`) invoke safely without blocking follow-up UIA queries.

## 3. Multi-Step Batching & Vision-Quota Discipline

- **Delegate 2-to-6-step local UI sub-flows to `op="plan"`:** For menus, Settings pages, dialogs, ribbon navigation, and form steps, prefer one call to `freefall_ui(op="plan", query="<sub-goal>", params={"loop": true, "max_steps": 6})` over 10-15 sequential cloud turns. The loop tries Tier 0 EchoPath replay (0 LLM calls) -> Tier 1 Local Fast-Router (<5 ms) -> Tier 2 LFM3-1.7B Micro-Planner v4 (~250 ms/step) with Smart-UIA pattern dispatch and Smart Inline-Verify, then fails closed (`escalate_cloud`) when local execution cannot verify the result.
- **Bundle 4 to 12 confident steps** into a single `freefall_act` call:
  ```text
  focus "Excel"
  expect window:"Excel" 4000
  press ctrl+home
  clipboard "Test 1\tTest 2\n10\t20"
  press ctrl+v
  wait_settle 120 1500
  press ctrl+t
  wait_settle 120 1500
  press enter
  ```
- **Keep `wait_settle` quiet_ms small (`100` to `250` ms)**, e.g. `wait_settle 120 1500`. High `quiet_ms` (like `1500-3000`) adds pure idle waiting after every step.
- **Ribbon / menu / theme sequences in one batch:** Do not alternate `freefall_ui(op="tree")` and single clicks for known ribbon/menu steps. Chain semantic clicks with short settles inside one `freefall_act` (for example `click ui:"TabName"`, `wait_settle 120 1200`, `click ui:"MenuName"`, `wait_settle 120 1200`, `click ui:"ItemName"`), and use `freefall_ui(op="tree", query="...")` only when the exact control label is unknown.
- **Visual assertions:** `expect visual:"Claim A && Claim B" 4000` checks one or more visual claims together in a single local d1-2B forward pass (~300 ms, 0 cloud vision tokens) when `FREEFALL_VERIFIER_URL` is configured; without a verifier it fails fast with a configuration error. Prefer this over extra screenshot turns for both intermediate milestones and final checks whenever the verifier is configured; keep image observes for initial layout/planning or when a visual assertion fails.
- **Skip separate `freefall_observe` turns after `freefall_act`:**
  - Use `verify_inline=True` on `freefall_act` to run local Dim-the-Chrome + 3-token `d1-2B` transition verification (`PASS`/`VETO`/`ABSTAIN`) alongside UIA/window diff checks (**0 cloud vision tokens**).
  - Use `return_frame="diff"` on `freefall_act` when you need visual confirmation of a localized change like a dropdown or dialog (**~80% fewer vision tokens**, 0 tokens if unchanged). Remember: when `diff_crop=True`, click coordinates still use `full_width x full_height` (add `crop_rect[0]`, `crop_rect[1]` to crop-local pixels, or use `click ui:"..."` / `point "..."`).
  - Use `freefall_observe()` (default `mode="auto"`, `detail="brief"`, text-first) for state checks. To inspect one specific dialog or region cheaply, pass `crop=[x, y, w, h]` (works in both `mode="image"` and `mode="diff"`). Request full-screen `mode="image"` only when you truly need a full overview.
- **App launching & target pinning:** Short executable names work directly (`freefall_window(op="launch", exe="excel.exe", background=False)` or `"winword.exe"`). In Drive mode, a visible launch automatically normalizes the window onto the work area and pins `target_app` for UIA while keeping full-display DXGI capture so popups, ribbon galleries, and modal dialogs stay visible. Before long batches on an already-open app, focus it (`freefall_window(op="focus", target="...")`) and close recovery panes or extra workbooks first so input never lands in a twin window.

## 4. Anti-Loop, Steering & Safety Rules

- **Hard safety invariants:** `DENY_TEXT` blocks dangerous shell payloads (`rm -rf`, `sudo`, `mkfs`, `curl | sh`, etc.) in typed and clipboard text; Excel formula injection guard blocks `WEBSERVICE`/`HYPERLINK`/`CALL`/DDE pipes/external links/URLs; browser navigation uses the `http`/`https`/`about:blank` allowlist; Office COM never saves or runs VBA. See [docs/architecture-split-gpu.md](../../docs/architecture-split-gpu.md) for the full invariant table.
- **Temporal epoch safety (`base_epoch` & `ui_epoch`) & CANDID anti-loop:** `freefall_observe` returns a monotonic `ui_epoch`. Pass `base_epoch=<epoch>` (and optional `expected_window`) into `freefall_act` before destructive or multi-step batches so Freefall aborts cleanly if an unexpected popup or focus hijack shifts UI state. When `verify_inline=True` returns `candid_blocked`, do not repeat the blocked action—follow its `alternative_hint` or switch channels.
- **KillSwitch:** Press **Esc twice within 1 second** to stop everything; a single Escape aborts pre-drive grace and interrupts the active batch.
- **Honor live voice steering (mid-run):** If any tool response includes a non-empty `steering` list (user speech captured live while you worked), treat those entries as immediate high-priority user instructions: apply them to the very next step, abandon contradictory in-flight plans, and confirm what you are doing with `freefall_say` or `freefall_act(..., say=...)` when useful. Never ignore `steering` or ask the user to repeat what is already listed.
- **HUD narration discipline:** Keep spoken/HUD lines short and purposeful: use `freefall_say("Kurzer Status")` or `freefall_act(..., say="Naechster Schritt")` for milestones and confirmations, and `speak=False` when you only want silent HUD feedback. Do not narrate every click; automatic HUD-only narration already covers `act`, `ui`, `plan`, and `window` launch/focus.
- **Respect `Paused` / `interrupted`:** If Freefall reports `label: "Paused"` or `ValueError: interrupted`, stop immediately and wait for the user to resume.
- **No unintended destructive actions:** Confirm with the user before overwriting existing files, sending messages/emails, deleting data, or closing unsaved user documents you did not create.
