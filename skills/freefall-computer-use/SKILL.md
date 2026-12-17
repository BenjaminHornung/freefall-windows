---
name: freefall-computer-use
description: Operate Windows desktop applications cleanly, fast, and with minimal vision-token quota through Freefall MCP tools (Drive/Background modes, bundled batches, self-healing UIA/OCR/Deixis clicks, diff-crops, and live steering). Use whenever driving Windows GUI apps via Freefall MCP.
---

# Freefall Computer Use (Windows MCP)

Use this workflow whenever a task controls Windows desktop apps through the `freefall_*` MCP tools. The goal is minimal LLM turns, minimal vision-token usage, and zero blind retry loops.

## 1. Preflight Mode Check (First Call)

Before acting on any app, check the current mode with `freefall_observe(mode="text")` (0 vision tokens) or `freefall_window(op="list")`:

- **`drive` mode**: Full live desktop control via `SendInput`. Required for Microsoft Office (Excel, Word, PowerPoint), modifier shortcuts (`ctrl+v`, `ctrl+t`, `ctrl+shift+l`, `f5`), drag selections, and complex canvas apps. Never open off-screen PiP in Drive mode; launch apps visibly with `freefall_window(op="launch", exe="excel.exe", background=False)`.
- **`background` mode**: Hands-free mode via UIA (`freefall_ui`) and `PostMessageW`. Great for standard UIA buttons (`invoke`), text fields (`set_value`), and CDP browser automation (`freefall_browser`). **Cannot** deliver modifier shortcuts (`ctrl+...`, `shift+...`, `alt+...`) reliably to Office or WinUI3 apps.
- **`dry-run` mode**: Simulation only; nothing reaches the desktop.
- **Headless MCP Mode**: Start with `freefall mcp --headless` or `FREEFALL_HEADLESS=1` to run with zero GUI, tray, or overlay—auto-bootstraps headless Brain + `freefall-client.exe`.

**Fail-fast rule on wrong mode:** If the task needs `drive` mode (Office shortcuts, canvas, drag) and `mode != "drive"`, **stop immediately** after checking and ask the user in one sentence to click **Drive (Full Control)** in the Freefall app. Never burn multiple turns trying to work around `background` or `dry-run` mode.

## 2. Tool Priority Ladder & Fast Channels (Fastest & Cheapest First)

Always pick the highest reliable tier:

1. **Web / Browser pages -> `freefall_browser`** (CDP `snapshot`, `click`, `fill`, `press`, `navigate`). Deterministic, 0 vision tokens.
2. **Fast Channel — WinCOM Office -> `freefall_ui(op="office", params={...})`** (`subop`: `excel_inspect`, `excel_read_range`, `excel_write_range`, `excel_format_table`, `word_inspect`). Atomic WinCOM operations + deterministic Level-3 verification, 0 vision tokens, never auto-saves or runs VBA.
3. **Fast Channel — EchoPath Replay -> `freefall_ui(op="macro", params={...})`** (`subop`: `match` -> `replay`). Replays compiled UIA macros with 0 LLM calls and automatic quarantine on drift; clean multi-step semantic batches auto-promote from `candidate` to `verified` after 2 passes.
4. **Fast Channel — Local Micro-Planner & Fast-Loop -> `freefall_ui(op="plan", query="<goal>", params={"execute": True})` or `freefall_ui(op="plan", query="<multi-step goal>", params={"loop": True, "max_steps": 5, "done_visual": "..."})`** (when `FREEFALL_MICROPLANNER_URL` is configured). Runs the local LFM3-1.7B Micro-Planner v4 on Intel Arc with 0 cloud tokens against the compressed A11y tree and `ui_epoch`, forwarding grounded batches through `act` (keeping all safety, epoch, Holo v2 grounding, and d1-2B verification guards intact). With `params={"loop": True, "max_steps": 5, "done_visual": "..."}`, multi-step UI sub-tasks run completely locally on Intel Arc + RTX (~1-2 s/step, 0 Cloud LLM roundtrips) with `LocalLstcState` step memory and CANDID stagnation protection until `done_visual` passes or a fail-closed `escalate_cloud` hands control back.
5. **Bulk GUI data / tables -> `clipboard` + `press ctrl+v`** inside one `freefall_act` batch (both escaped `\\t`/`\\n` and multiline `clipboard "..."` strings work, or call `freefall_clipboard(op="write", text=...)` before pasting). Never type spreadsheets cell-by-cell.
6. **Keyboard navigation & shortcuts -> `press`** inside a bundled `freefall_act` (`f5` / `ctrl+g` in Excel to select ranges like `A1:D11`, `ctrl+t` for Excel Tables, `ctrl+shift+l` for Autofilter, `ctrl+b` for bold, `alt+f4` to close). Prefer keyboard over fragile mouse drags.
7. **Named buttons, tabs, menu items -> `click ui:"Name"` or `click text:"Label"`** inside `freefall_act` (or `freefall_ui(op="act")` for known UIA IDs). Semantic clicks self-heal locally through **UIA -> Windows OCR (~25 ms) -> local ground lane (~150 ms, 0 cloud tokens)** with **GroundCascade (PACE + UI-Zoomer)** automatic 50% crop confirmation and refusal on uncertain targets. The ground lane defaults to Deixis-0.8B; `--ground-model gui-owl-1.5-2b` opts into the slower, more accurate GUI-Owl-1.5-2B.
8. **Unlabelled icons / ribbon swatches / canvas targets -> `point "Click the ..."`** (local ground lane + GroundCascade 50% crop confirmation). Use short, visual descriptions. Do not guess raw pixel coordinates when a semantic or `point` target is clearer.
9. **Raw pixel clicks (`click X Y`) -> last resort.** Screenshots, UIA boxes, OCR boxes, Set-of-Mark, and clicks share the **exact same `full_width x full_height` coordinate space** (1:1 at `960x600` in default `detail="brief"`). If an image ever reports `crop_rect` or `coord_note`, follow that note or use `click ui:"..."` / `point "..."` instead of manual scaling.
10. **Checkboxes, tabs & expandable controls -> read UIA `value` first (`0` vision tokens).** Use `freefall_ui(op="tree", query="keyword")` to return only matching controls instead of dumping the whole ribbon. `freefall_ui(op="tree")` reports `"checked"`, `"unchecked"`, `"indeterminate"`, `"selected"`, `"expanded"`, and `"collapsed"` directly in each element's `value` field, and automatically follows active owned modal dialogs even when `target_app` is pinned. Modal dialog buttons (like `"Weitere Farben..."` or `"Formatieren..."`) invoke safely without blocking follow-up UIA queries.

## 3. Multi-Step Batching & Vision-Quota Discipline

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

- **Temporal epoch safety (`base_epoch` & `ui_epoch`) & CANDID anti-loop:** `freefall_observe` returns a monotonic `ui_epoch`. Pass `base_epoch=<epoch>` (and optional `expected_window`) into `freefall_act` before destructive or multi-step batches so Freefall aborts cleanly if an unexpected popup or focus hijack shifts UI state. When `verify_inline=True` returns `candid_blocked`, do not repeat the blocked action—follow its `alternative_hint` or switch channels.
- **Honor live voice steering:** If any tool response includes a non-empty `steering` list, treat those entries as immediate high-priority user instructions spoken live while you worked.
- **Respect `Paused` / `interrupted`:** If Freefall reports `label: "Paused"` or `ValueError: interrupted`, stop immediately and wait for the user to resume.
- **No unintended destructive actions:** Confirm with the user before overwriting existing files, sending messages/emails, deleting data, or closing unsaved user documents you did not create.
