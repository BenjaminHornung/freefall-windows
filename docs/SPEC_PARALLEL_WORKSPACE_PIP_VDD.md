# Parallel Workspace, Live PiP & VDD Architecture

Status: Phase 4 architecture specification for Windows parallel agent workspaces.
Related documents: [README](../README.md), [SECURITY.md](../SECURITY.md), [Skyfall Dictation Mode](SPEC_VOICE_SKYFALL_COHERE.md).

## 1. Purpose

Freefall must be able to drive more than one application workspace in parallel on a single Windows desktop without taking foreground focus away from the user. A workspace binds a target application window (or an isolated desktop/display) to a stable identifier and provides:

- observation through the existing capture lanes (DXGI Desktop Duplication, Windows Graphics Capture, `PrintWindow`);
- input through the existing safety-gated lanes (UI Automation, `PostMessageW`, or explicitly consented `SendInput`);
- a live, non-activating Picture-in-Picture (PiP) viewport so the user can watch an agent workspace without the workspace stealing keyboard focus.

Three backends are specified. **Option C, the zero-admin DWM thumbnail PiP viewport, is the default immediate mode.** Options A and B are explicit, opt-in capabilities for users who need a dedicated virtual display or full session isolation.

## 2. Backend Options

### Option A - IddCx Virtual Display Driver (VDD)

**Mechanism.** Install an IddCx (Indirect Display Driver Class eXtension) virtual display driver such as the **MikeTheTech Virtual Display Driver** or **Parsec VDD**. The driver exposes a virtual monitor to Windows that is not backed by a physical connector. The recommended virtual display resolution is `1366x768`, which matches Freefall's default `FREEFALL_MAX_EDGE=1366` capture edge and keeps the virtual output aligned with model input frames.

**Properties.**

- Works on **Windows 10/11 Home, Pro, and Enterprise** (x64). Unlike an RDP host, an IddCx virtual monitor does not require the Pro/Enterprise multi-session stack.
- Provides **full DXGI Desktop Duplication and Windows Graphics Capture (WGC)** output on the virtual monitor, so the agent captures a complete desktop surface even when no physical monitor is present.
- Requires a **one-time user-approved driver installation** (with the normal Windows UAC prompt) and a reboot/sign-out when Windows enumerates the new display. The installation is never part of normal `freefall mcp` startup and is never performed silently by Freefall.
- `scripts/setup-vdd.ps1` is a **read-only readiness check and manual installation guide**. Its default `-Status` mode inspects displays, video controllers, recognized IddCx virtual display adapters, DWM PiP readiness, and RDP child-session prerequisites without changing files, drivers, or registry values. `-HelpInstall` prints explicit manual steps for downloading, verifying, and installing the signed MikeTheTech Virtual Display Driver from its official releases page; users who already have Parsec VDD installed are detected automatically. Driver installation itself is a separate elevated action performed by the user; the script never downloads, installs, elevates, or bypasses UAC. The recommended `1366x768` virtual display resolution is configured in the VDD utility after installation.

**Targeting and behavior.**

- `freefall_workspace` can select VDD mode with `mode="vdd"` (or let `auto` choose it when a virtual display is detected) and bind the workspace to the virtual display's display ID (the same 1-based display IDs reported by `freefall_window(op="set_display")` and Freefall's display enumeration).
- `launch` starts the application and moves its window onto the virtual display rect using non-activating placement; `attach` binds an existing window that already lives on that display.
- Capture uses the virtual output through the existing DXGI output enumeration path (across adapters, including hybrid laptops) or WGC on the same output. No physical monitor is required.
- Input uses background UI Automation or `PostMessageW` for targeted applications. Drive-mode `SendInput` coordinates use `MOUSEEVENTF_VIRTUALDESK` and only run with explicit session consent.

**Isolation limit.** A virtual monitor is another monitor on the same interactive desktop and user session. It is **not** focus isolation: another window can still receive foreground activation unless Freefall launches and drives it non-activatingly. Option A is for off-screen/extra-monitor capture capacity, not security isolation.

### Option B - RDP Loopback Child-Session PiP

**Mechanism.** Host the Microsoft Remote Desktop ActiveX control (`mstscax.dll`) in a dedicated PiP window and connect it to a local loopback Remote Desktop session running in a Windows child session enabled through the documented `EnableChildSessions` configuration. This is the same general pattern used by UFO2 and UiPath's picture-in-picture automation. Freefall readiness checks are strictly read-only: they inspect `mstscax.dll`, RDP enablement, and child-session prerequisites without modifying Terminal Services registry values or policy; the user configures and connects explicitly.

**Properties.**

- The child session has its own desktop, foreground window, input queue, and keyboard/mouse focus. The agent can use a complete mouse/keyboard sequence inside the session while the user continues working in the parent session.
- **Windows Pro and Enterprise only.** Windows Home cannot host the required local RDP/child-session stack.
- **Administrator required** to enable the child-session/RDP host configuration and to provision the local loopback session. Enabling `EnableChildSessions` is an explicit, user-approved administrative step with documented backup and reversal; nothing in Freefall enables it automatically.
- Inside the child session, a Rust/Python Freefall helper can use full DXGI Desktop Duplication or WGC capture and normal input injection without touching the parent session's foreground window.
- `mstscax.dll` presents the child session inside the PiP host window. The host window is shown without foreground activation, and the embedded RDP control handles the user's explicit view interaction. Session credentials are supplied through Windows Credential Manager or the interactive Windows logon flow and are never written to workspace descriptors or logs.

**Isolation boundary.** The child session provides an OS logon-session boundary: focus, input, and desktop state are separate from the user's interactive session. It is not a privilege-escalation boundary; the same user account and machine security context still apply. Loopback connections bind only to `127.0.0.1`.

### Option C - Zero-Admin DWM Thumbnail PiP Viewport (Default Immediate Mode)

**Mechanism.** Use the Desktop Window Manager (DWM) thumbnail APIs to render a live preview of an existing target window into a small floating PiP host window:

1. `DwmRegisterThumbnail(pipHwnd, targetHwnd, &thumbId)` registers the target window as a thumbnail source.
2. `DwmUpdateThumbnailProperties(thumbId, ...)` sets the destination rectangle, source rectangle, opacity, visibility, and client-area-only mode.
3. The PiP host window is created with non-activating styles (including `WS_EX_NOACTIVATE` and `WS_EX_TOOLWINDOW`), shown with `ShowWindow(hwnd, SW_SHOWNOACTIVATE)`, and positioned with `SetWindowPos(..., SWP_NOACTIVATE)`. It never calls `SetForegroundWindow` or `SetActiveWindow` for the target application.
4. The DWM compositor updates the preview at desktop refresh rate (60 fps target on a 60 Hz compositor), without per-frame CPU copies from Freefall.

**Binding and actuation.** The PiP viewport is display-only. Agent observation and input do not depend on the thumbnail:

- `freefall_workspace(op="attach")` binds an existing window to a workspace by target executable/title or HWND, using the same matching conventions as `freefall_window`.
- Background observation uses `PrintWindow(PW_RENDERFULLCONTENT)` plus DWM window bounds (the existing per-app capture path). UI Automation (`freefall_ui`) provides structured elements and offline OCR for standard Windows controls.
- Background input uses UI Automation patterns and `PostMessageW`; direct foreground `SendInput` remains an explicit Drive-mode opt-in. `freefall_workspace(op="launch")` starts applications without activating them by default.

**Properties and limits.**

- Works immediately on **Windows 10/11 Home, Pro, and Enterprise** with **no Administrator rights, no kernel driver, and no registry changes**.
- `DwmRegisterThumbnail` is a preview mechanism, not a capture API: it does not provide pixels to the agent and does not create a virtual desktop or independent input queue.
- A minimized target window may not render a useful thumbnail; the PiP host shows an explicit unavailable state while capture/automation can still target the bound window where the application supports `PrintWindow`.
- PiP viewport size, opacity, and placement are presentation settings only; they never grant input permission or change the active safety mode.

## 3. Comparison Matrix

| Backend | Focus Isolation | Admin Required | Windows Edition | DXGI/WGC Support | Security Boundary |
|---|---|---|---|---|---|
| **Option A - IddCx VDD** (MikeTheTech VDD / Parsec VDD) | **None.** Shared interactive desktop; non-activating launch/placement and background input avoid steals, but foreground focus is shared. | **Yes, one-time** for the manual signed IddCx driver install (user-approved UAC); `scripts/setup-vdd.ps1` itself is read-only and never elevates. | **Home, Pro, Enterprise** (Windows 10/11 x64). | **Full DXGI Desktop Duplication and WGC** on the virtual monitor; capture works with no physical monitor. | **No isolation boundary.** Same user session and desktop; signed IddCx kernel driver. |
| **Option B - RDP Loopback Child Session** (`mstscax.dll` + `EnableChildSessions`) | **Full per-session isolation.** Separate desktop, foreground window, mouse/keyboard focus and input queue. | **Yes, explicit opt-in** to enable child sessions/host RDP; administrator required; never enabled silently. | **Pro and Enterprise only** (not Home). | **Full DXGI/WGC** inside the child session via an in-session Freefall helper. | **OS logon-session boundary** between parent and child sessions; same machine/user context, not a privilege boundary. Loopback `127.0.0.1` only. |
| **Option C - DWM Thumbnail PiP** (default immediate mode) | **None.** Non-activating PiP window and `SWP_NOACTIVATE` placement; agent uses background UIA/`PrintWindow`/`PostMessageW`. | **No.** No driver, service, or elevation required. | **Home, Pro, Enterprise** (Windows 10/11). | **Per-window DWM composition + `PrintWindow`**; no dedicated DXGI output or virtual monitor. DXGI applies only if the target is already on a captured physical output. | **No isolation boundary.** Same user session and desktop; PiP is a display-only composite. |

## 4. Workspace Model and Lifecycle

Freefall maintains an active workspace record owned by the session. Illustrative fields (JSON-serializable, no credentials):

| Field | Meaning |
|---|---|
| `mode` | Workspace mode: MCP callers request `auto`, `vdd`, `pip`, or `rdp-child`; status reports the selected mode using `vdd`/`pip`/`rdp-child` or normalized names such as `virtual_display`/`dwm_pip`/`rdp_child_session`. |
| `display_id` | 1-based Windows display target selected for the workspace (virtual monitor for VDD, active/primary display for PiP or RDP). |
| `workspace_rect` | Placement rectangle `[x, y, w, h]` inside the selected display bounds. PiP defaults to `640x400`. |
| `active_hwnd` | Most recently launched or attached top-level window handle. |
| `attached_hwnds` | All window handles placed into the workspace. |
| `pip_open` / `pip_hwnd` / `source_hwnd` | Live DWM thumbnail viewport state and its source window handle. |
| `state` | Derived from active mode, geometry, and targets; `status` reports the current record. |

**Mode selection (`auto`).** Native workspace status recommends `virtual_display` when a recognized virtual display is present, otherwise `rdp_child_session` when RDP and child-session prerequisites are ready, otherwise `dwm_pip` when DWM composition is available, otherwise `unavailable`. The default immediate mode on a normal desktop without VDD/RDP setup is zero-admin `dwm_pip` (Option C). Explicitly requesting an unavailable mode fails with a clear message and never installs a driver, enables RDP, writes registry values, or elevates.

**Lifecycle rules.**

1. `create` selects and validates a mode and display (defaulting to the recommended mode for `auto`), computes and stores `workspace_rect` on the selected display, and reports the chosen display. It never changes system configuration.
2. `launch` requires `exe`; it starts the application without activating it, waits briefly for its top-level window, moves it into `workspace_rect` with non-activating placement, records it in `attached_hwnds`/`active_hwnd`, and opens the PiP preview by default when a window is found.
3. `attach` binds an existing window matched by target executable/title/HWND, places it in `workspace_rect` non-activatingly, and adds it to `attached_hwnds`.
4. `pip_open` opens or retargets the DWM thumbnail viewport for the requested target or active workspace window (default `640x400`). `pip_close` closes only the preview viewport.
5. `close` closes the PiP viewport and clears the active workspace geometry, target list, and display selection. It **does not terminate target applications**; application lifetime remains with the user or normal session controls.
6. Closing or crashing the PiP host never closes the target application and never changes the session safety mode.

```mermaid
stateDiagram-v2
    [*] --> Selected: create
    Selected --> Bound: launch / attach
    Bound --> Bound: pip_open / pip_close
    Bound --> Cleared: close
    Cleared --> [*]
```

## 5. Protocol, MCP and CLI Surface

### MCP tool: `freefall_workspace`

The brain exposes one MCP tool with the signature `freefall_workspace(op="status", mode="auto", target=None, exe=None, args=None, display_id=None, width=640, height=400)` and an explicit `op` discriminator. It follows the same bridge pattern as `freefall_window` and `freefall_clipboard`: the tool validates the request, forwards `op` through the authenticated local Session bridge to the Rust client (or the local Windows workspace manager), and returns a JSON object. The client advertises the `workspace.vdd_pip` capability; unsupported modes return an actionable error instead of silently changing privilege level.

**Parameters.**

- `op`: `status` (default), `create`, `launch`, `attach`, `pip_open`, `pip_close`, or `close`.
- `mode`: `auto` (default), `vdd`, `pip`, or `rdp-child`. Native status reports the selected mode (`vdd`/`pip`/`rdp-child` or normalized names such as `virtual_display`/`dwm_pip`/`rdp_child_session`); `unavailable` means no isolated workspace mode is available.
- `target`: executable name, window title, or numeric HWND for `attach` / `pip_open`.
- `exe` and `args`: executable and argument list for `launch`.
- `display_id`: optional 1-based display selector; `width` and `height` default to `640` and `400`.

| `op` | Purpose | Representative inputs | Representative result |
|---|---|---|---|
| `status` | Report displays, virtual displays, recommended mode, PiP support, read-only RDP readiness, and active workspace state without changing anything. | none | `{ok, mode, recommended_mode, displays, virtual_displays, dwm_pip_supported, rdp_child_session, active_pip_open, display_id, attached_hwnds, ...}` |
| `create` | Select and validate a mode/display and store workspace geometry. | `mode?`, `display_id?`, `width?`, `height?` | `{op: "create", created: true, mode, display, display_id, recommended_mode, note}` |
| `launch` | Start an executable without stealing focus, place it in the workspace, and optionally open PiP. | `exe`, `args?`, `mode?`, `display_id?`, `width?`, `height?` | `{ok, mode, pid, hwnd, title, rect, workspace_rect, display_id, attached_hwnds, pip_open, ...}` |
| `attach` | Bind an existing window by target, place it non-activatingly in the workspace, and track it. | `target`, `mode?`, `display_id?`, `width?`, `height?` | `{ok, mode, hwnd, title, rect, workspace_rect, display_id, attached_hwnds}` |
| `pip_open` | Open or retarget the non-activating live PiP viewport for a target or the active workspace window. | `target?`, `width?`, `height?` | `{ok, pip_open, pip_hwnd, source_hwnd, source_size, title}` |
| `pip_close` | Close the PiP viewport only. Target applications and workspace geometry remain. | none | `{ok, pip_open: false, pip_hwnd}` |
| `close` | Close PiP and clear workspace geometry, target list, and display selection. Does not terminate target applications. | none | `{ok, closed: true, mode, workspace_rect: null, attached_hwnds: [], active_hwnd: null, pip_open: false}` |

**Mode availability.** `status` is always callable. `dwm_pip` is advertised when DWM composition is enabled (default immediate mode). `virtual_display` is selected/recommended only when a recognized virtual display is detected. `rdp_child_session` is ready only when `mstscax.dll`, RDP enablement, and child-session prerequisites are already configured and explicitly opted in. Requesting an unavailable mode fails with a clear message and never auto-installs a driver, enables RDP, writes registry values, or requests elevation.

### CLI: `freefall workspace`

The CLI provides helper subcommands over the local workspace manager:

```powershell
freefall workspace status [--json]
freefall workspace pip-open [--target notepad.exe] [--width 640] [--height 400]
freefall workspace pip-close
freefall workspace vdd [--display-id 2] [--width 1366] [--height 768]
```

- `freefall workspace status` prints display, VDD, DWM PiP, and read-only RDP readiness plus active workspace state, and supports `--json`.
- `freefall workspace pip-open` is the immediate-mode Quick Start action; it requires no Administrator rights and creates no system changes.
- `freefall workspace pip-close` closes the PiP viewport only.
- `freefall workspace vdd` is a convenience helper that maps to workspace selection with `mode="vdd"`. The full `create` / `launch` / `attach` / `close` lifecycle is available through the `freefall_workspace` MCP tool.
- `scripts/setup-vdd.ps1` is a separate read-only check and manual installation guide (`-Status`, `-HelpInstall`); it is never invoked implicitly by the CLI or MCP tool.

### Internal bridge

The brain -> Rust client Session bridge advertises the `workspace.vdd_pip` capability and sends `workspace.op` requests with `req_id`, `op`, `mode`, `target`, `exe`, `args`, `display_id`, `width`, and `height`. The Rust client replies with `workspace.result` carrying `{req_id, ok, error, data}`. If the connected client lacks the capability, the brain uses the local Windows workspace manager; if no workspace backend is available it returns an explicit unavailable error rather than failing the MCP session.

## 6. Safety Invariants

- **Mode and consent stay in charge.** Workspaces do not grant permission to click or type. Every input still passes the existing mode gate (`dry-run` default, `background` requires a declared target application, `drive` requires explicit consent), the risk confirmation policy, tagged input (`0x05C7D1FE`), human-priority pause, and the double-`Esc` kill switch.
- **No focus theft by default.** `launch`, `pip_open`, and PiP resizing use non-activating window operations. A user gesture is required before Freefall treats a workspace as foreground-drive eligible.
- **Application lifetime stays explicit.** `close` closes PiP and clears workspace state only; it never terminates launched or attached applications. Normal session controls remain responsible for app lifetime.
- **Preview is not authority.** DWM thumbnail visibility never bypasses capture permissions, target scoping, or safety checks.
- **No credentials in workspace state.** Workspace descriptors contain identifiers and UI state only; RDP/VDD setup secrets stay in Windows Credential Manager or the interactive logon flow.

## 7. Security Non-Goals

The following are explicitly **out of scope** for every workspace backend:

- **NO lock-screen bypass.** Freefall never targets Winlogon's secure desktop, lock screen, or logon UI. All automation stays on an unlocked, interactive user desktop/session.
- **NO Winlogon injection.** No DLL injection, credential-provider hooks, or secure-desktop automation.
- **NO UAC bypass.** Freefall does not automate, suppress, or circumvent User Account Control consent prompts, and does not elevate an agent silently.
- **NO silent registry mutation.** Any RDP child-session, driver, or display configuration setting (including `EnableChildSessions`) requires an explicit, elevated, user-approved step with documented reversal. Status checks and workspace creation only read state.

Additional non-goals: installing unsigned or hidden kernel drivers, automating another user's session, and persisting RDP credentials in plaintext.

## 8. Failure Handling

| Condition | Expected behavior |
|---|---|
| No VDD installed | `status` reports no `virtual_displays` and recommends `dwm_pip` (or `rdp_child_session` if already ready); PiP mode remains fully available; `mode="vdd"` requests fail with setup instructions. |
| VDD driver present but display not enumerated | Report empty `virtual_displays` and fall back to the recommended non-VDD mode; do not attempt output capture against a missing display. |
| DWM thumbnail registration fails or target is minimized | PiP reports unavailable; target binding and background capture/automation remain intact; no crash and no focus change. |
| Windows Home or child sessions disabled | `status` reports `rdp_child_session.ready: false` with the read-only prerequisites/reason; never attempt to enable `EnableChildSessions`. |
| PiP host closed by the user | Only the thumbnail viewport closes; workspace target and applications continue; no terminal state change for the task. |
| Attached application exits | Workspace geometry and other attached windows remain; subsequent `status`/`close` calls clear or rebind safely. |
| Client without `workspace.vdd_pip` capability | Brain falls back to the local Windows workspace manager; if no backend is available it returns a clear unavailable error and the MCP server stays healthy. |

## 9. Verification Boundaries

This specification defines the interface contract for the Phase 4 implementation. Documentation and protocol tests verify tool registration, op names, CLI commands, and absence of elevation in default PiP paths and the read-only `scripts/setup-vdd.ps1` checks. Live verification must cover: non-activating `launch` and `pip_open` on Windows Home/Pro/Enterprise; `DwmRegisterThumbnail` live preview on the target window; VDD `1366x768` DXGI/WGC capture when a driver is installed; and RDP child-session isolation only on an explicitly opted-in Pro/Enterprise machine.

