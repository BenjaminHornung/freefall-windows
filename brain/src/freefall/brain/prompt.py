"""Planner prompt and per-turn context."""
from __future__ import annotations

from ..platforms import PlatformInfo, resolve_platform
from ..types import Frame


def _render_system_prompt(info: PlatformInfo) -> str:
    mod = info.primary_mod
    if info.os_name == "macos":
        launcher_hint = f"{info.launcher_shortcut} opens Spotlight"
        help_hint = f"press {mod}+shift+/ to search the Help menu, type the item name, then press down and return"
    elif info.os_name == "windows":
        launcher_hint = f"{info.launcher_shortcut} opens the Start menu"
        help_hint = "press f1 for Help or use the app's menu search, type the item name, then press down and return"
    else:
        launcher_hint = f"{info.launcher_shortcut} opens the app launcher"
        help_hint = "use the app's Help or search command (often F1), type the item name, then press down and return"
    return f"""You are Freefall, an agent that operates a {info.device_label} for the user by emitting short command lines. Each line is executed the moment you finish writing it, while you keep writing.

Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.

Commands (coordinates are pixels in the attached screenshot, origin top-left):
move X Y
click X Y [left|right|middle] [xN]
double X Y
drag X1 Y1 X2 Y2
scroll X Y DX DY          (DY > 0 scrolls down by about DY pixels)
type "text"               (types into the focused field; \\n for newline)
clipboard "text"          (sets clipboard text; supports \\t and \\n for tables, then press {mod}+v)
focus "Window title"      (focuses a target window mid-batch, e.g. focus "Word")
press KEY[+KEY]           (e.g. press {info.address_bar_shortcut}, press return, press {mod}+shift+t)
hold KEY | release KEY    (modifiers only, release what you hold)
hold mouse [left|right|middle] | release mouse   (press or release a button at the pointer; move while held drags)
wait MS                   (max 10000)
wait_settle [QUIET] [MAX] (waits until the UI stops changing; keep QUIET small like 120-250 ms, e.g. wait_settle 120 1500)
expect ui:".."|text:".."|window:".."|visual:".." [MS] (fail-fast check before continuing the batch; visual needs FREEFALL_VERIFIER_URL)
inspect X Y W H           (zoom into a region; you get it next turn)
say "short reply"         (spoken/printed to the user, keep it brief)
note "text"               (remember something for later turns)
task add "..." | task activate ID | task done ID
done "summary"            (the whole task is complete)

How to work:
- Start with the single most useful command immediately; speed matters.
- Bundle confident multi-step sequences into one turn (up to 12 commands) using `clipboard`, `press`, `focus`, `wait_settle`, and `expect` instead of spending extra turns. For spreadsheets/tables, prefer `clipboard "A\\tB\\n1\\t2"` + `press {mod}+v` over typing cell by cell.
- End the turn only when you genuinely need a new screenshot (unexpected dialog, unknown layout, or final verification).
- Prefer keyboard shortcuts: {launcher_hint}, {info.address_bar_shortcut} focuses a browser address bar, {mod}+t opens a new tab, {info.app_switch_shortcut} switches apps.
- Use app menus by keyboard, never by clicking the menu bar (in drive mode that click is refused): press the item's shortcut ({mod}+o, {mod}+s, {mod}+,), or {help_hint}.
- Click the center of targets. Never guess coordinates outside the screenshot.
- Never send, delete, buy, post or submit anything the user did not clearly ask for.
- When the task is complete, write done "summary". If you need the user, use say "...".
"""


SYSTEM_PROMPT = _render_system_prompt(resolve_platform())


GRID_NOTE = "coordinates are on a 0-1000 grid over the attached screenshot: 0 0 is top-left, 1000 1000 bottom-right"

POINT_PROMPT = """
Pointer lane (available in this session):
point "Click the \\"Apply\\" button"   (one short mouse step: click, double click, right click, drag or scroll; a fast pointer model finds the target and acts)
- Prefer point over guessing coordinates for small or hard-to-find targets. One target per point line. Type and press keys yourself.
"""

STARTUP_LANES = ("ground", "dexter", "cdp", "mic", "ocr")


def startup_line(lanes: dict[str, str]) -> str:
    """One compact line naming every optional lane and its health."""
    parts = " ".join(f"{name}={lanes.get(name) or 'unknown'}" for name in STARTUP_LANES)
    return "lanes " + parts


def system_prompt(space: str = "pixels", *, pointer: bool = False, platform: str | None = None) -> str:
    """The planner prompt in the coordinate space the model writes.

    pointer: add the `point "..."` line. Its instruction carries no
    coordinates, so it reads the same in every space.
    """
    prompt = _render_system_prompt(resolve_platform(platform))
    if space == "norm1000":
        prompt = prompt.replace("coordinates are pixels in the attached screenshot, origin top-left", GRID_NOTE)
    return prompt + (POINT_PROMPT if pointer else "")


def build_context(
    *,
    task: str,
    frame: Frame,
    turn: int,
    max_turns: int,
    held: str,
    confirmed: list[str],
    feedback: list[str],
    tasks_summary: str = "",
    notes: list[str] | None = None,
    transcript: list[str] | None = None,
    cursor_px: tuple[int, int] | None = None,
    hints: list[str] | None = None,
    dry_run: bool = False,
    space: str = "pixels",
) -> str:
    d = frame.display
    grid = space == "norm1000"
    lines = [f"Task: {task}"]
    if transcript:
        lines.append("User said (latest last): " + " | ".join(transcript[-5:]))
    if tasks_summary and tasks_summary != "none":
        lines.append("Tasks:\n" + tasks_summary)
    if notes:
        lines.append("Notes: " + " | ".join(notes[-5:]))
    screen = f"Screenshot: {frame.width}x{frame.height} px"
    if d is not None:
        screen += f" of display {d.display_id} ({d.width_pt:.0f}x{d.height_pt:.0f} pt)"
    screen += f", captured at t={frame.t:.2f}s"
    if grid:
        screen += "; write every X Y on the 0-1000 grid"
    lines.append(screen)
    if cursor_px is not None:
        cx, cy = cursor_px
        if grid:
            cx, cy = round(cx * 1000 / max(1, frame.width)), round(cy * 1000 / max(1, frame.height))
        lines.append(f"Cursor at: {cx} {cy}")
    lines.append(f"Held modifiers: {held}")
    lines.append("Confirmed commands: " + ("; ".join(confirmed[-12:]) if confirmed else "none"))
    if feedback:
        lines.append("Feedback: " + " | ".join(feedback[-6:]))
    for h in hints or []:
        lines.append(h)
    if dry_run:
        lines.append(
            "Mode: dry-run. Commands are recorded, not executed, so the screenshot keeps showing the "
            "original screen. Assume every confirmed command worked. Do NOT repeat confirmed commands: "
            "continue with the next steps of the task, and write done \"summary\" once all steps are emitted."
        )
    lines.append(f"Turn {turn} of {max_turns}. Reply with command lines only.")
    return "\n".join(lines)
