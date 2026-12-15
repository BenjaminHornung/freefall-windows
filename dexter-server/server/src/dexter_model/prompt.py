from __future__ import annotations

import re

# Matches either a double-quoted string, a standalone single-quoted string
# (not apostrophes inside contractions like "Don't"), or unquoted
# left-click variants ("Left-click", "left-click", "Left click", "left click").
_PROMPT_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|(?<!\w)'(?:\\.|[^'\\])*'"
    r"|\b([Ll])eft(?:[-\s]+)click\b"
)


def split_baked_device(task: str) -> tuple[str | None, str]:
    baked_device = re.match(r"Device: (\S+)\. ", task)
    if baked_device is None:
        return None, task
    return baked_device.group(1), task[baked_device.end() :]


def normalize_instruction(instruction: str) -> str:
    """Canonicalize unquoted 'Left-click' variants to 'Click' (Dexter-1 issue #6)."""

    def _replace(match: re.Match[str]) -> str:
        lead = match.group(1)
        if lead is None:
            return match.group(0)
        return "Click" if lead == "L" else "click"

    return _PROMPT_TOKEN_RE.sub(_replace, instruction)


def format_task_prompt(task: str, device: str | None, width: int, height: int) -> str:
    baked_device, instruction = split_baked_device(task)
    resolved_device = baked_device if device is None else device
    prefix = f"Device: {resolved_device}. " if resolved_device else ""
    normalized = normalize_instruction(instruction)
    return f"{prefix}Screen: {width}x{height}. Task: {normalized}"
