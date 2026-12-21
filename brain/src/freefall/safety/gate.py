"""Safety gate: allow / confirm / deny every command before it runs.

Order of checks:
1. Hard deny rules (dangerous shell text, typing into a terminal like `sudo`).
2. Always-confirm rules (key combos that delete or quit).
3. Decider `risk` score for mutating commands, with a timeout; the offline
   heuristic answers if the decider is slow or fails.
A low risk score never overrides rules 1-2.

In dry-run nothing is injected, so `confirm` verdicts are reported as
"would ask" and the run continues. In live mode the user is asked in the
terminal and a missing answer counts as "no".
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from ..commands import Command
from ..decide import base as q
from ..decide.base import Answer, Decider
from ..decide.local import LocalDecider
from ..types import Frame

_RM_RECURSIVE = r"(?:(?<!\S)-[a-z]*r[a-z]*(?!\S)|(?<!\S)--recursive(?!\S))"
_RM_FORCE = r"(?:(?<!\S)-[a-z]*f[a-z]*(?!\S)|(?<!\S)--force(?!\S))"
_REMOVE_ITEM_RECURSE = r"(?<!\S)-(?:recurse|r)(?!\S)"
_REMOVE_ITEM_FORCE = r"(?<!\S)-force(?!\S)"

DENY_TEXT = re.compile(
    rf"(?:"
    rf"\brm(?:\.exe)?\s+(?=[^;&|\n]*{_RM_RECURSIVE})(?=[^;&|\n]*{_RM_FORCE})"
    r"|\bsudo\b|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{"
    r"|\bcurl\b[^|\n]*\|\s*(?:ba|z|da)?sh\b"
    r"|\bwget\b[^|\n]*\|\s*(?:ba|z|da)?sh\b"
    r"|\b(?:bash|sh|zsh|dash)\s+<\(\s*(?:curl|wget)\b"
    r"|\beval\s+[\"']?\$\(\s*(?:curl|wget)\b"
    r"|\b(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b[^|\n]*\|\s*(?:iex|invoke-expression)\b"
    rf"|\bremove-item\s+(?=[^;&|\n]*{_REMOVE_ITEM_RECURSE})(?=[^;&|\n]*{_REMOVE_ITEM_FORCE})"
    r"|\bformat-volume\b|\bbcdedit(?:\.exe)?\b"
    r"|\breg(?:\.exe)?\s+delete\s+[\"']?hklm\b"
    r"|\bdiskutil\s+erase|csrutil\s+disable"
    rf")",
    re.I,
)
CONFIRM_COMBOS = [
    {"cmd", "delete"},
    {"cmd", "shift", "delete"},
    {"cmd", "option", "delete"},
    {"cmd", "q"},
    {"cmd", "option", "escape"},
    {"cmd", "control", "q"},
    {"option", "f4"},  # Windows Alt+F4
    {"shift", "delete"},
    {"control", "delete"},
]
SAFE_KEYS = {"up", "down", "left", "right", "tab", "escape", "pageup", "pagedown", "home", "end", "space"}
# Navigation / clipboard / view combos that cannot send, delete or buy anything.
SAFE_COMBOS = [
    {"cmd", "l"}, {"cmd", "t"}, {"cmd", "f"}, {"cmd", "c"}, {"cmd", "a"}, {"cmd", "z"},
    {"cmd", "space"}, {"cmd", "tab"}, {"cmd", "shift", "t"}, {"cmd", "r"}, {"cmd", "["}, {"cmd", "]"},
    {"control", "l"}, {"control", "t"}, {"control", "f"}, {"control", "c"}, {"control", "a"}, {"control", "z"},
    {"control", "r"}, {"control", "["}, {"control", "]"}, {"option", "tab"},
    {"cmd", "="}, {"cmd", "-"}, {"shift", "tab"}, {"cmd", "shift", "tab"}, {"control", "tab"},
]
CHECK_VERBS = {"click", "double", "drag", "stroke", "type", "press"}
APPROVAL_MODES = {"auto", "per-task", "per-action"}
CONFIRM_DENIED_HINT = (
    "hint: pass --approval-mode auto or FREEFALL_APPROVAL_MODE=auto "
    "for headless Drive drag/hold/paste"
)


def normalize_approval_mode(value: str | None, *, default: str = "per-task") -> str:
    raw = (value or "").strip().lower().replace("_", "-")
    if raw in {"auto", "auto-approve", "all", "allow-all"}:
        return "auto"
    if raw in {"per-task", "once", "once-per-task", "task"}:
        return "per-task"
    if raw in {"per-action", "each", "strict", "every-action"}:
        return "per-action"
    return default

_RAW_PRESS = re.compile(r"^\s*(?:press|key|hotkey|keypress)\s+(.+?)\s*$", re.I)


def _raw_key_tokens(cmd: Command) -> set[str]:
    """Modifier/key tokens as the model wrote them (before alias normalization)."""
    match = _RAW_PRESS.match(cmd.as_written.strip())
    if not match:
        return set()
    combo = match.group(1).replace(" ", "")
    return {token.strip().lower() for token in combo.split("+") if token.strip()}


@dataclass
class Verdict:
    action: str  # allow | confirm | deny
    reason: str = ""
    risk: float | None = None  # normalized 0..1
    decision_ms: float | None = None
    backend: str = ""
    # The risk model was not asked because the approval mode already allows
    # everything; `finalize` re-checks if that approval is withdrawn first.
    skipped: bool = False


def normalized_score(a: Answer, levels: int) -> float | None:
    if a.score is None:
        return None
    s = float(a.score)
    if levels > 1:
        s = s / (levels - 1)
    return max(0.0, min(1.0, s))


class SafetyGate:
    def __init__(
        self,
        decider: Decider | None = None,
        *,
        threshold: float = 0.6,
        timeout_s: float = 2.5,
        mode: str = "mutating",
        levels: int = 5,
        confirm: Callable[[Command, Verdict], Awaitable[bool]] | None = None,
        live: bool = False,
        approval_mode: str = "per-action",
    ):
        self.decider = decider
        self.fallback = LocalDecider()
        self.threshold = threshold
        self.timeout_s = timeout_s
        self.mode = mode
        self.levels = levels
        self.confirm = confirm
        self.live = live
        self.approval_mode = normalize_approval_mode(approval_mode, default="per-action")
        self._task_approved: bool = False
        self._task_label: str = ""
        self.held: set[str] = set()
        self.clipboard_known_safe: bool = False

    def reset_task_approval(self, task_label: str = "") -> None:
        self._task_approved = False
        self._task_label = task_label.strip()

    def mark_clipboard_written(self, text: str) -> bool:
        """Record a session-initiated clipboard write; dangerous shell text clears trust."""
        if DENY_TEXT.search(text):
            self.clipboard_known_safe = False
            return False
        self.clipboard_known_safe = True
        return True

    @staticmethod
    def _normalized_press_keys(cmd: Command) -> set[str]:
        return {
            k.removeprefix("right") if k.startswith("right") and k != "right" else k
            for k in cmd.args["keys"]
        }

    @classmethod
    def is_clipboard_copy(cls, cmd: Command) -> bool:
        """True for a non-destructive copy combo (`press ctrl+c` / `cmd+c`)."""
        if cmd.verb != "press":
            return False
        keys = cls._normalized_press_keys(cmd)
        return {"cmd", "c"} <= keys or {"control", "c"} <= keys

    def note_command_executed(self, cmd: Command, *, ok: bool) -> bool:
        """Record a successfully executed copy so a following paste is trusted."""
        if not ok or not self.is_clipboard_copy(cmd):
            return False
        self.clipboard_known_safe = True
        return True

    def rule_check(self, cmd: Command) -> Verdict | None:
        if cmd.verb in {"type", "clipboard"} and DENY_TEXT.search(cmd.args["text"]):
            return Verdict("deny", "dangerous shell text")
        if cmd.verb in {"drag", "stroke"} or (cmd.verb == "hold" and cmd.args["key"] != "mouse"):
            return Verdict("confirm", "persistent input or drag")
        if cmd.verb == "press":
            keys = self._normalized_press_keys(cmd)
            raw = _raw_key_tokens(cmd)
            win_mod = bool(raw & {"win", "super", "windows"}) and "cmd" in keys
            if win_mod and "l" in keys:
                return Verdict("deny", "locks the Windows screen")
            if win_mod and "r" in keys:
                return Verdict("confirm", "opens the Windows Run dialog")
            if ({"cmd", "v"} <= keys or {"control", "v"} <= keys) and not self.clipboard_known_safe:
                return Verdict("confirm", "clipboard contents are unknown")
            if any(c <= keys for c in CONFIRM_COMBOS):
                return Verdict("confirm", f"irreversible key combo {'+'.join(cmd.args['keys'])}")
        return None

    def needs_risk_check(self, cmd: Command) -> bool:
        if self.mode != "off" and cmd.verb == "hold" and cmd.args.get("key") == "mouse":
            return True  # a button press, same risk as a click
        if self.mode == "off" or cmd.verb not in CHECK_VERBS:
            return False
        if cmd.verb == "press":
            keys = set(cmd.args["keys"])
            return not (keys <= SAFE_KEYS or keys in SAFE_COMBOS)
        return True

    async def risk(self, cmd: Command, frame: Frame | None, context: str) -> tuple[float | None, float, str]:
        question = q.risk(self.levels)
        text = f"Proposed action: {cmd.raw}\n{context}".strip()
        images = [frame] if frame is not None else []
        t0 = time.perf_counter()
        answers = None
        backend = ""
        if self.decider is not None:
            try:
                answers = await asyncio.wait_for(
                    self.decider.decide([question], text=text, images=images), timeout=self.timeout_s
                )
                backend = getattr(self.decider, "name", "decider")
            except Exception as exc:
                backend = f"local (decider failed: {type(exc).__name__})"
        if answers is None:
            answers = await self.fallback.decide([question], text=text)
            backend = backend or "local"
        ms = (time.perf_counter() - t0) * 1000
        return normalized_score(answers[0], self.levels), ms, backend

    async def assess(self, cmd: Command, frame: Frame | None = None, context: str = "") -> Verdict:
        """Rules + risk score, no user interaction. Safe to run concurrently for
        several streamed commands so risk latency overlaps model writing.

        The risk model is skipped when the approval mode already allows
        everything it could ask for (`approval_skips_risk`); deny rules above
        still win, and `finalize` re-checks the approval before running.
        """
        v = self.rule_check(cmd)
        if v is not None and v.action == "deny":
            return v
        if v is None and self.needs_risk_check(cmd):
            if self.approval_skips_risk():
                reason = "auto-approved" if self.approval_mode == "auto" else "approved for task"
                return Verdict("allow", reason, skipped=True)
            score, ms, backend = await self.risk(cmd, frame, context)
            if score is not None and score >= self.threshold:
                v = Verdict("confirm", f"risk {score:.2f} >= {self.threshold}", score, ms, backend)
            else:
                v = Verdict("allow", "", score, ms, backend)
        return v or Verdict("allow")

    def approval_skips_risk(self) -> bool:
        """True when a live session would allow this verdict anyway.

        `auto` allows every confirm and `per-task` allows everything once the
        user approved the task, so a risk score cannot change the outcome.
        """
        if not self.live:
            return False
        return self.approval_mode == "auto" or (
            self.approval_mode == "per-task" and self._task_approved
        )

    async def recheck_skipped(self, cmd: Command, v: Verdict) -> Verdict:
        """Re-assess a verdict whose risk call was skipped for an approval that
        has since been withdrawn, so nothing runs unassessed."""
        if v.skipped and not self.approval_skips_risk():
            return await self.assess(cmd)
        return v

    async def check(self, cmd: Command, frame: Frame | None = None, context: str = "") -> Verdict:
        return await self.finalize(cmd, await self.assess(cmd, frame, context))

    def ordered_verdict(self, cmd: Command, v: Verdict) -> Verdict:
        # Assessments run concurrently. Only here do we know what ran before this line.
        if (
            cmd.verb == "press"
            and v.action == "confirm"
            and v.reason == "clipboard contents are unknown"
            and self.clipboard_known_safe
        ):
            keys = self._normalized_press_keys(cmd)
            if {"cmd", "v"} <= keys or {"control", "v"} <= keys:
                v = Verdict("allow", "clipboard set by session")
        if v.action == "allow" and (cmd.verb == "hold" or (
            self.held and cmd.verb in CHECK_VERBS | {"move", "scroll"}
        )):
            return Verdict("confirm", "held input: " + ", ".join(sorted(self.held)) if self.held else "hold mouse")
        return v

    async def finalize(self, cmd: Command, v: Verdict) -> Verdict:
        """Ask the user for confirmation in command order."""
        v = await self.recheck_skipped(cmd, v)
        v = self.ordered_verdict(cmd, v)
        if v.action == "confirm" and self.live:
            if self.approval_mode == "auto":
                v.action = "allow"
                v.reason = (v.reason + " (auto-approved)").strip()
            elif self.approval_mode == "per-task" and self._task_approved:
                v.action = "allow"
                v.reason = (v.reason + " (approved for task)").strip()
            else:
                ok = False
                if self.confirm is not None:
                    try:
                        ok = await self.confirm(cmd, v)
                    except Exception:
                        ok = False
                if ok:
                    if self.approval_mode == "per-task":
                        self._task_approved = True
                        v.action, v.reason = "allow", (v.reason + " (task approved by user)").strip()
                    else:
                        v.action, v.reason = "allow", (v.reason + " (confirmed by user)").strip()
                else:
                    v.action, v.reason = "deny", (
                        v.reason + f" (not confirmed; {CONFIRM_DENIED_HINT})"
                    ).strip()
        if cmd.verb == "clipboard" and v.action == "deny":
            self.clipboard_known_safe = False
        if v.action != "deny":
            if cmd.verb == "clipboard":
                self.mark_clipboard_written(str(cmd.args.get("text") or ""))
            elif cmd.verb == "press":
                keys = self._normalized_press_keys(cmd)
                if (
                    {"cmd", "c"} <= keys
                    or {"control", "c"} <= keys
                    or {"cmd", "x"} <= keys
                    or {"control", "x"} <= keys
                ):
                    # Copy/cut replaces the clipboard; `note_command_executed`
                    # re-trusts a copy only after the session confirms it ran.
                    self.clipboard_known_safe = False
            elif cmd.verb == "hold":
                self.held.add(cmd.args["key"])
            elif cmd.verb == "release":
                if cmd.args["key"] == "all":
                    self.held.clear()
                else:
                    self.held.discard(cmd.args["key"])
        return v


async def terminal_confirm(cmd: Command, verdict: Verdict) -> bool:
    prompt = f"\n[confirm] {cmd.raw}  ({verdict.reason}). Run it? [y/N] "
    try:
        answer = await asyncio.wait_for(asyncio.to_thread(input, prompt), timeout=60)
    except Exception:
        return False
    return answer.strip().lower() in {"y", "yes"}
