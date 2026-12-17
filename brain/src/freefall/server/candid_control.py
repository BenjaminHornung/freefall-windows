"""CANDID loop-pruning (arXiv:2611.24977) and LocalLSTC control state (arXiv:2608.25777).

Provides three deterministic control primitives for desktop agent execution:
1. `ActionStateTracker`: fingerprints `(window_title_norm, a11y_hash, frame_hash, action_signature)`
   and hard-blocks stagnating actions after `stagnation_limit` consecutive no-op steps,
   clearing blocks as soon as the UI state hash changes.
2. `UnanimousDoneGate`: enforces deterministic evidence checks before approving `DONE`.
3. `LocalLstcState`: compact, bounded persistent JSON control state with a deterministic
   `to_prompt_block()` tail serializer so the static prompt prefix remains cache-stable.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_WS_RE = re.compile(r"\s+")


def normalize_window_title(title: str) -> str:
    """Normalize a window title for stable state fingerprinting."""
    cleaned = _WS_RE.sub(" ", str(title or "").strip()).lower()
    return cleaned


def state_fingerprint(window_title: str = "", a11y_hash: str = "", frame_hash: str = "") -> str:
    """Compute a deterministic hash for `(window_title_norm, a11y_hash, frame_hash)`."""
    payload = "|".join(
        (
            normalize_window_title(window_title),
            str(a11y_hash or "").strip(),
            str(frame_hash or "").strip(),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def action_state_fingerprint(
    window_title: str = "",
    a11y_hash: str = "",
    frame_hash: str = "",
    action_signature: str = "",
) -> str:
    """Compute a deterministic hash for `(window_title_norm, a11y_hash, frame_hash, action_signature)`."""
    base = state_fingerprint(window_title, a11y_hash, frame_hash)
    sig = _WS_RE.sub(" ", str(action_signature or "").strip())
    return hashlib.sha256(f"{base}|{sig}".encode("utf-8")).hexdigest()[:16]


def _suggest_alternative(action_signature: str) -> str:
    sig = str(action_signature or "").strip().lower()
    if sig.startswith(("click", "left_click", "double_click")):
        return "Try keyboard navigation (Tab/Enter), scroll to reveal the target, or verify focus/modal state."
    if sig.startswith(("type", "key", "press", "hotkey")):
        return "Verify the intended input control is focused or use an explicit click/UIA target first."
    if sig.startswith("scroll"):
        return "Target may already be at scroll bounds; inspect another container or use keyboard PageDown/End."
    return "Choose a different UI target, inspect modal/focus state, or try an alternative interaction path."


class ActionStateTracker:
    """CANDID action-state stagnation tracker that hard-blocks repeated no-op actions."""

    def __init__(self, stagnation_limit: int = 2) -> None:
        if stagnation_limit < 1:
            raise ValueError("stagnation_limit must be >= 1")
        self.stagnation_limit = int(stagnation_limit)
        self.blocked_actions: dict[str, dict[str, Any]] = {}
        self._no_change_counts: dict[str, int] = {}
        self._last_state_hash: str | None = None

    @staticmethod
    def _resolve_state_hash(state: tuple[str, str, str] | str) -> str:
        if isinstance(state, tuple):
            w, a, f = state
            return state_fingerprint(w, a, f)
        return str(state or "").strip()

    def _sync_state(self, current_hash: str) -> bool:
        if self._last_state_hash is not None and current_hash != self._last_state_hash:
            self.blocked_actions.clear()
            self._no_change_counts.clear()
            self._last_state_hash = current_hash
            return True
        self._last_state_hash = current_hash
        return False

    def check_action(
        self,
        action_signature: str,
        *,
        window_title: str = "",
        a11y_hash: str = "",
        frame_hash: str = "",
        state_hash: str | None = None,
    ) -> dict[str, Any]:
        """Check whether `action_signature` is currently blocked for the active UI state."""
        sig = _WS_RE.sub(" ", str(action_signature or "").strip())
        current = state_hash if state_hash is not None else state_fingerprint(window_title, a11y_hash, frame_hash)
        self._sync_state(current)
        if sig in self.blocked_actions:
            return dict(self.blocked_actions[sig])
        return {"blocked": False, "action_signature": sig, "state_hash": current}

    def record_transition(
        self,
        action_signature: str,
        *,
        before_state: tuple[str, str, str] | str,
        after_state: tuple[str, str, str] | str,
    ) -> dict[str, Any]:
        """Record an action's before/after state and block if stagnation_limit is reached."""
        sig = _WS_RE.sub(" ", str(action_signature or "").strip())
        before_hash = self._resolve_state_hash(before_state)
        after_hash = self._resolve_state_hash(after_state)
        fp = hashlib.sha256(f"{before_hash}|{sig}".encode("utf-8")).hexdigest()[:16]

        if before_hash != after_hash:
            self.blocked_actions.clear()
            self._no_change_counts.clear()
            self._last_state_hash = after_hash
            return {
                "blocked": False,
                "state_changed": True,
                "stagnation_count": 0,
                "fingerprint": fp,
                "state_hash": after_hash,
            }

        self._sync_state(after_hash)
        count = self._no_change_counts.get(sig, 0) + 1
        self._no_change_counts[sig] = count

        if count >= self.stagnation_limit:
            block = {
                "blocked": True,
                "action_signature": sig,
                "stagnation_count": count,
                "fingerprint": fp,
                "state_hash": after_hash,
                "reason": (
                    f"Action '{sig}' produced zero UI state change {count} times consecutively "
                    f"(limit={self.stagnation_limit})."
                ),
                "alternative_hint": _suggest_alternative(sig),
            }
            self.blocked_actions[sig] = block
            return dict(block)

        return {
            "blocked": False,
            "state_changed": False,
            "stagnation_count": count,
            "fingerprint": fp,
            "state_hash": after_hash,
        }


class UnanimousDoneGate:
    """Deterministic gate requiring verified evidence before approving DONE."""

    @staticmethod
    def _norm(text: str) -> str:
        return _WS_RE.sub(" ", str(text or "").strip()).lower()

    def evaluate(
        self,
        *,
        required_assertions: list[str] | None = None,
        visual_verdict: str | None = None,
        verified_facts: list[str] | set[str] | None = None,
        extra_checks: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        reasons: list[str] = []
        missing_assertions: list[str] = []
        failed_checks: list[str] = []

        if visual_verdict is not None:
            verdict = str(visual_verdict).strip().upper()
            if verdict != "PASS":
                reasons.append(f"Visual verifier verdict is {verdict!r} (requires 'PASS').")

        norm_facts = {self._norm(f) for f in (verified_facts or []) if self._norm(f)}
        reqs = [str(r or "").strip() for r in (required_assertions or []) if str(r or "").strip()]
        for req in reqs:
            nreq = self._norm(req)
            if not any(nreq == fact or nreq in fact for fact in norm_facts):
                missing_assertions.append(req)
        if missing_assertions:
            reasons.append(f"Missing verified facts for assertions: {', '.join(missing_assertions)}.")

        for name, ok in (extra_checks or {}).items():
            if not bool(ok):
                failed_checks.append(str(name))
        if failed_checks:
            reasons.append(f"Failed deterministic checks: {', '.join(failed_checks)}.")

        has_evidence = (
            visual_verdict is not None
            or bool(reqs)
            or bool(extra_checks)
            or bool(norm_facts)
        )
        if not has_evidence:
            reasons.append("No deterministic verification evidence provided.")

        return {
            "approved": not reasons,
            "reasons": reasons,
            "missing_assertions": missing_assertions,
            "failed_checks": failed_checks,
        }


def _bound_str(value: Any, max_len: int) -> str:
    text = _WS_RE.sub(" ", str(value or "").strip())
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 3)] + "..."


def _bound_list(items: list[str], max_items: int, max_len: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = _bound_str(raw, max_len)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    if len(out) > max_items:
        out = out[-max_items:]
    return out


@dataclass
class LocalLstcState:
    """Compact persistent LocalLSTC control state with cache-stable tail serialization."""

    active_subgoal: str = ""
    verified_facts: list[str] = field(default_factory=list)
    failed_paths: list[str] = field(default_factory=list)
    app_skill_card: dict[str, Any] = field(default_factory=dict)
    last_transition: dict[str, Any] | None = None
    max_facts: int = 12
    max_failed: int = 8
    max_str_len: int = 160

    def __post_init__(self) -> None:
        self.active_subgoal = _bound_str(self.active_subgoal, self.max_str_len)
        self.verified_facts = _bound_list(self.verified_facts, self.max_facts, self.max_str_len)
        self.failed_paths = _bound_list(self.failed_paths, self.max_failed, self.max_str_len)
        if not isinstance(self.app_skill_card, dict):
            self.app_skill_card = {}

    def set_subgoal(self, subgoal: str) -> None:
        self.active_subgoal = _bound_str(subgoal, self.max_str_len)

    def add_verified_fact(self, fact: str) -> None:
        self.verified_facts = _bound_list([*self.verified_facts, fact], self.max_facts, self.max_str_len)

    def add_failed_path(self, path: str) -> None:
        self.failed_paths = _bound_list([*self.failed_paths, path], self.max_failed, self.max_str_len)

    def set_last_transition(self, transition: dict[str, Any] | None) -> None:
        self.last_transition = dict(transition) if isinstance(transition, dict) else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_subgoal": self.active_subgoal,
            "verified_facts": list(self.verified_facts),
            "failed_paths": list(self.failed_paths),
            "app_skill_card": dict(sorted(self.app_skill_card.items())),
            "last_transition": (
                dict(sorted(self.last_transition.items())) if isinstance(self.last_transition, dict) else None
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    def to_prompt_block(self) -> str:
        """Render a deterministic tail block so the static prompt prefix stays cache-stable."""
        return f"<lstc_state>\n{self.to_json()}\n</lstc_state>"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LocalLstcState":
        return cls(
            active_subgoal=str(data.get("active_subgoal") or ""),
            verified_facts=list(data.get("verified_facts") or []),
            failed_paths=list(data.get("failed_paths") or []),
            app_skill_card=dict(data.get("app_skill_card") or {}),
            last_transition=data.get("last_transition"),
        )

    @classmethod
    def from_json(cls, raw: str) -> "LocalLstcState":
        return cls.from_dict(json.loads(raw))

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "LocalLstcState":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_json(p.read_text(encoding="utf-8"))
