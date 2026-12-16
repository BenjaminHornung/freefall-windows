"""Machine-readable action failure codes with hints the planner can act on.

Every failure keeps a short, stable reason code (``offscreen``, ``occluded``,
``ambiguous``, ``not_found``, ``timeout``, ``busy``, ``denied`` or ``error``)
and adds one actionable hint. The code stays first so callers and logs can
still branch on it without parsing prose.
"""
from __future__ import annotations

from dataclasses import dataclass

REASON_HINTS: dict[str, str] = {
    "offscreen": "The target is outside the visible frame; scroll it into view or move the window on screen, then retry.",
    "occluded": "The target may be covered or did not react; close any popup or bring the app to the front, then retry.",
    "ambiguous": "Several targets matched or the result is unclear; use a more specific label (ui#id) or precise coordinates.",
    "not_found": "No matching element or text was found; observe fresh state or use another label or coordinates.",
    "timeout": "The wait timed out; increase the timeout or check that the previous step actually started the change.",
    "busy": "The pointer lane is busy; wait briefly and retry the action.",
    "denied": "The safety gate blocked this action; choose an allowed alternative or ask the user.",
    "error": "The action failed; observe fresh state and retry with a different target.",
}

_ALIASES = {
    "low_confidence": "ambiguous",
    "multiple_matches": "ambiguous",
    "duplicate": "ambiguous",
    "outside_frame": "offscreen",
    "off_screen": "offscreen",
    "covered": "occluded",
    "blocked": "denied",
    "http_503": "busy",
    "busy_voice": "busy",
    "timed_out": "timeout",
    "missing": "not_found",
    "no_match": "not_found",
}


def normalize_reason(reason: str | None) -> str:
    raw = str(reason or "").strip().lower()
    if raw in REASON_HINTS:
        return raw
    if raw in _ALIASES:
        return _ALIASES[raw]
    return "error"


@dataclass(frozen=True)
class ActionFailure:
    reason_code: str
    detail: str = ""
    hint: str = ""

    @property
    def message(self) -> str:
        detail = self.detail.strip()
        if not detail or detail.lower() == self.reason_code:
            base = self.reason_code
        else:
            base = f"{self.reason_code}: {detail}"
        return f"{base} (hint: {self.hint})" if self.hint else base

    def as_dict(self) -> dict[str, str]:
        return {"reason_code": self.reason_code, "detail": self.detail, "hint": self.hint}


def action_failure(
    reason: str | None, detail: str = "", *, hint: str | None = None
) -> ActionFailure:
    code = normalize_reason(reason)
    text = str(detail or "").strip()
    return ActionFailure(code, text, hint if hint is not None else REASON_HINTS[code])


def error_message(reason: str | None, detail: str = "", *, hint: str | None = None) -> str:
    return action_failure(reason, detail, hint=hint).message


def classify_point_failure(status: str, detail: str) -> ActionFailure:
    """Map a pointer-lane status/detail pair to a stable failure code."""
    raw_detail = str(detail or "").strip()
    low = raw_detail.lower()
    raw_status = str(status or "").strip().lower()
    if raw_status == "timeout" or low == "timeout" or "timed out" in low:
        code = "timeout"
    elif "busy" in low or low.startswith("http_503"):
        code = "busy"
    elif "denied" in low or "blocked" in low or "not run" in low or "deny" in low:
        code = "denied"
    elif low in {"not_found", "missing", "impossible"} or "not found" in low:
        code = "not_found"
    elif "low_confidence" in low or "ambiguous" in low or "multiple" in low:
        code = "ambiguous"
    elif "offscreen" in low or "outside" in low:
        code = "offscreen"
    elif "occlud" in low or "covered" in low or "no frame change" in low:
        code = "occluded"
    elif raw_status == "stopped":
        code = "denied"
    else:
        code = normalize_reason(low or raw_status)
    return action_failure(code, raw_detail)
