"""Deterministic zero-LLM fast-command router (Tier 1 of the local loop).

Handles a tiny, safe, single-step command grammar locally in well under 5 ms
before any micro-planner or cloud model is consulted. Anything ambiguous,
multi-step or destructive fails closed (returns ``None``) so the regular
planner/cloud orchestrator keeps full control.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .dispatch import _NEVER_DISAMBIGUATE_TITLES

MAX_GOAL_CHARS = 80
DEFAULT_SCROLL_PX = 400
MIN_SCROLL_PX = 100
MAX_SCROLL_PX = 2000

_CONNECTORS = (" and ", " then ", " und ", " dann ", "->", ",", ";")
_DESTRUCTIVE_RE = re.compile(
    r"\b(?:"
    r"delete|remove|erase|format|reset|send|submit|publish|close|exit|quit|"
    r"loeschen|löschen|entfernen|senden|schliessen|schließen|beenden"
    r")\b",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"(?:scroll\s+(down|up)|nach\s+(unten|oben)\s+scrollen)"
    r"(?:\s+(\d+))?(?:\s*(?:px|pixels?))?",
    re.IGNORECASE,
)
_CLICK_RE = re.compile(
    r"^(?:click|klick|klicke|open|oeffne|öffne|select|waehle|wähle)"
    r"\s+(?:on\s+|auf\s+)?[\"']?(.+?)[\"']?$",
    re.IGNORECASE,
)

_SHORTCUTS: dict[str, str] = {
    "press enter": "press enter",
    "enter druecken": "press enter",
    "press escape": "press escape",
    "escape": "press escape",
    "new tab": "press ctrl+t",
    "neuer tab": "press ctrl+t",
    "open settings": "press win+i",
    "einstellungen oeffnen": "press win+i",
    "einstellungen öffnen": "press win+i",
    "focus address bar": "press ctrl+l",
    "adresszeile": "press ctrl+l",
}


@dataclass(frozen=True)
class FastRouteMatch:
    """One deterministic command line resolved without any model calls."""

    lines: list[str]
    reason: str
    confidence: float


def _normalize_goal(goal: str) -> str | None:
    cleaned = str(goal or "").strip()
    if not cleaned or len(cleaned) > MAX_GOAL_CHARS:
        return None
    if "\n" in cleaned or "\r" in cleaned:
        return None
    low = " ".join(cleaned.lower().split())
    if any(connector in low for connector in _CONNECTORS):
        return None
    if _DESTRUCTIVE_RE.search(low):
        return None
    return low


def click_goal_label(goal: str) -> str | None:
    """Return the click target label when the goal is a safe single click."""
    low = _normalize_goal(goal)
    if low is None:
        return None
    match = _CLICK_RE.fullmatch(low)
    if match is None:
        return None
    label = match.group(1).strip()
    if not label:
        return None
    return label


def _scroll_match(low: str) -> FastRouteMatch | None:
    match = _SCROLL_RE.fullmatch(low)
    if match is None:
        return None
    if match.group(1):
        direction = match.group(1).lower()
    else:
        direction = "down" if match.group(2).lower() == "unten" else "up"
    raw_px = match.group(3)
    px = int(raw_px) if raw_px is not None else DEFAULT_SCROLL_PX
    px = max(MIN_SCROLL_PX, min(MAX_SCROLL_PX, px))
    return FastRouteMatch(
        lines=[f"scroll {direction} {px}"],
        reason="scroll",
        confidence=1.0,
    )


def _shortcut_match(low: str) -> FastRouteMatch | None:
    line = _SHORTCUTS.get(low)
    if line is None:
        return None
    return FastRouteMatch(lines=[line], reason="shortcut", confidence=1.0)


def _click_match(low: str, elements: list[dict] | None) -> FastRouteMatch | None:
    if not elements:
        return None
    match = _CLICK_RE.fullmatch(low)
    if match is None:
        return None
    label = match.group(1).strip()
    if not label or label in _NEVER_DISAMBIGUATE_TITLES:
        return None
    matches: list[dict] = []
    for el in elements:
        if not isinstance(el, dict):
            continue
        if el.get("enabled") is False:
            continue
        if el.get("occluded") is True:
            continue
        if el.get("is_password") is True:
            continue
        title = str(el.get("title") or "").strip()
        title_low = title.lower()
        if title_low in _NEVER_DISAMBIGUATE_TITLES:
            continue
        el_id = str(el.get("id") or "").strip()
        id_low = el_id.lower().removeprefix("#")
        if title_low == label or id_low == label:
            matches.append(el)
    if len(matches) != 1:
        return None
    el = matches[0]
    el_id = str(el.get("id") or "").strip()
    if el_id:
        line = f"click ui#{el_id.removeprefix('#')}"
    else:
        title = str(el.get("title") or "").strip()
        if not title:
            return None
        escaped = title.replace("\\", "\\\\").replace('"', '\\"')
        line = f'click ui:"{escaped}"'
    return FastRouteMatch(lines=[line], reason="unique_uia_click", confidence=1.0)


def try_fast_route(
    goal: str, elements: list[dict] | None = None
) -> FastRouteMatch | None:
    """Resolve a safe single-step goal deterministically, or fail closed."""
    low = _normalize_goal(goal)
    if low is None:
        return None
    for resolver in (_scroll_match, _shortcut_match):
        found = resolver(low)
        if found is not None:
            return found
    return _click_match(low, elements)
