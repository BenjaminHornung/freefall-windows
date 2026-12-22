"""Deterministic zero-LLM fast-command router (Tier 1 of the local loop).

Handles a tiny, safe, single-step command grammar locally in well under 5 ms
before any micro-planner or cloud model is consulted. Anything ambiguous,
multi-step or destructive fails closed (returns ``None``) so the regular
planner/cloud orchestrator keeps full control.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..commands import DEFAULT_SCROLL_PX
from .dispatch import _NEVER_DISAMBIGUATE_TITLES, _has_destructive_label

MAX_GOAL_CHARS = 80
MIN_SCROLL_PX = 100
MAX_SCROLL_PX = 2000
MIN_MATCH_SCORE = 50.0
MIN_TOP1_MARGIN = 10.0
INTERACTIVE_ROLE_BONUS = 12.0

_CONNECTORS = (" and ", " then ", " und ", " dann ", "->", ",", ";")
_SAFE_CONNECTORS = (" and ", " und ")
_UNSAFE_CONNECTORS = tuple(
    connector for connector in _CONNECTORS if connector not in _SAFE_CONNECTORS
)
# Checked against goals here and against control labels by `_has_destructive_label`.
_DESTRUCTIVE_RE = re.compile(
    r"\b(?:"
    r"delete|remove|erase|format|reset|send|submit|publish|close|exit|quit|"
    r"clear|discard|overwrite|uninstall|pay|buy|purchase|"
    r"loeschen|löschen|entfernen|senden|schliessen|schließen|beenden|"
    r"absenden|abschicken|verwerfen|zuruecksetzen|zurücksetzen|formatieren|"
    r"deinstallieren|bezahlen|kaufen|ueberweisen|überweisen|abmelden"
    r")\b",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"(?:scroll\s+(down|up)|nach\s+(unten|oben)\s+scrollen)"
    r"(?:\s+(\d+))?(?:\s*(?:px|pixels?))?",
    re.IGNORECASE,
)
_ACTION_VERBS = (
    "wähle",
    "waehle",
    "auswählen",
    "auswaehlen",
    "klicke",
    "klick",
    "drücke",
    "druecke",
    "öffne",
    "oeffne",
    "aktiviere",
    "select",
    "choose",
    "pick",
    "click",
    "press",
    "open",
    "toggle",
    "activate",
)
_ACTION_VERB_ALT = "|".join(
    sorted((re.escape(verb) for verb in _ACTION_VERBS), key=len, reverse=True)
)
_CLICK_RE = re.compile(
    rf"^(?:{_ACTION_VERB_ALT})\s+(?:on\s+|auf\s+)?(.+)$",
    re.IGNORECASE,
)
_FILLER_WORDS = frozenset({
    "das",
    "die",
    "der",
    "den",
    "dem",
    "ein",
    "eine",
    "auf",
    "im",
    "in",
    "the",
    "a",
    "an",
    "on",
    "to",
    "werkzeug",
    "tool",
    "button",
    "schaltfläche",
    "schaltflaeche",
    "knopf",
    "symbol",
    "icon",
    "paint",
    "excel",
    "firefox",
    "chrome",
    "word",
    "windows",
    "einstellungen",
})
_PAREN_RE = re.compile(r"\(([^()]*)\)")
_HYPHEN_COMPOUND_RE = re.compile(r"[^\s()]+(?:-[^\s()]+)+")
_INTERACTIVE_ROLES = frozenset({
    "button",
    "menuitem",
    "tabitem",
    "listitem",
    "checkbox",
    "radiobutton",
    "combobox",
})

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


def _normalize_goal(goal: str, *, allow_safe_connectors: bool = False) -> str | None:
    cleaned = unicodedata.normalize("NFC", str(goal or "")).strip()
    if not cleaned or len(cleaned) > MAX_GOAL_CHARS:
        return None
    if "\n" in cleaned or "\r" in cleaned:
        return None
    low = " ".join(cleaned.lower().split())
    connectors = _UNSAFE_CONNECTORS if allow_safe_connectors else _CONNECTORS
    if any(connector in low for connector in connectors):
        return None
    if _DESTRUCTIVE_RE.search(low):
        return None
    return low


def _word_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", str(text or "")).lower()
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def _normalize_phrase(text: str) -> str:
    return " ".join(_word_tokens(text))


def _strip_fillers(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in _FILLER_WORDS]


def _strip_outer_quotes(text: str) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _click_target(low: str) -> str | None:
    match = _CLICK_RE.fullmatch(low)
    if match is None:
        return None
    label = _strip_outer_quotes(match.group(1))
    return label or None


def _add_phrase_candidate(candidates: list[str], seen: set[str], phrase: str) -> None:
    normalized = _normalize_phrase(phrase)
    if not normalized or normalized in seen:
        return
    if any(token in _NEVER_DISAMBIGUATE_TITLES for token in normalized.split()):
        return
    seen.add(normalized)
    candidates.append(normalized)


def _add_compound_parts(candidates: list[str], seen: set[str], text: str) -> None:
    for match in _HYPHEN_COMPOUND_RE.finditer(text):
        for part in match.group(0).split("-"):
            part_tokens = _strip_fillers(_word_tokens(part))
            if part_tokens:
                _add_phrase_candidate(candidates, seen, " ".join(part_tokens))


def _target_candidates(label: str) -> list[str]:
    base = _strip_outer_quotes(label)
    if not base:
        return []
    hints = [m.group(1).strip() for m in _PAREN_RE.finditer(base) if m.group(1).strip()]
    main_text = _PAREN_RE.sub(" ", base)
    candidates: list[str] = []
    seen: set[str] = set()
    _add_phrase_candidate(candidates, seen, main_text)
    stripped_main = _strip_fillers(_word_tokens(main_text))
    if stripped_main:
        _add_phrase_candidate(candidates, seen, " ".join(stripped_main))
    _add_compound_parts(candidates, seen, main_text)
    for hint in hints:
        _add_phrase_candidate(candidates, seen, hint)
        hint_tokens = _word_tokens(hint)
        stripped_hint = _strip_fillers(hint_tokens)
        if stripped_hint:
            _add_phrase_candidate(candidates, seen, " ".join(stripped_hint))
        for token in stripped_hint:
            _add_phrase_candidate(candidates, seen, token)
        _add_compound_parts(candidates, seen, hint)
    return candidates


def click_goal_label(goal: str) -> str | None:
    """Return the click target label when the goal is a safe single click."""
    low = _normalize_goal(goal)
    if low is None:
        return None
    return _click_target(low)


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


def _eligible_elements(elements: list[dict] | None) -> list[dict]:
    eligible: list[dict] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        if el.get("enabled") is False:
            continue
        if el.get("occluded") is True:
            continue
        if el.get("is_password") is True:
            continue
        title_low = unicodedata.normalize("NFC", str(el.get("title") or "")).strip().lower()
        if title_low in _NEVER_DISAMBIGUATE_TITLES:
            continue
        eligible.append(el)
    return eligible


def _is_destructive_element(el: dict) -> bool:
    if _has_destructive_label(el):
        return True
    title = unicodedata.normalize("NFC", str(el.get("title") or ""))
    description = unicodedata.normalize("NFC", str(el.get("description") or ""))
    if title == (el.get("title") or "") and description == (el.get("description") or ""):
        return False
    return _has_destructive_label({"title": title, "description": description})


def _pick_exact_match(exact_matches: list[dict]) -> dict | None:
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        interactive = [
            el
            for el in exact_matches
            if str(el.get("role") or "").strip().lower() in _INTERACTIVE_ROLES
        ]
        if len(interactive) == 1:
            return interactive[0]
    return None


def _exact_title_click_match(
    label: str, elements: list[dict] | None
) -> FastRouteMatch | None:
    if not elements or not label or label in _NEVER_DISAMBIGUATE_TITLES:
        return None
    eligible = _eligible_elements(elements)
    if not eligible:
        return None
    exact_matches = [
        el
        for el in eligible
        if unicodedata.normalize("NFC", str(el.get("title") or "")).strip().lower() == label
    ]
    chosen = _pick_exact_match(exact_matches)
    if chosen is None or _is_destructive_element(chosen):
        return None
    line = _click_line_for_element(chosen)
    if line is None:
        return None
    return FastRouteMatch(
        lines=[line], reason="unique_uia_click", confidence=1.0
    )


def _click_line_for_element(el: dict) -> str | None:
    el_id = str(el.get("id") or "").strip()
    if el_id:
        return f"click ui#{el_id.removeprefix('#')}"
    title = str(el.get("title") or "").strip()
    if not title:
        return None
    escaped = title.replace("\\", "\\\\").replace('"', '\\"')
    return f'click ui:"{escaped}"'


def _contains_tokens(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(
        haystack[index : index + width] == needle
        for index in range(len(haystack) - width + 1)
    )


def _field_score(
    candidate: str,
    field_text: str,
    *,
    exact_score: float,
    whole_word_score: float,
    substring_score: float,
) -> float:
    if not candidate or not field_text:
        return 0.0
    if field_text == candidate:
        return exact_score
    if _contains_tokens(field_text.split(), candidate.split()):
        return whole_word_score
    if len(candidate) >= 4 and candidate in field_text:
        return substring_score
    return 0.0


def _element_score(el: dict, candidates: list[str]) -> float:
    title = _normalize_phrase(str(el.get("title") or ""))
    description = _normalize_phrase(str(el.get("description") or ""))
    automation_id = _normalize_phrase(str(el.get("automation_id") or ""))
    best = 0.0
    for candidate in candidates:
        best = max(
            best,
            _field_score(
                candidate,
                title,
                exact_score=100.0,
                whole_word_score=72.0,
                substring_score=45.0,
            ),
            _field_score(
                candidate,
                description,
                exact_score=85.0,
                whole_word_score=60.0,
                substring_score=35.0,
            ),
            _field_score(
                candidate,
                automation_id,
                exact_score=105.0,
                whole_word_score=68.0,
                substring_score=38.0,
            ),
        )
    if best <= 0.0:
        return 0.0
    role = str(el.get("role") or "").strip().lower()
    if role in _INTERACTIVE_ROLES:
        best += INTERACTIVE_ROLE_BONUS
    return best


def _click_match(low: str, elements: list[dict] | None) -> FastRouteMatch | None:
    if not elements:
        return None
    label = _click_target(low)
    if label is None or label in _NEVER_DISAMBIGUATE_TITLES:
        return None
    eligible = _eligible_elements(elements)
    if not eligible:
        return None

    exact_matches = [
        el
        for el in eligible
        if unicodedata.normalize("NFC", str(el.get("title") or "")).strip().lower() == label
        or str(el.get("id") or "").strip().lower().removeprefix("#") == label
    ]
    if exact_matches:
        chosen = _pick_exact_match(exact_matches)
        if chosen is None or _is_destructive_element(chosen):
            return None
        line = _click_line_for_element(chosen)
        if line is None:
            return None
        return FastRouteMatch(
            lines=[line], reason="unique_uia_click", confidence=1.0
        )

    candidates = _target_candidates(label)
    if not candidates:
        return None
    scored: list[tuple[float, dict]] = []
    for el in eligible:
        score = _element_score(el, candidates)
        if score >= MIN_MATCH_SCORE:
            scored.append((score, el))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_el = scored[0]
    if len(scored) > 1 and (best_score - scored[1][0]) <= MIN_TOP1_MARGIN:
        return None
    if _is_destructive_element(best_el):
        # The goal never named the destructive action, and `ui#id` would hide it
        # from the risk gate: leave the click to the planner.
        return None
    line = _click_line_for_element(best_el)
    if line is None:
        return None
    return FastRouteMatch(
        lines=[line], reason="unique_uia_match", confidence=0.95
    )


def try_fast_route(
    goal: str, elements: list[dict] | None = None
) -> FastRouteMatch | None:
    """Resolve a safe single-step goal deterministically, or fail closed."""
    low = _normalize_goal(goal)
    if low is None:
        connector_low = _normalize_goal(goal, allow_safe_connectors=True)
        if connector_low is None:
            return None
        label = _click_target(connector_low) or _strip_outer_quotes(connector_low)
        return _exact_title_click_match(label, elements)
    for resolver in (_scroll_match, _shortcut_match):
        found = resolver(low)
        if found is not None:
            return found
    return _click_match(low, elements)
