"""Per-run bridge from the streaming planner to an acknowledging client."""

import asyncio
import inspect
import math
import re
import sys
import time
import uuid
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from io import BytesIO

from PIL import Image
from ..act.errors import ActionFailure, action_failure, classify_point_failure
from ..act.quartz import DryRunBackend
from ..act.executor import Executor, ExecResult
from ..act.verify import verify_click
from ..brain.loop import Brain
from ..clock import ActionTiming
from ..commands import MUTATING, POINTER, Command, Target, normalize_batch_line, parse_line
from ..safety.gate import SafetyGate
from ..trace import current_trace
from .program import _focus_failure

SEMANTIC_VERIFY_TIMEOUT_S = 0.5
SEMANTIC_MAX_CLICK_ATTEMPTS = 3
MIDBATCH_UI_WAIT_S = 0.65
MIDBATCH_UI_POLL_S = 0.08
MIDBATCH_UI_RECENT_ACTION_S = 1.0
# A `point` line must not wait longer for its UIA lookup before it asks the grounder.
POINT_UIA_TIMEOUT_S = 0.6
# The expect loop ticks every 60 ms, so cooldowns just under one/two ticks
# yield ~60 ms stale-index re-polls and ~120 ms older-client re-checks.
EXPECT_OCR_STALE_COOLDOWN_S = 0.05
EXPECT_OCR_UNINDEXED_COOLDOWN_S = 0.10


def target(cmd, frame):
    if cmd.verb not in POINTER:
        return None
    a = cmd.args
    if "x" not in a and "x1" not in a:
        return None
    return dict(
        x=a.get("x", a.get("x1")),
        y=a.get("y", a.get("y1")),
        display=frame.meta.get("display", 0),
    )


def _center(el: dict) -> tuple[int, int] | None:
    try:
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        w, h = float(el.get("w", 0)), float(el.get("h", 0))
    except (TypeError, ValueError):
        return None
    return round(x + w / 2), round(y + h / 2)


_UI_ROLE_PRIORITY: dict[str, int] = {
    # Tier 3: Ribbon tabs, menu items, split dropdowns
    "tabitem": 3,
    "menuitem": 3,
    "splitbutton": 3,
    # Tier 2: Form inputs and navigation links
    "combobox": 2,
    "checkbox": 2,
    "radiobutton": 2,
    "edit": 2,
    "hyperlink": 2,
    # Tier 1: General clickable/selectable controls
    "button": 1,
    "listitem": 1,
    "treeitem": 1,
    "slider": 1,
    # Tier 0: Passive/container roles (unknown/empty also default to 0)
    "text": 0,
    "group": 0,
    "pane": 0,
    "window": 0,
    "document": 0,
}
_UI_TOP_BAND_RATIO = 0.35
_UI_BOTTOM_BAND_RATIO = 0.85
_UI_DEFAULT_REF_HEIGHT = 1080.0


def _finite_float(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _frame_height(frame) -> int | None:
    if frame is None:
        return None
    try:
        height = int(frame.height)
    except (AttributeError, TypeError, ValueError):
        return None
    return height if height > 0 else None


def _normalize_ui_role(role: object) -> str:
    raw = str(role or "").strip().lower()
    if raw.startswith("ax"):
        raw = raw[2:]
    if raw.endswith("control"):
        raw = raw[:-7]
    return raw


def _ui_role_score(el: dict) -> int:
    return _UI_ROLE_PRIORITY.get(_normalize_ui_role(el.get("role")), 0)


def _element_vertical_span(el: dict) -> tuple[float, float] | None:
    """Return ``(center_y, bottom_y)`` from ``box`` ([x, y, w, h]) or flat ``y``/``h``."""
    raw_box = el.get("box")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        y = _finite_float(raw_box[1])
        h = _finite_float(raw_box[3])
        if y is None or h is None:
            return None
        h = max(0.0, h)
        return y + h / 2.0, y + h
    y = _finite_float(el.get("y"))
    if y is None:
        return None
    h = _finite_float(el.get("h"))
    h = max(0.0, h) if h is not None else 0.0
    return y + h / 2.0, y + h


def _infer_reference_height(
    elements: list[dict], *, frame_h: int | float | None = None
) -> float:
    explicit = _finite_float(frame_h)
    if explicit is not None and explicit > 0:
        return explicit
    max_bottom = 0.0
    for el in elements:
        if not isinstance(el, dict):
            continue
        span = _element_vertical_span(el)
        if span is not None and span[1] > max_bottom:
            max_bottom = span[1]
    return max_bottom if max_bottom > 0 else _UI_DEFAULT_REF_HEIGHT


def _ui_region_score(el: dict, ref_h: float) -> int:
    if ref_h <= 0:
        return 0
    span = _element_vertical_span(el)
    if span is None:
        return 0
    center_y = span[0]
    if center_y <= _UI_TOP_BAND_RATIO * ref_h:
        return 1
    if center_y >= _UI_BOTTOM_BAND_RATIO * ref_h:
        return -1
    return 0


def _ui_title_match_rank(el: dict, needle: str | None) -> int:
    if not needle:
        return 0
    title = str(el.get("title") or "").strip().lower()
    if title == needle:
        return 2
    if needle in title:
        return 1
    return 0


def _ui_match_sort_key(
    el: dict, *, ref_h: float, needle: str | None = None
) -> tuple[bool, int, int, int]:
    return (
        # An unobstructed element always wins over an occluded duplicate.
        el.get("occluded") is not True,
        _ui_title_match_rank(el, needle),
        _ui_role_score(el),
        _ui_region_score(el, ref_h),
    )


def _score_ui_candidate(
    el: dict, *, ref_h: float, needle: str | None = None
) -> tuple[bool, int, int, int]:
    return _ui_match_sort_key(el, ref_h=ref_h, needle=needle)


_NEVER_DISAMBIGUATE_TITLES: frozenset[str] = frozenset({
    "close",
    "schließen",
    "schliessen",
    "minimize",
    "minimieren",
    "maximize",
    "maximieren",
    "restore",
    "wiederherstellen",
    "delete",
    "löschen",
    "loeschen",
    "remove",
    "entfernen",
    "exit",
    "beenden",
    "quit",
})


_WRAPPER_ROLES: frozenset[str] = frozenset({
    "listitem",
    "treeitem",
    "group",
    "pane",
    "custom",
    "dataitem",
})
_ACTIONABLE_CONTROL_ROLES: frozenset[str] = frozenset({
    "button",
    "radiobutton",
    "checkbox",
    "menuitem",
    "tabitem",
    "combobox",
    "hyperlink",
    "splitbutton",
    "togglebutton",
})
_ACTIONABLE_PATTERNS: frozenset[str] = frozenset({
    "invoke",
    "toggle",
    "select",
    "expand",
    "value",
})


def _element_box_rect(el: dict) -> tuple[float, float, float, float] | None:
    """Return ``(x, y, w, h)`` with positive width/height, or ``None``."""
    raw_box = el.get("box")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        x = _finite_float(raw_box[0])
        y = _finite_float(raw_box[1])
        w = _finite_float(raw_box[2])
        h = _finite_float(raw_box[3])
        if x is not None and y is not None and w is not None and h is not None and w > 0 and h > 0:
            return (x, y, w, h)
    x = _finite_float(el.get("x"))
    y = _finite_float(el.get("y"))
    w = _finite_float(el.get("w"))
    h = _finite_float(el.get("h"))
    if x is not None and y is not None and w is not None and h is not None and w > 0 and h > 0:
        return (x, y, w, h)
    return None


def _box_wraps_inner(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
) -> bool:
    """True when ``outer`` spatially wraps/overlaps ``inner`` (WinUI3 ListItem -> Button pattern)."""
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    icx = ix + iw / 2.0
    icy = iy + ih / 2.0
    if not (ox <= icx <= ox + ow and oy <= icy <= oy + oh):
        return False
    inter_x0 = max(ox, ix)
    inter_y0 = max(oy, iy)
    inter_x1 = min(ox + ow, ix + iw)
    inter_y1 = min(oy + oh, iy + ih)
    inter_area = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    inner_area = iw * ih
    outer_area = ow * oh
    if inner_area <= 0 or outer_area <= 0:
        return False
    # Inner control must be mostly inside outer wrapper, and outer not much smaller than inner.
    return (inter_area / inner_area) >= 0.70 and outer_area >= inner_area * 0.85


def _actionable_pattern_count(el: dict) -> int:
    pats = el.get("patterns")
    if not isinstance(pats, (list, tuple, set)):
        return 0
    return sum(1 for p in pats if str(p or "").strip().lower() in _ACTIONABLE_PATTERNS)


def _drop_redundant_wrapper_candidates(candidates: list[dict]) -> list[dict]:
    """Drop wrapper ListItem/Group/Pane nodes when an overlapping actionable child control shares the match."""
    if len(candidates) < 2:
        return candidates
    kept: list[dict] = []
    for idx, cand in enumerate(candidates):
        role = _normalize_ui_role(cand.get("role"))
        box = _element_box_rect(cand)
        if role not in _WRAPPER_ROLES or box is None:
            kept.append(cand)
            continue
        cand_pats = _actionable_pattern_count(cand)
        cand_title = str(cand.get("title") or "").strip().lower()
        is_wrapped = False
        for jdx, other in enumerate(candidates):
            if idx == jdx:
                continue
            if other.get("occluded") is True and cand.get("occluded") is not True:
                continue
            other_role = _normalize_ui_role(other.get("role"))
            other_box = _element_box_rect(other)
            if other_box is None:
                continue
            other_title = str(other.get("title") or "").strip().lower()
            if cand_title and other_title and cand_title != other_title:
                continue
            other_pats = _actionable_pattern_count(other)
            other_more_actionable = (
                other_role in _ACTIONABLE_CONTROL_ROLES
                or other_pats > cand_pats
            )
            if other_more_actionable and _box_wraps_inner(box, other_box):
                is_wrapped = True
                break
        if not is_wrapped:
            kept.append(cand)
    return kept or candidates


def _disambiguate_ui_candidates(
    candidates: list[dict],
    *,
    frame_h: int | float | None = None,
    needle: str | None = None,
) -> dict | None:
    """Pick the unique highest-scoring UIA candidate, or ``None`` on a tie."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    norm_needle = needle.strip().lower() if needle else None
    if norm_needle in _NEVER_DISAMBIGUATE_TITLES:
        # Only occlusion information may single out a visible duplicate; tied
        # destructive candidates stay ambiguous.
        visible = [el for el in candidates if el.get("occluded") is not True]
        occluded = [el for el in candidates if el.get("occluded") is True]
        if len(visible) == 1 and occluded:
            return visible[0]
        return None
    candidates = _drop_redundant_wrapper_candidates(candidates)
    if len(candidates) == 1:
        return candidates[0]
    ref_h = _infer_reference_height(candidates, frame_h=frame_h)
    scored = [
        (_ui_match_sort_key(el, ref_h=ref_h, needle=norm_needle), el)
        for el in candidates
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored[0][0] > scored[1][0]:
        return scored[0][1]
    return None


def _match_ui(
    elements: list[dict],
    needle: str,
    *,
    target_id: str | None = None,
    frame_h: int | None = None,
) -> dict | None:
    return _match_ui_detailed(
        elements, needle, target_id=target_id, frame_h=frame_h
    )[0]


def _match_ui_detailed(
    elements: list[dict],
    needle: str,
    *,
    target_id: str | None = None,
    frame_h: int | None = None,
) -> tuple[dict | None, str | None, str]:
    needle = needle.strip().lower()
    if target_id is not None:
        wanted = target_id.strip().lower().removeprefix("#")
        for el in elements:
            if str(el.get("id", "")).strip().lower().removeprefix("#") == wanted:
                return el, None, ""
        return None, "not_found", f"no UIA element with id {target_id!r}"
    if not needle:
        return None, "not_found", "empty UIA needle"
    ref_h = _infer_reference_height(elements, frame_h=frame_h)
    exact: list[dict] = []
    for el in elements:
        for field in ("title", "value", "description", "id"):
            if str(el.get(field) or "").strip().lower() == needle:
                exact.append(el)
                break
    if len(exact) == 1:
        return exact[0], None, ""
    if len(exact) > 1:
        winner = _disambiguate_ui_candidates(exact, frame_h=ref_h, needle=needle)
        if winner is not None:
            return winner, None, ""
        return None, "ambiguous", f"{len(exact)} UIA elements match {needle!r}"
    partial: list[dict] = []
    for el in elements:
        for field in ("title", "value", "description", "id"):
            if needle in str(el.get(field) or "").lower():
                partial.append(el)
                break
    if len(partial) == 1:
        return partial[0], None, ""
    if len(partial) > 1:
        winner = _disambiguate_ui_candidates(partial, frame_h=ref_h, needle=needle)
        if winner is not None:
            return winner, None, ""
        return None, "ambiguous", f"{len(partial)} UIA elements contain {needle!r}"
    return None, "not_found", f"no UIA element matches {needle!r}"


_CONTROL_STATE_WORDS: frozenset[str] = frozenset({
    "checked",
    "unchecked",
    "indeterminate",
    "selected",
    "expanded",
    "collapsed",
    "partially_expanded",
})
_COLLAPSED_STATES: frozenset[str] = frozenset({"collapsed", "partially_expanded"})
_SPLIT_CONTROL_ROLES: frozenset[str] = frozenset({"splitbutton", "radiobutton"})
# Where to click the main part of a split control, as a share of its longer side. The
# arrow takes the lower part of a tall control and the right part of a wide one.
_SPLIT_PRIMARY_Y_SHARE = 0.30
_SPLIT_PRIMARY_X_SHARE = 0.35


def _element_patterns(el: dict) -> set[str]:
    return {str(p).strip().lower() for p in (el.get("patterns") or [])}


def _control_states(el: dict) -> frozenset[str]:
    """Return the UIA state words of a control, such as ``{"selected", "collapsed"}``.

    Every client reports one state word in ``value`` when the control has no text of
    its own. Newer clients add an optional ``state`` that can name several of them.
    """
    raw = el.get("state")
    text = " ".join(map(str, raw)) if isinstance(raw, (list, tuple)) else raw
    words = set(re.findall(r"[a-z_]+", text.lower())) if isinstance(text, str) else set()
    words.add(str(el.get("value") or "").strip().lower())
    if el.get("selected"):
        words.add("selected")
    return _CONTROL_STATE_WORDS & words


def _is_split_control(el: dict) -> bool:
    """True for a control with a main function and a separate dropdown arrow.

    Paint reports its brushes split button as a RadioButton. A plain dropdown such as
    Paint's "Rotate" has the role Button and no main function besides its menu.
    """
    patterns = _element_patterns(el)
    return (
        _normalize_ui_role(el.get("role")) in _SPLIT_CONTROL_ROLES
        and "expand" in patterns
        and not patterns.isdisjoint({"invoke", "select"})
    )


def _split_primary_point(rect: tuple[float, float, float, float]) -> tuple[int, int]:
    """Return the point that triggers a split control's main function, not its arrow."""
    left, top, width, height = rect
    if height > width:
        return round(left + width / 2), math.ceil(top + _SPLIT_PRIMARY_Y_SHARE * height)
    return math.ceil(left + _SPLIT_PRIMARY_X_SHARE * width), round(top + height / 2)


def _click_point(el: dict) -> tuple[int, int] | None:
    """Return where a click activates the control itself."""
    rect = _element_box_rect(el)
    if rect is not None and _is_split_control(el):
        return _split_primary_point(rect)
    return _center(el)


def smart_uia_action_for_element(el: dict) -> str:
    """Pick the native UIA pattern action for a click on one matched element.

    Pure and deterministic so both the dispatcher and offline planners share
    one policy: split controls invoke their main function, collapsed expanders
    expand, unselected selection items select, checkboxes/switches toggle,
    invokable controls invoke, everything else falls back to a coordinate click.
    """
    if not isinstance(el, dict):
        return "click"
    # Before the expand rule: an unselected split control also reports "collapsed".
    if _is_split_control(el):
        return "invoke"
    patterns = _element_patterns(el)
    role = str(el.get("role") or "").strip().lower()
    val = str(el.get("value") or "").strip().lower()
    states = _control_states(el)
    # A combo box that reports its text as value keeps the click that focuses its field.
    if "expand" in patterns and _COLLAPSED_STATES & ({val} if val else states):
        return "expand"
    if (
        "select" in patterns
        and role in {"listitem", "tabitem", "treeitem", "menuitem", "radiobutton"}
        and "selected" not in states
    ):
        return "select"
    if "toggle" in patterns and role in {"checkbox", "switch"}:
        return "toggle"
    if "invoke" in patterns:
        return "invoke"
    if "increment" in patterns:
        return "increment"
    if "decrement" in patterns:
        return "decrement"
    if "range_value" in patterns:
        return "range_value"
    if "set_text" in patterns:
        return "set_text"
    return "click"


_SNAP_ROLES: frozenset[str] = frozenset({
    "button",
    "menuitem",
    "tabitem",
    "splitbutton",
    "checkbox",
    "radiobutton",
    "combobox",
    "listitem",
    "edit",
    "hyperlink",
    "link",
})
_UMLAUT_FOLD = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
_MAX_SCORED_LABEL_CHARS = 200
_MAX_CANDIDATE_TITLE_CHARS = 80
_MIN_FUZZY_LABEL_RATIO = 0.6
_ELEMENT_ID_RE = re.compile(r"([a-z]*)(\d+)")


def _has_destructive_label(el: dict) -> bool:
    """True when a control's own label names a destructive or window-closing action."""
    # Imported lazily: local_fast_router imports this module.
    from .local_fast_router import _DESTRUCTIVE_RE

    text = f"{el.get('title') or ''} {el.get('description') or ''}".lower()
    return bool(_DESTRUCTIVE_RE.search(text)) or any(
        token in _NEVER_DISAMBIGUATE_TITLES for token in re.findall(r"\w+", text)
    )


def _is_interactive_control(el: dict) -> bool:
    """True when a click inside this element's box is meant for the element itself."""
    role = _normalize_ui_role(el.get("role"))
    if role in _SNAP_ROLES or _ui_role_score(el) > 0:
        return True
    # Unlisted roles (DataItem, ToggleButton, ...) count once UIA offers an action on them.
    # Passive roles never do: a browser Document has a value but contains every button.
    return role not in _UI_ROLE_PRIORITY and _actionable_pattern_count(el) > 0


def _compact_uia_element(el: dict) -> dict:
    """Describe one control as ``{id, title, role, box}``; never exposes its value."""
    title = " ".join(str(el.get("title") or el.get("description") or "").split())
    rect = _element_box_rect(el)
    return {
        "id": str(el.get("id") or "").strip().removeprefix("#"),
        "title": title[:_MAX_CANDIDATE_TITLE_CHARS],
        "role": str(el.get("role") or ""),
        "box": [round(value) for value in rect] if rect is not None else None,
    }


def _snap_point_to_uia(
    x: int,
    y: int,
    elements: list[dict],
    *,
    max_box_w: int = 260,
    max_box_h: int = 120,
    margin_px: int = 8,
) -> tuple[int, int, dict | None]:
    """Snap a vision hit to the center of the compact interactive control it landed on.

    The smallest interactive control containing the point wins; only a point
    outside all of them moves to the nearest one within ``margin_px``. A point
    on a control that must not be snapped (disabled, password, oversized or
    another role) stays untouched instead of jumping to a neighbour, and a near
    miss never becomes a hit on a destructive control.
    """
    inside: list[tuple[float, bool, dict]] = []
    nearby: list[tuple[float, float, dict]] = []
    for el in elements or []:
        if not isinstance(el, dict) or el.get("occluded") is True:
            continue
        rect = _element_box_rect(el)
        if rect is None or not _is_interactive_control(el):
            continue
        left, top, width, height = rect
        snappable = (
            _normalize_ui_role(el.get("role")) in _SNAP_ROLES
            and width <= max_box_w
            and height <= max_box_h
            and el.get("enabled") is not False
            and not el.get("is_password")
        )
        distance = math.hypot(
            max(left - x, 0.0, x - (left + width)),
            max(top - y, 0.0, y - (top + height)),
        )
        if distance == 0:
            inside.append((width * height, snappable, el))
        elif distance <= margin_px and snappable and not _has_destructive_label(el):
            nearby.append((distance, width * height, el))
    if inside:
        _area, snappable, matched = min(inside, key=lambda item: item[0])
        if not snappable:
            return x, y, None
    elif nearby:
        _distance, _area, matched = min(nearby, key=lambda item: item[:2])
    else:
        return x, y, None
    rect = _element_box_rect(matched)
    if _is_split_control(matched):
        return *_split_primary_point(rect), matched
    left, top, width, height = rect
    return round(left + width / 2.0), round(top + height / 2.0), matched


def _fold_label(text: object) -> str:
    """Lowercase, fold umlauts (``ä`` -> ``ae``) and drop punctuation for comparison."""
    folded = str(text or "")[:_MAX_SCORED_LABEL_CHARS].lower().translate(_UMLAUT_FOLD)
    return " ".join(re.findall(r"[^\W_]+", folded))


# English and German names of the same ribbon, menu or toolbar command. To teach `point`
# another command, add a group or a name. Never list a destructive command, nor a name
# that is one elsewhere: German Office also calls redo "Wiederherstellen" (restore).
_UI_LABEL_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("bold", "fett"),
    ("italic", "kursiv"),
    ("underline", "unterstrichen", "unterstreichen"),
    ("center", "align center", "zentriert", "zentrieren"),
    ("align left", "linksbündig", "linksbündig ausrichten"),
    ("align right", "rechtsbündig", "rechtsbündig ausrichten"),
    ("save", "speichern"),
    ("undo", "rückgängig", "rückgängig machen"),
    ("redo", "wiederholen"),
    ("brush", "brushes", "pinsel"),
    ("pencil", "bleistift"),
    ("eraser", "radierer"),
    ("fill", "fill with color", "füllen", "mit farbe füllen"),
    ("crop", "zuschneiden"),
    ("copy", "kopieren"),
    ("paste", "einfügen"),
    ("find", "search", "suchen"),
    ("replace", "ersetzen"),
)
_UI_LABEL_ALIASES: dict[str, frozenset[str]] = {
    _fold_label(name): frozenset(map(_fold_label, group))
    for group in _UI_LABEL_ALIAS_GROUPS
    for name in group
}
# Aliases name commands. Other controls can share the title of one: the German Office tab
# "Einfügen" means Insert, while the button "Einfügen" means Paste.
_ALIAS_TARGET_ROLES: frozenset[str] = frozenset({
    "button",
    "splitbutton",
    "togglebutton",
    "radiobutton",
    "checkbox",
    "menuitem",
    "listitem",
})
_MIN_FOLDED_LABEL_CHARS = 3  # folding drops punctuation: "C++" must not match "C"

# Only verbs that mean one plain left click. "Close", "check" or "double-click" ask for
# something else than a click on the named control.
_POINT_CLICK_RE = re.compile(
    r"(?:please\s+|bitte\s+)?(?:left[-\s])?"
    r"(?P<verb>click|tap|press|hit|select|choose|open|activate|toggle|"
    r"klicken?|klick|tippe|drücken?|druecken?|wähle|waehle|öffne|oeffne|aktiviere)"
    r"(?:\s+(?:on|auf))?\s+(?P<target>.+?)[\s.!]*",
    re.IGNORECASE,
)
_POINT_QUOTED_RE = re.compile(r"\"[^\"]*\"|'[^']*'")
_POINT_ARTICLES: frozenset[str] = frozenset({
    "the", "a", "an", "das", "die", "der", "den", "dem", "im", "in",
})
_POINT_CONTROL_NOUNS: frozenset[str] = frozenset({
    "button", "icon", "tool", "tab", "menu", "item", "option", "command", "link",
    "field", "box", "checkbox", "ribbon", "toolbar",
    "schaltfläche", "schaltflaeche", "knopf", "symbol", "werkzeug", "registerkarte",
    "reiter", "menü", "menue", "menüpunkt", "eintrag", "befehl", "feld", "menüband",
    "symbolleiste",
})
# Unquoted, these describe how a target looks: "the red button" is for the grounder.
_POINT_COLOR_WORDS: frozenset[str] = frozenset({
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
    "white", "gray", "grey", "color", "colour", "swatch",
    "rot", "rote", "rotes", "gelb", "gelbe", "grün", "gruen", "grüne", "blau", "blaue",
    "lila", "rosa", "braun", "braune", "schwarz", "schwarze", "weiß", "weiss", "grau",
    "farbe", "farbfeld",
})
_POINT_MENU_WORDS: frozenset[str] = frozenset({
    "open", "öffne", "oeffne", "menu", "menü", "menue",
})
# Bare labels (without an explicit "click " verb) stay out of UIA-first when
# they look like non-click gestures, spatial relations, or multi-step phrases.
_POINT_BARE_BLOCKED_WORDS: frozenset[str] = frozenset({
    "drag", "ziehen", "ziehe", "scroll", "scrollen", "hover", "move", "bewege",
    "double", "doubleclick", "doppel", "doppelklick", "right", "rightclick",
    "rechts", "rechtsklick", "hold", "halte", "release", "draw", "zeichne",
    "paint", "type", "enter", "close", "schließe", "schliesse", "check",
    "uncheck", "resize", "swipe", "pinch", "zoom", "drop",
    "next", "near", "beside", "above", "below", "under", "over", "between",
    "inside", "outside", "from", "to", "into", "onto", "then", "and", "und",
    "dann", "neben", "über", "ueber", "unter", "zwischen", "links", "oben",
    "unten", "vor", "hinter", "nach", "von", "mit", "with", "at", "by", "on",
    "top", "bottom", "left", "center", "middle", "corner",
})
_POINT_BARE_MAX_WORDS = 4


def _bare_point_target(cleaned: str) -> str | None:
    """Return a clean bare control label (e.g. ``"Speichern"``), or None if unsafe."""
    if not cleaned or any(sep in cleaned for sep in (",", ";", "->", "=>")):
        return None
    target = cleaned.rstrip(" .!").strip()
    if not target or not any(ch.isalpha() for ch in target):
        return None
    words = target.split()
    if len(words) > _POINT_BARE_MAX_WORDS:
        return None
    unquoted = _POINT_QUOTED_RE.sub(" ", target)
    tokens = re.findall(r"[a-zA-ZäöüÄÖÜß]+", unquoted.lower())
    if any(tok in _POINT_BARE_BLOCKED_WORDS for tok in tokens):
        return None
    return target


def _point_labels(instruction: str) -> list[str]:
    """Return the control labels a plain click instruction may name, most literal first.

    Accepts both explicit click phrases (``"click Save"``) and short bare control
    labels (``"Speichern"``, ``"Save button"``). Anything beyond one plain click
    yields no label and stays with the visual lanes: other gestures, several
    steps, positions ("next to ...") and appearances.
    """
    cleaned = " ".join(str(instruction).split())
    match = _POINT_CLICK_RE.fullmatch(cleaned)
    if match is not None:
        target = match["target"]
    else:
        bare = _bare_point_target(cleaned)
        if bare is None:
            return []
        target = bare
    quoted = _POINT_QUOTED_RE.findall(target)
    if quoted:
        other_words = re.findall(r"\w+", _POINT_QUOTED_RE.sub(" ", target).lower())
        if len(quoted) > 1 or not _POINT_ARTICLES | _POINT_CONTROL_NOUNS >= set(other_words):
            return []
        return [quoted[0][1:-1].strip()]
    words = target.split()
    while len(words) > 1 and words[0].lower() in _POINT_ARTICLES:
        words.pop(0)
    labels = [" ".join(words)]
    while len(words) > 1 and words[0].lower() in _POINT_CONTROL_NOUNS:
        words.pop(0)
    while len(words) > 1 and words[-1].lower() in _POINT_CONTROL_NOUNS:
        words.pop()
    if _POINT_COLOR_WORDS.issuperset(word.lower() for word in words):
        return []
    if len(words) < len(labels[0].split()):
        labels.append(" ".join(words))
    return labels


def _match_point_label(label: str, controls: list[dict]) -> list[dict]:
    """Return the controls called ``label``: literally, or by spelling and alias.

    A destructive control matches its literal name only.
    """
    literal = " ".join(label.lower().split())
    matches = [
        el
        for el in controls
        if literal
        in (
            " ".join(str(el.get("title") or "").lower().split()),
            " ".join(str(el.get("description") or "").lower().split()),
        )
    ]
    folded = _fold_label(label)
    if not matches and len(folded) >= _MIN_FOLDED_LABEL_CHARS:
        aliases = _UI_LABEL_ALIASES.get(folded, frozenset())
        for el in controls:
            title = _fold_label(el.get("title"))
            is_alias = (
                title in aliases and _normalize_ui_role(el.get("role")) in _ALIAS_TARGET_ROLES
            )
            if (title == folded or is_alias) and not _has_destructive_label(el):
                matches.append(el)
    return _drop_redundant_wrapper_candidates(matches)


def _label_similarity(needle: str, label: str) -> float:
    """Score two folded labels in 0..1 by equality, containment, shared words and typos."""
    if not needle or not label:
        return 0.0
    if needle == label:
        return 1.0
    shorter, longer = sorted((needle, label), key=len)
    score = 0.0
    if len(shorter) >= 3 and shorter in longer:
        score = 0.7 + 0.25 * len(shorter) / len(longer)
    label_tokens = label.split()
    needle_tokens = needle.split()
    shared = 0
    for token in needle_tokens:
        if any(
            token == other
            or (min(len(token), len(other)) >= 4 and (token in other or other in token))
            for other in label_tokens
        ):
            shared += 1
    score = max(score, 0.7 * shared / len(needle_tokens))
    matcher = SequenceMatcher(None, needle, label)
    if matcher.quick_ratio() >= _MIN_FUZZY_LABEL_RATIO:
        ratio = matcher.ratio()
        if ratio >= _MIN_FUZZY_LABEL_RATIO:
            score = max(score, 0.7 * ratio)
    return score


def _element_id_similarity(needle: str, element_id: object) -> float:
    """Rank runtime ids such as ``e12`` by numeric distance; they carry no label."""
    wanted = _ELEMENT_ID_RE.fullmatch(needle.strip().lower().removeprefix("#"))
    actual = _ELEMENT_ID_RE.fullmatch(str(element_id or "").strip().lower().removeprefix("#"))
    if wanted is None or actual is None or wanted.group(1) != actual.group(1):
        return 0.0
    return 1.0 / (1 + abs(int(wanted.group(2)) - int(actual.group(2))))


def _top_uia_candidates(needle: str, elements: list[dict], limit: int = 5) -> list[dict]:
    """Return up to ``limit`` controls most similar to ``needle`` as compact dicts.

    Controls without any similarity are left out, so the list can be empty.
    """
    folded_needle = _fold_label(needle)
    ranked: list[tuple[float, bool, bool, int, dict]] = []
    for index, el in enumerate(elements or []):
        if not isinstance(el, dict):
            continue
        fields = ["title", "description"]
        if not el.get("is_password"):
            fields.append("value")
        score = max(
            _element_id_similarity(needle, el.get("id")),
            *(_label_similarity(folded_needle, _fold_label(el.get(name))) for name in fields),
        )
        if score <= 0.0:
            continue
        unusable = el.get("occluded") is True or el.get("enabled") is False
        ranked.append((-score, unusable, _ui_role_score(el) == 0, index, el))
    ranked.sort(key=lambda item: item[:4])
    return [_compact_uia_element(item[-1]) for item in ranked[: max(0, limit)]]


def _candidates_hint(candidates: list[dict]) -> str:
    """Render candidates into the failure hint, the only part every caller forwards."""
    parts: list[str] = []
    for candidate in candidates:
        part = f"{candidate['role']} \"{candidate['title']}\""
        if candidate["id"]:
            part = f"ui#{candidate['id']} {part}"
        if candidate["box"]:
            part = f"{part} {candidate['box']}"
        parts.append(part)
    return f"Closest UIA controls: {'; '.join(parts)}. Retry with one of these titles or ui#ids."


@dataclass
class SemanticLookup:
    point: tuple[int, int] | None
    reason_code: str | None = None
    detail: str = ""
    hint: str | None = None
    ui_snapshot: object | None = None
    already_selected: bool = False
    element: dict | None = None
    uia_action: str | None = None
    ax_state_id: str | None = None
    ax_root_hwnd: object | None = None
    # UIA elements this lookup searched, kept so later steps need no extra tree walk.
    elements: list[dict] = field(default_factory=list)
    # Extra keys describing how the point was found, merged into each attempt entry.
    attempt_meta: dict = field(default_factory=dict)

    def failure(self, strategy: str) -> ActionFailure:
        detail = self.detail or f"{strategy} could not resolve the target"
        return action_failure(self.reason_code or "not_found", detail, hint=self.hint)


def _ui_snapshot_of(elements: list[dict] | None) -> tuple | None:
    if not elements:
        return None
    return tuple(
        (
            str(e.get("id") or ""),
            str(e.get("role") or ""),
            str(e.get("title") or ""),
            str(e.get("value") or ""),
            " ".join(sorted(_control_states(e))),
        )
        for e in elements
        if isinstance(e, dict)
    )


def _within_frame(point: tuple[int, int], frame) -> bool:
    if frame is None:
        return True
    try:
        x, y = point
        return 0 <= x < int(frame.width) and 0 <= y < int(frame.height)
    except Exception:
        return True


def _capture_point(parts: list[str]) -> tuple[int, int] | None:
    if len(parts) >= 3 and parts[0] in ("click", "double"):
        try:
            return int(parts[1]), int(parts[2])
        except ValueError:
            return None
    return None


async def _locate_via_grounder_lookup(session, label: str) -> SemanticLookup:
    """Ask the local 1-shot grounder (Deixis-0.8B / Holo) for (x, y) without dispatching."""
    pointer = session.pointer()
    if pointer is None:
        return SemanticLookup(None, "not_found", "ground lane not configured")
    ground = getattr(pointer, "ground", pointer)
    if not callable(getattr(ground, "point", None)):
        return SemanticLookup(None, "not_found", "ground lane not configured")
    found: list[tuple[int, int]] = []

    async def _capture(line: str) -> bool:
        point = _capture_point(line.split())
        if point is None:
            return False
        found.append(point)
        return True

    try:
        res = await ground.point(
            f'Click "{label}"',
            frames=session.ring,
            dispatch=_capture,
        )
    except Exception as exc:
        return SemanticLookup(None, "error", f"ground: {type(exc).__name__}")
    if getattr(res, "status", None) == "done" and found:
        return SemanticLookup(found[0])
    failure = classify_point_failure(
        str(getattr(res, "status", "error")), str(getattr(res, "detail", ""))
    )
    return SemanticLookup(None, failure.reason_code, failure.detail, failure.hint)


async def _locate_via_grounder(session, label: str) -> tuple[int, int] | None:
    return (await _locate_via_grounder_lookup(session, label)).point


async def _locate_via_dexter_lookup(session, label: str) -> SemanticLookup:
    """Ask the Dexter servo lane for its click line without dispatching it."""
    pointer = session.pointer()
    if pointer is None:
        return SemanticLookup(None, "not_found", "dexter lane not configured")
    dexter = getattr(pointer, "dexter", None)
    if dexter is None and str(getattr(pointer, "name", "")).lower() == "dexter":
        dexter = pointer
    if dexter is None or not callable(getattr(dexter, "point", None)):
        return SemanticLookup(None, "not_found", "dexter lane not configured")
    found: list[tuple[int, int]] = []

    async def _capture(line: str) -> bool:
        point = _capture_point(line.split())
        if point is None:
            return False
        found.append(point)
        return True

    method = dexter.point
    instruction = f'Click "{label}"'
    try:
        try:
            params = inspect.signature(method).parameters
            variadic = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if variadic or "stop_after_press" in params:
                res = await method(
                    instruction,
                    frames=session.ring,
                    dispatch=_capture,
                    stop_after_press=True,
                )
            else:
                res = await method(instruction, frames=session.ring, dispatch=_capture)
        except (TypeError, ValueError):
            res = await method(instruction, frames=session.ring, dispatch=_capture)
    except Exception as exc:
        return SemanticLookup(None, "error", f"dexter: {type(exc).__name__}")
    if getattr(res, "status", None) in ("done", "pressed") and found:
        return SemanticLookup(found[0])
    failure = classify_point_failure(
        str(getattr(res, "status", "error")), str(getattr(res, "detail", ""))
    )
    return SemanticLookup(None, failure.reason_code, failure.detail, failure.hint)


_OCR_TOKEN_PUNCTUATION = ".,;:!?()[]{}<>\"'«»„“”‚‘’…-–—/\\|"


def _normalize_ocr_token(text: object) -> str:
    return str(text or "").strip().strip(_OCR_TOKEN_PUNCTUATION).lower()


def _ocr_word_match_center(line: dict, needle: str) -> tuple[int, int] | None:
    """Return exact union-box center for a word/phrase in ``line['words']``."""
    words = line.get("words")
    if not isinstance(words, list) or not words:
        return None
    needle_tokens = [
        token
        for token in (_normalize_ocr_token(part) for part in needle.split())
        if token
    ]
    if not needle_tokens:
        return None
    parsed: list[tuple[str, float, float, float, float]] = []
    for word in words:
        if not isinstance(word, dict):
            continue
        token = _normalize_ocr_token(word.get("text"))
        if not token:
            continue
        x = _finite_float(word.get("x"))
        y = _finite_float(word.get("y"))
        w = _finite_float(word.get("w"))
        h = _finite_float(word.get("h"))
        if x is None or y is None or w is None or h is None:
            continue
        parsed.append((token, x, y, w, h))
    span = len(needle_tokens)
    if len(parsed) < span:
        return None
    for start in range(0, len(parsed) - span + 1):
        window = parsed[start : start + span]
        if [entry[0] for entry in window] != needle_tokens:
            continue
        min_x = min(entry[1] for entry in window)
        min_y = min(entry[2] for entry in window)
        max_x = max(entry[1] + entry[3] for entry in window)
        max_y = max(entry[2] + entry[4] for entry in window)
        if max_x <= min_x or max_y <= min_y:
            continue
        return round((min_x + max_x) / 2.0), round((min_y + max_y) / 2.0)
    return None


def _ocr_match_center(line: dict, needle: str) -> tuple[int, int] | None:
    """Resolve the click center of ``needle`` within a potentially multi-word OCR line."""
    try:
        x, y = float(line.get("x", 0)), float(line.get("y", 0))
        w, h = float(line.get("w", 0)), float(line.get("h", 0))
    except (TypeError, ValueError):
        return None
    word_center = _ocr_word_match_center(line, needle)
    if word_center is not None:
        return word_center
    text = str(line.get("text") or "")
    low = needle.strip().lower()
    if low and len(text) > len(low) and w > 0:
        idx = text.lower().find(low)
        if idx >= 0:
            mid_frac = (idx + len(low) / 2.0) / float(len(text))
            return round(x + w * mid_frac), round(y + h / 2.0)
    return round(x + w / 2.0), round(y + h / 2.0)


async def _ocr_center_lookup(session, needle: str) -> SemanticLookup:
    res = await session.ocr_query(query=needle)
    low = needle.strip().lower()
    matches = [
        line
        for line in ((res or {}).get("lines") or [])
        if isinstance(line, dict) and low in str(line.get("text", "")).lower()
    ]
    if not matches:
        return SemanticLookup(None, "not_found", f"no OCR text contains {needle!r}")
    if len(matches) > 1:
        return SemanticLookup(None, "ambiguous", f"{len(matches)} OCR lines contain {needle!r}")
    point = _ocr_match_center(matches[0], needle)
    if point is None:
        return SemanticLookup(None, "ambiguous", f"OCR line for {needle!r} has no usable center")
    return SemanticLookup(point)


async def _ocr_center(session, needle: str) -> tuple[int, int] | None:
    return (await _ocr_center_lookup(session, needle)).point


def _semantic_strategies(target_value: Target) -> list[str]:
    # Try zero-GPU local strategies (UIA, OCR) and the already-resident
    # lightweight grounder (Deixis-0.8B) before waking Dexter, so one-shot
    # semantic clicks never thrash the single-resident GPU slot.
    if target_value.kind == "ui_id":
        # Raw numeric ids are bound to one UIA snapshot; never search OCR or
        # grounder text for the literal id.
        return ["uia"]
    if target_value.kind == "ui":
        return ["uia", "ocr", "ground", "dexter"]
    if target_value.kind == "text":
        return ["ocr", "uia", "ground", "dexter"]
    return []


def _is_duplicate_click_point(
    point: tuple[int, int],
    prior_points: list[tuple[int, int]],
    radius_px: int = 12,
) -> bool:
    """Return True when ``point`` lies within ``radius_px`` of an earlier click."""
    x, y = point
    limit = radius_px * radius_px
    for prior_x, prior_y in prior_points:
        dx = x - prior_x
        dy = y - prior_y
        if dx * dx + dy * dy <= limit:
            return True
    return False


def _coerce_ax_query_result(
    raw, session=None
) -> tuple[list[dict], str | None, object | None]:
    """Normalize list/dict ax_query results and recover state-binding metadata."""
    elements: list[dict] = []
    state_id: str | None = None
    root_hwnd = None
    if isinstance(raw, dict):
        raw_elements = raw.get("elements")
        if isinstance(raw_elements, list):
            elements = [e for e in raw_elements if isinstance(e, dict)]
        raw_state = raw.get("state_id")
        if isinstance(raw_state, str) and raw_state.strip():
            state_id = raw_state.strip()
        root_hwnd = raw.get("root_hwnd")
    elif isinstance(raw, (list, tuple)):
        elements = [e for e in raw if isinstance(e, dict)]
    if state_id is None and session is not None:
        session_state = getattr(session, "_last_ax_state_id", None)
        if isinstance(session_state, str) and session_state.strip():
            state_id = session_state.strip()
    if session is not None and state_id is not None:
        try:
            session._last_ax_state_id = state_id
        except Exception:
            pass
    if root_hwnd is None and session is not None:
        root_hwnd = getattr(session, "_last_ax_root_hwnd", None)
    return elements, state_id, root_hwnd


async def _query_uia_state(
    session, *, fresh: bool = False
) -> tuple[list[dict], str | None, object | None]:
    if fresh:
        try:
            raw = await session.ax_query(fresh=True)
        except TypeError:
            # Minimal test doubles may still define ax_query() without kwargs.
            raw = await session.ax_query()
    else:
        raw = await session.ax_query()
    return _coerce_ax_query_result(raw, session)


async def _query_uia_elements(session, *, fresh: bool = False) -> list[dict]:
    elements, _state_id, _root_hwnd = await _query_uia_state(session, fresh=fresh)
    return elements or []


def _uia_lookup_from_elements(
    target_value: Target,
    elements: list[dict],
    frame,
    *,
    state_id: str | None = None,
    root_hwnd: object | None = None,
) -> SemanticLookup:
    target_id = target_value.value if target_value.kind == "ui_id" else None
    el, reason, detail = _match_ui_detailed(
        elements,
        "" if target_id else target_value.value,
        target_id=target_id,
        frame_h=_frame_height(frame),
    )
    if el is None:
        return SemanticLookup(
            None,
            reason or "not_found",
            detail,
            elements=elements,
            ax_state_id=state_id,
            ax_root_hwnd=root_hwnd,
        )
    point = _click_point(el)
    if point is None:
        return SemanticLookup(
            None, "ambiguous", "UIA element has no usable center", elements=elements
        )
    if not _within_frame(point, frame):
        return SemanticLookup(
            None,
            "offscreen",
            f"UIA element at {point[0]},{point[1]} is outside the {frame.width}x{frame.height} frame",
            elements=elements,
        )
    return SemanticLookup(
        point,
        ui_snapshot=_ui_snapshot_of(elements),
        already_selected="selected" in _control_states(el),
        element=el,
        uia_action=smart_uia_action_for_element(el),
        ax_state_id=state_id,
        ax_root_hwnd=root_hwnd,
        elements=elements,
    )


def _uia_point_line(instruction: str, elements: list[dict], frame) -> str | None:
    """Return the ``click ui:"..."`` line for a `point` instruction naming one control.

    None hands the instruction to the visual lanes: it is no plain click on a label, or
    not exactly one usable control has that name. The line carries the control's own
    title, so the safety gate sees what is clicked.
    """
    controls = [
        el
        for el in elements
        if _is_interactive_control(el)
        and el.get("enabled") is not False
        and el.get("occluded") is not True
    ]
    for label in _point_labels(instruction):
        matches = _match_point_label(label, controls)
        if matches:
            break
    else:
        return None
    if len(matches) > 1 or matches[0].get("is_password"):
        return None
    matched = matches[0]
    words = set(re.findall(r"\w+", _POINT_QUOTED_RE.sub(" ", instruction).lower()))
    if _is_split_control(matched) and words & _POINT_MENU_WORDS:
        return None  # "open the brushes menu" means the arrow, not the main function
    name = str(matched.get("title") or matched.get("description") or "").strip()
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    line = f'click ui:"{escaped}"'
    parsed = parse_line(line)
    target_value = parsed.args.get("target") if isinstance(parsed, Command) else None
    if not isinstance(target_value, Target) or target_value.kind != "ui":
        return None
    # The line is resolved again when it runs and must reach this very control.
    lookup = _uia_lookup_from_elements(target_value, elements, frame)
    return line if lookup.point is not None and lookup.element is matched else None


def _recover_fuzzy_uia_lookup(
    target_value: Target, lookup: SemanticLookup, frame
) -> SemanticLookup | None:
    """Resolve a paraphrased ``ui:"..."`` label with the zero-LLM fast router.

    Runs only after a definitive UIA miss, on the elements already queried, and
    keeps the router's destructive/password/top-1-margin guards. The control is
    looked up again by its id, so its own label is checked once more.
    """
    if target_value.kind != "ui" or lookup.reason_code != "not_found" or not lookup.elements:
        return None
    # Imported lazily: local_fast_router imports this module.
    from .local_fast_router import try_fast_route

    match = try_fast_route(f"click {target_value.value}", lookup.elements)
    if match is None or len(match.lines) != 1:
        return None
    routed = parse_line(match.lines[0])
    routed_target = routed.args.get("target") if isinstance(routed, Command) else None
    if not isinstance(routed_target, Target) or routed_target.kind != "ui_id":
        return None
    recovered = _uia_lookup_from_elements(
        routed_target,
        lookup.elements,
        frame,
        state_id=lookup.ax_state_id,
        root_hwnd=lookup.ax_root_hwnd,
    )
    if recovered.point is None or _has_destructive_label(recovered.element):
        return None
    recovered.attempt_meta = {"fuzzy_uia": _compact_uia_element(recovered.element)}
    return recovered


def _snap_vision_lookup(
    lookup: SemanticLookup, elements: list[dict], frame
) -> SemanticLookup:
    """Move a grounder/Dexter hit onto the UIA control under it, if there is one."""
    if lookup.point is None:
        return lookup
    x, y = lookup.point
    snap_x, snap_y, matched = _snap_point_to_uia(x, y, elements)
    if matched is None or not _within_frame((snap_x, snap_y), frame):
        return lookup
    return replace(
        lookup,
        point=(snap_x, snap_y),
        attempt_meta={
            "snapped_uia": {**_compact_uia_element(matched), "from": [x, y], "to": [snap_x, snap_y]}
        },
    )


def _session_now(session) -> float:
    clock = getattr(session, "clock", None)
    now = getattr(clock, "now", None)
    if callable(now):
        try:
            return float(now())
        except Exception:
            pass
    return time.monotonic()


def _recent_mutating_activity(session, cmd) -> bool:
    acted = getattr(session, "acted", None)
    if not acted:
        return False
    now_fn = getattr(getattr(session, "clock", None), "now", None)
    if not callable(now_fn):
        return False
    try:
        now = float(now_fn())
    except Exception:
        return False
    for entry in acted:
        if not isinstance(entry, (tuple, list)) or not entry:
            continue
        try:
            t = float(entry[0])
        except (TypeError, ValueError):
            continue
        if 0.0 <= now - t <= MIDBATCH_UI_RECENT_ACTION_S:
            return True
    return False


async def _wait_midbatch_signal(
    session, ev_seq: int, frame_seq: int | None, timeout: float
) -> tuple[int, int | None]:
    """Wait for a pushed UI event, a changed frame, or the next poll slice."""
    ring = getattr(session, "ring", None)
    wait_ev = getattr(session, "wait_ui_event", None)
    tasks: dict[str, asyncio.Task] = {}
    if callable(wait_ev):
        tasks["event"] = asyncio.create_task(wait_ev(ev_seq, timeout))
    wait_for = getattr(ring, "wait_for", None) if ring is not None else None
    if callable(wait_for) and frame_seq is not None:
        tasks["frame"] = asyncio.create_task(
            wait_for(
                lambda f, prior=frame_seq: f.seq > prior
                and bool(getattr(f, "changed", False)),
                timeout,
            )
        )
    if not tasks:
        await asyncio.sleep(timeout)
        return ev_seq, frame_seq
    try:
        done, _pending = await asyncio.wait(
            set(tasks.values()), return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    event_task = tasks.get("event")
    if event_task is not None and event_task in done and not event_task.cancelled():
        try:
            new_seq = event_task.result()
        except Exception:
            new_seq = ev_seq
        if isinstance(new_seq, int) and new_seq != ev_seq:
            ev_seq = new_seq
    frame_task = tasks.get("frame")
    if frame_task is not None and frame_task in done and not frame_task.cancelled():
        try:
            got = frame_task.result()
        except Exception:
            got = None
        if got is not None and ring is not None:
            ring_seq = getattr(ring, "seq", None)
            if isinstance(ring_seq, int):
                frame_seq = max(frame_seq or 0, ring_seq)
            else:
                frame_seq = getattr(got, "seq", frame_seq)
    return ev_seq, frame_seq


async def _lookup_uia_with_midbatch_wait(
    session,
    target_value: Target,
    frame,
    cmd=None,
    *,
    allow_wait: bool = True,
) -> SemanticLookup:
    """Resolve UIA, briefly waiting for a just-opened menu/dialog to populate.

    Only a not-found result after a recent mutating step waits; ambiguity,
    cold first steps, dry-run and scripted sessions keep the fast path.
    """
    ev_seq = getattr(session, "_ui_event_seq", 0)
    ring = getattr(session, "ring", None)
    frame_seq = getattr(ring, "seq", None) if ring is not None else None
    lookup = await _lookup_strategy(session, target_value, "uia", frame)
    if lookup.point is not None or not allow_wait:
        return lookup
    if getattr(session, "mode", None) == "dry-run":
        return lookup
    if (lookup.reason_code or "not_found") != "not_found":
        return lookup
    if not _recent_mutating_activity(session, cmd):
        return lookup
    deadline = _session_now(session) + MIDBATCH_UI_WAIT_S
    while True:
        remaining = deadline - _session_now(session)
        if remaining <= 0:
            return lookup
        ev_seq, frame_seq = await _wait_midbatch_signal(
            session, ev_seq, frame_seq, min(MIDBATCH_UI_POLL_S, remaining)
        )
        elements, state_id, root_hwnd = await _query_uia_state(session, fresh=True)
        lookup = _uia_lookup_from_elements(
            target_value,
            elements,
            frame,
            state_id=state_id,
            root_hwnd=root_hwnd,
        )
        if lookup.point is not None or (lookup.reason_code or "not_found") != "not_found":
            return lookup


async def _lookup_strategy(
    session, target_value: Target, strategy: str, frame
) -> SemanticLookup:
    if strategy == "uia":
        elements, state_id, root_hwnd = await _query_uia_state(session)
        return _uia_lookup_from_elements(
            target_value,
            elements,
            frame,
            state_id=state_id,
            root_hwnd=root_hwnd,
        )
    if strategy == "ocr":
        lookup = await _ocr_center_lookup(session, target_value.value)
        if lookup.point is not None and not _within_frame(lookup.point, frame):
            return SemanticLookup(
                None,
                "offscreen",
                f"OCR target at {lookup.point[0]},{lookup.point[1]} is outside the {frame.width}x{frame.height} frame",
            )
        return lookup
    if strategy == "dexter":
        lookup = await _locate_via_dexter_lookup(session, target_value.value)
        if lookup.point is not None and not _within_frame(lookup.point, frame):
            return SemanticLookup(
                None,
                "offscreen",
                f"Dexter target at {lookup.point[0]},{lookup.point[1]} is outside the frame",
            )
        return lookup
    if strategy == "ground":
        lookup = await _locate_via_grounder_lookup(session, target_value.value)
        if lookup.point is not None and not _within_frame(lookup.point, frame):
            return SemanticLookup(
                None,
                "offscreen",
                f"grounder target at {lookup.point[0]},{lookup.point[1]} is outside the frame",
            )
        return lookup
    return SemanticLookup(None, "not_found", f"unknown strategy {strategy!r}")


async def _resolve_semantic_lookup(session, target_value: Target, frame=None) -> SemanticLookup:
    if frame is None:
        try:
            frame = session.ring.newest()
        except Exception:
            frame = None
    last = SemanticLookup(None, "not_found", f"unsupported semantic target {target_value!r}")
    for strategy in _semantic_strategies(target_value):
        lookup = await _lookup_strategy(session, target_value, strategy, frame)
        if lookup.point is not None:
            return lookup
        last = lookup
    return last


async def _resolve_semantic(session, target_value) -> tuple[int, int] | None:
    """Self-healing semantic resolver: UIA -> OCR -> local grounder -> Dexter."""
    if not isinstance(target_value, Target):
        return None
    return (await _resolve_semantic_lookup(session, target_value)).point


async def _ui_snapshot_reader(session):
    existing = getattr(session, "_pointer_ui_snapshot", None)
    if callable(existing):
        return existing

    async def snap(fresh: bool = False):
        try:
            raw = await session.ax_query(fresh=fresh)
        except Exception:
            return None
        elements, _state_id, _root_hwnd = _coerce_ax_query_result(raw, session)
        return _ui_snapshot_of(elements)

    return snap


def _extract_ocr_indexed_seq(ocr_res) -> int | None:
    """Return the frame sequence an OCR response was indexed from, if reported."""
    if not isinstance(ocr_res, dict):
        return None
    value = ocr_res.get("indexed_seq")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _session_supports_ocr_polling(session) -> bool:
    """False when the session has no OCR transport, so re-polling cannot help."""
    caps = getattr(session, "capabilities", None)
    if caps is None:
        return True
    try:
        return "ocr.query" in caps
    except TypeError:
        return True


async def _ocr_expect_match(session, target_value: Target) -> tuple[bool, int | None]:
    needle = target_value.value.strip().lower()
    if not needle:
        return False, None
    res = await session.ocr_query(query=target_value.value)
    matched = any(
        needle in str(line.get("text", "")).lower()
        for line in ((res or {}).get("lines") or [])
        if isinstance(line, dict)
    )
    return matched, _extract_ocr_indexed_seq(res)


async def _expect_matches(session, target_value, *, ocr: bool = True, visual: bool = True) -> bool:
    if not isinstance(target_value, Target):
        return False
    needle = target_value.value.strip().lower()
    if not needle:
        return False
    if target_value.kind in ("ui", "ui_id"):
        elements, _state_id, _root_hwnd = await _query_uia_state(session)
        if target_value.kind == "ui_id":
            return _match_ui(elements, "", target_id=target_value.value) is not None
        frame = None
        try:
            frame = session.ring.newest()
        except Exception:
            frame = None
        return _match_ui(elements, needle, frame_h=_frame_height(frame)) is not None
    if target_value.kind == "text":
        if not ocr:
            return False  # an unchanged frame cannot read differently
        matched, _indexed_seq = await _ocr_expect_match(session, target_value)
        return matched
    if target_value.kind == "window":
        # Ignore closing/hiding events so dismissing a window never falsely
        # satisfies `expect window:"..."`.
        closing_kinds = {"window_hide", "window_destroy", "dialog_end"}
        for event in reversed(session.recent_events):
            if str(event.get("kind") or "").lower() in closing_kinds:
                continue
            if needle in str(event.get("title") or "").lower():
                return True
        windows = await session.window_list()
        return any(needle in str(w.get("title") or "").lower() for w in windows if isinstance(w, dict))
    if target_value.kind == "visual":
        if not visual:
            return False  # an unchanged frame evaluates identically
        ok, _error, _detail = await _visual_expect_match(session, target_value.value)
        return ok
    return False


async def _visual_expect_match(session, assertion: str) -> tuple[bool, str | None, str | None]:
    """Evaluate a visual assertion; return (matched, setup_error, detail)."""
    verify_fn = getattr(session, "verify_visual_assertion", None)
    if not callable(verify_fn):
        return False, "visual verifier is not configured", None
    res = await verify_fn(assertion)
    if not isinstance(res, dict):
        return False, "visual verifier returned an invalid result", None
    if res.get("ok") is True:
        return True, None, None
    if res.get("available") is False:
        reason = str(res.get("reason") or "")
        if reason == "verifier_not_configured":
            return False, "visual verifier is not configured", None
        if reason == "no_frame":
            return False, "no captured frame is available for the visual verifier", None
        return False, "visual verifier is unavailable (request failed)", None
    failed_claims = res.get("failed")
    if isinstance(failed_claims, list) and failed_claims:
        parts = [
            f"{item.get('assertion')!r} (prob={item.get('prob')})"
            for item in failed_claims
            if isinstance(item, dict)
        ]
        if parts:
            return False, None, "failed visual claims: " + ", ".join(parts)
    prob = res.get("prob")
    threshold = res.get("threshold")
    if prob is not None and threshold is not None:
        return False, None, f"visual assertion prob={prob} < threshold={threshold}"
    return False, None, None


async def _wait_expect_outcome_detailed(
    session, cmd: Command
) -> tuple[bool, str | None, str | None]:
    target_value = cmd.args.get("target")
    timeout_ms = int(cmd.args.get("timeout_ms") or 0) or 2000
    deadline = session.clock.now() + timeout_ms / 1000.0
    seen = None
    ev_seq = getattr(session, "_ui_event_seq", 0)
    last_detail: str | None = None
    is_text = isinstance(target_value, Target) and target_value.kind == "text"
    ocr_rechecks = _session_supports_ocr_polling(session)
    text_last_seq = None
    text_last_at: float | None = None
    text_cooldown_s = 0.0
    while True:
        frame = session.ring.newest()
        seq = frame.seq if frame is not None else None
        # The UIA and window probes always run; the OCR probe only for a
        # frame this loop has not read, since an unchanged screen reads the
        # same. An OCR response that reports a stale indexed_seq, or an older
        # client that cannot report one, keeps a static frame eligible for
        # bounded re-checks. The deadline is unchanged, so nothing fails earlier.
        if is_text:
            now = session.clock.now()
            due = (
                text_last_seq != seq
                or text_last_at is None
                or now - text_last_at >= text_cooldown_s
            )
            matched = False
            if due:
                matched, indexed_seq = await _ocr_expect_match(session, target_value)
                if not matched:
                    text_last_seq = seq
                    text_last_at = session.clock.now()
                    if seq is None:
                        text_cooldown_s = 0.0
                    elif not ocr_rechecks:
                        text_cooldown_s = math.inf
                    elif indexed_seq is not None and indexed_seq < seq:
                        text_cooldown_s = EXPECT_OCR_STALE_COOLDOWN_S
                    elif indexed_seq is None:
                        text_cooldown_s = EXPECT_OCR_UNINDEXED_COOLDOWN_S
                    else:
                        text_cooldown_s = math.inf
        else:
            frame_fresh = seq is None or seq != seen
            if isinstance(target_value, Target) and target_value.kind == "visual":
                if frame_fresh:
                    matched, error, detail = await _visual_expect_match(
                        session, target_value.value
                    )
                    if detail:
                        last_detail = detail
                    if error:
                        return False, error, last_detail
                else:
                    matched = False
            else:
                matched = await _expect_matches(
                    session, target_value, ocr=frame_fresh, visual=frame_fresh
                )
        if matched:
            return True, None, None
        if not is_text:
            seen = seq
        remaining = deadline - session.clock.now()
        if remaining <= 0:
            return False, None, last_detail
        wait_ev = getattr(session, "wait_ui_event", None)
        if callable(wait_ev):
            ev_seq = await wait_ev(ev_seq, min(0.06, remaining))
        else:
            await asyncio.sleep(min(0.06, remaining))


async def _wait_expect_outcome(session, cmd: Command) -> tuple[bool, str | None]:
    ok, error, _detail = await _wait_expect_outcome_detailed(session, cmd)
    return ok, error


async def _wait_expect(session, cmd: Command) -> bool:
    ok, _error, _detail = await _wait_expect_outcome_detailed(session, cmd)
    return ok


def stale(cmd, frame, latest, now):
    point = target(cmd, frame)
    if not point or latest is frame or now - frame.t <= 1.5:
        return False
    if (frame.width, frame.height, frame.meta.get("display")) != (
        latest.width,
        latest.height,
        latest.meta.get("display"),
    ):
        return True
    if frame.jpeg == latest.jpeg:
        return False
    x, y = point["x"], point["y"]
    u, v = cmd.args.get("x2", x), cmd.args.get("y2", y)
    box = (min(x, u) - 8, min(y, v) - 8, max(x, u) + 9, max(y, v) + 9)
    fseq = getattr(frame, "seq", None)
    lseq = getattr(latest, "seq", None)
    if isinstance(fseq, int) and isinstance(lseq, int) and lseq == fseq + 1:
        changed = latest.meta.get("changed_rect")
        if isinstance(changed, (list, tuple)) and len(changed) == 4:
            cx, cy, cw, ch = changed
            if cw >= 0 and ch >= 0 and (
                cx + cw <= box[0] or box[2] <= cx or cy + ch <= box[1] or box[3] <= cy
            ):
                return False

    def pixels(f):
        with Image.open(BytesIO(f.jpeg), formats=["JPEG"]) as im:
            return im.crop(box).tobytes()

    return pixels(frame) != pixels(latest)


class WireGate(SafetyGate):
    def __init__(self, session, decider):
        self.s = session
        cfg = session.cfg
        super().__init__(
            decider,
            live=session.mode != "dry-run",
            confirm=self.ask,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            approval_mode=getattr(session, "approval_mode", "per-task"),
        )

        self.held = session.held
        self._task_approved = bool(getattr(session, "_task_approved", False))
        self._task_label = str(getattr(session, "_task_label", "") or "")
        self.clipboard_known_safe = bool(getattr(session, "_clipboard_known_safe", False))

    async def ask(self, cmd, verdict):
        s = self.s
        key = uuid.uuid4().hex
        await s.label("Waiting for you")
        base_summary = cmd.raw + (" (held: " + ", ".join(sorted(self.held)) + ")" if self.held else "")
        if self.approval_mode == "per-task":
            task_label = self._task_label or getattr(s, "_task_label", "")
            if task_label:
                summary = f"Approve task once: {task_label} (first step: {base_summary})"
            else:
                summary = f"Approve task once ({base_summary})"
        else:
            summary = base_summary
        approved = await s.request(
            key,
            "confirm.request",
            60,
            confirm_id=key,
            cmd_id=s.cmd_id,
            summary=summary,
            countdown_s=60,
        )
        await s.label("Working")
        return approved is True

    async def finalize(self, cmd, v):
        self.approval_mode = getattr(self.s, "approval_mode", self.approval_mode)
        self._task_approved = bool(getattr(self.s, "_task_approved", self._task_approved))
        self._task_label = str(getattr(self.s, "_task_label", self._task_label) or "")
        self.clipboard_known_safe = bool(
            getattr(self.s, "_clipboard_known_safe", self.clipboard_known_safe)
        )
        v = await self.recheck_skipped(cmd, v)
        v = self.ordered_verdict(cmd, v)
        s = self.s
        await s.emit(
            "computer.safety.finished",
            cmd_id=s.cmd_id,
            outcome="block" if v.action == "deny" else v.action,
            risk=v.risk,
            reason=v.reason,
        )
        res = await super().finalize(cmd, v)
        if self._task_approved:
            self.s._task_approved = True
        self.s._clipboard_known_safe = self.clipboard_known_safe
        return res


class DryRunOnly(ValueError):
    """A scripted (fake:) planner asked to act outside dry-run."""

    MESSAGE = ("The Demo model is scripted and runs in dry-run only. "
               "Switch to Dry-run, or pick a real model for Background or Drive.")

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


SCRIPTED_VENDORS = {"fake"}


def scripted(spec: str | None) -> bool:
    """True for providers that replay a fixed script instead of looking at the screen."""
    return (spec or "").partition(":")[0].strip().lower() in SCRIPTED_VENDORS


def _local_backend(session):
    if session.mode != "dry-run" and sys.platform == "win32":
        if session.mode == "background" and session.target_app:
            from ..act.windows_bg import WindowsBackgroundBackend

            return WindowsBackgroundBackend(session.target_app), True
        if session.mode == "drive":
            from ..act.windows import WindowsBackend

            return WindowsBackend(), True
    return DryRunBackend(), False


def _ax_act_accepts_state_id(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    if "state_id" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


async def _invoke_ax_act(session, element_id, action, value=None, *, state_id=None):
    fn = getattr(session, "ax_act", None)
    if not callable(fn):
        return None
    kwargs: dict[str, object] = {}
    clean_state = state_id.strip() if isinstance(state_id, str) else ""
    if clean_state and _ax_act_accepts_state_id(fn):
        kwargs["state_id"] = clean_state
    try:
        if value is None:
            return await fn(element_id, action, **kwargs)
        return await fn(element_id, action, value, **kwargs)
    except TypeError:
        # Minimal test doubles may define ax_act without the state_id kwarg.
        if not kwargs:
            raise
        if value is None:
            return await fn(element_id, action)
        return await fn(element_id, action, value)


def _ax_result_is_stale(res) -> bool:
    if not isinstance(res, dict):
        return False
    stale = res.get("stale_state")
    if stale is True:
        return True
    if isinstance(stale, str) and stale.strip():
        return True
    error = str(res.get("error") or "").strip().lower()
    return error == "stale_state" or error.startswith("stale_state:")


def _ax_outcome_unknown(res) -> bool:
    """True when ``ax.act`` timed out: the action may already have taken effect."""
    error = str(res.get("error") or "").strip().lower() if isinstance(res, dict) else ""
    return error.startswith(("uia action timed out", "ax.act timed out"))


def _compact_readback(value) -> str:
    if value is None or value is False:
        return ""
    return " ".join(str(value).split())[:120]


def _stale_state_result(
    cmd: Command, *, detail: str = "", attempts: list[dict] | None = None
) -> ExecResult:
    hint = "The UI accessibility state changed; observe fresh state and retry with a fresh target."
    if detail:
        hint = f"{detail}. {hint}"
    return ExecResult(
        cmd,
        error="stale_state",
        reason_code="stale_state",
        hint=hint,
        attempts=list(attempts or []),
    )


def _native_result_shows_change(res: dict, el: dict) -> bool:
    """True when the state an ``ax.act`` result reports was not there before the action."""
    readback = _compact_readback(res.get("readback")).lower()
    states = _control_states({"state": res.get("state"), "value": readback})
    if states:
        return not states <= _control_states(el)
    return bool(readback) and readback != str(el.get("value") or "").strip().lower()


def _uia_action_for_command(
    cmd: Command, el: dict, lookup: SemanticLookup, *, mode: str | None = None
) -> tuple[str | None, str | None]:
    patterns = _element_patterns(el)
    role = _normalize_ui_role(el.get("role"))
    if cmd.verb == "type":
        if bool(el.get("is_password")):
            return None, None
        text_value = str(cmd.args.get("text", ""))
        if "set_text" in patterns or "value" in patterns:
            return "set_text", text_value
        if "range_value" in patterns or role in {"spinner", "slider"}:
            return "range_value", text_value
        if role in {"edit", "document", "combobox"} and "invoke" not in patterns:
            return "set_text", text_value
        return None, None
    if cmd.verb == "click":
        action = str(lookup.uia_action or smart_uia_action_for_element(el) or "").strip().lower()
        if action in {"expand", "select", "toggle"}:
            return action, None
        if action == "invoke" and mode == "background" and _is_split_control(el):
            # Drive mode clicks the main part for real instead, see `_click_point`.
            return action, None
        if action in {"range_value", "increment", "decrement"}:
            raw_value = cmd.args.get("value")
            return action, (str(raw_value) if raw_value is not None else None)
        if action == "set_text":
            raw_value = cmd.args.get("text")
            if raw_value is None:
                return None, None
            return action, str(raw_value)
        return None, None
    return None, None


async def _fresh_uia_lookup(
    session, target_value, frame, *, allow_fuzzy: bool = False
) -> SemanticLookup | None:
    if not isinstance(target_value, Target):
        return None
    elements, state_id, root_hwnd = await _query_uia_state(session, fresh=True)
    fresh_frame = frame
    if fresh_frame is None:
        ring = getattr(session, "ring", None)
        newest = getattr(ring, "newest", None)
        if callable(newest):
            try:
                fresh_frame = newest()
            except Exception:
                fresh_frame = None
    lookup = _uia_lookup_from_elements(
        target_value,
        elements,
        fresh_frame,
        state_id=state_id,
        root_hwnd=root_hwnd,
    )
    if allow_fuzzy and lookup.point is None:
        return _recover_fuzzy_uia_lookup(target_value, lookup, fresh_frame) or lookup
    return lookup


class WireSink(Executor):
    def __init__(self, session, scripted=False):
        backend, live = _local_backend(session) if session.local else (DryRunBackend(), False)
        super().__init__(backend, session.clock, live=live)
        self.s = session
        # Set when a scripted planner drives this sink: its lines never leave dry-run.
        self.scripted = scripted
        self.last_result: ExecResult | None = None

    async def _semantic_local(self, cmd: Command, frame) -> ExecResult:
        return await self._execute_semantic(cmd, frame, local=True)

    async def _try_smart_uia_action(
        self,
        cmd: Command,
        lookup: SemanticLookup,
        frame=None,
        *,
        attempts: list[dict] | None = None,
    ) -> ExecResult | None:
        """Use native UIA actions when the command targets a supported control.

        None means that the caller may click the coordinates instead. What was tried
        natively before that is appended to ``attempts``.
        """
        s = self.s
        el = lookup.element
        if not isinstance(el, dict) or cmd.verb not in ("click", "type"):
            return None
        el_id = str(el.get("id") or "").strip()
        if not el_id or s.mode == "dry-run" or self.scripted:
            return None
        if "ax.act" not in set(getattr(s, "capabilities", set()) or set()):
            return None
        ax_act = getattr(s, "ax_act", None)
        if not callable(ax_act):
            return None
        action, value = _uia_action_for_command(cmd, el, lookup, mode=s.mode)
        if not action:
            return None
        ring = getattr(s, "ring", None)
        before_frame = ring.newest() if ring is not None else frame
        target_value = cmd.args.get("target")
        is_raw = isinstance(target_value, Target) and target_value.kind == "ui_id"
        state_id = lookup.ax_state_id or getattr(s, "_last_ax_state_id", None)
        attempts = [] if attempts is None else attempts
        try:
            res = await _invoke_ax_act(s, el_id, action, value, state_id=state_id)
        except Exception:
            return None
        if _ax_result_is_stale(res):
            if is_raw:
                # Raw numeric ids are bound to one tree snapshot; never gamble on a changed tree.
                return _stale_state_result(
                    cmd,
                    detail=f"raw UIA element {el_id} belongs to an outdated state",
                    attempts=attempts,
                )
            attempts.append(
                {
                    "strategy": "uia",
                    "status": "stale_state",
                    "detail": f"stale state for {el_id}; refreshing UIA tree once",
                }
            )
            try:
                fresh_lookup = await _fresh_uia_lookup(
                    s,
                    target_value,
                    frame,
                    # Only a target first found by its paraphrase may be re-found that way.
                    allow_fuzzy="fuzzy_uia" in lookup.attempt_meta,
                )
            except Exception:
                return _stale_state_result(
                    cmd,
                    detail="fresh UIA query failed",
                    attempts=attempts,
                )
            if fresh_lookup is None or not isinstance(fresh_lookup.element, dict):
                return _stale_state_result(
                    cmd,
                    detail="fresh UIA query found no matching element",
                    attempts=attempts,
                )
            fresh_el = fresh_lookup.element
            fresh_id = str(fresh_el.get("id") or "").strip()
            if not fresh_id:
                return _stale_state_result(
                    cmd,
                    detail="fresh UIA match has no element id",
                    attempts=attempts,
                )
            fresh_action, fresh_value = _uia_action_for_command(
                cmd, fresh_el, fresh_lookup, mode=s.mode
            )
            if not fresh_action:
                return _stale_state_result(
                    cmd,
                    detail="fresh UIA match no longer supports the action",
                    attempts=attempts,
                )
            lookup, el = fresh_lookup, fresh_el
            el_id = fresh_id
            action = fresh_action
            value = fresh_value
            try:
                res = await _invoke_ax_act(
                    s,
                    el_id,
                    action,
                    value,
                    state_id=fresh_lookup.ax_state_id,
                )
            except Exception:
                return None
            if _ax_result_is_stale(res):
                return _stale_state_result(
                    cmd,
                    detail="fresh UIA state was also stale",
                    attempts=attempts,
                )
        if not isinstance(res, dict) or res.get("ok") is not True:
            if _ax_outcome_unknown(res):
                # Clicking or typing now could repeat an action that already happened.
                failure = action_failure(
                    "timeout",
                    str(res["error"]),
                    hint="The action may already have taken effect; observe fresh state before repeating it.",
                )
                attempts.append(
                    {
                        "strategy": "uia",
                        "status": "error",
                        "reason_code": failure.reason_code,
                        "detail": failure.detail,
                        **lookup.attempt_meta,
                    }
                )
                return self._failure_result(cmd, failure, attempts)
            return None
        # Recorded before the readback, whose UIA walk is then newer than the action.
        posted_t = s.clock.now()
        if cmd.verb in MUTATING:
            acted = getattr(s, "acted", None)
            if isinstance(acted, list):
                acted.append((posted_t, cmd.verb, cmd.raw))
        readback = _compact_readback(res.get("readback"))
        detail = f"native UIA {action} on {el_id}"
        verify_method: str | None = f"uia_{action}"
        if action in ("select", "invoke") and not _native_result_shows_change(res, el):
            # `ok` only says that the control accepted the call, not that it did anything.
            verify_method = await self._verify_native_action(lookup, before_frame)
        attempt = {
            "strategy": "uia",
            "status": "verified" if verify_method else "unverified",
            "verify_method": verify_method,
            "detail": detail,
            **lookup.attempt_meta,
        }
        if readback:
            attempt["readback"] = readback
            attempt["detail"] = f"{detail} readback={readback}"
        attempts.append(attempt)
        if verify_method is None:
            failure = action_failure(
                "occluded",
                f"{detail} changed neither the control nor the screen",
                hint="The action may already have taken effect; observe fresh state before repeating it.",
            )
            attempt["reason_code"] = failure.reason_code
            if action == "select":
                return None  # selecting twice is harmless, so a real click may follow
            # Invoking twice is not: "Paste" would paste twice.
            return self._failure_result(cmd, failure, attempts)
        final = ExecResult(
            cmd,
            posted_t=posted_t,
            strategy="uia",
            verify_method=verify_method,
            attempts=attempts,
        )
        if readback:
            final.readback = readback
        final.command = cmd
        return final

    async def _verify_native_action(self, lookup: SemanticLookup, before_frame) -> str | None:
        """Return the evidence that a native action took effect, None without any.

        Same standard as for a coordinate click: the screen or the UIA state changed, or
        the control was selected already, so that there was nothing to change.
        """
        if lookup.already_selected:
            return "already_selected"
        s = self.s
        x, y = lookup.point
        verdict = await verify_click(
            s.ring,
            before_frame,
            x,
            y,
            before_ui=lookup.ui_snapshot,
            ui_snapshot_fn=await _ui_snapshot_reader(s),
            timeout_s=SEMANTIC_VERIFY_TIMEOUT_S,
        )
        return verdict.method if verdict.verified else None

    @staticmethod
    def _failure_result(
        cmd: Command,
        failure: ActionFailure,
        attempts: list[dict] | None = None,
    ) -> ExecResult:
        return ExecResult(
            cmd,
            error=failure.message,
            reason_code=failure.reason_code,
            hint=failure.hint,
            attempts=list(attempts or []),
        )

    @staticmethod
    def _error_result(cmd: Command, raw_error: str) -> ExecResult:
        raw = str(raw_error or "error")
        if raw == "stale_target":
            failure = action_failure("occluded", "stale_target")
            return ExecResult(cmd, error="stale_target", reason_code=failure.reason_code, hint=failure.hint)
        if "no acknowledgement" in raw.lower():
            failure = action_failure("timeout", raw)
        else:
            failure = classify_point_failure("error", raw)
        return ExecResult(cmd, error=failure.message, reason_code=failure.reason_code, hint=failure.hint)

    async def _execute_semantic(self, cmd: Command, frame, *, local: bool) -> ExecResult:
        s = self.s
        target_value = cmd.args["target"]
        if not isinstance(target_value, Target):
            failure = action_failure("not_found", f"unsupported semantic target {target_value!r}")
            return self._failure_result(cmd, failure)
        strategies = _semantic_strategies(target_value)
        if not strategies:
            failure = action_failure("not_found", f"unsupported semantic target {target_value!r}")
            return self._failure_result(cmd, failure)

        attempts: list[dict] = []
        failures: list[tuple[str, ActionFailure]] = []
        resolved_any = False
        clicks_tried = 0
        clicked_points: list[tuple[int, int]] = []
        uia_elements: list[dict] = []
        uia_miss: dict | None = None
        ui_reader = await _ui_snapshot_reader(s)

        for strategy in strategies:
            if clicks_tried >= SEMANTIC_MAX_CLICK_ATTEMPTS:
                break
            if self.killswitch.stopped:
                break
            step_frame = s.ring.newest() or frame
            if strategy == "uia":
                lookup = await _lookup_uia_with_midbatch_wait(
                    s, target_value, step_frame, cmd, allow_wait=not self.scripted
                )
                uia_elements = lookup.elements
                if lookup.point is None and cmd.verb == "click":
                    lookup = (
                        _recover_fuzzy_uia_lookup(target_value, lookup, step_frame) or lookup
                    )
            else:
                lookup = await _lookup_strategy(s, target_value, strategy, step_frame)
                if strategy in ("ground", "dexter"):
                    lookup = _snap_vision_lookup(lookup, uia_elements, step_frame)
            if lookup.point is None:
                failure = lookup.failure(strategy)
                failures.append((strategy, failure))
                attempts.append(
                    {
                        "strategy": strategy,
                        "status": "unresolved",
                        "reason_code": failure.reason_code,
                        "detail": failure.detail,
                    }
                )
                if strategy == "uia" and failure.reason_code in ("not_found", "ambiguous"):
                    uia_miss = attempts[-1]
                continue
            resolved_any = True
            native_result = await self._try_smart_uia_action(
                cmd, lookup, step_frame, attempts=attempts
            )
            if native_result is not None:
                return native_result
            x, y = lookup.point
            if _is_duplicate_click_point((x, y), clicked_points):
                attempts.append(
                    {
                        "strategy": strategy,
                        "status": "skipped_duplicate_point",
                        "point": [x, y],
                        "detail": "same target point already clicked",
                        **lookup.attempt_meta,
                    }
                )
                continue
            click_cmd = Command(
                "click",
                {"x": x, "y": y, "button": "left", "count": 1},
                f"click {x} {y}",
                cmd.index,
                source=cmd.raw,
            )
            before_ui = lookup.ui_snapshot if strategy == "uia" else None
            # UIA resolves live coordinates from the current accessibility tree rather than
            # pre-lookup frame pixels; refresh send_frame so a settle/animation frame arriving
            # during ax_query does not trigger a false mid-batch stale_target abort.
            send_frame = (s.ring.newest() or step_frame) if strategy == "uia" else step_frame
            if local:
                res = await Executor.execute(self, click_cmd, send_frame)
            else:
                res = await self._send_remote(click_cmd, send_frame)
            if res.error:
                if res.error == "stale_target":
                    failure = action_failure("occluded", "stale_target")
                    attempts.append(
                        {
                            "strategy": strategy,
                            "status": "error",
                            "reason_code": failure.reason_code,
                            "detail": res.error,
                            **lookup.attempt_meta,
                        }
                    )
                    stale_result = self._failure_result(cmd, failure, attempts)
                    stale_result.error = "stale_target"
                    return stale_result
                if getattr(res, "reason_code", None):
                    attempts.append(
                        {
                            "strategy": strategy,
                            "status": "error",
                            "reason_code": res.reason_code,
                            "detail": res.error,
                            **lookup.attempt_meta,
                        }
                    )
                    return ExecResult(
                        cmd,
                        error=res.error,
                        reason_code=res.reason_code,
                        hint=res.hint,
                        attempts=attempts,
                    )
                failure = classify_point_failure("error", res.error)
                attempts.append(
                    {
                        "strategy": strategy,
                        "status": "error",
                        "reason_code": failure.reason_code,
                        "detail": res.error,
                        **lookup.attempt_meta,
                    }
                )
                failures.append((strategy, failure))
                return self._failure_result(cmd, failure, attempts)

            clicks_tried += 1
            clicked_points.append((x, y))
            verified = True
            method: str | None = None
            detail = ""
            if s.mode != "dry-run" and not self.scripted:
                verdict = await verify_click(
                    s.ring,
                    send_frame,
                    x,
                    y,
                    before_ui=before_ui,
                    ui_snapshot_fn=ui_reader if before_ui is not None else None,
                    timeout_s=SEMANTIC_VERIFY_TIMEOUT_S,
                )
                verified = verdict.verified
                method = verdict.method
                detail = verdict.detail
            if not verified and strategy == "uia" and lookup.already_selected:
                verified = True
                method = "already_selected"
                detail = "UIA control already selected (idempotent)"
            if not verified:
                failure = action_failure(
                    "occluded", f"{strategy} click at {x},{y} did not change the screen"
                )
                failures.append((strategy, failure))
                attempts.append(
                    {
                        "strategy": strategy,
                        "status": "unverified",
                        "reason_code": failure.reason_code,
                        "detail": detail or "no frame change",
                        **lookup.attempt_meta,
                    }
                )
                continue

            attempts.append(
                {
                    "strategy": strategy,
                    "status": "verified" if method else "done",
                    "verify_method": method,
                    "detail": detail,
                    **lookup.attempt_meta,
                }
            )
            if local and s.mode != "dry-run" and cmd.verb in MUTATING:
                s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            if cmd.verb == "type":
                text = (
                    str(cmd.args.get("text", ""))
                    .replace("\\", "\\\\")
                    .replace('"', '\\"')
                )
                typing = Command(
                    "type",
                    {"text": cmd.args.get("text", "")},
                    f'type "{text}"',
                    cmd.index,
                    source=cmd.raw,
                )
                latest = s.ring.newest() or step_frame
                if local:
                    res = await Executor.execute(self, typing, latest)
                else:
                    res = await self._send_remote(typing, latest)
                if res.error:
                    if getattr(res, "reason_code", None):
                        attempts.append(
                            {
                                "strategy": "type",
                                "status": "error",
                                "reason_code": res.reason_code,
                                "detail": res.error,
                            }
                        )
                        return ExecResult(
                            cmd,
                            error=res.error,
                            reason_code=res.reason_code,
                            hint=res.hint,
                            attempts=attempts,
                        )
                    failure = classify_point_failure("error", res.error)
                    attempts.append(
                        {
                            "strategy": "type",
                            "status": "error",
                            "reason_code": failure.reason_code,
                            "detail": res.error,
                        }
                    )
                    return self._failure_result(cmd, failure, attempts)
            final = ExecResult(
                cmd,
                events=list(getattr(res, "events", []) or []),
                posted_t=res.posted_t if res.posted_t is not None else s.clock.now(),
                injected=bool(getattr(res, "injected", False)),
                strategy=strategy,
                verify_method=method,
                attempts=attempts,
            )
            final.command = cmd
            return final

        if s.mode == "dry-run" and not resolved_any:
            return ExecResult(cmd, posted_t=s.clock.now(), attempts=attempts)
        if failures:
            priority = {
                "offscreen": 5,
                "ambiguous": 4,
                "occluded": 4,
                "busy": 3,
                "timeout": 2,
                "denied": 1,
                "error": 1,
                "not_found": 0,
            }
            occluded = [item[1] for item in failures if item[1].reason_code == "occluded"]
            if clicks_tried and occluded:
                failure = occluded[-1]
            else:
                _, failure = max(
                    failures,
                    key=lambda item: priority.get(item[1].reason_code, 0),
                )
        else:
            failure = action_failure("not_found", f"{target_value} was not resolved")
        candidates: list[dict] = []
        if uia_miss is not None and target_value.kind in ("ui", "ui_id"):
            candidates = _top_uia_candidates(target_value.value, uia_elements)
        if not candidates:
            return self._failure_result(cmd, failure, attempts)
        uia_miss["top_candidates"] = candidates
        hint = _candidates_hint(candidates)
        if failure.reason_code not in ("not_found", "ambiguous"):
            # Another lane failed for its own reason; keep that advice as well.
            hint = f"{failure.hint} {hint}"
        failed = self._failure_result(
            cmd, action_failure(failure.reason_code, failure.detail, hint=hint), attempts
        )
        failed.top_candidates = candidates
        return failed

    async def _send_remote(self, cmd: Command, frame) -> ExecResult:
        s = self.s
        if stale(cmd, frame, s.ring.newest(), s.clock.now()):
            failure = action_failure("occluded", "stale_target")
            return ExecResult(
                cmd,
                error="stale_target",
                reason_code=failure.reason_code,
                hint=failure.hint,
            )
        if cmd.verb == "inspect":
            await s.emit(
                "ink.draw", shape="rect", params=cmd.args, color="#4285ff", ttl_ms=1200
            )
        item = dict(
            cmd_id=s.cmd_id,
            line=cmd.raw,
            seq=frame.seq,
            frame_seq=frame.seq,
            mode=s.mode,
        )
        if point := target(cmd, frame):
            item["target"] = point
        await s.label("Working")
        reply = await s.request(s.cmd_id, "computer.commands", 60, cmds=[item])
        if not reply or reply.get("ok") is not True:
            raw_error = str((reply or {}).get("error") or "no acknowledgement")
            return self._error_result(cmd, raw_error)
        if cmd.verb in MUTATING:
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
        return ExecResult(cmd, posted_t=s.clock.now())

    async def execute(self, cmd, frame):
        self.last_result = None
        result = await self._execute(cmd, frame)
        self.last_result = result
        return result

    async def _execute(self, cmd, frame):
        s = self.s
        if self.scripted and not s.scripted_ok(s.mode):
            return ExecResult(cmd, error="dry_run_only")
        if cmd.verb == "say":
            await s.emit("say", text=cmd.args["text"])
        if cmd.verb in ("task", "note"):
            await s.publish_tasks()
        if cmd.verb == "wait_settle" and s.local:
            await s.wait_settle(cmd.args.get("quiet_ms", 120), cmd.args.get("max_ms", 1200))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "clipboard":
            if s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
            res = await s._call("clipboard", subop="write", text=cmd.args["text"])
            if isinstance(res, dict) and res.get("ok") is False:
                return self._error_result(cmd, str(res.get("error") or "clipboard write failed"))
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "focus":
            if s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
            res = await s._call("window", subop="focus", target=cmd.args["text"])
            if isinstance(res, dict) and res.get("ok") is False:
                return self._error_result(
                    cmd, str(res.get("error") or f"window not found: {cmd.args['text']}")
                )
            focus_error = _focus_failure(res) if isinstance(res, dict) else None
            if focus_error is not None:
                return self._error_result(cmd, focus_error)
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "expect":
            ok, visual_error, visual_detail = await _wait_expect_outcome_detailed(s, cmd)
            if ok:
                return ExecResult(cmd, posted_t=s.clock.now())
            if visual_error:
                failure = action_failure(
                    "error",
                    visual_error,
                    hint=(
                        "Configure or start the local d1-2B verifier with "
                        "FREEFALL_VERIFIER_URL (e.g. http://127.0.0.1:8782)."
                    ),
                )
                return self._failure_result(cmd, failure)
            timeout_msg = f"expect timed out waiting for {cmd.args.get('target')}"
            if visual_detail:
                timeout_msg = f"{timeout_msg} ({visual_detail})"
            failure = action_failure("timeout", timeout_msg)
            return self._failure_result(cmd, failure)
        if s.local:
            if cmd.verb == "wait_change":
                await s.ring.wait_for(
                    lambda f: f.seq > frame.seq, max(0.05, cmd.args["ms"] / 1000.0)
                )
                return ExecResult(cmd, posted_t=s.clock.now())
            if cmd.verb == "wait_ui":
                needle = cmd.args["text"].lower()
                deadline = s.clock.now() + cmd.args["ms"] / 1000.0
                seen = None
                ev_seq = getattr(s, "_ui_event_seq", 0)
                while s.clock.now() < deadline:
                    frame = s.ring.newest()
                    seq = frame.seq if frame is not None else None
                    if seq is None or seq != seen:
                        # OCR is only worth another round trip for a frame this
                        # loop has not read: an unchanged screen reads the same.
                        seen = seq
                        hits = await s.ocr_query(query=needle)
                        if hits and hits.get("lines"):
                            return ExecResult(cmd, posted_t=s.clock.now())
                    # Wake on the next frame OR a pushed window.event/ui.changed
                    # signal, bounded by the 80 ms polling fallback cadence.
                    step = min(0.08, max(0.005, deadline - s.clock.now()))
                    wait_ev = getattr(s, "wait_ui_event", None)
                    if callable(wait_ev):
                        t_frame = asyncio.create_task(
                            s.ring.wait_for(
                                lambda f, prior=seen: prior is None or f.seq > prior, step
                            )
                        )
                        t_event = asyncio.create_task(wait_ev(ev_seq, step))
                        try:
                            done, pending = await asyncio.wait(
                                {t_frame, t_event}, return_when=asyncio.FIRST_COMPLETED
                            )
                            if t_event in done and not t_event.cancelled():
                                ev_seq = t_event.result()
                        finally:
                            for task in (t_frame, t_event):
                                if not task.done():
                                    task.cancel()
                            await asyncio.gather(t_frame, t_event, return_exceptions=True)
                    else:
                        await s.ring.wait_for(
                            lambda f, prior=seen: prior is None or f.seq > prior, step
                        )
                failure = action_failure(
                    "timeout", f"wait_ui timed out waiting for {cmd.args['text']!r}"
                )
                return self._failure_result(cmd, failure)
            if cmd.verb in ("click", "type") and "target" in cmd.args:
                return await self._execute_semantic(cmd, frame, local=True)
            res = await super().execute(cmd, frame)
            if s.mode != "dry-run" and not res.error and cmd.verb in MUTATING:
                s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return res
        s.validate_mode(s.mode)
        if cmd.verb in ("click", "type") and "target" in cmd.args:
            return await self._execute_semantic(cmd, frame, local=False)
        res = await self._send_remote(cmd, frame)
        if res.error and cmd.verb == "wait_settle":
            # Older clients do not know wait_settle yet: settle on the ring instead.
            await s.wait_settle(cmd.args.get("quiet_ms", 120), cmd.args.get("max_ms", 1200))
            return ExecResult(cmd, posted_t=s.clock.now())
        return res


class _UiaPointer:
    """Pointer lane that runs one ``click ui:"..."`` line resolved by `_uia_point_line`."""

    name = "uia"

    def __init__(self, line: str, sink: WireSink):
        self._line = line
        self._sink = sink

    async def point(
        self,
        instruction,
        *,
        frames,
        dispatch,
        should_stop=lambda: False,
        stop_after_press: bool = False,
    ):
        # Imported lazily: the pointer package loads its HTTP and websocket clients.
        from ..point.dexter import PointResult

        trace = current_trace()
        if trace is not None:
            trace.note(lane=self.name)
        started = time.perf_counter()
        self._sink.last_result = None
        clicked = await dispatch(self._line)
        elapsed_ms = (time.perf_counter() - started) * 1000
        result = PointResult(
            "pressed" if stop_after_press else "done",
            steps=1,
            step_ms=[elapsed_ms],
            lines=[self._line],
            first_press_ms=elapsed_ms,
            lane=self.name,
        )
        if not clicked:
            error = getattr(self._sink.last_result, "error", None)
            result.status = "error" if error else "stopped"
            result.detail = error or "command not run"
            result.first_press_ms = None
        return result


class _SnappingPointer:
    """Pointer lane whose left clicks land in the center of the UIA control they hit."""

    def __init__(self, pointer, elements: asyncio.Task):
        self._pointer = pointer
        self._elements = elements
        self.name = pointer.name

    async def point(self, instruction, *, dispatch, **kwargs):
        async def snapped_dispatch(line: str) -> bool:
            return await dispatch(await self._snap(line))

        return await self._pointer.point(instruction, dispatch=snapped_dispatch, **kwargs)

    async def _snap(self, line: str) -> str:
        parts = line.split()
        point = _capture_point(parts) if len(parts) == 3 and parts[0] == "click" else None
        if point is None:
            return line
        x, y, matched = _snap_point_to_uia(*point, await self._elements)
        if matched is None or _is_split_control(matched):
            return line  # on a split control the grounder may have aimed at the arrow
        return f"click {x} {y}"


class SessionBrain(Brain):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        session = getattr(getattr(self, "executor", None), "s", None)
        setter = getattr(self.pointer, "set_window_identity", None)
        if session is not None and callable(setter):
            def identity() -> str:
                parts: list[str] = []
                target = getattr(session, "target_app", None)
                if target:
                    parts.append(str(target))
                return "|".join(parts)

            setter(identity)

    async def _point_uia_elements(self) -> list[dict]:
        try:
            return await asyncio.wait_for(
                _query_uia_elements(self.executor.s), POINT_UIA_TIMEOUT_S
            )
        except Exception:
            return []  # without a UIA tree the visual lanes work as before

    async def _point(self, cmd, timing, frame):
        """Resolve a `point` line through UIA before any vision model is asked.

        How the requested lane decides:

        - ``auto`` (default) is UIA-first: when a plain click names exactly one control,
          that control is clicked. A UIA walk takes about 0.1 s, the grounder seconds.
          Everything else goes to the pointer unchanged.
        - ``ground`` always asks the grounder. Callers use it to override UIA, for
          example to test the grounder or to hit something that UIA names wrongly, so
          UIA may only center the click in the control that the grounder hit.
        - ``dexter`` never touches UIA.
        """
        s = self.executor.s
        lane = str(cmd.args.get("lane") or "auto")
        if (
            lane == "dexter"
            or s.local
            or self.executor.scripted
            or "ax.query" not in s.capabilities
        ):
            return await super()._point(cmd, timing, frame)
        pointer = self.pointer
        elements_task: asyncio.Task | None = None
        if lane == "ground":
            if pointer is not None:
                # Overlaps the grounder request, so the walk costs no extra time.
                elements_task = asyncio.create_task(self._point_uia_elements())
                self.pointer = _SnappingPointer(pointer, elements_task)
        elif _point_labels(cmd.args["text"]):
            elements = await self._point_uia_elements()
            line = _uia_point_line(cmd.args["text"], elements, self.ring.newest() or frame)
            if line is not None:
                self.pointer = _UiaPointer(line, self.executor)
        try:
            await super()._point(cmd, timing, frame)
        finally:
            self.pointer = pointer
            if elements_task is not None:
                elements_task.cancel()
                await asyncio.gather(elements_task, return_exceptions=True)

    async def _dispatch(self, cmd, timing, frame, assessment=None):
        if cmd.verb == "point":
            # Not sent to the client: the pointer lane returns lines, and each
            # one comes back through this method (cmd id, gate, client ack).
            return await Brain._dispatch(self, cmd, timing, frame, assessment)
        s = self.executor.s
        if self.interrupted.is_set() or self.killswitch.stopped:
            if assessment:
                assessment.cancel()
            return
        if not s.local:
            self.executor.held.keys = list(s.state.get("held", []))
        s.serial += 1
        s.cmd_id = f"c_{s.serial:012d}"
        await s.emit("computer.safety.started", cmd_id=s.cmd_id)
        await super()._dispatch(cmd, timing, frame, assessment)
        timing.extra["cmd_id"] = s.cmd_id
        result = getattr(self.executor, "last_result", None)
        if result is not None and getattr(result, "command", None) is cmd:
            # A session-initiated copy is trusted only after the client acks it.
            if result.error is None and self.gate.note_command_executed(cmd, ok=True):
                s._clipboard_known_safe = True
            for key in (
                "strategy",
                "reason_code",
                "hint",
                "verify_method",
                "top_candidates",
            ):
                value = getattr(result, key, None)
                if value:
                    timing.extra[key] = value
            attempts = list(getattr(result, "attempts", None) or [])
            if attempts:
                timing.extra["attempts"] = attempts
                suffix_parts = []
                if getattr(result, "strategy", None):
                    suffix_parts.append(f"strategy={result.strategy}")
                if len(attempts) > 1:
                    suffix_parts.append(f"attempts={len(attempts)}")
                readback = getattr(result, "readback", None)
                if not readback:
                    for attempt in reversed(attempts):
                        if isinstance(attempt, dict) and attempt.get("readback"):
                            readback = attempt["readback"]
                            break
                if readback:
                    timing.extra["readback"] = readback
                    suffix_parts.append(f"readback={readback}")
                if suffix_parts and self.confirmed and self.confirmed[-1].startswith(cmd.as_written):
                    self.confirmed[-1] = f"{self.confirmed[-1]} [{', '.join(suffix_parts)}]"
        await self.report(timing)
        error = timing.extra.get("error")
        if error or timing.extra.get("verdict") == "deny":
            self._done_summary = None
            self.interrupt("command rejected")
            if error == "stale_target":
                if not await s.ring.wait_for(lambda f: f.seq > frame.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            else:
                self.killswitch.trigger("command failed or denied")

    def _point_failed(self, timing) -> bool:
        """True when the `point` line just dispatched did not end in a click."""
        return (
            bool(timing.extra.get("error"))
            or self.last_point is None
            or self.last_point.status not in ("done", "pressed")
        )

    async def report(self, timing):
        c = timing.clocks()
        await self.executor.s.emit(
            "clock.report",
            cmd_id=timing.extra["cmd_id"],
            obs=c["observation"],
            net=c["transport"],
            inf=c["inference"],
            line=c["line"],
            disp=c["dispatch"],
            app=c["app_response"],
            fb=c["feedback"],
        )

    async def report_updates(self):
        """Re-send clocks that gained app response or feedback since."""
        for t in self.timings:
            if t.app_response_t is not None and t.extra.get("reported") != (
                t.app_response_t,
                t.feedback_t,
            ):
                await self.report(t)
                t.extra["reported"] = (t.app_response_t, t.feedback_t)

    async def _turn(self, turn):
        result = await super()._turn(turn)
        await self.report_updates()
        return result

    async def run(self, task):
        result = await super().run(task)
        await self.report_updates()
        return result

    async def raw(self, lines):
        frame = self.ring.newest()
        if not frame or not lines:
            raise ValueError("need a frame and at least one command")
        trace = current_trace()
        if trace is not None:
            now = self.clock.now()
            trace.note(frame_seq=frame.seq, frame_t=round(frame.t, 3))
            trace.add_ms("frame_age_ms", max(0.0, (now - frame.t) * 1000.0))
        normalized_lines = [normalize_batch_line(line) for line in lines]
        commands = [
            parse_line(line, width=frame.width, height=frame.height, index=idx)
            for idx, line in enumerate(normalized_lines)
        ]
        for idx, (c, line) in enumerate(zip(commands, normalized_lines), 1):
            if "\n" in line or "\r" in line:
                raise ValueError(f"invalid command batch: line {idx} contains newline ({line!r})")
            if not isinstance(c, Command):
                reason = getattr(c, "reason", "unrecognized command")
                raise ValueError(f"invalid command batch: line {idx} ({line!r}): {reason}")
        self.task = "Direct commands"
        # Assess the whole batch at once so the gate's model calls overlap
        # instead of running one per step; rules still deny per command and
        # finalize (confirm prompts) still runs in command order below. Lines
        # after a hard deny never run, so they are not assessed either.
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        blocked = next(
            (
                index
                for index, cmd in enumerate(commands)
                if (rule := self.gate.rule_check(cmd)) is not None and rule.action == "deny"
            ),
            None,
        )
        assessed = commands if blocked is None else commands[: blocked + 1]
        assessments = [
            asyncio.ensure_future(self.gate.assess(cmd, frame, context)) for cmd in assessed
        ]
        try:
            for i, cmd in enumerate(commands, 1):
                if self.interrupted.is_set():
                    break
                step_frame = frame if i == 1 else (self.ring.newest() or frame)
                t = self.clock.now()
                await self._dispatch(
                    cmd,
                    ActionTiming(1, i, cmd.raw, step_frame.t, t, t, t, t),
                    step_frame,
                    assessments[i - 1] if i <= len(assessments) else None,
                )
                if self.interrupted.is_set() or self.timings[-1].extra["verdict"] == "deny":
                    break
                if cmd.verb == "point" and self._point_failed(self.timings[-1]):
                    # The next lines assume this click; typing now would hit the wrong focus.
                    break
        finally:
            for assessment in assessments:
                assessment.cancel()
        return self.confirmed
