"""3-stage A11y-Compressor with Ghost-Node Filter and Dual-Level Control Filtering.

Implements:
- Stage 0 (Ghost-Node Filter, arXiv:2607.04334): drops nodes with missing or
  zero-area boxes, nodes completely outside the visible frame, and nodes marked
  ``offscreen=True``.
- Stage 1 (Modal Detection & Isolation): detects active modal dialogs/popups
  via window metadata or element heuristics, isolates modal elements, and
  collapses underlying main-window elements into a 1-line context header.
- Stage 2 (Redundancy Reduction + Dual-Level Control Filtering): enforces a
  hard whitelist of interactive/semantic roles, deduplicates adjacent
  title/role/box noise, strips redundant empty attributes, and applies
  priority-ordered soft-budget capping.
- Stage 3 (Semantic Structuring): emits deterministic compact elements and
  compression telemetry.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "button",
        "edit",
        "checkbox",
        "radiobutton",
        "combobox",
        "menu",
        "menuitem",
        "tab",
        "tabitem",
        "listitem",
        "treeitem",
        "dataitem",
        "document",
        "splitbutton",
        "dropdownbutton",
        "hyperlink",
        "slider",
    }
)

CONTAINER_ROLES: frozenset[str] = frozenset({"dialog", "window"})
TEXT_ROLES: frozenset[str] = frozenset({"text"})
MODAL_ROLES: frozenset[str] = frozenset({"dialog", "modal", "popup", "alertdialog"})
ALLOWED_ROLES: frozenset[str] = INTERACTIVE_ROLES | CONTAINER_ROLES | TEXT_ROLES

_STATE_TRUE_KEYS: tuple[str, ...] = ("focused", "checked", "selected", "expanded")


@dataclass(frozen=True, slots=True)
class CompressionStats:
    """Telemetry produced by a single A11y compression pass."""

    raw_count: int
    ghost_dropped: int
    kept_count: int
    modal_isolated: bool
    estimated_token_savings_pct: float
    role_filtered: int = 0
    deduped: int = 0
    budget_dropped: int = 0
    collapsed_background_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Compressed accessibility tree plus telemetry and optional modal context."""

    elements: list[dict[str, Any]]
    stats: CompressionStats
    context_header: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "elements": self.elements,
            "stats": self.stats.to_dict(),
        }
        if self.context_header:
            out["context_header"] = self.context_header
        return out

    def to_text(self) -> str:
        """Render a compact, deterministic prompt-ready representation."""
        lines: list[str] = []
        if self.context_header:
            lines.append(self.context_header)
        for el in self.elements:
            eid = el.get("id", "")
            role = el.get("role", "")
            title = el.get("title")
            value = el.get("value")
            box = el.get("box", [0, 0, 0, 0])
            parts = [f"[{eid}]", str(role)]
            if title:
                parts.append(repr(_safe_str(title)))
            if value:
                parts.append(f"val={_value_signature(value)!r}")
            flags = [k for k in _STATE_TRUE_KEYS if el.get(k) is True]
            if el.get("enabled") is False:
                flags.append("disabled")
            if flags:
                parts.append("(" + ",".join(flags) + ")")
            parts.append(f"@{box[0]},{box[1]},{box[2]}x{box[3]}")
            lines.append(" ".join(parts))
        return "\n".join(lines)


def _safe_str(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return f"<{type(value).__name__}>"


def _value_signature(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _safe_str(value)


def _str_field(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        return value.strip()
    return _safe_str(value).strip()


def _norm_role(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        return value.strip().lower()
    return _safe_str(value).strip().lower()


def _safe_id(value: Any) -> Any | None:
    """Return a hashable, non-NaN ID value or None for malformed/unhashable input."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return None


def _json_len(payload: Any) -> int:
    """Return compact JSON length; use the C encoder fast path when possible."""
    try:
        return len(json.dumps(payload, separators=(",", ":")))
    except TypeError:
        try:
            return len(json.dumps(payload, separators=(",", ":"), default=str))
        except Exception:
            return 0
    except Exception:
        return 0


def _to_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return round(val)
    return None


def _extract_box(el: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Extract (x, y, w, h) from either ``box`` list or flat ``x, y, w, h`` keys."""
    raw_box = el.get("box")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        x = _to_int(raw_box[0])
        y = _to_int(raw_box[1])
        w = _to_int(raw_box[2])
        h = _to_int(raw_box[3])
        if x is None or y is None or w is None or h is None:
            return None
        return (x, y, w, h)
    x = _to_int(el.get("x"))
    y = _to_int(el.get("y"))
    w = _to_int(el.get("w"))
    h = _to_int(el.get("h"))
    if x is None or y is None or w is None or h is None:
        return None
    return (x, y, w, h)


def _is_ghost_node(
    el: dict[str, Any],
    box: tuple[int, int, int, int] | None,
    frame_w: int | None,
    frame_h: int | None,
) -> bool:
    """Stage 0: identify offscreen, zero-area, missing-box, or out-of-frame nodes."""
    if el.get("offscreen") is True or el.get("is_offscreen") is True:
        return True
    if box is None:
        return True
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return True
    if frame_w is not None and frame_h is not None and frame_w > 0 and frame_h > 0:
        if x + w <= 0 or y + h <= 0 or x >= frame_w or y >= frame_h:
            return True
    return False


def _point_in_box(cx: float, cy: float, box: tuple[int, int, int, int]) -> bool:
    bx, by, bw, bh = box
    return bx <= cx <= bx + bw and by <= cy <= by + bh


def _is_modal_window(win: dict[str, Any]) -> bool:
    if win.get("modal") is True or win.get("is_modal") is True:
        return True
    role = str(win.get("role") or win.get("kind") or win.get("type") or "").strip().lower()
    if role in MODAL_ROLES:
        return True
    if str(win.get("class_name") or "").strip() == "#32770":
        return True
    return False


def _isolate_modal(
    staged: list[tuple[dict[str, Any], tuple[int, int, int, int]]],
    windows: list[dict[str, Any]] | None,
) -> tuple[list[tuple[dict[str, Any], tuple[int, int, int, int]]], bool, str | None, int]:
    """Stage 1: detect active modal dialogs/popups and isolate their elements."""
    modal_win_ids: set[Any] = set()
    modal_boxes: list[tuple[int, int, int, int]] = []
    modal_titles: list[str] = []
    main_titles: list[str] = []

    for win in windows or ():
        if not isinstance(win, dict):
            continue
        title = _str_field(win.get("title"))
        if _is_modal_window(win):
            for key in ("id", "hwnd"):
                safe = _safe_id(win.get(key))
                if safe is not None:
                    modal_win_ids.add(safe)
            rect = win.get("rect")
            if isinstance(rect, (list, tuple)) and len(rect) == 4:
                rx = _to_int(rect[0])
                ry = _to_int(rect[1])
                rw = _to_int(rect[2])
                rh = _to_int(rect[3])
                if (
                    rx is not None
                    and ry is not None
                    and rw is not None
                    and rh is not None
                    and rw > 0
                    and rh > 0
                ):
                    modal_boxes.append((rx, ry, rw, rh))
            if title:
                modal_titles.append(title)
        elif title:
            main_titles.append(title)

    modal_elem_ids: set[Any] = set()
    for el, box in staged:
        role_l = _norm_role(el.get("role"))
        if (
            role_l in MODAL_ROLES
            or el.get("modal") is True
            or el.get("is_modal") is True
        ):
            el_id = _safe_id(el.get("id"))
            if el_id is not None:
                modal_elem_ids.add(el_id)
            if role_l in MODAL_ROLES:
                modal_boxes.append(box)
                t = _str_field(el.get("title"))
                if t:
                    modal_titles.append(t)

    if not modal_win_ids and not modal_elem_ids and not modal_boxes:
        return staged, False, None, 0

    modal_items: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    bg_count = 0
    for el, box in staged:
        role_l = _norm_role(el.get("role"))
        wid = _safe_id(el.get("window_id", el.get("hwnd")))
        pid = _safe_id(el.get("parent_id"))
        if el.get("modal") is True or el.get("is_modal") is True or role_l in MODAL_ROLES:
            in_modal = True
        elif wid is not None and modal_win_ids:
            in_modal = wid in modal_win_ids
        else:
            in_modal = pid is not None and pid in modal_elem_ids
            if not in_modal and modal_boxes:
                cx = box[0] + box[2] / 2.0
                cy = box[1] + box[3] / 2.0
                in_modal = any(_point_in_box(cx, cy, mbox) for mbox in modal_boxes)
        if in_modal:
            modal_items.append((el, box))
        else:
            bg_count += 1

    if not modal_items:
        return staged, False, None, 0

    modal_title = modal_titles[0] if modal_titles else "Modal Dialog"
    main_title = main_titles[0] if main_titles else "Main Window"
    header = (
        f"[Modal Active: {modal_title}] "
        f"Underlying window {main_title!r} collapsed ({bg_count} background elements hidden)"
    )
    return modal_items, True, header, bg_count


def _compact_element(
    el: dict[str, Any],
    box: tuple[int, int, int, int],
    fallback_idx: int,
) -> dict[str, Any]:
    """Strip redundant/empty attributes and emit a compact element dict."""
    role = _str_field(el.get("role"))
    out: dict[str, Any] = {
        "id": el.get("id") or f"e{fallback_idx}",
        "role": role,
        "box": [box[0], box[1], box[2], box[3]],
    }
    title = _str_field(el.get("title"))
    if title:
        out["title"] = title
    value = el.get("value")
    if isinstance(value, str):
        value = value.strip()
    if value not in (None, ""):
        out["value"] = value
    pats = el.get("patterns")
    if isinstance(pats, (list, tuple)) and len(pats) > 0:
        out["patterns"] = list(pats)
    if el.get("enabled") is False:
        out["enabled"] = False
    for key in _STATE_TRUE_KEYS:
        if el.get(key) is True:
            out[key] = True
    return out


def _priority_score(el: dict[str, Any]) -> int:
    """Dual-level control priority score for soft-budget capping."""
    score = 0
    if el.get("focused") is True:
        score += 100
    if el.get("checked") is True or el.get("selected") is True or el.get("expanded") is True:
        score += 50

    role = el.get("role")
    role_l = role.lower() if isinstance(role, str) else _norm_role(role)
    named = bool(el.get("title") or el.get("value"))
    has_patterns = bool(el.get("patterns"))

    if role_l in INTERACTIVE_ROLES:
        score += 30 if named else 10
    elif has_patterns and named:
        score += 15
    elif role_l in MODAL_ROLES:
        score += 5
    elif role_l in TEXT_ROLES:
        score += 2
    return score


class A11yCompressor:
    """Stateful-config wrapper around the 3-stage A11y compression pipeline."""

    def __init__(self, *, max_elements: int | None = 80) -> None:
        self.max_elements = max_elements

    def compress(
        self,
        elements: list[dict[str, Any]],
        *,
        frame_w: int | None = None,
        frame_h: int | None = None,
        windows: list[dict[str, Any]] | None = None,
        max_elements: int | None = ...,  # type: ignore[assignment]
    ) -> CompressionResult:
        """Run Stages 0-3 on raw UIA elements and return a ``CompressionResult``."""
        budget = self.max_elements if max_elements is ... else max_elements
        return compress_a11y_tree(
            elements,
            frame_w=frame_w,
            frame_h=frame_h,
            windows=windows,
            max_elements=budget,
        )


def compress_a11y_tree(
    elements: list[dict[str, Any]],
    *,
    frame_w: int | None = None,
    frame_h: int | None = None,
    windows: list[dict[str, Any]] | None = None,
    max_elements: int | None = 80,
) -> CompressionResult:
    """Compress raw UIA element dicts through Stages 0-3.

    Args:
        elements: Raw UIA element dictionaries.
        frame_w: Visible viewport width in pixels (optional).
        frame_h: Visible viewport height in pixels (optional).
        windows: Optional window list used to detect active modals and main title.
        max_elements: Soft-budget cap on output elements (``None`` disables capping).
    """
    raw_list = [e for e in (elements or []) if isinstance(e, dict)]
    raw_count = len(raw_list)
    fw = _to_int(frame_w)
    fh = _to_int(frame_h)
    if fw is None or fh is None or fw <= 0 or fh <= 0:
        fw = fh = None

    # Stage 0: Ghost-Node Filter
    live_nodes: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    ghost_dropped = 0
    for el in raw_list:
        box = _extract_box(el)
        if _is_ghost_node(el, box, fw, fh):
            ghost_dropped += 1
        else:
            assert box is not None
            live_nodes.append((el, box))

    # Stage 1: Modal Detection & Isolation
    scoped_nodes, modal_isolated, context_header, bg_collapsed = _isolate_modal(
        live_nodes, windows
    )

    # Stage 2a: Hard role whitelist + attribute compaction
    whitelisted: list[dict[str, Any]] = []
    role_filtered = 0
    for idx, (el, box) in enumerate(scoped_nodes, start=1):
        role_l = _norm_role(el.get("role"))
        if role_l not in ALLOWED_ROLES:
            role_filtered += 1
            continue
        if role_l in TEXT_ROLES:
            has_text = bool(_str_field(el.get("value")) or _str_field(el.get("title")))
            if not has_text:
                role_filtered += 1
                continue
        whitelisted.append(_compact_element(el, box, idx))

    # Stage 2b: Deduplicate identical adjacent title/role/box noise
    deduped_list: list[dict[str, Any]] = []
    deduped = 0
    prev_sig: tuple[str, str, str, tuple[int, ...]] | None = None
    for item in whitelisted:
        sig = (
            item["role"].lower(),
            item.get("title") or "",
            _value_signature(item.get("value")),
            tuple(item["box"]),
        )
        if sig == prev_sig:
            deduped += 1
            continue
        prev_sig = sig
        deduped_list.append(item)

    # Stage 2c: Soft-budget capping (preserve relative order of kept items)
    budget_dropped = 0
    kept = deduped_list
    if max_elements is not None and max_elements >= 0 and len(deduped_list) > max_elements:
        budget_dropped = len(deduped_list) - max_elements
        ranked = sorted(
            range(len(deduped_list)),
            key=lambda i: (-_priority_score(deduped_list[i]), i),
        )
        chosen_indices = sorted(ranked[:max_elements])
        kept = [deduped_list[i] for i in chosen_indices]

    # Stage 3: Semantic Structuring & Telemetry
    raw_chars = _json_len(raw_list) if raw_list else 0
    out_payload: dict[str, Any] = {"elements": kept}
    if context_header:
        out_payload["context_header"] = context_header
    compressed_chars = _json_len(out_payload) if raw_list else 0
    if raw_chars > 0:
        savings = max(0.0, min(100.0, (1.0 - compressed_chars / raw_chars) * 100.0))
        savings_pct = round(savings, 1)
    else:
        savings_pct = 0.0

    stats = CompressionStats(
        raw_count=raw_count,
        ghost_dropped=ghost_dropped,
        kept_count=len(kept),
        modal_isolated=modal_isolated,
        estimated_token_savings_pct=savings_pct,
        role_filtered=role_filtered,
        deduped=deduped,
        budget_dropped=budget_dropped,
        collapsed_background_count=bg_collapsed,
    )
    return CompressionResult(
        elements=kept,
        stats=stats,
        context_header=context_header,
    )
