"""One app, one task store and at most one acting turn at a time."""

import asyncio
import base64
import inspect
import json
import logging
import math
import os
import re
import struct
import subprocess
import sys
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from io import BytesIO

from PIL import Image

from .._jpeg import jpeg_size
from .._win32 import KeepAwake
from ..audio.stt import make_stt
from ..brain import BrainConfig
from ..capture.annotate import (
    GrayCache,
    crop_zoom_jpeg,
    diff_and_encode,
    draw_set_of_mark,
    format_ui_tree_compact,
    scale_ui_elements_to_frame,
)
from ..capture.ring import FrameRing
from ..clock import SessionClock
from ..decide import Question, get_decider
from ..providers import get_provider
from ..safety import Verdict
from ..tasks import TaskStore
from ..trace import (
    ActionTrace,
    current_trace,
    finish_trace,
    reset_action_trace,
    set_action_trace,
)
from ..types import Frame
from .dispatch import (
    DryRunOnly,
    SessionBrain,
    WireGate,
    WireSink,
    _ui_snapshot_of,
    scripted,
)
from .lease import ActionLease, BusyVoiceError, LeaseBusyError
from .ledger import ActivityLedger
from .program import (
    ACT_FAILURE_SNAPSHOT_ELEMENTS,
    DEFAULT_MAX_STEPS,
    collect_state_snapshot,
    extract_act_failure_context,
    normalize_subop_args,
    run_program,
)

logger = logging.getLogger(__name__)

HEADER = struct.Struct(">BdI")
MODES = {"dry-run", "background", "drive"}
# `window` ops that take the visible foreground. In Drive mode the native client
# shows its pre-drive confirmation first, so these wait for the user.
FOREGROUND_WINDOW_OPS = frozenset({"launch", "focus", "maximize", "restore"})
# UIA content can change without any window event, so a cached tree also expires by age.
AX_CACHE_TTL_S = 2.0
POINTER_WARMUP_TIMEOUT_S = 1.5
OBSERVE_DETAILS = ("brief", "normal", "full")
LAZY_OCR_MIN_UIA_ELEMENTS = 10
BRIEF_UI_LIMIT = 8
BRIEF_OCR_LIMIT = 12
BRIEF_WINDOW_LIMIT = 3
NORMAL_OCR_LIMIT = 60
FULL_OCR_LIMIT = 200
VALUE_STRING_LIMIT = 160
DETAIL_MAX_EDGE = {"brief": 960, "normal": 1366, "full": 1600}
STARTUP_FACTS_TIMEOUT_S = 0.25
_HARD_STOP_STEER = re.compile(
    r"(?:^|\b)(?:stopp?|abort|abbrechen|cancel|halt|sofort\s+stoppen)(?:\b|$)",
    re.I,
)
# `freefall ledger` and `freefall steer` reach `Session.call` from a terminal, so they
# do not mean that an MCP host drives the session.
CLI_OPS = frozenset({"ledger", "steer", "register_voice_host"})
VOICE_MEDIA_KIND = 3
CHUNK_BYTES = 9600  # 200 ms @ 24 kHz mono PCM16
HUD_TEXT_MAX = 240
# An app fills the clipboard only after `press ctrl+c` returned; wait before reading
# the clipboard's change counter, so the copy itself does not look like a foreign one.
CLIPBOARD_COPY_SETTLE_S = 0.3
DEFAULT_MICROPLANNER_MAX_ELEMENTS = 60
_SHELL_WINDOW_TITLES = frozenset({"taskbar", "program manager"})
_FREEFALL_OVERLAY_TITLE_PREFIXES = (
    "freefall pip",
    "freefall rdp",
    "freefall drive border",
)
_MIN_SUBSTANTIAL_WINDOW_WIDTH = 160
_MIN_SUBSTANTIAL_WINDOW_HEIGHT = 120


def _clipboard_sequence_number() -> int | None:
    """Return Windows' clipboard change counter, None where it is not available."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        # 0 means that this process may not access the clipboard.
        return int(ctypes.windll.user32.GetClipboardSequenceNumber()) or None
    except (AttributeError, OSError):
        return None


def encode_voice_pcm24k_frame(pcm_chunk: bytes, *, ts: float, seq: int) -> bytes:
    """Encode one binary Voice media frame (kind=3, 13-byte big-endian header).

    Matches `MediaKind::Voice = 3` / `HEADER_LEN = 13` in Rust
    `app-win/crates/freefall-core/src/media.rs` (`>BdI`: u8, f64, u32).
    """
    if not isinstance(pcm_chunk, (bytes, bytearray, memoryview)):
        raise TypeError("pcm_chunk must be bytes-like")
    header = struct.pack(
        ">BdI", VOICE_MEDIA_KIND, max(0.0, float(ts)), int(seq) & 0xFFFFFFFF
    )
    return header + bytes(pcm_chunk)


_TTS_NON_SENTENCE_END_RE = re.compile(
    r"(?:\b(?:z\.B|d\.h|z\.T|u\.a|e\.g|i\.e|Nr|ca|bzw|usw|Dr|St|Prof|Abs|Abb|S|etc|vs|Mr|Mrs|Ms|approx|ggf|evtl|inkl|vgl|Mio|Tel)\.$|\b\d+\.$)",
    re.IGNORECASE,
)


def _split_tts_phrases(text: str, *, min_chunk: int = 12) -> list[str]:
    """Split multi-sentence narration into short clauses for low time-to-first-audio."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    if len(parts) <= 1:
        return [cleaned]
    merged: list[str] = []
    for part in parts:
        if merged and (
            len(merged[-1]) < min_chunk
            or _TTS_NON_SENTENCE_END_RE.search(merged[-1]) is not None
        ):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged or [cleaned]


def _clean_hud_text(text: str, limit: int = HUD_TEXT_MAX) -> str:
    clean = " ".join(str(text or "").split())
    if limit > 0 and len(clean) > limit:
        if limit == 1:
            return clean[:1]
        clean = clean[: limit - 1].rstrip() + "\u2026"
    return clean


def _frame_size(frame) -> tuple[int, int] | None:
    """Return positive integer ``(width, height)`` for a frame pair, else None."""
    if not isinstance(frame, (list, tuple)) or len(frame) < 2:
        return None
    if isinstance(frame[0], bool) or isinstance(frame[1], bool):
        return None
    try:
        width = int(frame[0])
        height = int(frame[1])
    except (TypeError, ValueError, OverflowError):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def _observe_coord_metadata(
    frame_w: int,
    frame_h: int,
    image_w: int | None = None,
    image_h: int | None = None,
    *,
    cropped: bool = False,
) -> dict:
    """Tell the model exactly how its image relates to the wire frame.

    Coordinates always use the wire-frame pixel space. When the returned image
    is a downscaled copy, ship the exact scale so no mental math is needed;
    cropped images keep their existing crop_rect/coord_note contract.
    """
    out: dict = {"frame_size": [int(frame_w), int(frame_h)]}
    if image_w and image_h and image_w > 0 and image_h > 0:
        out["image_size"] = [int(image_w), int(image_h)]
        if image_w == frame_w and image_h == frame_h:
            out["coord_space"] = "1:1_frame_pixels"
        elif not cropped:
            out["coord_scale"] = [
                round(frame_w / image_w, 4),
                round(frame_h / image_h, 4),
            ]
    return out


def _render_observe_image(
    jpeg: bytes,
    *,
    crop,
    som_crop,
    zoom: float,
    max_edge: int | None,
    quality: int,
    elements: list[dict] | None = None,
) -> tuple[bytes, int, int]:
    """Crop/zoom/resize and optionally overlay Set-of-Mark boxes off the event loop."""
    jpeg_bytes, out_w, out_h = crop_zoom_jpeg(
        jpeg,
        crop=crop,
        zoom=zoom,
        max_edge=max_edge,
        quality=quality,
    )
    if elements:
        jpeg_bytes = draw_set_of_mark(
            jpeg_bytes,
            elements,
            crop=som_crop,
            zoom=zoom,
            quality=quality,
        )
    return jpeg_bytes, out_w, out_h


def _batch_ends_with_settle(lines: list[str]) -> bool:
    """True when the last non-empty batch line is a wait_settle command."""
    for raw in reversed(lines or []):
        text = str(raw or "").strip()
        if not text:
            continue
        text = re.sub(r"^(?:[-*>]+\s*|\d+[.)]\s+|`+)", "", text).strip().strip("`")
        return bool(re.match(r"(?i)^wait_settle(?:\s|$)", text))
    return False


def _pick_window_title(windows, *, require_substantial: bool = False) -> str:
    """Pick a focused window title, else the first titled (substantial) window."""
    titled: list[tuple[dict, str]] = []
    for window in windows or []:
        if not isinstance(window, dict):
            continue
        title = str(window.get("title") or "").strip()
        if title:
            titled.append((window, title))
    for window, title in titled:
        if window.get("focused"):
            return title
    for window, title in titled:
        if not require_substantial:
            return title
        title_low = title.lower()
        if title_low in _SHELL_WINDOW_TITLES or title_low.startswith(
            _FREEFALL_OVERLAY_TITLE_PREFIXES
        ):
            continue
        rect = window.get("rect")
        if isinstance(rect, (list, tuple)) and len(rect) >= 4:
            try:
                width = float(rect[2])
                height = float(rect[3])
            except (TypeError, ValueError, OverflowError):
                continue
            if (
                not math.isfinite(width)
                or not math.isfinite(height)
                or width < _MIN_SUBSTANTIAL_WINDOW_WIDTH
                or height < _MIN_SUBSTANTIAL_WINDOW_HEIGHT
            ):
                continue
        return title
    return ""


def _normalize_workspace_result(reply, op: str) -> dict:
    """Flatten Rust workspace.result envelopes to the local Brain shape."""
    if not isinstance(reply, dict):
        return {"ok": False, "op": op, "error": "workspace.op timed out"}
    result: dict = {}
    data = reply.get("data")
    if isinstance(data, dict):
        result.update(data)
    elif data is not None:
        result["result"] = data
    if not isinstance(data, dict):
        for key, value in reply.items():
            if key not in ("data", "req_id"):
                result.setdefault(key, value)
    result.pop("req_id", None)
    if "ok" in reply:
        result["ok"] = bool(reply.get("ok"))
    else:
        result.setdefault("ok", True)
    error = reply.get("error")
    if isinstance(error, str) and error.strip():
        result["error"] = error
    elif not result.get("ok", False):
        existing_error = result.get("error")
        if not isinstance(existing_error, str) or not existing_error.strip():
            result["error"] = "workspace.op failed"
    elif result.get("error") == "":
        result.pop("error", None)
    result.setdefault("op", op)
    return result


def _subop(op: str, args: dict) -> str:
    default = {
        "ui": "tree",
        "window": "list",
        "workspace": "status",
        "clipboard": "read",
        "browser": "snapshot",
    }.get(op, "")
    return str(args.get("subop") or default)


def _delegated_ui_args(sub: str, args: dict) -> dict:
    """Unwrap `ui` args for the office/macro/plan lanes, as `freefall_ui` does."""
    params = args.get("params")
    if params is not None and not isinstance(params, dict):
        raise ValueError(f"ui {sub} params must be an object")
    if sub == "plan":
        inner = {key: value for key, value in (params or {}).items() if key != "op"}
        inner["goal"] = (
            inner.get("goal") or args.get("goal") or args.get("query") or args.get("value")
        )
        return inner
    inner = normalize_subop_args(params or {})
    if "subop" not in inner and args.get("value"):
        inner["subop"] = args["value"]
    return inner


def _mutating_owner(op: str, args: dict) -> str | None:
    """Return the lease owner for a mutating call; read-only ops return None."""
    if op == "act" and args.get("background"):
        # Background act acquires and releases the lease inside its own task lifecycle.
        return None
    if op in ("act", "point", "run_task", "set_mode"):
        return "mcp"
    sub = _subop(op, args)
    if op == "ui" and sub == "macro":
        return _mutating_owner("macro", _delegated_ui_args(sub, args))
    if op == "ui" and sub == "act":
        return "mcp"
    if op == "window" and (sub in FOREGROUND_WINDOW_OPS or sub == "set_target"):
        return "mcp"
    if op == "clipboard" and sub == "write":
        return "mcp"
    if op == "browser" and sub in ("click", "fill", "press", "navigate", "eval"):
        return "mcp"
    if op == "workspace" and sub != "status":
        return "mcp"
    if op == "macro" and sub in ("replay", "replay_program", "auto_replay"):
        return "mcp"
    return None


def _action_summary(op: str, args: dict) -> str:
    lines = args.get("lines")
    if isinstance(lines, list) and lines:
        joined = " | ".join(str(line) for line in lines)
        return f"{op}: {joined}"[:500]
    sub = _subop(op, args)
    summary = f"{op} {sub}".strip()
    target = args.get("id") or args.get("target") or args.get("ref") or args.get("url")
    if target:
        summary += f" {target}"
    return summary[:500]


def _action_lines(op: str, args: dict) -> list[str]:
    lines = args.get("lines")
    if isinstance(lines, list):
        return [str(line) for line in lines]
    return []


def _summarize_narration(op: str, args: dict) -> str | None:
    """Concise, non-spammy HUD line for act/ui/plan/window operations."""
    if op == "act":
        explicit = args.get("say")
        if isinstance(explicit, str) and explicit.strip():
            return _clean_hud_text(explicit, HUD_TEXT_MAX)
        lines = args.get("lines")
        if not isinstance(lines, (list, tuple)):
            return None
        cleaned = [" ".join(str(line or "").split()) for line in lines]
        cleaned = [line for line in cleaned if line]
        if not cleaned:
            return None
        first = cleaned[0]
        if len(first) > 160:
            first = first[:159].rstrip() + "\u2026"
        suffix = f" (+{len(cleaned) - 1})" if len(cleaned) > 1 else ""
        return _clean_hud_text(f"Aktion: {first}{suffix}", HUD_TEXT_MAX)
    if op == "window":
        sub = str(args.get("subop") or "list").strip().lower()
        target = " ".join(str(args.get("exe") or args.get("target") or "").split())
        if not target:
            return None
        if sub == "launch":
            return _clean_hud_text(f"Oeffne {target}", HUD_TEXT_MAX)
        if sub == "focus":
            return _clean_hud_text(f"Fokus: {target}", HUD_TEXT_MAX)
        if sub == "maximize":
            return _clean_hud_text(f"Maximiere {target}", HUD_TEXT_MAX)
        if sub == "restore":
            return _clean_hud_text(f"Fenster wiederherstellen: {target}", HUD_TEXT_MAX)
        return None
    if op == "ui":
        sub = str(args.get("subop") or "tree").strip().lower()
        if sub == "act":
            action = " ".join(str(args.get("action") or "invoke").split())
            target = " ".join(str(args.get("id") or "").split())
            return _clean_hud_text(f"UI: {action} {target}".strip(), HUD_TEXT_MAX)
        if sub == "plan":
            raw = args.get("goal") or args.get("query") or args.get("value")
            goal = " ".join(str(raw or "").split())
            if goal:
                return _clean_hud_text(f"Plan: {goal}", HUD_TEXT_MAX)
        return None
    if op == "plan":
        raw = args.get("goal") or args.get("query")
        goal = " ".join(str(raw or "").split())
        if goal:
            return _clean_hud_text(f"Plan: {goal}", HUD_TEXT_MAX)
        return None
    return None


def _action_ok(result) -> bool:
    if isinstance(result, dict):
        if result.get("ok") is False:
            return False
        error = result.get("error")
        if isinstance(error, str) and error.strip():
            return False
    if isinstance(result, list):
        for item in result:
            text = str(item).lower()
            if any(word in text for word in ("denied", "error", "failed", "busy")):
                return False
    return True


_DIRTY_STEP_TOKENS = (
    "denied",
    "error",
    "failed",
    "busy",
    "aborted",
    "veto",
    "skipped",
    "interrupted",
    "blocked",
)


def _act_step_ok(item) -> bool:
    """Return True only for an explicitly clean act step result."""
    if isinstance(item, dict):
        if item.get("ok") is not True:
            return False
        if item.get("aborted"):
            return False
        error = item.get("error")
        if isinstance(error, str) and error.strip():
            return False
        for key in ("denied", "veto", "blocked"):
            if item.get(key):
                return False
        outcome = str(item.get("status") or item.get("verdict") or "").strip().lower()
        if outcome and any(token in outcome for token in _DIRTY_STEP_TOKENS):
            return False
        return True
    text = str(item or "").strip()
    if not text:
        return False
    low = text.lower()
    if any(token in low for token in _DIRTY_STEP_TOKENS):
        return False
    return "(ok" in low


def _act_batch_results_clean(results, expected_count: int) -> bool:
    if expected_count < 2:
        return False
    if not isinstance(results, (list, tuple)):
        return False
    if len(results) < expected_count:
        return False
    tail = results[-expected_count:]
    return all(_act_step_ok(item) for item in tail)


def _verify_blocked(verify_out) -> bool:
    if not isinstance(verify_out, dict):
        return False
    vt = verify_out.get("visual_transition")
    if isinstance(vt, dict) and str(vt.get("verdict") or "").strip().upper() == "VETO":
        return True
    candid = verify_out.get("candid_blocked")
    if isinstance(candid, dict) and bool(candid.get("blocked")):
        return True
    return False


def _program_replay_passed(outcome: dict) -> bool:
    """True when a replayed program finished and no act step was visually vetoed."""
    if outcome.get("ok") is not True:
        return False
    return not any(
        _verify_blocked(step["result"].get("verify"))
        for step in outcome.get("results") or []
        if isinstance(step.get("result"), dict)
    )


def point_command_line(instruction: str, lane: str = "auto") -> str:
    """Render one pointer instruction as the `point` DSL line."""
    if lane not in ("auto", "ground", "dexter"):
        raise ValueError("lane must be auto, ground, or dexter")
    quoted = instruction.replace("\\", "\\\\").replace('"', '\\"')
    return f'point "{quoted}"' if lane == "auto" else f'point via={lane} "{quoted}"'


def _point_telemetry(result, trace: ActionTrace | None) -> dict:
    """Flatten the pointer lane's `PointResult` into the `point` response fields.

    The grounder reports a completed zoom crop as action-trace notes, so
    `cascade_stage` is null when the second stage did not confirm the target.
    """

    def field(name: str):
        value = getattr(result, name, None)
        if value is None and trace is not None:
            value = trace.note_value(name)
        return value

    status = str(getattr(result, "status", None) or "unavailable")
    out: dict = {
        "ok": status in ("done", "pressed"),
        "status": status,
        "lane": getattr(result, "lane", None),
        "cascade_stage": field("cascade_stage"),
        "cascade_probes": field("cascade_probes"),
    }
    if not out["ok"]:
        out["error"] = str(getattr(result, "detail", None) or f"pointer {status}")
    confidence = field("confidence")
    if confidence is not None:
        out["confidence"] = confidence
    latency_ms = getattr(result, "latency_ms", None)
    if latency_ms is None and getattr(result, "step_ms", None):
        latency_ms = sum(result.step_ms)
    if latency_ms is not None:
        out["latency_ms"] = round(float(latency_ms), 1)
    return out


def _ui_target_refs(lines) -> list[tuple[str, str]]:
    """Extract semantic UIA targets from act lines via the shared command parser."""
    from ..commands import Command, Target, parse_line

    refs: list[tuple[str, str]] = []
    for line in lines or []:
        text = str(line or "")
        if not text.strip():
            continue
        try:
            parsed = parse_line(text)
        except Exception:
            continue
        if not isinstance(parsed, Command):
            continue
        target = parsed.args.get("target")
        if not isinstance(target, Target):
            continue
        if target.kind == "ui_id":
            value = str(target.value or "").strip()
            if value:
                refs.append(("ui_id", value))
        elif target.kind == "ui":
            value = str(target.value or "").strip()
            if value:
                refs.append(("name", value))
    return refs


def _element_matches_target_ref(element: dict, kind: str, value: str) -> bool:
    if kind == "ui_id":
        candidates = (
            element.get("id"),
            element.get("automation_id"),
            element.get("description"),
        )
        return any(str(candidate or "").strip() == value for candidate in candidates)
    name = str(
        element.get("title")
        or element.get("name")
        or element.get("label")
        or ""
    ).strip()
    return name == value


def _target_elements_for_lines(elements, lines) -> list[dict]:
    """Every UIA element matching a semantic target referenced by act lines."""
    target_refs = _ui_target_refs(lines)
    if not target_refs or not elements:
        return []
    matched: list[dict] = []
    for kind, value in target_refs:
        if not value:
            continue
        for element in elements:
            if isinstance(element, dict) and _element_matches_target_ref(
                element, kind, value
            ):
                matched.append(element)
    return matched


def _selectors_for_lines(elements, lines) -> list[dict[str, str]]:
    """Capture pre-action selector dicts for UIA targets referenced by act lines."""
    target_refs = _ui_target_refs(lines)
    if not target_refs or not elements:
        return []
    selectors: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for kind, value in target_refs:
        if not value:
            continue
        matched = None
        for element in elements:
            if isinstance(element, dict) and _element_matches_target_ref(
                element, kind, value
            ):
                matched = element
                break
        if matched is None:
            continue
        selector: dict[str, str] = {}
        role = str(matched.get("role") or "").strip()
        if role:
            selector["role"] = role
        name = str(
            matched.get("title")
            or matched.get("name")
            or matched.get("label")
            or ""
        ).strip()
        if name:
            selector["name"] = name
        aid = str(matched.get("automation_id") or matched.get("description") or "").strip()
        if not aid:
            aid = str(matched.get("id") or "").strip()
        if aid:
            selector["automation_id"] = aid
        if not selector:
            continue
        key_tuple = tuple(sorted(selector.items()))
        if key_tuple in seen:
            continue
        seen.add(key_tuple)
        selectors.append(selector)
    return selectors


def _bound_step_to_line(step) -> str:
    """Render a bound macro step into an executable command line."""
    if not isinstance(step, dict):
        return ""
    line = str(step.get("line") or "").strip()
    if line:
        return line
    action = str(step.get("action") or "").strip().lower()
    if not action:
        return ""
    target = step.get("target")
    text = step.get("text")
    if action == "type":
        if target is not None and text is not None:
            return f"type {str(target).strip()} {json.dumps(str(text))}"
        if text is not None:
            return f"type {json.dumps(str(text))}"
    if action == "click" and target is not None:
        return f"click {str(target).strip()}"
    if action in ("click", "double", "move") and "x" in step and "y" in step:
        return f"{action} {step['x']} {step['y']}"
    if action in ("press", "hold", "release"):
        keys = step.get("keys")
        if keys is None:
            keys = step.get("key")
        if isinstance(keys, (list, tuple)):
            key_text = "+".join(str(k) for k in keys)
        else:
            key_text = str(keys or "")
        return f"{action} {key_text}".strip()
    if action == "wait" and step.get("ms") is not None:
        return f"wait {int(step['ms'])}"
    if action in ("say", "done", "note", "point", "clipboard", "focus") and text is not None:
        return f"{action} {json.dumps(str(text))}"
    if target is not None:
        return f"{action} {str(target).strip()}"
    if text is not None:
        return f"{action} {json.dumps(str(text))}"
    return ""


def _compact_json(value) -> str:
    """Whitespace-free JSON for text the model reads."""
    return json.dumps(value, separators=(",", ":"))


def _import_pointer_module() -> None:
    """Load the pointer/HTTP modules off the event loop during warmup."""
    from .. import point  # noqa: F401


def _ui_diff(previous: list[dict] | None, current: list[dict]) -> dict:
    """Compact UIA diff between two observe turns, keyed by element id.

    `changed` lists only the fields that differ instead of a full copy of the
    element before and after; `removed` keeps identity, because the box of a
    gone element can no longer be clicked.
    """
    if previous is None:
        # No baseline yet: there is no change to report. Sending every
        # element as "added" would repeat the summary as a diff.
        return {}
    prev_map = {str(el.get("id", "")): el for el in previous}
    curr_map = {str(el.get("id", "")): el for el in current}
    changed = []
    for key, after in curr_map.items():
        before = prev_map.get(key)
        if before is None or before == after:
            continue
        fields = {
            name: [before.get(name), after.get(name)]
            for name in {**before, **after}
            if before.get(name) != after.get(name)
        }
        changed.append({"id": key, "title": after.get("title") or "", "fields": fields})
    out: dict = {}
    added = [el for el in current if str(el.get("id", "")) not in prev_map]
    removed = [
        {"id": str(el.get("id", "")), "title": el.get("title") or ""}
        for el in previous
        if str(el.get("id", "")) not in curr_map
    ]
    if added:
        out["added"] = added
    if removed:
        out["removed"] = removed
    if changed:
        out["changed"] = changed
    return out


def _element_refs(elements: list[dict]) -> list[dict]:
    """Elements whose body already ships elsewhere in this payload, by id."""
    return [{"id": str(el.get("id", ""))} for el in elements]


def _text_refs(lines: list[dict]) -> list[dict]:
    """OCR lines whose body already ships elsewhere in this payload, by text."""
    return [{"text": str(line.get("text") or "")} for line in lines]


def _element_label(element: dict) -> str:
    """Best human label for a compact UIA element or a window entry."""
    for key in ("title", "value", "role"):
        label = str(element.get(key) or "").strip()
        if label:
            return label
    return ""


def _collect_inline_verify_delta(
    before_ui: list[dict] | None, after_ui: list[dict] | None
) -> dict:
    """Compact added/changed/removed labels between two UIA snapshots.

    Keyed by element id so a relabelled control reads as
    ``"Farbe 1: Schwarz -> Farbe 1: Grün"`` instead of an unrelated add plus
    remove. Cheap enough to run inside ``act``, which saves the follow-up
    observe round-trip an agent would otherwise need to confirm the action.
    """

    def key(element: dict) -> str:
        return str(element.get("id") or _element_label(element))

    before = {key(el): el for el in (before_ui or []) if isinstance(el, dict)}
    after = {key(el): el for el in (after_ui or []) if isinstance(el, dict)}
    changed: list[str] = []
    for name, current in after.items():
        previous = before.get(name)
        if previous is None:
            continue
        was, now = _element_label(previous), _element_label(current)
        if was != now:
            changed.append(f"{was} -> {now}")
    return {
        "added": [_element_label(el) for name, el in after.items() if name not in before],
        "removed": [_element_label(el) for name, el in before.items() if name not in after],
        "changed": changed,
    }


def _ocr_diff(previous: list[dict] | None, current: list[dict]) -> dict:
    """OCR lines added or removed since the previous observe turn."""
    if previous is None:
        return {}

    def key(line: dict) -> tuple:
        return (
            str(line.get("text", "")),
            int(line.get("x", 0) or 0),
            int(line.get("y", 0) or 0),
            int(line.get("w", 0) or 0),
            int(line.get("h", 0) or 0),
        )

    prev_lines = [line for line in (previous or []) if isinstance(line, dict)]
    curr_lines = [line for line in current if isinstance(line, dict)]
    prev_keys = {key(line) for line in prev_lines}
    curr_keys = {key(line) for line in curr_lines}
    out: dict = {}
    added = [line for line in curr_lines if key(line) not in prev_keys]
    removed = [line for line in prev_lines if key(line) not in curr_keys]
    if added:
        out["added"] = added
    if removed:
        out["removed"] = removed
    return out


def _norm_num(value):
    """Integers instead of integral floats, so JSON stays compact."""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def _compact_value(value):
    """Drop nulls/empty containers/empty strings and normalize numbers."""
    if isinstance(value, dict):
        out: dict = {}
        for key, item in value.items():
            if item is None:
                continue
            if (
                key == "value"
                and isinstance(item, str)
                and len(item) > VALUE_STRING_LIMIT
            ):
                item = item[: VALUE_STRING_LIMIT - 3] + "..."
            compact = _compact_value(item)
            if compact is None:
                continue
            if isinstance(compact, str) and compact == "":
                continue
            if isinstance(compact, (list, dict)) and len(compact) == 0:
                continue
            out[key] = compact
        return out
    if isinstance(value, (list, tuple)):
        return [_compact_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _norm_num(value)
    return value


def _compact_ocr_line(line: dict) -> dict:
    """Short OCR line shape: text plus [x, y] and [w, h] coordinate pairs."""
    out: dict = {}
    text = str(line.get("text") or "")
    if text:
        out["text"] = text
    if all(k in line and line[k] is not None for k in ("x", "y", "w", "h")):
        out["xy"] = [_norm_num(line["x"]), _norm_num(line["y"])]
        out["wh"] = [_norm_num(line["w"]), _norm_num(line["h"])]
    else:
        for key in ("x", "y", "w", "h"):
            if line.get(key) is not None:
                out[key] = _norm_num(line[key])
    return out


def _compact_window(window: dict) -> dict:
    out: dict = {}
    for key in ("id", "title", "exe"):
        value = window.get(key)
        if value not in (None, ""):
            out[key] = _norm_num(value) if isinstance(value, (int, float)) else value
    rect = window.get("rect")
    if isinstance(rect, (list, tuple)) and len(rect) == 4:
        out["rect"] = [_norm_num(v) for v in rect]
    if window.get("focused") is not None:
        out["focused"] = bool(window["focused"])
    return out


def _present_ui_diff(
    raw: dict,
    *,
    detail: str,
    include_tree: bool,
    shipped_summary: list[dict],
) -> dict:
    """Serve the compact diff shape, referencing bodies already in this payload."""
    if not raw:
        return {}
    out: dict = {}
    if raw.get("changed"):
        out["changed"] = raw["changed"]
    if raw.get("removed"):
        out["removed"] = raw["removed"]
    added = raw.get("added") or []
    if added:
        if include_tree:
            out["added"] = [{"id": str(el.get("id", ""))} for el in added]
        elif detail == "brief":
            known = {str(el.get("id", "")) for el in shipped_summary}
            refs = [{"id": str(el.get("id", ""))} for el in added if str(el.get("id", "")) in known]
            bodies = [el for el in added if str(el.get("id", "")) not in known][:BRIEF_UI_LIMIT]
            shown = len(refs) + len(bodies)
            if shown:
                out["added"] = refs + bodies
            if len(added) > shown:
                out["added_more"] = len(added) - shown
        else:
            out["added"] = added
    return out


def _present_ocr_diff(
    raw: dict,
    *,
    detail: str,
    include_ocr: bool,
    shipped_ocr: list[dict],
) -> dict:
    """Reference OCR lines already shipped in `ocr`, else send compact lines."""
    if not raw:
        return {}
    out: dict = {}
    shipped_texts = {str(line.get("text") or "") for line in shipped_ocr}
    added = raw.get("added") or []
    if added:
        if include_ocr:
            out["added"] = [{"text": str(line.get("text") or "")} for line in added]
        else:
            refs = [
                {"text": str(line.get("text") or "")}
                for line in added
                if str(line.get("text") or "") in shipped_texts
            ]
            rest = [line for line in added if str(line.get("text") or "") not in shipped_texts]
            limit = BRIEF_OCR_LIMIT if detail == "brief" else len(rest)
            bodies = [_compact_ocr_line(line) for line in rest[:limit]]
            shown = len(refs) + len(bodies)
            if shown:
                out["added"] = refs + bodies
            if len(added) > shown:
                out["added_more"] = len(added) - shown
    removed = raw.get("removed") or []
    if removed:
        out["removed"] = [{"text": str(line.get("text") or "")} for line in removed]
    return out


def _ui_summary(elements: list[dict], limit: int = 32) -> list[dict]:
    """Actionable elements first, capped for text-first observations."""
    actionable = [el for el in elements if el.get("patterns")]
    other = [el for el in elements if not el.get("patterns")]
    return (actionable + other)[:limit]


@dataclass(frozen=True, slots=True)
class AxCacheBinding:
    """The window, UI epoch and time that a cached UIA tree describes."""

    root_hwnd: object | None
    ui_epoch: int
    captured_at: float


def _is_noisy_window_event(event: dict) -> bool:
    """True for Windows OLE helper-window destroy churn unrelated to user UI."""
    if str(event.get("kind") or "").strip().lower() != "window_destroy":
        return False
    title = str(event.get("title") or "").strip().lower()
    return title in {"olemainthreadwndname", "olechannelwnd"}


_MICROPLANNER_STATE_WORDS: frozenset[str] = frozenset({
    "checked",
    "unchecked",
    "indeterminate",
    "selected",
    "expanded",
    "collapsed",
})


def _format_microplanner_a11y_tree(compressed) -> str:
    """Render compressed A11y elements in Micro-Planner v4 `<role>#<id> '<label>' ...` format."""
    lines: list[str] = []
    if compressed.context_header:
        lines.append(compressed.context_header)
    for idx, el in enumerate(compressed.elements, start=1):
        role = str(el.get("role") or "ui").strip().lower() or "ui"
        eid = str(el.get("id") or f"e{idx}").strip().lstrip("#") or f"e{idx}"
        raw_title = (
            str(el.get("title") or "")
            .replace("\r", " ")
            .replace("\n", " ")
            .replace("'", "")
            .strip()
        )
        parts = [f"{role}#{eid}", f"'{raw_title[:64]}'"]
        value = el.get("value")
        if value not in (None, ""):
            val_text = (
                str(value)
                .replace("\r", " ")
                .replace("\n", " ")
                .replace("'", "")
                .strip()
            )
            if val_text:
                if val_text.lower() in _MICROPLANNER_STATE_WORDS:
                    parts.append(val_text.lower())
                elif val_text != raw_title:
                    parts.append(f"val='{val_text[:64]}'")
        flags = [k for k in ("focused", "checked", "selected", "expanded") if el.get(k) is True]
        if el.get("enabled") is False:
            flags.append("disabled")
        for flag in flags:
            if flag not in parts:
                parts.append(flag)
        box = el.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            parts.append(f"[{x},{y},{x + w},{y + h}]")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _text_summary(ui_summary: list[dict], windows: list[dict], ocr_lines: list[dict]) -> str:
    parts: list[str] = []
    for win in windows[:3]:
        title = str(win.get("title") or "").strip()
        if title:
            parts.append(f"window: {title}")
    for el in ui_summary[:12]:
        label = el.get("title") or el.get("value") or ""
        parts.append(f"{el.get('role', '')} {label!r} @{el.get('id', '')} {el.get('box')}")
    texts = [str(line.get("text") or "") for line in ocr_lines[:12] if line.get("text")]
    if texts:
        parts.append("ocr: " + " | ".join(texts))
    return "\n".join(parts)


class SessionGate(WireGate):
    """Wire gate that also asks when the clipboard changed after the risk assessment."""

    def ordered_verdict(self, cmd, v):
        v = super().ordered_verdict(cmd, v)
        if v.action == "allow" and not self.clipboard_known_safe:
            # The whole batch was assessed up front, when the clipboard was still trusted.
            rule = self.rule_check(cmd)
            if rule is not None:
                return rule
        return v


class Session:
    def __init__(
        self,
        cfg,
        ws=None,
        *,
        ledger=None,
        lease=None,
        stt_factory=None,
        voice_bus=None,
        voice_host_registry=None,
    ):
        self.ws = ws
        self.local = ws is None
        self.cfg = cfg
        self.id = "s_" + uuid.uuid4().hex
        self.clock = SessionClock()
        self.ring = FrameRing(cfg.ring_size)
        self._ui_event_seq: int = 0
        self._ui_event_signal: asyncio.Event = asyncio.Event()
        self.ledger = ledger if ledger is not None else ActivityLedger()
        self.lease = lease if lease is not None else ActionLease(self.ledger)
        if self.lease.ledger is None:
            self.lease.ledger = self.ledger
        self.tasks = TaskStore()
        self.mode = "dry-run"
        self.modes = {"dry-run"}
        self.consent = False
        self.serial = 0
        self.pending = {}
        self.audio = bytearray()
        self.job = None
        self.current = None
        self.stopping = False
        # Counts user stops and voice takeovers, so `run_program` never outlives one.
        self._stop_generation: int = 0
        self.stopped = set()
        self.state = {}
        self.held = set()
        self._clipboard_trusted = False
        self._clipboard_sequence: int | None = None
        self._clipboard_settle_timer: asyncio.TimerHandle | None = None
        self.status = "Listening"
        self.fresh_after = None
        self._voice_fresh_after = None
        self._pending_steer: list[str] = []
        # Set by the first MCP call: from then on speech corrects the MCP host's run
        # instead of starting the brain's own planner.
        self._mcp_driven = False
        self._active_mcp_calls: int = 0
        self._voice_bus = voice_bus
        self._voice_host_registry: dict = (
            voice_host_registry if voice_host_registry is not None else {}
        )
        self._voice_bridge_override = None
        self._active_batch: dict | None = None
        self._last_batch: dict | None = None
        from ..safety.gate import normalize_approval_mode

        self.approval_mode = normalize_approval_mode(
            getattr(cfg, "approval_mode", "per-task"), default="per-task"
        )
        self._task_approved = False
        self._task_label = ""
        self.capture = None
        self.transcription = None
        # One STT adapter per session: building one per utterance re-loaded the
        # local model weights for every phrase. `stt_factory` is the injection
        # point tests use; production goes through `make_stt`.
        self.stt_factory = stt_factory
        self._stt = None
        self._stt_guard: asyncio.Lock | None = None
        self._stt_warmed = False
        self._stt_warm_task: asyncio.Task | None = None
        self.stt_warm_ms = 0.0
        self.stt_warm_error = ""
        self._warmup_task: asyncio.Task | None = None
        self.warmup_ms = 0.0
        self.warmup_errors: list[str] = []
        self._pointer_facts: dict[str, str] = {}
        self._startup_task: asyncio.Task | None = None
        self._startup_line: str | None = None
        self._startup_sent = False
        self._startup_prompt_sent = False
        self._prefetch: dict[str, tuple[int, asyncio.Task]] = {}
        self._prefetch_tasks: set[asyncio.Task] = set()
        self.display = 0
        self.live = None
        # Set from session.create when the client limits itself to one app
        # (frames masked and cropped to its windows). The pointer lane needs
        # it: it must never see the whole display.
        self.target_app = None
        self.last_error = None
        self.capabilities = set()
        self.acted = []  # (t, verb, line) for every acknowledged mutating command
        self.media_seq = 0
        self.frame_guard = None  # optional per-frame privacy check (privacy.FrameGuard)
        self.ax_windows = []  # target window rects from the last ax.result, frame px
        self._ax_elements: list[dict] = []  # elements from the last ax.result
        self._ax_binding: AxCacheBinding | None = None
        # Counts invalidations, so a walk that started before one never fills the cache.
        self._ax_cache_generation: int = 0
        self.ax_frame = None  # [w, h] of the frame those rects belong to
        self._last_ax_state_id: str | None = None
        self._last_ax_root_hwnd = None
        self._last_ui_snapshot: list[dict] | None = None
        self._last_observed_jpeg: bytes | None = None
        self._diff_gray_cache = GrayCache(maxsize=2)
        self._last_ocr_lines: list[dict] | None = None
        self.guard_refresh = None
        self.guard_stopped = False
        self._pointer = None
        self._verifier = None
        self._verifier_init = False
        self._microplanner = None
        self._microplanner_init = False
        self._cdp = None
        self._workspace_manager = None
        self._voice_mode = getattr(cfg, "voice_mode", "off") or "off"
        self._voice_profile = getattr(cfg, "voice_backend", "fastlane-only") or "fastlane-only"
        self._voice_ptt_active = False
        self._voice_reflex_brain = None
        self._voice_router = None
        # HUD speech + pluggable TTS (V1: freefall_say / auto narration).
        self._tts_override = None  # tests can inject an adapter here
        self._tts_adapter = None
        self._tts_adapter_spec: str | None = None
        self._tts_unavailable_spec: str | None = None
        self._tts_task: asyncio.Task | None = None
        self._tts_pending: str | None = None
        self._tts_synthesis: asyncio.Task | None = None  # current or prefetched phrase
        self._tts_generation: int = 0
        self.recent_events = deque(maxlen=16)
        from .candid_control import ActionStateTracker, LocalLstcState
        from .epoch_guard import UiEpochTracker
        from .office_com import OfficeComAdapter

        self._epoch_tracker = UiEpochTracker()
        self._candid = ActionStateTracker(stagnation_limit=2)
        self._lstc = LocalLstcState()
        self._office_com = OfficeComAdapter()
        self._echopath = None
        self.telemetry = None  # also set by the bench for planner runs
        if getattr(cfg, "log_sessions", False):
            from ..telemetry import Telemetry

            self.telemetry = Telemetry(cfg.runs_dir, self.clock, session_id=self.id)

    @property
    def is_shared_hub(self) -> bool:
        return not self.local

    def record_activity(
        self,
        source: str,
        kind: str,
        summary: str,
        *,
        lines: list[str] | None = None,
        ok: bool = True,
        window: str | None = None,
        detail: dict | None = None,
    ) -> dict:
        return self.ledger.append(
            source=source,
            kind=kind,
            summary=summary,
            lines=lines or [],
            ok=ok,
            window=window if window is not None else self.target_app,
            detail=detail,
        )

    def record_voice_utterance(self, text: str, *, ok: bool = True) -> dict:
        return self.record_activity("voice", "utterance", text[:500], ok=ok)

    @property
    def _clipboard_known_safe(self) -> bool:
        """True while the clipboard still holds what this session put or copied there."""
        if not self._clipboard_trusted or self._clipboard_sequence is None:
            return self._clipboard_trusted
        current = _clipboard_sequence_number()
        return current is None or current == self._clipboard_sequence

    @_clipboard_known_safe.setter
    def _clipboard_known_safe(self, trusted: bool) -> None:
        """Trust or distrust the clipboard; the gate writes the trust back after each command.

        Writing back an unchanged trust keeps the recorded counter, so it cannot hide
        that someone else changed the clipboard in the meantime.
        """
        if not trusted:
            self._cancel_clipboard_settle()
            self._clipboard_trusted = False
            self._clipboard_sequence = None
            return
        if self._clipboard_trusted:
            return
        self._clipboard_trusted = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._record_clipboard_sequence()
            return
        # The copying app may still be filling the clipboard.
        self._clipboard_settle_timer = loop.call_later(
            CLIPBOARD_COPY_SETTLE_S, self._record_clipboard_sequence
        )

    def _trust_written_clipboard(self) -> None:
        """Trust content this session finished writing itself."""
        self._clipboard_trusted = True
        self._record_clipboard_sequence()

    def _record_clipboard_sequence(self) -> None:
        self._cancel_clipboard_settle()
        self._clipboard_sequence = _clipboard_sequence_number()

    def _cancel_clipboard_settle(self) -> None:
        if self._clipboard_settle_timer is not None:
            self._clipboard_settle_timer.cancel()
            self._clipboard_settle_timer = None

    def _echopath_store(self):
        if self._echopath is None:
            from pathlib import Path

            from ..config import _default_data_dir
            from .echopath import EchoPathStore

            # Verified macros replay without asking, so they never load from the
            # working directory, where a cloned repository could plant them.
            data_dir = Path(self.cfg.data_dir).expanduser()
            if not data_dir.is_absolute():
                data_dir = Path(_default_data_dir())
            self._echopath = EchoPathStore(data_dir / "echopath_macros.json")
        return self._echopath

    def _maybe_record_echopath_batch(
        self,
        *,
        lines: list[str],
        results,
        args: dict,
        verify_out=None,
        pre_process_name: str = "",
        pre_window_title: str = "",
        uia_selectors: list | None = None,
        uia_elements: list | None = None,
        post_process_name: str = "",
    ) -> None:
        """Learn clean verified multi-step act batches without affecting act."""
        try:
            if self.mode == "dry-run":
                return
            if bool(args.get("background", False)):
                return
            if bool(args.get("_skip_echopath_record", False)):
                return
            cleaned = [str(ln or "").strip() for ln in (lines or [])]
            semantic_count = sum(1 for ln in cleaned if ln)
            if semantic_count < 2:
                return
            if _verify_blocked(verify_out):
                return
            if not _act_batch_results_clean(results, len(cleaned)):
                return
            if uia_elements and any(
                el.get("is_password") is True
                for el in _target_elements_for_lines(uia_elements, cleaned)
            ):
                # Never auto-learn a macro that touched a password/protected field.
                return
            uia_expected = bool(uia_elements) or "ax.query" in self.capabilities
            if uia_expected and _ui_target_refs(cleaned) and not uia_selectors:
                # None of the batch's UIA targets resolved, or the UIA walk failed: fail
                # closed instead of storing a macro unchecked for password fields.
                return
            process_name = str(pre_process_name or "").strip()
            if not process_name:
                # Fail closed: no reliable foreground attribution means no recording.
                return
            post_proc = str(post_process_name or "").strip()
            if post_proc and post_proc.lower() != process_name.lower():
                return
            goal_tag = str(args.get("goal_tag") or args.get("goal") or "").strip()
            window_title = str(pre_window_title or "").strip()
            self._echopath_store().record_verified_batch(
                process_name=process_name,
                window_title=window_title,
                lines=cleaned,
                goal_tag=goal_tag,
                uia_selectors=list(uia_selectors or []),
            )
        except Exception as exc:
            logger.debug("echopath auto-record skipped: %s", exc, exc_info=True)

    @staticmethod
    def _save_program_macro(store, spec: dict) -> dict:
        """Persist a `freefall_run` program as a candidate macro, or say why not."""
        try:
            saved = store.save_program(
                name=spec.get("name") or spec.get("goal") or "",
                steps=spec.get("steps"),
                macro_id=spec.get("macro_id") or "",
                process_name=spec.get("process_name") or "",
                preconditions=spec.get("preconditions"),
                flexible_params=spec.get("flexible_params"),
            )
        except ValueError as exc:
            return {"ok": False, "code": "macro_rejected", "error": str(exc)}
        return {"ok": True, "macro": saved.to_dict()}

    async def _replay_program_macro(self, store, macro, params: dict) -> dict:
        """Replay one program macro and record its outcome; dry-run only simulates."""
        from .echopath import bind_params, replay_program_macro

        if self.mode == "dry-run":
            bound = bind_params(macro, params)
            return {
                "ok": True,
                "dry_run": True,
                "simulated": True,
                "lifecycle": macro.lifecycle,
                "passed": False,
                "steps": len(bound),
            }
        outcome = await replay_program_macro(macro, self, params)
        passed = _program_replay_passed(outcome)
        updated = store.record_outcome(macro.macro_id, passed)
        return {
            "ok": passed,
            "lifecycle": updated.lifecycle,
            "passed": passed,
            "steps": outcome["completed_steps"],
            "result": outcome,
        }

    def _record_action(
        self,
        source: str,
        op: str,
        args: dict,
        result=None,
        *,
        error: str | None = None,
    ) -> None:
        detail: dict = {"op": op}
        sub = _subop(op, args)
        if sub:
            detail["subop"] = sub
        if error:
            detail["error"] = error[:300]
        try:
            self.record_activity(
                source,
                "action",
                _action_summary(op, args),
                lines=_action_lines(op, args),
                ok=error is None and _action_ok(result),
                detail=detail,
            )
        except Exception:
            pass

    async def emit(self, kind, **data):
        if kind == "live.transcript" and data.get("role") == "user" and data.get("final"):
            text = str(data.get("text") or "").strip()
            if text:
                try:
                    self.record_voice_utterance(text)
                except Exception:
                    pass
        if self.ws is not None:
            await self.ws.send(
                json.dumps(
                    dict(
                        type=kind,
                        id="evt_" + uuid.uuid4().hex,
                        session=self.id,
                        ts=self.clock.now(),
                        data=data,
                    ),
                    allow_nan=False,
                )
            )

    async def emit_media(self, kind, payload):
        """Binary frame to the client (kind 3 = agent voice, PCM16 24 kHz)."""
        if self.ws is not None and payload:
            self.media_seq += 1
            await self.ws.send(HEADER.pack(kind, self.clock.now(), self.media_seq) + payload)

    def _voice_lang(self) -> str:
        value = getattr(self.cfg, "voice_lang", None)
        text = str(value or "").strip()
        return text or "de"

    def _get_tts_adapter(self):
        if self._tts_override is not None:
            return self._tts_override
        spec = str(getattr(self.cfg, "voice_tts", "off") or "off").strip()
        if spec.lower() in {"", "off", "none", "false", "0", "disabled"}:
            return None
        if self._tts_adapter is not None and self._tts_adapter_spec == spec:
            return self._tts_adapter
        if self._tts_unavailable_spec == spec:
            return None
        try:
            from ..audio.tts import make_tts
        except ImportError:
            self._tts_unavailable_spec = spec
            logger.debug("TTS backend module unavailable; HUD-only narration")
            return None
        try:
            adapter = make_tts(spec, self.cfg)
        except Exception as exc:
            self._tts_unavailable_spec = spec
            logger.warning("TTS backend %r unavailable: %s", spec, exc)
            return None
        if adapter is None:
            self._tts_unavailable_spec = spec
            return None
        self._tts_adapter = adapter
        self._tts_adapter_spec = spec
        self._tts_unavailable_spec = None
        return adapter

    async def _call_tts_synthesize(self, adapter, text: str):
        language = self._voice_lang()
        voice = getattr(self.cfg, "voice_tts_voice", None)
        fn = adapter.synthesize
        kwargs: dict = {"language": language, "voice": voice}
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None:
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if "language" not in params and not accepts_kwargs:
                kwargs.pop("language", None)
            if "voice" not in params and not accepts_kwargs:
                kwargs.pop("voice", None)
        outcome = fn(text, **kwargs)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return outcome

    async def _stream_tts_pcm(self, adapter, text: str, *, gen: int) -> int:
        """Speak `text` phrase by phrase and synthesize each next phrase ahead.

        Short phrases let the first clause start on the client speaker in
        ~250-500 ms instead of waiting for the entire paragraph.
        """
        phrases = _split_tts_phrases(text)
        if not phrases:
            return 0
        sent = 0
        synthesis = self._start_tts_synthesis(adapter, phrases[0])
        try:
            for next_phrase in [*phrases[1:], None]:
                try:
                    result = await synthesis
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    break  # A newer utterance cancelled this phrase, not the worker.
                if gen != self._tts_generation or self._tts_pending is not None:
                    break
                if next_phrase is not None:
                    synthesis = self._start_tts_synthesis(adapter, next_phrase)
                sent += await self._send_voice_pcm(result, gen=gen)
        finally:
            synthesis.cancel()
            await asyncio.gather(synthesis, return_exceptions=True)
        return sent

    def _start_tts_synthesis(self, adapter, phrase: str) -> asyncio.Task:
        """Synthesize one phrase in its own task, which `say_and_speak` can cancel."""
        self._tts_synthesis = asyncio.create_task(
            self._call_tts_synthesize(adapter, phrase)
        )
        return self._tts_synthesis

    async def _send_voice_pcm(self, result, *, gen: int | None = None) -> int:
        """Stream one synthesized phrase until a newer utterance supersedes it."""
        pcm = getattr(result, "pcm24k", None)
        if pcm is None and isinstance(result, (bytes, bytearray, memoryview)):
            pcm = result
        if not pcm:
            return 0
        pcm = bytes(pcm)
        ws = self.ws
        sent = 0
        for offset in range(0, len(pcm), CHUNK_BYTES):
            # `say_and_speak` flushes the client; no old frame may follow that.
            if (gen is not None and gen != self._tts_generation) or self._tts_pending is not None:
                break
            self.media_seq += 1
            frame = encode_voice_pcm24k_frame(
                pcm[offset : offset + CHUNK_BYTES], ts=self.clock.now(), seq=self.media_seq
            )
            if ws is not None:
                send_bytes = getattr(ws, "send_bytes", None)
                if callable(send_bytes):
                    await send_bytes(frame)
                else:
                    await ws.send(frame)
            sent += 1
        return sent

    async def _warm_tts_background(self) -> None:
        """Pre-load the configured TTS backend on connect so the first say has ~0 cold start."""
        adapter = self._get_tts_adapter()
        if adapter is None:
            return
        try:
            warm = getattr(adapter, "warm", None)
            if not callable(warm):
                warm = getattr(adapter, "warmup", None)
            if callable(warm):
                res = warm()
                if inspect.isawaitable(res):
                    await res
            else:
                await self._call_tts_synthesize(adapter, ".")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("TTS warmup skipped: %s", exc)

    async def _tts_worker(self, adapter) -> None:
        try:
            while True:
                text = self._tts_pending
                self._tts_pending = None
                gen = self._tts_generation
                if not text:
                    break
                try:
                    await self._stream_tts_pcm(adapter, text, gen=gen)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("TTS synthesis failed for %r: %s", text[:80], exc)
        except asyncio.CancelledError:
            raise

    def _schedule_tts(self, adapter, text: str) -> bool:
        self._tts_pending = text
        task = self._tts_task
        if task is None or task.done():
            try:
                self._tts_task = asyncio.get_running_loop().create_task(
                    self._tts_worker(adapter)
                )
            except RuntimeError:
                return False
        return True

    async def _cancel_tts(self) -> None:
        """Drop queued speech and end the worker together with its prefetched phrase."""
        self._tts_pending = None
        task, self._tts_task = self._tts_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _flush_client_voice(self) -> None:
        """Tell the client to drop the audio it buffered but has not played yet."""
        try:
            await self.emit("voice.flush")
        except Exception:
            logger.debug("voice.flush failed", exc_info=True)

    async def _close_tts(self) -> None:
        await self._cancel_tts()
        adapter, self._tts_adapter = self._tts_adapter, None
        self._tts_adapter_spec = None
        closer = getattr(adapter, "close", None)
        if callable(closer):
            try:
                outcome = closer()
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception as exc:
                logger.debug("TTS close failed: %s", exc)

    async def say_and_speak(
        self, text: str, *, speak: bool = True, speaker: str = "agent"
    ) -> dict:
        """Show a compact line in the top HUD and optionally speak it off-thread.

        ``speaker="user"`` renders the Sky-Blue ``Du: ...`` HUD echo and is
        never spoken by TTS. Synthesis and PCM24k binary streaming run in one
        serialized background task (``self._tts_task``) so ``act``/``ui``/
        ``observe`` never wait on the TTS backend. A new utterance supersedes one
        that is still being spoken and cuts it off on the client.
        """
        is_user = str(speaker).strip().lower() == "user"
        raw = "" if text is None else str(text)
        clean = _clean_hud_text(raw, HUD_TEXT_MAX - 4 if is_user else HUD_TEXT_MAX)
        if not clean:
            return {"ok": False, "error": "empty text"}
        display_text = ("Du: " + clean) if is_user else clean
        await self.emit("say", text=display_text)
        try:
            self.record_activity(
                "voice" if is_user else "mcp",
                "utterance" if is_user else "action",
                display_text[:HUD_TEXT_MAX],
                detail={"op": "say", "speaker": "user" if is_user else "agent"},
            )
        except Exception:
            logger.debug("say activity record failed", exc_info=True)
        scheduled = False
        if speak and not is_user:
            from ..audio.tts_local import sanitize_spoken_tts_text

            adapter = self._get_tts_adapter()
            spoken = sanitize_spoken_tts_text(clean)
            if adapter is not None and spoken:
                superseding = self._tts_task is not None and not self._tts_task.done()
                self._tts_generation += 1
                if superseding:
                    # Invalidate the old utterance and flush the client BEFORE
                    # queuing the new text so new PCM frames can never precede
                    # `voice.flush` on an async WebSocket.
                    self._tts_pending = None
                    if self._tts_synthesis is not None:
                        self._tts_synthesis.cancel()
                    await self._flush_client_voice()
                scheduled = self._schedule_tts(adapter, spoken)
        return {
            "ok": True,
            "text": display_text,
            "speaker": "user" if is_user else "agent",
            "speaking": scheduled,
        }

    def _summarize_narration(self, op: str, args: dict) -> str | None:
        return _summarize_narration(op, args)

    async def _emit_narration(self, op: str, args: dict) -> None:
        text = self._summarize_narration(op, args)
        if not text:
            return
        explicit = (
            op == "act"
            and isinstance(args.get("say"), str)
            and bool(args["say"].strip())
        )
        try:
            await self.say_and_speak(text, speak=explicit, speaker="agent")
        except Exception:
            logger.debug("HUD narration failed for %s", op, exc_info=True)

    async def label(self, value):
        if value in ("Paused", "Listening"):
            self.held.clear()
        if value != self.status:
            self.status = value
            await self.emit("computer.label.updated", label=value)

    async def request(self, key, kind, timeout, **data):
        future = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            await self.emit(kind, **data)
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            self.pending.pop(key, None)

    def resolve(self, key, value):
        future = self.pending.get(key)
        if future and not future.done():
            future.set_result(value)

    def validate_mode(self, mode):
        if mode not in MODES or mode not in self.modes:
            raise ValueError("mode unavailable on this client")
        if mode == "drive" and not self.consent:
            raise ValueError("drive requires explicit app consent")

    def scripted_ok(self, mode):
        """May a scripted model (fake:) send input in `mode`? Dry-run always.
        Otherwise only background mode for a client that limits capture and
        input to one declared app (`target_app`, e.g. FixtureApp in tests
        and benches): events then go to that app's pid and nowhere else."""
        return mode == "dry-run" or (mode == "background" and bool(self.target_app) and not self.local)

    async def create(self, data):
        modes = data.get("modes", [])
        displays = data.get("displays", [])
        if not isinstance(modes, list) or not isinstance(displays, list):
            raise ValueError("invalid session capabilities")
        if displays and (type(displays[0]["id"]) is not int or not 0 <= displays[0]["id"] <= 0xFFFFFFFF):
            raise ValueError("invalid display")
        self.modes = MODES.intersection(modes) | {"dry-run"}
        self.consent = data.get("drive_consent") is True
        self.mode = data.get("mode", "dry-run")
        if "approval_mode" in data and isinstance(data.get("approval_mode"), str):
            from ..safety.gate import normalize_approval_mode

            self.approval_mode = normalize_approval_mode(
                data.get("approval_mode"), default=self.approval_mode
            )
            self._task_approved = False
        self.validate_mode(self.mode)
        if data.get("displays"):
            self.display = data["displays"][0]["id"]
        self.capabilities = {c for c in data.get("capabilities", []) if isinstance(c, str)}
        target = data.get("target_app")
        if target is not None and not (isinstance(target, str) and len(target) <= 256 and target.isprintable()):
            raise ValueError("invalid target_app")
        self.target_app = target if isinstance(target, str) and target.strip() else None
        await self.emit(
            "session.created",
            session=self.id,
            brain="freefall/0.2",
            provider=self.cfg.provider,
            decider=self.cfg.decider,
        )
        await self.emit("computer.label.updated", label=self.status)
        self._start_stt_warm()
        self._start_warmup()
        self._start_startup_facts()

    # --------------------------------------------------------------- warmup
    def _warmup_failed(self, part: str, exc: BaseException) -> None:
        message = f"{part}: {type(exc).__name__}: {exc}"[:300]
        self.warmup_errors.append(message)
        logger.warning("session warmup failed (%s)", message)

    def _start_warmup(self) -> None:
        """Warm the click path off the session.create request path."""
        if self._warmup_task is not None and not self._warmup_task.done():
            return
        try:
            self._warmup_task = asyncio.get_running_loop().create_task(
                self._warm_session()
            )
        except RuntimeError:
            pass  # no event loop (unit tests): lazy creation still works

    async def _warm_session(self) -> None:
        started = self.clock.now()
        try:
            results = await asyncio.gather(
                self._warm_pointer_lanes(),
                self._warm_brain_modules(),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, asyncio.CancelledError):
                    raise result
                if isinstance(result, BaseException):
                    self._warmup_failed("warmup", result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._warmup_failed("warmup", exc)
        finally:
            self.warmup_ms = self._elapsed_ms(started)

    async def _warm_pointer_lanes(self) -> None:
        spec = (getattr(self.cfg, "pointer", "") or "").strip()
        if not spec or spec.lower() in ("off", "none"):
            self._pointer_facts = {"ground": "off", "dexter": "off"}
            return
        try:
            from ..point import pointer_urls

            names = list(pointer_urls(spec, self.cfg))
        except Exception:
            names = ["ground", "dexter"] if spec.lower().startswith("auto") else ["ground"]
        self._pointer_facts = {"ground": "off", "dexter": "off"}
        for name in names:
            if name in self._pointer_facts:
                self._pointer_facts[name] = "degraded"
        try:
            await asyncio.to_thread(_import_pointer_module)
        except Exception as exc:
            self._warmup_failed("pointer import", exc)
            return
        try:
            pointer = self.pointer()
        except Exception as exc:
            self._warmup_failed("pointer", exc)
            return
        if pointer is None:
            return
        lanes: list[tuple[str, object]] = []
        ground = getattr(pointer, "ground", None)
        dexter = getattr(pointer, "dexter", None)
        if ground is not None or dexter is not None:
            if ground is not None:
                lanes.append(("ground", ground))
            if dexter is not None:
                lanes.append(("dexter", dexter))
        else:
            lanes.append((str(getattr(pointer, "name", "pointer")), pointer))

        async def warm_lane(name: str, lane: object):
            warm = getattr(lane, "warm", None)
            if not callable(warm):
                return None
            result = await asyncio.wait_for(warm(), timeout=POINTER_WARMUP_TIMEOUT_S)
            logger.debug("pointer lane %s warmed: %s", name, result)
            return result

        results = await asyncio.gather(
            *(warm_lane(name, lane) for name, lane in lanes),
            return_exceptions=True,
        )
        for (name, _lane), result in zip(lanes, results):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                if name in self._pointer_facts:
                    self._pointer_facts[name] = "down"
                self._warmup_failed(f"{name} warmup", result)
            elif name in self._pointer_facts:
                self._pointer_facts[name] = "ok"

    async def _warm_brain_modules(self) -> None:
        cfg = self.cfg
        failures: list[tuple[str, Exception]] = []

        def warm() -> None:
            try:
                get_decider(cfg.decider, cfg)
            except Exception as exc:
                failures.append(("decider warmup", exc))
            provider_vendor = str(cfg.provider or "").split(":", 1)[0].strip().lower()
            if provider_vendor and provider_vendor != "mcp":
                try:
                    get_provider(cfg.provider, cfg)
                except Exception as exc:
                    failures.append(("provider warmup", exc))

        try:
            await asyncio.wait_for(
                asyncio.to_thread(warm), timeout=POINTER_WARMUP_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            self._warmup_failed(
                "brain warmup",
                TimeoutError(f"timed out after {POINTER_WARMUP_TIMEOUT_S:g} s"),
            )
        except Exception as exc:
            self._warmup_failed("brain warmup", exc)
        for part, exc in failures:
            self._warmup_failed(part, exc)

    async def _close_warmup(self) -> None:
        task, self._warmup_task = self._warmup_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _start_startup_facts(self) -> None:
        if self._startup_task is not None and not self._startup_task.done():
            return
        if self._startup_line is not None:
            return
        try:
            loop = asyncio.get_running_loop()
            self._startup_task = loop.create_task(self._collect_startup_facts())
            if self._get_tts_adapter() is not None and (
                self._tts_task is None or self._tts_task.done()
            ):
                loop.create_task(self._warm_tts_background())
        except RuntimeError:
            pass  # no event loop (unit tests)

    def _pointer_facts_snapshot(self) -> dict[str, str]:
        if self._pointer_facts:
            return dict(self._pointer_facts)
        spec = (getattr(self.cfg, "pointer", "") or "").strip()
        if not spec or spec.lower() in ("off", "none"):
            return {"ground": "off", "dexter": "off"}
        try:
            from ..point import pointer_urls

            names = list(pointer_urls(spec, self.cfg))
        except Exception:
            names = ["ground", "dexter"] if spec.lower().startswith("auto") else ["ground"]
        facts = {"ground": "off", "dexter": "off"}
        for name in names:
            if name in facts:
                facts[name] = "degraded"
        return facts

    async def _collect_startup_facts(self) -> None:
        """Build the one-line lane health fact once, off the create path."""
        try:
            warm = self._warmup_task
            if warm is not None and warm is not asyncio.current_task() and not warm.done():
                try:
                    await asyncio.wait_for(asyncio.shield(warm), 2.0)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
            pointer = self._pointer_facts_snapshot()
            try:
                from ..cli import lane_health

                extra = await asyncio.wait_for(
                    asyncio.to_thread(lane_health, self.cfg, set(self.capabilities)),
                    0.5,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                extra = {"cdp": "degraded", "mic": "degraded", "ocr": "degraded"}
            facts = {
                "ground": "off",
                "dexter": "off",
                "cdp": "degraded",
                "mic": "degraded",
                "ocr": "degraded",
            }
            facts.update({k: str(v) for k, v in extra.items() if k in ("cdp", "mic", "ocr")})
            facts.update({k: str(v) for k, v in pointer.items() if k in ("ground", "dexter")})
            from ..brain.prompt import startup_line

            self._startup_line = startup_line(facts)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("startup facts failed", exc_info=True)

    async def _ensure_startup_facts(self, timeout: float | None = None) -> str | None:
        if self._startup_line is not None:
            return self._startup_line
        self._start_startup_facts()
        task = self._startup_task
        if task is not None and timeout is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
            except Exception:
                pass
        return self._startup_line

    async def _close_startup(self) -> None:
        task, self._startup_task = self._startup_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _close_prefetch(self) -> None:
        tasks = list(self._prefetch_tasks)
        self._prefetch.clear()
        self._prefetch_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def media(self, msg):
        kind, ts, seq = HEADER.unpack_from(msg)
        if not math.isfinite(ts) or ts < 0:
            raise ValueError('invalid timestamp')
        payload = msg[HEADER.size :]
        if kind == 2 and self.live is not None:
            if len(payload) % 2:
                raise ValueError("invalid PCM16")
            self.live.feed_audio(payload)
            return
        if kind == 2:
            if len(payload) % 2 or len(self.audio) + len(payload) > 24000 * 2 * 120:
                self.audio.clear()
                raise ValueError("invalid or oversized PCM16")
            self.audio.extend(payload)
            return
        if kind != 1 or (self.ring.newest() and seq <= self.ring.seq):
            raise ValueError("invalid frame kind or sequence")
        w, h = jpeg_size(payload)
        if w * h > 16000000:
            raise ValueError("frame too large")
        if self.frame_guard is not None and not self.frame_guard(payload):
            # Dropped before the ring, so no model ever sees it. A tripped
            # guard ends Live and any task at once; a frame of a new size
            # (the capture region changed) needs fresh window rects.
            g = self.frame_guard
            work = None
            if g.tripped and not self.guard_stopped:
                self.guard_stopped = True
                work = self.stop_for_guard()
            elif not g.tripped and g.unknown and (self.guard_refresh is None or self.guard_refresh.done()):
                work = self.refresh_guard()
            if work is not None:
                try:
                    self.guard_refresh = asyncio.get_running_loop().create_task(work)
                except RuntimeError:
                    work.close()  # no event loop (unit tests)
            return
        prev = self.ring.newest()
        self.ring.push(
            Frame(
                payload,
                w,
                h,
                self.clock.now(),
                changed=not prev or prev.jpeg != payload,
                meta={"client_ts": ts, "display": self.display},
            ),
            seq=seq,
        )

    def guard_tripped(self):
        return self.frame_guard is not None and bool(self.frame_guard.tripped)

    async def stt(self):
        """This session's STT adapter, built and warmed once, then reused.

        Local adapters load their weights per instance, so the old one-per-
        utterance construction paid the model load again for every phrase.
        Concurrent callers share one build; a warm-up failure is remembered and
        left to `transcribe` to report, exactly as before.
        """
        if self._stt is not None and self._stt_warmed:
            return self._stt
        if self._stt_guard is None:
            self._stt_guard = asyncio.Lock()
        async with self._stt_guard:
            if self._stt is None:
                factory = self.stt_factory or make_stt
                self._stt = factory(self.cfg.stt, self.cfg)
            if not self._stt_warmed:
                started = self.clock.now()
                try:
                    warm = getattr(self._stt, "warm", None)
                    if warm is not None:
                        await warm()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Warm-up is best effort: local weights can be missing, and
                    # transcribe() still reports that per utterance, as before.
                    self.stt_warm_error = f"{type(exc).__name__}: {exc}"[:300]
                finally:
                    self.stt_warm_ms = self._elapsed_ms(started)
                self._stt_warmed = True
            return self._stt

    async def _warm_stt_in_background(self):
        try:
            await self.stt()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.stt_warm_error = f"{type(exc).__name__}: {exc}"[:300]

    def _start_stt_warm(self):
        """Warm the adapter during session setup, off the request path."""
        if self._stt_warm_task is not None and not self._stt_warm_task.done():
            return
        try:
            self._stt_warm_task = asyncio.get_running_loop().create_task(
                self._warm_stt_in_background()
            )
        except RuntimeError:
            pass  # no event loop (unit tests): the first utterance warms it

    async def _close_stt(self):
        task, self._stt_warm_task = self._stt_warm_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        instance, self._stt = self._stt, None
        self._stt_warmed = False
        closer = getattr(instance, "close", None)
        if callable(closer):
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                self.last_error = f"stt close: {type(exc).__name__}: {exc}"[:300]

    def _has_external_voice_host(self) -> bool:
        if self._voice_bridge_override is not None:
            return True
        if self._voice_bus is not None and self._voice_bus.has_live_clients():
            return True
        if self._voice_host_registry.get("target") or self._voice_host_registry.get("paseo_agent_id"):
            return True
        if str(getattr(self.cfg, "voice_bridge_target", "") or "").strip():
            return True
        spec = str(getattr(self.cfg, "voice_bridge", "auto") or "").strip().lower()
        return spec not in ("", "auto", "off", "none", "disabled", "false", "0")

    def _resolve_voice_bridge_target(self) -> str:
        registered = (
            str(self._voice_host_registry.get("target") or "").strip()
            or str(self._voice_host_registry.get("paseo_agent_id") or "").strip()
        )
        if registered:
            return registered
        configured = str(getattr(self.cfg, "voice_bridge_target", "") or "").strip()
        if configured:
            return configured
        spec = str(getattr(self.cfg, "voice_bridge", "auto") or "").strip().lower()
        if spec == "paseo":
            return os.environ.get("PASEO_AGENT_ID", "").strip()
        return ""

    async def _push_voice_to_host(self, text: str, *, stop: bool = False):
        from .voice_bridge import VoiceDeliveryResult, VoiceUtterance, make_voice_bridge

        adapter = self._voice_bridge_override
        if adapter is None:
            spec = str(getattr(self.cfg, "voice_bridge", "auto") or "auto")
            try:
                adapter = make_voice_bridge(
                    spec,
                    self.cfg,
                    subscriber_bus=self._voice_bus,
                )
            except Exception as exc:
                return VoiceDeliveryResult(
                    delivered=False,
                    backend="error",
                    error=f"{type(exc).__name__}: {exc}"[:240],
                )
        if adapter is None:
            return VoiceDeliveryResult(
                delivered=False,
                backend="off",
                detail="voice bridge disabled",
            )
        utterance = VoiceUtterance.create(
            text,
            mode="interrupt" if stop else "steer",
            stop=stop,
        )
        target = self._resolve_voice_bridge_target()
        try:
            return await adapter.deliver(utterance, target=target)
        except Exception as exc:
            return VoiceDeliveryResult(
                delivered=False,
                backend=getattr(adapter, "name", "unknown"),
                target=target,
                error=f"{type(exc).__name__}: {exc}"[:240],
            )

    def _remove_delivered_steer(self, queued_text: str) -> None:
        """Remove one just-delivered utterance from _pending_steer to prevent duplicates."""
        for idx in range(len(self._pending_steer) - 1, -1, -1):
            if self._pending_steer[idx] == queued_text:
                del self._pending_steer[idx]
                return

    async def _route_voice_utterance(
        self,
        text: str,
        *,
        allow_local_start: bool = True,
    ):
        cleaned = str(text or "").strip()
        if not cleaned:
            return None
        in_flight = (
            self._active_mcp_calls > 0
            or bool(self._active_batch)
            or (self.job is not None and not self.job.done())
        )
        if in_flight:
            await self.steer(cleaned, mode="auto")
            return None
        if self._mcp_driven or self._has_external_voice_host() or not allow_local_start:
            is_stop = bool(_HARD_STOP_STEER.search(cleaned[:500]))
            steer_res = await self.steer(cleaned, mode="auto")
            queued_text = str(steer_res.get("steered") or cleaned[:500])
            delivery = await self._push_voice_to_host(queued_text, stop=is_stop)
            if delivery.delivered:
                self._remove_delivered_steer(queued_text)
                try:
                    await self.emit(
                        "voice.state",
                        state="idle",
                        detail=f'Gesendet via {delivery.backend} ({delivery.target}): "{queued_text}"'[:240],
                    )
                except Exception:
                    logger.debug("voice.state delivery emit failed", exc_info=True)
            return delivery
        await self.start(cleaned)
        return None

    async def listen(self, pcm):
        """Transcribe one utterance and act on it.

        While an MCP tool call or local job is in flight, the utterance returns
        in-band via ``steering``. When the host is idle or between tool calls,
        a connected subscriber (Pi/Claude/Codex) or Paseo bridge delivers it
        directly without duplicating it in ``_pending_steer``. Otherwise it
        starts a task for the brain's own planner.
        """
        try:
            stt = await self.stt()
            text = await self._transcribe_stt(stt, pcm, 24000)
            if text.strip() and not self.guard_tripped():
                try:
                    await self.emit("say", text=f"Du: {text.strip()[:180]}")
                except Exception:
                    logger.debug("user HUD say failed", exc_info=True)
                self.record_voice_utterance(text.strip())
                await self._route_voice_utterance(text.strip(), allow_local_start=True)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]  # local only, for logs and benches
            await self.emit(
                "error", code="audio", message="Cannot transcribe or start task"
            )

    async def _transcribe_stt(self, stt, pcm: bytes, rate: int) -> str:
        """Call an STT adapter, forwarding the configured voice language when supported."""
        language = self._voice_lang()
        fn = stt.transcribe
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None:
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            kwargs: dict = {}
            if "language" in params or accepts_kwargs:
                kwargs["language"] = language
            if "rate" in params:
                outcome = fn(pcm, rate, **kwargs)
            elif "sample_rate" in params or accepts_kwargs:
                outcome = fn(pcm, sample_rate=rate, **kwargs)
            else:
                outcome = fn(pcm, rate, **kwargs)
        else:
            try:
                outcome = fn(pcm, rate, language=language)
            except TypeError:
                outcome = fn(pcm, rate)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return str(outcome or "")

    async def receive(self, msg):
        if isinstance(msg, bytes):
            self.media(msg)
            return
        event = json.loads(msg)
        d = event["data"]
        if not isinstance(d, dict):
            raise ValueError("invalid event data")
        match event["type"]:
            case "media.frame.meta":
                if type(d["seq"]) is not int or ("display" in d and (
                    type(d["display"]) is not int or not 0 <= d["display"] <= 0xFFFFFFFF
                )):
                    raise ValueError("invalid frame metadata")
                for f in self.ring.latest(self.cfg.ring_size):
                    if f.seq == d["seq"]:
                        f.meta.update(
                            {
                                k: d[k]
                                for k in ("display", "scale", "changed_rect", "region", "windows")
                                if k in d
                            }
                        )
            case "input.audio.end":
                if (
                    not self.audio
                    or self.transcription
                    and not self.transcription.done()
                ):
                    raise ValueError("missing audio or busy")
                self.transcription = asyncio.create_task(self.listen(bytes(self.audio)))
                self.audio.clear()
            case "input.text.append":
                await self.start(d["text"])
            case "client.state":
                held = d.get("held", [])
                if not isinstance(held, list) or not all(isinstance(k, str) for k in held):
                    raise ValueError("invalid held keys")
                self.state.update(d)
                if "drive_consent" in d:
                    self.consent = d["drive_consent"] is True
                    if not self.consent and self.mode == "drive":
                        await self.stop()
                        self.mode = "dry-run"
                if "approval_mode" in d and isinstance(d.get("approval_mode"), str):
                    from ..safety.gate import normalize_approval_mode

                    next_mode = normalize_approval_mode(
                        d.get("approval_mode"), default=self.approval_mode
                    )
                    if next_mode != self.approval_mode:
                        self.approval_mode = next_mode
                        self._task_approved = False
            case "computer.command.results":
                for r in d["results"]:
                    if r["cmd_id"] in self.pending:
                        self.resolve(r["cmd_id"], r)
            case "confirm.reply":
                if d["confirm_id"] != getattr(self, "cmd_id", None):
                    self.resolve(d["confirm_id"], d["approved"] is True)
            case "computer.input.nack":
                await self.stop()
                if d.get("scope") == "escape":
                    await self.live_stop()  # Esc twice ends the live session too
            case "live.start":
                await self.live_start(d.get("provider"))
            case "live.stop":
                await self.live_stop()
            case "ax.result":
                self.resolve(d["query_id"], d)
            case "ax.act.result":
                self.resolve(d["req_id"], d)
            case "ocr.result":
                self.resolve(d["query_id"], d)
            case "capture.crop.result":
                self.resolve(d["id"], d)
            case "window.op.result":
                self.resolve(d["req_id"], d)
            case "clipboard.result":
                self.resolve(d["req_id"], d)
            case "workspace.result":
                self.resolve(d["req_id"], d)
            case "window.event" | "ui.changed":
                if not _is_noisy_window_event(d):
                    self.recent_events.append(dict(d))
                    known_epoch = self._epoch_tracker.epoch
                    if self._epoch_tracker.record_event(d) != known_epoch:
                        self._invalidate_ax_cache()
                    self._signal_ui_event()
            case "voice.mode":
                mode = str(d.get("mode") or "off").strip().lower()
                profile = str(d.get("profile") or self._voice_profile or "fastlane-only").strip().lower()
                if profile != self._voice_profile:
                    await self._close_voice_reflex()
                    self._voice_router = None
                self._voice_mode = mode
                self._voice_profile = profile
                await self.emit(
                    "voice.state",
                    state="armed" if mode != "off" else "idle",
                    mode=mode,
                    detail=profile,
                )
            case "voice.ptt":
                active = bool(d.get("active"))
                mode = str(d.get("mode") or self._voice_mode or "ptt").strip().lower()
                if active:
                    self._voice_ptt_active = True
                    self.audio.clear()
                    await self.emit("voice.state", state="recording", mode=mode)
                else:
                    self._voice_ptt_active = False
                    pcm = bytes(self.audio)
                    self.audio.clear()
                    if pcm:
                        await self.emit("voice.state", state="transcribing", mode=mode)
                        self.transcription = asyncio.create_task(
                            self._handle_voice_ptt_audio(pcm, mode)
                        )
                    else:
                        await self.emit("voice.state", state="idle", mode=mode)
            case "task.activate" | "task.dismiss" | "task.finish":
                key = int(d["task_id"])
                if not self.tasks.get(key):
                    raise ValueError("unknown task")
                if self.current == key or (
                    event["type"] == "task.activate"
                    and self.job
                    and not self.job.done()
                ):
                    await self.stop()
                if event["type"] == "task.activate":
                    await self.start(self.tasks.get(key).title, key=key)
                else:
                    self.tasks.done(key)
                    if event["type"] == "task.dismiss":
                        self.stopped.add(key)
                    else:
                        self.stopped.discard(key)
                    await self.publish_tasks()
            case _:
                raise ValueError("unknown event")

    def describe(self, t):
        if t is None:
            raise ValueError("unknown task")
        return dict(
            task_id=t.id,
            title=t.title,
            state="stopped" if t.id in self.stopped else t.status,
            notes=self.tasks.notes(t.id),
        )

    async def publish_tasks(self):
        for t in self.tasks.list():
            await self.emit("task.updated", **self.describe(t))

    def _recent_tasks(self, done_limit: int = 6) -> list[dict]:
        """Tasks as the observe payload shows them: every open task plus a short
        window of the finished history, so a long session stops resending every
        task it ever ran on each turn. `freefall_tasks` still returns all."""
        tasks = self.tasks.list()
        done = [t.id for t in tasks if t.status == "done"]
        keep_done = set(done[-done_limit:]) if done_limit > 0 else set()
        out: list[dict] = []
        for t in tasks:
            if t.status != "done":
                out.append(_compact_value(self.describe(t)))
                continue
            if t.id not in keep_done:
                continue
            desc = self.describe(t)
            notes = desc.pop("notes", None) or []
            one_line = " ".join(str(notes[-1]).split()) if notes else ""
            if one_line:
                desc["summary"] = one_line[:160]
            out.append(_compact_value(desc))
        return out

    async def _pointer_ui_snapshot(self, fresh: bool = False) -> tuple[tuple[str, ...], ...] | None:
        """Compact UIA fingerprint for verifying clicks that update a remote control (e.g. Paint Color 1)."""
        try:
            elements = await self.ax_query(fresh=fresh)
        except Exception:
            return None
        return _ui_snapshot_of(elements)

    def pointer(self):
        """The pointer lane (Deixis/Holo + Dexter).

        Available when scoped to a target app OR in consented live Drive mode
        (full-display control), so `point "..."` works in both Background and Drive.
        """
        drive_allowed = self.mode == "drive" and self.consent
        if not self.cfg.pointer or (not self.target_app and not drive_allowed) or (self.local and not self.consent):
            return None
        if self._pointer is None:
            from ..point import get_pointer

            self._pointer = get_pointer(self.cfg.pointer, self.cfg, persistent=True)
            if self._pointer is not None and hasattr(self._pointer, "ui_snapshot_fn"):
                self._pointer.ui_snapshot_fn = self._pointer_ui_snapshot
            if self._pointer is not None:
                for lane in (self._pointer, getattr(self._pointer, "ground", None)):
                    if lane is not None and hasattr(lane, "native_crop_fn"):
                        lane.native_crop_fn = self.capture_crop
        return self._pointer

    async def capture_crop(
        self,
        crop_box: tuple[int, int, int, int],
        *,
        quality: int = 88,
        max_edge: int = 0,
    ) -> bytes | None:
        """Fetch a native-resolution JPEG crop from the client when supported."""
        if "capture.crop" not in self.capabilities:
            return None
        if getattr(self, "frame_guard", None) is not None:
            return None
        key = "crop_" + uuid.uuid4().hex
        reply = await self.request(
            key,
            "capture.crop",
            1.5,
            id=key,
            box=[int(v) for v in crop_box],
            quality=int(quality),
            max_edge=int(max_edge),
        )
        if not isinstance(reply, dict) or not reply.get("ok"):
            return None
        raw_b64 = reply.get("jpeg_b64")
        if not isinstance(raw_b64, str) or not raw_b64:
            return None
        try:
            return base64.b64decode(raw_b64)
        except Exception:
            return None

    def brain(self, provider=None, decider=None, planning=False, *, consume_steer: bool = True):
        """planning=True: the provider writes the lines (a task), not the owner (`act`)."""
        cfg = self.cfg
        if decider is None and not planning:
            try:
                decision = get_decider(cfg.decider, cfg)
            except Exception:
                decision = get_decider("local", cfg)
        else:
            decision = get_decider(decider or cfg.decider, cfg)

        chosen_provider_spec = provider or cfg.provider
        is_scripted = planning and scripted(chosen_provider_spec)
        if provider is None and not planning:
            try:
                chosen_provider = get_provider(chosen_provider_spec, cfg)
            except Exception:
                from ..providers.fake import FakeProvider

                chosen_provider = FakeProvider()
        else:
            chosen_provider = get_provider(chosen_provider_spec, cfg)

        sink = WireSink(self, scripted=is_scripted)
        sink.held.keys = list(self.state.get("held", []))
        b = SessionBrain(
            provider=chosen_provider,
            decider=decision,
            ring=self.ring,
            executor=sink,
            clock=self.clock,
            tasks=self.tasks,
            gate=SessionGate(self, decision),
            printer=lambda _: None,
            pointer=self.pointer(),
            telemetry=self.telemetry,
            config=BrainConfig(
                dry_run=self.mode == "dry-run",
                max_turns=cfg.max_turns,
                max_seconds=cfg.max_seconds,
                max_tokens=cfg.max_tokens,
                frames_per_turn=cfg.frames_per_turn,
                app_response_timeout_s=cfg.app_response_timeout_s,
                coordinate_space=cfg.coordinate_space,
            ),
        )
        if self.state:
            b.hints.append(
                "Client state (untrusted): " + _compact_json(self.state)[:1024]
            )
        if consume_steer:
            steering = self.consume_steering()
            if steering:
                b.hints.append(
                    "User steering (apply before the next action): "
                    + _compact_json(steering)[:1024]
                )
        if self._startup_line is not None and not self._startup_prompt_sent:
            b.hints.append(self._startup_line)
            self._startup_prompt_sent = True
        return b

    def idle(self):
        if self.stopping or self.job and not self.job.done():
            raise ValueError("busy, stop the active task first")

    async def start(self, text, mode=None, provider=None, decider=None, key=None):
        self.idle()
        if not text.strip():
            raise ValueError("empty task")
        self.validate_mode(mode or self.mode)
        # A scripted planner (fake:demo and friends) replays fixed clicks and
        # keys without looking at the screen: never let them reach a real app.
        if scripted(provider or self.cfg.provider) and not self.scripted_ok(mode or self.mode):
            raise DryRunOnly()
        previous = self.mode
        self.mode = mode or self.mode
        self._task_approved = False
        self._task_label = text.strip()[:160]
        try:
            b = self.brain(provider, decider, planning=True)
        except Exception:
            self.mode = previous
            raise
        t = self.tasks.activate(key) if key else self.tasks.add(text, activate=True)
        if self.telemetry:
            self.telemetry.event("task_start", task_id=t.id, mode=self.mode)
        self.stopped.discard(t.id)
        self.current = t.id
        self.job = asyncio.create_task(self.plan(b, t))
        return self.describe(t)

    async def fresh(self):
        if self.fresh_after is not None:
            if not await self.ring.wait_for(lambda f: f.t > self.fresh_after, 5):
                raise ValueError("waiting for a fresh frame")
            self.fresh_after = None

    async def plan(self, b, t):
        try:
            token = self.lease.acquire("task")
        except (BusyVoiceError, LeaseBusyError):
            self.stopped.add(t.id)
            self.tasks.done(t.id)
            if self.current == t.id:
                self.current = None
            await self.publish_tasks()
            await self.label("Listening")
            return
        try:
            try:
                await self.publish_tasks()
                await self.label("Thinking")
                with KeepAwake(getattr(self.cfg, "keep_awake", False)):
                    async with asyncio.timeout(self.cfg.max_seconds):
                        await self.fresh()
                        result = await b.run(t.title)
                self.tasks.note(result.summary or result.status, t.id)
                if result.status != "done":
                    self.stopped.add(t.id)
                    await self.emit(
                        "error",
                        code=result.status,
                        message="Task ended without verification",
                    )
            except Exception:
                self.stopped.add(t.id)
                await self.emit("error", code="task", message="Task failed")
            self.tasks.done(t.id)
            self.current = None
            await self.publish_tasks()
            await self.label("Listening")
        finally:
            token.release()

    # ------------------------------------------------------------- live mode
    async def live_start(self, provider=None):
        from ..live import LiveAgent, ProviderGrounder, Resolver, make_backend

        if self.live is not None or self.guard_tripped():
            return
        cfg = self.cfg
        backend = make_backend(provider or cfg.live_provider, cfg, silence_ms=cfg.live_silence_ms)
        grounder = None
        if cfg.grounder:
            try:
                grounder = ProviderGrounder(cfg.grounder, cfg)
            except Exception:
                grounder = None
        ax = self.ax_query if "ax.query" in self.capabilities else None
        decider = get_decider(cfg.decider, cfg)
        resolver = Resolver(ax, grounder, self.ring.newest, chooser=decider)
        agent = LiveAgent(self, backend, resolver, decider)
        try:
            await agent.start()
        except Exception:
            await backend.close()
            await self.emit("live.state", on=False, provider=backend.name, error="cannot start the live session")
            raise ValueError("live session failed to start")
        self.live = agent
        self.audio.clear()
        await self.emit("live.state", on=True, provider=backend.name, fps=backend.max_fps, audio_rate=24000)
        await self.label("Listening")

    async def live_stop(self):
        agent, self.live = self.live, None
        if agent is not None:
            await agent.close()
            await self.emit("live.state", on=False, provider=agent.backend.name)

    # ------------------------------------------------------- post-click prefetch
    def _drop_prefetch(self, kind: str, task: asyncio.Task | None = None) -> None:
        try:
            entry = self._prefetch.get(kind)
            if entry is None or (task is not None and entry[1] is not task):
                return
            self._prefetch.pop(kind, None)
            if not entry[1].done():
                entry[1].cancel()
        except Exception:
            pass

    def _prefetch_done(self, task: asyncio.Task) -> None:
        try:
            self._prefetch_tasks.discard(task)
            if not task.cancelled():
                task.exception()
        except Exception:
            pass

    def _spawn_prefetch(self, kind: str, seq: int, coro) -> None:
        try:
            old = self._prefetch.get(kind)
            if old is not None and not old[1].done():
                old[1].cancel()
            task = asyncio.get_running_loop().create_task(coro)
            self._prefetch[kind] = (seq, task)
            self._prefetch_tasks.add(task)
            task.add_done_callback(self._prefetch_done)
        except Exception:
            try:
                coro.close()
            except Exception:
                pass

    def _start_prefetch(self, seq: int) -> None:
        if self.local:
            return
        if "ax.query" in self.capabilities:
            self._spawn_prefetch("ax", seq, self._ax_query_live(False))
        if "ocr.query" in self.capabilities:
            self._spawn_prefetch("ocr", seq, self._ocr_query_live())
        if "window.op" in self.capabilities:
            self._spawn_prefetch("windows", seq, self._window_list_live())

    async def _prefetch_during_settle(self, since: float, timeout_s: float) -> None:
        """Start UIA/OCR/window reads for each changed frame while settle waits."""
        if self.local or not ({"ax.query", "ocr.query", "window.op"} & self.capabilities):
            return
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + max(0.0, timeout_s)
            while True:
                latest = self.ring.newest()
                if latest is not None and latest.changed and latest.t > since:
                    self._start_prefetch(latest.seq)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return
                prev_seq = latest.seq if latest is not None else -1
                nxt = await self.ring.wait_for(
                    lambda f, p=prev_seq: f.seq > p, remaining
                )
                if nxt is None:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("settle prefetch failed", exc_info=True)

    async def _prefetch_or(self, kind: str, seq: int, factory):
        try:
            entry = self._prefetch.get(kind)
            if entry is not None:
                if entry[0] == seq:
                    task = entry[1]
                    try:
                        result = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if not task.cancelled() or (current is not None and current.cancelling()):
                            raise
                    except Exception:
                        self._drop_prefetch(kind, task)
                    else:
                        if self.ring.seq == seq:
                            return result
                        self._drop_prefetch(kind, task)
                else:
                    self._drop_prefetch(kind, entry[1])
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        return await factory()

    @property
    def ax_elements(self) -> list[dict]:
        """Elements of the last successful UIA walk, whatever window or age they have.

        Use `_cached_ax_elements` to read them as the current UI state.
        """
        return self._ax_elements

    @ax_elements.setter
    def ax_elements(self, elements: list[dict]) -> None:
        self._store_ax_elements(
            elements,
            ui_epoch=self._epoch_tracker.epoch,
            captured_at=self.clock.now(),
        )

    def _store_ax_elements(
        self, elements: list[dict], *, ui_epoch: int, captured_at: float
    ) -> None:
        """Cache a UIA tree together with the window, epoch and time it describes."""
        self._ax_elements = elements
        self._ax_binding = AxCacheBinding(
            root_hwnd=self._last_ax_root_hwnd,
            ui_epoch=ui_epoch,
            captured_at=captured_at,
        )

    def _invalidate_ax_cache(self) -> None:
        """Forget the cached UIA tree after a window switch or another UI change.

        A prefetch for the current frame is dropped as well: the frame sequence does
        not advance with the window, so `ax_query` would still serve the old tree.
        """
        self._ax_elements = []
        self._ax_binding = None
        self._ax_cache_generation += 1
        self._drop_prefetch("ax")

    def _ax_cache_is_current(self) -> bool:
        """True while the cached tree still describes the window the session acts on."""
        binding = self._ax_binding
        if binding is None or binding.ui_epoch != self._epoch_tracker.epoch:
            return False
        if binding.root_hwnd != self._last_ax_root_hwnd:
            return False
        if self.clock.now() - binding.captured_at > AX_CACHE_TTL_S:
            return False
        # The client sends no event for changes inside a window, so a tree from before
        # the last click or keystroke counts as outdated.
        return not self.acted or self.acted[-1][0] <= binding.captured_at

    async def _ax_query_live(self, fresh: bool = False):
        # Bound to the state before the walk: a window switch during the walk outdates it.
        generation = self._ax_cache_generation
        ui_epoch = self._epoch_tracker.epoch
        started = self.clock.now()
        key = "ax_" + uuid.uuid4().hex
        reply = await self.request(key, "ax.query", 2.0, query_id=key, fresh=bool(fresh))
        if not reply or reply.get("error"):
            # A failed UIA walk says nothing about the screen: keep the cached tree.
            return None
        state_id = reply.get("state_id")
        self._last_ax_state_id = (
            state_id.strip() if isinstance(state_id, str) and state_id.strip() else None
        )
        root_hwnd = reply.get("root_hwnd")
        self._last_ax_root_hwnd = root_hwnd if root_hwnd not in (None, "") else None
        wins = reply.get("windows")
        self.ax_windows = [r for r in wins if isinstance(r, list)] if isinstance(wins, list) else []
        self.ax_frame = reply.get("frame")
        if self.frame_guard is not None:
            self.frame_guard.learn(self.ax_frame, self.ax_windows)
        elements = [e for e in reply.get("elements", []) if isinstance(e, dict)]
        if generation == self._ax_cache_generation:
            # The client may answer from its own cache and then reports the tree's age.
            age_ms = reply.get("age_ms")
            age_s = age_ms / 1000.0 if isinstance(age_ms, (int, float)) else 0.0
            self._store_ax_elements(
                elements,
                ui_epoch=ui_epoch,
                captured_at=min(started, self.clock.now() - age_s),
            )
        return elements

    def _cached_ax_elements(self) -> list[dict]:
        """Return the cached UIA elements without a query, or [] once they are outdated.

        They are bound to a window, a `ui_epoch` and a time (see `AxCacheBinding`), so
        after an app switch the tree of the previous app is never returned.
        """
        return list(self._ax_elements) if self._ax_cache_is_current() else []

    def _record_ax_query_result(self, result):
        """Remember state-binding metadata and preserve it on dict results."""
        if isinstance(result, dict):
            state_id = result.get("state_id")
            if isinstance(state_id, str) and state_id.strip():
                self._last_ax_state_id = state_id.strip()
            elif "state_id" in result:
                self._last_ax_state_id = None
            root_hwnd = result.get("root_hwnd")
            if "root_hwnd" in result:
                self._last_ax_root_hwnd = (
                    root_hwnd if root_hwnd not in (None, "") else None
                )
        return result

    async def ax_query(self, fresh: bool = False):
        """Actionable elements of the session's target app (only that app when
        one is set; the frontmost app only without a target), in frame px."""
        if self.local or "ax.query" not in self.capabilities:
            return []
        if fresh:
            entry = self._prefetch.get("ax")
            if entry is not None:
                self._drop_prefetch("ax", entry[1])
            result = await self._ax_query_live(True)
        else:
            seq = self.ring.seq
            result = await self._prefetch_or("ax", seq, lambda: self._ax_query_live(False))
        return self._record_ax_query_result(result)

    async def ax_act(
        self,
        element_id: str,
        action: str = "click",
        value: str | None = None,
        *,
        state_id: str | None = None,
    ):
        if "ax.act" not in self.capabilities:
            raise ValueError("connected client does not support ax.act")
        key = "axact_" + uuid.uuid4().hex
        payload = {"req_id": key, "id": element_id, "action": action}
        if value is not None:
            payload["value"] = value
        if isinstance(state_id, str) and state_id.strip():
            payload["state_id"] = state_id.strip()
        reply = await self.request(key, "ax.act", 5.0, **payload)
        self._invalidate_ax_cache()  # the action may have changed the UI, even on a timeout
        if not reply:
            return {"ok": False, "error": "ax.act timed out"}
        if not isinstance(reply, dict):
            return {"ok": False, "error": "ax.act invalid reply"}
        result = dict(reply)
        for field in ("readback", "stale_state"):
            if field in reply:
                result[field] = reply[field]
        return result

    async def _ocr_query_live(self, query: str | None = None, rect=None):
        key = "ocr_" + uuid.uuid4().hex
        payload = {"query_id": key}
        if query is not None:
            payload["query"] = query
        if rect is not None:
            payload["rect"] = list(rect)
        reply = await self.request(key, "ocr.query", 5.0, **payload)
        return reply or {"lines": [], "frame": None, "elapsed_ms": 0.0}

    async def ocr_query(self, query: str | None = None, rect=None):
        if "ocr.query" not in self.capabilities:
            return {"lines": [], "frame": None, "elapsed_ms": 0.0}
        if query is not None or rect is not None:
            return await self._ocr_query_live(query, rect)
        seq = self.ring.seq
        return await self._prefetch_or("ocr", seq, lambda: self._ocr_query_live())

    def _elapsed_ms(self, since: float) -> float:
        return round(max(0.0, (self.clock.now() - since) * 1000.0), 1)

    async def wait_settle(
        self,
        quiet_ms: int = 120,
        max_ms: int = 1200,
        *,
        require_activity: bool = False,
        since: float | None = None,
    ) -> bool:
        """Wait until no new frame arrived for quiet_ms, bounded by max_ms.

        `since` is the time the action this settle follows was posted. A frame
        newer than that proves the app already responded, so a UI that has been
        quiet for quiet_ms since then is settled and returns at once instead of
        waiting the whole quiet window again.
        """
        quiet_s = max(0, int(quiet_ms)) / 1000.0
        max_s = max(0, int(max_ms)) / 1000.0
        now = self.clock.now()
        deadline = now + max_s
        latest = self.ring.newest()
        seen = self.ring.seq
        if since is not None and latest is not None and latest.t > since:
            last_activity = min(now, latest.t)  # a skewed future stamp counts as now
            if now - last_activity >= quiet_s:
                return True
        elif not require_activity and latest is not None:
            last_activity = min(now, latest.t)
            if now - last_activity >= quiet_s:
                return True
        else:
            last_activity = now
        while True:
            now = self.clock.now()
            if now - last_activity >= quiet_s:
                return True
            remaining = deadline - now
            if remaining <= 0:
                return False
            wait_s = min(quiet_s - (now - last_activity), remaining)
            if wait_s <= 0:
                return False
            # Only a frame newer than the last one seen counts as activity:
            # `!=` also matches the older frames still in the ring, which made
            # this loop spin until max_ms and report "not settled" every time.
            frame = await self.ring.wait_for(lambda f, seq=seen: f.seq > seq, wait_s)
            if frame is None:
                return self.clock.now() - last_activity >= quiet_s - 0.002
            seen = frame.seq
            last_activity = self.clock.now()

    async def _send_wait_settle(self, quiet_ms: int, max_ms: int) -> bool:
        frame = self.ring.newest()
        if frame is None:
            return False
        key = "wait_" + uuid.uuid4().hex[:16]
        item = dict(
            cmd_id=key,
            line=f"wait_settle {int(quiet_ms)} {int(max_ms)}",
            seq=frame.seq,
            frame_seq=frame.seq,
            mode=self.mode,
        )
        timeout = min(10.0, max_ms / 1000.0 + 1.0)
        reply = await self.request(key, "computer.commands", timeout, cmds=[item])
        return bool(reply and reply.get("ok") is True)

    def _signal_ui_event(self) -> None:
        self._ui_event_seq += 1
        ev = self._ui_event_signal
        self._ui_event_signal = asyncio.Event()
        ev.set()

    async def wait_ui_event(self, seen_seq: int, timeout: float) -> int:
        """Wait for a pushed window.event/ui.changed notification or timeout."""
        if self._ui_event_seq != seen_seq:
            return self._ui_event_seq
        ev = self._ui_event_signal
        if self._ui_event_seq != seen_seq:
            return self._ui_event_seq
        try:
            await asyncio.wait_for(ev.wait(), max(0.001, timeout))
        except asyncio.TimeoutError:
            pass
        return self._ui_event_seq

    async def _post_action_settle(
        self, wait_change_ms: int, quiet_ms: int = 120, *, since: float | None = None
    ) -> float:
        """Let the UI settle after an action; falls back to ring detection when
        an older client does not recognize wait_settle.

        `since` (the time the action was posted) lets a change that already
        arrived count as the settle, instead of waiting the quiet window again.
        While the quiet window runs, UIA/OCR/window reads for the changed frame
        are prefetched so the following verify/observe reuses them.
        """
        if wait_change_ms <= 0:
            return 0.0
        start = self.clock.now()
        trace = current_trace()
        max_ms = max(0, int(wait_change_ms))
        client_task = None
        if not self.local and self.ring.newest() is not None:
            client_task = asyncio.create_task(self._send_wait_settle(quiet_ms, max_ms))
        prefetch_task = None
        if since is not None:
            prefetch_task = asyncio.create_task(
                self._prefetch_during_settle(since, max_ms / 1000.0)
            )
        try:
            await self.wait_settle(quiet_ms, max_ms, require_activity=True, since=since)
        finally:
            if prefetch_task is not None:
                prefetch_task.cancel()
                await asyncio.gather(prefetch_task, return_exceptions=True)
            if client_task is not None:
                elapsed = self.clock.now() - start
                left = max(0.05, min(1.0, max_ms / 1000.0 + 0.25 - elapsed))
                try:
                    await asyncio.wait_for(asyncio.shield(client_task), left)
                except Exception:
                    if not client_task.done():
                        client_task.cancel()
                    await asyncio.gather(client_task, return_exceptions=True)
        elapsed_ms = self._elapsed_ms(start)
        if trace is not None:
            trace.add_ms("settle_ms", elapsed_ms)
        return elapsed_ms

    async def _inline_verify_state(self, timings: dict[str, float], phase: str) -> dict:
        """Warm-cache UIA, window and (if attached) CDP evidence for one `act`.

        Deliberately no JPEG and no model round-trip: this is the cheap evidence
        that replaces a follow-up `observe` turn.
        """
        started = self.clock.now()
        frame = self.ring.newest()
        state: dict = {
            "ui": None,
            "windows": None,
            "browser": None,
            "frame_seq": frame.seq if frame is not None else None,
        }
        if "ax.query" in self.capabilities:
            state["ui"] = format_ui_tree_compact(await self.ax_query() or [])
        try:
            raw_wins = await self.window_list()
            if isinstance(raw_wins, list):
                state["windows"] = [
                    w for w in raw_wins
                    if not (
                        isinstance(w, dict)
                        and str(w.get("title") or "").strip().lower() == "freefall drive border"
                    )
                ]
            else:
                state["windows"] = raw_wins
        except Exception:
            state["windows"] = None
        if self._cdp is not None:
            try:
                info = await self._cdp.eval("({url: location.href, title: document.title})")
            except Exception:
                info = None
            if isinstance(info, dict):
                state["browser"] = {
                    "url": str(info.get("url") or ""),
                    "title": str(info.get("title") or ""),
                }
        timings[f"{phase}_ms"] = self._elapsed_ms(started)
        return state

    async def _inline_verify_round(self, before: dict, timings: dict[str, float]) -> dict:
        """Diff the state around one action into a compact `verify` payload."""
        after = await self._inline_verify_state(timings, "after")
        ui_diff = _collect_inline_verify_delta(before["ui"], after["ui"])
        window_diff = _collect_inline_verify_delta(before["windows"], after["windows"])
        browser_before = before["browser"]
        browser_after = after["browser"]
        browser_changed = (
            browser_before is not None
            and browser_after is not None
            and browser_before != browser_after
        )
        verify = {
            "changed": bool(
                ui_diff["added"]
                or ui_diff["removed"]
                or ui_diff["changed"]
                or window_diff["added"]
                or window_diff["removed"]
                or window_diff["changed"]
            )
            or browser_changed,
            "ui_diff": ui_diff,
            "window_diff": window_diff,
            "timings_ms": dict(timings),
        }
        if browser_after is not None:
            verify["browser"] = {**browser_after, "changed": browser_changed}
        verifier = self.verifier()
        frame = self.ring.newest()
        before_seq = before.get("frame_seq")
        frame_is_new = before_seq is None or (
            frame is not None and frame.seq > before_seq
        )
        if verifier is not None and frame is not None and frame.jpeg and frame_is_new:
            try:
                guard = await verifier.check_screen_guard(frame.jpeg)
            except Exception:
                guard = {"available": False}
            if isinstance(guard, dict) and guard.get("available"):
                verify["visual_guard"] = guard
                if isinstance(guard.get("ms"), (int, float)):
                    verify["timings_ms"]["visual_guard_ms"] = float(guard["ms"])
        return verify

    def _lstc_summary(self) -> dict | None:
        """Return a compact LocalLSTC summary only when active entries exist."""
        lstc = getattr(self, "_lstc", None)
        if lstc is None:
            return None
        if not (
            lstc.active_subgoal
            or lstc.verified_facts
            or lstc.failed_paths
            or lstc.app_skill_card
            or lstc.last_transition
        ):
            return None
        out: dict = {}
        if lstc.active_subgoal:
            out["active_subgoal"] = lstc.active_subgoal
        if lstc.verified_facts:
            out["verified_facts"] = list(lstc.verified_facts)
        if lstc.failed_paths:
            out["failed_paths"] = list(lstc.failed_paths)
        if lstc.last_transition:
            out["last_transition"] = dict(lstc.last_transition)
        return out or None

    def _update_lstc_from_verify(self, action_summary: str, verify_out: dict) -> None:
        """Update bounded LocalLSTC control state from an inline-verified action outcome."""
        lstc = getattr(self, "_lstc", None)
        if lstc is None:
            return
        vt = verify_out.get("visual_transition")
        vt_verdict = str(vt.get("verdict") or "").upper() if isinstance(vt, dict) else ""
        candid_blocked = bool((verify_out.get("candid_blocked") or {}).get("blocked"))
        changed = bool(verify_out.get("changed"))
        if vt_verdict == "VETO" or candid_blocked:
            reason = "CANDID stagnation" if candid_blocked else "VETO"
            lstc.add_failed_path(f"{reason}: {action_summary}")
            lstc.set_last_transition(
                {"action": action_summary[:80], "verdict": vt_verdict or "BLOCKED", "blocked": True}
            )
        elif vt_verdict == "PASS" or changed:
            lstc.add_verified_fact(action_summary)
            lstc.set_last_transition(
                {"action": action_summary[:80], "verdict": vt_verdict or "CHANGED", "changed": True}
            )

    async def _finalize_inline_verify(
        self,
        verify_out: dict,
        *,
        lines: list[str],
        before_jpeg: bytes | None,
        before_state: dict | None,
        timings: dict[str, float],
    ) -> None:
        """Run optional local d1 transition check, CANDID stagnation tracking, and LocalLSTC update."""
        action_summary = " | ".join(str(x).strip() for x in lines[:3])
        verifier = self.verifier()
        after_frame = self.ring.newest()
        if (
            verifier is not None
            and not getattr(verifier, "offline", False)
            and before_jpeg
            and after_frame is not None
            and after_frame.jpeg
        ):
            ui_diff = verify_out.get("ui_diff") or {}
            uia_diff_lines = [
                *(f"+ {x}" for x in (ui_diff.get("added") or [])[:10]),
                *(f"~ {x}" for x in (ui_diff.get("changed") or [])[:10]),
                *(f"- {x}" for x in (ui_diff.get("removed") or [])[:10]),
            ]
            t_vt = self.clock.now()
            vt: dict | None = None
            try:
                timeout_s = min(float(getattr(verifier, "timeout_s", 2.5) or 2.5), 3.0)
                vt = await asyncio.wait_for(
                    verifier.verify_transition(
                        before_jpeg,
                        after_frame.jpeg,
                        expected_change=action_summary,
                        uia_diff_lines=uia_diff_lines or None,
                    ),
                    timeout=timeout_s,
                )
            except Exception:
                vt = None
            if isinstance(vt, dict) and vt.get("available", True) and vt.get("verdict"):
                vt_ms = vt.get("ms")
                if not isinstance(vt_ms, (int, float)):
                    vt_ms = self._elapsed_ms(t_vt)
                verify_out["visual_transition"] = {
                    "verdict": vt.get("verdict"),
                    "confidence": vt.get("confidence"),
                    "changed_ratio": vt.get("changed_ratio"),
                    "ms": float(vt_ms),
                }
                timings["visual_transition_ms"] = float(vt_ms)

        if before_state is not None:
            import hashlib

            def _state_sig(st: dict | None, fallback_seq: int | None = None) -> tuple[str, str, str]:
                if not isinstance(st, dict):
                    return ("", "", str(fallback_seq or ""))
                wins = st.get("windows") or []
                win_title = str(wins[0].get("title") or "") if wins and isinstance(wins[0], dict) else ""
                ui_hash = hashlib.sha256(_compact_json(st.get("ui") or []).encode("utf-8")).hexdigest()[:12]
                return (win_title, ui_hash, str(st.get("frame_seq") or fallback_seq or ""))

            after_seq = after_frame.seq if after_frame is not None else None
            after_ui_changed = bool(verify_out.get("changed"))
            before_sig = _state_sig(before_state)
            after_sig = (
                (before_sig[0], before_sig[1] + ":changed", str(after_seq or ""))
                if after_ui_changed or (before_state.get("frame_seq") != after_seq)
                else before_sig
            )
            candid_res = self._candid.record_transition(
                action_summary,
                before_state=before_sig,
                after_state=after_sig,
            )
            if candid_res.get("blocked"):
                verify_out["candid_blocked"] = candid_res

        self._update_lstc_from_verify(action_summary, verify_out)

    def verifier(self):
        """Return the optional local LiquidAI d1-2B visual verifier if configured."""
        if self._verifier_init:
            return self._verifier
        self._verifier_init = True
        url = str(getattr(self.cfg, "verifier_url", "") or "").strip()
        if not url:
            return None
        from .d1_verifier import verifier_from_env

        self._verifier = verifier_from_env(url)
        return self._verifier

    def microplanner(self):
        """Return the optional local LFM3-1.7B text micro-planner if configured."""
        if self._microplanner_init:
            return self._microplanner
        self._microplanner_init = True
        url = str(getattr(self.cfg, "microplanner_url", "") or "").strip()
        if not url:
            return None
        from .microplanner import microplanner_from_env

        self._microplanner = microplanner_from_env(url)
        return self._microplanner

    async def _read_microplanner_state(
        self,
        *,
        fresh: bool = False,
        max_elements: int = DEFAULT_MICROPLANNER_MAX_ELEMENTS,
    ) -> dict:
        """Capture live `(ui_epoch, active_window, a11y_tree)` formatted for Micro-Planner v4."""
        ui_epoch = int(self._epoch_tracker.epoch)
        try:
            tree_res = await self.call(
                "ui",
                subop="tree",
                fresh=bool(fresh),
            )
        except Exception:
            tree_res = {"elements": [], "windows": []}
        raw_elements = (
            tree_res.get("elements")
            if isinstance(tree_res, dict) and isinstance(tree_res.get("elements"), list)
            else []
        )
        tree_windows = (
            tree_res.get("windows")
            if isinstance(tree_res, dict) and isinstance(tree_res.get("windows"), list)
            else []
        )

        active_window = str(self._epoch_tracker.foreground_title or "").strip()
        if not active_window and tree_windows:
            active_window = _pick_window_title(tree_windows)
        if not active_window:
            try:
                listed_windows = await self.window_list()
            except Exception:
                listed_windows = []
            if isinstance(listed_windows, list):
                active_window = _pick_window_title(
                    listed_windows, require_substantial=True
                )
        if not active_window:
            active_window = str(
                self.state.get("active_window")
                or self.state.get("window")
                or self.target_app
                or ""
            ).strip()

        from .a11y_compressor import compress_a11y_tree

        compressed = compress_a11y_tree(
            raw_elements,
            frame_w=None,
            frame_h=None,
            windows=tree_windows or None,
            max_elements=max_elements,
        )
        a11y_text = _format_microplanner_a11y_tree(compressed)
        return {
            "ui_epoch": ui_epoch,
            "active_window": active_window,
            "a11y_tree": a11y_text,
        }

    async def verify_visual_assertion(
        self, assertion: str, *, threshold: float | None = None
    ) -> dict:
        verifier = self.verifier()
        if verifier is None:
            return {"ok": False, "available": False, "reason": "verifier_not_configured"}
        frame = self.ring.newest()
        if frame is None or not frame.jpeg:
            return {"ok": False, "available": False, "reason": "no_frame"}
        return await verifier.verify_assertion(frame.jpeg, assertion, threshold=threshold)

    async def _window_list_live(self) -> list[dict]:
        if not self.local and "window.op" in self.capabilities:
            key = "win_" + uuid.uuid4().hex
            reply = await self.request(
                key,
                "window.op",
                2.0,
                req_id=key,
                op="list",
                target=None,
                exe=None,
                args=[],
                background=True,
                display_id=None,
            )
            data = reply.get("data") if isinstance(reply, dict) else None
            wins = data.get("windows") if isinstance(data, dict) else None
            if not isinstance(wins, list) and isinstance(reply, dict):
                wins = reply.get("windows")
            if isinstance(wins, list):
                return [w for w in wins if isinstance(w, dict)]
            return [{"rect": r} for r in self.ax_windows if isinstance(r, list)]
        if self.local and sys.platform == "win32":
            try:
                res = await self._local_window_op("list")
            except Exception:
                res = None
            if isinstance(res, dict) and isinstance(res.get("windows"), list):
                return [w for w in res["windows"] if isinstance(w, dict)]
        return [{"rect": r} for r in self.ax_windows if isinstance(r, list)]

    async def window_list(self) -> list[dict]:
        seq = self.ring.seq
        return await self._prefetch_or("windows", seq, self._window_list_live)

    def _get_cdp(self, cdp_url: str | None = None):
        if self._cdp is None:
            from ..browser import CdpBrowser

            self._cdp = CdpBrowser(cdp_url)
        elif cdp_url:
            self._cdp.base_url = cdp_url.rstrip("/")
        return self._cdp

    async def _window_op(self, sub: str, args: dict) -> dict:
        """Run one `window` op on the connected client, or locally without one."""
        if "window.op" in self.capabilities and not self.local:
            key = "win_" + uuid.uuid4().hex
            win_timeout = 60.0 if (self.mode == "drive" and sub in FOREGROUND_WINDOW_OPS) else 5.0
            reply = await self.request(
                key,
                "window.op",
                win_timeout,
                req_id=key,
                op=sub,
                target=args.get("target"),
                exe=args.get("exe"),
                args=list(args.get("args") or []),
                background=bool(args.get("background", True)),
                display_id=args.get("display_id"),
            )
            if reply and reply.get("ok"):
                if sub == "set_target":
                    self.target_app = reply.get("data", {}).get("target_app")
                elif sub in {"launch", "focus"}:
                    pinned = (reply.get("data") or {}).get("target_app")
                    if pinned:
                        self.target_app = pinned
                elif sub == "set_display":
                    did = reply.get("data", {}).get("display_id")
                    if did is not None:
                        self.display = did
            return reply or {"ok": False, "error": "window.op timed out"}
        return await self._local_window_op(sub, **args)

    async def _local_window_op(self, op: str, **args):
        if op == "set_target":
            target = (args.get("target") or "").strip() or None
            self.target_app = target
            return {"ok": True, "target_app": target}
        if op == "set_display":
            did = int(args.get("display_id") or 1)
            self.display = did
            return {"ok": True, "display_id": did}
        if op == "launch":
            exe = (args.get("exe") or "").strip()
            if not exe:
                raise ValueError("launch requires exe")
            cmd = [exe, *[str(a) for a in (args.get("args") or [])]]
            kw: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
            if sys.platform == "win32" and args.get("background", True):
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = 4  # SW_SHOWNOACTIVATE
                kw["startupinfo"] = si
            elif os.name == "posix":
                kw["start_new_session"] = True
            proc = subprocess.Popen(cmd, **kw)
            return {"ok": True, "pid": proc.pid}
        if op in ("list", "focus", "maximize", "restore") and sys.platform.startswith("linux"):
            return await self._local_window_op_linux(op, **args)
        if op in ("maximize", "restore") and sys.platform != "win32":
            raise ValueError(f"window {op} requires connected Windows client or Windows host")
        if op in ("list", "focus", "maximize", "restore"):
            if sys.platform == "win32":
                import ctypes
                from ctypes import wintypes

                user32 = ctypes.windll.user32
                wins = []

                def _cb(hwnd, _lp):
                    if not user32.IsWindowVisible(hwnd):
                        return True
                    n = user32.GetWindowTextLengthW(hwnd)
                    if n <= 0:
                        return True
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    rc = wintypes.RECT()
                    user32.GetWindowRect(hwnd, ctypes.byref(rc))
                    if rc.right > rc.left and rc.bottom > rc.top:
                        wins.append(
                            {
                                "id": int(hwnd),
                                "title": buf.value,
                                "exe": "",
                                "rect": [rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top],
                            }
                        )
                    return True

                enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(_cb)
                user32.EnumWindows(enum_proc, 0)
                if op == "list":
                    return {"ok": True, "windows": wins}
                needle = (args.get("target") or "").lower()
                match = next((w for w in wins if needle in w["title"].lower()), None)
                if not match:
                    raise ValueError(f"window {args.get('target')!r} not found")
                from ..workspace.pip import SW_RESTORE, force_foreground_window

                show_state: dict = {}
                if op in ("maximize", "restore"):
                    # ShowWindow, not Win+Up: the hotkey opens Windows 11 Snap Assist.
                    sw_maximize = 3
                    hwnd = ctypes.c_void_p(match["id"])
                    was_minimized = bool(user32.IsIconic(hwnd))
                    user32.ShowWindow(hwnd, sw_maximize if op == "maximize" else SW_RESTORE)
                    maximized = bool(user32.IsZoomed(hwnd))
                    minimized = bool(user32.IsIconic(hwnd))
                    if op == "maximize" and not maximized:
                        raise RuntimeError(
                            f"window {match['title']!r} (hwnd={match['id']}) did not maximize"
                        )
                    rc = wintypes.RECT()
                    user32.GetWindowRect(hwnd, ctypes.byref(rc))
                    match["rect"] = [rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top]
                    show_state = {"hwnd": match["id"], "maximized": maximized}
                    if op == "restore":
                        show_state["restored"] = (
                            (not minimized) if was_minimized else (not maximized)
                        )
                if not force_foreground_window(match["id"]):
                    raise RuntimeError(
                        f"failed to bring window {match['title']!r} (hwnd={match['id']}) to foreground"
                    )
                return {"ok": True, "focused": True, **match, **show_state}
            return {"ok": True, "windows": []}
        raise ValueError(f"unknown window op {op!r}")

    async def _local_window_op_linux(self, op: str, **args):
        import shutil

        if not os.environ.get("DISPLAY"):
            if os.environ.get("WAYLAND_DISPLAY"):
                raise ValueError(
                    f"window {op} on Linux Wayland requires an X11/XWayland DISPLAY "
                    "(or connected freefall-client)"
                )
            raise ValueError(f"window {op} on Linux requires DISPLAY (X11/XWayland)")

        wmctrl = shutil.which("wmctrl")
        xdotool = shutil.which("xdotool")
        if not wmctrl and not xdotool:
            raise RuntimeError(
                f"window {op} on Linux requires wmctrl or xdotool (install one or connect freefall-client)"
            )

        def _list_windows() -> list[dict]:
            wins: list[dict] = []
            if wmctrl:
                proc = subprocess.run(
                    [wmctrl, "-l", "-p", "-G"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        parts = line.split(None, 8)
                        if len(parts) < 9:
                            continue
                        wid_hex, _desk, pid_s, x_s, y_s, w_s, h_s, _host, title = parts
                        try:
                            wid = int(wid_hex, 16)
                            rect = [int(x_s), int(y_s), int(w_s), int(h_s)]
                            pid = int(pid_s)
                        except ValueError:
                            continue
                        exe = ""
                        if pid > 0:
                            try:
                                exe = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
                            except OSError:
                                exe = ""
                        wins.append({"id": wid, "title": title, "exe": exe, "rect": rect})
                    return wins
            if xdotool:
                proc = subprocess.run(
                    [xdotool, "search", "--onlyvisible", "--name", ""],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode == 0:
                    for raw_id in proc.stdout.splitlines():
                        raw_id = raw_id.strip()
                        if not raw_id.isdigit():
                            continue
                        wid = int(raw_id)
                        name_proc = subprocess.run(
                            [xdotool, "getwindowname", raw_id],
                            capture_output=True,
                            text=True,
                            timeout=2.0,
                            check=False,
                        )
                        title = name_proc.stdout.strip() if name_proc.returncode == 0 else ""
                        if not title:
                            continue
                        geom_proc = subprocess.run(
                            [xdotool, "getwindowgeometry", "--shell", raw_id],
                            capture_output=True,
                            text=True,
                            timeout=2.0,
                            check=False,
                        )
                        vals: dict[str, int] = {}
                        if geom_proc.returncode == 0:
                            for gline in geom_proc.stdout.splitlines():
                                k, sep, v = gline.partition("=")
                                if sep and v.lstrip("-").isdigit():
                                    vals[k.strip()] = int(v.strip())
                        rect = [vals.get("X", 0), vals.get("Y", 0), vals.get("WIDTH", 0), vals.get("HEIGHT", 0)]
                        wins.append({"id": wid, "title": title, "exe": "", "rect": rect})
            return wins

        wins = await asyncio.to_thread(_list_windows)
        if op == "list":
            return {"ok": True, "windows": wins}

        needle = (args.get("target") or "").lower()
        match = next(
            (w for w in wins if needle in w["title"].lower() or (w["exe"] and needle in w["exe"].lower())),
            None,
        )
        if not match:
            raise ValueError(f"window {args.get('target')!r} not found")
        wid_hex = hex(int(match["id"]))

        def _act() -> dict:
            show_state: dict = {}
            if op in ("maximize", "restore"):
                if not wmctrl:
                    raise RuntimeError(f"window {op} on Linux requires wmctrl")
                action = "add" if op == "maximize" else "remove"
                res = subprocess.run(
                    [wmctrl, "-i", "-r", wid_hex, "-b", f"{action},maximized_vert,maximized_horz"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"wmctrl {op} failed for {match['title']!r}: {res.stderr.strip() or res.returncode}"
                    )
                show_state["maximized"] = op == "maximize"
                if op == "restore":
                    show_state["restored"] = True
            if wmctrl:
                res = subprocess.run(
                    [wmctrl, "-i", "-a", wid_hex],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"failed to focus window {match['title']!r}: {res.stderr.strip() or res.returncode}"
                    )
            else:
                res = subprocess.run(
                    [xdotool, "windowactivate", "--sync", str(match["id"])],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"failed to focus window {match['title']!r}: {res.stderr.strip() or res.returncode}"
                    )
            return show_state

        show_state = await asyncio.to_thread(_act)
        return {"ok": True, "focused": True, **match, **show_state}

    async def _local_clipboard_op(self, op: str, text: str | None = None):
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            CF_UNICODETEXT = 13
            if not user32.OpenClipboard(0):
                raise RuntimeError("OpenClipboard failed")
            try:
                if op == "read":
                    handle = user32.GetClipboardData(CF_UNICODETEXT)
                    if not handle:
                        return {"ok": True, "text": ""}
                    ptr = kernel32.GlobalLock(handle)
                    if not ptr:
                        return {"ok": True, "text": ""}
                    try:
                        return {"ok": True, "text": ctypes.wstring_at(ptr)}
                    finally:
                        kernel32.GlobalUnlock(handle)
                if op == "write":
                    val = "" if text is None else str(text)
                    data = (val + "\0").encode("utf-16-le")
                    user32.EmptyClipboard()
                    hmem = kernel32.GlobalAlloc(0x0002, len(data))
                    ptr = kernel32.GlobalLock(hmem)
                    ctypes.memmove(ptr, data, len(data))
                    kernel32.GlobalUnlock(hmem)
                    user32.SetClipboardData(CF_UNICODETEXT, hmem)
                    return {"ok": True}
            finally:
                user32.CloseClipboard()
        if sys.platform.startswith("linux"):
            import shutil

            if os.environ.get("WAYLAND_DISPLAY"):
                read_cmd = [shutil.which("wl-paste"), "--no-newline"] if shutil.which("wl-paste") else None
                write_cmd = [shutil.which("wl-copy")] if shutil.which("wl-copy") else None
            else:
                read_cmd = None
                write_cmd = None
            if read_cmd is None and write_cmd is None:
                xclip = shutil.which("xclip")
                xsel = shutil.which("xsel")
                if xclip:
                    read_cmd = [xclip, "-selection", "clipboard", "-o"]
                    write_cmd = [xclip, "-selection", "clipboard"]
                elif xsel:
                    read_cmd = [xsel, "--clipboard", "--output"]
                    write_cmd = [xsel, "--clipboard", "--input"]
            if op == "read":
                if not read_cmd or not read_cmd[0]:
                    raise RuntimeError("Linux clipboard read requires wl-paste, xclip, or xsel")
                proc = await asyncio.to_thread(
                    subprocess.run,
                    read_cmd,
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode != 0:
                    # Empty clipboard often exits non-zero on xclip/wl-paste.
                    stderr_l = proc.stderr.decode("utf-8", errors="replace").lower()
                    if "nothing is copied" in stderr_l or "target string not available" in stderr_l or "no selection" in stderr_l or not proc.stderr.strip():
                        return {"ok": True, "text": ""}
                    raise RuntimeError(f"clipboard read failed: {proc.stderr.decode('utf-8', errors='replace').strip()}")
                return {"ok": True, "text": proc.stdout.decode("utf-8", errors="replace")}
            if op == "write":
                if not write_cmd or not write_cmd[0]:
                    raise RuntimeError("Linux clipboard write requires wl-copy, xclip, or xsel")
                val = "" if text is None else str(text)
                proc = await asyncio.to_thread(
                    subprocess.run,
                    write_cmd,
                    input=val.encode("utf-8"),
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"clipboard write failed: {proc.stderr.decode('utf-8', errors='replace').strip()}")
                return {"ok": True}
            raise ValueError(f"unknown clipboard op {op!r}")
        raise ValueError("clipboard requires connected Windows client or Windows host")

    async def _local_workspace_op(self, sub: str, **args):
        try:
            from .. import workspace as workspace_mod

            manager = workspace_mod.get_default_manager()
        except (ImportError, AttributeError) as exc:
            return {
                "ok": False,
                "error": f"workspace support unavailable: {type(exc).__name__}: {exc}",
            }
        self._workspace_manager = manager
        result = manager.handle_op(
            sub,
            mode=str(args.get("mode") or "auto"),
            target=args.get("target"),
            exe=args.get("exe"),
            args=list(args.get("args") or []),
            display_id=args.get("display_id"),
            width=int(args.get("width") or 640),
            height=int(args.get("height") or 400),
            offscreen=bool(args.get("offscreen", True)),
        )
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, dict) else {"ok": True, "result": result}

    async def _close_workspace(self):
        manager, self._workspace_manager = self._workspace_manager, None
        if manager is None:
            return
        for name in ("close_pip", "close_all", "close", "shutdown"):
            closer = getattr(manager, name, None)
            if callable(closer):
                try:
                    result = closer()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    self.last_error = f"workspace close: {type(exc).__name__}: {exc}"[:300]
                return

    async def refresh_guard(self):
        """Fetch window rects for the client's newest frame size; the guard
        keeps dropping frames until they arrive."""
        try:
            await self.ax_query()
        except Exception as exc:
            self.last_error = f"guard refresh: {type(exc).__name__}: {exc}"[:300]

    async def stop_for_guard(self):
        """The frame guard tripped: end Live and any running task now, so no
        further model call happens in this session."""
        self.last_error = f"frame guard tripped: {self.frame_guard.tripped}"
        await self.live_stop()
        await self.stop(False)

    async def live_act(self, lines):
        """Live tool `act`: the same path as MCP act (safety gate, modes)."""
        lines = [str(line) for line in (lines or [])]
        token = self.lease.acquire("voice", preempt_cb=self._preempt_for_voice)
        try:
            async with token:
                # A program between two steps holds no lease that voice could preempt.
                self._stop_generation += 1
                # Cover a task job created just before it acquired its task lease.
                if self.job and not self.job.done() and self.job is not asyncio.current_task():
                    await self._preempt_for_voice()
                    self.record_activity(
                        "voice",
                        "preempted",
                        "Voice preempted task action",
                        detail={"preempted_owner": "task", "preempted_by_user_voice": True},
                    )
                self.validate_mode(self.mode)
                if self.live is not None and scripted(self.live.backend.name) and not self.scripted_ok(self.mode):
                    return ["denied: " + DryRunOnly.MESSAGE]
                # A voice completion invalidates MCP observations, not the next
                # voice action; only stop/guard freshness still gates voice.
                if self._voice_fresh_after is not None and self.fresh_after == self._voice_fresh_after:
                    self.fresh_after = None
                    self._voice_fresh_after = None
                await self.fresh()
                await self.label("Acting")
                try:
                    result = await self.brain().raw(lines)
                except Exception as exc:
                    self._record_action(
                        "voice", "act", {"lines": lines}, error=f"{type(exc).__name__}: {exc}"
                    )
                    raise
                finally:
                    await self.label("Listening")
                self._record_action("voice", "act", {"lines": lines}, result)
                return result
        finally:
            # Voice completed: the Big Model must re-observe before acting.
            self.fresh_after = self.clock.now()
            self._voice_fresh_after = self.fresh_after

    async def _preempt_for_voice(self):
        """Stop an in-flight MCP action or planner task before voice acts."""
        self._stop_generation += 1
        self.stopping = True
        try:
            self.audio.clear()
            jobs = [
                job
                for job in (self.transcription, self.job)
                if job is not None and not job.done() and job is not asyncio.current_task()
            ]
            for job in jobs:
                job.cancel()
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)
            if self.current:
                self.stopped.add(self.current)
                self.tasks.done(self.current)
                self.current = None
            self.job = None
            await self.publish_tasks()
        finally:
            self.stopping = False

    async def stop(self, notify=True):
        self._stop_generation += 1
        self.stopping = True
        self.audio.clear()
        if self.live is not None:
            self.live.cancel_tools()
        self.fresh_after = self.clock.now()
        self._voice_fresh_after = None
        for job in (self.transcription, self.job):
            if job and not job.done() and job != asyncio.current_task():
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
        if self.current:
            self.stopped.add(self.current)
            self.tasks.done(self.current)
            self.current = None
        self.stopping = False
        if notify:
            await self.label("Paused")
            await self.publish_tasks()

    async def steer(
        self,
        text: str,
        *,
        interrupt: bool | None = None,
        mode: str | None = None,
    ) -> dict:
        """Queue a live user correction for the running or next action.

        Modes:
        - ``interrupt`` (legacy default when omitted): cancel any active batch and queue the note.
        - ``queue``: non-interrupting live steer — let the active batch finish cleanly, then
          deliver the note in the batch result / next observe turn.
        - ``auto``: interrupt only on explicit stop words (stop/stopp/abbrechen/cancel/abort),
          otherwise queue non-destructively.

        An interruption also silences the agent's voice; queued notes let it finish.
        """
        instruction = str(text or "").strip()
        if not instruction:
            raise ValueError("steer requires text")
        queued = instruction[:500]
        if mode is not None:
            resolved_mode = str(mode).strip().lower()
            if resolved_mode not in ("interrupt", "queue", "auto"):
                raise ValueError("steer mode must be interrupt, queue, or auto")
            if resolved_mode == "queue":
                should_interrupt = False
            elif resolved_mode == "auto":
                should_interrupt = bool(_HARD_STOP_STEER.search(queued))
            else:
                should_interrupt = True
        elif interrupt is not None:
            should_interrupt = bool(interrupt)
            resolved_mode = "interrupt" if should_interrupt else "queue"
        else:
            should_interrupt = True
            resolved_mode = "interrupt"

        self._pending_steer.append(queued)
        cancelled_active = False
        if should_interrupt:
            cancelled_active = await self._cancel_active_job()
            await self._cancel_tts()
            await self._flush_client_voice()
        self._record_steer(queued, cancelled_active, mode=resolved_mode)
        return {
            "ok": True,
            "mode": resolved_mode,
            "queued": True,
            "restarted": False,
            "cancelled_active": cancelled_active,
            # Backward-compatible names for existing control-socket callers.
            "steered": queued,
            "interrupted": cancelled_active,
            "pending": len(self._pending_steer),
        }

    def consume_steering(self) -> list[str]:
        """Take and clear the queued steering instructions."""
        if not self._pending_steer:
            return []
        pending = list(self._pending_steer)
        self._pending_steer.clear()
        return pending

    async def _cancel_active_job(self) -> bool:
        """Cancel the running act/plan job; True when one was live."""
        self._stop_generation += 1
        self.stopping = True
        try:
            jobs = [
                job
                for job in (self.transcription, self.job)
                if job is not None and not job.done() and job is not asyncio.current_task()
            ]
            for job in jobs:
                job.cancel()
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)
            if self.current:
                self.stopped.add(self.current)
                self.tasks.done(self.current)
                self.current = None
            self.job = None
            return bool(jobs)
        finally:
            self.stopping = False

    def _record_steer(
        self, instruction: str, cancelled_active: bool, *, mode: str = "interrupt"
    ) -> None:
        detail = {
            "op": "steer",
            "mode": mode,
            "steer": instruction,
            "interrupted": cancelled_active,
            "cancelled_active": cancelled_active,
            "restarted": False,
        }
        summary = f"steer: {instruction}"
        try:
            self.record_activity("system", "steer", summary, detail=detail)
            return
        except ValueError:
            pass
        # A ledger that predates the "steer" kind still records the interruption.
        try:
            self.record_activity("system", "preempted", summary, detail=detail)
        except Exception:
            pass

    async def _close_voice_reflex(self):
        brain = self._voice_reflex_brain
        self._voice_reflex_brain = None
        if brain is not None and hasattr(brain, "close"):
            res = brain.close()
            if asyncio.iscoroutine(res):
                await res

    async def _get_voice_router(self):
        if self._voice_router is not None:
            return self._voice_router
        from ..voice.reflex import create_reflex_brain
        from ..voice.router import VoiceRouter

        stt_spec = getattr(self.cfg, "voice_stt", "") or ""
        if not stt_spec:
            from ..audio.stt_local import cohere_transcribe_cpp_available

            if cohere_transcribe_cpp_available():
                stt_spec = "local:cohere-cpp"
            else:
                stt_spec = self.cfg.stt
        stt = make_stt(stt_spec, self.cfg)
        profile = (self._voice_profile or "fastlane-only").strip().lower()
        router_mode = "dictate_to_chat" if profile == "dictate-to-chat" else "ptt"
        reflex = None
        if profile not in {"", "off", "none", "fastlane-only", "dictate-to-chat"}:
            reflex = create_reflex_brain(
                profile,
                cli_command=getattr(self.cfg, "voice_cli_command", ""),
            )
            self._voice_reflex_brain = reflex

        session_ref = self

        class _SessionVoiceExecutor:
            async def act(self, lines: list[str], *, fallback_lines: list[str] | None = None):
                try:
                    return await session_ref.voice_act(lines)
                except Exception:
                    if fallback_lines:
                        return await session_ref.voice_act(fallback_lines)
                    raise

            async def window(self, op: str, *, target: str | None = None):
                return await session_ref._call_leased("window", subop=op, target=target)

            async def workspace(self, op: str, *, target: str | None = None):
                return await session_ref._call_leased("workspace", subop=op, target=target)

            async def stop(self):
                return await session_ref.stop(notify=True)

        async def _on_state(state: str):
            await self.emit("voice.state", state=state, mode=self._voice_mode)

        def _record_voice_entry(entry: dict):
            raw_kind = str(entry.get("kind") or "")
            if raw_kind == "handoff":
                kind = "handoff"
            elif raw_kind == "stop":
                kind = "preempted"
            elif raw_kind in {"fastlane", "reflex", "dictate"}:
                kind = "action"
            else:
                kind = "utterance"
            summary = str(entry.get("utterance") or entry.get("reason") or raw_kind)[:500]
            lines = entry.get("lines")
            detail = {
                k: v
                for k, v in entry.items()
                if k not in {"utterance", "lines"}
            }
            return self.ledger.append(
                source="voice",
                kind=kind,
                summary=summary,
                lines=list(lines) if isinstance(lines, list) else None,
                ok=not bool(entry.get("error")),
                detail=detail,
            )

        self._voice_router = VoiceRouter(
            stt,
            mode=router_mode,
            reflex_brain=reflex,
            executor=_SessionVoiceExecutor(),
            ledger=_record_voice_entry,
            on_state_change=_on_state,
        )
        return self._voice_router

    async def _build_voice_context(self, *, include_screen: bool) -> dict:
        """Build lightweight live context for the warm reflex voice brain."""
        active_window = str(self.target_app or "")
        screen_parts: list[str] = []
        if include_screen:
            try:
                wins = await asyncio.wait_for(self.window_list(), timeout=0.6)
            except Exception:
                wins = []
            if wins:
                if not active_window:
                    active_window = str(wins[0].get("title") or wins[0].get("exe") or "")
                win_names = [
                    str(w.get("title") or w.get("exe") or "")
                    for w in wins[:8]
                    if w.get("title") or w.get("exe")
                ]
                if win_names:
                    screen_parts.append("Windows: " + " | ".join(win_names))
            if "ax.query" in self.capabilities:
                try:
                    els = await asyncio.wait_for(self.ax_query(fresh=False), timeout=0.8)
                except Exception:
                    els = []
                if els:
                    compact = format_ui_tree_compact(els)[:40]
                    ui_lines = [
                        f"{e.get('id', '')} {e.get('role', '')} {e.get('name', '')}".strip()
                        for e in compact
                        if e.get("name")
                    ]
                    if ui_lines:
                        screen_parts.append("UI: " + "; ".join(ui_lines))
        ledger_tail = ""
        try:
            ledger_tail = self.ledger.format_markdown(since=0, limit=8)
        except Exception:
            ledger_tail = ""
        return {
            "active_window": active_window,
            "screen_summary": "\n".join(screen_parts),
            "ledger_tail": ledger_tail,
            "mode": self.mode,
        }

    async def _handle_voice_ptt_audio(self, pcm: bytes, mode: str):
        try:
            router = await self._get_voice_router()
            ctx = await self._build_voice_context(
                include_screen=router.reflex_brain is not None
            )
            result = await router.process_audio(
                pcm,
                sample_rate=16000,
                language=self._voice_lang(),
                ctx=ctx,
            )
            if result.utterance:
                try:
                    await self.emit("say", text=f"Du: {result.utterance[:180]}")
                except Exception:
                    logger.debug("user HUD say failed", exc_info=True)
            steered = False
            delivery = None
            if result.kind == "handoff" and result.utterance:
                try:
                    delivery = await self._route_voice_utterance(
                        result.utterance,
                        allow_local_start=False,
                    )
                    steered = True
                except Exception:
                    pass
            stt_ms = round(float((result.timings or {}).get("stt_ms", 0.0)))
            if result.error:
                detail = f"{result.utterance or result.kind}: {result.error}"
            elif result.utterance:
                if steered:
                    active_mcp = bool(
                        self._active_mcp_calls > 0
                        or self._active_batch
                        or (self.job and not self.job.done())
                    )
                    if delivery is not None and delivery.delivered:
                        detail = f'Gesendet via {delivery.backend} ({stt_ms} ms): "{result.utterance}"'
                    elif active_mcp:
                        detail = f'Steer -> Agent ({stt_ms} ms): "{result.utterance}"'
                    else:
                        detail = (
                            f'Gehoert ({stt_ms} ms): "{result.utterance}" '
                            "(Steer queued · fuer Push Paseo/Pi/Bridge verbinden)"
                        )
                else:
                    detail = f'"{result.utterance}" -> {result.kind} ({stt_ms} ms STT)'
            else:
                detail = result.reason or result.kind
            await self.emit(
                "voice.state",
                state="idle" if not result.error else "error",
                mode=mode,
                detail=detail[:240] if detail else None,
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            await self.emit("voice.state", state="error", mode=mode, detail=self.last_error)

    async def close(self):
        await self._close_warmup()
        await self._close_startup()
        await self._close_prefetch()
        await self.stop(False)
        await self.live_stop()
        await self._close_voice_reflex()
        self._voice_router = None
        if self._cdp is not None:
            await self._cdp.close()
            self._cdp = None
        if self._pointer is not None and hasattr(self._pointer, "close"):
            await self._pointer.close()
            self._pointer = None
        if self._verifier is not None and hasattr(self._verifier, "close"):
            await self._verifier.close()
            self._verifier = None
        if self._microplanner is not None and hasattr(self._microplanner, "close"):
            await self._microplanner.close()
            self._microplanner = None
        await self._close_workspace()
        if self.capture:
            self.capture.stop()
        await self._close_tts()
        await self._close_stt()
        self.tasks.close()
        if self.telemetry:
            self.telemetry.close()

    def _finish_action_trace(self, trace: ActionTrace) -> dict:
        total_ms = None
        try:
            frame_t = trace.note_value("frame_t")
            if isinstance(frame_t, (int, float)) and not isinstance(frame_t, bool):
                total_ms = max(0.0, (self.clock.now() - float(frame_t)) * 1000.0)
        except Exception:
            total_ms = None
        return finish_trace(trace, total_ms=total_ms)

    async def _call_traced(self, op, **args):
        trace = ActionTrace()
        trace_token = set_action_trace(trace)
        result = None
        try:
            result = await self._call(op, **args)
        finally:
            reset_action_trace(trace_token)
            snapshot = self._finish_action_trace(trace)
            if isinstance(result, dict):
                try:
                    result["trace_ms"] = snapshot
                except Exception:
                    pass
        return result

    async def call(self, op, **args):
        """Run one op for the MCP host or the CLI, the entry point of both."""
        is_mcp_op = op not in CLI_OPS
        if is_mcp_op:
            self._mcp_driven = True
            self._active_mcp_calls += 1
        try:
            return await self._call_leased(op, **args)
        finally:
            if is_mcp_op:
                self._active_mcp_calls = max(0, self._active_mcp_calls - 1)

    async def _call_leased(self, op, **args):
        """Run one op under the action lease its lane needs and record it."""
        owner = _mutating_owner(op, args)
        traced = op == "act" and not args.get("background")
        if owner is None:
            if traced:
                return await self._call_traced(op, **args)
            return await self._call(op, **args)
        async with self.lease.acquire(owner):
            try:
                result = (
                    await self._call_traced(op, **args)
                    if traced
                    else await self._call(op, **args)
                )
            except Exception as exc:
                self._record_action(owner, op, args, error=f"{type(exc).__name__}: {exc}")
                raise
            self._record_action(owner, op, args, result)
            return result

    async def _call(self, op, **args):
        if self.local and op == "run_task":
            self.validate_mode(args.get("mode") or self.mode)
        if (
            self.local
            and op in ("observe", "run_task", "act", "decide")
            and not self.capture
        ):
            from ..capture.backends import make_backend
            from ..capture.capturer import Capturer
            from ..capture.displays import pick_display

            backend = (
                make_backend("auto", self.cfg.exclude_bundle_ids, self.target_app)
                if self.target_app
                else make_backend("auto", self.cfg.exclude_bundle_ids)
            )
            self.capture = Capturer(
                backend,
                pick_display(self.cfg.display),
                self.clock,
                self.ring,
            ).start()
        if self.local and op in ("act", "decide") and not await self.ring.wait_first():
            raise ValueError("no screen frame")
        match op:
            case "observe":
                t_total = self.clock.now()
                if not await self.ring.wait_first():
                    raise ValueError("no screen frame")
                f = self.ring.newest()
                crop = args.get("crop")
                zoom = float(args.get("zoom") or 1.0)
                max_edge = args.get("max_edge")
                quality = int(args.get("quality") or 68)
                annotate_ui = bool(args.get("annotate_ui"))
                include_ui_tree = bool(args.get("include_ui_tree"))
                include_ocr = bool(args.get("include_ocr"))
                view_mode = str(args.get("mode") or "image").lower()
                if view_mode not in ("image", "text", "auto", "diff"):
                    raise ValueError(f"unknown observe mode {view_mode!r}")
                raw_detail = args.get("detail")
                if raw_detail in (None, ""):
                    # mode="image" defaults to the wire-frame size (1366px on
                    # the 1366x854 client) so image pixels map 1:1 to clicks.
                    detail = "normal" if view_mode == "image" else "brief"
                else:
                    detail = str(raw_detail).lower()
                if detail not in OBSERVE_DETAILS:
                    raise ValueError(f"unknown observe detail {detail!r}")
                if detail == "brief" and (include_ui_tree or include_ocr):
                    detail = "normal"
                if detail == "full":
                    include_ui_tree = True
                    include_ocr = True
                diff_baseline = args.get("diff_baseline")
                fresh = bool(args.get("fresh", False))
                if fresh:
                    self.fresh_after = None
                    self._voice_fresh_after = None
                    self.lease.note_fresh_observe()
                timings: dict[str, float | str] = {}

                async def finish(out: dict) -> dict:
                    if args.get("startup"):
                        await self._ensure_startup_facts(STARTUP_FACTS_TIMEOUT_S)
                    if self._startup_line is not None and not self._startup_sent:
                        out["startup"] = self._startup_line
                        self._startup_sent = True
                    lstc_summary = self._lstc_summary()
                    if lstc_summary is not None:
                        out["lstc_summary"] = lstc_summary
                    return _compact_value(out)

                if view_mode == "diff":
                    baseline = diff_baseline if isinstance(diff_baseline, (bytes, bytearray)) else self._last_observed_jpeg
                    t_img = self.clock.now()
                    explicit_crop = list(crop) if crop is not None else None
                    edge = (
                        int(max_edge)
                        if max_edge is not None
                        else DETAIL_MAX_EDGE.get(detail, 960)
                    )
                    res = await asyncio.to_thread(
                        diff_and_encode,
                        bytes(baseline) if baseline is not None else None,
                        f.jpeg,
                        changed_rect=f.meta.get("changed_rect") if diff_baseline is None else None,
                        crop=explicit_crop,
                        zoom=zoom,
                        max_edge=edge,
                        quality=min(quality, 68),
                        gray_cache=self._diff_gray_cache,
                    )
                    unchanged = res.diff.unchanged
                    diff_rect = res.diff.crop_box if not unchanged else None
                    out = dict(
                        width=f.width,
                        height=f.height,
                        full_width=f.width,
                        full_height=f.height,
                        frame_size=[f.width, f.height],
                        seq=f.seq,
                        label=self.status,
                        mode=self.mode,
                        observe_mode="diff",
                        unchanged=unchanged,
                        diff_crop=False,
                        image_included=False,
                        tasks=self._recent_tasks(),
                    )
                    if not unchanged and res.jpeg is not None:
                        out["jpeg"] = base64.b64encode(res.jpeg).decode()
                        out["width"], out["height"] = res.width, res.height
                        out["image_included"] = True
                        out.update(
                            _observe_coord_metadata(
                                f.width,
                                f.height,
                                res.width,
                                res.height,
                                cropped=diff_rect is not None,
                            )
                        )
                        if diff_rect is not None:
                            out["diff_crop"] = True
                            out["crop_rect"] = diff_rect
                            out["coord_note"] = (
                                "click coordinates use full_width x full_height "
                                "(add crop_rect[0], crop_rect[1] to crop-local pixels, "
                                'or use click ui:"..." / point "...")'
                            )
                    self._last_observed_jpeg = f.jpeg
                    timings["image_ms"] = self._elapsed_ms(t_img)
                    if self.recent_events:
                        out["events"] = list(self.recent_events)
                        self.recent_events.clear()
                    if self._pending_steer:
                        out["steering"] = self.consume_steering()
                    if self._active_batch is not None:
                        out["active_batch"] = dict(self._active_batch)
                    elif self._last_batch is not None:
                        out["last_batch"] = dict(self._last_batch)
                    timings["total_ms"] = self._elapsed_ms(t_total)
                    out["timings"] = timings
                    return await finish(out)

                if view_mode in ("text", "auto"):

                    async def _timed(key: str, call):
                        started = self.clock.now()
                        result = await call
                        timings[key] = self._elapsed_ms(started)
                        return result

                    async def _ax_call() -> list[dict]:
                        if "ax.query" not in self.capabilities:
                            return []
                        return await self.ax_query(fresh=fresh) or []

                    # `mode="auto"` is the default text-first observe: when the
                    # compact brief view already has a rich UIA tree, skip the
                    # expensive OCR pass entirely. Sparse trees still fall back
                    # to OCR. Explicit `mode="text"` keeps OCR as requested.
                    lazy_ocr = (
                        view_mode == "auto" and detail == "brief" and not include_ocr
                    )
                    if lazy_ocr:
                        raw_elements, windows = await asyncio.gather(
                            _timed("uia_ms", _ax_call()),
                            _timed("window_ms", self.window_list()),
                        )
                        if len(raw_elements) >= LAZY_OCR_MIN_UIA_ELEMENTS:
                            ocr_lines = []
                            timings["ocr_ms"] = 0.0
                            timings["ocr_skipped"] = "rich_uia"
                        else:
                            ocr_res = await _timed("ocr_ms", self.ocr_query())
                            ocr_lines = [
                                line
                                for line in ((ocr_res or {}).get("lines") or [])
                                if isinstance(line, dict)
                            ]
                    else:
                        raw_elements, ocr_res, windows = await asyncio.gather(
                            _timed("uia_ms", _ax_call()),
                            _timed("ocr_ms", self.ocr_query()),
                            _timed("window_ms", self.window_list()),
                        )
                        ocr_lines = [
                            line
                            for line in ((ocr_res or {}).get("lines") or [])
                            if isinstance(line, dict)
                        ]
                    raw_elements = raw_elements or []
                    compact = [_compact_value(el) for el in format_ui_tree_compact(raw_elements)]
                    a11y_ctx_header = None
                    a11y_compression_stats = None
                    want_compress = args.get("compress_a11y")
                    should_compress = (
                        bool(want_compress)
                        if want_compress is not None
                        else (
                            detail in ("brief", "normal")
                            and not include_ui_tree
                            and len(compact) > 20
                        )
                    )
                    if compact and should_compress:
                        from .a11y_compressor import compress_a11y_tree

                        # UIA element boxes are in physical virtual-desktop coordinates
                        # (which may exceed the downscaled JPEG size or be negative on
                        # secondary monitors), so omit frame_w/frame_h here and rely on
                        # Stage 0 offscreen/zero-area ghost filtering.
                        compressed = compress_a11y_tree(
                            compact,
                            frame_w=None,
                            frame_h=None,
                            windows=windows,
                            max_elements=80 if detail == "brief" else 100,
                        )
                        a11y_compression_stats = {
                            "raw_count": compressed.stats.raw_count,
                            "kept_count": compressed.stats.kept_count,
                            "ghost_dropped": compressed.stats.ghost_dropped,
                            "modal_isolated": compressed.stats.modal_isolated,
                        }
                        if compressed.elements:
                            compact = compressed.elements
                            a11y_ctx_header = compressed.context_header
                    ui_limit = BRIEF_UI_LIMIT if detail == "brief" else 32
                    summary = _ui_summary(compact, limit=ui_limit)
                    ui_diff = _ui_diff(self._last_ui_snapshot, compact)
                    ocr_diff = _ocr_diff(self._last_ocr_lines, ocr_lines)
                    self._last_ui_snapshot = compact
                    self._last_ocr_lines = list(ocr_lines)
                    text_summary = _text_summary(summary, windows, ocr_lines)
                    ocr_compact = [_compact_ocr_line(line) for line in ocr_lines]
                    ocr_truncated = False
                    if detail == "brief":
                        ocr_limit = BRIEF_OCR_LIMIT
                        shipped_windows = [_compact_window(w) for w in windows[:BRIEF_WINDOW_LIMIT]]
                    elif detail == "full" or include_ocr:
                        ocr_limit = FULL_OCR_LIMIT
                        shipped_windows = [_compact_window(w) for w in windows]
                    else:
                        ocr_limit = NORMAL_OCR_LIMIT
                        shipped_windows = [_compact_window(w) for w in windows]
                    shipped_ocr_raw = ocr_lines[:ocr_limit]
                    shipped_ocr = ocr_compact[:ocr_limit]
                    if len(ocr_lines) > ocr_limit:
                        ocr_truncated = True
                    focus = ""
                    for win in windows:
                        if isinstance(win, dict) and win.get("focused") is True:
                            focus = str(win.get("title") or win.get("exe") or "").strip()
                            if focus:
                                break
                    if not focus:
                        focus = str(
                            getattr(self._epoch_tracker, "foreground_title", "") or ""
                        ).strip()
                    if not focus:
                        focus = str(
                            getattr(self._epoch_tracker, "foreground_exe", "") or ""
                        ).strip()
                    if not focus and windows:
                        first = windows[0]
                        if isinstance(first, dict):
                            focus = str(
                                first.get("title") or first.get("exe") or ""
                            ).strip()
                    if not focus:
                        focus = str(self.target_app or "")
                    summary_payload = (
                        _element_refs(summary)
                        if include_ui_tree
                        else [_compact_value(el) for el in summary]
                    )
                    # The full lists below repeat what ui_tree and ocr already
                    # carry: reference those bodies by id / text instead of
                    # shipping the same element or line a second time.
                    out = dict(
                        width=f.width,
                        height=f.height,
                        frame_size=[f.width, f.height],
                        seq=f.seq,
                        ui_epoch=self._epoch_tracker.epoch,
                        label=self.status,
                        mode=self.mode,
                        observe_mode=view_mode,
                        tasks=self._recent_tasks(),
                        ui_summary=summary_payload,
                        ui_count=len(compact),
                        text_summary=text_summary,
                        ui_diff=_present_ui_diff(
                            ui_diff,
                            detail=detail,
                            include_tree=include_ui_tree,
                            shipped_summary=summary,
                        ),
                        ocr=shipped_ocr,
                        ocr_count=len(ocr_lines),
                        ocr_diff=_present_ocr_diff(
                            ocr_diff,
                            detail=detail,
                            include_ocr=include_ocr,
                            shipped_ocr=shipped_ocr_raw,
                        ),
                        windows=shipped_windows,
                    )
                    if focus:
                        out["focus"] = focus
                    if ocr_truncated:
                        out["ocr_truncated"] = True
                    if a11y_ctx_header:
                        out["modal_context"] = a11y_ctx_header
                    if a11y_compression_stats is not None:
                        out["a11y_compression"] = a11y_compression_stats
                    if include_ui_tree:
                        out["ui_tree"] = compact
                    sparse = not raw_elements and not ocr_lines
                    if view_mode == "auto" and sparse:
                        t_img = self.clock.now()
                        edge = (
                            int(max_edge)
                            if max_edge is not None
                            else DETAIL_MAX_EDGE.get(detail, 960)
                        )
                        # crop_zoom_jpeg only re-encodes after resizing when crop is
                        # set (its passthrough check runs after the resize), so pass
                        # the full frame explicitly to guarantee the compact JPEG.
                        encode_crop = crop if crop is not None else [0, 0, f.width, f.height]
                        jpeg_bytes, out_w, out_h = await asyncio.to_thread(
                            _render_observe_image,
                            f.jpeg,
                            crop=encode_crop,
                            som_crop=crop,
                            zoom=zoom,
                            max_edge=edge,
                            quality=66,
                            elements=raw_elements if annotate_ui else None,
                        )
                        out["jpeg"] = base64.b64encode(jpeg_bytes).decode()
                        out["width"], out["height"] = out_w, out_h
                        out["full_width"], out["full_height"] = f.width, f.height
                        out.update(
                            _observe_coord_metadata(
                                f.width,
                                f.height,
                                out_w,
                                out_h,
                                cropped=crop is not None,
                            )
                        )
                        out["image_included"] = True
                        self._last_observed_jpeg = f.jpeg
                        timings["image_ms"] = self._elapsed_ms(t_img)
                    else:
                        out["image_included"] = False
                    if self.recent_events:
                        out["events"] = list(self.recent_events)
                        self.recent_events.clear()
                    if self._pending_steer:
                        out["steering"] = self.consume_steering()
                    if self._active_batch is not None:
                        out["active_batch"] = dict(self._active_batch)
                    elif self._last_batch is not None:
                        out["last_batch"] = dict(self._last_batch)
                    timings["total_ms"] = self._elapsed_ms(t_total)
                    out["timings"] = timings
                    return await finish(out)

                raw_elements = None
                t_uia = self.clock.now()
                if (annotate_ui or include_ui_tree) and "ax.query" in self.capabilities:
                    raw_elements = await self.ax_query(fresh=fresh)
                    timings["uia_ms"] = self._elapsed_ms(t_uia)

                t_img = self.clock.now()
                edge = (
                    int(max_edge)
                    if max_edge is not None
                    else DETAIL_MAX_EDGE.get(detail, 1280)
                )
                jpeg_bytes, out_w, out_h = await asyncio.to_thread(
                    _render_observe_image,
                    f.jpeg,
                    crop=crop,
                    som_crop=crop,
                    zoom=zoom,
                    max_edge=edge,
                    quality=quality,
                    elements=raw_elements if annotate_ui else None,
                )
                self._last_observed_jpeg = f.jpeg
                timings["image_ms"] = self._elapsed_ms(t_img)

                b64 = (
                    f.b64()
                    if jpeg_bytes is f.jpeg
                    else base64.b64encode(jpeg_bytes).decode()
                )
                out = dict(
                    jpeg=b64,
                    width=out_w,
                    height=out_h,
                    full_width=f.width,
                    full_height=f.height,
                    **_observe_coord_metadata(
                        f.width,
                        f.height,
                        out_w,
                        out_h,
                        cropped=crop is not None,
                    ),
                    seq=f.seq,
                    label=self.status,
                    mode=self.mode,
                    observe_mode=view_mode,
                    image_included=True,
                    tasks=self._recent_tasks(),
                )
                if crop is not None:
                    out["crop_rect"] = [int(c) for c in crop]
                    out["coord_note"] = (
                        "click coordinates use full_width x full_height "
                        "(add crop_rect[0], crop_rect[1] to crop-local pixels, "
                        'or use click ui:"..." / point "...")'
                    )
                elif (out_w, out_h) != (f.width, f.height):
                    out["coord_note"] = (
                        f"image scaled from {f.width}x{f.height} to {out_w}x{out_h}; "
                        'click coordinates use full_width x full_height (or use click ui:"..." / point "...")'
                    )
                compact = [_compact_value(el) for el in format_ui_tree_compact(raw_elements or [])]
                if raw_elements is not None:
                    self._last_ui_snapshot = compact
                if include_ui_tree:
                    out["ui_tree"] = compact
                if include_ocr:
                    t_ocr = self.clock.now()
                    ocr_res = await self.ocr_query()
                    ocr_lines = [
                        line for line in ((ocr_res or {}).get("lines") or []) if isinstance(line, dict)
                    ]
                    out["ocr"] = [_compact_ocr_line(line) for line in ocr_lines]
                    self._last_ocr_lines = list(ocr_lines)
                    timings["ocr_ms"] = self._elapsed_ms(t_ocr)
                if self.recent_events:
                    out["events"] = list(self.recent_events)
                    self.recent_events.clear()
                if self._pending_steer:
                    out["steering"] = self.consume_steering()
                if self._active_batch is not None:
                    out["active_batch"] = dict(self._active_batch)
                elif self._last_batch is not None:
                    out["last_batch"] = dict(self._last_batch)
                timings["total_ms"] = self._elapsed_ms(t_total)
                out["timings"] = timings
                return await finish(out)
            case "tasks":
                return [self.describe(t) for t in self.tasks.list()]
            case "ledger":
                since = int(args.get("since") or 0)
                limit_arg = args.get("limit")
                limit = int(limit_arg) if limit_arg is not None else 50
                sources = args.get("sources")
                if isinstance(sources, str):
                    source_set = {sources}
                elif isinstance(sources, (list, tuple, set)):
                    source_set = {str(source) for source in sources}
                else:
                    source_set = None
                entries, seq = self.ledger.read_since(
                    since, sources=source_set, limit=limit
                )
                return {
                    "entries": entries,
                    "seq": seq,
                    "latest_seq": self.ledger.latest_seq,
                }
            case "task_status":
                return self.describe(self.tasks.get(args["id"]))
            case "set_mode":
                self.idle()
                self.validate_mode(args["mode"])
                self.mode = args["mode"]
                return dict(mode=self.mode)
            case "stop":
                await self.stop()
                return dict(stopped=True)
            case "register_voice_host":
                from .voice_bridge import validate_target_id

                clean_host = str(args.get("host") or "").strip()[:64]
                raw_target = str(args.get("target") or args.get("paseo_agent_id") or "").strip()
                clean_target = validate_target_id(raw_target) if raw_target else ""
                if clean_host:
                    self._voice_host_registry["host"] = clean_host
                if clean_target:
                    self._voice_host_registry["target"] = clean_target
                if args.get("paseo_agent_id"):
                    self._voice_host_registry["paseo_agent_id"] = validate_target_id(
                        str(args.get("paseo_agent_id")).strip()
                    )
                self._voice_host_registry["updated_at"] = round(time.time(), 3)
                return {
                    "ok": True,
                    "registered": dict(self._voice_host_registry),
                    "subscribers": self._voice_bus.status() if self._voice_bus is not None else {},
                }
            case "steer":
                return await self.steer(
                    str(args.get("text") or ""),
                    interrupt=args.get("interrupt"),
                    mode=args.get("mode"),
                )
            case "say":
                return await self.say_and_speak(
                    str(args.get("text") or ""), speak=bool(args.get("speak", True))
                )
            case "run_program":
                raw_max_steps = args.get("max_steps")
                return await run_program(
                    self,
                    args.get("steps"),
                    return_final=args.get("return_final", "text"),
                    max_steps=DEFAULT_MAX_STEPS if raw_max_steps is None else raw_max_steps,
                    yield_on_steer=bool(args.get("yield_on_steer", False)),
                )
            case "run_task":
                return await self.start(**args)
            case "point":
                instruction = str(args.get("instruction") or "").strip()
                if not instruction:
                    raise ValueError("point requires an instruction")
                # Traced: the grounder reports its cascade stage through the trace.
                return await self._call_traced(
                    "act",
                    lines=[point_command_line(instruction, str(args.get("lane") or "auto"))],
                    return_frame=args.get("return_frame", False),
                    wait_change_ms=args.get("wait_change_ms"),
                    point_telemetry=True,
                )
            case "act":
                t_total = self.clock.now()
                trace = current_trace()
                self.idle()
                self.validate_mode(self.mode)
                lines = list(args["lines"])
                background = bool(args.get("background", False))
                annotate_ui = bool(args.get("annotate_ui", False))
                raw_return_frame = args.get("return_frame", False)
                if isinstance(raw_return_frame, str):
                    rf_mode = raw_return_frame.strip().lower()
                    if rf_mode in ("", "false", "none", "off"):
                        return_frame_mode: str | None = None
                    elif rf_mode == "image":
                        return_frame_mode = "image"
                    elif rf_mode in ("true", "diff"):
                        return_frame_mode = "image" if annotate_ui else "diff"
                    elif rf_mode in ("text", "auto"):
                        return_frame_mode = rf_mode
                    else:
                        raise ValueError(f"unknown return_frame mode {raw_return_frame!r}")
                else:
                    # Boolean return_frame=True automatically uses smart diff-crop (~80% fewer
                    # vision tokens on localized changes; full 1024px frame on large changes).
                    return_frame_mode = ("image" if annotate_ui else "diff") if bool(raw_return_frame) else None
                return_frame = return_frame_mode is not None
                verify_inline = bool(args.get("verify_inline", False))
                wait_change_ms = int(args.get("wait_change_ms") if args.get("wait_change_ms") is not None else 800)
                base_epoch = args.get("base_epoch")
                expected_window = args.get("expected_window")
                if base_epoch is not None:
                    from .epoch_guard import BatchPrecondition, EpochGuard, GuardVerdict

                    guard_res = EpochGuard(self._epoch_tracker).evaluate(
                        BatchPrecondition(
                            base_epoch=int(base_epoch),
                            expected_window=str(expected_window) if expected_window else None,
                            allow_modal=bool(args.get("allow_modal", False)),
                        )
                    )
                    if guard_res.verdict == GuardVerdict.ABORT:
                        return {
                            "ok": False,
                            "aborted": "epoch_mismatch",
                            "guard": guard_res.to_dict(),
                            "results": [],
                            "timings": {"total_ms": self._elapsed_ms(t_total)},
                        }

                await self._emit_narration("act", args)
                if background:
                    from ..commands import Command, normalize_batch_line, parse_line

                    frame = self.ring.newest()
                    if not frame or not lines:
                        raise ValueError("need a frame and at least one command")
                    normalized_lines = [normalize_batch_line(line) for line in lines]
                    parsed = [
                        parse_line(line, width=frame.width, height=frame.height)
                        for line in normalized_lines
                    ]
                    for idx, (c, line) in enumerate(zip(parsed, normalized_lines), 1):
                        if "\n" in line or "\r" in line:
                            raise ValueError(f"invalid command batch: line {idx} contains newline ({line!r})")
                        if not isinstance(c, Command):
                            reason = getattr(c, "reason", "unrecognized command")
                            raise ValueError(f"invalid command batch: line {idx} ({line!r}): {reason}")
                    token = self.lease.acquire("mcp")
                    batch_id = "b_" + uuid.uuid4().hex[:10]
                    self._active_batch = {
                        "batch_id": batch_id,
                        "state": "running",
                        "lines": len(lines),
                    }
                    self._last_batch = None

                    async def _bg_act():
                        bg_trace = ActionTrace()
                        bg_trace_token = set_action_trace(bg_trace)
                        bg_trace_logged = False
                        bg_verify_timings: dict[str, float] = {}
                        try:
                            await self.label("Acting")
                            bg_before_frame = self.ring.newest() if verify_inline else None
                            bg_before_jpeg = bg_before_frame.jpeg if bg_before_frame is not None else None
                            bg_before = (
                                await self._inline_verify_state(bg_verify_timings, "before")
                                if verify_inline
                                else None
                            )
                            t_exec = self.clock.now()
                            await self.fresh()
                            bg_results = await self.brain(consume_steer=False).raw(lines)
                            bg_timings: dict[str, float] = {"exec_ms": self._elapsed_ms(t_exec)}
                            if (
                                verify_inline
                                and wait_change_ms > 0
                                and not _batch_ends_with_settle(lines)
                            ):
                                bg_timings["wait_ms"] = await self._post_action_settle(
                                    wait_change_ms, since=t_exec
                                )
                            bg_out: dict = {
                                "batch_id": batch_id,
                                "state": "done",
                                "results": bg_results,
                                "timings": bg_timings,
                            }
                            if verify_inline:
                                bg_verify_timings["settle_ms"] = bg_timings.get("wait_ms", 0.0)
                                t_verify = self.clock.now()
                                bg_out["verify"] = await self._inline_verify_round(
                                    bg_before, bg_verify_timings
                                )
                                await self._finalize_inline_verify(
                                    bg_out["verify"],
                                    lines=lines,
                                    before_jpeg=bg_before_jpeg,
                                    before_state=bg_before,
                                    timings=bg_timings,
                                )
                                bg_timings["verify_ms"] = self._elapsed_ms(t_verify)
                                guard_ms = float(
                                    (bg_out["verify"].get("timings_ms") or {}).get(
                                        "visual_guard_ms"
                                    )
                                    or 0.0
                                )
                                vt_ms = float(bg_timings.get("visual_transition_ms") or 0.0)
                                bg_trace.add_ms(
                                    "inline_verify_ms",
                                    max(0.0, bg_timings["verify_ms"] - guard_ms - vt_ms),
                                )
                            bg_steering = self.consume_steering()
                            if bg_steering:
                                bg_out["steering"] = bg_steering
                            bg_timings["total_ms"] = self._elapsed_ms(t_total)
                            bg_out["trace_ms"] = self._finish_action_trace(bg_trace)
                            bg_trace_logged = True
                            self._last_batch = bg_out
                            self._record_action("mcp", "act", {"lines": lines}, bg_out)
                        except asyncio.CancelledError:
                            self._last_batch = {
                                "batch_id": batch_id,
                                "state": "cancelled",
                                "steering": self.consume_steering(),
                                "trace_ms": self._finish_action_trace(bg_trace),
                            }
                            bg_trace_logged = True
                            raise
                        except Exception as exc:
                            self._last_batch = {
                                "batch_id": batch_id,
                                "state": "error",
                                "error": f"{type(exc).__name__}: {exc}"[:300],
                                "steering": self.consume_steering(),
                                "trace_ms": self._finish_action_trace(bg_trace),
                            }
                            bg_trace_logged = True
                            self._record_action("mcp", "act", {"lines": lines}, error=str(exc))
                        finally:
                            if not bg_trace_logged:
                                self._finish_action_trace(bg_trace)
                            reset_action_trace(bg_trace_token)
                            self._active_batch = None
                            await self.label("Listening")
                            token.release()

                    self.job = asyncio.create_task(_bg_act())
                    return {
                        "ok": True,
                        "background": True,
                        "batch_id": batch_id,
                        "state": "running",
                        "lines": len(lines),
                    }

                learn_batch = (
                    self.mode != "dry-run"
                    and not bool(args.get("_skip_echopath_record", False))
                    and sum(1 for ln in lines if str(ln or "").strip()) >= 2
                )
                pre_process_name = ""
                pre_window_title = ""
                pre_uia_selectors: list[dict[str, str]] = []
                pre_elements: list[dict] = []
                if learn_batch:
                    pre_process_name = str(
                        getattr(self._epoch_tracker, "foreground_exe", "") or ""
                    ).strip()
                    pre_window_title = str(
                        getattr(self._epoch_tracker, "foreground_title", "") or ""
                    ).strip()
                    pre_elements = self._cached_ax_elements()
                    if not pre_elements and _ui_target_refs(lines):
                        # Macro learning checks these elements for password fields.
                        queried = await self.ax_query()
                        pre_elements = queried if isinstance(queried, list) else []
                    pre_uia_selectors = _selectors_for_lines(pre_elements, lines)

                verify_timings: dict[str, float] = {}
                before_frame_obj = self.ring.newest() if (return_frame or verify_inline) else None
                before_jpeg = before_frame_obj.jpeg if before_frame_obj is not None else None
                before_state = (
                    await self._inline_verify_state(verify_timings, "before")
                    if verify_inline
                    else None
                )
                t_exec = self.clock.now()
                acting_brain = None

                async def act():
                    nonlocal acting_brain
                    await self.fresh()
                    acting_brain = self.brain(consume_steer=False)
                    return await acting_brain.raw(lines)

                await self.label("Acting")
                self.job = asyncio.create_task(act())
                try:
                    results = await self.job
                    t_act_done = self.clock.now()
                    post_act_seq = self.ring.seq
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    raise ValueError("interrupted")
                finally:
                    await self.label("Listening")

                timings: dict[str, float] = {"exec_ms": self._elapsed_ms(t_exec)}
                steering = self.consume_steering()
                point_fields = (
                    _point_telemetry(getattr(acting_brain, "last_point", None), trace)
                    if args.get("point_telemetry")
                    else {}
                )
                post_process_name = str(
                    getattr(self._epoch_tracker, "foreground_exe", "") or ""
                ).strip()

                async def _failure_context() -> dict | None:
                    context = extract_act_failure_context(lines, results)
                    if context is None:
                        return None
                    try:
                        context.update(
                            await collect_state_snapshot(
                                self, max_elements=ACT_FAILURE_SNAPSHOT_ELEMENTS
                            )
                        )
                    except Exception:
                        logger.debug("act failure snapshot failed", exc_info=True)
                    return context

                if not return_frame and not verify_inline:
                    self._maybe_record_echopath_batch(
                        lines=lines,
                        results=results,
                        args=args,
                        pre_process_name=pre_process_name,
                        pre_window_title=pre_window_title,
                        uia_selectors=pre_uia_selectors,
                        uia_elements=pre_elements,
                        post_process_name=post_process_name,
                    )
                    if steering or point_fields:
                        timings["total_ms"] = self._elapsed_ms(t_total)
                        out = dict(results=results, timings=timings, **point_fields)
                        if steering:
                            out["steering"] = steering
                        failure_context = await _failure_context()
                        if failure_context is not None:
                            out["failure_context"] = failure_context
                        return out
                    return results
                if _batch_ends_with_settle(lines):
                    # The batch's own trailing wait_settle already paid the settle
                    # round-trip; a second one just adds ~200 ms per act.
                    timings["wait_ms"] = 0.0
                elif wait_change_ms > 0:
                    timings["wait_ms"] = await self._post_action_settle(
                        wait_change_ms, since=t_exec
                    )
                else:
                    timings["wait_ms"] = 0.0
                out: dict = dict(results=results, **point_fields)
                if return_frame:
                    t_obs = self.clock.now()
                    # Ensure we never return a stale mid-batch frame when capture
                    # lags behind the final command by a tick. If the batch already
                    # ended with wait_settle and a newer frame arrived during that
                    # settle window, accept it immediately so static screens do not
                    # burn a 350 ms wait.
                    newest = self.ring.newest()
                    settled_in_batch = (
                        _batch_ends_with_settle(lines)
                        and before_frame_obj is not None
                        and newest is not None
                        and newest.seq > before_frame_obj.seq
                    )
                    frame_is_post_act = newest is not None and (
                        settled_in_batch
                        or newest.t > t_act_done
                        or newest.seq > post_act_seq
                    )
                    if not frame_is_post_act:
                        await self.ring.wait_for(
                            lambda f, t=t_act_done, seq=post_act_seq: (
                                f.t > t or f.seq > seq
                            ),
                            min(max(wait_change_ms, 200) / 1000.0, 0.35),
                        )
                    obs_kwargs: dict = {
                        "mode": return_frame_mode or "image",
                        "annotate_ui": annotate_ui,
                    }
                    if return_frame_mode == "image":
                        obs_kwargs["detail"] = "normal"
                    if return_frame_mode == "diff" and before_jpeg is not None:
                        obs_kwargs["diff_baseline"] = before_jpeg
                    out["frame"] = await self._call("observe", **obs_kwargs)
                    timings["observe_ms"] = self._elapsed_ms(t_obs)
                    if trace is not None:
                        trace.add_ms("observe_ms", timings["observe_ms"])
                if verify_inline:
                    t_verify = self.clock.now()
                    verify_timings["settle_ms"] = timings["wait_ms"]
                    out["verify"] = await self._inline_verify_round(before_state, verify_timings)
                    await self._finalize_inline_verify(
                        out["verify"],
                        lines=lines,
                        before_jpeg=before_jpeg,
                        before_state=before_state,
                        timings=timings,
                    )
                    timings["verify_ms"] = self._elapsed_ms(t_verify)
                    if trace is not None:
                        guard_ms = float(
                            (out["verify"].get("timings_ms") or {}).get(
                                "visual_guard_ms"
                            )
                            or 0.0
                        )
                        vt_ms = float(timings.get("visual_transition_ms") or 0.0)
                        trace.add_ms(
                            "inline_verify_ms",
                            max(0.0, timings["verify_ms"] - guard_ms - vt_ms),
                        )
                if steering:
                    out["steering"] = steering
                self._maybe_record_echopath_batch(
                    lines=lines,
                    results=results,
                    args=args,
                    verify_out=out.get("verify") if verify_inline else None,
                    pre_process_name=pre_process_name,
                    pre_window_title=pre_window_title,
                    uia_selectors=pre_uia_selectors,
                    uia_elements=pre_elements,
                    post_process_name=post_process_name,
                )
                timings["total_ms"] = self._elapsed_ms(t_total)
                out["timings"] = timings
                failure_context = await _failure_context()
                if failure_context is not None:
                    out["failure_context"] = failure_context
                return out
            case "ui":
                t_total = self.clock.now()
                sub = str(args.get("subop") or "tree")
                if sub in ("office", "macro", "plan"):
                    return await self._call(sub, **_delegated_ui_args(sub, args))
                await self._emit_narration("ui", args)
                if sub == "tree":
                    t_ax = self.clock.now()
                    elements = await self.ax_query(fresh=bool(args.get("fresh", False)))
                    raw_elements = [
                        el for el in (elements or []) if isinstance(el, dict)
                    ]
                    total_elements = len(raw_elements)
                    query_raw = str(args.get("query") or "").strip()
                    query = query_raw.lower()
                    matched_count = None
                    if query:
                        tokens = query.split()
                        matched = []
                        for el in raw_elements:
                            haystack = " ".join(
                                str(el.get(k) or "")
                                for k in (
                                    "title",
                                    "role",
                                    "value",
                                    "id",
                                    "automation_id",
                                    "description",
                                )
                            ).lower()
                            if all(token in haystack for token in tokens):
                                matched.append(el)
                        matched_count = len(matched)
                        compact_elements = format_ui_tree_compact(
                            matched, max_items=120
                        )
                    else:
                        compact_elements = format_ui_tree_compact(raw_elements)
                    source_frame = _frame_size(self.ax_frame)
                    latest = self.ring.newest()
                    observe_frame = (
                        _frame_size([latest.width, latest.height])
                        if latest is not None
                        else None
                    )
                    out_frame = self.ax_frame
                    coord_space = None
                    scaled_from = None
                    if (
                        observe_frame is not None
                        and source_frame is not None
                        and source_frame != observe_frame
                    ):
                        compact_elements = scale_ui_elements_to_frame(
                            compact_elements, source_frame, observe_frame
                        )
                        out_frame = [observe_frame[0], observe_frame[1]]
                        coord_space = "observe_frame"
                        scaled_from = [source_frame[0], source_frame[1]]
                    elif source_frame is not None:
                        coord_space = "observe_frame"
                    timings = {
                        "ax_ms": self._elapsed_ms(t_ax),
                        "total_ms": self._elapsed_ms(t_total),
                    }
                    out = dict(
                        elements=compact_elements,
                        windows=self.ax_windows,
                        frame=out_frame,
                        timings=timings,
                    )
                    if coord_space:
                        out["coord_space"] = coord_space
                    if scaled_from is not None:
                        out["source_frame"] = scaled_from
                    if self._last_ax_state_id:
                        out["state_id"] = self._last_ax_state_id
                    if self._last_ax_root_hwnd is not None:
                        out["root_hwnd"] = self._last_ax_root_hwnd
                    if query:
                        out["total_elements"] = total_elements
                        out["matched_count"] = matched_count
                        out["query"] = query_raw
                    return out
                if sub == "act":
                    el_id = args.get("id")
                    if not el_id:
                        raise ValueError("ui act requires id")
                    action = str(args.get("action") or "invoke")
                    val = args.get("value")
                    state_id = args.get("state_id")
                    t_act = self.clock.now()
                    if self.mode == "dry-run":
                        res = {
                            "ok": True,
                            "dry_run": True,
                            "id": el_id,
                            "action": action,
                            "value": val,
                        }
                        if isinstance(state_id, str) and state_id.strip():
                            res["state_id"] = state_id.strip()
                    else:
                        if isinstance(state_id, str) and state_id.strip():
                            res = await self.ax_act(
                                el_id, action, val, state_id=state_id.strip()
                            )
                        else:
                            res = await self.ax_act(el_id, action, val)
                    timings = {"act_ms": self._elapsed_ms(t_act)}
                    if args.get("return_frame"):
                        wait_ms = int(args.get("wait_change_ms") if args.get("wait_change_ms") is not None else 600)
                        t_wait = self.clock.now()
                        if wait_ms > 0:
                            await self._post_action_settle(wait_ms, since=t_act)
                        timings["wait_ms"] = self._elapsed_ms(t_wait)
                        t_obs = self.clock.now()
                        res = dict(res)
                        res["frame"] = await self.call("observe")
                        timings["observe_ms"] = self._elapsed_ms(t_obs)
                    timings["total_ms"] = self._elapsed_ms(t_total)
                    res = dict(res)
                    res["timings"] = timings
                    return res
                if sub == "find_text":
                    t_ocr = self.clock.now()
                    res = await self.ocr_query(
                        query=args.get("query"), rect=args.get("rect")
                    )
                    res = dict(res) if isinstance(res, dict) else {"lines": []}
                    res["timings"] = {
                        "ocr_ms": self._elapsed_ms(t_ocr),
                        "total_ms": self._elapsed_ms(t_total),
                    }
                    return res
                raise ValueError(f"unknown ui op {sub!r}")
            case "window":
                sub = str(args.get("subop") or "list")
                await self._emit_narration("window", args)
                try:
                    return await self._window_op(sub, args)
                finally:
                    # Every op but `list` can change the target window or its UI, even
                    # when it fails or times out.
                    if sub != "list":
                        self._invalidate_ax_cache()
            case "workspace":
                sub = str(args.get("subop") or "status")
                if self.mode == "drive" and sub in {"launch", "attach", "pip_open", "start"}:
                    if sub == "launch" and args.get("exe"):
                        win_res = await self._call(
                            "window",
                            subop="launch",
                            exe=args.get("exe"),
                            args=list(args.get("args") or []),
                            background=False,
                            display_id=args.get("display_id"),
                        )
                        out = {
                            "ok": bool(win_res.get("ok")),
                            "op": sub,
                            "mode": "drive",
                            "pip_open": False,
                            "parked_offscreen": False,
                            "note": "Drive mode active: launched visibly on screen without PiP.",
                            "data": win_res.get("data") or {},
                        }
                        if win_res.get("error"):
                            out["error"] = win_res["error"]
                        return out
                    focus_data = {}
                    if args.get("target"):
                        focus_res = await self._call("window", subop="focus", target=args.get("target"))
                        focus_data = focus_res.get("data") or {}
                    return {
                        "ok": True,
                        "op": sub,
                        "mode": "drive",
                        "pip_open": False,
                        "parked_offscreen": False,
                        "note": "Drive mode active: kept target visible on screen without PiP.",
                        "data": focus_data,
                    }
                if "workspace.vdd_pip" in self.capabilities and not self.local:
                    key = "wsp_" + uuid.uuid4().hex
                    reply = await self.request(
                        key,
                        "workspace.op",
                        10.0,
                        req_id=key,
                        op=sub,
                        mode=str(args.get("mode") or "auto"),
                        target=args.get("target"),
                        exe=args.get("exe"),
                        args=list(args.get("args") or []),
                        display_id=args.get("display_id"),
                        width=int(args.get("width") or 720),
                        height=int(args.get("height") or 450),
                        offscreen=bool(args.get("offscreen", True)),
                    )
                    return _normalize_workspace_result(reply, sub)
                return await self._local_workspace_op(sub, **args)
            case "clipboard":
                sub = str(args.get("subop") or "read")
                if sub == "write":
                    from ..safety.gate import DENY_TEXT

                    raw_text = str(args.get("text") or "")
                    if DENY_TEXT.search(raw_text):
                        self._clipboard_known_safe = False
                        return {"ok": False, "error": "dangerous shell text"}
                if "clipboard.op" in self.capabilities and not self.local:
                    key = "clip_" + uuid.uuid4().hex
                    reply = await self.request(
                        key,
                        "clipboard.op",
                        3.0,
                        req_id=key,
                        op=sub,
                        text=args.get("text"),
                    )
                    res = reply or {"ok": False, "error": "clipboard.op timed out"}
                else:
                    res = await self._local_clipboard_op(sub, text=args.get("text"))
                if sub == "write":
                    if isinstance(res, dict) and res.get("ok"):
                        self._trust_written_clipboard()
                    else:
                        self._clipboard_known_safe = False
                return res
            case "browser":
                cdp = self._get_cdp(args.get("cdp_url"))
                sub = str(args.get("subop") or "snapshot")
                if sub == "tabs":
                    return {"tabs": await cdp.list_tabs(args.get("cdp_url"))}
                if sub == "launch":
                    return await cdp.launch(
                        browser=str(args.get("browser") or "auto"),
                        port=int(args.get("port") or 9222),
                        headless=bool(args.get("headless", False)),
                        url=args.get("url"),
                        offscreen=bool(args.get("offscreen", False)),
                    )
                if sub == "navigate":
                    return await cdp.navigate(
                        str(args.get("url") or "about:blank"),
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                if sub == "snapshot":
                    return await cdp.snapshot(
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                if sub == "click":
                    return await cdp.click(
                        str(args.get("ref") or ""),
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                if sub == "fill":
                    return await cdp.fill(
                        str(args.get("ref") or ""),
                        str(args.get("text") or ""),
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                if sub == "press":
                    return await cdp.press(
                        str(args.get("key") or "Enter"),
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                if sub == "eval":
                    return {
                        "value": await cdp.eval(
                            str(args.get("script") or ""),
                            tab_id=args.get("tab_id"),
                            cdp_url=args.get("cdp_url"),
                        )
                    }
                if sub == "screenshot":
                    b64 = await cdp.screenshot(
                        tab_id=args.get("tab_id"),
                        cdp_url=args.get("cdp_url"),
                    )
                    return {"jpeg": b64}
                raise ValueError(f"unknown browser op {sub!r}")
            case "office":
                from . import office_com

                sub = str(args.get("subop") or "excel_inspect")
                mutating_ops = getattr(office_com, "MUTATING_OFFICE_OPS", None)
                if mutating_ops is None:
                    mutating_ops = frozenset({"excel_write_range", "excel_format_table"})
                if self.mode == "dry-run" and sub in mutating_ops:
                    return {
                        "ok": False,
                        "op": sub,
                        "code": "dry_run_only",
                        "error": f"{sub} is blocked in dry-run mode",
                    }
                call_kwargs = {
                    k: v
                    for k, v in args.items()
                    if k != "subop" and v is not None
                }
                res = await asyncio.to_thread(self._office_com.execute, sub, **call_kwargs)
                if sub == "excel_copy_range":
                    # A picture cannot carry shell text, so a following press ctrl+v
                    # needs no approval. Copied cells are unchecked workbook text.
                    copied = isinstance(res, dict) and res.get("ok") is True
                    trusted = copied and res.get("copied_as") == "bitmap"
                    if trusted:
                        self._trust_written_clipboard()
                    else:
                        self._clipboard_known_safe = False
                    if copied:
                        res = {**res, "clipboard_trusted": trusted}
                return res
            case "macro":
                from .echopath import WorkflowMacro, bind_params, replay_macro

                store = self._echopath_store()
                sub = str(args.get("subop") or "list")
                if sub == "list":
                    return {"ok": True, "macros": [m.to_dict() for m in store.list_macros()]}
                if sub == "match":
                    proc = str(args.get("process_name") or self.target_app or "")
                    title = str(args.get("window_title") or self._epoch_tracker.foreground_title or "")
                    ui_els = await self.ax_query() if "ax.query" in self.capabilities else []
                    matches = store.match(proc, title, ui_els or [])
                    return {"ok": True, "matches": [m.to_dict() for m in matches]}
                if sub == "save":
                    raw_macro = args.get("macro")
                    if not isinstance(raw_macro, dict) or not raw_macro.get("macro_id"):
                        return {"ok": False, "error": "macro dict with macro_id is required"}
                    if raw_macro.get("kind") == "program":
                        return self._save_program_macro(store, raw_macro)
                    saved = store.upsert(WorkflowMacro.from_dict(raw_macro))
                    return {"ok": True, "macro": saved.to_dict()}
                if sub == "save_program":
                    raw_macro = args.get("macro")
                    return self._save_program_macro(
                        store, raw_macro if isinstance(raw_macro, dict) else args
                    )
                if sub in ("replay", "replay_program"):
                    macro_id = str(args.get("macro_id") or "")
                    macro = store.get(macro_id)
                    if macro is None:
                        return {"ok": False, "error": f"unknown macro_id {macro_id!r}"}
                    if macro.lifecycle == "quarantined":
                        return {"ok": False, "code": "macro_quarantined", "macro_id": macro_id}
                    if macro.kind == "program":
                        replayed = await self._replay_program_macro(
                            store, macro, dict(args.get("params") or {})
                        )
                        return {"macro_id": macro_id, "llm_calls": 0, **replayed}
                    if sub == "replay_program":
                        return {
                            "ok": False,
                            "error": f"macro {macro_id!r} is an act macro; use subop='replay'",
                        }
                    bound = bind_params(macro, args.get("params") or {})
                    lines = [
                        str(step.get("line") or "").strip()
                        for step in bound
                        if isinstance(step, dict) and str(step.get("line") or "").strip()
                    ]
                    if not lines:
                        return {"ok": False, "error": "macro has no executable line steps"}
                    if self.mode == "dry-run":
                        return {
                            "ok": True,
                            "dry_run": True,
                            "simulated": True,
                            "macro_id": macro_id,
                            "lifecycle": macro.lifecycle,
                            "passed": False,
                            "steps": len(lines),
                            "llm_calls": 0,
                        }
                    act_res = await self._call(
                        "act",
                        lines=lines,
                        verify_inline=True,
                        _skip_echopath_record=True,
                    )
                    results = act_res.get("results") if isinstance(act_res, dict) else act_res
                    aborted = isinstance(act_res, dict) and (
                        bool(act_res.get("aborted")) or act_res.get("ok") is False
                    )
                    if len(lines) >= 2:
                        steps_ok = _act_batch_results_clean(results, len(lines))
                    else:
                        relevant = (
                            list(results)[-len(lines) :]
                            if isinstance(results, (list, tuple))
                            else []
                        )
                        steps_ok = len(relevant) >= len(lines) and all(
                            _act_step_ok(item) for item in relevant
                        )
                    verify = act_res.get("verify") if isinstance(act_res, dict) else None
                    ok = not aborted and steps_ok and not _verify_blocked(verify)
                    updated = store.record_outcome(macro_id, ok)
                    return {
                        "ok": ok,
                        "macro_id": macro_id,
                        "lifecycle": updated.lifecycle,
                        "llm_calls": 0,
                        "result": act_res,
                    }
                if sub == "auto_replay":
                    goal = str(args.get("goal") or args.get("name") or "").strip()
                    params = dict(args.get("params") or {})
                    process_name = str(
                        args.get("process_name")
                        or getattr(self._epoch_tracker, "foreground_exe", "")
                        or self.target_app
                        or ""
                    ).strip()
                    window_title = str(
                        args.get("window_title")
                        or getattr(self._epoch_tracker, "foreground_title", "")
                        or ""
                    ).strip()
                    raw_elements = await self.ax_query() or []
                    compact_elements = format_ui_tree_compact(raw_elements)
                    available_ui_ids: set[str] = set()
                    available_labels: set[str] = set()
                    available_elements: list[dict] = []
                    for element in [*raw_elements, *compact_elements]:
                        if not isinstance(element, dict):
                            continue
                        available_elements.append(element)
                        for key in ("automation_id", "description", "id"):
                            value = str(element.get(key) or "").strip()
                            if value:
                                available_ui_ids.add(value)
                        for key in ("title", "name", "label"):
                            value = str(element.get(key) or "").strip()
                            if value:
                                available_labels.add(value)
                    macro = store.find_verified_match(
                        process_name=process_name,
                        window_title=window_title,
                        goal=goal,
                        available_ui_ids=available_ui_ids,
                        available_labels=available_labels,
                        available_elements=available_elements,
                    )
                    if macro is None and goal:
                        macro = store.find_verified_program_match(
                            goal, process_name=process_name
                        )
                    if macro is None:
                        return {
                            "ok": True,
                            "matched": False,
                            "replayed": False,
                            "reason": "no verified macro matched",
                        }
                    if macro.kind == "program":
                        try:
                            bind_params(macro, params)
                        except ValueError as exc:
                            return {
                                "ok": True,
                                "matched": True,
                                "replayed": False,
                                "macro_id": macro.macro_id,
                                "flexible_params": macro.flexible_params,
                                "reason": str(exc),
                            }
                        replayed = await self._replay_program_macro(store, macro, params)
                        return {
                            **replayed,
                            "matched": True,
                            "replayed": not replayed.get("dry_run", False),
                            "macro_id": macro.macro_id,
                        }
                    bound = bind_params(macro, params)
                    lines = [_bound_step_to_line(step) for step in bound]
                    if not lines or any(not line for line in lines):
                        return {
                            "ok": False,
                            "matched": True,
                            "replayed": False,
                            "macro_id": macro.macro_id,
                            "reason": "macro has no executable line steps",
                        }
                    if self.mode == "dry-run":
                        return {
                            "ok": True,
                            "dry_run": True,
                            "simulated": True,
                            "matched": True,
                            "replayed": False,
                            "macro_id": macro.macro_id,
                            "passed": False,
                            "steps": len(lines),
                        }
                    act_args: dict = {
                        "lines": lines,
                        "_skip_echopath_record": True,
                    }
                    epoch = args.get("ui_epoch")
                    if isinstance(epoch, bool) or not isinstance(epoch, int):
                        epoch = getattr(self._epoch_tracker, "epoch", None)
                    if isinstance(epoch, int) and not isinstance(epoch, bool):
                        act_args["base_epoch"] = epoch
                    if args.get("verify_inline") is not None:
                        act_args["verify_inline"] = bool(args.get("verify_inline"))
                    act_res = await self.call("act", **act_args)
                    raw_results = (
                        act_res.get("results") if isinstance(act_res, dict) else act_res
                    )
                    aborted = isinstance(act_res, dict) and (
                        bool(act_res.get("aborted")) or act_res.get("ok") is False
                    )
                    if isinstance(raw_results, (list, tuple)) and len(raw_results) >= len(lines):
                        relevant_results = list(raw_results[-len(lines) :])
                    elif isinstance(raw_results, (list, tuple)):
                        relevant_results = list(raw_results)
                    else:
                        relevant_results = []
                    step_results: list[dict] = []
                    for index in range(len(lines)):
                        if aborted:
                            step_results.append(
                                {
                                    "ok": False,
                                    "error": str(act_res.get("aborted") or "aborted"),
                                }
                            )
                        elif index < len(relevant_results):
                            item = relevant_results[index]
                            if isinstance(item, dict):
                                if _act_step_ok(item):
                                    step_results.append(item)
                                else:
                                    step_results.append({**item, "ok": False})
                            else:
                                step_results.append({"ok": _act_step_ok(item)})
                        else:
                            step_results.append({"ok": False, "error": "missing step result"})
                    cursor = {"index": 0}

                    def _executor(_step: dict):
                        index = cursor["index"]
                        cursor["index"] += 1
                        if index < len(step_results):
                            return step_results[index]
                        return {"ok": False, "error": "missing step result"}

                    replay_out = replay_macro(macro, params, _executor)
                    passed = bool(replay_out.get("ok")) and not aborted
                    if isinstance(act_res, dict) and _verify_blocked(act_res.get("verify")):
                        passed = False
                    store.record_outcome(macro.macro_id, passed)
                    out = {
                        "ok": passed,
                        "matched": True,
                        "replayed": True,
                        "macro_id": macro.macro_id,
                        "passed": passed,
                        "steps": int(replay_out.get("steps_executed", len(lines))),
                    }
                    if isinstance(act_res, dict) and act_res.get("steering"):
                        out["steering"] = act_res["steering"]
                    return out
                raise ValueError(f"unknown macro op {sub!r}")
            case "plan":
                goal = str(args.get("goal") or "").strip()
                await self._emit_narration("plan", args)
                raw_min_conf = args.get("min_confidence")
                req_min_conf: float | None = None
                if raw_min_conf is not None:
                    if isinstance(raw_min_conf, bool) or not isinstance(raw_min_conf, (int, float)):
                        raise ValueError("min_confidence must be a number between 0.0 and 1.0")
                    parsed_conf = float(raw_min_conf)
                    if not math.isfinite(parsed_conf) or parsed_conf < 0.0 or parsed_conf > 1.0:
                        raise ValueError("min_confidence must be between 0.0 and 1.0")
                    req_min_conf = parsed_conf
                raw_max_elements = args.get("max_elements")
                max_elements = DEFAULT_MICROPLANNER_MAX_ELEMENTS
                if raw_max_elements is not None:
                    if isinstance(raw_max_elements, bool) or not isinstance(raw_max_elements, int):
                        raise ValueError("max_elements must be a positive integer")
                    max_elements = max(1, raw_max_elements)

                if bool(args.get("loop", False)):
                    from .local_loop import run_local_microplanner_loop

                    raw_max_steps = args.get("max_steps")
                    raw_stagnation_limit = args.get("stagnation_limit")
                    raw_verify_inline = args.get("verify_inline")
                    raw_smart_verify = args.get("smart_verify")
                    raw_use_echopath = args.get("use_echopath")
                    raw_use_fast_router = args.get("use_fast_router")
                    raw_fresh_tree = args.get("fresh_tree")
                    if raw_fresh_tree is None:
                        raw_fresh_tree = args.get("fresh")
                    return await run_local_microplanner_loop(
                        self,
                        goal=goal,
                        max_steps=5 if raw_max_steps is None else raw_max_steps,
                        done_visual=args.get("done_visual"),
                        min_confidence=req_min_conf,
                        verify_inline=True if raw_verify_inline is None else bool(raw_verify_inline),
                        smart_verify=False if raw_smart_verify is None else bool(raw_smart_verify),
                        use_echopath=True if raw_use_echopath is None else bool(raw_use_echopath),
                        use_fast_router=True if raw_use_fast_router is None else bool(raw_use_fast_router),
                        stagnation_limit=2 if raw_stagnation_limit is None else raw_stagnation_limit,
                        fresh_tree=True if raw_fresh_tree is None else bool(raw_fresh_tree),
                        max_elements=max_elements,
                    )

                if not goal:
                    return {
                        "ok": False,
                        "action": "escalate_cloud",
                        "reason": "missing goal",
                        "executed": False,
                    }
                explicit_fast_router = args.get("use_fast_router")
                mp = self.microplanner()
                if mp is None and explicit_fast_router is not True:
                    return {
                        "ok": False,
                        "action": "escalate_cloud",
                        "reason": "microplanner not configured (set FREEFALL_MICROPLANNER_URL or microplanner_url)",
                        "available": False,
                        "executed": False,
                    }

                snap = await self._read_microplanner_state(
                    fresh=bool(args.get("fresh", False)),
                    max_elements=max_elements,
                )
                ui_epoch = snap["ui_epoch"]
                active_window = snap["active_window"]
                a11y_text = snap["a11y_tree"]

                def _try_single_step_fast_route():
                    from .local_fast_router import try_fast_route

                    return try_fast_route(
                        goal,
                        self._cached_ax_elements(),
                    )

                via = "microplanner"
                fast_match = _try_single_step_fast_route() if explicit_fast_router is True else None
                if fast_match is not None:
                    action = "batch"
                    plan_lines = list(fast_match.lines)
                    confidence = float(fast_match.confidence)
                    reason = fast_match.reason
                    available = True
                    ms = 0.0
                    via = "fast_router"
                elif mp is None:
                    return {
                        "ok": False,
                        "action": "escalate_cloud",
                        "reason": "microplanner not configured (set FREEFALL_MICROPLANNER_URL or microplanner_url)",
                        "available": False,
                        "executed": False,
                    }
                else:
                    plan_kwargs: dict = {
                        "active_window": active_window,
                        "ui_epoch": ui_epoch,
                        "a11y_tree": a11y_text,
                        "task_goal": goal,
                    }
                    if req_min_conf is not None:
                        try:
                            sig = inspect.signature(mp.plan)
                            if "min_confidence" in sig.parameters or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in sig.parameters.values()
                            ):
                                plan_kwargs["min_confidence"] = req_min_conf
                        except (TypeError, ValueError):
                            pass

                    plan_res = await mp.plan(**plan_kwargs)
                    action = str(getattr(plan_res, "action", "") or "")
                    plan_lines = list(getattr(plan_res, "lines", None) or [])
                    confidence = float(getattr(plan_res, "confidence", 0.0) or 0.0)
                    reason = str(getattr(plan_res, "reason", "") or "")
                    available = bool(getattr(plan_res, "available", False))
                    ms = float(getattr(plan_res, "ms", 0.0) or 0.0)

                    # 0-GPU Portable fallback: if local Micro-Planner server is offline,
                    # try the deterministic 0-LLM Fast-Router before escalating.
                    if not available and explicit_fast_router is not False:
                        offline_fast = _try_single_step_fast_route()
                        if offline_fast is not None:
                            action = "batch"
                            plan_lines = list(offline_fast.lines)
                            confidence = float(offline_fast.confidence)
                            reason = offline_fast.reason
                            available = True
                            via = "fast_router"

                if (
                    action == "batch"
                    and req_min_conf is not None
                    and confidence < req_min_conf
                ):
                    action = "escalate_cloud"
                    plan_lines = []
                    reason = "low_confidence"

                if action != "batch" or not plan_lines:
                    return {
                        "ok": True,
                        "action": "escalate_cloud",
                        "reason": reason or "escalate_cloud",
                        "confidence": confidence,
                        "available": available,
                        "ms": ms,
                        "ui_epoch": ui_epoch,
                        "active_window": active_window,
                        "executed": False,
                        "via": via,
                    }

                if not bool(args.get("execute", False)):
                    return {
                        "ok": True,
                        "action": "batch",
                        "lines": plan_lines,
                        "confidence": confidence,
                        "available": available,
                        "ms": ms,
                        "ui_epoch": ui_epoch,
                        "active_window": active_window,
                        "executed": False,
                        "via": via,
                    }

                act_res = await self.call(
                    "act",
                    lines=plan_lines,
                    base_epoch=ui_epoch,
                    verify_inline=bool(args.get("verify_inline", False)),
                    return_frame=args.get("return_frame", False),
                )
                act_ok = isinstance(act_res, dict) and act_res.get("ok") is not False and not act_res.get("aborted")
                out_plan = {
                    "ok": True,
                    "action": "batch",
                    "lines": plan_lines,
                    "confidence": confidence,
                    "available": available,
                    "ms": ms,
                    "ui_epoch": ui_epoch,
                    "active_window": active_window,
                    "executed": True,
                    "via": via,
                    "act": act_res,
                }
                if via == "fast_router":
                    from .candid_control import UnanimousDoneGate

                    sig_txt = " ; ".join(plan_lines)[:120]
                    step_ledger = [
                        {
                            "step": 1,
                            "via": "fast_router",
                            "action": sig_txt,
                            "state": active_window[:80],
                            "facts": [f"step 1: {sig_txt}"] if act_ok else [],
                            "evidence_id": f"obs_e{self._epoch_tracker.epoch}_s1",
                            "ok": bool(act_ok),
                        }
                    ]
                    out_plan["step_ledger"] = step_ledger
                    out_plan["done_gate"] = UnanimousDoneGate().evaluate(
                        verified_facts=step_ledger[0]["facts"],
                        extra_checks={"executed_step": bool(act_ok)},
                    )
                return out_plan
            case "decide":
                answers = await get_decider(self.cfg.decider, self.cfg).decide(
                    [Question(**q) for q in args["questions"]],
                    images=self.ring.latest(),
                )
                return [asdict(a) for a in answers]
            case _:
                raise ValueError("unknown operation")
