"""App-agnostic, language-agnostic Windows GUI trace & grounding dataset harvester.

Captures or processes ``(screenshot, process_name, window_title, ui_elements, ocr_lines)``
either live from the running Freefall hub (``--live``) or offline from recorded session
directories (``--offline-dir``), producing normalized 0..1000 grounding records with:
- Full native UI language preservation (EN, DE, FR, ES, CJK, etc.)
- Native pixel dimensions and exact ``box_px`` metadata preserved alongside
  normalized ``norm_box`` (and ``--preserve-native`` saves native-resolution images)
- A descriptive prompt (``"Fett (Button)"``) and, when it is unambiguous on the
  screenshot, the short name a person would use (``"Fett"``)
- Universal 3-stage Hard Negative generation (50% Same-App State/Tab-Swap on the
  full frame or a zoom crop, 30% Erased-Box Inpainting using pure Pillow, 20%
  Modal/Overlay Occlusion)
- Perceptual (dHash) + SHA-256 deduplication against eval holdouts
- Secret redaction via ``freefall.server.trace_export.redact_secrets``
- Clean ``train.jsonl``, ``val.jsonl`` (no window on both sides), ``frames.jsonl``
  (all labels per screenshot), ``manifest.json``, and relative ``images/``

Live capture only reads, but it shares the hub session: an ``observe`` also hands out
pending events and voice steering. Do not harvest while an agent is working.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import random
import re
import statistics
import sys
import zipfile
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, ImageDraw

# Ensure brain/src is importable when running as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_SRC = _REPO_ROOT / "brain" / "src"
if _BRAIN_SRC.is_dir() and str(_BRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(_BRAIN_SRC))

from freefall.point.grounder import _zoom_crop_box  # noqa: E402
from freefall.server.trace_export import redact_secrets, redact_structure  # noqa: E402

TARGET_WIDTH = 960
TARGET_HEIGHT = 600
DEFAULT_MAX_INPAINT_SIZE = 48
DEFAULT_NEG_RATIO = 0.25
DEFAULT_VAL_RATIO = 0.10
DEFAULT_PHASH_THRESHOLD = 4

NEGATIVE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("tab_swap", 0.50),
    ("erased_inpaint", 0.30),
    ("modal_occlusion", 0.20),
)

# Freefall's `ui tree` reply stops after this many elements (format_ui_tree_compact).
# A frame with exactly this many may show controls that are missing from the list.
UI_TREE_LIMIT = 120
MAX_SHORT_PROMPT_WORDS = 6
MAX_SHORT_PROMPT_CHARS = 40
# Share of the screen that may change between screenshot and UIA walk before the boxes count as stale.
# `observe(mode="diff")` reports at least 240x240 px, so a blinking caret is already 10% of a 960x600 frame.
MAX_CHANGED_AREA = 0.12

_SHORTCUT_KEYS = r"(?:Strg|Ctrl|Alt|Umschalt|Shift|Win)"
_SHORTCUT_SUFFIX = re.compile(
    rf"\s*(?:\((?:{_SHORTCUT_KEYS}\+[^()]*|F\d{{1,2}})\)|\b{_SHORTCUT_KEYS}\+\S+)$", re.IGNORECASE
)
_WINDOW_TITLE_SEP = re.compile(r"\s+[-\u2013\u2014|]\s+")
logger = logging.getLogger(__name__)


class HubOfflineError(RuntimeError):
    """No running Freefall hub with a connected app answers on the control port."""


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def compute_image_hashes(img: Image.Image) -> tuple[str, str]:
    """Return ``(sha256_hex, dhash_hex)`` for an image."""
    rgb = img.convert("RGB")
    sha256_hex = hashlib.sha256(rgb.tobytes()).hexdigest()

    # 64-bit difference hash (9x8 grayscale -> 8x8 horizontal gradients)
    gray = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    dhash_hex = f"{bits:016x}"
    return sha256_hex, dhash_hex


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two equal-length hex hashes."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def load_eval_hashes(path: str | Path | None) -> tuple[set[str], set[str]]:
    """Load eval holdout SHA-256 and perceptual dHash sets from JSON/JSONL/text."""
    sha_set: set[str] = set()
    dhash_set: set[str] = set()
    if path is None:
        return sha_set, dhash_set
    p = Path(path)
    if not p.exists():
        return sha_set, dhash_set

    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return sha_set, dhash_set
    manifest_dir = p.parent
    unreadable_images = 0

    def _collect(item: Any) -> None:
        nonlocal unreadable_images
        if isinstance(item, str):
            val = item.strip().lower()
            if len(val) == 64:
                sha_set.add(val)
            elif len(val) == 16:
                dhash_set.add(val)
        elif isinstance(item, Mapping):
            has_pixel_sha = False
            has_dhash = False
            if item.get("pixel_sha256"):
                sha_set.add(str(item["pixel_sha256"]).strip().lower())
                has_pixel_sha = True
            for k in ("sha256", "image_sha256"):
                if k in item and item[k]:
                    sha_set.add(str(item[k]).strip().lower())
            for k in ("dhash", "phash", "image_dhash"):
                if k in item and item[k]:
                    dhash_set.add(str(item[k]).strip().lower())
                    has_dhash = True
            if (not has_pixel_sha or not has_dhash) and item.get("image"):
                img_path = Path(str(item["image"]))
                if not img_path.is_absolute():
                    img_path = manifest_dir / img_path
                if img_path.is_file():
                    try:
                        with Image.open(img_path) as img:
                            img_sha, img_dhash = compute_image_hashes(img)
                    except (OSError, ValueError):
                        unreadable_images += 1
                    else:
                        if not has_pixel_sha:
                            sha_set.add(img_sha)
                        if not has_dhash:
                            dhash_set.add(img_dhash)
                else:
                    unreadable_images += 1
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            for sub in item:
                _collect(sub)

    parsed_json = False
    if raw.startswith("{") or raw.startswith("["):
        try:
            _collect(json.loads(raw))
            parsed_json = True
        except json.JSONDecodeError:
            pass
    if not parsed_json:
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                _collect(json.loads(line))
            else:
                _collect(line)

    if unreadable_images:
        logger.warning(
            "Eval manifest %s had %d missing or unreadable image(s)",
            p,
            unreadable_images,
        )
    return sha_set, dhash_set


def is_eval_duplicate(
    sha256_hex: str,
    dhash_hex: str,
    eval_sha256: set[str],
    eval_dhashes: set[str],
    *,
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
) -> bool:
    """Return True if an image matches any eval holdout hash."""
    if sha256_hex in eval_sha256:
        return True
    for ref_hash in eval_dhashes:
        if hamming_distance_hex(dhash_hex, ref_hash) <= phash_threshold:
            return True
    return False


def resize_screenshot(img: Image.Image) -> Image.Image:
    """Normalize a screenshot to 960x600 RGB without downscaling below 960x600."""
    rgb = img.convert("RGB")
    if rgb.size != (TARGET_WIDTH, TARGET_HEIGHT):
        return rgb.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.Resampling.LANCZOS)
    return rgb


def _parse_bbox_raw(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, Mapping):
        if all(k in raw for k in ("x1", "y1", "x2", "y2")):
            return float(raw["x1"]), float(raw["y1"]), float(raw["x2"]), float(raw["y2"])
        if all(k in raw for k in ("left", "top", "right", "bottom")):
            return float(raw["left"]), float(raw["top"]), float(raw["right"]), float(raw["bottom"])
        if all(k in raw for k in ("x", "y", "width", "height")):
            x, y = float(raw["x"]), float(raw["y"])
            return x, y, x + float(raw["width"]), y + float(raw["height"])
        if all(k in raw for k in ("x", "y", "w", "h")):
            x, y = float(raw["x"]), float(raw["y"])
            return x, y, x + float(raw["w"]), y + float(raw["h"])
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        return float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
    return None


def element_corners(elem: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Return an element's ``(x1, y1, x2, y2)`` from any supported box field.

    ``bbox``/``rect``/``bounds`` lists hold corners. Freefall's own UIA elements
    carry ``box: [x, y, width, height]`` instead.
    """
    raw_corners = elem.get("bbox") or elem.get("rect") or elem.get("bounds")
    box = elem.get("box")
    try:
        if raw_corners:
            return _parse_bbox_raw(raw_corners)
        if isinstance(box, Sequence) and not isinstance(box, (str, bytes)) and len(box) == 4:
            x, y, width, height = (float(v) for v in box)
            return x, y, x + width, y + height
        return _parse_bbox_raw(box)
    except (TypeError, ValueError):
        return None


def normalize_bbox(
    raw_bbox: Any,
    src_width: int,
    src_height: int,
    *,
    coord_space: str = "pixel",
) -> list[int] | None:
    """Convert pixel or normalized bbox into clamped ``[x1, y1, x2, y2]`` in 0..1000."""
    parsed = _parse_bbox_raw(raw_bbox)
    if parsed is None:
        return None
    x1, y1, x2, y2 = parsed
    if x2 <= x1 or y2 <= y1:
        return None

    if coord_space == "norm1000":
        nx1, ny1, nx2, ny2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    else:
        w = max(1, src_width)
        h = max(1, src_height)
        nx1 = int(round((x1 / w) * 1000.0))
        ny1 = int(round((y1 / h) * 1000.0))
        nx2 = int(round((x2 / w) * 1000.0))
        ny2 = int(round((y2 / h) * 1000.0))

    nx1 = _clamp(nx1, 0, 1000)
    ny1 = _clamp(ny1, 0, 1000)
    nx2 = _clamp(nx2, 0, 1000)
    ny2 = _clamp(ny2, 0, 1000)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [nx1, ny1, nx2, ny2]


def bbox_to_pixel_box(bbox_norm: Sequence[int], width: int = TARGET_WIDTH, height: int = TARGET_HEIGHT) -> tuple[int, int, int, int]:
    """Convert normalized 0..1000 ``[x1, y1, x2, y2]`` to pixel coordinates."""
    x1 = _clamp(int(round(bbox_norm[0] * width / 1000.0)), 0, width - 1)
    y1 = _clamp(int(round(bbox_norm[1] * height / 1000.0)), 0, height - 1)
    x2 = _clamp(int(round(bbox_norm[2] * width / 1000.0)), x1 + 1, width)
    y2 = _clamp(int(round(bbox_norm[3] * height / 1000.0)), y1 + 1, height)
    return x1, y1, x2, y2


def native_box_px(
    raw_bbox: Any,
    src_width: int,
    src_height: int,
    *,
    coord_space: str = "pixel",
) -> list[int] | None:
    """Return an exact clamped native-pixel ``[x1, y1, x2, y2]`` box."""
    parsed = _parse_bbox_raw(raw_bbox)
    if parsed is None:
        return None
    x1, y1, x2, y2 = parsed
    if x2 <= x1 or y2 <= y1:
        return None
    width = max(1, int(src_width))
    height = max(1, int(src_height))
    if coord_space == "norm1000":
        px1 = int(round((x1 / 1000.0) * width))
        py1 = int(round((y1 / 1000.0) * height))
        px2 = int(round((x2 / 1000.0) * width))
        py2 = int(round((y2 / 1000.0) * height))
    else:
        px1 = int(round(x1))
        py1 = int(round(y1))
        px2 = int(round(x2))
        py2 = int(round(y2))
    px1 = _clamp(px1, 0, width - 1)
    py1 = _clamp(py1, 0, height - 1)
    px2 = _clamp(px2, px1 + 1, width)
    py2 = _clamp(py2, py1 + 1, height)
    return [px1, py1, px2, py2]


def bbox_center(bbox_norm: Sequence[int]) -> dict[str, int]:
    """Return center ``{"x": int, "y": int}`` in 0..1000 coordinates."""
    return {
        "x": _clamp((int(bbox_norm[0]) + int(bbox_norm[2])) // 2, 0, 1000),
        "y": _clamp((int(bbox_norm[1]) + int(bbox_norm[3])) // 2, 0, 1000),
    }


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return redact_secrets(" ".join(str(value).split()))


def _build_instruction(label: str, role: str) -> str:
    """Preserve exact native UI language of the control without translating."""
    if role and role.lower() not in ("unknown", "text", "ocr", "pane", "group"):
        return f"{label} ({role})"
    return label


def short_prompt(label: str) -> str | None:
    """Return the 1-6 word name a person would say, without shortcut hint or ellipsis."""
    name = _SHORTCUT_SUFFIX.sub("", label).rstrip(" .:\u2026")
    if not 2 <= len(name) <= MAX_SHORT_PROMPT_CHARS or len(name.split()) > MAX_SHORT_PROMPT_WORDS:
        return None
    if "[REDACTED]" in name or not any(char.isalnum() for char in name):
        return None
    return name


def _boxes_overlap(a: Sequence[int], b: Sequence[int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _add_short_instructions(candidates: list[dict[str, Any]]) -> None:
    """Set ``name_is_unique`` and ``short_instruction``.

    A name that two separate controls share has no single right answer, so it is no short prompt.
    """
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        cand["short_instruction"] = short_prompt(cand["label"])
        by_name[(cand["short_instruction"] or cand["label"]).casefold()].append(cand)
    for same_name in by_name.values():
        is_unique = all(
            _boxes_overlap(same_name[i]["bbox"], same_name[j]["bbox"])
            for i in range(len(same_name))
            for j in range(i + 1, len(same_name))
        )
        for cand in same_name:
            cand["name_is_unique"] = is_unique
            if not is_unique:
                cand["short_instruction"] = None


def _element_label(elem: Mapping[str, Any]) -> str:
    return _clean_text(elem.get("name") or elem.get("label") or elem.get("title") or elem.get("text"))


def collect_visible_labels(frame: Mapping[str, Any]) -> list[str]:
    """Every text that may be readable on the screenshot, including elements that are no valid target."""
    labels = [
        _element_label(elem)
        for field in ("ui_elements", "ocr_lines")
        for elem in frame.get(field) or []
        if isinstance(elem, Mapping) and elem.get("visible") is not False and elem.get("is_visible") is not False
    ]
    labels += [_clean_text(text) for text in frame.get("visible_text") or []]
    labels.append(_clean_text(frame.get("window_title")))
    return list(dict.fromkeys(label for label in labels if label))


def _normalize_label(label: str) -> str:
    return " ".join(label.casefold().split())


def window_group(process_name: str, window_title: str) -> str:
    """Split group key matching the notebook rule: keep app name, drop document title."""
    window = _WINDOW_TITLE_SEP.split(window_title.strip())[-1]
    return f"{_normalize_label(process_name)}|{_normalize_label(window)}"


def label_is_visible(label: str, visible: Collection[str]) -> bool:
    """Substring check in both directions: "Speichern" counts as visible next to "Speichern unter".

    ``visible`` holds normalized labels. One- and two-letter captions ("x", "B") sit
    inside almost every word, so they only count as an exact match.
    """
    needle = _normalize_label(label)
    return any(needle in other or (len(other) >= 3 and other in needle) for other in visible)


def _scale_to_image(
    corners: tuple[float, float, float, float], frame: Mapping[str, Any], width: int, height: int
) -> tuple[float, float, float, float]:
    """Map a pixel box from ``coord_frame`` (the hub's wire frame) onto the possibly smaller screenshot."""
    coord_frame = frame.get("coord_frame")
    if not coord_frame:
        return corners
    scale_x, scale_y = width / float(coord_frame[0]), height / float(coord_frame[1])
    x1, y1, x2, y2 = corners
    return x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y


def extract_candidates(
    frame: Mapping[str, Any],
    src_width: int,
    src_height: int,
) -> list[dict[str, Any]]:
    """Extract normalized, secret-redacted UIA + OCR grounding candidates from a frame."""
    coord_space = str(frame.get("coord_space", "pixel")).strip().lower()
    candidates: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for source_name, field in (("uia", "ui_elements"), ("ocr", "ocr_lines")):
        items = frame.get(field) or []
        for elem in items:
            if not isinstance(elem, Mapping):
                continue
            if elem.get("visible") is False or elem.get("is_visible") is False or elem.get("occluded") is True:
                continue
            label = _element_label(elem)
            if not label:
                continue
            role = _clean_text(elem.get("role") or elem.get("control_type") or elem.get("type") or ("ocr" if source_name == "ocr" else ""))
            raw_bbox = element_corners(elem)
            if raw_bbox is not None and coord_space != "norm1000":
                raw_bbox = _scale_to_image(raw_bbox, frame, src_width, src_height)
            bbox_norm = normalize_bbox(raw_bbox, src_width, src_height, coord_space=coord_space)
            if bbox_norm is None:
                continue
            box_px = native_box_px(raw_bbox, src_width, src_height, coord_space=coord_space)
            if box_px is None:
                continue
            center = bbox_center(bbox_norm)
            dedup_key = (label.casefold(), center["x"] // 15, center["y"] // 15)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            candidates.append(
                {
                    "label": label,
                    "role": role or ("ocr" if source_name == "ocr" else "control"),
                    "instruction": _build_instruction(label, role),
                    "bbox": bbox_norm,
                    "box_px": box_px,
                    "target": center,
                    "source": source_name,
                }
            )
    _add_short_instructions(candidates)
    return candidates


def inpaint_erased_box(
    img: Image.Image,
    box_px: tuple[int, int, int, int],
    *,
    pad: int = 3,
) -> Image.Image:
    """Erase a small UI control using pure-Pillow local median border fill."""
    out = img.copy().convert("RGB")
    w, h = out.size
    x1, y1, x2, y2 = box_px
    x1 = _clamp(x1, 0, w - 1)
    y1 = _clamp(y1, 0, h - 1)
    x2 = _clamp(x2, x1 + 1, w)
    y2 = _clamp(y2, y1 + 1, h)

    ox1 = _clamp(x1 - pad, 0, w)
    oy1 = _clamp(y1 - pad, 0, h)
    ox2 = _clamp(x2 + pad, 0, w)
    oy2 = _clamp(y2 + pad, 0, h)

    border_pixels: list[tuple[int, int, int]] = []
    px = out.load()
    for yy in range(oy1, oy2):
        for xx in range(ox1, ox2):
            if x1 <= xx < x2 and y1 <= yy < y2:
                continue
            border_pixels.append(px[xx, yy])  # type: ignore[arg-type]

    if border_pixels:
        med_r = int(statistics.median(p[0] for p in border_pixels))
        med_g = int(statistics.median(p[1] for p in border_pixels))
        med_b = int(statistics.median(p[2] for p in border_pixels))
        fill_color = (med_r, med_g, med_b)
    else:
        fill_color = (240, 240, 240)

    draw = ImageDraw.Draw(out)
    draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=fill_color)
    return out


def synthesize_modal_occlusion(
    img: Image.Image,
    box_px: tuple[int, int, int, int],
    *,
    rng: random.Random | None = None,
) -> Image.Image:
    """Draw a neutral modal dialog overlay occluding ``box_px`` for offline hard negatives."""
    rng = rng or random.Random(0)
    out = img.copy().convert("RGB")
    w, h = out.size
    x1, y1, x2, y2 = box_px
    x1 = _clamp(int(x1), 0, max(0, w - 1))
    y1 = _clamp(int(y1), 0, max(0, h - 1))
    x2 = _clamp(int(x2), x1 + 1, w)
    y2 = _clamp(int(y2), y1 + 1, h)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    modal_w = min(w, max(240, (x2 - x1) + 120))
    modal_h = min(h, max(140, (y2 - y1) + 90))
    min_mx1 = 0 if x1 < 8 else 8
    min_my1 = 0 if y1 < 8 else 8
    max_mx2 = w if x2 >= w - 8 else w - 8
    max_my2 = h if y2 >= h - 8 else h - 8
    mx1 = _clamp(cx - modal_w // 2, min_mx1, max(min_mx1, min(x1, max_mx2 - modal_w)))
    my1 = _clamp(cy - modal_h // 2, min_my1, max(min_my1, min(y1, max_my2 - modal_h)))
    mx2 = _clamp(max(mx1 + modal_w, x2 + 12), min(max_mx2, mx1 + 80), max_mx2)
    my2 = _clamp(max(my1 + modal_h, y2 + 12), min(max_my2, my1 + 60), max_my2)

    # Subtle neutral palette (light or dark) so no language/app bias is introduced
    dark_mode = rng.random() < 0.35
    bg = (36, 41, 47) if dark_mode else (248, 250, 252)
    header = (24, 28, 33) if dark_mode else (226, 232, 240)
    border = (87, 96, 106) if dark_mode else (148, 163, 184)
    btn_fill = (59, 130, 246)

    # Avoid rounded-corner cutouts leaving edge-flush target pixels exposed.
    corner_radius = 0 if (x1 - mx1 < 8 or y1 - my1 < 8 or mx2 - x2 < 8 or my2 - y2 < 8) else 8
    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle((mx1, my1, mx2, my2), radius=corner_radius, fill=bg, outline=border, width=2)
    header_h = min(30, (my2 - my1) // 4)
    if header_h > 0 and mx2 - mx1 > 2:
        draw.rectangle((mx1 + 1, my1 + 1, mx2 - 1, my1 + header_h), fill=header)
    # Neutral placeholder button inside modal
    bw, bh = 72, 26
    bx2 = mx2 - 16
    by2 = my2 - 14
    if bx2 - bw >= mx1 + 2 and by2 - bh >= my1 + header_h + 2:
        draw.rounded_rectangle((bx2 - bw, by2 - bh, bx2, by2), radius=5, fill=btn_fill)
    return out


def _save_image_rel(img: Image.Image, output_dir: Path, rel_name: str, fmt: str = "png") -> str:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if fmt.lower() in ("jpg", "jpeg") else "png"
    dest = images_dir / f"{rel_name}.{ext}"
    if ext == "jpg":
        img.save(dest, format="JPEG", quality=92)
    else:
        img.save(dest, format="PNG")
    return dest.relative_to(output_dir).as_posix()


def _load_frame_image(frame: Mapping[str, Any], base_dir: Path | None) -> Image.Image | None:
    b64 = frame.get("screenshot_b64") or frame.get("image_b64")
    if isinstance(b64, str) and b64:
        return Image.open(io.BytesIO(base64.b64decode(b64)))

    raw_path = frame.get("screenshot_path") or frame.get("screenshot") or frame.get("image")
    if not raw_path:
        return None
    p = Path(str(raw_path))
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    if not p.exists():
        return None
    return Image.open(p)


def load_offline_frames(offline_dir: Path) -> list[dict[str, Any]]:
    """Load recorded session frames from a directory of JSON/JSONL files."""
    frames: list[dict[str, Any]] = []
    if not offline_dir.exists():
        raise FileNotFoundError(f"Offline directory does not exist: {offline_dir}")

    for jsonl_path in sorted(offline_dir.rglob("*.jsonl")):
        if jsonl_path.name in ("train.jsonl", "val.jsonl", "frames.jsonl"):
            continue
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                obj.setdefault("_base_dir", str(jsonl_path.parent))
                frames.append(obj)

    for json_path in sorted(offline_dir.rglob("*.json")):
        if json_path.name in ("manifest.json",):
            continue
        raw = json_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
        for obj in items:
            if isinstance(obj, dict) and any(
                k in obj for k in ("ui_elements", "ocr_lines", "screenshot", "screenshot_path", "screenshot_b64", "image")
            ):
                obj.setdefault("_base_dir", str(json_path.parent))
                frames.append(obj)
    return frames


class _NoLocalSession:
    """Takes the place of ``Bridge.local``.

    Without a hub, ``Bridge.call`` starts a second in-process session. That one grabs
    the screen itself and has no UIA tree, so a harvest must stop instead.
    """

    async def call(self, op: str, **_args: Any) -> Any:
        raise HubOfflineError(
            f"no Freefall app is connected to a hub on port {os.getenv('FREEFALL_PORT', '8765')} ({op} refused); "
            "start Freefall first"
        )

    async def close(self) -> None:
        return None


async def _hub_call(bridge: Any, op: str, **args: Any) -> Any:
    bridge.local = _NoLocalSession()  # set every time: Bridge drops it after each hub reply
    return await bridge.call(op, **args)


def _captured_window(window_reply: Any, root_hwnd: Any) -> Mapping[str, Any]:
    """The window whose UIA tree was read, else the focused one."""
    reply = window_reply if isinstance(window_reply, Mapping) else {}
    windows = [w for w in (reply.get("data") or {}).get("windows") or [] if isinstance(w, Mapping)]
    for window in windows:
        if root_hwnd is not None and window.get("id") == root_hwnd:
            return window
    return next((w for w in windows if w.get("focused") is True), {})


def _screen_moved(diff: Mapping[str, Any]) -> bool:
    """True when more than a caret or a clock changed since the last observed image."""
    if diff.get("unchanged"):
        return False
    rect, frame_size = diff.get("crop_rect"), diff.get("frame_size")
    if not rect or not frame_size:
        return True
    return rect[2] * rect[3] > MAX_CHANGED_AREA * frame_size[0] * frame_size[1]


async def _capture_live_frame(bridge: Any) -> dict[str, Any]:
    """Read one screenshot with its UIA tree and window from the hub."""
    screen = await _hub_call(bridge, "observe", mode="image", detail="normal", include_ocr=True)
    tree = await _hub_call(bridge, "ui", subop="tree", fresh=True)
    diff = await _hub_call(bridge, "observe", mode="diff", detail="brief")
    if _screen_moved(diff):
        raise ValueError("the screen changed while its UIA tree was read, so the boxes would be off")
    if not tree.get("elements"):
        raise ValueError("the UIA tree is empty")
    window = _captured_window(await _hub_call(bridge, "window", subop="list"), tree.get("root_hwnd"))
    return {
        "process_name": window.get("exe") or "unknown.exe",
        "window_title": window.get("title") or "",
        "screenshot_b64": screen["jpeg"],
        "coord_frame": tree.get("frame") or screen["frame_size"],
        "ui_elements": tree["elements"],
        "visible_text": [line["text"] for line in screen.get("ocr") or [] if line.get("text")],
    }


async def _capture_live_frames(bridge: Any, num_frames: int, interval_s: float) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    try:
        for idx in range(num_frames):
            if idx and interval_s > 0:
                await asyncio.sleep(interval_s)
            try:
                frames.append(await _capture_live_frame(bridge))
            except HubOfflineError as exc:
                if not frames:
                    raise
                print(f"Hub went offline, keeping {len(frames)} captured frames: {exc}", file=sys.stderr)
                break
            except (ValueError, OSError) as exc:
                print(f"Frame {idx + 1}/{num_frames} skipped: {exc}", file=sys.stderr)
    finally:
        await bridge.close()
    return frames


def capture_from_bridge(
    bridge: Any = None,
    *,
    num_frames: int = 10,
    interval_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Capture frames from the running Freefall hub through its control bridge.

    Raises ``HubOfflineError`` when no hub with a connected app is running. Never
    starts Freefall or any other app.
    """
    if bridge is None:
        from freefall.mcp import Bridge

        bridge = Bridge()
        # A harvest must not take over the voice routing of the agent that started it.
        bridge._voice_host_registered = True
    return asyncio.run(_capture_live_frames(bridge, num_frames, interval_s))


def _allocate_negative_counts(total_neg: int) -> dict[str, int]:
    """Split ``total_neg`` into 50% tab_swap, 30% erased_inpaint, 20% modal_occlusion."""
    if total_neg <= 0:
        return {name: 0 for name, _ in NEGATIVE_WEIGHTS}
    counts = {name: int(total_neg * weight) for name, weight in NEGATIVE_WEIGHTS}
    remainder = total_neg - sum(counts.values())
    for name, _ in NEGATIVE_WEIGHTS:
        if remainder <= 0:
            break
        counts[name] += 1
        remainder -= 1
    return counts


def _zoom_crop_around(
    image: Image.Image,
    bbox_norm: Sequence[int],
    instruction: str = "",
) -> tuple[int, int, int, int]:
    """Corners of the Stage-2 zoom crop the runtime Grounder would cut around this control."""
    width, height = image.size
    center_x = (bbox_norm[0] + bbox_norm[2]) * width / 2000.0
    center_y = (bbox_norm[1] + bbox_norm[3]) * height / 2000.0
    left, top, crop_w, crop_h = _zoom_crop_box(width, height, center_x, center_y, instruction)
    return left, top, left + crop_w, top + crop_h


def _pick_instruction(cand: Mapping[str, Any], rng: random.Random) -> dict[str, str]:
    """Short names on half of the negatives too: a short prompt must not imply a visible target."""
    if cand["short_instruction"] and rng.random() < 0.5:
        return {"instruction": cand["short_instruction"], "prompt_style": "short"}
    return {"instruction": cand["instruction"], "prompt_style": "descriptive"}


def _same_app_absent_controls(app_frames: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(frame, control)`` pairs: the control exists in another window or state of the app, not on this frame."""
    app_controls: dict[str, dict[str, Any]] = {}
    for frame_info in app_frames:
        for cand in frame_info["candidates"]:
            app_controls.setdefault(_normalize_label(cand["label"]), cand)
    return [
        (frame_info, cand)
        for frame_info in app_frames
        if frame_info["labels_complete"]
        for label, cand in app_controls.items()
        if not label_is_visible(label, frame_info["visible_keys"])
    ]


def _split_by_window(records: Sequence[dict[str, Any]], val_ratio: float, rng: random.Random) -> tuple[list, list]:
    """Split into (train, val) by whole windows: captures of one window are near-identical."""
    sizes: dict[str, int] = defaultdict(int)
    for rec in records:
        sizes[rec["split_group"]] += 1
    wanted = len(records) * max(0.0, min(0.5, val_ratio))
    windows = sorted(sizes)
    rng.shuffle(windows)
    val_windows: set[str] = set()
    taken = 0
    for window in windows:
        if taken < wanted and taken + sizes[window] <= 1.5 * wanted:
            val_windows.add(window)
            taken += sizes[window]
    if wanted and not val_windows and len(windows) > 1:
        val_windows.add(min(windows, key=sizes.__getitem__))
    train = [rec for rec in records if rec["split_group"] not in val_windows]
    val = [rec for rec in records if rec["split_group"] in val_windows]
    return train, val


def harvest_frames(
    frames: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    eval_hashes_path: Path | None = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
    neg_ratio: float = DEFAULT_NEG_RATIO,
    max_inpaint_size: int = DEFAULT_MAX_INPAINT_SIZE,
    image_format: str = "png",
    seed: int = 42,
    preserve_native: bool = False,
) -> dict[str, Any]:
    """Process frames into train.jsonl, val.jsonl, manifest.json, and image crops.

    Native pixel size (``native_width``/``native_height``), exact native
    ``box_px`` and normalized ``norm_box`` are always recorded. With
    ``preserve_native=True`` the saved images stay at original native
    resolution instead of being normalized to 960x600.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_sha256, eval_dhashes = load_eval_hashes(eval_hashes_path)

    processed_frames: list[dict[str, Any]] = []
    dedup_eval_skipped = 0
    seen_pos_pairs: set[tuple[str, str]] = set()
    positives: list[dict[str, Any]] = []

    for frame_idx, frame in enumerate(frames):
        base_dir = Path(str(frame["_base_dir"])) if frame.get("_base_dir") else None
        raw_img = _load_frame_image(frame, base_dir)
        if raw_img is None:
            continue
        orig_w, orig_h = raw_img.size
        raw_sha256, raw_dhash = compute_image_hashes(raw_img)
        if is_eval_duplicate(raw_sha256, raw_dhash, eval_sha256, eval_dhashes):
            dedup_eval_skipped += 1
            continue
        if preserve_native:
            saved_img = raw_img.convert("RGB")
            sha256_hex, dhash_hex = raw_sha256, raw_dhash
        else:
            saved_img = resize_screenshot(raw_img)
            sha256_hex, dhash_hex = compute_image_hashes(saved_img)
            if is_eval_duplicate(sha256_hex, dhash_hex, eval_sha256, eval_dhashes):
                dedup_eval_skipped += 1
                continue

        process_name = _clean_text(frame.get("process_name") or "unknown.exe")
        window_title = _clean_text(frame.get("window_title") or "")
        candidates = extract_candidates(frame, orig_w, orig_h)
        if not candidates:
            continue

        visible_labels = collect_visible_labels(frame)
        rel_img = _save_image_rel(saved_img, output_dir, f"frame_{frame_idx:06d}", fmt=image_format)
        frame_info = {
            "frame_idx": frame_idx,
            "image": saved_img,
            "width": saved_img.width,
            "height": saved_img.height,
            "native_width": orig_w,
            "native_height": orig_h,
            "rel_img": rel_img,
            "sha256": sha256_hex,
            "dhash": dhash_hex,
            "process_name": process_name,
            "window_title": window_title,
            "split_group": window_group(process_name, window_title),
            "candidates": candidates,
            "visible_labels": visible_labels,
            "visible_keys": {_normalize_label(label) for label in visible_labels},
            "labels_complete": len(frame.get("ui_elements") or []) != UI_TREE_LIMIT,
        }
        processed_frames.append(frame_info)

        for cand_idx, cand in enumerate(candidates):
            cand_box_px = cand.get("box_px") or native_box_px(
                cand["bbox"], orig_w, orig_h, coord_space="norm1000"
            )
            for prompt_style, instruction in (
                ("descriptive", cand["instruction"]),
                ("short", cand["short_instruction"]),
            ):
                if instruction is None:
                    continue
                pair_key = (sha256_hex, instruction.casefold())
                if pair_key in seen_pos_pairs:
                    continue
                seen_pos_pairs.add(pair_key)
                suffix = "_short" if prompt_style == "short" else ""
                positives.append(
                    {
                        "id": f"pos_{frame_idx:06d}_{cand_idx:04d}{suffix}",
                        "image": rel_img,
                        "width": saved_img.width,
                        "height": saved_img.height,
                        "native_width": orig_w,
                        "native_height": orig_h,
                        "process_name": process_name,
                        "window_title": window_title,
                        "split_group": frame_info["split_group"],
                        "view": "full",
                        "instruction": instruction,
                        "prompt_style": prompt_style,
                        "role": cand["role"],
                        "label": cand["label"],
                        "name_is_unique": cand["name_is_unique"],
                        "source": cand["source"],
                        "is_negative": False,
                        "negative_type": None,
                        "target": cand["target"],
                        "bbox": cand["bbox"],
                        "norm_box": cand["bbox"],
                        "box_px": list(cand_box_px) if cand_box_px else None,
                        "image_sha256": sha256_hex,
                        "image_dhash": dhash_hex,
                    }
                )

    # Generate universal 3-stage hard negatives
    target_neg_total = int(round(len(positives) * max(0.0, neg_ratio))) if positives else 0
    neg_plan = _allocate_negative_counts(target_neg_total)
    negatives: list[dict[str, Any]] = []

    by_process: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pf in processed_frames:
        by_process[pf["process_name"].casefold()].append(pf)

    # Stage 1: 50% Same-App State/Tab-Swap, alternating between the full frame and a zoom crop of it
    tab_swap_pairs = [pair for app_frames in by_process.values() for pair in _same_app_absent_controls(app_frames)]
    rng.shuffle(tab_swap_pairs)
    for idx, (dst_f, cand) in enumerate(tab_swap_pairs[: neg_plan["tab_swap"]]):
        view, image, rel_img = "full", dst_f["image"], dst_f["rel_img"]
        sha256_hex, dhash_hex = dst_f["sha256"], dst_f["dhash"]
        anchor = rng.choice(dst_f["candidates"]) if idx % 2 else None
        picked = _pick_instruction(cand, rng)
        if anchor is not None:
            view = "native_crop"
            image = dst_f["image"].crop(_zoom_crop_around(dst_f["image"], anchor["bbox"], picked["instruction"]))
            sha256_hex, dhash_hex = compute_image_hashes(image)
            if is_eval_duplicate(sha256_hex, dhash_hex, eval_sha256, eval_dhashes):
                continue
            rel_img = _save_image_rel(image, output_dir, f"neg_tab_crop_{idx:06d}", fmt=image_format)
        negatives.append(
            {
                "id": f"neg_tab_{idx:06d}",
                "image": rel_img,
                "width": image.width,
                "height": image.height,
                "native_width": dst_f["native_width"],
                "native_height": dst_f["native_height"],
                "process_name": dst_f["process_name"],
                "window_title": dst_f["window_title"],
                "split_group": dst_f["split_group"],
                "view": view,
                **picked,
                "role": cand["role"],
                "label": cand["label"],
                "source": cand["source"],
                "is_negative": True,
                "negative_type": "tab_swap",
                "target": {"not_found": True},
                "bbox": None,
                "norm_box": None,
                "box_px": None,
                "image_sha256": sha256_hex,
                "image_dhash": dhash_hex,
            }
        )

    # Stage 2: 30% Erased-Box Inpainting (pure Pillow)
    inpaint_pool: list[tuple[dict[str, Any], dict[str, Any], tuple[int, int, int, int], list[int]]] = []
    for pf in processed_frames:
        for cand in pf["candidates"]:
            if not cand.get("name_is_unique", False):
                continue
            if preserve_native and cand.get("box_px"):
                box_px = tuple(int(v) for v in cand["box_px"])
            else:
                box_px = bbox_to_pixel_box(cand["bbox"], pf["width"], pf["height"])
            bw = box_px[2] - box_px[0]
            bh = box_px[3] - box_px[1]
            if 4 <= bw and 4 <= bh and max(bw, bh) <= max_inpaint_size:
                native_box = cand.get("box_px") or native_box_px(
                    cand["bbox"], pf["native_width"], pf["native_height"], coord_space="norm1000"
                )
                inpaint_pool.append((pf, cand, box_px, list(native_box) if native_box else None))
    rng.shuffle(inpaint_pool)
    for idx, (pf, cand, box_px, native_box) in enumerate(inpaint_pool[: neg_plan["erased_inpaint"]]):
        erased_img = inpaint_erased_box(pf["image"], box_px)
        e_sha, e_dhash = compute_image_hashes(erased_img)
        if is_eval_duplicate(e_sha, e_dhash, eval_sha256, eval_dhashes):
            continue
        rel_img = _save_image_rel(erased_img, output_dir, f"neg_inpaint_{idx:06d}", fmt=image_format)
        negatives.append(
            {
                "id": f"neg_inpaint_{idx:06d}",
                "image": rel_img,
                "width": pf["width"],
                "height": pf["height"],
                "native_width": pf["native_width"],
                "native_height": pf["native_height"],
                "process_name": pf["process_name"],
                "window_title": pf["window_title"],
                "split_group": pf["split_group"],
                "view": "full",
                **_pick_instruction(cand, rng),
                "role": cand["role"],
                "label": cand["label"],
                "source": cand["source"],
                "is_negative": True,
                "negative_type": "erased_inpaint",
                "target": {"not_found": True},
                "bbox": None,
                "norm_box": None,
                "box_px": native_box,
                "image_sha256": e_sha,
                "image_dhash": e_dhash,
            }
        )

    # Stage 3: 20% Modal/Overlay Occlusion
    modal_pool: list[tuple[dict[str, Any], dict[str, Any], tuple[int, int, int, int], list[int]]] = []
    for pf in processed_frames:
        for cand in pf["candidates"]:
            if not cand.get("name_is_unique", False):
                continue
            if preserve_native and cand.get("box_px"):
                box_px = tuple(int(v) for v in cand["box_px"])
            else:
                box_px = bbox_to_pixel_box(cand["bbox"], pf["width"], pf["height"])
            if not (0 <= box_px[0] < box_px[2] <= pf["width"] and 0 <= box_px[1] < box_px[3] <= pf["height"]):
                continue
            native_box = cand.get("box_px") or native_box_px(
                cand["bbox"], pf["native_width"], pf["native_height"], coord_space="norm1000"
            )
            modal_pool.append((pf, cand, box_px, list(native_box) if native_box else None))
    rng.shuffle(modal_pool)
    for idx, (pf, cand, box_px, native_box) in enumerate(modal_pool[: neg_plan["modal_occlusion"]]):
        occ_img = synthesize_modal_occlusion(pf["image"], box_px, rng=rng)
        m_sha, m_dhash = compute_image_hashes(occ_img)
        if is_eval_duplicate(m_sha, m_dhash, eval_sha256, eval_dhashes):
            continue
        rel_img = _save_image_rel(occ_img, output_dir, f"neg_modal_{idx:06d}", fmt=image_format)
        negatives.append(
            {
                "id": f"neg_modal_{idx:06d}",
                "image": rel_img,
                "width": pf["width"],
                "height": pf["height"],
                "native_width": pf["native_width"],
                "native_height": pf["native_height"],
                "process_name": pf["process_name"],
                "window_title": pf["window_title"],
                "split_group": pf["split_group"],
                "view": "full",
                **_pick_instruction(cand, rng),
                "role": cand["role"],
                "label": cand["label"],
                "source": cand["source"],
                "is_negative": True,
                "negative_type": "modal_occlusion",
                "target": {"not_found": True},
                "bbox": None,
                "norm_box": None,
                "box_px": native_box,
                "image_sha256": m_sha,
                "image_dhash": m_dhash,
            }
        )

    all_records = positives + negatives
    rng.shuffle(all_records)
    all_records = [redact_structure(rec) for rec in all_records]

    train_records, val_records = _split_by_window(all_records, val_ratio, rng)

    def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(output_dir / "train.jsonl", train_records)
    _write_jsonl(output_dir / "val.jsonl", val_records)
    frame_fields = ("process_name", "window_title", "labels_complete", "visible_labels")
    _write_jsonl(
        output_dir / "frames.jsonl",
        [redact_structure({"image": pf["rel_img"], **{k: pf[k] for k in frame_fields}}) for pf in processed_frames],
    )

    neg_breakdown = defaultdict(int)
    for rec in negatives:
        neg_breakdown[str(rec["negative_type"])] += 1

    manifest = {
        "resolution": "native" if preserve_native else f"{TARGET_WIDTH}x{TARGET_HEIGHT}",
        "preserve_native": bool(preserve_native),
        "native_resolutions": sorted(
            {f"{pf['native_width']}x{pf['native_height']}" for pf in processed_frames}
        ),
        "total_frames": len(processed_frames),
        "total_records": len(all_records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "positive_records": len(positives),
        "short_prompt_records": sum(rec["prompt_style"] == "short" for rec in all_records),
        "negative_records": len(negatives),
        "negative_breakdown": dict(neg_breakdown),
        "eval_duplicates_skipped": dedup_eval_skipped,
        "processes": sorted({pf["process_name"] for pf in processed_frames}),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def create_zip_archive(output_dir: Path, zip_path: Path | None = None) -> Path:
    """Package ``output_dir`` into a Colab-ready zip with relative POSIX paths."""
    dest = zip_path or output_dir.with_suffix(".zip")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(output_dir).as_posix())
    return dest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Universal Windows GUI trace & grounding harvester.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--offline-dir", type=Path, help="Recorded session directory with JSON/JSONL + images.")
    src_group.add_argument("--live", action="store_true", help="Capture from the running Freefall hub (read-only).")
    src_group.add_argument(
        "--bridge-url", type=str, help="Older spelling of --live --port; only the port of the loopback URL is used."
    )
    parser.add_argument("--port", type=int, default=None, help="Hub port for --live (default: FREEFALL_PORT or 8765).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output dataset directory.")
    parser.add_argument("--eval-hashes", type=Path, default=None, help="Optional eval holdout SHA-256/dHash file.")
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--neg-ratio", type=float, default=DEFAULT_NEG_RATIO)
    parser.add_argument("--max-inpaint-size", type=int, default=DEFAULT_MAX_INPAINT_SIZE)
    parser.add_argument("--image-format", choices=("png", "jpg"), default="png")
    parser.add_argument(
        "--preserve-native",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save native-resolution images and native pixel boxes (default: False; metadata is always preserved).",
    )
    parser.add_argument("--num-frames", type=int, default=10, help="Frames to capture in live mode.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between live captures.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zip", action="store_true", help="Create a .zip archive next to --output-dir.")
    args = parser.parse_args(argv)
    if args.bridge_url is not None:
        url = urlsplit(args.bridge_url)
        if url.hostname not in ("127.0.0.1", "localhost", "::1"):
            parser.error("--bridge-url must be a loopback URL such as http://127.0.0.1:8765")
        args.port = args.port or url.port
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.offline_dir is not None:
        frames = load_offline_frames(args.offline_dir)
    else:
        if args.port is not None:
            os.environ["FREEFALL_PORT"] = str(args.port)  # Bridge reads the hub port from here
        try:
            frames = capture_from_bridge(num_frames=args.num_frames, interval_s=args.interval)
        except HubOfflineError as exc:
            print(f"Live capture failed: {exc}", file=sys.stderr)
            return 2
        if not frames:
            print("Live capture failed: no usable frame", file=sys.stderr)
            return 2

    manifest = harvest_frames(
        frames,
        args.output_dir,
        eval_hashes_path=args.eval_hashes,
        val_ratio=args.val_ratio,
        neg_ratio=args.neg_ratio,
        max_inpaint_size=args.max_inpaint_size,
        image_format=args.image_format,
        seed=args.seed,
        preserve_native=args.preserve_native,
    )
    if args.zip:
        zip_path = create_zip_archive(args.output_dir)
        manifest["zip_path"] = str(zip_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
