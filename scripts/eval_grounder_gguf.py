"""Honest, leakage-free Grounder GGUF evaluation suite.

Evaluates a live llama-server Grounder endpoint directly through the real
freefall.point.grounder.GroundPointer runtime (HTTP + logprobs + PACE
2-stage zoom-crop cascade), so the numbers reflect the actual quantized GGUF
model rather than a HuggingFace bf16 harness.

The benchmark manifest is deterministic and deduplicated by screenshot SHA-256
(max one sample per screenshot) with at least 400 positive and 150
verified-absent negative cases. Supported sources:

* synthetic: fully offline native-resolution (1366x854 / 1920x1200)
  Windows-style Paint, Office, Settings and browser scenes with exact pixel
  boxes and guaranteed-absent negative labels.
* screenspot: cached ScreenSpot-v2 (or ScreenSpot) screenshots, strictly
  deduplicated by image SHA-256, with negatives chosen from labels absent in
  every annotation of that screenshot.
* auto: cached/reachable ScreenSpot-v2 supplemented with synthetic
  small-target and German-umlaut native-resolution cases.

By default both stages see the native-resolution image. --wire-native-crop
feeds the images the way the live runtime does: Stage 1 gets the downscaled
wire frame, Stage 2 a native-resolution crop like capture.crop returns.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Ensure brain/src is importable when running as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_SRC = _REPO_ROOT / "brain" / "src"
if _BRAIN_SRC.is_dir() and str(_BRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(_BRAIN_SRC))

from freefall.point.grounder import CropBox, GroundPointer, NativeCropFn  # noqa: E402
from freefall.types import Frame  # noqa: E402

# The ticket names this class GrounderPointer; the live implementation is
# GroundPointer. Expose the alias so callers can use either spelling.
GrounderPointer = GroundPointer
logger = logging.getLogger(__name__)

_DEFAULT_DATASET_ENV = os.environ.get("FREEFALL_EVAL_DATASET_DIR", "").strip()
DEFAULT_DATASET_DIR = (
    Path(_DEFAULT_DATASET_ENV).expanduser()
    if _DEFAULT_DATASET_ENV
    else Path(tempfile.gettempdir()) / "freefall-grounder-eval-400"
)
DEFAULT_URL = "http://127.0.0.1:8771"
DEFAULT_N_POSITIVE = 400
DEFAULT_N_NEGATIVE = 150
MANIFEST_FILENAME = "manifest.jsonl"
META_FILENAME = "manifest_meta.json"
MANIFEST_VERSION = 1

FRAME_JPEG_QUALITY = 88
# Runtime values: client default --max-edge with JPEG q72 (runner.rs), and the
# quality `Session.capture_crop` requests from capture.crop.
WIRE_MAX_EDGE = 1366
WIRE_JPEG_QUALITY = 72
NATIVE_CROP_JPEG_QUALITY = 88

SYNTHETIC_RESOLUTIONS: tuple[tuple[int, int], ...] = ((1366, 854), (1920, 1200))
SCREENSPOT_DATASETS: tuple[tuple[str, str, str, str], ...] = (
    # (dataset, config, split, default_bbox_format)
    ("OS-Copilot/ScreenSpot-v2", "default", "test", "px_xywh"),
    ("rootsautomation/ScreenSpot", "default", "test", "norm_xyxy"),
)


# ---------------------------------------------------------------------------
# Pure statistical and geometric helpers
# ---------------------------------------------------------------------------


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score confidence interval for successes / total.

    With no samples the honest interval is the full (0.0, 1.0) range.
    """
    if total <= 0:
        return (0.0, 1.0)
    successes = max(0, min(int(successes), int(total)))
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> float:
    """Return the pooled two-proportion z-score for k1/n1 vs k2/n2."""
    if n1 <= 0 or n2 <= 0:
        return 0.0
    k1 = max(0, min(int(k1), int(n1)))
    k2 = max(0, min(int(k2), int(n2)))
    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    variance = pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)
    if variance <= 0.0:
        return 0.0
    return (p1 - p2) / math.sqrt(variance)


def bucket_box_size(bbox: Sequence[float]) -> str:
    """Bucket a pixel [bx, by, bw, bh] box as small / medium / large."""
    if len(bbox) != 4:
        raise ValueError(f"bbox must be [bx, by, bw, bh], got {bbox!r}")
    width = float(bbox[2])
    height = float(bbox[3])
    if width <= 0 or height <= 0:
        raise ValueError(f"bbox width and height must be positive, got {bbox!r}")
    short_side = min(width, height)
    long_side = max(width, height)
    if short_side <= 24 or long_side <= 28:
        return "small"
    if long_side <= 64:
        return "medium"
    return "large"


def point_in_bbox(x: float, y: float, bbox: Sequence[float]) -> bool:
    """Strict pixel point-in-box check for [bx, by, bw, bh].

    Pixel boxes are half-open: the top-left pixel is inside, the bottom-right
    edge bx + bw / by + bh is outside. There is no fallback radius.
    """
    if bbox is None or len(bbox) != 4:
        return False
    try:
        bx, by, bw, bh = (float(v) for v in bbox)
        px, py = float(x), float(y)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (bx, by, bw, bh, px, py)):
        return False
    if bw <= 0 or bh <= 0:
        return False
    return bx <= px < bx + bw and by <= py < by + bh


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


# ---------------------------------------------------------------------------
# Image hash deduplication and manifest I/O
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_pixel_sha256(img: Image.Image) -> str:
    """Compute SHA-256 of decoded RGB pixels (matches harvest_gui_traces)."""
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def compute_image_dhash(img: Image.Image) -> str:
    """Compute 64-bit hex dHash (9x8 grayscale horizontal gradients)."""
    rgb = img.convert("RGB")
    gray = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(
        gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata()
    )
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def deduplicate_by_image_hash(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep at most one sample per screenshot SHA-256, preserving order.

    A sample may carry image_sha256 directly, or an image / image_path path or
    raw image_bytes from which the hash is computed. This is the leakage guard
    for ScreenSpot-v2 and synthetic manifests: no screenshot can appear twice.
    """
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for sample in samples:
        digest = str(sample.get("image_sha256") or sample.get("sha256") or "").strip().lower()
        if not digest:
            raw = sample.get("image_bytes")
            if isinstance(raw, (bytes, bytearray)):
                digest = _sha256_bytes(bytes(raw))
            else:
                raw_path = sample.get("image_path") or sample.get("image")
                if isinstance(raw_path, (str, Path)):
                    path = Path(raw_path)
                    if path.is_file():
                        digest = _sha256_file(path)
        if not digest:
            raise ValueError(
                f"sample {sample.get('id', '?')!r} has no image_sha256 and no readable image"
            )
        if digest in seen:
            continue
        seen.add(digest)
        item = dict(sample)
        item["image_sha256"] = digest
        kept.append(item)
    return kept


def load_manifest(dataset_dir: str | Path) -> list[dict[str, Any]]:
    """Load manifest.jsonl from dataset_dir."""
    manifest_path = Path(dataset_dir) / MANIFEST_FILENAME
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_manifest(
    dataset_dir: Path,
    records: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> list[dict[str, Any]]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / MANIFEST_FILENAME
    rows = [dict(rec) for rec in records]
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    final_meta = dict(meta)
    final_meta["manifest_sha256"] = _sha256_file(manifest_path)
    final_meta["manifest_version"] = MANIFEST_VERSION
    (dataset_dir / META_FILENAME).write_text(
        json.dumps(final_meta, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return rows


def _manifest_meta(dataset_dir: Path) -> dict[str, Any] | None:
    meta_path = dataset_dir / META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _manifest_is_compatible(
    dataset_dir: Path,
    *,
    source: str,
    n_positive: int,
    n_negative: int,
    seed: int,
) -> bool:
    manifest_path = dataset_dir / MANIFEST_FILENAME
    meta = _manifest_meta(dataset_dir)
    if not manifest_path.is_file() or meta is None:
        return False
    if meta.get("manifest_version") != MANIFEST_VERSION:
        return False
    if meta.get("source") != source or int(meta.get("seed", -1)) != int(seed):
        return False
    counts = meta.get("counts") if isinstance(meta.get("counts"), dict) else {}
    if int(counts.get("positive", -1)) != int(n_positive):
        return False
    if int(counts.get("negative", -1)) != int(n_negative):
        return False
    try:
        records = load_manifest(dataset_dir)
    except (OSError, ValueError):
        return False
    if not records:
        return False
    for rec in records:
        image = rec.get("image")
        if not isinstance(image, str):
            return False
        if not (dataset_dir / image).is_file():
            return False
    return True


# ---------------------------------------------------------------------------
# Synthetic native-resolution benchmark generator
# ---------------------------------------------------------------------------


_FONT_CACHE: dict[int, Any] = {}


def _font(size: int = 12) -> Any:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # older Pillow without sized default font
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


_PAINT_ITEMS: dict[str, list[tuple[str, tuple[int, int, int]]]] = {
    "en": [
        ("Red color swatch", (220, 40, 40)),
        ("Blue color swatch", (40, 90, 220)),
        ("Green color swatch", (40, 170, 80)),
        ("Yellow color swatch", (230, 200, 40)),
        ("Purple color swatch", (150, 70, 200)),
        ("Orange color swatch", (235, 130, 30)),
        ("Black color swatch", (30, 30, 30)),
        ("White color swatch", (245, 245, 245)),
    ],
    "de": [
        ("Rotes Farbfeld", (220, 40, 40)),
        ("Blaues Farbfeld", (40, 90, 220)),
        ("Grünes Farbfeld", (40, 170, 80)),
        ("Gelbes Farbfeld", (230, 200, 40)),
        ("Lila Farbfeld", (150, 70, 200)),
        ("Oranges Farbfeld", (235, 130, 30)),
        ("Schwarzes Farbfeld", (30, 30, 30)),
        ("Weißes Farbfeld", (245, 245, 245)),
    ],
}

_OFFICE_LABELS: dict[str, list[str]] = {
    "en": [
        "Save As",
        "Undo",
        "Redo",
        "Format Painter",
        "Insert Table",
        "Page Layout",
        "Spell Check",
        "Zoom In",
    ],
    "de": [
        "Speichern unter",
        "Rückgängig",
        "Wiederholen",
        "Format übertragen",
        "Tabelle einfügen",
        "Seitenlayout",
        "Rechtschreibprüfung",
        "Vergrößern",
    ],
}

_SETTINGS_TOGGLE_LABELS: dict[str, list[str]] = {
    "en": [
        "Wi-Fi",
        "Bluetooth",
        "Notifications",
        "Dark mode",
        "Night light",
        "Airplane mode",
        "Reduce motion",
        "Save changes",
    ],
    "de": [
        "WLAN",
        "Bluetooth-Geräte",
        "Benachrichtigungen",
        "Dunkelmodus",
        "Nachtlicht",
        "Flugzeugmodus",
        "Bewegung reduzieren",
        "Änderungen übernehmen",
    ],
}

_SETTINGS_SLIDER_LABELS: dict[str, list[str]] = {
    "en": [
        "Brightness",
        "Volume",
        "Text size",
        "Mouse speed",
        "Display scale",
        "Audio balance",
        "Contrast",
        "Touchpad sensitivity",
    ],
    "de": [
        "Helligkeit",
        "Lautstärke",
        "Textgröße",
        "Mausgeschwindigkeit",
        "Anzeigeskalierung",
        "Klangbalance",
        "Kontrast",
        "Touchpad-Empfindlichkeit",
    ],
}

_BROWSER_LABELS: dict[str, list[str]] = {
    "en": [
        "New tab",
        "Downloads",
        "Settings",
        "Bookmarks",
        "History",
        "Extensions",
        "Open File",
        "Help",
        "Release Notes",
        "Account Overview",
    ],
    "de": [
        "Neuer Tab",
        "Downloads",
        "Einstellungen",
        "Lesezeichen",
        "Verlauf",
        "Erweiterungen",
        "Datei öffnen",
        "Hilfe",
        "Versionshinweise",
        "Kontoübersicht",
    ],
}

_CATEGORY_ORDER: tuple[str, ...] = (
    "paint_swatch",
    "office_ribbon",
    "settings_toggle",
    "settings_slider",
    "browser_tab",
)

_APP_NAMES: dict[str, str] = {
    "paint_swatch": "Paint",
    "office_ribbon": "Word",
    "settings_toggle": "Settings",
    "settings_slider": "Settings",
    "browser_tab": "Edge",
}

_WINDOW_TITLES: dict[str, tuple[str, ...]] = {
    "paint_swatch": ("Untitled", "Palette", "Sketch"),
    "office_ribbon": ("Report.docx", "Budget.xlsx", "Notes.docx"),
    "settings_toggle": ("System", "Einstellungen", "Settings"),
    "settings_slider": ("System", "Einstellungen", "Settings"),
    "browser_tab": ("New Tab", "Übersicht", "Start Page"),
}


def _norm_label(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def label_present_in_annotations(label: str, annotations: Sequence[str]) -> bool:
    """Return True if label collides with any annotation text.

    Collision checks are case-insensitive and bidirectional substring checks,
    so "Save" cannot slip past a screenshot containing "Save As".
    """
    needle = _norm_label(label)
    if not needle:
        return True
    for annotation in annotations:
        hay = _norm_label(annotation)
        if not hay:
            continue
        if needle == hay or needle in hay or hay in needle:
            return True
    return False


def _all_known_labels() -> list[str]:
    labels: list[str] = []
    for items in _PAINT_ITEMS.values():
        labels.extend(label for label, _ in items)
    for pool in (
        _OFFICE_LABELS,
        _SETTINGS_TOGGLE_LABELS,
        _SETTINGS_SLIDER_LABELS,
        _BROWSER_LABELS,
    ):
        for values in pool.values():
            labels.extend(values)
    seen: set[str] = set()
    unique: list[str] = []
    for label in labels:
        key = _norm_label(label)
        if key not in seen:
            seen.add(key)
            unique.append(label)
    return unique


def _category_items(category: str, lang: str) -> list[tuple[str, tuple[int, int, int] | None]]:
    if category == "paint_swatch":
        return [(label, color) for label, color in _PAINT_ITEMS[lang]]
    if category == "office_ribbon":
        return [(label, None) for label in _OFFICE_LABELS[lang]]
    if category == "settings_toggle":
        return [(label, None) for label in _SETTINGS_TOGGLE_LABELS[lang]]
    if category == "settings_slider":
        return [(label, None) for label in _SETTINGS_SLIDER_LABELS[lang]]
    if category == "browser_tab":
        return [(label, None) for label in _BROWSER_LABELS[lang]]
    raise ValueError(f"unknown synthetic category {category!r}")


def _instruction(label: str, app: str, lang: str) -> str:
    if lang == "de":
        return f'Klicke in {app} auf "{label}"'
    return f'Click "{label}" in {app}'


def _choose_indices(
    total: int, count: int, rng: random.Random, *, must_include: int | None = None
) -> list[int]:
    count = max(1, min(int(count), int(total)))
    indices = list(range(total))
    rng.shuffle(indices)
    chosen = indices[:count]
    if must_include is not None and must_include not in chosen:
        chosen = list(chosen)
        chosen[0] = must_include
    return sorted(set(chosen))


def _rand_start(rng: random.Random, low: int, high: int) -> int:
    if high <= low:
        return max(0, low)
    return rng.randint(low, high)


def _draw_chrome(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    app: str,
    title: str,
    lang: str,
    rng: random.Random,
) -> dict[str, Any]:
    width, height = img.size
    dark = rng.random() < 0.25
    palette = {
        "bg": (32, 36, 42) if dark else (244, 247, 251),
        "surface": (45, 50, 58) if dark else (255, 255, 255),
        "border": (78, 86, 96) if dark else (203, 213, 225),
        "text": (226, 232, 240) if dark else (15, 23, 42),
        "muted": (148, 163, 184) if dark else (71, 85, 105),
        "accent": (59, 130, 246),
    }
    draw.rectangle((0, 0, width - 1, height - 1), fill=palette["bg"])
    draw.rectangle((0, 0, width - 1, 38), fill=(15, 23, 42) if dark else (30, 41, 59))
    draw.text((16, 10), f"{app} - {title}", fill=(248, 250, 252), font=_font(14))
    draw.rectangle((0, 38, width - 1, 72), fill=palette["surface"])
    draw.line((0, 72, width, 72), fill=palette["border"], width=1)
    menu = (
        ("Datei", "Bearbeiten", "Ansicht", "Hilfe")
        if lang == "de"
        else ("File", "Edit", "View", "Help")
    )
    for index, item in enumerate(menu):
        draw.text((20 + index * 68, 48), item, fill=palette["muted"], font=_font(12))
    return palette


def _draw_paint_scene(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: Mapping[str, Any],
    items: Sequence[tuple[str, tuple[int, int, int] | None]],
    indices: Sequence[int],
    rng: random.Random,
) -> dict[int, list[int]]:
    width, height = img.size
    cols = min(3, max(1, len(indices)))
    rows = max(1, math.ceil(len(indices) / cols))
    cell_w, cell_h = 150, 46
    panel_w = cols * cell_w + 24
    panel_h = rows * cell_h + 24
    px = _rand_start(rng, 40, width - panel_w - 40)
    py = _rand_start(rng, 100, height - panel_h - 60)
    draw.rounded_rectangle(
        (px, py, px + panel_w, py + panel_h),
        radius=8,
        fill=palette["surface"],
        outline=palette["border"],
        width=1,
    )
    boxes: dict[int, list[int]] = {}
    for slot, item_index in enumerate(indices):
        col = slot % cols
        row = slot // cols
        x = px + 16 + col * cell_w
        y = py + 14 + row * cell_h
        label, color = items[item_index]
        fill = color or (120, 120, 120)
        draw.rectangle((x, y, x + 17, y + 17), fill=fill, outline=(30, 30, 30))
        draw.text((x + 26, y + 3), label, fill=palette["text"], font=_font(11))
        boxes[item_index] = [x, y, 18, 18]
    return boxes


def _draw_office_scene(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: Mapping[str, Any],
    items: Sequence[tuple[str, tuple[int, int, int] | None]],
    indices: Sequence[int],
    rng: random.Random,
) -> dict[int, list[int]]:
    width, height = img.size
    cols = min(3, max(1, len(indices)))
    rows = max(1, math.ceil(len(indices) / cols))
    button_w, button_h = 64, 34
    cell_w, cell_h = 84, 48
    panel_w = cols * cell_w + 24
    panel_h = rows * cell_h + 24
    px = _rand_start(rng, 40, width - panel_w - 40)
    py = _rand_start(rng, 96, height - panel_h - 60)
    draw.rounded_rectangle(
        (px, py, px + panel_w, py + panel_h),
        radius=8,
        fill=palette["surface"],
        outline=palette["border"],
        width=1,
    )
    boxes: dict[int, list[int]] = {}
    for slot, item_index in enumerate(indices):
        col = slot % cols
        row = slot // cols
        x = px + 12 + col * cell_w
        y = py + 12 + row * cell_h
        label = items[item_index][0]
        draw.rounded_rectangle(
            (x, y, x + button_w - 1, y + button_h - 1),
            radius=4,
            fill=palette["bg"],
            outline=palette["border"],
            width=1,
        )
        draw.text(
            (x + button_w // 2, y + button_h // 2),
            label,
            fill=palette["text"],
            font=_font(8),
            anchor="mm",
        )
        boxes[item_index] = [x, y, button_w, button_h]
    return boxes


def _draw_settings_toggle_scene(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: Mapping[str, Any],
    items: Sequence[tuple[str, tuple[int, int, int] | None]],
    indices: Sequence[int],
    rng: random.Random,
) -> dict[int, list[int]]:
    width, height = img.size
    rows = max(1, len(indices))
    row_h = 52
    panel_w = 440
    panel_h = rows * row_h + 20
    px = _rand_start(rng, 40, width - panel_w - 40)
    py = _rand_start(rng, 96, height - panel_h - 60)
    draw.rounded_rectangle(
        (px, py, px + panel_w, py + panel_h),
        radius=8,
        fill=palette["surface"],
        outline=palette["border"],
        width=1,
    )
    boxes: dict[int, list[int]] = {}
    for row, item_index in enumerate(indices):
        label = items[item_index][0]
        y = py + 14 + row * row_h
        draw.text((px + 18, y + 6), label, fill=palette["text"], font=_font(13))
        tx = px + panel_w - 70
        ty = y + 1
        draw.rounded_rectangle(
            (tx, ty, tx + 45, ty + 23),
            radius=11,
            fill=palette["accent"],
            outline=palette["border"],
            width=1,
        )
        draw.ellipse((tx + 24, ty + 3, tx + 41, ty + 20), fill=(255, 255, 255))
        boxes[item_index] = [tx, ty, 46, 24]
    return boxes


def _draw_settings_slider_scene(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: Mapping[str, Any],
    items: Sequence[tuple[str, tuple[int, int, int] | None]],
    indices: Sequence[int],
    rng: random.Random,
) -> dict[int, list[int]]:
    width, height = img.size
    rows = max(1, len(indices))
    row_h = 52
    panel_w = 480
    panel_h = rows * row_h + 20
    px = _rand_start(rng, 40, width - panel_w - 40)
    py = _rand_start(rng, 96, height - panel_h - 60)
    draw.rounded_rectangle(
        (px, py, px + panel_w, py + panel_h),
        radius=8,
        fill=palette["surface"],
        outline=palette["border"],
        width=1,
    )
    boxes: dict[int, list[int]] = {}
    for row, item_index in enumerate(indices):
        label = items[item_index][0]
        y = py + 14 + row * row_h
        draw.text((px + 18, y + 6), label, fill=palette["text"], font=_font(13))
        track_x = px + 230
        track_y = y + 6
        draw.rounded_rectangle(
            (track_x, track_y, track_x + 160, track_y + 17),
            radius=8,
            fill=palette["border"],
        )
        handle_x = track_x + rng.randint(0, 142)
        handle_y = track_y
        draw.ellipse(
            (handle_x, handle_y, handle_x + 17, handle_y + 17),
            fill=palette["accent"],
            outline=(255, 255, 255),
        )
        boxes[item_index] = [handle_x, handle_y, 18, 18]
    return boxes


def _draw_browser_scene(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    palette: Mapping[str, Any],
    items: Sequence[tuple[str, tuple[int, int, int] | None]],
    indices: Sequence[int],
    rng: random.Random,
    *,
    cards: bool,
) -> dict[int, list[int]]:
    width, height = img.size
    boxes: dict[int, list[int]] = {}
    if cards:
        cols = min(2, max(1, len(indices)))
        rows = max(1, math.ceil(len(indices) / cols))
        card_w, card_h = 220, 72
        cell_w, cell_h = 244, 92
        panel_w = cols * cell_w + 20
        panel_h = rows * cell_h + 20
        px = _rand_start(rng, 40, width - panel_w - 40)
        py = _rand_start(rng, 96, height - panel_h - 60)
        draw.rounded_rectangle(
            (px, py, px + panel_w, py + panel_h),
            radius=8,
            fill=palette["surface"],
            outline=palette["border"],
            width=1,
        )
        for slot, item_index in enumerate(indices):
            col = slot % cols
            row = slot // cols
            x = px + 12 + col * cell_w
            y = py + 12 + row * cell_h
            label = items[item_index][0]
            draw.rounded_rectangle(
                (x, y, x + card_w - 1, y + card_h - 1),
                radius=8,
                fill=palette["bg"],
                outline=palette["border"],
                width=1,
            )
            draw.text((x + 14, y + 14), label, fill=palette["text"], font=_font(14))
            boxes[item_index] = [x, y, card_w, card_h]
    else:
        cols = max(1, len(indices))
        tab_w, tab_h = 64, 30
        cell_w = 72
        panel_w = cols * cell_w + 16
        px = _rand_start(rng, 40, width - panel_w - 40)
        py = _rand_start(rng, 86, 130)
        draw.rounded_rectangle(
            (px, py, px + panel_w, py + tab_h + 20),
            radius=6,
            fill=palette["surface"],
            outline=palette["border"],
            width=1,
        )
        for slot, item_index in enumerate(indices):
            x = px + 8 + slot * cell_w
            y = py + 8
            label = items[item_index][0]
            draw.rounded_rectangle(
                (x, y, x + tab_w - 1, y + tab_h - 1),
                radius=5,
                fill=palette["bg"],
                outline=palette["border"],
                width=1,
            )
            draw.text(
                (x + tab_w // 2, y + tab_h // 2),
                label,
                fill=palette["text"],
                font=_font(8),
                anchor="mm",
            )
            boxes[item_index] = [x, y, tab_w, tab_h]
    return boxes


def _draw_scene(
    *,
    category: str,
    lang: str,
    indices: Sequence[int],
    width: int,
    height: int,
    title: str,
    rng: random.Random,
    browser_cards: bool,
) -> tuple[Image.Image, dict[int, list[int]], list[str]]:
    img = Image.new("RGB", (width, height), (244, 247, 251))
    draw = ImageDraw.Draw(img)
    app = _APP_NAMES[category]
    palette = _draw_chrome(img, draw, app=app, title=title, lang=lang, rng=rng)
    items = _category_items(category, lang)
    if category == "paint_swatch":
        boxes = _draw_paint_scene(img, draw, palette, items, indices, rng)
    elif category == "office_ribbon":
        boxes = _draw_office_scene(img, draw, palette, items, indices, rng)
    elif category == "settings_toggle":
        boxes = _draw_settings_toggle_scene(img, draw, palette, items, indices, rng)
    elif category == "settings_slider":
        boxes = _draw_settings_slider_scene(img, draw, palette, items, indices, rng)
    elif category == "browser_tab":
        boxes = _draw_browser_scene(
            img, draw, palette, items, indices, rng, cards=browser_cards
        )
    else:
        raise ValueError(f"unknown category {category!r}")
    labels = [items[i][0] for i in indices]
    return img, boxes, labels


def _save_synthetic_image(img: Image.Image, dataset_dir: Path, case_id: str) -> tuple[str, str]:
    images_dir = dataset_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    dest = images_dir / f"{case_id}.png"
    img.save(dest, format="PNG")
    return dest.relative_to(dataset_dir).as_posix(), _sha256_file(dest)


def _make_positive_record(
    *,
    case_id: str,
    category: str,
    lang: str,
    label: str,
    instruction: str,
    bbox: list[int],
    width: int,
    height: int,
    present_labels: Sequence[str],
    image_rel: str,
    image_sha256: str,
    pixel_sha256: str | None = None,
    image_dhash: str | None = None,
    source: str = "synthetic",
) -> dict[str, Any]:
    bx, by, bw, bh = bbox
    return {
        "id": case_id,
        "source": source,
        "image": image_rel,
        "image_sha256": image_sha256,
        "pixel_sha256": pixel_sha256,
        "image_dhash": image_dhash,
        "width": width,
        "height": height,
        "instruction": instruction,
        "label": label,
        "category": category,
        "lang": lang,
        "is_negative": False,
        "bbox": [bx, by, bw, bh],
        "size_bucket": bucket_box_size([bx, by, bw, bh]),
        "present_labels": sorted(set(present_labels)),
        "target": {"x": bx + bw // 2, "y": by + bh // 2},
    }


def _make_negative_record(
    *,
    case_id: str,
    category: str,
    lang: str,
    label: str,
    instruction: str,
    width: int,
    height: int,
    present_labels: Sequence[str],
    image_rel: str,
    image_sha256: str,
    pixel_sha256: str | None = None,
    image_dhash: str | None = None,
    source: str = "synthetic",
) -> dict[str, Any]:
    return {
        "id": case_id,
        "source": source,
        "image": image_rel,
        "image_sha256": image_sha256,
        "pixel_sha256": pixel_sha256,
        "image_dhash": image_dhash,
        "width": width,
        "height": height,
        "instruction": instruction,
        "label": label,
        "category": category,
        "lang": lang,
        "is_negative": True,
        "bbox": None,
        "size_bucket": None,
        "present_labels": sorted(set(present_labels)),
        "target": {"not_found": True},
    }


def _generate_synthetic_cases(
    dataset_dir: Path,
    n_positive: int,
    n_negative: int,
    *,
    seed: int = 42,
    id_prefix: str = "syn",
    existing_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set(existing_hashes or ())
    records: list[dict[str, Any]] = []
    total_cases = max(0, int(n_positive)) + max(0, int(n_negative))
    known_pool = _all_known_labels()
    n_pos = max(0, int(n_positive))

    for case_index in range(total_cases):
        is_negative = case_index >= n_pos
        local_index = case_index - n_pos if is_negative else case_index
        category = _CATEGORY_ORDER[case_index % len(_CATEGORY_ORDER)]
        lang = "de" if case_index % 2 == 1 else "en"
        width, height = SYNTHETIC_RESOLUTIONS[(case_index // 2) % len(SYNTHETIC_RESOLUTIONS)]
        app = _APP_NAMES[category]
        items = _category_items(category, lang)
        rng = random.Random(seed * 1_000_003 + case_index * 97 + 17)
        title = _WINDOW_TITLES[category][case_index % len(_WINDOW_TITLES[category])]
        browser_cards = category == "browser_tab" and case_index % 2 == 1
        case_id = f"{id_prefix}_{'neg' if is_negative else 'pos'}_{local_index:05d}"
        instruction_title = f"{title} {case_index:04d}"

        if not is_negative:
            target_index = (case_index // len(_CATEGORY_ORDER)) % len(items)
            draw_count = min(6, len(items))
            draw_indices = _choose_indices(
                len(items), draw_count, rng, must_include=target_index
            )
            img, boxes, present_labels = _draw_scene(
                category=category,
                lang=lang,
                indices=draw_indices,
                width=width,
                height=height,
                title=instruction_title,
                rng=rng,
                browser_cards=browser_cards,
            )
            bbox = boxes[target_index]
            image_rel, image_sha = _save_synthetic_image(img, dataset_dir, case_id)
            image_pixel_sha = compute_pixel_sha256(img)
            image_dhash = compute_image_dhash(img)
            if image_sha in seen_hashes:
                raise RuntimeError(f"synthetic image hash collision for {case_id}")
            seen_hashes.add(image_sha)
            label = items[target_index][0]
            records.append(
                _make_positive_record(
                    case_id=case_id,
                    category=category,
                    lang=lang,
                    label=label,
                    instruction=_instruction(label, app, lang),
                    bbox=bbox,
                    width=width,
                    height=height,
                    present_labels=present_labels,
                    image_rel=image_rel,
                    image_sha256=image_sha,
                    pixel_sha256=image_pixel_sha,
                    image_dhash=image_dhash,
                )
            )
        else:
            draw_count = min(5, len(items) - 1)
            draw_indices = _choose_indices(len(items), draw_count, rng)
            remaining = [idx for idx in range(len(items)) if idx not in draw_indices]
            img, _boxes, present_labels = _draw_scene(
                category=category,
                lang=lang,
                indices=draw_indices,
                width=width,
                height=height,
                title=instruction_title,
                rng=rng,
                browser_cards=browser_cards,
            )
            candidates = [items[idx][0] for idx in remaining]
            if local_index % 3 == 0:
                candidates = known_pool
            neg_label = None
            shuffled = list(candidates)
            rng.shuffle(shuffled)
            for candidate in shuffled:
                if not label_present_in_annotations(candidate, present_labels):
                    neg_label = candidate
                    break
            if neg_label is None:
                for candidate in known_pool:
                    if not label_present_in_annotations(candidate, present_labels):
                        neg_label = candidate
                        break
            if neg_label is None:
                raise RuntimeError("could not find a verified-absent negative label")
            image_rel, image_sha = _save_synthetic_image(img, dataset_dir, case_id)
            image_pixel_sha = compute_pixel_sha256(img)
            image_dhash = compute_image_dhash(img)
            if image_sha in seen_hashes:
                raise RuntimeError(f"synthetic image hash collision for {case_id}")
            seen_hashes.add(image_sha)
            records.append(
                _make_negative_record(
                    case_id=case_id,
                    category=category,
                    lang=lang,
                    label=neg_label,
                    instruction=_instruction(neg_label, app, lang),
                    width=width,
                    height=height,
                    present_labels=present_labels,
                    image_rel=image_rel,
                    image_sha256=image_sha,
                    pixel_sha256=image_pixel_sha,
                    image_dhash=image_dhash,
                )
            )
    return records


def generate_synthetic_benchmark(
    dataset_dir: str | Path,
    *,
    n_positive: int = DEFAULT_N_POSITIVE,
    n_negative: int = DEFAULT_N_NEGATIVE,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate a deterministic synthetic manifest and write it to disk."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    records = _generate_synthetic_cases(
        dataset_dir,
        int(n_positive),
        int(n_negative),
        seed=int(seed),
        id_prefix="syn",
    )
    records = deduplicate_by_image_hash(records)
    positives = [r for r in records if not r["is_negative"]]
    negatives = [r for r in records if r["is_negative"]]
    if len(positives) != int(n_positive) or len(negatives) != int(n_negative):
        raise RuntimeError(
            f"synthetic generator produced {len(positives)} pos / {len(negatives)} neg, "
            f"requested {n_positive} / {n_negative}"
        )
    rng = random.Random(seed)
    rng.shuffle(records)
    meta = _build_meta(
        source="synthetic",
        seed=seed,
        n_positive=n_positive,
        n_negative=n_negative,
        records=records,
        screenspot_counts={"positive": 0, "negative": 0},
    )
    return _write_manifest(dataset_dir, records, meta)


generate_synthetic_manifest = generate_synthetic_benchmark


def _build_meta(
    *,
    source: str,
    seed: int,
    n_positive: int,
    n_negative: int,
    records: Sequence[Mapping[str, Any]],
    screenspot_counts: Mapping[str, int],
) -> dict[str, Any]:
    positives = [r for r in records if not r.get("is_negative")]
    negatives = [r for r in records if r.get("is_negative")]
    return {
        "source": source,
        "seed": int(seed),
        "requested": {"positive": int(n_positive), "negative": int(n_negative)},
        "counts": {
            "positive": len(positives),
            "negative": len(negatives),
            "total": len(records),
        },
        "screenspot_counts": {
            "positive": int(screenspot_counts.get("positive", 0)),
            "negative": int(screenspot_counts.get("negative", 0)),
        },
        "resolutions": sorted({f"{r.get('width')}x{r.get('height')}" for r in records}),
        "categories": sorted({str(r.get("category")) for r in records if r.get("category")}),
        "langs": sorted({str(r.get("lang")) for r in records if r.get("lang")}),
        "image_hashes_unique": len({str(r.get("image_sha256")) for r in records}) == len(records),
    }


# ---------------------------------------------------------------------------
# ScreenSpot-v2 cached loader and verified-absent negatives
# ---------------------------------------------------------------------------


def _http_get_bytes(url: str, timeout_s: float) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "freefall-grounder-eval/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read()


def _http_get_json(url: str, timeout_s: float) -> Any:
    return json.loads(_http_get_bytes(url, timeout_s).decode("utf-8"))


def _detect_lang(text: str) -> str:
    lowered = str(text or "").casefold()
    if any(ch in lowered for ch in ("ä", "ö", "ü", "ß")):
        return "de"
    german_markers = (
        "klicke",
        "speichern",
        "einstellungen",
        "datei",
        "öffnen",
        "schließen",
        "ansicht",
        "bearbeiten",
        "suche",
        "hilfe",
    )
    if any(marker in lowered for marker in german_markers):
        return "de"
    return "en"


def _extract_image_url(cell: Any) -> str | None:
    if isinstance(cell, str):
        return cell if cell.startswith(("http://", "https://")) else None
    if isinstance(cell, Mapping):
        for key in ("src", "url", "image_url", "path"):
            value = cell.get(key)
            if isinstance(value, str) and value:
                return value
    return None


_VALID_BBOX_FORMATS = frozenset({"px_xywh", "norm_xyxy", "norm_xywh"})


def _normalize_bbox_xywh(
    raw: Any,
    width: int,
    height: int,
    *,
    bbox_format: str | None = None,
    stats: dict[str, int] | None = None,
) -> list[int] | None:
    is_xyxy_dict = False
    if isinstance(raw, Mapping):
        if all(k in raw for k in ("x", "y", "w", "h")):
            raw_vals = tuple(float(raw[k]) for k in ("x", "y", "w", "h"))
        elif all(k in raw for k in ("x", "y", "width", "height")):
            raw_vals = (
                float(raw["x"]),
                float(raw["y"]),
                float(raw["width"]),
                float(raw["height"]),
            )
        elif all(k in raw for k in ("x1", "y1", "x2", "y2")):
            raw_vals = tuple(float(raw[k]) for k in ("x1", "y1", "x2", "y2"))
            is_xyxy_dict = True
        else:
            return None
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        raw_vals = tuple(float(v) for v in raw)
    else:
        return None
    if not all(math.isfinite(v) for v in raw_vals):
        return None
    fmt = str(bbox_format).strip().lower() if bbox_format is not None else ""
    if (fmt and fmt not in _VALID_BBOX_FORMATS) or (
        all(v <= 1.0 for v in raw_vals) and fmt not in _VALID_BBOX_FORMATS
    ):
        logger.warning(
            "Skipping bbox %r with missing or unknown bbox_format=%r (image %dx%d)",
            raw,
            bbox_format,
            width,
            height,
        )
        if stats is not None:
            stats["skipped_bbox_format"] = stats.get("skipped_bbox_format", 0) + 1
        return None

    if fmt == "norm_xyxy":
        x1, y1, x2, y2 = raw_vals
        if x2 <= x1 or y2 <= y1:
            return None
        x_i = int(round(x1 * width))
        y_i = int(round(y1 * height))
        w_i = int(round(x2 * width)) - x_i
        h_i = int(round(y2 * height)) - y_i
    elif fmt == "norm_xywh":
        if is_xyxy_dict:
            x1, y1, x2, y2 = raw_vals
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
        else:
            x, y, w, h = raw_vals
        x_i = int(round(x * width))
        y_i = int(round(y * height))
        w_i = int(round(w * width))
        h_i = int(round(h * height))
    else:
        if is_xyxy_dict:
            x1, y1, x2, y2 = raw_vals
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
        else:
            x, y, w, h = raw_vals
        x_i = int(round(x))
        y_i = int(round(y))
        w_i = int(round(w))
        h_i = int(round(h))
    if w_i <= 0 or h_i <= 0:
        return None
    if x_i >= width or y_i >= height:
        return None
    x_i = max(0, min(x_i, width - 1))
    y_i = max(0, min(y_i, height - 1))
    w_i = max(1, min(w_i, width - x_i))
    h_i = max(1, min(h_i, height - y_i))
    return [x_i, y_i, w_i, h_i]


def _download_screenspot_groups(cache_dir: Path, timeout_s: float) -> list[dict[str, Any]]:
    """Best-effort download of ScreenSpot-v2 metadata and images via HF API."""
    rows_by_url: dict[str, list[dict[str, Any]]] = defaultdict(list)
    last_error: Exception | None = None
    selected_bbox_format: str | None = None
    for dataset, config, split, default_bbox_format in SCREENSPOT_DATASETS:
        offset = 0
        page_size = 100
        found_dataset = False
        while offset < 2000:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset}&config={config}&split={split}"
                f"&offset={offset}&length={page_size}"
            )
            try:
                payload = _http_get_json(url, timeout_s)
            except Exception as exc:
                last_error = exc
                break
            rows = payload.get("rows") if isinstance(payload, dict) else None
            if not isinstance(rows, list) or not rows:
                found_dataset = True
                break
            found_dataset = True
            for entry in rows:
                row = entry.get("row") if isinstance(entry, Mapping) else None
                if not isinstance(row, Mapping):
                    continue
                image_url = _extract_image_url(row.get("image"))
                if not image_url:
                    continue
                rows_by_url[image_url].append(dict(row))
            if len(rows) < page_size:
                break
            offset += page_size
        if found_dataset and rows_by_url:
            selected_bbox_format = default_bbox_format
            break
    if not rows_by_url:
        if last_error is not None:
            raise RuntimeError(
                f"ScreenSpot download failed: {type(last_error).__name__}: {last_error}"
            )
        raise RuntimeError("ScreenSpot download returned no image rows")

    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    groups_by_sha: dict[str, dict[str, Any]] = {}
    bbox_stats = {"skipped_bbox_format": 0}
    for image_url, rows in rows_by_url.items():
        try:
            raw_bytes = _http_get_bytes(image_url, timeout_s)
        except Exception:
            continue
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                width, height = rgb.size
                image_dhash = compute_image_dhash(rgb)
                pixel_sha = compute_pixel_sha256(rgb)
                out_path = images_dir / f"{_sha256_bytes(raw_bytes)[:24]}.png"
                if not out_path.exists():
                    rgb.save(out_path, format="PNG")
        except Exception:
            continue
        sha = _sha256_file(out_path)
        group = groups_by_sha.get(sha)
        if group is None:
            rel = out_path.relative_to(cache_dir.parent).as_posix()
            group = {
                "image": rel,
                "image_sha256": sha,
                "pixel_sha256": pixel_sha,
                "image_dhash": image_dhash,
                "width": width,
                "height": height,
                "annotations": [],
            }
            groups_by_sha[sha] = group
        seen_labels = {_norm_label(a["label"]) for a in group["annotations"]}
        for row in rows:
            raw_label = row.get("instruction") or row.get("text") or row.get("label")
            label = " ".join(str(raw_label or "").split())
            if not label or _norm_label(label) in seen_labels:
                continue
            bbox = _normalize_bbox_xywh(
                row.get("bbox"),
                width,
                height,
                bbox_format=row.get("bbox_format") or selected_bbox_format,
                stats=bbox_stats,
            )
            if bbox is None:
                continue
            category = str(
                row.get("data_type")
                or row.get("data_source")
                or row.get("ui_type")
                or "screenspot"
            )
            group["annotations"].append(
                {
                    "label": label,
                    "bbox": bbox,
                    "category": category,
                    "lang": _detect_lang(label),
                }
            )
            seen_labels.add(_norm_label(label))
    if bbox_stats["skipped_bbox_format"]:
        logger.warning(
            "ScreenSpot download skipped %d annotation(s) due to missing/unknown bbox_format",
            bbox_stats["skipped_bbox_format"],
        )
    groups = [g for g in groups_by_sha.values() if g["annotations"]]
    if not groups:
        raise RuntimeError("ScreenSpot download produced no valid image+bbox groups")
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "samples.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return groups


def load_screenspot_groups(
    dataset_dir: Path, *, timeout_s: float = 15.0
) -> list[dict[str, Any]]:
    """Load cached ScreenSpot groups or download them once into the cache."""
    cache_dir = Path(dataset_dir) / "screenspot_cache"
    samples_path = cache_dir / "samples.json"
    if samples_path.is_file():
        try:
            raw = json.loads(samples_path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                return [g for g in raw if isinstance(g, dict)]
        except (OSError, ValueError):
            pass
    return _download_screenspot_groups(cache_dir, timeout_s)


def build_screenspot_records(
    dataset_dir: Path,
    *,
    n_positive: int,
    n_negative: int,
    seed: int = 42,
    timeout_s: float = 15.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build ScreenSpot records with max one sample per unique screenshot."""
    dataset_dir = Path(dataset_dir)
    groups = load_screenspot_groups(dataset_dir, timeout_s=timeout_s)
    unique_groups: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for group in groups:
        image_rel = str(group.get("image") or "")
        image_path = dataset_dir / image_rel
        if not image_rel or not image_path.is_file():
            continue
        sha = str(group.get("image_sha256") or "").strip().lower()
        if not sha:
            sha = _sha256_file(image_path)
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)
        unique_groups.append({**group, "image_sha256": sha, "image": image_rel})

    records: list[dict[str, Any]] = []
    positives = 0
    used_hashes: set[str] = set()
    known_pool = _all_known_labels()
    rng = random.Random(seed)
    for group in unique_groups:
        if positives >= n_positive:
            break
        annotations = group.get("annotations") or []
        if not annotations:
            continue
        ann = annotations[0]
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        width = int(group.get("width") or 0)
        height = int(group.get("height") or 0)
        dhash = str(group.get("image_dhash") or "").strip().lower()
        pixel_sha = str(group.get("pixel_sha256") or "").strip().lower()
        if width <= 0 or height <= 0 or not dhash or not pixel_sha:
            with Image.open(dataset_dir / str(group["image"])) as img:
                if width <= 0 or height <= 0:
                    width, height = img.size
                if not dhash:
                    dhash = compute_image_dhash(img)
                if not pixel_sha:
                    pixel_sha = compute_pixel_sha256(img)
        label = str(ann.get("label") or "").strip()
        if not label:
            continue
        present = [str(a.get("label") or "") for a in annotations if a.get("label")]
        lang = str(ann.get("lang") or _detect_lang(label))
        category = str(ann.get("category") or "screenspot")
        case_id = f"ss_pos_{positives:05d}"
        records.append(
            _make_positive_record(
                case_id=case_id,
                category=category,
                lang=lang,
                label=label,
                instruction=label,
                bbox=[int(v) for v in bbox],
                width=width,
                height=height,
                present_labels=present,
                image_rel=str(group["image"]),
                image_sha256=str(group["image_sha256"]),
                pixel_sha256=pixel_sha,
                image_dhash=dhash,
                source="screenspot",
            )
        )
        used_hashes.add(str(group["image_sha256"]))
        positives += 1

    negatives = 0
    for group in unique_groups:
        if negatives >= n_negative:
            break
        sha = str(group["image_sha256"])
        if sha in used_hashes:
            continue
        annotations = group.get("annotations") or []
        present = [str(a.get("label") or "") for a in annotations if a.get("label")]
        if not present:
            continue
        candidates = list(known_pool)
        rng.shuffle(candidates)
        neg_label = None
        for candidate in candidates:
            if not label_present_in_annotations(candidate, present):
                neg_label = candidate
                break
        if neg_label is None:
            continue
        width = int(group.get("width") or 0)
        height = int(group.get("height") or 0)
        dhash = str(group.get("image_dhash") or "").strip().lower()
        pixel_sha = str(group.get("pixel_sha256") or "").strip().lower()
        if width <= 0 or height <= 0 or not dhash or not pixel_sha:
            with Image.open(dataset_dir / str(group["image"])) as img:
                if width <= 0 or height <= 0:
                    width, height = img.size
                if not dhash:
                    dhash = compute_image_dhash(img)
                if not pixel_sha:
                    pixel_sha = compute_pixel_sha256(img)
        lang = _detect_lang(neg_label)
        category = str(annotations[0].get("category") or "screenspot")
        case_id = f"ss_neg_{negatives:05d}"
        records.append(
            _make_negative_record(
                case_id=case_id,
                category=category,
                lang=lang,
                label=neg_label,
                instruction=neg_label,
                width=width,
                height=height,
                present_labels=present,
                image_rel=str(group["image"]),
                image_sha256=sha,
                pixel_sha256=pixel_sha,
                image_dhash=dhash,
                source="screenspot",
            )
        )
        used_hashes.add(sha)
        negatives += 1

    return records, {"positive": positives, "negative": negatives}


def build_manifest(
    dataset_dir: str | Path,
    *,
    source: str = "auto",
    n_positive: int = DEFAULT_N_POSITIVE,
    n_negative: int = DEFAULT_N_NEGATIVE,
    seed: int = 42,
    timeout_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Build and write the deduplicated benchmark manifest."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    source = str(source).lower()
    if source not in ("auto", "screenspot", "synthetic"):
        raise ValueError(f"unknown source {source!r}")

    screenspot_counts = {"positive": 0, "negative": 0}
    records: list[dict[str, Any]] = []

    if source in ("screenspot", "auto"):
        try:
            ss_records, screenspot_counts = build_screenspot_records(
                dataset_dir,
                n_positive=int(n_positive),
                n_negative=int(n_negative),
                seed=seed,
                timeout_s=timeout_s,
            )
        except Exception:
            if source == "screenspot":
                raise
            ss_records = []
            screenspot_counts = {"positive": 0, "negative": 0}
        if source == "screenspot":
            pos = [r for r in ss_records if not r["is_negative"]]
            neg = [r for r in ss_records if r["is_negative"]]
            if len(pos) < int(n_positive) or len(neg) < int(n_negative):
                raise RuntimeError(
                    f"ScreenSpot produced only {len(pos)} unique positives / {len(neg)} "
                    f"verified-absent negatives; requested {n_positive} / {n_negative}"
                )
            records = pos[: int(n_positive)] + neg[: int(n_negative)]
        else:
            pos = [r for r in ss_records if not r["is_negative"]][: int(n_positive)]
            neg = [r for r in ss_records if r["is_negative"]][: int(n_negative)]
            records.extend(pos)
            records.extend(neg)
            need_pos = int(n_positive) - len(pos)
            need_neg = int(n_negative) - len(neg)
            if need_pos > 0 or need_neg > 0:
                supplement = _generate_synthetic_cases(
                    dataset_dir,
                    max(0, need_pos),
                    max(0, need_neg),
                    seed=seed + 7919,
                    id_prefix="syn_supp",
                    existing_hashes={str(r["image_sha256"]) for r in records},
                )
                records.extend(supplement)
    else:
        records = _generate_synthetic_cases(
            dataset_dir,
            int(n_positive),
            int(n_negative),
            seed=seed,
            id_prefix="syn",
        )

    records = deduplicate_by_image_hash(records)
    pos = [r for r in records if not r["is_negative"]]
    neg = [r for r in records if r["is_negative"]]
    if len(pos) < int(n_positive) or len(neg) < int(n_negative):
        raise RuntimeError(
            f"manifest ended with {len(pos)} positives / {len(neg)} negatives; "
            f"requested {n_positive} / {n_negative}"
        )
    rng = random.Random(seed)
    rng.shuffle(records)
    meta = _build_meta(
        source=source,
        seed=seed,
        n_positive=n_positive,
        n_negative=n_negative,
        records=records,
        screenspot_counts=screenspot_counts,
    )
    return _write_manifest(dataset_dir, records, meta)


def ensure_manifest(
    dataset_dir: str | Path,
    *,
    source: str = "auto",
    n_positive: int = DEFAULT_N_POSITIVE,
    n_negative: int = DEFAULT_N_NEGATIVE,
    seed: int = 42,
    timeout_s: float = 15.0,
    force_rebuild: bool = False,
) -> list[dict[str, Any]]:
    """Return a cached compatible manifest or build and cache a new one."""
    dataset_dir = Path(dataset_dir)
    if not force_rebuild and _manifest_is_compatible(
        dataset_dir,
        source=str(source).lower(),
        n_positive=int(n_positive),
        n_negative=int(n_negative),
        seed=int(seed),
    ):
        return load_manifest(dataset_dir)
    return build_manifest(
        dataset_dir,
        source=source,
        n_positive=n_positive,
        n_negative=n_negative,
        seed=seed,
        timeout_s=timeout_s,
    )


# ---------------------------------------------------------------------------
# Evaluation through the live GroundPointer runtime
# ---------------------------------------------------------------------------


class RecordingGroundPointer(GroundPointer):
    """GroundPointer subclass that counts HTTP ground probes per case.

    Stage 1 uses one _post_ground call; a PACE zoom stage uses a second one,
    which gives us the zoom trigger rate without changing runtime code.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.probe_count = 0

    async def _post_ground(
        self, payload: dict, trace: Any, *, width: int = 0, height: int = 0
    ):
        self.probe_count += 1
        return await super()._post_ground(payload, trace, width=width, height=height)


@dataclass
class _SingleFrameRing:
    frame: Frame

    def newest(self) -> Frame:
        return self.frame


@dataclass(frozen=True)
class _EvalImage:
    """One screenshot as Stage 1 sees it, plus its native size."""

    width: int
    height: int
    jpeg: bytes
    native_width: int
    native_height: int

    def to_native_px(self, x: float, y: float) -> tuple[float, float]:
        """Map a clicked frame pixel to native pixels like the client (mapping.rs)."""
        return (
            (x + 0.5) * self.native_width / self.width,
            (y + 0.5) * self.native_height / self.height,
        )


# Keyed by (image path, wire mode).
ImageCache = dict[tuple[str, bool], _EvalImage]


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _load_eval_image(path: Path, *, wire: bool) -> _EvalImage:
    with Image.open(path) as img:
        frame = img.convert("RGB")
    native_width, native_height = frame.size
    if wire:
        scale = min(1.0, WIRE_MAX_EDGE / max(native_width, native_height))
        if scale < 1.0:
            wire_size = (
                max(1, round(native_width * scale)),
                max(1, round(native_height * scale)),
            )
            frame = frame.resize(wire_size, Image.Resampling.BILINEAR)
    jpeg = _encode_jpeg(frame, WIRE_JPEG_QUALITY if wire else FRAME_JPEG_QUALITY)
    return _EvalImage(frame.width, frame.height, jpeg, native_width, native_height)


def _native_crop_fn(path: Path, wire_size: tuple[int, int]) -> NativeCropFn:
    """Stand-in for capture.crop: cut a wire-frame box out of the native screenshot."""

    def to_native(edge: int, wire_len: int, native_len: int) -> int:
        # Both edges are rounded on their own, like project_wire_span in capture.rs.
        return (max(0, min(edge, wire_len)) * native_len + wire_len // 2) // wire_len

    async def crop(box: CropBox) -> bytes | None:
        x, y, w, h = box
        with Image.open(path) as img:
            native_w, native_h = img.size
            native_box = (
                to_native(x, wire_size[0], native_w),
                to_native(y, wire_size[1], native_h),
                to_native(x + w, wire_size[0], native_w),
                to_native(y + h, wire_size[1], native_h),
            )
            cropped = img.convert("RGB").crop(native_box)
        return _encode_jpeg(cropped, NATIVE_CROP_JPEG_QUALITY)

    return crop


def _record_image_path(record: Mapping[str, Any], dataset_dir: Path | None) -> Path:
    image = str(record.get("image") or "")
    if not image:
        raise ValueError(f"record {record.get('id', '?')!r} has no image")
    path = Path(image)
    if not path.is_absolute():
        path = (dataset_dir or Path.cwd()) / path
    return path.resolve()


def _cached_eval_image(path: Path, image_cache: ImageCache, *, wire: bool) -> _EvalImage:
    key = (str(path), wire)
    cached = image_cache.get(key)
    if cached is None:
        cached = _load_eval_image(path, wire=wire)
        image_cache[key] = cached
    return cached


def _result_field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _is_success(result: Any) -> bool:
    status = str(_result_field(result, "status", "") or "").lower()
    x = _result_field(result, "x")
    y = _result_field(result, "y")
    return status in ("done", "pressed", "stopped") and x is not None and y is not None


def _is_refusal(result: Any) -> bool:
    if _is_success(result):
        return False
    status = str(_result_field(result, "status", "") or "").lower()
    detail = str(_result_field(result, "detail", "") or "").strip().lower()
    reason_code = str(_result_field(result, "reason_code", "") or "").strip().lower()
    if reason_code == "not_found" or status == "impossible":
        return True
    if detail in ("not_found", "pace_refused", "missing", "impossible"):
        return True
    return detail.startswith("not_found")


def _is_parse_error(result: Any) -> bool:
    detail = str(_result_field(result, "detail", "") or "").strip().lower()
    reason_code = str(_result_field(result, "reason_code", "") or "").strip().lower()
    return (
        detail in ("parse_error", "parse")
        or detail.startswith("parse_error")
        or reason_code == "parse_error"
    )


_SERVER_ERROR_DETAILS = frozenset({"busy", "server_crashed", "timeout", "unavailable"})


def _is_server_error(result: Any) -> bool:
    """True when the model gave no answer: transport failure, HTTP error or dead server."""
    if _is_success(result):
        return False
    status = str(_result_field(result, "status", "") or "").lower()
    detail = str(_result_field(result, "detail", "") or "").strip().lower()
    return (
        status == "timeout"
        or detail in _SERVER_ERROR_DETAILS
        or detail.startswith(("error:", "http_"))
    )


def _reset_probe_count(pointer: Any) -> None:
    reset = getattr(pointer, "reset_probe_count", None)
    if callable(reset):
        try:
            reset()
            return
        except Exception:
            pass
    if hasattr(pointer, "probe_count"):
        try:
            setattr(pointer, "probe_count", 0)
        except Exception:
            pass


def _read_probe_count(pointer: Any, result: Any) -> int:
    probes: int | None = None
    if hasattr(pointer, "probe_count"):
        try:
            probes = int(getattr(pointer, "probe_count"))
        except (TypeError, ValueError):
            probes = None
    if probes is None:
        raw = _result_field(result, "cascade_probes")
        if raw is None:
            raw = _result_field(result, "probes")
        if raw is not None:
            try:
                probes = int(raw)
            except (TypeError, ValueError):
                probes = None
    if probes is None:
        stage = _result_field(result, "cascade_stage")
        probes = 2 if stage in ("stage1_zoom", "stage1_zoom_refined") else 1
    return max(1, probes)


async def _evaluate_once(
    records: Sequence[Mapping[str, Any]],
    pointer: Any,
    *,
    dataset_dir: Path | None,
    cascade: bool | None,
    image_cache: ImageCache,
    wire_native_crop: bool,
) -> dict[str, Any]:
    if cascade is not None and hasattr(pointer, "cascade_enabled"):
        try:
            setattr(pointer, "cascade_enabled", bool(cascade))
        except Exception:
            pass
    cases: list[dict[str, Any]] = []
    for record in records:
        image_path = _record_image_path(record, dataset_dir)
        image = _cached_eval_image(image_path, image_cache, wire=wire_native_crop)
        ring = _SingleFrameRing(
            Frame(t=0.0, width=image.width, height=image.height, jpeg=image.jpeg)
        )
        point_kwargs: dict[str, Any] = {}
        if wire_native_crop:
            point_kwargs["native_crop_fn"] = _native_crop_fn(
                image_path, (image.width, image.height)
            )
        dispatched: list[str] = []

        async def dispatch(line: str) -> bool:
            dispatched.append(line)
            return True

        _reset_probe_count(pointer)
        start = time.perf_counter()
        result = await pointer.point(
            str(record.get("instruction") or ""),
            frames=ring,
            dispatch=dispatch,
            **point_kwargs,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        probes = _read_probe_count(pointer, result)
        zoom_triggered = probes >= 2

        success = _is_success(result)
        refused = _is_refusal(result)
        parse_error = _is_parse_error(result)
        x = _result_field(result, "x") if success else None
        y = _result_field(result, "y") if success else None
        if success and wire_native_crop:
            x, y = image.to_native_px(x, y)  # boxes are in native pixels
        is_negative = bool(record.get("is_negative"))
        bbox = record.get("bbox")
        if is_negative:
            hit = None
            correct = bool(refused)
        else:
            hit = bool(success and bbox is not None and point_in_bbox(x, y, bbox))
            correct = hit
        size_bucket = record.get("size_bucket")
        if not is_negative and not size_bucket and isinstance(bbox, Sequence) and len(bbox) == 4:
            try:
                size_bucket = bucket_box_size(bbox)
            except ValueError:
                size_bucket = None
        bbox_out = (
            list(bbox)
            if isinstance(bbox, Sequence) and not isinstance(bbox, (str, bytes))
            else bbox
        )
        cases.append(
            {
                "id": record.get("id"),
                "is_negative": is_negative,
                "category": record.get("category"),
                "lang": record.get("lang"),
                "size_bucket": size_bucket,
                "instruction": record.get("instruction"),
                "label": record.get("label"),
                "bbox": bbox_out,
                "x": x,
                "y": y,
                "status": _result_field(result, "status"),
                "detail": _result_field(result, "detail"),
                "reason_code": _result_field(result, "reason_code"),
                "success": success,
                "refused": refused,
                "parse_error": parse_error,
                "server_error": _is_server_error(result),
                "hit": hit,
                "correct": correct,
                "latency_ms": elapsed_ms,
                "probes": probes,
                "zoom_triggered": zoom_triggered,
                "dispatched": dispatched,
            }
        )
    metrics = summarize_cases(cases)
    return {**metrics, "cases": cases}


async def evaluate_manifest(
    records: Sequence[Mapping[str, Any]],
    pointer: Any,
    *,
    dataset_dir: str | Path | None = None,
    cascade: bool | None = None,
    compare_cascade: bool = False,
    image_cache: ImageCache | None = None,
    wire_native_crop: bool = False,
) -> dict[str, Any]:
    """Evaluate records with pointer and return honest metrics.

    When compare_cascade is True both single-shot and 2-stage zoom-crop runs
    are executed on the exact same records and a zoom_delta summary is
    returned alongside single and cascade result bundles.

    wire_native_crop simulates the live runtime input: Stage 1 sees the
    downscaled wire frame, Stage 2 a crop of the native screenshot. Reported
    points are native pixels in both modes.
    """
    dataset_path = Path(dataset_dir) if dataset_dir is not None else None
    cache = image_cache if image_cache is not None else {}
    if compare_cascade:
        single = await _evaluate_once(
            records,
            pointer,
            dataset_dir=dataset_path,
            cascade=False,
            image_cache=cache,
            wire_native_crop=wire_native_crop,
        )
        cascade_result = await _evaluate_once(
            records,
            pointer,
            dataset_dir=dataset_path,
            cascade=True,
            image_cache=cache,
            wire_native_crop=wire_native_crop,
        )
        return {
            "single": single,
            "cascade": cascade_result,
            "zoom_delta": compute_zoom_delta(single["cases"], cascade_result["cases"]),
        }
    return await _evaluate_once(
        records,
        pointer,
        dataset_dir=dataset_path,
        cascade=cascade,
        image_cache=cache,
        wire_native_crop=wire_native_crop,
    )


def _positive_group_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    hits = sum(1 for row in rows if row.get("hit"))
    accuracy = hits / total if total else 0.0
    lo, hi = wilson_ci(hits, total)
    return {
        "total": total,
        "hits": hits,
        "accuracy": accuracy,
        "wilson_ci": [lo, hi],
    }


def summarize_cases(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute honest aggregate and breakdown metrics from per-case outcomes."""
    positives = [c for c in cases if not c.get("is_negative")]
    negatives = [c for c in cases if c.get("is_negative")]
    pos_hits = sum(1 for c in positives if c.get("hit"))
    pos_total = len(positives)
    neg_total = len(negatives)
    true_negatives = sum(1 for c in negatives if c.get("refused"))
    # Only a returned click point is an accept; an unanswered case is an error.
    false_accepts = sum(1 for c in negatives if c.get("success") is True)
    false_refusals = sum(1 for c in positives if c.get("refused"))
    parse_errors = sum(1 for c in cases if c.get("parse_error"))
    server_errors = sum(1 for c in cases if c.get("server_error"))
    latencies = [float(c.get("latency_ms", 0.0)) for c in cases]
    zoom_triggers = sum(1 for c in cases if c.get("zoom_triggered"))

    accuracy = pos_hits / pos_total if pos_total else 0.0
    acc_lo, acc_hi = wilson_ci(pos_hits, pos_total)
    absent_refusal_rate = true_negatives / neg_total if neg_total else 0.0
    ar_lo, ar_hi = wilson_ci(true_negatives, neg_total)
    false_refusal_rate = false_refusals / pos_total if pos_total else 0.0
    fr_lo, fr_hi = wilson_ci(false_refusals, pos_total)

    by_size_bucket: dict[str, dict[str, Any]] = {}
    for bucket in ("small", "medium", "large"):
        rows = [c for c in positives if c.get("size_bucket") == bucket]
        by_size_bucket[bucket] = _positive_group_stats(rows)
    for bucket in sorted({str(c.get("size_bucket")) for c in positives if c.get("size_bucket")}):
        if bucket not in by_size_bucket:
            by_size_bucket[bucket] = _positive_group_stats(
                [c for c in positives if c.get("size_bucket") == bucket]
            )

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({str(c.get("category")) for c in positives if c.get("category")}):
        by_category[category] = _positive_group_stats(
            [c for c in positives if str(c.get("category")) == category]
        )
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({str(c.get("lang")) for c in positives if c.get("lang")}):
        by_lang[lang] = _positive_group_stats(
            [c for c in positives if str(c.get("lang")) == lang]
        )

    total = len(cases)
    return {
        "total_cases": total,
        "positive_total": pos_total,
        "negative_total": neg_total,
        "positive_hits": pos_hits,
        "positive_misses": pos_total - pos_hits,
        "false_refusals": false_refusals,
        "refused_positives": false_refusals,
        "true_negatives": true_negatives,
        "false_accepts": false_accepts,
        "error_count": server_errors,
        "click_in_box_accuracy": accuracy,
        "accuracy": accuracy,
        "click_in_box_wilson_ci": [acc_lo, acc_hi],
        "click_in_box_ci": [acc_lo, acc_hi],
        "absent_refusal_rate": absent_refusal_rate,
        "absent_refusal_wilson_ci": [ar_lo, ar_hi],
        "false_refusal_rate": false_refusal_rate,
        "false_refusal_wilson_ci": [fr_lo, fr_hi],
        "json_parse_rate": (total - parse_errors) / total if total else 0.0,
        "parse_error_count": parse_errors,
        "latency_p50_ms": round(_percentile(latencies, 50.0), 2),
        "latency_p95_ms": round(_percentile(latencies, 95.0), 2),
        "zoom_trigger_rate": zoom_triggers / total if total else 0.0,
        "zoom_triggers": zoom_triggers,
        "by_size_bucket": by_size_bucket,
        "by_category": by_category,
        "by_lang": by_lang,
    }


def compute_zoom_delta(
    single_cases: Sequence[Mapping[str, Any]],
    cascade_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare single-shot and cascade outcomes on the same case ids."""
    single_by_id = {str(c.get("id")): c for c in single_cases}
    cascade_by_id = {str(c.get("id")): c for c in cascade_cases}
    common_ids = [cid for cid in single_by_id if cid in cascade_by_id]
    wins = 0
    losses = 0
    pos_miss_to_hit = 0
    pos_hit_to_miss = 0
    neg_miss_to_refuse = 0
    neg_refuse_to_miss = 0
    single_correct = 0
    cascade_correct = 0
    for cid in common_ids:
        single = single_by_id[cid]
        cascade = cascade_by_id[cid]
        s_ok = bool(single.get("correct"))
        c_ok = bool(cascade.get("correct"))
        single_correct += int(s_ok)
        cascade_correct += int(c_ok)
        if not s_ok and c_ok:
            wins += 1
        elif s_ok and not c_ok:
            losses += 1
        if not single.get("is_negative"):
            if not single.get("hit") and cascade.get("hit"):
                pos_miss_to_hit += 1
            if single.get("hit") and not cascade.get("hit"):
                pos_hit_to_miss += 1
        else:
            if not single.get("refused") and cascade.get("refused"):
                neg_miss_to_refuse += 1
            if single.get("refused") and not cascade.get("refused"):
                neg_refuse_to_miss += 1
    return {
        "cases_compared": len(common_ids),
        "wins": wins,
        "losses": losses,
        "win": wins,
        "loss": losses,
        "net": wins - losses,
        "positive_miss_to_hit": pos_miss_to_hit,
        "positive_hit_to_miss": pos_hit_to_miss,
        "negative_miss_to_refuse": neg_miss_to_refuse,
        "negative_refuse_to_miss": neg_refuse_to_miss,
        "single_correct": single_correct,
        "cascade_correct": cascade_correct,
    }


def compare_metric_sets(
    primary: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    """Return primary-vs-baseline deltas and a positive-accuracy z-score."""
    p_acc = float(primary.get("click_in_box_accuracy", 0.0))
    b_acc = float(baseline.get("click_in_box_accuracy", 0.0))
    z = two_proportion_z_test(
        int(primary.get("positive_hits", 0)),
        int(primary.get("positive_total", 0)),
        int(baseline.get("positive_hits", 0)),
        int(baseline.get("positive_total", 0)),
    )
    return {
        "click_in_box_accuracy_delta": p_acc - b_acc,
        "click_in_box_z": z,
        "absent_refusal_rate_delta": float(primary.get("absent_refusal_rate", 0.0))
        - float(baseline.get("absent_refusal_rate", 0.0)),
        "false_refusal_rate_delta": float(primary.get("false_refusal_rate", 0.0))
        - float(baseline.get("false_refusal_rate", 0.0)),
        "json_parse_rate_delta": float(primary.get("json_parse_rate", 0.0))
        - float(baseline.get("json_parse_rate", 0.0)),
        "latency_p50_ms_delta": float(primary.get("latency_p50_ms", 0.0))
        - float(baseline.get("latency_p50_ms", 0.0)),
    }


# ---------------------------------------------------------------------------
# CLI report formatting and runner
# ---------------------------------------------------------------------------


def _metrics_without_cases(result: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != "cases"}


def _format_metrics(metrics: Mapping[str, Any], indent: str = "  ") -> list[str]:
    lines: list[str] = []
    acc = float(metrics.get("click_in_box_accuracy", 0.0))
    ci = metrics.get("click_in_box_wilson_ci") or [0.0, 1.0]
    lines.append(
        f"{indent}Click-in-Box Accuracy: {acc:.4f} [95% CI {ci[0]:.4f}-{ci[1]:.4f}] "
        f"({metrics.get('positive_hits', 0)}/{metrics.get('positive_total', 0)})"
    )
    lines.append(
        f"{indent}Absent Refusal Rate:   {float(metrics.get('absent_refusal_rate', 0.0)):.4f} "
        f"({metrics.get('true_negatives', 0)}/{metrics.get('negative_total', 0)}, "
        f"{metrics.get('false_accepts', 0)} false accepts)"
    )
    lines.append(
        f"{indent}False Refusal Rate:    {float(metrics.get('false_refusal_rate', 0.0)):.4f} "
        f"({metrics.get('false_refusals', 0)}/{metrics.get('positive_total', 0)})"
    )
    lines.append(
        f"{indent}JSON Parse Rate:       {float(metrics.get('json_parse_rate', 0.0)):.4f} "
        f"({metrics.get('parse_error_count', 0)} parse errors)"
    )
    lines.append(
        f"{indent}Server Errors:         {metrics.get('error_count', 0)}"
        f"/{metrics.get('total_cases', 0)}"
    )
    lines.append(
        f"{indent}Latency p50 / p95:     {float(metrics.get('latency_p50_ms', 0.0)):.1f} ms / "
        f"{float(metrics.get('latency_p95_ms', 0.0)):.1f} ms"
    )
    lines.append(
        f"{indent}Zoom Trigger Rate:     {float(metrics.get('zoom_trigger_rate', 0.0)):.4f} "
        f"({metrics.get('zoom_triggers', 0)}/{metrics.get('total_cases', 0)})"
    )
    for title, key in (
        ("By size bucket", "by_size_bucket"),
        ("By category", "by_category"),
        ("By lang", "by_lang"),
    ):
        group = metrics.get(key) or {}
        if not isinstance(group, Mapping) or not group:
            continue
        lines.append(f"{indent}{title}:")
        for name in sorted(group):
            stats = group[name]
            lines.append(
                f"{indent}  {name}: {float(stats.get('accuracy', 0.0)):.4f} "
                f"({stats.get('hits', 0)}/{stats.get('total', 0)})"
            )
    return lines


def format_report(report: Mapping[str, Any]) -> str:
    """Render a clean plain-text summary table for stdout."""
    meta = report.get("meta") or {}
    lines = [
        "=== Grounder GGUF Evaluation ===",
        f"Dataset: {meta.get('dataset_dir')}",
        f"Source: {meta.get('source')} | Cases: {meta.get('total_cases')} "
        f"({meta.get('positive_cases')} positive, {meta.get('negative_cases')} negative)",
        f"Limit: {meta.get('limit')} | Seed: {meta.get('seed')}",
    ]
    if meta.get("wire_native_crop"):
        lines.append(
            f"Input: wire frame (max edge {WIRE_MAX_EDGE}, q{WIRE_JPEG_QUALITY}) + native crop"
        )
    primary = report.get("primary") or {}
    if "single" in primary and "cascade" in primary:
        lines.append("")
        lines.append(f"[Primary] {primary.get('url')} - single-shot")
        lines.extend(_format_metrics(primary["single"].get("metrics") or {}))
        lines.append("")
        lines.append(f"[Primary] {primary.get('url')} - 2-stage cascade")
        lines.extend(_format_metrics(primary["cascade"].get("metrics") or {}))
        delta = primary.get("zoom_delta") or {}
        lines.append("")
        lines.append(
            f"Zoom Delta: +{delta.get('wins', 0)} wins / -{delta.get('losses', 0)} losses "
            f"(net {delta.get('net', 0):+d}; pos miss->hit={delta.get('positive_miss_to_hit', 0)}, "
            f"pos hit->miss={delta.get('positive_hit_to_miss', 0)}, "
            f"neg miss->refuse={delta.get('negative_miss_to_refuse', 0)}, "
            f"neg refuse->miss={delta.get('negative_refuse_to_miss', 0)})"
        )
    else:
        mode = "2-stage cascade" if primary.get("cascade") else "single-shot"
        lines.append("")
        lines.append(f"[Primary] {primary.get('url')} - {mode}")
        lines.extend(_format_metrics(primary.get("metrics") or {}))
    compare = report.get("compare")
    if isinstance(compare, Mapping):
        lines.append("")
        if "single" in compare and "cascade" in compare:
            lines.append(f"[Compare] {compare.get('url')} - single-shot")
            lines.extend(_format_metrics(compare["single"].get("metrics") or {}))
            lines.append("")
            lines.append(f"[Compare] {compare.get('url')} - 2-stage cascade")
            lines.extend(_format_metrics(compare["cascade"].get("metrics") or {}))
        else:
            mode = "2-stage cascade" if compare.get("cascade") else "single-shot"
            lines.append(f"[Compare] {compare.get('url')} - {mode}")
            lines.extend(_format_metrics(compare.get("metrics") or {}))
        delta = compare.get("delta")
        if isinstance(delta, Mapping):
            lines.append("")
            lines.append(
                "Primary - Compare: "
                f"accuracy {delta.get('click_in_box_accuracy_delta', 0.0):+.4f} "
                f"(z={delta.get('click_in_box_z', 0.0):+.2f}), "
                f"absent refusal {delta.get('absent_refusal_rate_delta', 0.0):+.4f}, "
                f"false refusal {delta.get('false_refusal_rate_delta', 0.0):+.4f}, "
                f"parse {delta.get('json_parse_rate_delta', 0.0):+.4f}, "
                f"p50 {delta.get('latency_p50_ms_delta', 0.0):+.1f} ms"
            )
    return "\n".join(lines)


def _build_pointer(
    url: str,
    *,
    cascade: bool,
    timeout_s: float,
    min_confidence: float,
    key: str | None,
) -> RecordingGroundPointer:
    return RecordingGroundPointer(
        url,
        key=key,
        min_confidence=min_confidence,
        timeout_s=timeout_s,
        cache_enabled=False,
        cascade_enabled=cascade,
    )


async def _run_url(
    url: str,
    records: Sequence[Mapping[str, Any]],
    *,
    dataset_dir: Path,
    cascade: bool,
    compare_cascade: bool,
    timeout_s: float,
    min_confidence: float,
    key: str | None,
    image_cache: ImageCache,
    wire_native_crop: bool,
) -> dict[str, Any]:
    pointer = _build_pointer(
        url,
        cascade=False if compare_cascade else cascade,
        timeout_s=timeout_s,
        min_confidence=min_confidence,
        key=key,
    )
    try:
        try:
            await pointer.health()
        except Exception as exc:
            raise RuntimeError(
                f"Grounder health check failed for {url}: {type(exc).__name__}: {exc}"
            ) from exc
        if compare_cascade:
            pair = await evaluate_manifest(
                records,
                pointer,
                dataset_dir=dataset_dir,
                compare_cascade=True,
                image_cache=image_cache,
                wire_native_crop=wire_native_crop,
            )
            single = pair["single"]
            cascade_res = pair["cascade"]
            return {
                "url": url,
                "single": {
                    "url": url,
                    "cascade": False,
                    "metrics": _metrics_without_cases(single),
                    "cases": single["cases"],
                },
                "cascade": {
                    "url": url,
                    "cascade": True,
                    "metrics": _metrics_without_cases(cascade_res),
                    "cases": cascade_res["cases"],
                },
                "zoom_delta": pair["zoom_delta"],
            }
        result = await evaluate_manifest(
            records,
            pointer,
            dataset_dir=dataset_dir,
            cascade=cascade,
            image_cache=image_cache,
            wire_native_crop=wire_native_crop,
        )
        return {
            "url": url,
            "cascade": bool(cascade),
            "metrics": _metrics_without_cases(result),
            "cases": result["cases"],
        }
    finally:
        await pointer.close()


def _report_error_count(report: Mapping[str, Any]) -> int:
    """Count unanswered cases over every run in the report."""
    total = 0
    for key in ("primary", "compare"):
        result = report.get(key)
        if not result:
            continue
        runs = (result["single"], result["cascade"]) if "single" in result else (result,)
        total += sum(int(run["metrics"]["error_count"]) for run in runs)
    return total


async def _run_cli(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    records = ensure_manifest(
        dataset_dir,
        source=args.source,
        n_positive=args.n_positive,
        n_negative=args.n_negative,
        seed=args.seed,
        timeout_s=args.screenspot_timeout,
        force_rebuild=args.force_rebuild,
    )
    if args.limit and args.limit > 0:
        records = records[: int(args.limit)]
    image_cache: ImageCache = {}
    primary = await _run_url(
        args.url,
        records,
        dataset_dir=dataset_dir,
        cascade=args.cascade,
        compare_cascade=args.compare_cascade,
        timeout_s=args.timeout_s,
        min_confidence=args.min_confidence,
        key=args.key,
        image_cache=image_cache,
        wire_native_crop=args.wire_native_crop,
    )
    meta = _manifest_meta(dataset_dir)
    report: dict[str, Any] = {
        "meta": {
            "dataset_dir": str(dataset_dir),
            "source": args.source,
            "seed": args.seed,
            "limit": args.limit,
            "total_cases": len(records),
            "positive_cases": sum(1 for r in records if not r.get("is_negative")),
            "negative_cases": sum(1 for r in records if r.get("is_negative")),
            "compare_cascade": bool(args.compare_cascade),
            "wire_native_crop": bool(args.wire_native_crop),
            "url": args.url,
            "compare_url": args.compare_url,
            "manifest_sha256": meta.get("manifest_sha256") if meta else None,
        },
        "primary": primary,
    }
    if args.compare_url:
        compare = await _run_url(
            args.compare_url,
            records,
            dataset_dir=dataset_dir,
            cascade=args.cascade,
            compare_cascade=args.compare_cascade,
            timeout_s=args.timeout_s,
            min_confidence=args.min_confidence,
            key=args.key,
            image_cache=image_cache,
            wire_native_crop=args.wire_native_crop,
        )
        if args.compare_cascade:
            compare["delta"] = compare_metric_sets(
                primary["cascade"]["metrics"], compare["cascade"]["metrics"]
            )
            compare["single_delta"] = compare_metric_sets(
                primary["single"]["metrics"], compare["single"]["metrics"]
            )
        else:
            compare["delta"] = compare_metric_sets(
                primary["metrics"], compare["metrics"]
            )
        report["compare"] = compare

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
    print(format_report(report))
    error_count = _report_error_count(report)
    if error_count and not args.allow_errors:
        print(
            f"ERROR: the Grounder server gave no answer for {error_count} case(s), so these "
            "metrics are not valid. Pass --allow-errors to exit 0 anyway.",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Honest, leakage-free Grounder GGUF evaluation through the live "
            "GroundPointer runtime."
        )
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Live Grounder/llama-server base URL.")
    parser.add_argument(
        "--compare-url",
        default=None,
        help="Optional baseline Grounder URL for A/B comparison on the same manifest.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Manifest + image cache directory (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "screenspot", "synthetic"),
        default="auto",
        help="Benchmark source: cached ScreenSpot-v2, offline synthetic, or auto supplement.",
    )
    cascade_group = parser.add_mutually_exclusive_group()
    cascade_group.add_argument(
        "--cascade",
        dest="cascade",
        action="store_true",
        default=True,
        help="Enable the PACE 2-stage zoom-crop cascade (default).",
    )
    cascade_group.add_argument(
        "--no-cascade",
        dest="cascade",
        action="store_false",
        help="Disable the PACE 2-stage zoom-crop cascade (single-shot).",
    )
    parser.add_argument(
        "--compare-cascade",
        action="store_true",
        help="Run both single-shot and 2-stage cascade on the exact same manifest.",
    )
    parser.add_argument(
        "--wire-native-crop",
        action="store_true",
        help=(
            f"Simulate the live runtime: Stage 1 sees the wire frame (max edge {WIRE_MAX_EDGE}, "
            f"JPEG q{WIRE_JPEG_QUALITY}), Stage 2 a crop of the native screenshot."
        ),
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Exit 0 even if the Grounder server failed on some cases (default: exit 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N manifest cases (0 = full suite).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write machine-readable JSON report here.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic manifest seed.")
    parser.add_argument(
        "--n-positive",
        type=int,
        default=DEFAULT_N_POSITIVE,
        help=f"Requested positive cases (default: {DEFAULT_N_POSITIVE}).",
    )
    parser.add_argument(
        "--n-negative",
        type=int,
        default=DEFAULT_N_NEGATIVE,
        help=f"Requested verified-absent negative cases (default: {DEFAULT_N_NEGATIVE}).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild the cached manifest even if compatible.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=30.0,
        help="Per-request GroundPointer timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--screenspot-timeout",
        type=float,
        default=15.0,
        help="Network timeout for ScreenSpot download/cache (default: 15s).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="GroundPointer minimum confidence threshold (default: 0.0).",
    )
    parser.add_argument("--key", default=None, help="Optional bearer key (or DEXTER_SERVER_KEY).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
