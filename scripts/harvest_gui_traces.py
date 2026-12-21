"""App-agnostic, language-agnostic Windows GUI trace & grounding dataset harvester.

Captures or processes ``(screenshot, process_name, window_title, ui_elements, ocr_lines)``
either live via Freefall Bridge or offline from recorded session directories
(``--offline-dir``), producing normalized 0..1000 grounding records with:
- Full native UI language preservation (EN, DE, FR, ES, CJK, etc.)
- Native pixel dimensions and exact ``box_px`` metadata preserved alongside
  normalized ``norm_box`` (and ``--preserve-native`` saves native-resolution images)
- Universal 3-stage Hard Negative generation (50% Tab-Swap, 30% Erased-Box
  Inpainting using pure Pillow, 20% Modal/Overlay Occlusion)
- Perceptual (dHash) + SHA-256 deduplication against eval holdouts
- Secret redaction via ``freefall.server.trace_export.redact_secrets``
- Clean ``train.jsonl``, ``val.jsonl``, ``manifest.json``, and relative ``images/``
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Ensure brain/src is importable when running as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_SRC = _REPO_ROOT / "brain" / "src"
if _BRAIN_SRC.is_dir() and str(_BRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(_BRAIN_SRC))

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

    def _collect(item: Any) -> None:
        if isinstance(item, str):
            val = item.strip().lower()
            if len(val) == 64:
                sha_set.add(val)
            elif len(val) == 16:
                dhash_set.add(val)
        elif isinstance(item, Mapping):
            for k in ("sha256", "image_sha256"):
                if k in item and item[k]:
                    sha_set.add(str(item[k]).strip().lower())
            for k in ("dhash", "phash", "image_dhash"):
                if k in item and item[k]:
                    dhash_set.add(str(item[k]).strip().lower())
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            for sub in item:
                _collect(sub)

    if raw.startswith("{") or raw.startswith("["):
        try:
            _collect(json.loads(raw))
            return sha_set, dhash_set
        except json.JSONDecodeError:
            pass

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            _collect(json.loads(line))
        else:
            _collect(line)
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
            if elem.get("visible") is False or elem.get("is_visible") is False:
                continue
            raw_label = elem.get("name") or elem.get("label") or elem.get("title") or elem.get("text")
            label = _clean_text(raw_label)
            if not label:
                continue
            role = _clean_text(elem.get("role") or elem.get("control_type") or elem.get("type") or ("ocr" if source_name == "ocr" else ""))
            raw_bbox = elem.get("bbox") or elem.get("rect") or elem.get("bounds")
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
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    modal_w = max(240, (x2 - x1) + 120)
    modal_h = max(140, (y2 - y1) + 90)
    mx1 = _clamp(cx - modal_w // 2, 8, max(8, w - modal_w - 8))
    my1 = _clamp(cy - modal_h // 2, 8, max(8, h - modal_h - 8))
    mx2 = _clamp(max(mx1 + modal_w, x2 + 12), mx1 + 80, w - 8)
    my2 = _clamp(max(my1 + modal_h, y2 + 12), my1 + 60, h - 8)

    # Subtle neutral palette (light or dark) so no language/app bias is introduced
    dark_mode = rng.random() < 0.35
    bg = (36, 41, 47) if dark_mode else (248, 250, 252)
    header = (24, 28, 33) if dark_mode else (226, 232, 240)
    border = (87, 96, 106) if dark_mode else (148, 163, 184)
    btn_fill = (59, 130, 246)

    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle((mx1, my1, mx2, my2), radius=8, fill=bg, outline=border, width=2)
    header_h = min(30, (my2 - my1) // 4)
    draw.rectangle((mx1 + 1, my1 + 1, mx2 - 1, my1 + header_h), fill=header)
    # Neutral placeholder button inside modal
    bw, bh = 72, 26
    bx2 = mx2 - 16
    by2 = my2 - 14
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
        if jsonl_path.name in ("train.jsonl", "val.jsonl"):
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


def capture_from_bridge(
    bridge_url: str,
    *,
    num_frames: int = 10,
    interval_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Poll Freefall Bridge ``/snapshot`` endpoint for live GUI frames."""
    endpoint = bridge_url.rstrip("/") + "/snapshot"
    frames: list[dict[str, Any]] = []
    for idx in range(num_frames):
        req = urllib.request.Request(endpoint, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict):
                frames.append(payload)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to capture from Freefall Bridge at {endpoint}: {exc}") from exc
        if idx + 1 < num_frames and interval_s > 0:
            time.sleep(interval_s)
    return frames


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
        saved_img = raw_img.convert("RGB") if preserve_native else resize_screenshot(raw_img)
        sha256_hex, dhash_hex = compute_image_hashes(saved_img)

        if is_eval_duplicate(sha256_hex, dhash_hex, eval_sha256, eval_dhashes):
            dedup_eval_skipped += 1
            continue

        process_name = _clean_text(frame.get("process_name") or "unknown.exe")
        window_title = _clean_text(frame.get("window_title") or "")
        candidates = extract_candidates(frame, orig_w, orig_h)
        if not candidates:
            continue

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
            "candidates": candidates,
            "label_set": {c["label"].casefold() for c in candidates},
        }
        processed_frames.append(frame_info)

        for cand_idx, cand in enumerate(candidates):
            pair_key = (sha256_hex, cand["instruction"].casefold())
            if pair_key in seen_pos_pairs:
                continue
            seen_pos_pairs.add(pair_key)
            cand_box_px = cand.get("box_px") or native_box_px(
                cand["bbox"], orig_w, orig_h, coord_space="norm1000"
            )
            positives.append(
                {
                    "id": f"pos_{frame_idx:06d}_{cand_idx:04d}",
                    "image": rel_img,
                    "width": saved_img.width,
                    "height": saved_img.height,
                    "native_width": orig_w,
                    "native_height": orig_h,
                    "process_name": process_name,
                    "window_title": window_title,
                    "instruction": cand["instruction"],
                    "role": cand["role"],
                    "label": cand["label"],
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

    # Stage 1: 50% Same-App State/Tab-Swap
    tab_swap_pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for proc_frames in by_process.values():
        if len(proc_frames) < 2:
            continue
        for src_f in proc_frames:
            for dst_f in proc_frames:
                if src_f["frame_idx"] == dst_f["frame_idx"]:
                    continue
                for cand in src_f["candidates"]:
                    if cand["label"].casefold() not in dst_f["label_set"]:
                        tab_swap_pairs.append((src_f, dst_f, cand))
    rng.shuffle(tab_swap_pairs)
    for idx, (src_f, dst_f, cand) in enumerate(tab_swap_pairs[: neg_plan["tab_swap"]]):
        negatives.append(
            {
                "id": f"neg_tab_{idx:06d}",
                "image": dst_f["rel_img"],
                "width": dst_f["width"],
                "height": dst_f["height"],
                "native_width": dst_f["native_width"],
                "native_height": dst_f["native_height"],
                "process_name": dst_f["process_name"],
                "window_title": dst_f["window_title"],
                "instruction": cand["instruction"],
                "role": cand["role"],
                "label": cand["label"],
                "source": cand["source"],
                "is_negative": True,
                "negative_type": "tab_swap",
                "target": {"not_found": True},
                "bbox": None,
                "norm_box": None,
                "box_px": None,
                "image_sha256": dst_f["sha256"],
                "image_dhash": dst_f["dhash"],
            }
        )

    # Stage 2: 30% Erased-Box Inpainting (pure Pillow)
    inpaint_pool: list[tuple[dict[str, Any], dict[str, Any], tuple[int, int, int, int], list[int]]] = []
    for pf in processed_frames:
        for cand in pf["candidates"]:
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
                "instruction": cand["instruction"],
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
            if preserve_native and cand.get("box_px"):
                box_px = tuple(int(v) for v in cand["box_px"])
            else:
                box_px = bbox_to_pixel_box(cand["bbox"], pf["width"], pf["height"])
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
                "instruction": cand["instruction"],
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

    val_count = int(round(len(all_records) * max(0.0, min(0.5, val_ratio))))
    if val_ratio > 0 and len(all_records) >= 2 and val_count == 0:
        val_count = 1
    val_records = all_records[:val_count]
    train_records = all_records[val_count:]

    def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(output_dir / "train.jsonl", train_records)
    _write_jsonl(output_dir / "val.jsonl", val_records)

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
    src_group.add_argument("--bridge-url", type=str, help="Live Freefall Bridge URL (e.g. http://127.0.0.1:8765).")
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
    parser.add_argument("--num-frames", type=int, default=10, help="Frames to capture in live --bridge-url mode.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between live bridge captures.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zip", action="store_true", help="Create a .zip archive next to --output-dir.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.offline_dir is not None:
        frames = load_offline_frames(args.offline_dir)
    else:
        frames = capture_from_bridge(args.bridge_url, num_frames=args.num_frames, interval_s=args.interval)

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
