"""StepReflect + Deixis Colab Training Exporter.

Reads Freefall session transition records (``before_jpeg``, ``after_jpeg``,
``uia_diff``, ``action_line``, ``verdict``, ``bbox`` / ``xy`` / ``not_found``)
and exports Google-Colab-ready JSONL shards:
- ``stepreflect_train.jsonl``
- ``grounding_de_train.jsonl``

All exported records use relative POSIX image paths, include hard-negative
balancing metadata, and redact secret-like patterns.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

STEPREFLECT_FILENAME = "stepreflect_train.jsonl"
GROUNDING_FILENAME = "grounding_de_train.jsonl"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization headers
    (re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9\-._~+/]+=*"), r"\1 [REDACTED]"),
    # JWTs
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}\.eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\b"),
        "[REDACTED_JWT]",
    ),
    # Well-known provider API keys / tokens
    (re.compile(r"\bsk-(?:proj-|ant-[a-z0-9-]+-)?[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"), "[REDACTED_TOKEN]"),
    # URL userinfo credentials
    (re.compile(r"(https?://)([^/\s:@]+:[^/\s@]+)@"), r"\1[REDACTED]@"),
    # Generic key=value / key: value secrets
    (
        re.compile(
            r"(?i)\b(password|passwd|secret|api_key|apikey|access_token|auth_token|private_key)"
            r"(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|\S+)"
        ),
        r"\1\2[REDACTED]",
    ),
)


def redact_secrets(text: str) -> str:
    """Redact secret-like tokens, credentials, and key/value pairs from ``text``."""
    out = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def redact_structure(value: Any) -> Any:
    """Recursively redact secret-like strings inside JSON-like structures."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_structure(item) for item in value]
    if isinstance(value, tuple):
        return [redact_structure(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): redact_structure(v) for k, v in value.items()}
    return value


def _normalize_verdict(raw: Any) -> tuple[str, bool]:
    """Return ``(verdict_str, is_failure)``."""
    if isinstance(raw, bool):
        return ("pass" if raw else "fail"), (not raw)
    text = str(raw or "").strip().lower()
    if text in ("pass", "ok", "success", "true", "matched"):
        return text, False
    if text in ("fail", "failed", "error", "false", "mismatch", "not_found", "retry"):
        return text, True
    return (text or "unknown"), False


def _materialize_image(
    source: Any,
    output_dir: Path,
    stem: str,
    *,
    copy_images: bool,
) -> str | None:
    """Store or reference an image and return a relative POSIX path."""
    if source is None or source == "":
        return None

    images_dir = output_dir / "images"
    if isinstance(source, (bytes, bytearray)):
        images_dir.mkdir(parents=True, exist_ok=True)
        dest = images_dir / f"{stem}.jpg"
        dest.write_bytes(bytes(source))
        return dest.relative_to(output_dir).as_posix()

    src_path = Path(str(source))
    if copy_images and src_path.exists() and src_path.is_file():
        images_dir.mkdir(parents=True, exist_ok=True)
        suffix = src_path.suffix or ".jpg"
        dest = images_dir / f"{stem}{suffix}"
        if src_path.resolve() != dest.resolve():
            shutil.copy2(src_path, dest)
        return dest.relative_to(output_dir).as_posix()

    try:
        return src_path.resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(src_path, output_dir)).as_posix()


def load_transition_records(source: str | Path | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Load transition records from an iterable, JSON/JSONL file, or session dir."""
    if not isinstance(source, (str, Path)):
        return [dict(item) for item in source]

    path = Path(source)
    if path.is_dir():
        candidates = [
            path / "transitions.jsonl",
            path / "transitions.json",
        ]
        for cand in candidates:
            if cand.exists():
                path = cand
                break
        else:
            jsonl_files = sorted(
                p
                for p in path.glob("*.jsonl")
                if p.name not in (STEPREFLECT_FILENAME, GROUNDING_FILENAME)
            )
            if not jsonl_files:
                return []
            records: list[dict[str, Any]] = []
            for jf in jsonl_files:
                records.extend(load_transition_records(jf))
            return records

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if isinstance(data, list):
        return [dict(item) for item in data]
    if isinstance(data, Mapping):
        items = data.get("transitions") or data.get("records") or []
        return [dict(item) for item in items]
    return []


def _apply_balancing(
    rows: list[dict[str, Any]],
    *,
    hard_negative_ratio: float,
) -> dict[str, Any]:
    """Attach per-sample hard-negative balancing metadata in-place."""
    pos_count = sum(1 for r in rows if not r["is_hard_negative"])
    neg_count = sum(1 for r in rows if r["is_hard_negative"])
    ratio = max(0.0, float(hard_negative_ratio))

    if pos_count > 0 and neg_count > 0 and ratio > 0.0:
        neg_weight = round((pos_count * ratio) / neg_count, 4)
    else:
        neg_weight = 1.0

    for row in rows:
        is_neg = bool(row["is_hard_negative"])
        row["balancing"] = {
            "split_bucket": "hard_negative" if is_neg else "positive",
            "sample_weight": neg_weight if is_neg else 1.0,
            "pos_count": pos_count,
            "neg_count": neg_count,
            "target_neg_ratio": ratio,
        }

    return {
        "total": len(rows),
        "positive": pos_count,
        "hard_negative": neg_count,
        "negative_weight": neg_weight,
        "target_neg_ratio": ratio,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_colab_shards(
    source: str | Path | Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    hard_negative_ratio: float = 1.0,
    copy_images: bool = True,
) -> dict[str, Any]:
    """Export ``stepreflect_train.jsonl`` and ``grounding_de_train.jsonl`` shards."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_transition_records(source)

    stepreflect_rows: list[dict[str, Any]] = []
    grounding_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("step_id") or rec.get("id") or f"step_{idx:05d}")
        before_rel = _materialize_image(
            rec.get("before_jpeg"),
            out_dir,
            f"{rec_id}_before",
            copy_images=copy_images,
        )
        after_rel = _materialize_image(
            rec.get("after_jpeg"),
            out_dir,
            f"{rec_id}_after",
            copy_images=copy_images,
        )

        action_line = redact_secrets(str(rec.get("action_line") or ""))
        uia_diff = redact_structure(rec.get("uia_diff") if rec.get("uia_diff") is not None else {})
        verdict, verdict_failed = _normalize_verdict(rec.get("verdict"))

        is_hard_neg_sr = bool(rec.get("hard_negative", False) or verdict_failed)
        if before_rel is not None:
            stepreflect_rows.append(
                {
                    "id": rec_id,
                    "before_image": before_rel,
                    "after_image": after_rel,
                    "action_line": action_line,
                    "uia_diff": uia_diff,
                    "verdict": verdict,
                    "is_hard_negative": is_hard_neg_sr,
                }
            )

        bbox = rec.get("bbox")
        xy = rec.get("xy")
        not_found = bool(rec.get("not_found", False))
        has_grounding = before_rel is not None and (
            bbox is not None or xy is not None or not_found
        )
        if has_grounding:
            target = redact_secrets(str(rec.get("target") or action_line))
            is_hard_neg_gr = bool(rec.get("hard_negative", False) or not_found)
            grounding_rows.append(
                {
                    "id": rec_id,
                    "image": before_rel,
                    "action_line": action_line,
                    "target": target,
                    "bbox": list(bbox) if isinstance(bbox, (list, tuple)) else bbox,
                    "xy": list(xy) if isinstance(xy, (list, tuple)) else xy,
                    "not_found": not_found,
                    "is_hard_negative": is_hard_neg_gr,
                }
            )

    sr_balance = _apply_balancing(stepreflect_rows, hard_negative_ratio=hard_negative_ratio)
    gr_balance = _apply_balancing(grounding_rows, hard_negative_ratio=hard_negative_ratio)

    sr_path = out_dir / STEPREFLECT_FILENAME
    gr_path = out_dir / GROUNDING_FILENAME
    _write_jsonl(sr_path, stepreflect_rows)
    _write_jsonl(gr_path, grounding_rows)

    return {
        "ok": True,
        "output_dir": str(out_dir),
        "stepreflect_path": str(sr_path),
        "grounding_path": str(gr_path),
        "stepreflect_count": len(stepreflect_rows),
        "grounding_count": len(grounding_rows),
        "stepreflect_balance": sr_balance,
        "grounding_balance": gr_balance,
    }
