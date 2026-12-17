"""PACE: Place-Aware Coordinate Entropy gate for grounding outputs.

Implements Place-Aware Coordinate Entropy (EMNLP 2026, arXiv:2609.24277) over
OpenAI-compatible ``choices[0].logprobs.content`` returned by ``llama-server``.

Each digit token inside the predicted ``x`` and ``y`` coordinates has its
Shannon entropy ``H_k = -sum(p * log(p))`` weighted by its decimal place value
``v_k = 10^(L - 1 - k)`` normalized by the coordinate's maximum place weight
``10^(L - 1)`` (and averaged over the normalized weights so 2-digit and 3-digit
coordinates remain directly comparable).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

PACE_ENABLE_VARIABLE = "FREEFALL_PACE_ENABLE"
PACE_TAU_SAFE_VARIABLE = "FREEFALL_PACE_TAU_SAFE"
PACE_TAU_REFUSE_VARIABLE = "FREEFALL_PACE_TAU_REFUSE"

DEFAULT_TAU_SAFE = 0.35
DEFAULT_TAU_REFUSE = 1.15

PaceDecision = Literal["safe", "zoom", "refuse"]

PACE_DECISION_CODES: dict[PaceDecision, float] = {
    "safe": 0.0,
    "zoom": 1.0,
    "refuse": 2.0,
}

_X_FIELD_RE = re.compile(r"""["']x["']\s*:\s*(\d+)(?:\.\d+)?""")
_Y_FIELD_RE = re.compile(r"""["']y["']\s*:\s*(\d+)(?:\.\d+)?""")
_PAIR_RE = re.compile(r"[\[(]\s*(\d+)(?:\.\d+)?\s*,\s*(\d+)(?:\.\d+)?\s*[\])]")


@dataclass(frozen=True)
class PaceAssessment:
    """Calibrated PACE entropy, confidence, and routing decision."""

    entropy: float
    confidence: float
    decision: PaceDecision
    x_entropy: float | None = None
    y_entropy: float | None = None


def pace_enabled() -> bool:
    """True unless ``FREEFALL_PACE_ENABLE`` explicitly disables PACE gating."""
    raw = os.environ.get(PACE_ENABLE_VARIABLE)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_float(variable: str, default: float) -> float:
    raw = os.environ.get(variable)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= 0.0 else default


def resolve_pace_thresholds(
    tau_safe: float | None = None,
    tau_refuse: float | None = None,
) -> tuple[float, float]:
    """Return ``(tau_safe, tau_refuse)`` applying env overrides when unset."""
    safe = (
        _env_float(PACE_TAU_SAFE_VARIABLE, DEFAULT_TAU_SAFE)
        if tau_safe is None
        else float(tau_safe)
    )
    refuse = (
        _env_float(PACE_TAU_REFUSE_VARIABLE, DEFAULT_TAU_REFUSE)
        if tau_refuse is None
        else float(tau_refuse)
    )
    if refuse < safe:
        refuse = safe
    return safe, refuse


def token_shannon_entropy(entry: dict[str, Any]) -> float | None:
    """Compute Shannon entropy ``H = -sum(p * log(p))`` for one token entry."""
    top = entry.get("top_logprobs")
    logprobs: list[float] = []
    if isinstance(top, list):
        for candidate in top:
            if not isinstance(candidate, dict):
                continue
            lp = candidate.get("logprob")
            if isinstance(lp, (int, float)) and not isinstance(lp, bool):
                val = float(lp)
                if math.isfinite(val):
                    logprobs.append(val)
    if logprobs:
        probs = [math.exp(lp) for lp in logprobs]
        total = sum(probs)
        if total <= 0.0:
            return 0.0
        entropy = 0.0
        for p in probs:
            norm_p = p / total
            if norm_p > 0.0:
                entropy -= norm_p * math.log(norm_p)
        return max(0.0, entropy)

    lp = entry.get("logprob")
    if isinstance(lp, (int, float)) and not isinstance(lp, bool):
        val = float(lp)
        if math.isfinite(val):
            p = min(1.0, max(1e-12, math.exp(val)))
            if p >= 1.0 - 1e-12:
                return 0.0
            return max(0.0, -p * math.log(p) - (1.0 - p) * math.log(1.0 - p))
    return None


def extract_logprobs_content(reply: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract ``choices[0].logprobs.content`` from an OpenAI-style reply."""
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    logprobs = first.get("logprobs")
    if not isinstance(logprobs, dict):
        return None
    content = logprobs.get("content")
    if not isinstance(content, list) or not content:
        return None
    return [item for item in content if isinstance(item, dict)]


def _find_coordinate_digit_spans(
    text: str,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Locate character spans ``(start, end)`` for X and Y integer digits."""
    x_match = _X_FIELD_RE.search(text)
    y_match = _Y_FIELD_RE.search(text)
    if x_match is not None and y_match is not None:
        return x_match.span(1), y_match.span(1)
    pair_match = _PAIR_RE.search(text)
    if pair_match is not None:
        return pair_match.span(1), pair_match.span(2)
    return None


def _weighted_coordinate_entropy(
    span: tuple[int, int],
    char_entropies: list[float | None],
) -> float | None:
    """Compute place-weighted entropy for a single coordinate digit span."""
    start, end = span
    length = end - start
    if length <= 0 or end > len(char_entropies):
        return None
    max_weight = 10.0 ** (length - 1)
    weighted_sum = 0.0
    weight_sum = 0.0
    for k in range(length):
        h_k = char_entropies[start + k]
        if h_k is None:
            continue
        place_weight = (10.0 ** (length - 1 - k)) / max_weight
        weighted_sum += place_weight * h_k
        weight_sum += place_weight
    if weight_sum <= 0.0:
        return None
    return weighted_sum / weight_sum


def assess_pace_from_logprobs(
    content: list[dict[str, Any]],
    *,
    tau_safe: float | None = None,
    tau_refuse: float | None = None,
) -> PaceAssessment | None:
    """Compute :class:`PaceAssessment` from ``choices[0].logprobs.content``."""
    if not content:
        return None

    chunks: list[str] = []
    char_entropies: list[float | None] = []
    for entry in content:
        token = entry.get("token")
        if not isinstance(token, str) or not token:
            continue
        entropy = token_shannon_entropy(entry)
        chunks.append(token)
        char_entropies.extend([entropy] * len(token))

    if not chunks:
        return None

    text = "".join(chunks)
    spans = _find_coordinate_digit_spans(text)
    if spans is None:
        return None

    x_span, y_span = spans
    x_entropy = _weighted_coordinate_entropy(x_span, char_entropies)
    y_entropy = _weighted_coordinate_entropy(y_span, char_entropies)
    if x_entropy is None or y_entropy is None:
        return None

    combined = 0.5 * (x_entropy + y_entropy)
    confidence = round(max(0.0, min(1.0, math.exp(-combined))), 6)
    safe_th, refuse_th = resolve_pace_thresholds(tau_safe, tau_refuse)

    if combined <= safe_th:
        decision: PaceDecision = "safe"
    elif combined <= refuse_th:
        decision = "zoom"
    else:
        decision = "refuse"

    return PaceAssessment(
        entropy=round(combined, 6),
        confidence=confidence,
        decision=decision,
        x_entropy=round(x_entropy, 6),
        y_entropy=round(y_entropy, 6),
    )


def assess_pace(
    reply: dict[str, Any],
    *,
    tau_safe: float | None = None,
    tau_refuse: float | None = None,
) -> PaceAssessment | None:
    """Assess PACE from an OpenAI-compatible chat completion reply."""
    content = extract_logprobs_content(reply)
    if content is None:
        return None
    return assess_pace_from_logprobs(
        content, tau_safe=tau_safe, tau_refuse=tau_refuse
    )
