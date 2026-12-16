"""Cheap per-action click trace built from a handful of perf_counter marks.

One ActionTrace lives for one Session.call("act"). Layers record stage
milliseconds through mark()/add_since()/add_ms(). Nothing here raises: a
failed mark or stage leaves the other stages usable. The snapshot is a flat
JSON-safe dict (rounded to 0.1 ms) whose stage keys plus ``other_ms`` sum to
``total_ms``.

Per-stage performance budgets (milliseconds) live in the plain module-level
dict ``STAGE_BUDGETS_MS`` below, so they can be overridden from config or the
environment later. Defaults:

  frame_age_ms       30   frame captured -> request start
  prep_ms            10   brain-side image prep / encode
  ground_ms         250   ground lane client round trip (or dexter_ms)
  dexter_ms         250   dexter lane total (or ground_ms)
  dispatch_ms        30   command dispatched -> client acknowledged
  settle_verify_ms  150   settle_ms + verify_ms (+ inline_verify_ms)

A recorded stage above its budget is listed in the snapshot's ``over_budget``
array (the key is absent when everything fits) and logged once at WARNING
with stage, value and budget. Stages missing from a trace are never checked.
"""
from __future__ import annotations

import contextvars
import json
import logging
import math
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Plain module-level table (milliseconds) so callers/config can override later.
# "settle_verify_ms" is derived: settle_ms + verify_ms (+ inline_verify_ms).
STAGE_BUDGETS_MS: dict[str, float] = {
    "frame_age_ms": 30.0,
    "prep_ms": 10.0,
    "ground_ms": 250.0,
    "dexter_ms": 250.0,
    "dispatch_ms": 30.0,
    "settle_verify_ms": 150.0,
}

_CURRENT: contextvars.ContextVar["ActionTrace | None"] = contextvars.ContextVar(
    "freefall_action_trace", default=None
)


def _budget_violations(snapshot: dict[str, Any]) -> list[tuple[str, float, float]]:
    """(stage, value_ms, budget_ms) for recorded stages over their budget."""
    violations: list[tuple[str, float, float]] = []
    try:
        for stage, raw_budget in list(STAGE_BUDGETS_MS.items()):
            try:
                budget = float(raw_budget)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(budget):
                continue
            if stage == "settle_verify_ms":
                keys = [
                    key
                    for key in ("settle_ms", "verify_ms", "inline_verify_ms")
                    if key in snapshot
                ]
                if not keys:
                    continue
                value = round(
                    sum(float(snapshot.get(key, 0.0)) for key in keys), 1
                )
            else:
                if stage not in snapshot:
                    continue
                raw_value = snapshot.get(stage)
                if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                    continue
                value = float(raw_value)
            if value > budget:
                violations.append((str(stage), value, budget))
    except Exception:
        return violations
    return violations


def perf_now() -> float:
    """Indirection so tests can drive every trace mark with a fake clock."""
    return time.perf_counter()


class ActionTrace:
    """Stage timings for one action. Every public method swallows errors."""

    def __init__(self, now: Callable[[], float] | None = None):
        self._now = now or perf_now
        self._stages: dict[str, float] = {}
        self._notes: dict[str, Any] = {}
        self._started = self.mark()

    def mark(self) -> float | None:
        try:
            value = float(self._now())
            if math.isfinite(value):
                return value
        except Exception:
            pass
        return None

    def add_ms(self, stage: str, ms: float) -> None:
        try:
            value = float(ms)
            if not math.isfinite(value) or value < 0.0:
                return
            name = str(stage)
            self._stages[name] = self._stages.get(name, 0.0) + value
        except Exception:
            pass

    def add_since(self, stage: str, mark: float | None) -> None:
        try:
            if mark is None:
                return
            end = self.mark()
            if end is not None:
                self.add_ms(stage, (end - mark) * 1000.0)
        except Exception:
            pass

    def note(self, **fields: Any) -> None:
        try:
            for key, value in fields.items():
                if value is not None:
                    self._notes[str(key)] = value
        except Exception:
            pass

    def note_value(self, key: str, default: Any = None) -> Any:
        try:
            return self._notes.get(key, default)
        except Exception:
            return default

    def elapsed_ms(self) -> float | None:
        try:
            end = self.mark()
            if end is None or self._started is None:
                return None
            return max(0.0, (end - self._started) * 1000.0)
        except Exception:
            return None

    def snapshot(self, *, total_ms: float | None = None) -> dict[str, Any]:
        try:
            stages = {
                name: round(max(0.0, value), 1)
                for name, value in self._stages.items()
                if math.isfinite(value)
            }
            for required in ("frame_age_ms", "prep_ms", "dispatch_ms", "verify_ms", "settle_ms"):
                stages.setdefault(required, 0.0)

            raw_total = total_ms
            if raw_total is None:
                raw_total = self.elapsed_ms()
            try:
                raw_total = float(raw_total)
                if not math.isfinite(raw_total) or raw_total < 0.0:
                    raw_total = sum(stages.values())
            except (TypeError, ValueError):
                raw_total = sum(stages.values())

            accounted = sum(
                value for value in self._stages.values() if math.isfinite(value) and value >= 0.0
            )
            other = round(max(0.0, raw_total - accounted), 1)

            out: dict[str, Any] = {}
            out["lane"] = str(self._notes.get("lane") or "direct")
            for key in ("frame_seq", "frame_t"):
                if key in self._notes:
                    out[key] = self._notes[key]
            ordered = (
                "frame_age_ms",
                "prep_ms",
                "ground_ms",
                "dexter_ms",
                "dispatch_ms",
                "verify_ms",
                "settle_ms",
                "inline_verify_ms",
                "observe_ms",
            )
            for name in ordered:
                if name in stages:
                    out[name] = stages[name]
            for name, value in stages.items():
                if name not in out:
                    out[name] = value
            for key, value in self._notes.items():
                if key in ("lane", "frame_seq", "frame_t") or key in out:
                    continue
                out[key] = value
            out["other_ms"] = other
            stage_sum = sum(
                value
                for key, value in out.items()
                if key.endswith("_ms") and key != "total_ms" and isinstance(value, (int, float))
            )
            out["total_ms"] = round(stage_sum, 1)
            violations = _budget_violations(out)
            if violations:
                out["over_budget"] = [stage for stage, _value, _budget in violations]
            return out
        except Exception:
            return {"lane": "unknown", "other_ms": 0.0, "total_ms": 0.0}


def current_trace() -> ActionTrace | None:
    try:
        return _CURRENT.get()
    except Exception:
        return None


def set_action_trace(trace: ActionTrace | None):
    try:
        return _CURRENT.set(trace)
    except Exception:
        return None


def reset_action_trace(token) -> None:
    try:
        if token is not None:
            _CURRENT.reset(token)
    except Exception:
        pass


def finish_trace(trace: ActionTrace, *, total_ms: float | None = None) -> dict[str, Any]:
    """Snapshot the trace, log over-budget warnings and one debug line; never raises."""
    try:
        snapshot = trace.snapshot(total_ms=total_ms)
    except Exception:
        snapshot = {"lane": "unknown", "other_ms": 0.0, "total_ms": 0.0}
    try:
        for stage, value, budget in _budget_violations(snapshot):
            logger.warning(
                "action trace over budget: %s %.1f ms > %.1f ms",
                stage,
                value,
                budget,
            )
    except Exception:
        pass
    try:
        logger.debug(
            "action trace %s",
            json.dumps(snapshot, separators=(",", ":"), default=str),
        )
    except Exception:
        pass
    return snapshot
