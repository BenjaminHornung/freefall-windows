"""Cheap per-action click trace built from a handful of perf_counter marks.

One ActionTrace lives for one Session.call("act"). Layers record stage
milliseconds through mark()/add_since()/add_ms(). Nothing here raises: a
failed mark or stage leaves the other stages usable. The snapshot is a flat
JSON-safe dict (rounded to 0.1 ms) whose stage keys plus ``other_ms`` sum to
``total_ms``.
"""
from __future__ import annotations

import contextvars
import json
import logging
import math
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

_CURRENT: contextvars.ContextVar["ActionTrace | None"] = contextvars.ContextVar(
    "freefall_action_trace", default=None
)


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
    """Snapshot the trace and log one debug line; never raises."""
    try:
        snapshot = trace.snapshot(total_ms=total_ms)
    except Exception:
        snapshot = {"lane": "unknown", "other_ms": 0.0, "total_ms": 0.0}
    try:
        logger.debug(
            "action trace %s",
            json.dumps(snapshot, separators=(",", ":"), default=str),
        )
    except Exception:
        pass
    return snapshot
