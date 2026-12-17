"""Four-Clocks ``ui_epoch`` Guard for speculative multi-action batch preconditions.

Implements:
- ``UiEpochTracker`` (arXiv:2611.31522): monotonic integer ``epoch`` counter
  incremented on structural UI events (``window_focus``, ``window_create``,
  ``dialog_opened``, ``window_destroy``, ``ui_changed``), tracking latest
  foreground window metadata, active modal state, and a bounded ring of recent
  transitions.
- ``BatchPrecondition`` & ``EpochGuard`` (Microsoft UFO2 Speculative
  Multi-Action Preconditions): evaluates whether a queued batch step should
  ``PROCEED``, ``RE_AIM``, or ``ABORT`` and returns a compact delta summary.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

STRUCTURAL_EVENTS: frozenset[str] = frozenset(
    {
        "window_focus",
        "window_create",
        "dialog_opened",
        "dialog_closed",
        "dialog_end",
        "window_destroy",
        "window_opened",
        "window_show",
        "window_hide",
        "menu_opened",
        "menu_closed",
        "ui_changed",
    }
)

_INTRA_WINDOW_EVENTS: frozenset[str] = frozenset({"ui_changed"})
_MODAL_OPEN_EVENTS: frozenset[str] = frozenset({"dialog_opened"})
_MODAL_CLOSE_EVENTS: frozenset[str] = frozenset({"dialog_closed", "dialog_end"})
_MENU_EVENTS: frozenset[str] = frozenset({"menu_opened", "menu_closed"})
_NOISY_OLE_TITLES: frozenset[str] = frozenset({"olemainthreadwndname", "olechannelwnd"})


class GuardVerdict(str, Enum):
    """Precondition evaluation outcome for a speculative batch step."""

    PROCEED = "PROCEED"
    RE_AIM = "RE_AIM"
    ABORT = "ABORT"


@dataclass(frozen=True, slots=True)
class EpochTransition:
    """Single recorded structural UI transition in the bounded history ring."""

    epoch: int
    kind: str
    title: str
    exe: str
    modal_active: bool
    ts: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BatchPrecondition:
    """Precondition captured when a speculative action batch was planned."""

    base_epoch: int
    expected_window: str | None = None
    allow_modal: bool = False
    expected_transitions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GuardResult:
    """Evaluation result from ``EpochGuard.evaluate``."""

    verdict: GuardVerdict
    base_epoch: int
    current_epoch: int
    epoch_delta: int
    delta_summary: str
    transitions: list[dict[str, Any]]
    foreground_title: str
    modal_active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "base_epoch": self.base_epoch,
            "current_epoch": self.current_epoch,
            "epoch_delta": self.epoch_delta,
            "delta_summary": self.delta_summary,
            "transitions": self.transitions,
            "foreground_title": self.foreground_title,
            "modal_active": self.modal_active,
        }


def _normalize_kind(raw: Any) -> str:
    return str(raw or "").strip().lower().replace(".", "_")


def _is_noisy_ole_destroy(kind: str, title: str) -> bool:
    return kind == "window_destroy" and title.strip().lower() in _NOISY_OLE_TITLES


class UiEpochTracker:
    """Monotonic structural UI epoch tracker with bounded transition ring."""

    def __init__(
        self,
        *,
        initial_epoch: int = 0,
        foreground_title: str = "",
        foreground_exe: str = "",
        modal_active: bool = False,
        modal_title: str | None = None,
        max_history: int = 64,
    ) -> None:
        self._epoch = int(initial_epoch)
        self.foreground_title = str(foreground_title)
        self.foreground_exe = str(foreground_exe)
        self.modal_active = bool(modal_active)
        self.modal_title: str | None = modal_title
        self._history: deque[EpochTransition] = deque(maxlen=max(1, int(max_history)))

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def history(self) -> list[EpochTransition]:
        return list(self._history)

    def record_event(self, event: dict[str, Any]) -> int:
        """Process a UI/window event dict; increment ``epoch`` if structural."""
        if not isinstance(event, dict):
            return self._epoch
        kind = _normalize_kind(event.get("kind") or event.get("type"))
        title = str(event.get("title") or "").strip()
        exe = str(event.get("exe") or "").strip()

        if kind not in STRUCTURAL_EVENTS or _is_noisy_ole_destroy(kind, title):
            return self._epoch

        self._epoch += 1

        if kind in _MENU_EVENTS:
            # Menus advance the epoch for batch freshness but never represent a
            # modal dialog opening/closing; menu_closed inside a modal dialog
            # must not clear the active modal state.
            pass
        elif kind == "window_focus":
            if title:
                self.foreground_title = title
            if exe:
                self.foreground_exe = exe
            if event.get("modal") is True:
                self.modal_active = True
                if title:
                    self.modal_title = title
            elif event.get("modal") is False:
                self.modal_active = False
                self.modal_title = None
        elif kind in _MODAL_OPEN_EVENTS or event.get("modal") is True:
            self.modal_active = True
            self.modal_title = title or self.modal_title or "Modal"
            if title:
                self.foreground_title = title
            if exe:
                self.foreground_exe = exe
        elif kind in _MODAL_CLOSE_EVENTS:
            self.modal_active = False
            self.modal_title = None
        elif kind == "window_destroy":
            if self.modal_active and title and self.modal_title and title == self.modal_title:
                self.modal_active = False
                self.modal_title = None

        ts_raw = event.get("ts")
        ts = float(ts_raw) if isinstance(ts_raw, (int, float)) else time.monotonic()

        self._history.append(
            EpochTransition(
                epoch=self._epoch,
                kind=kind,
                title=title,
                exe=exe,
                modal_active=self.modal_active,
                ts=ts,
            )
        )
        return self._epoch

    def transitions_since(self, base_epoch: int) -> list[EpochTransition]:
        """Return recorded transitions with ``epoch > base_epoch``."""
        return [t for t in self._history if t.epoch > base_epoch]

    def snapshot(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "foreground_title": self.foreground_title,
            "foreground_exe": self.foreground_exe,
            "modal_active": self.modal_active,
            "modal_title": self.modal_title,
        }


class EpochGuard:
    """Evaluates ``BatchPrecondition`` against a ``UiEpochTracker``."""

    def __init__(self, tracker: UiEpochTracker) -> None:
        self.tracker = tracker

    def evaluate(self, precondition: BatchPrecondition) -> GuardResult:
        """Return ``PROCEED``, ``RE_AIM``, or ``ABORT`` with a compact delta summary."""
        base = int(precondition.base_epoch)
        curr = self.tracker.epoch
        delta = curr - base
        transitions = self.tracker.transitions_since(base)
        tx_dicts = [t.to_dict() for t in transitions]

        expected_win = (precondition.expected_window or "").strip().lower()
        fg_title = self.tracker.foreground_title
        fg_exe = self.tracker.foreground_exe
        window_matches = (
            True
            if not expected_win
            else (expected_win in fg_title.lower() or expected_win in fg_exe.lower())
        )

        if delta < 0:
            return GuardResult(
                verdict=GuardVerdict.ABORT,
                base_epoch=base,
                current_epoch=curr,
                epoch_delta=delta,
                delta_summary=f"ABORT: stale/invalid epoch clock ({base}->{curr})",
                transitions=tx_dicts,
                foreground_title=fg_title,
                modal_active=self.tracker.modal_active,
            )

        if self.tracker.modal_active and not precondition.allow_modal:
            modal_label = self.tracker.modal_title or "Modal"
            return GuardResult(
                verdict=GuardVerdict.ABORT,
                base_epoch=base,
                current_epoch=curr,
                epoch_delta=delta,
                delta_summary=(
                    f"ABORT: unexpected modal {modal_label!r} active "
                    f"(epoch {base}->{curr})"
                ),
                transitions=tx_dicts,
                foreground_title=fg_title,
                modal_active=True,
            )

        if not window_matches:
            return GuardResult(
                verdict=GuardVerdict.ABORT,
                base_epoch=base,
                current_epoch=curr,
                epoch_delta=delta,
                delta_summary=(
                    f"ABORT: foreground {fg_title!r} ({fg_exe!r}) != expected "
                    f"{precondition.expected_window!r} (epoch {base}->{curr})"
                ),
                transitions=tx_dicts,
                foreground_title=fg_title,
                modal_active=self.tracker.modal_active,
            )

        if delta == 0:
            return GuardResult(
                verdict=GuardVerdict.PROCEED,
                base_epoch=base,
                current_epoch=curr,
                epoch_delta=0,
                delta_summary=f"PROCEED: epoch unchanged ({curr}); foreground={fg_title!r}",
                transitions=[],
                foreground_title=fg_title,
                modal_active=self.tracker.modal_active,
            )

        allowed_kinds = set(_INTRA_WINDOW_EVENTS) | {
            _normalize_kind(k) for k in precondition.expected_transitions
        }
        if precondition.allow_modal:
            allowed_kinds |= _MODAL_OPEN_EVENTS

        kinds_seen = [t.kind for t in transitions]
        if expected_win or (kinds_seen and all(k in allowed_kinds for k in kinds_seen)):
            summary_kinds = ", ".join(kinds_seen) if kinds_seen else "state_update"
            return GuardResult(
                verdict=GuardVerdict.RE_AIM,
                base_epoch=base,
                current_epoch=curr,
                epoch_delta=delta,
                delta_summary=(
                    f"RE_AIM: epoch {base}->{curr} (+{delta}); "
                    f"transitions=[{summary_kinds}] in {fg_title!r}"
                ),
                transitions=tx_dicts,
                foreground_title=fg_title,
                modal_active=self.tracker.modal_active,
            )

        summary_kinds = ", ".join(kinds_seen) if kinds_seen else "external_shift"
        return GuardResult(
            verdict=GuardVerdict.ABORT,
            base_epoch=base,
            current_epoch=curr,
            epoch_delta=delta,
            delta_summary=(
                f"ABORT: unexpected structural shift epoch {base}->{curr} "
                f"([{summary_kinds}])"
            ),
            transitions=tx_dicts,
            foreground_title=fg_title,
            modal_active=self.tracker.modal_active,
        )
