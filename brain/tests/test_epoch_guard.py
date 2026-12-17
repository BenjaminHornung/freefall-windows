"""Tests for Four-Clocks ui_epoch Tracker and Speculative EpochGuard."""
from __future__ import annotations

from freefall.server.epoch_guard import (
    BatchPrecondition,
    EpochGuard,
    GuardVerdict,
    UiEpochTracker,
)


def test_tracker_monotonic_epoch_and_noisy_filter():
    tracker = UiEpochTracker(foreground_title="Untitled - Notepad", foreground_exe="notepad.exe")
    assert tracker.epoch == 0

    # Non-structural & noisy OLE events do not increment epoch
    assert tracker.record_event({"kind": "mouse_move", "x": 10, "y": 20}) == 0
    assert tracker.record_event({"kind": "window_destroy", "title": "OleMainThreadWndName"}) == 0
    assert tracker.record_event({"kind": "window_destroy", "title": "OLEChannelWnd"}) == 0

    # Structural events increment monotonically
    assert tracker.record_event({"kind": "ui.changed", "title": "Untitled - Notepad"}) == 1
    assert tracker.record_event({"kind": "window_create", "title": "Find"}) == 2
    assert tracker.record_event({"kind": "dialog_opened", "title": "Save As", "exe": "notepad.exe"}) == 3
    assert tracker.modal_active is True
    assert tracker.modal_title == "Save As"

    assert tracker.record_event({"kind": "dialog_closed", "title": "Save As"}) == 4
    assert tracker.modal_active is False
    assert tracker.modal_title is None

    assert tracker.record_event({"kind": "window_focus", "title": "Calculator", "exe": "calc.exe"}) == 5
    assert tracker.foreground_title == "Calculator"
    assert tracker.foreground_exe == "calc.exe"


def test_tracker_bounded_history_and_transitions_since():
    tracker = UiEpochTracker(max_history=3)
    for i in range(5):
        tracker.record_event({"kind": "ui_changed", "title": f"Step {i}", "ts": float(i)})

    assert tracker.epoch == 5
    assert [t.epoch for t in tracker.history] == [3, 4, 5]
    assert [t.epoch for t in tracker.transitions_since(3)] == [4, 5]


def test_guard_proceed_when_epoch_and_window_match():
    tracker = UiEpochTracker(
        initial_epoch=4,
        foreground_title="Report.docx - Word",
        foreground_exe="winword.exe",
    )
    guard = EpochGuard(tracker)
    res = guard.evaluate(BatchPrecondition(base_epoch=4, expected_window="Word"))
    assert res.verdict == GuardVerdict.PROCEED
    assert res.epoch_delta == 0
    assert "PROCEED" in res.delta_summary


def test_guard_abort_on_unexpected_modal_or_focus_hijack():
    tracker = UiEpochTracker(
        initial_epoch=2,
        foreground_title="Notepad",
        foreground_exe="notepad.exe",
    )
    guard = EpochGuard(tracker)
    pre = BatchPrecondition(base_epoch=2, expected_window="Notepad", allow_modal=False)

    # Unexpected modal popup
    tracker.record_event({"kind": "dialog_opened", "title": "Confirm Save"})
    res_modal = guard.evaluate(pre)
    assert res_modal.verdict == GuardVerdict.ABORT
    assert res_modal.modal_active is True
    assert "Confirm Save" in res_modal.delta_summary

    # Focus hijack to another app
    tracker.record_event({"kind": "dialog_closed", "title": "Confirm Save"})
    tracker.record_event({"kind": "window_focus", "title": "Slack | #general", "exe": "slack.exe"})
    res_hijack = guard.evaluate(pre)
    assert res_hijack.verdict == GuardVerdict.ABORT
    assert "Slack" in res_hijack.delta_summary


def test_guard_abort_on_unanchored_focus_shift_and_stale_epoch():
    tracker = UiEpochTracker(initial_epoch=3, foreground_title="Browser")
    guard = EpochGuard(tracker)

    # Stale/future base_epoch
    assert guard.evaluate(BatchPrecondition(base_epoch=10)).verdict == GuardVerdict.ABORT

    # Unanchored (expected_window=None) focus shift
    tracker.record_event({"kind": "window_focus", "title": "Terminal"})
    res = guard.evaluate(BatchPrecondition(base_epoch=3))
    assert res.verdict == GuardVerdict.ABORT
    assert "window_focus" in res.delta_summary


def test_guard_re_aim_on_intra_window_or_allowed_transition():
    tracker = UiEpochTracker(
        initial_epoch=7,
        foreground_title="Settings",
        foreground_exe="SystemSettings.exe",
    )
    guard = EpochGuard(tracker)
    pre = BatchPrecondition(base_epoch=7, expected_window="Settings")

    tracker.record_event({"kind": "ui_changed", "title": "Settings"})
    res = guard.evaluate(pre)
    assert res.verdict == GuardVerdict.RE_AIM
    assert res.epoch_delta == 1
    assert "ui_changed" in res.delta_summary
    assert len(res.transitions) == 1

    # Allowed modal also yields RE_AIM rather than ABORT when epoch advanced
    tracker.record_event({"kind": "dialog_opened", "title": "Settings Prompt"})
    res_allowed = guard.evaluate(
        BatchPrecondition(base_epoch=7, allow_modal=True)
    )
    assert res_allowed.verdict == GuardVerdict.RE_AIM
    assert res_allowed.epoch_delta == 2
