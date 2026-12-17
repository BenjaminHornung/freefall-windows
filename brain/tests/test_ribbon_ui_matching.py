"""Focused tests for UIA semantic disambiguation (ribbon tabs vs status bar)."""
from __future__ import annotations

from freefall.server.dispatch import (
    _disambiguate_ui_candidates,
    _match_ui,
    _match_ui_detailed,
)


def test_excel_seitenlayout_prefers_ribbon_tabitem_over_status_bar_button():
    # Status bar button appears first so order cannot accidentally pick the winner.
    status_btn = {
        "id": "status_seitenlayout",
        "role": "Button",
        "title": "Seitenlayout",
        "x": 1610,
        "y": 1040,
        "w": 36,
        "h": 24,
    }
    ribbon_tab = {
        "id": "ribbon_seitenlayout",
        "role": "TabItem",
        "title": "Seitenlayout",
        "x": 240,
        "y": 110,
        "w": 92,
        "h": 26,
    }
    elements = [status_btn, ribbon_tab]

    el, reason, detail = _match_ui_detailed(elements, "Seitenlayout", frame_h=1080)
    assert reason is None
    assert detail == ""
    assert el is ribbon_tab

    # Backward-compatible _match_ui call without frame_h infers ref height from bounds.
    assert _match_ui(elements, "Seitenlayout") is ribbon_tab

    # Same vertical band: role priority alone still prefers Ribbon TabItem over Button.
    ribbon_btn = {
        "id": "ribbon_btn_seitenlayout",
        "role": "Button",
        "title": "Seitenlayout",
        "x": 240,
        "y": 160,
        "w": 92,
        "h": 26,
    }
    el_same_band, reason_same_band, _ = _match_ui_detailed(
        [ribbon_btn, ribbon_tab], "Seitenlayout", frame_h=1080
    )
    assert reason_same_band is None
    assert el_same_band is ribbon_tab


def test_top_toolbar_button_beats_status_bar_button_with_same_title():
    status_btn = {
        "id": "status_zoom",
        "role": "Button",
        "title": "Zoom",
        "box": [1720, 1040, 48, 24],
    }
    toolbar_btn = {
        "id": "toolbar_zoom",
        "role": "Button",
        "title": "Zoom",
        "box": [420, 96, 64, 28],
    }
    elements = [status_btn, toolbar_btn]

    el, reason, detail = _match_ui_detailed(elements, "Zoom")
    assert reason is None
    assert detail == ""
    assert el is toolbar_btn


def test_identical_buttons_in_content_area_remain_ambiguous():
    ok_left = {
        "id": "ok_left",
        "role": "Button",
        "title": "OK",
        "x": 320,
        "y": 480,
        "w": 80,
        "h": 30,
    }
    ok_right = {
        "id": "ok_right",
        "role": "Button",
        "title": "OK",
        "x": 520,
        "y": 540,
        "w": 80,
        "h": 30,
    }
    elements = [ok_left, ok_right]

    el, reason, detail = _match_ui_detailed(elements, "OK", frame_h=1080)
    assert el is None
    assert reason == "ambiguous"
    assert "2 UIA elements match" in detail
    assert _disambiguate_ui_candidates(elements, frame_h=1080) is None


def test_exact_title_match_beats_description_or_value_match():
    desc_tab = {
        "id": "file_tab",
        "role": "TabItem",
        "title": "Datei",
        "description": "Speichern",
        "x": 40,
        "y": 80,
        "w": 64,
        "h": 26,
    }
    value_edit = {
        "id": "search_box",
        "role": "Edit",
        "title": "Suche",
        "value": "Speichern",
        "x": 500,
        "y": 80,
        "w": 180,
        "h": 26,
    }
    save_btn = {
        "id": "save_btn",
        "role": "Button",
        "title": "Speichern",
        "x": 480,
        "y": 520,
        "w": 90,
        "h": 30,
    }
    elements = [desc_tab, value_edit, save_btn]

    el, reason, detail = _match_ui_detailed(elements, "Speichern", frame_h=1080)
    assert reason is None
    assert detail == ""
    assert el is save_btn


def test_partial_match_disambiguates_and_keeps_tied_roles_ambiguous():
    status_btn = {
        "id": "status_preview",
        "role": "Button",
        "title": "Seitenlayout-Ansicht",
        "x": 1610,
        "y": 1040,
        "w": 40,
        "h": 24,
    }
    ribbon_split = {
        "id": "ribbon_setup",
        "role": "SplitButton",
        "title": "Seitenlayout einrichten",
        "x": 280,
        "y": 120,
        "w": 110,
        "h": 28,
    }

    el, reason, _detail = _match_ui_detailed(
        [status_btn, ribbon_split], "Seitenlayout", frame_h=1080
    )
    assert reason is None
    assert el is ribbon_split

    # Two identical top-band TabItems tie on every dimension -> must stay ambiguous.
    tab_a = {
        "id": "tab_a",
        "role": "TabItem",
        "title": "Seitenlayout A",
        "x": 200,
        "y": 110,
        "w": 80,
        "h": 24,
    }
    tab_b = {
        "id": "tab_b",
        "role": "TabItem",
        "title": "Seitenlayout B",
        "x": 300,
        "y": 110,
        "w": 80,
        "h": 24,
    }
    el_tie, reason_tie, _ = _match_ui_detailed(
        [tab_a, tab_b], "Seitenlayout", frame_h=1080
    )
    assert el_tie is None
    assert reason_tie == "ambiguous"
