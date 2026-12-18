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


def test_match_ui_detailed_prefers_unobstructed_duplicate_over_occluded():
    occluded_tab = {
        "id": "occluded_tab",
        "role": "TabItem",
        "title": "Seitenlayout",
        "x": 240,
        "y": 110,
        "w": 92,
        "h": 26,
        "occluded": True,
    }
    visible_button = {
        "id": "visible_button",
        "role": "Button",
        "title": "Seitenlayout",
        "x": 240,
        "y": 110,
        "w": 92,
        "h": 26,
    }

    el, reason, detail = _match_ui_detailed(
        [occluded_tab, visible_button], "Seitenlayout", frame_h=1080
    )
    assert reason is None
    assert detail == ""
    assert el is visible_button

    occluded_close = {
        "id": "occluded_close",
        "role": "Button",
        "title": "Schließen",
        "x": 1880,
        "y": 12,
        "w": 36,
        "h": 28,
        "occluded": True,
    }
    visible_close = {
        "id": "visible_close",
        "role": "Button",
        "title": "Schließen",
        "x": 1870,
        "y": 460,
        "w": 24,
        "h": 24,
    }
    close_el, close_reason, _ = _match_ui_detailed(
        [occluded_close, visible_close], "Schließen", frame_h=1080
    )
    assert close_reason is None
    assert close_el is visible_close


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


def test_close_and_destructive_titles_never_auto_disambiguate():
    # Main window close button at top-right (y=12) vs side-pane close button (y=460):
    # top-band bonus must NEVER silently pick the main window Close button.
    main_close = {"id": "win_close", "role": "Button", "title": "Schließen", "x": 1880, "y": 12, "w": 36, "h": 28}
    pane_close = {"id": "pane_close", "role": "Button", "title": "Schließen", "x": 1870, "y": 460, "w": 24, "h": 24}

    el, reason, _ = _match_ui_detailed([main_close, pane_close], "Schließen", frame_h=1080)
    assert el is None
    assert reason == "ambiguous"


def test_ocr_match_center_targets_substring_offset_on_multi_tab_ribbon_line():
    from freefall.server.dispatch import _ocr_match_center

    ribbon_line = {
        "text": "Datei Start Einfügen Zeichnen Seitenlayout",
        "x": 20,
        "y": 44,
        "w": 272,
        "h": 24,
    }
    pt_layout = _ocr_match_center(ribbon_line, "Seitenlayout")
    pt_start = _ocr_match_center(ribbon_line, "Start")
    assert pt_layout is not None and pt_start is not None
    # "Seitenlayout" sits at the right end (~85% across), NOT line center (156 = Zeichnen).
    assert pt_layout[0] >= 240 and pt_layout[1] == 56
    # "Start" sits near the left (~20% across), NOT line center.
    assert 55 <= pt_start[0] <= 95 and pt_start[1] == 56


def test_ocr_match_center_uses_exact_proportional_word_boxes():
    from freefall.server.dispatch import _ocr_match_center

    # Proportional font: "I" is 4px wide while "Seitenlayout" is 180px wide.
    line = {
        "text": "I Seitenlayout",
        "x": 10,
        "y": 44,
        "w": 194,
        "h": 24,
        "words": [
            {"text": "I", "x": 10, "y": 44, "w": 4, "h": 24},
            {"text": "Seitenlayout", "x": 24, "y": 44, "w": 180, "h": 24},
        ],
    }
    # Naive char-offset would land at 121 instead of the exact word center 114.
    assert _ocr_match_center(line, "Seitenlayout") == (114, 56)
    assert _ocr_match_center(line, "SEITENLAYOUT") == (114, 56)
    # Narrow "I" center is 12, not the proportional ~17.
    assert _ocr_match_center(line, "I") == (12, 56)

    # Empty words falls back to the legacy proportional calculation.
    fallback = {key: value for key, value in line.items() if key != "words"}
    fallback["words"] = []
    assert _ocr_match_center(fallback, "Seitenlayout") == (121, 56)


def test_ocr_match_center_unions_contiguous_multi_word_phrase_boxes():
    from freefall.server.dispatch import _ocr_match_center

    line = {
        "text": "Layout Als Tabelle formatieren Optionen",
        "x": 10,
        "y": 50,
        "w": 350,
        "h": 20,
        "words": [
            {"text": "Layout", "x": 10, "y": 50, "w": 40, "h": 20},
            {"text": "Als", "x": 120, "y": 50, "w": 18, "h": 20},
            {"text": "Tabelle,", "x": 142, "y": 50, "w": 58, "h": 20},
            {"text": "formatieren.", "x": 204, "y": 50, "w": 74, "h": 20},
            {"text": "Optionen", "x": 300, "y": 50, "w": 60, "h": 20},
        ],
    }
    # Union box spans x=120..278 -> center x=199; char-offset would give 176.
    assert _ocr_match_center(line, "Als Tabelle formatieren") == (199, 60)
    # Punctuation on OCR word tokens and needle is ignored.
    assert _ocr_match_center(line, '"Tabelle,"') == (171, 60)
    assert _ocr_match_center(line, "formatieren") == (241, 60)


def test_lookup_strategy_marks_already_selected_uia_tabitem():
    import asyncio
    from freefall.commands import Target
    from freefall.server.dispatch import _lookup_strategy

    class _FakeSession:
        async def ax_query(self, fresh: bool = False):
            return [
                {
                    "id": "e10",
                    "role": "TabItem",
                    "title": "Tabellenentwurf",
                    "value": "selected",
                    "x": 790,
                    "y": 44,
                    "w": 96,
                    "h": 24,
                },
                {
                    "id": "e11",
                    "role": "TabItem",
                    "title": "Seitenlayout",
                    "value": "",
                    "x": 220,
                    "y": 44,
                    "w": 84,
                    "h": 24,
                },
            ]

    selected_lookup = asyncio.run(
        _lookup_strategy(_FakeSession(), Target("ui", "Tabellenentwurf"), "uia", None)
    )
    unselected_lookup = asyncio.run(
        _lookup_strategy(_FakeSession(), Target("ui", "Seitenlayout"), "uia", None)
    )
    assert selected_lookup.point == (838, 56)
    assert selected_lookup.already_selected is True
    assert unselected_lookup.point == (262, 56)
    assert unselected_lookup.already_selected is False


def test_verify_click_accepts_large_dropdown_changed_rect_and_rejects_tiny_blink():
    import asyncio
    from io import BytesIO
    from PIL import Image
    from freefall.act.verify import verify_click
    from freefall.capture.ring import FrameRing
    from freefall.types import Frame

    def _solid_jpeg(color=(40, 80, 140)) -> bytes:
        buf = BytesIO()
        Image.new("RGB", (320, 240), color).save(buf, "JPEG", quality=85)
        return buf.getvalue()

    base_jpg = _solid_jpeg()

    # Case 1: Click on (38, 108) ("Designs") opens a large 240x300 dropdown below it;
    # pixels right at (38, 108) stay unchanged, but changed_rect covers the dropdown.
    ring_dropdown = FrameRing(4)
    before = Frame(jpeg=base_jpg, width=320, height=240, t=1.0, changed=True)
    ring_dropdown.push(before, seq=1)
    after_dropdown = Frame(
        jpeg=base_jpg,
        width=320,
        height=240,
        t=1.1,
        changed=True,
        meta={"changed_rect": [25, 160, 240, 300]},
    )
    ring_dropdown.push(after_dropdown, seq=2)
    res_ok = asyncio.run(verify_click(ring_dropdown, before, 38, 108, timeout_s=0.05))
    assert res_ok.verified is True
    assert res_ok.method == "frame_region"

    # Case 2: Tiny 12x20 caret blink (< 2500 px^2) must NOT pass as verified.
    ring_blink = FrameRing(4)
    before2 = Frame(jpeg=base_jpg, width=320, height=240, t=1.0, changed=True)
    ring_blink.push(before2, seq=1)
    after_blink = Frame(
        jpeg=base_jpg,
        width=320,
        height=240,
        t=1.1,
        changed=True,
        meta={"changed_rect": [120, 140, 12, 20]},
    )
    ring_blink.push(after_blink, seq=2)
    res_occ = asyncio.run(verify_click(ring_blink, before2, 38, 108, timeout_s=0.05))
    assert res_occ.verified is False
    assert res_occ.reason_code == "occluded"



