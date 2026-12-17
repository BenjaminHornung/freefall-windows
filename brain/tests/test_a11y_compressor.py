"""Tests for 3-stage A11y-Compressor, Ghost-Node Filter, and Modal Isolation."""
from __future__ import annotations

from freefall.server.a11y_compressor import A11yCompressor, compress_a11y_tree


def test_stage0_ghost_node_filter():
    elements = [
        {"id": "g1", "role": "Button", "title": "NoBox"},
        {"id": "g2", "role": "Button", "title": "ZeroW", "box": [10, 10, 0, 24]},
        {"id": "g3", "role": "Button", "title": "NegH", "x": 10, "y": 10, "w": 50, "h": -4},
        {"id": "g4", "role": "Button", "title": "OffscreenFlag", "box": [10, 10, 80, 30], "offscreen": True},
        {"id": "g5", "role": "Button", "title": "OutLeft", "box": [-100, 10, 80, 30]},
        {"id": "g6", "role": "Button", "title": "OutRight", "box": [1280, 10, 80, 30]},
        {"id": "g7", "role": "Button", "title": "OutBottom", "box": [10, 720, 80, 30]},
        # Partially overlapping frame edge -> kept
        {"id": "k1", "role": "Button", "title": "PartialEdge", "box": [-10, 10, 50, 30]},
        # Flat x/y/w/h inside frame -> kept
        {"id": "k2", "role": "Edit", "title": "Search", "x": 100, "y": 40, "w": 200, "h": 30},
    ]
    res = compress_a11y_tree(elements, frame_w=1280, frame_h=720)
    assert res.stats.raw_count == 9
    assert res.stats.ghost_dropped == 7
    assert res.stats.kept_count == 2
    assert [e["id"] for e in res.elements] == ["k1", "k2"]
    assert res.elements[1]["box"] == [100, 40, 200, 30]


def test_stage1_modal_detection_and_isolation():
    windows = [
        {"id": 1, "title": "Untitled - Notepad", "rect": [0, 0, 1200, 800], "focused": False},
        {"id": 2, "title": "Save As", "rect": [300, 200, 500, 320], "modal": True, "focused": True},
    ]
    elements = [
        {"id": "m1", "role": "MenuItem", "title": "File", "box": [10, 30, 40, 20], "window_id": 1},
        {"id": "m2", "role": "Edit", "title": "Document", "box": [20, 80, 900, 600], "window_id": 1},
        {"id": "d0", "role": "Dialog", "title": "Save As", "box": [300, 200, 500, 320], "window_id": 2},
        {"id": "d1", "role": "Edit", "title": "File name:", "value": "notes.txt", "box": [380, 380, 280, 24]},
        {"id": "d2", "role": "Button", "title": "Save", "box": [620, 470, 75, 28], "focused": True},
        {"id": "d3", "role": "Button", "title": "Cancel", "box": [705, 470, 75, 28]},
    ]
    res = compress_a11y_tree(elements, windows=windows)
    assert res.stats.modal_isolated is True
    assert res.stats.collapsed_background_count == 2
    assert res.context_header is not None
    assert "Save As" in res.context_header
    assert "Untitled - Notepad" in res.context_header
    assert "2 background elements hidden" in res.context_header
    assert [e["id"] for e in res.elements] == ["d0", "d1", "d2", "d3"]
    text = res.to_text()
    assert text.startswith("[Modal Active: Save As]")
    assert "[d2] Button 'Save' (focused)" in text


def test_stage2_role_whitelist_dedup_and_attribute_stripping():
    elements = [
        {"id": "p1", "role": "Pane", "title": "Wrapper", "box": [0, 0, 500, 500]},
        {"id": "s1", "role": "Separator", "title": "", "box": [0, 20, 500, 2]},
        {"id": "t_empty", "role": "Text", "title": "", "value": "", "box": [10, 10, 50, 20]},
        {"id": "t_ok", "role": "Text", "title": "Status", "value": "Ready", "box": [10, 30, 80, 20]},
        {
            "id": "b1",
            "role": "Button",
            "title": "Apply",
            "value": "",
            "box": [100, 100, 80, 30],
            "offscreen": False,
            "enabled": True,
            "focused": False,
            "patterns": [],
        },
        # Adjacent duplicate role+title+box noise -> dropped
        {"id": "b1_dup", "role": "Button", "title": "Apply", "box": [100, 100, 80, 30]},
        # Different box -> kept
        {"id": "b2", "role": "Button", "title": "Cancel", "box": [190, 100, 80, 30], "enabled": False},
    ]
    res = compress_a11y_tree(elements)
    assert res.stats.role_filtered == 3
    assert res.stats.deduped == 1
    assert [e["id"] for e in res.elements] == ["t_ok", "b1", "b2"]
    b1 = res.elements[1]
    assert "value" not in b1
    assert "offscreen" not in b1
    assert "enabled" not in b1
    assert "focused" not in b1
    assert "patterns" not in b1
    assert res.elements[2]["enabled"] is False


def test_stage2_soft_budget_capping_prioritizes_focused_checked_and_named():
    elements = [
        {"id": "u1", "role": "Window", "title": "", "box": [0, 0, 800, 600]},
        {"id": "b_unnamed", "role": "Button", "title": "", "box": [10, 10, 30, 30]},
        {"id": "t1", "role": "Text", "value": "Hint", "box": [10, 50, 100, 20]},
        {"id": "c1", "role": "CheckBox", "title": "Remember me", "box": [10, 80, 120, 24], "checked": True},
        {"id": "b_named", "role": "Button", "title": "Submit", "box": [10, 120, 80, 30]},
        {"id": "e_focus", "role": "Edit", "title": "Username", "box": [10, 160, 200, 28], "focused": True},
    ]
    compressor = A11yCompressor(max_elements=3)
    res = compressor.compress(elements)
    assert res.stats.budget_dropped == 3
    assert res.stats.kept_count == 3
    # Top 3 by priority: e_focus (+130), c1 (+80), b_named (+30), in original order
    assert [e["id"] for e in res.elements] == ["c1", "b_named", "e_focus"]


def test_stage3_telemetry_and_empty_input():
    empty = compress_a11y_tree([])
    assert empty.stats.raw_count == 0
    assert empty.stats.kept_count == 0
    assert empty.stats.estimated_token_savings_pct == 0.0

    noisy_raw = [
        {
            "id": f"n{i}",
            "role": "Pane" if i % 2 == 0 else "Button",
            "title": "OK" if i % 2 == 1 else "",
            "box": [0, 0, 0, 0] if i % 4 == 0 else [10, i * 10, 80, 24],
            "offscreen": False,
            "enabled": True,
            "extra_unused": "a" * 40,
        }
        for i in range(10)
    ]
    res1 = compress_a11y_tree(noisy_raw)
    res2 = compress_a11y_tree(noisy_raw)
    assert res1.to_dict() == res2.to_dict()
    assert res1.stats.estimated_token_savings_pct > 50.0


def test_malformed_boxes_and_ids_fail_closed_without_crashing():
    huge = 10**400
    windows = [
        {"id": ["unhashable"], "title": "Main", "rect": [0, 0, float("nan"), 100]},
        {"id": ["modal"], "title": "Dialog", "rect": [0, 0, 100, 100], "modal": True},
    ]
    elements = [
        {"id": "k1", "role": "Button", "title": None, "box": [10, 10, 50, 30]},
        {"id": "nan", "role": "Button", "title": "N", "box": [float("nan"), 0, 10, 10]},
        {"id": "inf", "role": "Button", "title": "I", "box": [0, float("inf"), 10, 10]},
        {"id": "huge", "role": "Button", "title": "H", "box": [huge, 0, 10, 10]},
        {"id": "str", "role": "Button", "title": "S", "box": ["10", 0, 10, 10]},
        {
            "id": "m1",
            "role": "Button",
            "title": "OK",
            "box": [20, 20, 40, 20],
            "window_id": ["unhashable"],
            "parent_id": {"x": 1},
        },
    ]
    res = compress_a11y_tree(elements, frame_w=200, frame_h=200, windows=windows)
    assert [e["id"] for e in res.elements] == ["k1", "m1"]
    assert res.stats.raw_count == 6
    assert res.stats.ghost_dropped == 4
    assert res.stats.modal_isolated is True


def test_malformed_frame_dimensions_do_not_crash():
    elements = [{"id": "k", "role": "Button", "title": "OK", "box": [10, 10, 40, 20]}]
    for frame_w, frame_h in (
        (float("nan"), 100),
        ("bad", 100),
        (0, 0),
        (None, None),
    ):
        res = compress_a11y_tree(elements, frame_w=frame_w, frame_h=frame_h)
        assert [e["id"] for e in res.elements] == ["k"]


def test_deep_and_circular_payloads_do_not_break_telemetry():
    deep = []
    cursor = deep
    for _ in range(4000):
        nxt = []
        cursor.append(nxt)
        cursor = nxt

    circular: dict = {
        "title": "Loop",
        "role": "Button",
        "box": [10, 10, 40, 20],
        "value": {},
    }
    circular["value"]["self"] = circular["value"]

    res_deep = compress_a11y_tree([
        {"id": "d", "role": "Button", "title": "Deep", "box": [10, 10, 40, 20], "value": deep}
    ])
    assert res_deep.stats.raw_count == 1
    assert res_deep.stats.kept_count == 1
    assert res_deep.stats.estimated_token_savings_pct == 0.0

    res_cycle = compress_a11y_tree([circular])
    assert res_cycle.stats.raw_count == 1
    assert res_cycle.stats.kept_count == 1
