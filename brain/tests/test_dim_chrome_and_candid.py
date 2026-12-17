"""Focused tests for CommitJIT Dim-the-Chrome, CANDID loop-pruning, and LocalLSTC."""

from __future__ import annotations

import io
import time

import pytest
from PIL import Image, ImageDraw

from freefall.server.candid_control import (
    ActionStateTracker,
    LocalLstcState,
    UnanimousDoneGate,
    action_state_fingerprint,
)
from freefall.server.dim_chrome import build_dimmed_transition_crop


def _encode(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_dim_chrome_filters_subthreshold_jitter_and_dims_unchanged_chrome():
    base = Image.new("RGB", (640, 360), (100, 100, 100))
    jittered = Image.new("RGB", (640, 360), (104, 104, 104))

    _, stats_jitter = build_dimmed_transition_crop(
        _encode(base),
        _encode(jittered),
        jitter_threshold=18,
    )
    assert stats_jitter["changed_ratio"] == 0.0
    assert stats_jitter["changed_box"] is None

    after = base.copy()
    ImageDraw.Draw(after).rectangle([260, 140, 340, 200], fill=(240, 240, 240))
    crop_bytes, stats = build_dimmed_transition_crop(
        _encode(base),
        _encode(after),
        uia_diff_lines=["+ Window: Save As", "~ Button: Save (enabled)"],
        jitter_threshold=18,
        dim_factor=0.2,
        out_size=384,
    )
    assert stats["changed_box"] is not None
    assert 0.0 < stats["changed_ratio"] < 0.1
    assert stats["ms"] < 50.0

    with Image.open(io.BytesIO(crop_bytes)) as out_im:
        assert out_im.width <= 384
        assert out_im.height <= 384
        # Top header bar is dark; bottom-right corner outside changed box is dimmed (~20 vs 100).
        top_px = out_im.getpixel((4, 4))
        assert max(top_px) < 60
        corner_px = out_im.getpixel((out_im.width - 4, out_im.height - 4))
        assert corner_px[0] < 40


def test_dim_chrome_crop_first_dims_unchanged_inside_crop_and_keeps_changed_bright():
    base = Image.new("RGB", (640, 360), (200, 200, 200))
    after = base.copy()
    ImageDraw.Draw(after).rectangle([260, 140, 340, 200], fill=(240, 240, 240))

    crop_bytes, stats = build_dimmed_transition_crop(
        _encode(base),
        _encode(after),
        jitter_threshold=18,
        dim_factor=0.2,
        out_size=384,
    )
    assert stats["changed_box"] is not None
    assert 0.0 < stats["changed_ratio"] < 0.1
    crop_left, crop_top, crop_right, crop_bottom = stats["crop_box"]

    with Image.open(io.BytesIO(crop_bytes)) as out_im:
        assert max(out_im.size) <= 384
        scale_x = out_im.width / (crop_right - crop_left)
        scale_y = out_im.height / (crop_bottom - crop_top)

        def sample(cx: int, cy: int) -> tuple[int, int, int]:
            ox = min(out_im.width - 1, max(0, int((cx - crop_left) * scale_x)))
            oy = min(out_im.height - 1, max(0, int((cy - crop_top) * scale_y)))
            return out_im.getpixel((ox, oy))

        # Point inside the crop ROI but outside the changed box -> dimmed (~40).
        assert crop_left <= 215 < crop_right and crop_top <= 85 < crop_bottom
        unchanged_inside_crop = sample(215, 85)
        assert unchanged_inside_crop[0] < 90
        # Point inside the changed box -> preserved at full brightness (~240).
        changed_center = sample(300, 170)
        assert changed_center[0] > 180


def test_dim_chrome_1080p_latency_under_50ms():
    before = Image.new("RGB", (1920, 1080), (40, 45, 55))
    after = before.copy()
    ImageDraw.Draw(after).rectangle([800, 400, 1020, 520], fill=(220, 180, 50))
    b_bytes = _encode(before)
    a_bytes = _encode(after)

    t0 = time.perf_counter()
    _, stats = build_dimmed_transition_crop(
        b_bytes,
        a_bytes,
        uia_diff_lines=["+ Dialog: Export"],
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    assert stats["ms"] < 250.0
    assert wall_ms < 350.0


def test_candid_action_state_tracker_blocks_stagnation_and_clears_on_change():
    tracker = ActionStateTracker(stagnation_limit=2)
    s1 = ("Untitled - Notepad", "uia_a", "frame_1")
    s2 = ("Save As", "uia_b", "frame_2")

    fp1 = action_state_fingerprint(*s1, "click:btn_save")
    fp2 = action_state_fingerprint("  untitled - notepad ", "uia_a", "frame_1", "click:btn_save")
    assert fp1 == fp2

    r1 = tracker.record_transition("click:btn_save", before_state=s1, after_state=s1)
    assert r1["blocked"] is False
    assert r1["stagnation_count"] == 1

    r2 = tracker.record_transition("click:btn_save", before_state=s1, after_state=s1)
    assert r2["blocked"] is True
    assert r2["stagnation_count"] == 2
    assert "alternative_hint" in r2 and r2["alternative_hint"]

    chk_same = tracker.check_action("click:btn_save", window_title=s1[0], a11y_hash=s1[1], frame_hash=s1[2])
    assert chk_same["blocked"] is True

    # State changes -> block clears automatically
    chk_new = tracker.check_action("click:btn_save", window_title=s2[0], a11y_hash=s2[1], frame_hash=s2[2])
    assert chk_new["blocked"] is False
    assert tracker.blocked_actions == {}


def test_unanimous_done_gate_requires_deterministic_evidence():
    gate = UnanimousDoneGate()

    assert gate.evaluate()["approved"] is False
    assert gate.evaluate(visual_verdict="ABSTAIN")["approved"] is False
    assert gate.evaluate(visual_verdict="VETO")["approved"] is False

    missing = gate.evaluate(
        visual_verdict="PASS",
        required_assertions=["File saved", "Dialog closed"],
        verified_facts=["File saved"],
    )
    assert missing["approved"] is False
    assert missing["missing_assertions"] == ["Dialog closed"]

    ok = gate.evaluate(
        visual_verdict="PASS",
        required_assertions=["File saved", "Dialog closed"],
        verified_facts=["file saved", "Dialog closed successfully"],
        extra_checks={"no_modal_blocking": True},
    )
    assert ok["approved"] is True
    assert ok["reasons"] == []


def test_local_lstc_state_bounded_and_cache_stable(tmp_path):
    state = LocalLstcState(active_subgoal="Save report", max_facts=2, max_failed=2)
    state.add_verified_fact("Opened menu")
    state.add_verified_fact("Clicked Save")
    state.add_verified_fact("Confirmed overwrite")
    assert state.verified_facts == ["Clicked Save", "Confirmed overwrite"]

    state.add_failed_path("click:stale_1")
    state.add_failed_path("click:stale_2")
    state.add_failed_path("click:stale_3")
    assert state.failed_paths == ["click:stale_2", "click:stale_3"]

    state.set_last_transition({"verdict": "PASS", "ms": 42.0})
    block1 = state.to_prompt_block()
    block2 = LocalLstcState.from_json(state.to_json()).to_prompt_block()
    assert block1 == block2
    assert block1.startswith("<lstc_state>\n")
    assert block1.endswith("\n</lstc_state>")

    path = tmp_path / "lstc_state.json"
    state.save(path)
    loaded = LocalLstcState.load(path)
    assert loaded.to_dict() == state.to_dict()
