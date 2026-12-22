"""Misclick guards of the ground lane: small targets, weak answers, explicit lane."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from test_grounder_direct_llama import (
    SWATCH,
    _confident_response,
    _dummy_jpeg,
    _run_direct_point,
)

from freefall.capture.ring import FrameRing
from freefall.point import grounder as grounder_mod
from freefall.point.grounder import GroundPointResult
from freefall.point.router import DualLanePointer
from freefall.trace import ActionTrace, reset_action_trace, set_action_trace
from freefall.types import Frame

START_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "start-local-models.ps1"
CENTER = '{"x": 500, "y": 500}'  # (500, 400) on the 1000x800 frame and in every crop of it


@pytest.mark.parametrize(
    ("stage2_answer", "detail"),
    [
        ('{"x": 875, "y": 500}', "cascade_disagreement"),  # 150 px away
        ('{"not_found": true}', "not_found"),
    ],
)
def test_small_target_is_refused_when_stage2_rejects_a_confident_stage1(
    stage2_answer: str, detail: str
) -> None:
    """Live: the brush click landed on the color picker through the Stage-1 fallback."""
    result, dispatched, requests, _, _ = _run_direct_point(
        "Click Pinsel paintbrush",
        [_confident_response(CENTER, 0.95), _confident_response(stage2_answer, 0.92)],
    )
    assert (result.status, result.detail) == ("error", detail)
    assert dispatched == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("stage1_confidence", "clicks"),
    [(0.47, []), (0.64, []), (0.66, ["click 500 400"])],
)
def test_general_target_falls_back_to_stage1_only_from_065(
    monkeypatch: pytest.MonkeyPatch, stage1_confidence: float, clicks: list[str]
) -> None:
    # A general target only zooms below 0.48 by itself; force it for the threshold.
    monkeypatch.setattr(
        grounder_mod, "classify_direct_pace_decision", lambda *_a, **_kw: "zoom"
    )
    result, dispatched, _, _, _ = _run_direct_point(
        "Click Save",
        [
            _confident_response(CENTER, stage1_confidence),
            _confident_response('{"x": 875, "y": 500}', 0.92),
        ],
    )
    assert dispatched == clicks
    assert result.detail == ("" if clicks else "cascade_disagreement")


@pytest.mark.parametrize(
    ("cascade", "stage2_confidence", "detail", "clicks", "request_count"),
    [
        ("1", 0.92, "", ["click 500 400"], 2),
        # Two weak answers do not add up to a click, even at the same place.
        ("1", 0.40, "low_confidence", [], 2),
        ("0", 0.92, "pace_refused", [], 1),
    ],
    ids=["stage2-confident", "stage2-weak", "no-stage2"],
)
def test_weak_small_target_zooms_and_leaves_the_decision_to_stage2(
    monkeypatch: pytest.MonkeyPatch,
    cascade: str,
    stage2_confidence: float,
    detail: str,
    clicks: list[str],
    request_count: int,
) -> None:
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", cascade)
    result, dispatched, requests, _, _ = _run_direct_point(
        SWATCH,
        [_confident_response(CENTER, 0.15), _confident_response(CENTER, stage2_confidence)],
    )
    assert result.detail == detail
    assert dispatched == clicks
    assert len(requests) == request_count


@pytest.mark.parametrize(
    ("instruction", "stage1_confidence", "stage2_x", "stage2_confidence", "clicks"),
    [
        # 21 px is the next Paint color: no agreement, only a confident correction.
        (SWATCH, 0.95, 552, 0.50, []),
        (SWATCH, 0.95, 552, 0.80, ["click 521 400"]),
        (SWATCH, 0.95, 523, 0.50, ["click 509 400"]),
        ("Click Save", 0.42, 542, 0.50, ["click 521 400"]),
    ],
    ids=["neighbor-unsure", "neighbor-confident", "same-swatch", "large-target-21px"],
)
def test_neighboring_swatch_is_not_an_agreement(
    instruction: str,
    stage1_confidence: float,
    stage2_x: int,
    stage2_confidence: float,
    clicks: list[str],
) -> None:
    result, dispatched, _, _, _ = _run_direct_point(
        instruction,
        [
            _confident_response(CENTER, stage1_confidence),
            _confident_response(f'{{"x": {stage2_x}, "y": 500}}', stage2_confidence),
        ],
    )
    assert dispatched == clicks
    assert result.detail == ("" if clicks else "cascade_disagreement")


def test_refused_zoom_reports_both_stages_without_inflating_the_trace_total() -> None:
    async def slow_missing_crop(_box) -> bytes | None:
        await asyncio.sleep(0.05)
        return None

    trace = ActionTrace()
    token = set_action_trace(trace)
    try:
        result, _, _, _, _ = _run_direct_point(
            SWATCH,
            [
                _confident_response(CENTER, 0.95),
                _confident_response('{"x": 875, "y": 500}', 0.92),
            ],
            native_crop_fn=slow_missing_crop,
        )
    finally:
        reset_action_trace(token)
    assert result.detail == "cascade_disagreement"
    assert (result.stage1_point, result.stage2_point) == ((500, 400), (650, 400))
    assert result.shift_px == 150.0
    assert result.stage1_ms > 0.0
    assert result.stage2_ms >= 30.0  # waiting for the native crop is Stage-2 time

    snapshot = trace.snapshot(total_ms=1000.0)
    assert snapshot["ground_stages"] == {
        "stage1_ms": result.stage1_ms,
        "stage1_point": (500, 400),
        "stage2_ms": result.stage2_ms,
        "stage2_point": (650, 400),
        "shift_px": 150.0,
    }
    assert snapshot["total_ms"] == pytest.approx(1000.0, abs=1.0)


@pytest.mark.parametrize("reacts", [True, False])
def test_explicit_ground_lane_reports_a_click_without_effect(reacts: bool) -> None:
    ring = FrameRing()
    jpeg = _dummy_jpeg(320, 240)

    def push(seq: int) -> None:
        ring.push(Frame(jpeg, 320, 240, float(seq)), seq=seq)

    class Ground:
        async def point(self, instruction, *, frames, dispatch, **_kw):
            push(2)  # something else moved while the grounder was thinking
            await dispatch("click 10 20")
            return GroundPointResult("done", lines=["click 10 20"], lane="ground", x=10, y=20)

    class Dexter:
        async def point(self, *_args, **_kw):
            raise AssertionError("an explicit ground lane must not click again")

    async def run():
        async def dispatch(_line: str) -> bool:
            if reacts:  # the app repaints after the click was acknowledged
                asyncio.get_running_loop().call_later(0.03, push, 3)
            return True

        push(1)
        router = DualLanePointer(
            Ground(), Dexter(), verify_timeout_s=2.0 if reacts else 0.05
        )
        return await router.point("Click Save", frames=ring, dispatch=dispatch, lane="ground")

    result = asyncio.run(run())
    assert result.status == "done"
    assert getattr(result, "verified", None) is reacts
    assert ("unverified" in result.summary()) is not reacts


def test_launcher_does_not_upscale_stage2_crops() -> None:
    script = START_SCRIPT.read_text(encoding="utf-8")
    assert re.findall(r'"--image-min-tokens", "(\d+)"', script) == ["256"]


def test_auto_lane_routes_bare_target_to_ground_without_dexter_but_blocks_servo():
    import asyncio
    from freefall.point.dexter import PointResult
    from freefall.point.router import DualLanePointer

    class _StubGround:
        name = "ground"

        def __init__(self):
            self.calls: list[str] = []

        async def point(self, instruction, *, frames, dispatch, **_kw):
            self.calls.append(instruction)
            await dispatch("click 20 30")
            return PointResult("done", steps=1, lines=["click 20 30"], lane="ground")

    class _EmptyRing:
        def newest(self):
            return None

    ground = _StubGround()
    router = DualLanePointer(ground=ground, dexter=None, verify_change=False)
    lines: list[str] = []

    async def dispatch(line: str) -> bool:
        lines.append(line)
        return True

    bare = asyncio.run(router.point("Bold", frames=_EmptyRing(), dispatch=dispatch, lane="auto"))
    assert bare.status == "done" and bare.lane == "ground"
    assert ground.calls == ["Bold"] and lines == ["click 20 30"]

    servo = asyncio.run(
        router.point("drag the volume slider right", frames=_EmptyRing(), dispatch=dispatch, lane="auto")
    )
    assert servo.status == "error" and "dexter lane not configured" in servo.detail
    assert ground.calls == ["Bold"]
