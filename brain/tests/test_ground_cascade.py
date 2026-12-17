"""Focused tests for UI-Zoomer shift-not-clip crop and GroundCascade."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from io import BytesIO

import pytest
from PIL import Image

from freefall.point.ground_cascade import (
    GroundCascade,
    GroundProbe,
    compute_shift_crop,
    crop_to_full,
    full_to_crop,
)
from freefall.point.grounder import GroundPointer


def _jpeg_bytes(width: int = 1000, height: int = 800) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (40, 60, 80)).save(buf, format="JPEG")
    return buf.getvalue()


def test_compute_shift_crop_shifts_without_clipping():
    # Center crop
    assert compute_shift_crop(1000, 800, 500, 400, 0.5) == [250, 200, 500, 400]

    # Top-left corner: shifted to [0, 0], size stays 500x400
    assert compute_shift_crop(1000, 800, 10, 15, 0.5) == [0, 0, 500, 400]

    # Bottom-right corner: shifted inward, size stays 500x400
    assert compute_shift_crop(1000, 800, 995, 795, 0.5) == [500, 400, 500, 400]


def test_crop_coordinate_round_trip():
    box = compute_shift_crop(1000, 800, 900, 700, 0.5)  # [500, 400, 500, 400]
    cx, cy = full_to_crop(912, 734, box)
    assert (cx, cy) == (412, 334)
    assert crop_to_full(cx, cy, box) == (912, 734)


def test_cascade_fast_exit_when_pace_safe():
    secondary_calls = 0

    def primary(instr: str, img: bytes) -> dict:
        return {
            "found": True,
            "x": 300,
            "y": 200,
            "confidence": 0.92,
            "timings": {"pace_entropy": 0.08, "pace_decision_code": 0.0},
            "model": "deixis-0.8b",
        }

    def secondary(instr: str, img: bytes) -> dict:
        nonlocal secondary_calls
        secondary_calls += 1
        return {"found": True, "x": 300, "y": 200, "confidence": 0.99}

    cascade = GroundCascade(primary, secondary)
    res = asyncio.run(cascade.ground("click OK", _jpeg_bytes()))
    assert res.found is True
    assert (res.x, res.y) == (300, 200)
    assert res.stage == "stage1_safe"
    assert res.probes == 1
    assert secondary_calls == 0


def test_cascade_refuses_immediately_on_pace_refused():
    secondary_calls = 0

    def primary(instr: str, img: bytes) -> GroundProbe:
        return GroundProbe(found=False, reason="pace_refused", pace_decision="refuse")

    def secondary(instr: str, img: bytes) -> GroundProbe:
        nonlocal secondary_calls
        secondary_calls += 1
        return GroundProbe(found=True, x=100, y=100, confidence=0.9)

    cascade = GroundCascade(primary, secondary)
    res = asyncio.run(cascade.ground("click Missing", _jpeg_bytes()))
    assert res.found is False
    assert res.stage == "refused"
    assert res.reason == "pace_refused"
    assert secondary_calls == 0


def test_cascade_zoom_agrees_with_50pct_crop():
    calls: list[tuple[int, int]] = []

    def primary(instr: str, img: bytes) -> GroundProbe:
        with Image.open(BytesIO(img)) as im:
            calls.append(im.size)
            if im.size == (1000, 800):
                return GroundProbe(
                    found=True,
                    x=500,
                    y=400,
                    confidence=0.55,
                    pace_decision="zoom",
                    model="deixis-0.8b",
                )
            # Crop box is [250, 200, 500, 400]; return point within 24px of (500, 400)
            return GroundProbe(found=True, x=258, y=206, confidence=0.88, model="deixis-0.8b")

    cascade = GroundCascade(primary, agree_px=24.0)
    res = asyncio.run(cascade.ground("click Apply", _jpeg_bytes()))
    assert res.found is True
    assert (res.x, res.y) == (508, 406)
    assert res.stage == "stage1_zoom"
    assert res.probes == 2
    assert calls == [(1000, 800), (500, 400)]


def test_cascade_escalates_to_stage2_on_disagreement():
    def primary(instr: str, img: bytes) -> GroundProbe:
        with Image.open(BytesIO(img)) as im:
            if im.size == (1000, 800):
                return GroundProbe(
                    found=True, x=500, y=400, confidence=0.5, pace_decision="zoom"
                )
            # Crop disagrees (>24px away from 500, 400 -> full (250+400, 200+300) = (650, 500))
            return GroundProbe(found=True, x=400, y=300, confidence=0.6)

    def secondary(instr: str, img: bytes) -> GroundProbe:
        # Stage 2 agrees with primary's detail crop (650, 500)
        return GroundProbe(found=True, x=655, y=505, confidence=0.91, model="gui-owl-1.5-2b")

    cascade = GroundCascade(primary, secondary, agree_px=24.0)
    res = asyncio.run(cascade.ground("click Settings", _jpeg_bytes()))
    assert res.found is True
    assert (res.x, res.y) == (650, 500)
    assert res.stage == "stage2_owl"
    assert res.probes == 3


def test_cascade_full_disagreement_returns_not_found():
    def primary(instr: str, img: bytes) -> GroundProbe:
        with Image.open(BytesIO(img)) as im:
            if im.size == (1000, 800):
                return GroundProbe(found=True, x=500, y=400, confidence=0.5, pace_decision="zoom")
            return GroundProbe(found=True, x=50, y=50, confidence=0.5)

    def secondary(instr: str, img: bytes) -> GroundProbe:
        with Image.open(BytesIO(img)) as im:
            if im.size == (1000, 800):
                return GroundProbe(found=True, x=800, y=600, confidence=0.5, model="gui-owl-1.5-2b")
            return GroundProbe(found=True, x=10, y=10, confidence=0.5, model="gui-owl-1.5-2b")

    cascade = GroundCascade(primary, secondary, agree_px=24.0)
    res = asyncio.run(cascade.ground("click Ghost", _jpeg_bytes()))
    assert res.found is False
    assert res.stage == "refused"
    assert res.reason == "cascade_disagreement"
    assert res.probes == 4


@dataclass
class _FakeFrame:
    jpeg: bytes
    width: int
    height: int
    meta: dict | None = None


class _FakeFrames:
    def __init__(self, frame: _FakeFrame) -> None:
        self._frame = frame

    def newest(self) -> _FakeFrame:
        return self._frame


class _FakeResponse:
    def __init__(self, body: dict, status_code: int = 200) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict:
        return self._body


def _decode_b64_size(b64_text: str) -> tuple[int, int]:
    with Image.open(BytesIO(base64.b64decode(b64_text))) as im:
        return im.size


def test_ground_pointer_safe_fast_one_probe_exit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", "1")
    pointer = GroundPointer(cache_enabled=False)
    calls: list[dict] = []
    dispatched: list[str] = []

    async def fake_post(payload: dict) -> _FakeResponse:
        calls.append(payload)
        return _FakeResponse(
            {
                "found": True,
                "x": 300,
                "y": 200,
                "confidence": 0.92,
                "timings": {"pace_entropy": 0.08, "pace_decision_code": 0.0, "total_ms": 12.0},
            }
        )

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    pointer._post_json = fake_post  # type: ignore[method-assign]
    frames = _FakeFrames(_FakeFrame(jpeg=_jpeg_bytes(1000, 800), width=1000, height=800))
    res = asyncio.run(pointer.point("click OK", frames=frames, dispatch=dispatch))
    assert res.status == "done"
    assert len(calls) == 1
    assert dispatched == ["click 300 200"]


def test_ground_pointer_zoom_two_probe_confirm_with_refined_coords(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", "1")
    pointer = GroundPointer(cache_enabled=False)
    calls: list[tuple[int, int]] = []
    dispatched: list[str] = []

    async def fake_post(payload: dict) -> _FakeResponse:
        size = _decode_b64_size(payload["image_jpeg_b64"])
        calls.append(size)
        if len(calls) == 1:
            return _FakeResponse(
                {
                    "found": True,
                    "x": 500,
                    "y": 400,
                    "confidence": 0.55,
                    "pace_decision": "zoom",
                    "timings": {"pace_entropy": 0.65, "pace_decision_code": 1.0, "total_ms": 15.0},
                }
            )
        # Crop box for (500, 400) on 1000x800 is [250, 200, 500, 400].
        # Crop-local (258, 206) -> full (508, 406), distance ~10px <= 24px.
        return _FakeResponse(
            {
                "found": True,
                "x": 258,
                "y": 206,
                "confidence": 0.91,
                "timings": {"total_ms": 11.0},
            }
        )

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    pointer._post_json = fake_post  # type: ignore[method-assign]
    frames = _FakeFrames(_FakeFrame(jpeg=_jpeg_bytes(1000, 800), width=1000, height=800))
    res = asyncio.run(pointer.point("click Apply", frames=frames, dispatch=dispatch))
    assert res.status == "done"
    assert calls == [(1000, 800), (500, 400)]
    assert dispatched == ["click 508 406"]
    assert (res.x, res.y) == (508, 406)


def test_ground_pointer_zoom_disagreement_refuses_without_dispatch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", "1")
    pointer = GroundPointer(cache_enabled=False)
    calls = 0
    dispatched: list[str] = []

    async def fake_post(payload: dict) -> _FakeResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeResponse(
                {
                    "found": True,
                    "x": 500,
                    "y": 400,
                    "confidence": 0.52,
                    "timings": {"pace_entropy": 0.72, "pace_decision_code": 1.0},
                }
            )
        # Crop box [250, 200, 500, 400]: (40, 40) -> full (290, 240), far from (500, 400).
        return _FakeResponse({"found": True, "x": 40, "y": 40, "confidence": 0.6})

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    pointer._post_json = fake_post  # type: ignore[method-assign]
    frames = _FakeFrames(_FakeFrame(jpeg=_jpeg_bytes(1000, 800), width=1000, height=800))
    res = asyncio.run(pointer.point("click Ghost", frames=frames, dispatch=dispatch))
    assert res.status == "error"
    assert res.detail == "cascade_disagreement"
    assert calls == 2
    assert dispatched == []


def test_ground_pointer_preserves_pace_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", "1")
    pointer = GroundPointer(cache_enabled=False)
    dispatched: list[str] = []

    async def fake_post(payload: dict) -> _FakeResponse:
        return _FakeResponse(
            {
                "found": False,
                "reason": "pace_refused",
                "confidence": 0.0,
                "timings": {"pace_entropy": 1.32, "pace_decision_code": 2.0},
            }
        )

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    pointer._post_json = fake_post  # type: ignore[method-assign]
    frames = _FakeFrames(_FakeFrame(jpeg=_jpeg_bytes(1000, 800), width=1000, height=800))
    res = asyncio.run(pointer.point("click Missing", frames=frames, dispatch=dispatch))
    assert res.status == "error"
    assert res.detail == "pace_refused"
    assert dispatched == []
