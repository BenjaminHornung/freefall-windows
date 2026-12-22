"""Focused 80/20 tests for GroundPointer direct llama-server (/v1/chat/completions) fallback."""
from __future__ import annotations

import asyncio
import base64
import json
import math
from io import BytesIO

import httpx
import pytest
from PIL import Image

from freefall.point.grounder import (
    GroundPointer,
    classify_direct_pace_decision,
    confidence_from_chat_logprobs,
    parse_direct_llama_ground_reply,
)
from freefall.types import Frame

SWATCH = "Click the red color swatch in the Paint color palette"


def _dummy_jpeg(w: int = 1000, h: int = 500) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color=(240, 240, 240)).save(buf, format="JPEG")
    return buf.getvalue()


def _chat_response(
    content: str, tokens: list[tuple[str, float]] | None = None
) -> dict:
    choice: dict = {"message": {"content": content}}
    if tokens is not None:
        choice["logprobs"] = {
            "content": [
                {"token": token, "logprob": logprob} for token, logprob in tokens
            ]
        }
    return {"choices": [choice]}


def _confident_response(content: str, confidence: float) -> dict:
    """Chat response whose coordinate token logprobs yield ``confidence``."""
    return _chat_response(content, [("0", math.log(confidence))])


def _chat_request_image_size(body: dict) -> tuple[int, int]:
    for part in body["messages"][0]["content"]:
        if part.get("type") == "image_url":
            url = part["image_url"]["url"]
            raw = base64.b64decode(url.split(",", 1)[1])
            with Image.open(BytesIO(raw)) as image:
                return image.size
    raise AssertionError("chat request has no image")


class _FakeRing:
    def __init__(self, frame: Frame) -> None:
        self._frame = frame

    def newest(self) -> Frame:
        return self._frame


def _run_direct_point(
    instruction: str,
    chat_responses: list[dict],
    *,
    width: int = 1000,
    height: int = 800,
    native_crop_fn=None,
    guard=None,
) -> tuple[object, list[str], list[dict], list[tuple[int, int]], list]:
    responses = list(chat_responses)
    requests: list[dict] = []
    image_sizes: list[tuple[int, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ground":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            if not responses:
                raise AssertionError("unexpected extra chat-completion call")
            body = json.loads(request.content)
            requests.append(body)
            image_sizes.append(_chat_request_image_size(body))
            return httpx.Response(200, json=responses.pop(0))
        raise AssertionError(f"unexpected path {request.url.path}")

    async def _run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pointer = GroundPointer(
            "http://127.0.0.1:8771", client=client, cache_enabled=True, guard=guard
        )
        frame = Frame(
            t=1.0, width=width, height=height, jpeg=_dummy_jpeg(width, height)
        )
        dispatched: list[str] = []

        async def _dispatch(line: str) -> bool:
            dispatched.append(line)
            return True

        try:
            result = await pointer.point(
                instruction,
                frames=_FakeRing(frame),
                dispatch=_dispatch,
                native_crop_fn=native_crop_fn,
            )
            cache_entries = list(pointer._cache.values())
        finally:
            await pointer.close()
        return result, dispatched, cache_entries

    result, dispatched, cache_entries = asyncio.run(_run())
    return result, dispatched, requests, image_sizes, cache_entries


def test_parse_direct_llama_ground_reply_scales_and_handles_not_found() -> None:
    hit = parse_direct_llama_ground_reply('{"x": 500, "y": 250}', width=1366, height=854)
    assert hit is not None
    assert hit["found"] is True
    assert hit["x"] == 683
    assert hit["y"] == 214

    miss = parse_direct_llama_ground_reply('{"not_found": true}', width=1366, height=854)
    assert miss is not None
    assert miss["found"] is False
    assert miss["reason"] == "not_found"

    assert parse_direct_llama_ground_reply('{"x": 1500, "y": 100}', width=1366, height=854) is None
    assert parse_direct_llama_ground_reply("garbage", width=1366, height=854) is None


def test_confidence_helpers_and_pace_classification() -> None:
    digit_choice = {
        "logprobs": {
            "content": [
                {"token": "535", "logprob": -0.2},
                {"token": "foo", "logprob": -10.0},
                {"token": "53", "logprob": -0.4},
            ]
        }
    }
    assert confidence_from_chat_logprobs(digit_choice) == pytest.approx(math.exp(-0.3))

    all_token_choice = {
        "logprobs": {
            "content": [
                {"token": "abc", "logprob": -0.4},
                {"token": "def", "logprob": -0.6},
            ]
        }
    }
    assert confidence_from_chat_logprobs(all_token_choice) == pytest.approx(math.exp(-0.5))
    clamp_low = {"logprobs": {"content": [{"token": "5", "logprob": -100.0}]}}
    clamp_high = {"logprobs": {"content": [{"token": "5", "logprob": 0.0}]}}
    assert confidence_from_chat_logprobs(clamp_low) == 0.01
    assert confidence_from_chat_logprobs(clamp_high) == 0.99
    assert confidence_from_chat_logprobs({}) is None
    assert confidence_from_chat_logprobs({"logprobs": None}) is None
    assert confidence_from_chat_logprobs({"logprobs": {"content": []}}) is None
    assert (
        confidence_from_chat_logprobs(
            {"logprobs": {"content": [{"token": "5", "logprob": float("nan")}]}}
        )
        is None
    )

    assert classify_direct_pace_decision(0.20, "Click Save", has_logprobs=True) == "refuse"
    assert classify_direct_pace_decision(0.42, "Click Save", has_logprobs=True) == "zoom"
    assert classify_direct_pace_decision(0.55, "Click Save", has_logprobs=True) == "accept"
    assert classify_direct_pace_decision(0.42, "Click Save", has_logprobs=False) == "accept"
    assert (
        classify_direct_pace_decision(
            0.95, SWATCH, has_logprobs=True, width=1000, height=800
        )
        == "zoom"
    )
    assert (
        classify_direct_pace_decision(
            0.95, SWATCH, has_logprobs=True, width=640, height=480
        )
        == "accept"
    )
    assert (
        classify_direct_pace_decision(
            0.95, "Click Save", has_logprobs=True, width=1000, height=800
        )
        == "accept"
    )


def test_post_llama_chat_requests_logprobs_and_uses_coordinate_confidence() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_response(
                '{"x": 500, "y": 250}',
                [
                    ("{\"x\":", math.log(0.05)),
                    ("500", math.log(0.92)),
                    (",", math.log(0.05)),
                    ("250", math.log(0.92)),
                    ("}", math.log(0.05)),
                ],
            ),
        )

    async def _run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pointer = GroundPointer(
            "http://127.0.0.1:8771", client=client, cache_enabled=False
        )
        try:
            return await pointer._post_llama_chat(
                {"instruction": "Click Save", "image_jpeg_b64": "AA=="},
                width=1000,
                height=600,
            )
        finally:
            await pointer.close()

    body, failure = asyncio.run(_run())
    assert failure is None
    assert body is not None
    assert requests[0]["logprobs"] is True
    assert requests[0]["top_logprobs"] == 1
    assert body["confidence"] == pytest.approx(0.92)
    assert body["pace_decision"] == "accept"
    assert (body["x"], body["y"]) == (500, 150)


def test_point_zooms_on_medium_logprob_confidence_and_probes_crop() -> None:
    result, dispatched, requests, image_sizes, cache_entries = _run_direct_point(
        "Click Save",
        [
            _confident_response('{"x": 500, "y": 500}', 0.42),
            _confident_response('{"x": 500, "y": 500}', 0.92),
        ],
    )
    assert result.status == "done"
    assert dispatched == ["click 500 400"]
    assert image_sizes == [(1000, 800), (500, 400)]
    assert len(requests) == 2
    assert all(request["logprobs"] is True for request in requests)
    assert cache_entries
    assert cache_entries[0].timings["cascade_stage"] == "stage1_zoom"
    assert cache_entries[0].confidence == pytest.approx(0.92)


@pytest.mark.parametrize("detail_confidence", [0.92, 0.60])
def test_point_small_swatch_zooms_and_accepts_36px_refinement(
    detail_confidence: float,
) -> None:
    result, dispatched, _, image_sizes, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.95),
            # 400x320 crop at (300, 240): normalized (590, 500) is crop-local
            # (236, 160) -> full (536, 400), a 36px correction from (500, 400).
            _confident_response('{"x": 590, "y": 500}', detail_confidence),
        ],
    )
    assert result.status == "done"
    assert image_sizes == [(1000, 800), (400, 320)]
    assert dispatched == ["click 536 400"]
    assert cache_entries
    assert cache_entries[0].x == 536
    assert cache_entries[0].y == 400
    assert cache_entries[0].timings["cascade_stage"] == "stage1_zoom_refined"
    assert cache_entries[0].timings["cascade_probes"] == 2
    assert cache_entries[0].confidence == pytest.approx(detail_confidence)


def test_point_maps_native_crop_answer_back_to_frame_pixels() -> None:
    requested: list[tuple[int, int, int, int]] = []

    async def native_crop(box: tuple[int, int, int, int]) -> bytes:
        requested.append(box)
        return _dummy_jpeg(768, 480)  # the box at 1920x1200, 1.4x its wire size

    result, dispatched, _, image_sizes, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.95),
            # Native (461, 240) of 768x480 is wire (327.7, 171) of the 546x342
            # box at (410, 256) -> full (738, 427), 55px right of (683, 427).
            _confident_response('{"x": 600, "y": 500}', 0.80),
        ],
        width=1366,
        height=854,
        native_crop_fn=native_crop,
    )
    assert result.status == "done"
    assert requested == [(410, 256, 546, 342)]
    assert image_sizes == [(1366, 854), (768, 480)]
    assert dispatched == ["click 738 427"]
    assert cache_entries[0].timings["cascade_stage"] == "stage1_native_zoom_refined"


async def _no_native_crop(_box) -> bytes | None:
    return None


async def _failing_native_crop(_box) -> bytes | None:
    raise ConnectionError("client gone")


async def _corrupt_native_crop(_box) -> bytes | None:
    return b"not-a-jpeg"


async def _working_native_crop(_box) -> bytes | None:
    return _dummy_jpeg(768, 480)


@pytest.mark.parametrize(
    ("native_crop_fn", "guard"),
    [
        (_no_native_crop, None),
        (_failing_native_crop, None),
        (_corrupt_native_crop, None),
        # The guard only ever approved the wire frame.
        (_working_native_crop, lambda _jpeg: None),
    ],
    ids=["none", "raises", "corrupt", "guarded"],
)
def test_point_falls_back_to_wire_crop_without_usable_native_crop(
    native_crop_fn, guard
) -> None:
    result, dispatched, _, image_sizes, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.95),
            _confident_response('{"x": 500, "y": 500}', 0.92),
        ],
        native_crop_fn=native_crop_fn,
        guard=guard,
    )
    assert result.status == "done"
    assert image_sizes == [(1000, 800), (400, 320)]
    assert dispatched == ["click 500 400"]
    assert cache_entries[0].timings["cascade_stage"] == "stage1_zoom"


@pytest.mark.parametrize(
    ("detail_content", "detail_confidence"),
    [
        ('{"x": 875, "y": 500}', 0.92),
        ('{"x": 590, "y": 500}', 0.40),
    ],
    ids=["150px-jump-high-confidence", "36px-shift-low-confidence"],
)
def test_point_rejects_wild_or_low_confidence_zoom_disagreement(
    detail_content: str, detail_confidence: float
) -> None:
    result, dispatched, requests, image_sizes, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.38),
            _confident_response(detail_content, detail_confidence),
        ],
    )
    assert result.status == "error"
    assert result.detail == "cascade_disagreement"
    assert dispatched == []
    assert len(requests) == 2
    assert image_sizes == [(1000, 800), (400, 320)]
    assert cache_entries == []


def test_point_stage2_not_found_refuses_absent_target_on_normal_stage1() -> None:
    result, dispatched, requests, _, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.48),
            _confident_response('{"not_found": true}', 0.90),
        ],
    )
    assert result.status == "error"
    assert result.detail == "not_found"
    assert dispatched == []
    assert len(requests) == 2
    assert cache_entries == []


def test_point_confident_stage1_falls_back_when_stage2_disagrees() -> None:
    result, dispatched, requests, image_sizes, cache_entries = _run_direct_point(
        SWATCH,
        [
            _confident_response('{"x": 500, "y": 500}', 0.48),
            _confident_response('{"x": 875, "y": 500}', 0.92),
        ],
    )
    assert result.status == "done"
    assert dispatched == ["click 500 400"]
    assert len(requests) == 2
    assert image_sizes == [(1000, 800), (400, 320)]
    assert cache_entries[0].timings["cascade_stage"] == "stage1_zoom_fallback_stage1"


def test_point_never_clicks_a_refused_low_confidence_answer() -> None:
    result, dispatched, requests, _, cache_entries = _run_direct_point(
        "Click Save", [_confident_response('{"x": 500, "y": 500}', 0.24)]
    )
    assert (result.status, result.detail) == ("error", "pace_refused")
    assert dispatched == []
    assert len(requests) == 1
    assert cache_entries == []


def test_point_returns_to_v1_ground_once_when_the_chat_endpoint_is_gone() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/ground":
            return httpx.Response(200, json={"found": True, "x": 250, "y": 300, "confidence": 0.9})
        return httpx.Response(404)

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        gp = GroundPointer("http://127.0.0.1:8771", client=client, cache_enabled=False)
        gp._direct_llama = True  # learned from a llama-server that has since been replaced
        frame = Frame(t=1.0, width=1000, height=600, jpeg=_dummy_jpeg(1000, 600))
        dispatched: list[str] = []

        async def _dispatch(line: str) -> bool:
            dispatched.append(line)
            return True

        for _ in range(2):
            res = await gp.point("Click Save", frames=_FakeRing(frame), dispatch=_dispatch)
            assert res.status == "done"
        assert dispatched == ["click 250 300"] * 2
        assert calls == ["/v1/chat/completions", "/v1/ground", "/v1/ground"]
        await gp.close()

    asyncio.run(_run())


def test_ground_pointer_falls_back_to_llama_server_chat_completions_on_404() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/health":
            return httpx.Response(404)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/ground":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"x": 250, "y": 500}'}}]},
            )
        raise AssertionError(f"unexpected path {request.url.path}")

    async def _run() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        gp = GroundPointer("http://127.0.0.1:8771", client=client, cache_enabled=False)
        frame = Frame(t=1.0, width=1000, height=600, jpeg=_dummy_jpeg(1000, 600))
        dispatched: list[str] = []

        async def _dispatch(line: str) -> bool:
            dispatched.append(line)
            return True

        res = await gp.point("Click Save", frames=_FakeRing(frame), dispatch=_dispatch)
        assert res.status == "done"
        assert res.x == 250
        assert res.y == 300
        assert dispatched == ["click 250 300"]
        assert "/v1/ground" in calls and "/v1/chat/completions" in calls

        # Second call reuses sticky direct-llama flag without another 404 probe.
        calls.clear()
        h = await gp.health()
        assert h["resident"] == "llama-server"
        await gp.close()

    asyncio.run(_run())
