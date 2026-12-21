"""Focused 80/20 tests for GroundPointer direct llama-server (/v1/chat/completions) fallback."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

import httpx
from PIL import Image

from freefall.point.grounder import GroundPointer, parse_direct_llama_ground_reply
from freefall.types import Frame


def _dummy_jpeg(w: int = 1000, h: int = 500) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color=(240, 240, 240)).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeRing:
    def __init__(self, frame: Frame) -> None:
        self._frame = frame

    def newest(self) -> Frame:
        return self._frame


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
