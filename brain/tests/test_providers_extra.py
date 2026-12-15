"""Tests for DeepSeek, OpenCode Go, and OpenRouter multimodal decision adapters."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from freefall.cli import _vendor_has_key
from freefall.config import Config, load_config
from freefall.decide import get_decider
from freefall.decide.base import Question
from freefall.providers import get_provider
from freefall.providers.base import Frame, Message, ProviderError

FRAME = Frame(b"\xff\xd8\xff\xd9", 2, 1, 0)


def test_deepseek_provider_payload_and_headers(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    cfg = load_config("/nonexistent.toml")
    p = get_provider("deepseek:deepseek-flash", cfg)
    assert p.name == "deepseek:deepseek-flash"
    assert p.base_url == "https://api.deepseek.com"
    assert p.headers()["authorization"] == "Bearer ds-test-key"

    payload_off = p.payload([Message("user", "click")], [FRAME], 400)
    assert payload_off["thinking"] == {"type": "disabled"}
    assert payload_off["messages"][0]["content"][0]["type"] == "image_url"

    monkeypatch.setenv("FREEFALL_DEEPSEEK_THINKING", "on")
    cfg_on = load_config("/nonexistent.toml")
    p_on = get_provider("deepseek:deepseek-flash", cfg_on)
    payload_on = p_on.payload([Message("user", "click")], [], 400)
    assert payload_on["thinking"] == {"type": "enabled"}


def test_deepseek_missing_key_raises(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    p = get_provider("deepseek:deepseek-flash", Config())
    with pytest.raises(ProviderError, match="DEEPSEEK_API_KEY"):
        p.headers()


def test_opencode_go_headers_and_stable_session(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-test-key")
    p = get_provider("opencode-go:deepseek-v4.1-flash", Config())
    assert p.base_url == "https://opencode.ai/inference/go/openai/v1"
    h1 = p.headers()
    h2 = p.headers()
    assert h1["authorization"] == "Bearer oc-test-key"
    assert h1["user-agent"].startswith("Freefall-Windows/")
    assert h1["x-opencode-session"].startswith("ff_")
    assert h1["x-opencode-session"] == h2["x-opencode-session"]


def test_openrouter_multimodal_decisions(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    cfg = Config(decider="decisions:openrouter:cloudflare/clef-flash")
    assert _vendor_has_key(cfg, cfg.decider)
    d = get_decider(cfg.decider, cfg)
    assert d.name == "decisions:openrouter:cloudflare/clef-flash"

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={"answers": [{"name": "done", "type": "predicate", "probability": 0.91}]},
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("freefall.decide.openai_decisions.client", return_value=client):
            return await d.decide([Question("done", "predicate", "Finished?")], text="check", images=[FRAME])

    ans = asyncio.run(run())
    assert ans[0].probability == pytest.approx(0.91)
    assert seen[0].url == httpx.URL("https://openrouter.ai/api/v1/decisions")
    body = json.loads(seen[0].content)
    assert body["model"] == "cloudflare/clef-flash"
    assert body["input"][0]["content"][1]["type"] == "input_image"


def test_vendor_has_key_for_new_specs(monkeypatch):
    for env in ("DEEPSEEK_API_KEY", "OPENCODE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    cfg = Config()
    assert not _vendor_has_key(cfg, "deepseek:deepseek-flash")
    assert not _vendor_has_key(cfg, "opencode-go:deepseek-v4.1-flash")
    assert not _vendor_has_key(cfg, "decisions:openrouter:perplexity/pplx-decider-v1.1-27b")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    monkeypatch.setenv("OPENCODE_API_KEY", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert _vendor_has_key(cfg, "deepseek:deepseek-flash")
    assert _vendor_has_key(cfg, "opencode:deepseek-v4.1-flash")
    assert _vendor_has_key(cfg, "openrouter-decisions:perplexity/pplx-decider-v1.1-27b")
