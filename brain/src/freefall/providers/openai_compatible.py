"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""
from __future__ import annotations

from typing import AsyncIterator, Sequence

from ..commands import model_space
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": f.data_url()}} for f in images]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream_options": {"include_usage": True},
    }


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(self, model: str, api_key: str | None, base_url: str, vendor: str | None = None):
        if vendor:
            self.vendor = vendor
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()
        # One endpoint, many vendors' models: Gemini models (e.g. OpenRouter's
        # google/gemini-*) point on a 0-1000 grid, the rest in pixels.
        self.coordinate_space = model_space(model)

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        return build_payload(self.model, messages, images, max_tokens)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        self.timing = StreamTiming()
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=self.payload(messages, images, max_tokens),
            timing=self.timing,
            base_url=self.base_url,
        ):
            if "error" in ev:
                err = ev["error"]
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
                raise ProviderError(f"{self.vendor} error: {msg[:200]}")
            for choice in ev.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    self.timing.mark_token()
                    yield text
            usage = ev.get("usage")
            if usage:
                self.timing.input_tokens = usage.get("prompt_tokens")
                self.timing.output_tokens = usage.get("completion_tokens")
        self.timing.mark_done()


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    return OpenAICompatibleProvider(model, config.api_key(key_vendor), config.base_url(vendor), vendor=vendor)
