"""OpenCode Go / Zen OpenAI-compatible adapter.

OpenCode Go requires coding clients to identify themselves with a non-generic
User-Agent and send a stable session ID header (`x-opencode-session`) across
turns in the same session.
"""
from __future__ import annotations

import uuid
from typing import Sequence

from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider


class OpenCodeGoProvider(OpenAICompatibleProvider):
    vendor = "opencode-go"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        *,
        session_id: str | None = None,
        vendor: str = "opencode-go",
    ):
        super().__init__(model, api_key, base_url, vendor=vendor)
        self.session_id = session_id or f"ff_{uuid.uuid4().hex}"

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no OpenCode Go API key (set OPENCODE_API_KEY)")
        h = super().headers()
        h["user-agent"] = "Freefall-Windows/0.2"
        h["x-opencode-session"] = self.session_id
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        return super().payload(messages, images, max_tokens)


def create(model: str, config, vendor: str = "opencode-go") -> OpenCodeGoProvider:
    return OpenCodeGoProvider(
        model,
        config.api_key("opencode-go"),
        config.base_url("opencode-go") or "https://opencode.ai/inference/go/openai/v1",
        vendor=vendor,
    )
