"""DeepSeek official API adapter (Chat Completions with Vision + thinking toggle).

Supports `deepseek:deepseek-flash` (DeepSeek-V4.1-Flash-1214 with native vision,
computer use, and parallel tool calls) and `deepseek:deepseek-v4-pro`.
Defaults to non-thinking mode (`FREEFALL_DEEPSEEK_THINKING=off`) for low-latency
UI control loops unless explicitly enabled (`on`).
"""
from __future__ import annotations

from typing import Sequence

from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider


class DeepSeekProvider(OpenAICompatibleProvider):
    vendor = "deepseek"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        *,
        thinking: str = "off",
    ):
        super().__init__(model, api_key, base_url, vendor="deepseek")
        self.thinking = (thinking or "off").strip().lower()

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no DeepSeek API key (set DEEPSEEK_API_KEY)")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        if self.thinking in {"off", "false", "0", "disabled", "no"}:
            p["thinking"] = {"type": "disabled"}
        elif self.thinking in {"on", "true", "1", "enabled", "yes"}:
            p["thinking"] = {"type": "enabled"}
        return p


def create(model: str, config) -> DeepSeekProvider:
    return DeepSeekProvider(
        model,
        config.api_key("deepseek"),
        config.base_url("deepseek") or "https://api.deepseek.com",
        thinking=getattr(config, "deepseek_thinking", "off"),
    )
