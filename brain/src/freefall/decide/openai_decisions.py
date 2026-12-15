"""One Decisions request per shared observation."""

import os
from time import perf_counter

import httpx

from ..providers._http import client
from ..providers.openai_responses import image_part
from .structured import answers, levels, validate


def question(q):
    item = {"name": q.name, "type": q.kind, "instructions": q.instructions}
    if q.kind == "choice":
        item["choices"] = [{"value": option} for option in q.options]
    elif q.kind == "score":
        item["levels"] = [
            {"label": str(i), "description": label} for i, label in enumerate(levels(q))
        ]
    return item


class OpenAIDecisions:
    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        name: str | None = None,
        key_env: str = "OPENAI_API_KEY",
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model or "gpt-6-luna"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.name = name or f"openai:{self.model}"
        self.key_env = key_env
        self.extra_headers = dict(extra_headers or {})

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        parts = [{"type": "input_text", "text": text}] if text else []
        if state is not None:
            parts.append({"type": "input_json", "data": state})
        parts.extend(image_part(frame) for frame in images)
        body = {
            "model": self.model,
            "input": [{"role": "user", "content": parts}],
            "questions": [question(q) for q in questions],
        }
        key = self.api_key or os.environ[self.key_env]
        headers = {"Authorization": f"Bearer {key}", **self.extra_headers}
        # Pooled per base URL: risk, step_done and replan questions reuse one
        # warm TLS connection instead of a fresh handshake per call.
        response = await client(self.base_url).post(
            f"{self.base_url}/decisions",
            json=body,
            headers=headers,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
        response.raise_for_status()
        return answers(questions, response.json()["answers"], self.name, start)


def create(model, config):
    raw = (model or "").strip()
    if raw.startswith("openrouter:") or "/" in raw:
        or_model = raw.removeprefix("openrouter:").strip()
        if not or_model:
            raise ValueError("openrouter decision spec needs a model id, e.g. decisions:openrouter:cloudflare/clef-flash")
        return OpenAIDecisions(
            model=or_model,
            api_key=config.api_key("openrouter"),
            base_url=config.base_url("openrouter") or "https://openrouter.ai/api/v1",
            name=f"decisions:openrouter:{or_model}",
            key_env="OPENROUTER_API_KEY",
            extra_headers={"x-title": "Freefall"},
        )
    if raw and raw != "gpt-6-luna":
        raise ValueError("Decisions requires gpt-6-luna or openrouter:<model>")
    return OpenAIDecisions(
        model="gpt-6-luna",
        api_key=config.api_key("openai"),
        base_url=config.base_url("openai") or "https://api.openai.com/v1",
        name="openai:gpt-6-luna",
        key_env="OPENAI_API_KEY",
    )
