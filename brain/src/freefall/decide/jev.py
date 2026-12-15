"""Opt-in TypeSafe System One adapter. No network access until decide()."""

import base64
import os
from time import perf_counter
from uuid import uuid4

import httpx

from .structured import answers, levels, validate


class JevDecider:
    def __init__(
        self, model="jev-latest", *, api_key=None, base_url="https://api.typesafe.ai/v1"
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.name = f"typesafe:{model}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        key = self.api_key or os.environ["TYPESAFE_API_KEY"]
        start = perf_counter()
        items = {}
        for q in questions:
            item = {"instructions": q.instructions, "type": q.kind}
            if q.kind == "predicate":
                item["type"] = "noul"
            elif q.kind == "choice":
                item["criteria"] = {option: option for option in q.options}
            else:
                item["criteria"] = levels(q)
            items[q.name] = item
        evidence = {"text": text, "context": state or {}}
        body = {"model": self.model, "state": evidence, "questions": items}
        if images:
            assets = {
                str(uuid4()): {
                    "type": "image",
                    "format": "jpg",
                    "data_base64": base64.b64encode(f.jpeg).decode("ascii"),
                }
                for f in images
            }
            evidence["frames"] = list(assets)
            body["assets"] = assets
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.base_url}/systemone",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
            )
            response.raise_for_status()
            rows = []
            for name, row in response.json()["answers"].items():
                if row["type"] == "noul":
                    row = {"type": "predicate", "probability": row["noul"]}
                rows.append(dict(row, name=name))
            return answers(questions, rows, self.name, start)


def create(model, config):
    return JevDecider(
        model or "jev-latest",
        api_key=config.api_key("typesafe"),
        base_url=config.base_url("typesafe") or "https://api.typesafe.ai/v1",
    )
