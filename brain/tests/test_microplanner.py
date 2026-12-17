"""Unit tests for the local GBNF-constrained MicroPlannerClient."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.server.microplanner import (
    MicroPlannerClient,
    MicroPlanResult,
    check_microplanner_url,
    extract_allowed_ui_ids,
    format_microplanner_prompt,
    microplanner_from_env,
    validate_microplanner_output,
)

SAMPLE_TREE = "button#e12 'Save'\nedit#e14 'Search'\nui#e15 'Cancel'"


def test_format_prompt_and_extract_allowed_ui_ids() -> None:
    prompt = format_microplanner_prompt(
        "Google Chrome - Docs",
        7,
        "  button#e12 'Save #1'\nedit#e14 'Search'  ",
        "  Click Save  ",
    )
    assert prompt == (
        "[Active Window]: Google Chrome - Docs\n"
        "[ui_epoch]: 7\n"
        "[Compressed A11y Tree]\n"
        "button#e12 'Save #1'\n"
        "edit#e14 'Search'\n"
        "[Task Goal]\n"
        "Click Save"
    )
    assert extract_allowed_ui_ids("button#e12 'Save #1'\nedit#e14 'Search'\nui#e15") == {
        "e12",
        "e14",
        "e15",
    }


def test_validate_valid_grounded_batch_preserves_lines() -> None:
    raw = json.dumps({
        "action": "batch",
        "lines": ["click ui#e12", "wait_settle", 'expect ui:"Save" 1500'],
        "confidence": 0.91,
    })
    res = validate_microplanner_output(raw, a11y_tree=SAMPLE_TREE)
    assert res == MicroPlanResult(
        action="batch",
        lines=["click ui#e12", "wait_settle", 'expect ui:"Save" 1500'],
        confidence=0.91,
        reason="",
        available=True,
        ms=0.0,
    )


def test_validate_hallucinated_ui_id_fails_closed() -> None:
    raw = json.dumps({
        "action": "batch",
        "lines": ["click ui#e12", "click ui#e999"],
        "confidence": 0.95,
    })
    res = validate_microplanner_output(raw, a11y_tree=SAMPLE_TREE)
    assert res.action == "escalate_cloud"
    assert res.lines == []
    assert res.reason == "hallucinated_ui_id:e999"


def test_validate_low_confidence_and_invalid_verb_fail_closed() -> None:
    low_conf = json.dumps({
        "action": "batch",
        "lines": ["click ui#e12"],
        "confidence": 0.42,
    })
    res_low = validate_microplanner_output(low_conf, a11y_tree=SAMPLE_TREE, min_confidence=0.75)
    assert res_low.action == "escalate_cloud"
    assert res_low.lines == []
    assert res_low.reason == "low_confidence"

    bad_verb = json.dumps({
        "action": "batch",
        "lines": ["rm_rf ui#e12"],
        "confidence": 0.99,
    })
    res_verb = validate_microplanner_output(bad_verb, a11y_tree=SAMPLE_TREE)
    assert res_verb.action == "escalate_cloud"
    assert res_verb.lines == []
    assert res_verb.reason == "invalid_dsl_verb:rm_rf"

    malformed = validate_microplanner_output("not-json", a11y_tree=SAMPLE_TREE)
    assert malformed.action == "escalate_cloud"
    assert malformed.reason == "parse_error"


def test_validate_explicit_escalate_cloud_passes_through() -> None:
    raw = json.dumps({
        "action": "escalate_cloud",
        "reason": "destructive_confirmation_needed",
    })
    res = validate_microplanner_output(raw, a11y_tree=SAMPLE_TREE)
    assert res == MicroPlanResult(
        action="escalate_cloud",
        lines=[],
        confidence=0.0,
        reason="destructive_confirmation_needed",
        available=True,
        ms=0.0,
    )


def test_client_plan_sends_grammar_and_handles_fallback_and_errors() -> None:
    async def _run() -> None:
        seen_chat_payloads: list[dict] = []

        def ok_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/v1/chat/completions":
                payload = json.loads(request.content.decode("utf-8"))
                seen_chat_payloads.append(payload)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps({
                                        "action": "batch",
                                        "lines": ["click ui#e12", "wait_settle"],
                                        "confidence": 0.88,
                                    })
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            assert await client.health() is True
            res = await client.plan(
                active_window="Notepad",
                ui_epoch=3,
                a11y_tree=SAMPLE_TREE,
                task_goal="Save document",
            )
            assert res.action == "batch"
            assert res.lines == ["click ui#e12", "wait_settle"]
            assert res.confidence == pytest.approx(0.88)
            assert res.available is True

        assert len(seen_chat_payloads) == 1
        sent = seen_chat_payloads[0]
        assert "root ::= ws (batch-obj | escalate-obj) ws" in sent["grammar"]
        assert sent["temperature"] == 0.0
        assert sent["max_tokens"] == 160
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}
        assert "[Active Window]: Notepad" in sent["messages"][1]["content"]

        # Fallback from 404 /v1/chat/completions -> /completion
        seen_paths: list[str] = []

        def fallback_handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(404)
            if request.url.path == "/completion":
                return httpx.Response(
                    200,
                    json={
                        "content": json.dumps({
                            "action": "batch",
                            "lines": ["click ui#e15"],
                            "confidence": 0.81,
                        })
                    },
                )
            return httpx.Response(500)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fallback_handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            res = await client.plan(
                active_window="Dialog",
                ui_epoch=1,
                a11y_tree=SAMPLE_TREE,
                task_goal="Cancel",
            )
            assert seen_paths == ["/v1/chat/completions", "/completion"]
            assert res.action == "batch"
            assert res.lines == ["click ui#e15"]

        # HTTP 500 -> fail-closed
        def err500_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        async with httpx.AsyncClient(transport=httpx.MockTransport(err500_handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            res = await client.plan(
                active_window="Dialog",
                ui_epoch=1,
                a11y_tree=SAMPLE_TREE,
                task_goal="Cancel",
            )
            assert res.action == "escalate_cloud"
            assert res.available is False
            assert res.reason == "http_500"

        # Timeout -> fail-closed
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            res = await client.plan(
                active_window="Dialog",
                ui_epoch=1,
                a11y_tree=SAMPLE_TREE,
                task_goal="Cancel",
            )
            assert res.action == "escalate_cloud"
            assert res.available is False
            assert res.reason == "timeout"

    asyncio.run(_run())


def test_microplanner_from_env_and_loopback_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FREEFALL_MICROPLANNER_URL", raising=False)
    monkeypatch.delenv("FREEFALL_MICROPLANNER_MIN_CONFIDENCE", raising=False)
    assert microplanner_from_env() is None

    assert check_microplanner_url("http://127.0.0.1:8783/") == "http://127.0.0.1:8783"
    assert check_microplanner_url("http://localhost:8783") == "http://localhost:8783"
    with pytest.raises(ValueError, match="https://"):
        check_microplanner_url("http://10.0.0.5:8783")
    with pytest.raises(ValueError, match="user or password"):
        check_microplanner_url("https://user:pass@127.0.0.1:8783")

    monkeypatch.setenv("FREEFALL_MICROPLANNER_URL", "http://10.0.0.5:8783")
    assert microplanner_from_env() is None

    monkeypatch.setenv("FREEFALL_MICROPLANNER_URL", "http://127.0.0.1:8783")
    monkeypatch.setenv("FREEFALL_MICROPLANNER_MIN_CONFIDENCE", "0.82")
    client = microplanner_from_env()
    assert client is not None
    assert client.url == "http://127.0.0.1:8783"
    assert client.min_confidence == pytest.approx(0.82)
    asyncio.run(client.close())
