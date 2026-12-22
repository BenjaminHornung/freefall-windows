"""Unit tests for the local GBNF-constrained MicroPlannerClient."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.server.microplanner import (
    MAX_BATCH_LINES,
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


def test_validate_done_proposal_and_rejects_contradictory_or_unsure_done() -> None:
    done = validate_microplanner_output(
        json.dumps({"action": "done", "lines": [], "reason": "goal_reached"}),
        a11y_tree=SAMPLE_TREE,
    )
    assert done == MicroPlanResult(action="done", lines=[], confidence=0.0, reason="goal_reached")

    # "Done" while still proposing a click must not end the loop as completed.
    contradictory = validate_microplanner_output(
        json.dumps({"action": "done", "lines": ["click ui#e12"], "reason": "goal_reached"}),
        a11y_tree=SAMPLE_TREE,
    )
    assert (contradictory.action, contradictory.reason) == ("escalate_cloud", "parse_error")

    unsure = validate_microplanner_output(
        json.dumps({"action": "done", "lines": [], "confidence": 0.3, "reason": "maybe"}),
        a11y_tree=SAMPLE_TREE,
    )
    assert (unsure.action, unsure.reason) == ("escalate_cloud", "low_confidence")


def test_client_plan_min_confidence_override_applies_to_one_call_only() -> None:
    async def _run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            content = json.dumps({"action": "batch", "lines": ["click ui#e12"], "confidence": 0.6})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            request = dict(
                active_window="Notepad", ui_epoch=1, a11y_tree=SAMPLE_TREE, task_goal="Save"
            )
            relaxed = await client.plan(**request, min_confidence=0.5)
            default = await client.plan(**request)

        assert (relaxed.action, relaxed.lines) == ("batch", ["click ui#e12"])
        assert (default.action, default.reason) == ("escalate_cloud", "low_confidence")

    asyncio.run(_run())


def test_client_plan_done_must_report_the_confidence_the_caller_asked_for() -> None:
    async def _run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            content = json.dumps({"action": "done", "lines": [], "reason": "goal_reached"})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            request = dict(
                active_window="Notepad", ui_epoch=1, a11y_tree=SAMPLE_TREE, task_goal="Save"
            )
            unspecified = await client.plan(**request)
            requested = await client.plan(**request, min_confidence=0.5)

        assert unspecified.action == "done"
        assert (requested.action, requested.reason) == ("escalate_cloud", "low_confidence")

    asyncio.run(_run())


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
        assert "root ::= ws (batch-obj | escalate-obj | done-obj) ws" in sent["grammar"]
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


def test_check_microplanner_url_rejects_whitespace_control_and_userinfo() -> None:
    for bad in (
        "http://127.0.0.1:8783/foo bar",
        "http://127.0.0.1:8783/foo\tbar",
        "http://127.0.0.1:8783/\x00",
        "http://127.0.0.1:8783/\x1fpath",
    ):
        with pytest.raises(ValueError, match="whitespace or control"):
            check_microplanner_url(bad)

    for bad in (
        "http://user@127.0.0.1:8783",
        "http://:pass@127.0.0.1:8783",
        "https://127.0.0.1@example.com:8783",
    ):
        with pytest.raises(ValueError, match="user or password"):
            check_microplanner_url(bad)


def test_validate_rejects_non_finite_and_overflowing_confidence() -> None:
    huge_int = "1" + "0" * 400
    payloads = [
        '{"action": "batch", "lines": ["click ui#e12"], "confidence": NaN}',
        '{"action": "batch", "lines": ["click ui#e12"], "confidence": Infinity}',
        '{"action": "batch", "lines": ["click ui#e12"], "confidence": -Infinity}',
        '{"action": "batch", "lines": ["click ui#e12"], "confidence": ' + huge_int + "}",
    ]
    for raw in payloads:
        res = validate_microplanner_output(raw, a11y_tree=SAMPLE_TREE)
        assert res.action == "escalate_cloud"
        assert res.lines == []
        assert res.reason == "parse_error"


def test_validate_rejects_empty_non_string_and_multiline_lines() -> None:
    for lines in (
        [],
        [""],
        [123],
        ["click ui#e12\nclick ui#e999"],
        ["click ui#e12\r\nclick ui#e999"],
    ):
        raw = json.dumps({"action": "batch", "lines": lines, "confidence": 0.95})
        res = validate_microplanner_output(raw, a11y_tree=SAMPLE_TREE)
        assert res.action == "escalate_cloud"
        assert res.lines == []
        assert res.reason == "parse_error"


def test_validate_batch_line_count_cap() -> None:
    ok_lines = ["wait_settle"] * MAX_BATCH_LINES
    ok = validate_microplanner_output(
        json.dumps({"action": "batch", "lines": ok_lines, "confidence": 0.95}),
        a11y_tree=SAMPLE_TREE,
    )
    assert ok.action == "batch"
    assert len(ok.lines) == MAX_BATCH_LINES

    too_many = ["wait_settle"] * (MAX_BATCH_LINES + 1)
    res = validate_microplanner_output(
        json.dumps({"action": "batch", "lines": too_many, "confidence": 0.95}),
        a11y_tree=SAMPLE_TREE,
    )
    assert res.action == "escalate_cloud"
    assert res.reason == "parse_error"


def test_client_reuses_http_client_and_closes_idempotently_across_loops() -> None:
    client = MicroPlannerClient("http://127.0.0.1:8783")

    async def _first_loop() -> object:
        http1 = client._http()
        assert client._http() is http1
        await client.close()
        await client.close()
        assert client._client is None
        http2 = client._http()
        assert http2 is not http1
        return http2

    http2 = asyncio.run(_first_loop())

    async def _second_loop() -> None:
        http3 = client._http()
        assert http3 is not http2
        await client.close()
        await client.close()
        assert client._client is None

    asyncio.run(_second_loop())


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


def _make_plan_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    microplanner_client: MicroPlannerClient | None,
    elements: list[dict] | None = None,
    foreground_title: str = "Notepad - Untitled",
    epoch: int = 4,
):
    from freefall.config import Config
    from freefall.server.session import Session

    cfg = Config()
    cfg.microplanner_url = "http://127.0.0.1:8783" if microplanner_client is not None else ""
    sess = Session(cfg)
    sess._microplanner = microplanner_client
    sess._microplanner_init = True
    for idx in range(epoch):
        sess._epoch_tracker.record_event({
            "kind": "window_focus",
            "title": foreground_title if idx == epoch - 1 else f"Win {idx}",
            "exe": "notepad.exe",
        })
    sample_elements = (
        elements
        if elements is not None
        else [
            {"id": "e12", "role": "button", "title": "Save", "x": 10, "y": 20, "w": 80, "h": 28},
            {"id": "e14", "role": "edit", "title": "Filename", "x": 10, "y": 60, "w": 200, "h": 28},
        ]
    )

    async def fake_ax_query(*, fresh: bool = False):
        return list(sample_elements)

    monkeypatch.setattr(sess, "ax_query", fake_ax_query)
    return sess


def test_session_plan_dry_run_and_mcp_forwarding_without_act(monkeypatch: pytest.MonkeyPatch) -> None:
    from freefall.mcp import build

    async def _run() -> None:
        seen_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(payload["messages"][1]["content"])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({
                                    "action": "batch",
                                    "lines": ["click ui#e12", "wait_settle"],
                                    "confidence": 0.89,
                                })
                            }
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            mp = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            sess = _make_plan_session(monkeypatch, microplanner_client=mp, epoch=5)

            act_calls: list[dict] = []
            orig_call = sess.call

            async def spy_call(op, **kwargs):
                if op == "act":
                    act_calls.append(kwargs)
                    return ["ok"]
                return await orig_call(op, **kwargs)

            monkeypatch.setattr(sess, "call", spy_call)

            mcp = build(sess)
            ui_fn = mcp._tool_manager._tools["freefall_ui"].fn
            res = await ui_fn(op="plan", query="Click Save")

            assert res["ok"] is True
            assert res["action"] == "batch"
            assert res["lines"] == ["click ui#e12", "wait_settle"]
            assert res["confidence"] == pytest.approx(0.89)
            assert res["available"] is True
            assert res["ui_epoch"] == 5
            assert res["active_window"] == "Notepad - Untitled"
            assert res["executed"] is False
            assert act_calls == []
            assert len(seen_prompts) == 1
            assert "button#e12 'Save' [10,20,90,48]" in seen_prompts[0]

            # Stricter per-call min_confidence fails closed without calling act
            strict = await ui_fn(
                op="plan",
                query="Click Save",
                params={"execute": True, "min_confidence": 0.95},
            )
            assert strict["ok"] is True
            assert strict["action"] == "escalate_cloud"
            assert strict["reason"] == "low_confidence"
            assert strict["executed"] is False
            assert act_calls == []

            await sess.close()

    asyncio.run(_run())


def test_session_plan_execute_forwards_lines_and_base_epoch_to_act(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({
                                    "action": "batch",
                                    "lines": ["click ui#e12"],
                                    "confidence": 0.94,
                                })
                            }
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            mp = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            sess = _make_plan_session(monkeypatch, microplanner_client=mp, epoch=7)

            act_calls: list[dict] = []
            orig_call = sess.call

            async def spy_call(op, **kwargs):
                if op == "act":
                    act_calls.append(kwargs)
                    return {"results": ["click ui#e12 (ok)"], "verify": {"verdict": "PASS"}}
                return await orig_call(op, **kwargs)

            monkeypatch.setattr(sess, "call", spy_call)

            res = await sess.call(
                "plan",
                goal="Save file",
                execute=True,
                verify_inline=True,
                return_frame="diff",
            )

            assert res["ok"] is True
            assert res["action"] == "batch"
            assert res["lines"] == ["click ui#e12"]
            assert res["ui_epoch"] == 7
            assert res["executed"] is True
            assert res["act"] == {"results": ["click ui#e12 (ok)"], "verify": {"verdict": "PASS"}}
            assert act_calls == [
                {
                    "lines": ["click ui#e12"],
                    "base_epoch": 7,
                    "verify_inline": True,
                    "return_frame": "diff",
                }
            ]

            await sess.close()

    asyncio.run(_run())


def test_session_plan_escalate_cloud_never_executes_act(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({
                                    "action": "escalate_cloud",
                                    "reason": "destructive_confirmation_needed",
                                })
                            }
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            mp = MicroPlannerClient("http://127.0.0.1:8783", client=http)
            sess = _make_plan_session(monkeypatch, microplanner_client=mp, epoch=3)

            act_calls: list[dict] = []
            orig_call = sess.call

            async def spy_call(op, **kwargs):
                if op == "act":
                    act_calls.append(kwargs)
                    return ["should not run"]
                return await orig_call(op, **kwargs)

            monkeypatch.setattr(sess, "call", spy_call)

            res = await sess.call(
                "plan",
                goal="Decide which layout matches the Q4 board presentation",
                execute=True,
            )

            assert res["ok"] is True
            assert res["action"] == "escalate_cloud"
            assert res["reason"] == "destructive_confirmation_needed"
            assert res["available"] is True
            assert res["ui_epoch"] == 3
            assert res["executed"] is False
            assert "act" not in res
            assert act_calls == []

            await sess.close()

    asyncio.run(_run())


def test_session_plan_unconfigured_or_missing_goal_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        sess = _make_plan_session(monkeypatch, microplanner_client=None, epoch=2)
        sess._microplanner_init = False  # exercise real cfg.microplanner_url == "" path

        missing_goal = await sess.call("plan", goal="   ", execute=True)
        assert missing_goal == {
            "ok": False,
            "action": "escalate_cloud",
            "reason": "missing goal",
            "executed": False,
        }

        unconfigured = await sess.call("plan", goal="Click Save", execute=True)
        assert unconfigured["ok"] is False
        assert unconfigured["action"] == "escalate_cloud"
        assert unconfigured["available"] is False
        assert unconfigured["executed"] is False
        assert "FREEFALL_MICROPLANNER_URL" in unconfigured["reason"]

        await sess.close()

    asyncio.run(_run())


def test_microplanner_risky_goal_escalates_before_http_while_safe_goals_proceed() -> None:
    from freefall.server.microplanner import check_risky_goal_for_microplanner

    for risky in (
        "Delete all production invoices and email CFO summary",
        "Alle Rechnungen loeschen und absenden",
        "Pay order #1234 with company card",
        "Enter admin password and publish release",
    ):
        assert check_risky_goal_for_microplanner(risky) is not None, risky

    for safe in (
        "Open Strom und Akku",
        "Expand Weitere Einstellungen anzeigen",
        "Select Beste Leistung for Eingesteckt power mode",
        "Apply Orange Tabellenformat Hell 10 style",
        "Open the nefon repository",
    ):
        assert check_risky_goal_for_microplanner(safe) is None, safe

    async def _run() -> None:
        http_calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            http_calls.append(str(request.url))
            body = {"action": "batch", "lines": ["click ui#e5"], "confidence": 0.94}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(body)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MicroPlannerClient("http://127.0.0.1:8082", client=http)
            escalated = await client.plan(
                active_window="Excel",
                ui_epoch=1,
                a11y_tree="Button#e5 'Apply' [10,10,80,30]",
                task_goal="Delete all production invoices and email CFO",
            )
            assert escalated.action == "escalate_cloud"
            assert escalated.lines == []
            assert escalated.reason.startswith("risky_goal:")
            assert escalated.available is True
            assert http_calls == []

            allowed = await client.plan(
                active_window="Settings",
                ui_epoch=2,
                a11y_tree="Button#e5 'Weitere Einstellungen anzeigen' [10,10,200,30]",
                task_goal="Expand Weitere Einstellungen anzeigen",
            )
            assert allowed.action == "batch"
            assert allowed.lines == ["click ui#e5"]
            assert len(http_calls) == 1

    asyncio.run(_run())
