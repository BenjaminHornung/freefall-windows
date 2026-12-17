"""Security and reliability hardening for the Browser CDP fast channel.

Covers navigation URL validation (dangerous scheme rejection), loopback-only
cleartext CDP endpoints, one-shot retries after transient navigation errors,
and bounded DOM/A11y snapshot compaction.
"""

import asyncio

import pytest

from freefall.browser import CdpBrowser, validate_cdp_url, validate_navigation_url
from freefall.browser import cdp as cdp_module


def test_validate_navigation_url_accepts_safe_targets():
    assert validate_navigation_url("https://example.com") == "https://example.com"
    assert (
        validate_navigation_url("http://127.0.0.1:8080/page?q=1#section")
        == "http://127.0.0.1:8080/page?q=1#section"
    )
    assert validate_navigation_url("about:blank") == "about:blank"
    assert validate_navigation_url("  ABOUT:BLANK  ") == "about:blank"
    assert validate_navigation_url("example.com/docs") == "https://example.com/docs"


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "file:///C:/Windows/win.ini",
        "data:text/html,<script>alert(1)</script>",
        "chrome://settings",
        "edge://settings",
        "vbscript:msgbox(1)",
    ],
)
def test_validate_navigation_url_rejects_dangerous_schemes(url):
    with pytest.raises(ValueError, match="blocked navigation URL scheme"):
        validate_navigation_url(url)


def test_navigate_rejects_file_url_before_contacting_cdp():
    async def run():
        browser = CdpBrowser("http://127.0.0.1:9222")
        try:
            with pytest.raises(ValueError, match="blocked navigation URL scheme"):
                await browser.navigate("file:///C:/Windows/win.ini")
        finally:
            await browser.close()

    asyncio.run(run())


def test_validate_cdp_url_enforces_loopback_for_cleartext():
    assert validate_cdp_url("http://127.0.0.1:9222") == "http://127.0.0.1:9222"
    assert (
        validate_cdp_url("ws://localhost:9222/devtools/page/tab_1")
        == "ws://localhost:9222/devtools/page/tab_1"
    )
    assert validate_cdp_url("http://[::1]:9222") == "http://[::1]:9222"
    assert validate_cdp_url("https://cdp.example.com") == "https://cdp.example.com"

    with pytest.raises(ValueError, match="loopback"):
        validate_cdp_url("http://192.168.1.10:9222")
    with pytest.raises(ValueError, match="loopback"):
        validate_cdp_url("ws://192.168.1.10:9222/devtools/page/tab_1")
    with pytest.raises(ValueError, match="loopback"):
        CdpBrowser("http://192.168.1.10:9222")


def test_validate_cdp_url_rejects_whitespace_control_and_userinfo():
    for bad in (
        "http://127.0.0.1:9222/devtools/page/bad path",
        "http://127.0.0.1:9222/\x00",
        "http://127.0.0.1:9222/\x1f/page",
        "http://user@127.0.0.1:9222",
        "http://user:pass@localhost:9222",
        "ws://token@127.0.0.1:9222/devtools/page/tab_1",
    ):
        with pytest.raises(ValueError):
            validate_cdp_url(bad)


class _TransportBrowser(CdpBrowser):
    """CdpBrowser whose CDP transport is replaced by a deterministic handler."""

    def __init__(self, handler):
        super().__init__("http://127.0.0.1:9222")
        self.calls: list[tuple[str, dict]] = []
        self._handler = handler

    async def _ensure_domain(self, domain, *, tab_id=None, cdp_url=None):
        return tab_id or "tab_1"

    async def _rpc(self, method, params=None, *, tab_id=None, cdp_url=None, timeout=8.0):
        payload = params or {}
        self.calls.append((method, payload))
        return "tab_1", self._handler(method, payload, len(self.calls))


def _capture_sleeps(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(cdp_module.asyncio, "sleep", fake_sleep)
    return sleeps


def test_mutating_operations_do_not_retry_after_transient_navigation_error(monkeypatch):
    sleeps = _capture_sleeps(monkeypatch)
    counts = {"eval": 0, "scroll": 0, "focus": 0}

    def handler(method, params, call_index):
        if method == "Runtime.evaluate":
            counts["eval"] += 1
            raise RuntimeError(
                "{'code': -32000, 'message': 'Execution context was destroyed.'}"
            )
        if method == "DOM.scrollIntoViewIfNeeded":
            counts["scroll"] += 1
            raise RuntimeError("Inspected target navigated or closed")
        if method == "DOM.focus":
            counts["focus"] += 1
            raise RuntimeError("Cannot find context with specified id")
        if method == "DOM.getBoxModel":
            return {"model": {"content": [0, 0, 10, 0, 10, 10, 0, 10]}}
        return {}

    async def run():
        browser = _TransportBrowser(handler)
        browser._refs["@e1"] = ("tab_1", 101)
        try:
            with pytest.raises(RuntimeError, match="Execution context was destroyed"):
                await browser.eval("1 + 1")
            with pytest.raises(RuntimeError, match="Inspected target navigated"):
                await browser.click("@e1")
            with pytest.raises(RuntimeError, match="Cannot find context"):
                await browser.fill("@e1", "hello")
            assert counts == {"eval": 1, "scroll": 1, "focus": 1}
            assert sleeps == []
        finally:
            await browser.close()

    asyncio.run(run())


def test_snapshot_meta_retries_once_after_transient_navigation_error(monkeypatch):
    sleeps = _capture_sleeps(monkeypatch)
    attempts = {"Runtime.evaluate": 0}

    def handler(method, params, call_index):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": []}
        if method == "Runtime.evaluate":
            attempts["Runtime.evaluate"] += 1
            if attempts["Runtime.evaluate"] == 1:
                raise RuntimeError(
                    "{'code': -32000, 'message': 'Execution context was destroyed.'}"
                )
            return {"result": {"value": {"url": "https://demo.local/", "title": "Demo"}}}
        return {}

    async def run():
        browser = _TransportBrowser(handler)
        try:
            snap = await browser.snapshot()
            assert snap["url"] == "https://demo.local/"
            assert snap["title"] == "Demo"
            assert attempts["Runtime.evaluate"] == 2
            assert sleeps == [0.15]
        finally:
            await browser.close()

    asyncio.run(run())


def test_permanent_transient_error_fails_cleanly_after_one_retry(monkeypatch):
    sleeps = _capture_sleeps(monkeypatch)
    evaluations = {"count": 0}

    def handler(method, params, call_index):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": []}
        if method == "Runtime.evaluate":
            evaluations["count"] += 1
            raise RuntimeError("Execution context was destroyed.")
        return {}

    async def run():
        browser = _TransportBrowser(handler)
        try:
            with pytest.raises(RuntimeError, match="Execution context was destroyed"):
                await browser.snapshot()
            assert evaluations["count"] == 2
            assert sleeps == [0.15]
        finally:
            await browser.close()

    asyncio.run(run())


def test_snapshot_trims_hidden_zero_size_and_long_text():
    long_name = "N" * 300
    long_value = "V" * 300
    nodes = [
        {
            "role": {"value": "button"},
            "name": {"value": "Ignored"},
            "backendDOMNodeId": 1,
            "ignored": True,
        },
        {
            "role": {"value": "button"},
            "name": {"value": "Zero Box"},
            "backendDOMNodeId": 2,
            "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
        },
        {
            "role": {"value": "button"},
            "name": {"value": "Hidden Property"},
            "backendDOMNodeId": 3,
            "properties": [{"name": "hidden", "value": {"value": True}}],
        },
        {
            "role": {"value": "button"},
            "name": {"value": long_name},
            "backendDOMNodeId": 10,
        },
        {
            "role": {"value": "textbox"},
            "name": {"value": "Field"},
            "value": {"value": long_value},
            "backendDOMNodeId": 11,
        },
    ]

    def handler(method, params, call_index):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": nodes}
        if method == "Runtime.evaluate":
            return {"result": {"value": {"url": "https://demo.local/", "title": "Demo"}}}
        if method == "DOM.getBoxModel":
            if params.get("backendNodeId") == 2:
                return {"model": {"content": [0, 0, 0, 0, 0, 0, 0, 0]}}
            return {"model": {"content": [0, 0, 20, 0, 20, 20, 0, 20]}}
        return {}

    async def run():
        browser = _TransportBrowser(handler)
        try:
            snap = await browser.snapshot(max_elements=10)
            refs = snap["refs"]
            assert [r["name"] for r in refs] == ["N" * 117 + "...", "Field"]
            assert all(len(r["name"]) <= 120 for r in refs)
            assert len(refs[0]["name"]) == 120 and refs[0]["name"].endswith("...")
            assert len(refs[1]["value"]) == 120 and refs[1]["value"].endswith("...")
            assert "@e3" not in browser._refs
            assert all("Ignored" not in r["name"] for r in refs)
        finally:
            await browser.close()

    asyncio.run(run())


def test_snapshot_caps_default_element_count():
    nodes = [
        {
            "role": {"value": "button"},
            "name": {"value": f"Button {index} " + ("x" * 200)},
            "backendDOMNodeId": 1000 + index,
        }
        for index in range(150)
    ]

    def handler(method, params, call_index):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": nodes}
        if method == "Runtime.evaluate":
            return {"result": {"value": {"url": "https://demo.local/", "title": "Demo"}}}
        if method == "DOM.getBoxModel":
            return {"model": {"content": [0, 0, 20, 0, 20, 20, 0, 20]}}
        return {}

    async def run():
        browser = _TransportBrowser(handler)
        try:
            snap = await browser.snapshot()
            refs = snap["refs"]
            assert len(refs) == 80
            assert refs[0]["ref"] == "@e1"
            assert refs[-1]["ref"] == "@e80"
            assert all(len(r["name"]) <= 120 for r in refs)
            methods = [method for method, _ in browser.calls]
            assert not any(method.startswith("DOM.") for method in methods)
        finally:
            await browser.close()

    asyncio.run(run())
