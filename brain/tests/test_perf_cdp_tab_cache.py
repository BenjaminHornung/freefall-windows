"""A warm CDP tab connection must serve RPCs without re-fetching /json/list.

Every CDP RPC used to call list_tabs() first, so one click paid for several
HTTP GET /json/list round trips. The tab cache is consulted first now; the HTTP
listing is only needed on a cache miss, an explicit endpoint change or once as a
retry after a send failure.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from freefall.browser import CdpBrowser


class _FakeCdpEndpoint:
    """HTTP /json/list plus one websocket per page target, with a fetch counter."""

    def __init__(self, pages=("tab_1",)):
        self.pages = list(pages)
        self.list_fetches = 0
        self.calls: dict[str, list[str]] = {}
        self.sockets: list = []
        self.base_url = ""
        self.ws_port = 0
        self._ws_server = None
        self._httpd = None
        self._thread = None

    async def open(self):
        from websockets.asyncio.server import serve

        self._ws_server = await serve(self._handler, "127.0.0.1", 0)
        self.ws_port = int(self._ws_server.sockets[0].getsockname()[1])

        endpoint = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] != "/json/list":
                    self.send_error(404)
                    return
                endpoint.list_fetches += 1
                payload = json.dumps(
                    [
                        {
                            "id": page,
                            "type": "page",
                            "title": page,
                            "url": f"https://{page}.local/",
                            "webSocketDebuggerUrl": (
                                f"ws://127.0.0.1:{endpoint.ws_port}/devtools/page/{page}"
                            ),
                        }
                        for page in endpoint.pages
                    ]
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @staticmethod
    def _result_for(method: str, params: dict) -> dict:
        if method == "Accessibility.getFullAXTree":
            return {
                "nodes": [
                    {
                        "role": {"value": "button"},
                        "name": {"value": "Go"},
                        "backendDOMNodeId": 101,
                    }
                ]
            }
        if method == "Runtime.evaluate":
            expression = str(params.get("expression", ""))
            if "location.href" in expression:
                return {"result": {"value": {"url": "https://demo.local/", "title": "Demo"}}}
            return {"result": {"value": expression}}
        if method == "DOM.getBoxModel":
            return {"model": {"content": [0, 0, 20, 0, 20, 20, 0, 20]}}
        if method == "DOM.resolveNode":
            return {"object": {"objectId": "obj_1"}}
        if method == "Page.captureScreenshot":
            return {"data": ""}
        return {}

    async def _handler(self, ws):
        tab = ws.request.path.rsplit("/", 1)[-1]
        calls = self.calls.setdefault(tab, [])
        self.sockets.append(ws)
        async for raw in ws:
            request = json.loads(raw)
            method = request["method"]
            calls.append(method)
            await ws.send(
                json.dumps(
                    {
                        "id": request["id"],
                        "result": self._result_for(method, request.get("params") or {}),
                    }
                )
            )

    async def drop_connections(self):
        for ws in list(self.sockets):
            await ws.close()

    async def stop(self):
        self._ws_server.close()
        await self._ws_server.wait_closed()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


class _FlakySocket:
    """Warm socket whose first send fails, like a tab that went away."""

    def __init__(self, real):
        self._real = real
        self.attempts = 0

    async def send(self, payload):
        self.attempts += 1
        if self.attempts == 1:
            raise ConnectionResetError("socket closed")
        await self._real.send(payload)

    async def close(self):
        await self._real.close()


def test_repeated_rpcs_use_the_warm_tab_without_listing_targets():
    async def run():
        endpoint = await _FakeCdpEndpoint().open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            assert endpoint.list_fetches == 0
            results = [await browser.eval(f"{index} + 1") for index in range(8)]
            assert results == [f"{index} + 1" for index in range(8)]
            assert endpoint.list_fetches == 1
            assert browser._active_tab_id == "tab_1"
        finally:
            await browser.close()
            await endpoint.stop()

    asyncio.run(run())


def test_one_click_sequence_lists_targets_once():
    async def run():
        endpoint = await _FakeCdpEndpoint().open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            snapshot = await browser.snapshot()
            assert snapshot["refs"] == [{"ref": "@e1", "role": "button", "name": "Go"}]
            clicked = await browser.click("@e1")
            assert clicked["ok"] is True
            filled = await browser.fill("@e1", "hello")
            assert filled["chars"] == 5
            assert await browser.eval("21 * 2") == "21 * 2"
            await browser.navigate("https://demo.local/")
            await browser.screenshot()
            assert endpoint.list_fetches == 1
            assert "Input.dispatchMouseEvent" in endpoint.calls["tab_1"]
        finally:
            await browser.close()
            await endpoint.stop()

    asyncio.run(run())


def test_explicit_tab_id_targets_that_tab_and_keeps_one_listing_per_tab():
    async def run():
        endpoint = await _FakeCdpEndpoint(pages=("tab_1", "tab_2")).open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            await browser.eval("first", tab_id="tab_2")
            assert endpoint.list_fetches == 1
            await browser.eval("second")
            await browser.eval("third", tab_id="tab_2")
            assert endpoint.list_fetches == 1
            await browser.eval("fourth", tab_id="tab_1")
            assert endpoint.list_fetches == 2
            await browser.eval("fifth", tab_id="tab_2")
            assert endpoint.list_fetches == 2
            assert browser._active_tab_id == "tab_2"
            tab_2_calls = endpoint.calls["tab_2"]
            tab_1_calls = endpoint.calls["tab_1"]
            assert tab_2_calls.count("Runtime.enable") == 1
            assert tab_1_calls.count("Runtime.enable") == 1
            assert tab_2_calls.count("Runtime.evaluate") == 4
            assert tab_1_calls.count("Runtime.evaluate") == 1
        finally:
            await browser.close()
            await endpoint.stop()

    asyncio.run(run())


def test_reconnect_after_the_tab_closed_lists_targets_once_more():
    async def run():
        endpoint = await _FakeCdpEndpoint().open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            assert await browser.eval("before") == "before"
            assert endpoint.list_fetches == 1
            await endpoint.drop_connections()
            for _ in range(50):
                if not browser._tabs["tab_1"].reader_task.done():
                    await asyncio.sleep(0.01)
                else:
                    break
            assert browser._tabs["tab_1"].reader_task.done()
            assert await browser.eval("after") == "after"
            assert endpoint.list_fetches == 2
            assert endpoint.calls["tab_1"].count("Runtime.evaluate") == 2
        finally:
            await browser.close()
            await endpoint.stop()

    asyncio.run(run())


def test_send_failure_resends_once_after_one_listing():
    async def run():
        endpoint = await _FakeCdpEndpoint().open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            assert await browser.eval("warm") == "warm"
            assert endpoint.list_fetches == 1
            conn = browser._tabs["tab_1"]
            flaky = _FlakySocket(conn.ws)
            conn.ws = flaky
            assert await browser.eval("after failure") == "after failure"
            assert flaky.attempts == 1
            assert endpoint.list_fetches == 2
            # The failed send never reached the browser, so the expression ran once.
            assert endpoint.calls["tab_1"].count("Runtime.evaluate") == 2
        finally:
            await browser.close()
            await endpoint.stop()

    asyncio.run(run())


def test_switching_cdp_url_bypasses_the_warm_cache():
    async def run():
        first = await _FakeCdpEndpoint(pages=("tab_a",)).open()
        second = await _FakeCdpEndpoint(pages=("tab_b",)).open()
        browser = CdpBrowser(first.base_url)
        try:
            await browser.eval("one")
            assert first.list_fetches == 1
            await browser.eval("two", cdp_url=second.base_url)
            assert second.list_fetches == 1
            await browser.eval("three", cdp_url=second.base_url)
            assert second.list_fetches == 1
            await browser.eval("four")
            assert first.list_fetches == 2
            await browser.eval("five")
            assert first.list_fetches == 2
        finally:
            await browser.close()
            await first.stop()
            await second.stop()

    asyncio.run(run())
