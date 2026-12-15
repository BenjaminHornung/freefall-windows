"""Tests for Freefall Windows v2 Hybrid MCP, Smart-Zoom/SoM, Auto-Observe, wait_ui/wait_change, and CDP browser."""
from __future__ import annotations

import asyncio
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall.capture.annotate import (
    crop_zoom_jpeg,
    draw_set_of_mark,
    format_ui_tree_compact,
)
from freefall.commands import parse_line
from freefall.config import Config
from freefall.mcp import Bridge, build
from freefall.point.dexter import DexterPointer
from freefall.point.wire import Rect
from freefall.server import Session
from freefall.types import Frame


def _make_jpeg(w: int = 320, h: int = 240, color=(40, 90, 180)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def test_parse_wait_change_and_wait_ui():
    c1 = parse_line("wait_change 500")
    assert c1.verb == "wait_change" and c1.args == {"ms": 500}

    c2 = parse_line("wait_change")
    assert c2.verb == "wait_change" and c2.args == {"ms": 1000}

    c3 = parse_line('wait_ui "Save As" 1500')
    assert c3.verb == "wait_ui" and c3.args == {"text": "Save As", "ms": 1500}

    c4 = parse_line("wait_ui Submit")
    assert c4.verb == "wait_ui" and c4.args == {"text": "Submit", "ms": 2000}


def test_crop_zoom_and_set_of_mark():
    raw = _make_jpeg(400, 300, (30, 50, 90))
    # Passthrough when no transform is requested
    same, w, h = crop_zoom_jpeg(raw)
    assert same is raw and (w, h) == (400, 300)

    # Crop + zoom
    zoomed, zw, zh = crop_zoom_jpeg(raw, crop=[20, 20, 80, 60], zoom=2.0)
    assert (zw, zh) == (160, 120)
    with Image.open(BytesIO(zoomed)) as im:
        assert im.size == (160, 120)

    # Set-of-Mark boxes
    annotated = draw_set_of_mark(
        zoomed,
        [{"id": "e1", "role": "Button", "title": "Apply", "x": 30, "y": 30, "w": 50, "h": 20}],
        crop=[20, 20, 80, 60],
        zoom=2.0,
    )
    assert annotated[:2] == b"\xff\xd8"
    assert annotated != zoomed

    compact = format_ui_tree_compact([
        {"id": "e1", "role": "Button", "title": "Save", "x": 1, "y": 2, "w": 30, "h": 15, "patterns": ["invoke"]}
    ])
    assert compact == [{"id": "e1", "role": "Button", "title": "Save", "box": [1, 2, 30, 15], "patterns": ["invoke"]}]


def test_dexter_encode_zero_reencode_passthrough_when_uncropped_no_cursor():
    raw = _make_jpeg(320, 240, (250, 250, 250))
    ptr = DexterPointer("ws://127.0.0.1:8770/ws", draw_cursor=False)
    frame = SimpleNamespace(jpeg=raw, width=320, height=240, seq=1)
    img = ptr._source(frame)
    out = ptr._encode(img, Rect(0, 0, 320, 240), (50, 50), raw_jpeg=raw)
    assert out is raw


class _FakeBridge(Bridge):
    def __init__(self, session: Session):
        super().__init__()
        self.local = session

    async def call(self, op, **args):
        return await self.local.call(op, **args)


class _MockWs:
    def __init__(self, session: Session):
        self.session = session
        self.sent: list[dict] = []

    async def send(self, payload: str):
        env = json.loads(payload)
        self.sent.append(env)
        kind = env["type"]
        d = env["data"]
        if kind == "ax.query":
            await self.session.receive(json.dumps({
                "type": "ax.result",
                "id": "r1",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": d["query_id"],
                    "windows": [[0, 0, 320, 240]],
                    "frame": [320, 240],
                    "elements": [
                        {"id": "e1", "role": "Button", "title": "Apply", "x": 10, "y": 20, "w": 60, "h": 24, "patterns": ["invoke"]}
                    ],
                },
            }))
        elif kind == "ax.act":
            # Simulate a new post-action frame arriving immediately
            self.session.ring.push(Frame(_make_jpeg(320, 240, (200, 200, 200)), 320, 240, 2.0), seq=self.session.ring.seq + 1)
            await self.session.receive(json.dumps({
                "type": "ax.act.result",
                "id": "r2",
                "session": self.session.id,
                "ts": 2.0,
                "data": {"req_id": d["req_id"], "ok": True, "error": "", "elapsed_ms": 4.2},
            }))
        elif kind == "ocr.query":
            await self.session.receive(json.dumps({
                "type": "ocr.result",
                "id": "r3",
                "session": self.session.id,
                "ts": 2.1,
                "data": {
                    "query_id": d["query_id"],
                    "frame": [320, 240],
                    "lines": [{"text": "Apply", "x": 12, "y": 22, "w": 45, "h": 18}],
                    "elapsed_ms": 0.4,
                },
            }))
        elif kind == "window.op":
            await self.session.receive(json.dumps({
                "type": "window.op.result",
                "id": "r4",
                "session": self.session.id,
                "ts": 2.2,
                "data": {
                    "req_id": d["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {"target_app": d.get("target")} if d["op"] == "set_target" else {"windows": []},
                },
            }))
        elif kind == "clipboard.op":
            await self.session.receive(json.dumps({
                "type": "clipboard.result",
                "id": "r5",
                "session": self.session.id,
                "ts": 2.3,
                "data": {
                    "req_id": d["req_id"],
                    "ok": True,
                    "text": "hello-clip" if d["op"] == "read" else None,
                    "error": "",
                },
            }))
        elif kind == "computer.commands":
            results = [
                {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                for c in d.get("cmds", [])
            ]
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r6",
                "session": self.session.id,
                "ts": 2.4,
                "data": {"results": results},
            }))


def test_hybrid_mcp_auto_observe_ui_ocr_window_clipboard():
    async def _run():
        cfg = Config(decider="local")
        sess = Session(cfg)
        sess.ws = _MockWs(sess)
        sess.local = False
        sess.mode = "background"
        sess.modes = {"dry-run", "background", "drive"}
        sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op", "clipboard.op"}
        sess.ring.push(Frame(_make_jpeg(320, 240, (60, 120, 180)), 320, 240, 1.0), seq=1)

        await sess.receive(json.dumps({
            "type": "window.event",
            "id": "wev_1",
            "session": sess.id,
            "ts": 1.1,
            "data": {"kind": "dialog_opened", "title": "Save As", "exe": "notepad.exe"},
        }))

        mcp = build(_FakeBridge(sess))
        obs_fn = mcp._tool_manager._tools["freefall_observe"].fn
        obs = await obs_fn(annotate_ui=True, include_ui_tree=True, include_ocr=True)
        obs_meta = json.loads(obs[0].text)
        assert obs_meta["width"] == 320
        assert obs_meta["ui_tree"][0]["id"] == "e1"
        assert obs_meta["ocr"][0]["text"] == "Apply"
        assert obs_meta["events"][0]["kind"] == "dialog_opened"
        assert obs[1].mimeType == "image/jpeg"

        act_fn = mcp._tool_manager._tools["freefall_act"].fn
        plain_res = await act_fn(lines=["wait 10"], return_frame=False)
        assert plain_res == ["wait 10 (ok)"]

        async def _push_soon():
            await asyncio.sleep(0.03)
            sess.ring.push(Frame(_make_jpeg(320, 240, (90, 90, 90)), 320, 240, 1.5), seq=2)

        pusher = asyncio.create_task(_push_soon())
        auto_res = await act_fn(lines=["wait 10"], return_frame=True, wait_change_ms=500)
        await pusher
        payload = json.loads(auto_res[0].text)
        assert payload["results"] == ["wait 10 (ok)"]
        assert payload["frame"]["seq"] == 2
        assert auto_res[1].mimeType == "image/jpeg"

        ui_fn = mcp._tool_manager._tools["freefall_ui"].fn
        tree = await ui_fn(op="tree")
        assert tree["elements"][0]["title"] == "Apply"
        ocr = await ui_fn(op="find_text", query="Apply")
        assert ocr["lines"][0]["text"] == "Apply"
        acted = await ui_fn(op="act", id="e1", action="invoke", return_frame=True, wait_change_ms=200)
        acted_meta = json.loads(acted[0].text)
        assert acted_meta["ok"] is True
        assert acted_meta["frame"]["seq"] >= 3

        win_fn = mcp._tool_manager._tools["freefall_window"].fn
        wres = await win_fn(op="set_target", target="notepad.exe")
        assert wres["ok"] is True and sess.target_app == "notepad.exe"

        clip_fn = mcp._tool_manager._tools["freefall_clipboard"].fn
        cres = await clip_fn(op="read")
        assert cres["text"] == "hello-clip"

        await sess.close()

    asyncio.run(_run())


def test_cdp_browser_and_mcp_tool():
    async def _run():
        from websockets.asyncio.server import serve as ws_serve

        cdp_calls: list[str] = []

        async def cdp_handler(ws):
            async for raw in ws:
                req = json.loads(raw)
                mid = req["id"]
                method = req["method"]
                params = req.get("params", {})
                cdp_calls.append(method)
                if method in (
                    "Accessibility.enable",
                    "DOM.enable",
                    "Page.enable",
                    "DOM.scrollIntoViewIfNeeded",
                    "DOM.focus",
                    "Input.dispatchMouseEvent",
                    "Input.insertText",
                    "Input.dispatchKeyEvent",
                ):
                    result = {}
                elif method == "Page.navigate":
                    result = {"frameId": "f1"}
                elif method == "Runtime.evaluate":
                    expr = params.get("expression", "")
                    if "location.href" in expr:
                        result = {"result": {"value": {"url": "https://example.local", "title": "Demo"}}}
                    else:
                        result = {"result": {"value": 42}}
                elif method == "Accessibility.getFullAXTree":
                    result = {
                        "nodes": [
                            {"role": {"value": "textbox"}, "name": {"value": "Search"}, "value": {"value": ""}, "backendDOMNodeId": 101},
                            {"role": {"value": "button"}, "name": {"value": "Go"}, "backendDOMNodeId": 102},
                        ]
                    }
                elif method == "DOM.getBoxModel":
                    result = {"model": {"content": [10, 20, 50, 20, 50, 40, 10, 40]}}
                elif method == "DOM.resolveNode":
                    result = {"object": {"objectId": "obj_1"}}
                elif method == "Runtime.callFunctionOn":
                    result = {"result": {"value": None}}
                elif method == "Page.captureScreenshot":
                    result = {"data": base64.b64encode(_make_jpeg(64, 64)).decode()}
                else:
                    result = {}
                await ws.send(json.dumps({"id": mid, "result": result}))

        ws_server = await ws_serve(cdp_handler, "127.0.0.1", 0)
        ws_port = ws_server.sockets[0].getsockname()[1]

        class _JsonListHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                payload = json.dumps([{
                    "id": "tab_1",
                    "type": "page",
                    "title": "Demo",
                    "url": "https://example.local",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/tab_1",
                }]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                return

        httpd = HTTPServer(("127.0.0.1", 0), _JsonListHandler)
        http_port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()

        try:
            sess = Session(Config(decider="local"))
            mcp = build(_FakeBridge(sess))
            browser_fn = mcp._tool_manager._tools["freefall_browser"].fn
            cdp_url = f"http://127.0.0.1:{http_port}"

            tabs = await browser_fn(op="tabs", cdp_url=cdp_url)
            assert tabs["tabs"][0]["id"] == "tab_1"

            nav = await browser_fn(op="navigate", url="https://example.local/login", cdp_url=cdp_url)
            assert nav["frame_id"] == "f1"

            snap = await browser_fn(op="snapshot", cdp_url=cdp_url)
            assert snap["refs"] == [
                {"ref": "@e1", "role": "textbox", "name": "Search"},
                {"ref": "@e2", "role": "button", "name": "Go"},
            ]

            filled = await browser_fn(op="fill", ref="@e1", text="hello", cdp_url=cdp_url)
            assert filled["ok"] is True

            clicked = await browser_fn(op="click", ref="@e2", cdp_url=cdp_url)
            assert clicked["ok"] is True and (clicked["x"], clicked["y"]) == (30.0, 30.0)

            ev = await browser_fn(op="eval", script="21 * 2", cdp_url=cdp_url)
            assert ev["value"] == 42

            shot = await browser_fn(op="screenshot", cdp_url=cdp_url)
            assert shot[1].mimeType == "image/jpeg"

            assert "Input.insertText" in cdp_calls
            assert "Input.dispatchMouseEvent" in cdp_calls
            await sess.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            ws_server.close()
            await ws_server.wait_closed()

    asyncio.run(_run())
