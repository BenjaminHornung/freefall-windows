"""Phase 4 Skydive speed tests: grammar, text/auto observe, CDP domains, off-loop Dexter encoding."""
from __future__ import annotations

import asyncio
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

from PIL import Image

from freefall.commands import Command, LineParser, Rejected, parse_line
from freefall.config import Config
from freefall.decide.fake import FakeDecider
from freefall.mcp import Bridge, build
from freefall.point.dexter import DexterPointer
from freefall.point.wire import Rect
from freefall.safety.gate import SafetyGate
from freefall.server.session import Session
from freefall.types import Frame


def _make_jpeg(w: int, h: int, color=(40, 90, 180)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def test_commands_parse_wait_settle_and_semantic_targets():
    settle = parse_line("wait_settle")
    assert isinstance(settle, Command) and settle.verb == "wait_settle"
    assert settle.args == {"quiet_ms": 120, "max_ms": 1200}

    settle2 = parse_line("wait_settle 80 400")
    assert isinstance(settle2, Command)
    assert settle2.args == {"quiet_ms": 80, "max_ms": 400}

    for line, kind, value in (
        ('click ui:"Save"', "ui", "Save"),
        ("click ui#e12", "ui_id", "e12"),
        ('click text:"OK"', "text", "OK"),
    ):
        cmd = parse_line(line)
        assert isinstance(cmd, Command) and cmd.verb == "click"
        assert cmd.args["target"].kind == kind
        assert cmd.args["target"].value == value

    typed = parse_line('type ui:"Name" "Alice"')
    assert isinstance(typed, Command) and typed.verb == "type"
    assert typed.args["target"].kind == "ui"
    assert typed.args["target"].value == "Name"
    assert typed.args["text"] == "Alice"

    for line, kind, value, timeout_ms in (
        ('expect ui:"Save"', "ui", "Save", 0),
        ('expect text:"OK" 1500', "text", "OK", 1500),
        ('expect window:"Save As"', "window", "Save As", 0),
    ):
        cmd = parse_line(line)
        assert isinstance(cmd, Command) and cmd.verb == "expect"
        assert cmd.args["target"].kind == kind
        assert cmd.args["target"].value == value
        assert cmd.args["timeout_ms"] == timeout_ms

    assert isinstance(parse_line("wait_settle -1"), Rejected)
    assert isinstance(parse_line('click ui:""'), Rejected)
    assert isinstance(parse_line("expect"), Rejected)

    # Coordinate commands and grid conversion stay intact.
    click = parse_line("click 10 20")
    assert isinstance(click, Command) and click.args["x"] == 10 and click.args["y"] == 20
    parsed = LineParser(width=100, height=100, space="norm1000").feed('click ui:"Save"\n')
    assert len(parsed) == 1 and isinstance(parsed[0], Command)
    assert parsed[0].args["target"].value == "Save"

    # SafetyGate validates semantic commands without KeyErrors.
    gate = SafetyGate(FakeDecider({"risk": 0}))
    assert asyncio.run(gate.check(parse_line('click ui:"Save"'))).action == "allow"
    assert asyncio.run(gate.check(parse_line('type ui:"Name" "Alice"'))).action == "allow"
    assert asyncio.run(gate.check(parse_line('expect ui:"Save"'))).action == "allow"
    assert asyncio.run(gate.check(parse_line("wait_settle"))).action == "allow"


class _SessionBridge(Bridge):
    def __init__(self, session: Session):
        super().__init__()
        self.local = session

    async def call(self, op, **args):
        return await self.local.call(op, **args)


class _SpeedWs:
    """Minimal client mock for UIA/OCR/window queries and frames."""

    def __init__(
        self,
        session: Session,
        *,
        elements: list[dict] | None = None,
        ocr_lines: list[dict] | None = None,
        windows: list[dict] | None = None,
    ):
        self.session = session
        self.elements = list(elements or [])
        self.ocr_lines = list(ocr_lines or [])
        self.windows = list(windows or [])
        self.ax_requests: list[dict] = []
        self.command_lines: list[str] = []

    async def send(self, payload: str):
        env = json.loads(payload)
        kind = env["type"]
        d = env["data"]
        if kind == "ax.query":
            self.ax_requests.append(dict(d))
            await self.session.receive(json.dumps({
                "type": "ax.result",
                "id": "r_ax",
                "session": self.session.id,
                "ts": 1.0,
                "data": {
                    "query_id": d["query_id"],
                    "windows": [[0, 0, 320, 240]],
                    "frame": [320, 240],
                    "elements": list(self.elements),
                },
            }))
        elif kind == "ocr.query":
            query = str(d.get("query") or "").lower()
            lines = [
                line for line in self.ocr_lines
                if not query or query in str(line.get("text", "")).lower()
            ]
            await self.session.receive(json.dumps({
                "type": "ocr.result",
                "id": "r_ocr",
                "session": self.session.id,
                "ts": 1.1,
                "data": {
                    "query_id": d["query_id"],
                    "frame": [320, 240],
                    "lines": lines,
                    "elapsed_ms": 0.4,
                },
            }))
        elif kind == "window.op":
            data = {"target_app": d.get("target")} if d.get("op") == "set_target" else {"windows": list(self.windows)}
            await self.session.receive(json.dumps({
                "type": "window.op.result",
                "id": "r_win",
                "session": self.session.id,
                "ts": 1.2,
                "data": {"req_id": d["req_id"], "ok": True, "error": "", "data": data},
            }))
        elif kind == "computer.commands":
            self.command_lines.extend(c["line"] for c in d.get("cmds", []))
            results = [
                {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                for c in d.get("cmds", [])
            ]
            await self.session.receive(json.dumps({
                "type": "computer.command.results",
                "id": "r_cmd",
                "session": self.session.id,
                "ts": 1.3,
                "data": {"results": results},
            }))
        elif kind == "ax.act":
            await self.session.receive(json.dumps({
                "type": "ax.act.result",
                "id": "r_act",
                "session": self.session.id,
                "ts": 1.4,
                "data": {"req_id": d["req_id"], "ok": True, "error": "", "elapsed_ms": 1.0},
            }))


def test_observe_text_and_auto_modes_with_diffs_and_timings():
    async def _run():
        cfg = Config(decider="local")
        sess = Session(cfg)
        element = {
            "id": "e1",
            "role": "Button",
            "title": "Apply",
            "x": 10,
            "y": 20,
            "w": 60,
            "h": 24,
            "patterns": ["invoke"],
        }
        ws = _SpeedWs(
            sess,
            elements=[element],
            ocr_lines=[{"text": "Apply", "x": 12, "y": 22, "w": 45, "h": 18}],
            windows=[{"id": 1, "title": "Notepad", "exe": "notepad.exe", "rect": [0, 0, 320, 240]}],
        )
        sess.ws = ws
        sess.local = False
        sess.mode = "background"
        sess.modes = {"dry-run", "background", "drive"}
        sess.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
        sess.ring.push(Frame(_make_jpeg(1600, 1200), 1600, 1200, 1.0), seq=1)

        mcp = build(_SessionBridge(sess))
        obs_fn = mcp._tool_manager._tools["freefall_observe"].fn

        # text mode default (brief): no JPEG, focus + top elements + OCR + windows + timings
        res = await obs_fn(mode="text")
        assert len(res) == 1 and res[0].type == "text"
        meta = json.loads(res[0].text)
        assert "jpeg" not in meta and meta["observe_mode"] == "text"
        assert [el["title"] for el in meta["ui_summary"]] == ["Apply"]
        assert meta["focus"] == "Notepad"
        assert meta["ocr"][0]["text"] == "Apply"
        assert meta["ocr"][0]["xy"] == [12, 22] and meta["ocr"][0]["wh"] == [45, 18]
        assert "ui_diff" not in meta and "ocr_diff" not in meta  # no baseline yet, no empty lists
        assert meta["windows"][0]["title"] == "Notepad"
        assert "text_summary" in meta and "Apply" in meta["text_summary"]
        assert meta["timings"]["total_ms"] >= 0
        assert "uia_ms" in meta["timings"] and "ocr_ms" in meta["timings"]
        assert ws.ax_requests[-1]["fresh"] is False

        # second turn with identical tree: no diff keys at all instead of empty lists
        res2 = await obs_fn(mode="text")
        meta2 = json.loads(res2[0].text)
        assert "ui_diff" not in meta2 and "ocr_diff" not in meta2

        # changed UIA/OCR diff
        ws.elements = [
            {**element, "title": "Save"},
            {"id": "e2", "role": "Edit", "title": "Name", "x": 80, "y": 20, "w": 80, "h": 24},
        ]
        ws.ocr_lines = [{"text": "Save", "x": 12, "y": 22, "w": 40, "h": 18}]
        res3 = await obs_fn(mode="text", detail="normal")
        meta3 = json.loads(res3[0].text)
        assert meta3["ui_diff"]["changed"][0]["id"] == "e1"
        assert meta3["ui_diff"]["added"][0]["id"] == "e2"
        assert "removed" not in meta3["ui_diff"]
        assert meta3["ocr_diff"]["added"][0] == {"text": "Save"}
        assert meta3["ocr_diff"]["removed"][0] == {"text": "Apply"}

        # auto with UIA+OCR coverage stays text-only
        res_auto = await obs_fn(mode="auto")
        assert len(res_auto) == 1
        meta_auto = json.loads(res_auto[0].text)
        assert "jpeg" not in meta_auto and meta_auto["image_included"] is False
        assert meta_auto["ui_summary"] and meta_auto["windows"]
        assert "timings" in meta_auto

        # auto with empty UIA+OCR includes a compact JPEG
        ws.elements = []
        ws.ocr_lines = []
        res_empty = await obs_fn(mode="auto")
        assert len(res_empty) == 2 and res_empty[1].mimeType == "image/jpeg"
        meta_empty = json.loads(res_empty[0].text)
        assert meta_empty["image_included"] is True
        assert "ui_summary" not in meta_empty and "ocr" not in meta_empty
        assert meta_empty["ui_count"] == 0 and meta_empty["ocr_count"] == 0
        img = Image.open(BytesIO(base64.b64decode(res_empty[1].data)))
        assert max(img.size) <= 960
        assert meta_empty["width"] == img.width and meta_empty["height"] == img.height

        # default mode is now text-first ("auto") when UIA+OCR are present,
        # while explicit mode="image" continues to return JPEG + metadata.
        ws.elements = [element]
        ws.ocr_lines = [{"text": "Apply", "x": 12, "y": 22, "w": 45, "h": 18}]
        res_default = await obs_fn()
        assert len(res_default) == 1
        meta_default = json.loads(res_default[0].text)
        assert meta_default["observe_mode"] == "auto" and meta_default["image_included"] is False
        assert meta_default["timings"]["total_ms"] >= 0

        res_image = await obs_fn(mode="image")
        assert len(res_image) == 2 and res_image[1].mimeType == "image/jpeg"
        meta_image = json.loads(res_image[0].text)
        # default image observe uses normal detail: 1366px wire-frame 1:1 ceiling
        assert max(meta_image["width"], meta_image["height"]) <= 1366
        assert meta_image["timings"]["total_ms"] >= 0

        # Reading text (full detail) keeps native resolution; explicit max_edge wins.
        res_full = await obs_fn(mode="image", detail="full")
        meta_full = json.loads(res_full[0].text)
        assert (meta_full["width"], meta_full["height"]) == (1600, 1200)
        res_capped = await obs_fn(mode="image", max_edge=640)
        meta_capped = json.loads(res_capped[0].text)
        assert max(meta_capped["width"], meta_capped["height"]) <= 640
        assert {"width", "height", "image_included", "observe_mode", "timings"} <= set(meta_capped)

        # freefall_ui tree forwards fresh and returns timings
        ui_fn = mcp._tool_manager._tools["freefall_ui"].fn
        tree = await ui_fn(op="tree")
        assert tree["elements"][0]["title"] == "Apply"
        assert tree["timings"]["total_ms"] >= 0
        assert ws.ax_requests[-1]["fresh"] is False
        tree_fresh = await ui_fn(op="tree", fresh=True)
        assert ws.ax_requests[-1]["fresh"] is True
        assert tree_fresh["timings"]["total_ms"] >= 0

        # act return_frame: wait_settle default line + timings
        async def push_soon():
            await asyncio.sleep(0.02)
            sess.ring.push(Frame(_make_jpeg(160, 120, (90, 90, 90)), 160, 120, 2.0), seq=2)

        pusher = asyncio.create_task(push_soon())
        act_fn = mcp._tool_manager._tools["freefall_act"].fn
        acted = await act_fn(lines=["wait 10"], return_frame=True, wait_change_ms=300)
        await pusher
        payload = json.loads(acted[0].text)
        assert payload["results"] == ["wait 10 (ok)"]
        assert payload["frame"]["seq"] == 2
        assert payload["timings"]["total_ms"] >= 0
        assert "exec_ms" in payload["timings"] and "wait_ms" in payload["timings"]
        assert any(line.startswith("wait_settle 120 300") for line in ws.command_lines)

        await sess.close()

    asyncio.run(_run())


def test_freefall_point_return_frame_includes_timings():
    class Bridge:
        def __init__(self):
            self.last = None

        async def call(self, op, **args):
            self.last = (op, args)
            return {
                "results": ['point "Click Save" (pointer done)'],
                "frame": {
                    "jpeg": base64.b64encode(_make_jpeg(64, 64)).decode(),
                    "width": 64,
                    "height": 64,
                },
                "timings": {"total_ms": 42.5},
            }

        async def close(self):
            pass

    bridge = Bridge()
    mcp = build(bridge)

    async def go():
        return await mcp._tool_manager._tools["freefall_point"].fn(
            instruction='Click "Save"', return_frame=True, wait_change_ms=250
        )

    res = asyncio.run(go())
    assert len(res) == 2 and res[1].mimeType == "image/jpeg"
    payload = json.loads(res[0].text)
    assert payload["timings"]["total_ms"] == 42.5
    assert payload["results"] and payload["frame"]["width"] == 64
    assert bridge.last[0] == "act"
    assert bridge.last[1]["lines"][0].startswith('point "')


def test_cdp_domains_enabled_once_per_connection_and_after_reconnect():
    async def _run():
        from websockets.asyncio.server import serve as ws_serve
        from freefall.browser import CdpBrowser

        calls_by_conn: list[list[str]] = []
        server_sockets: list = []

        async def cdp_handler(ws):
            calls: list[str] = []
            calls_by_conn.append(calls)
            server_sockets.append(ws)
            async for raw in ws:
                req = json.loads(raw)
                mid = req["id"]
                method = req["method"]
                params = req.get("params", {})
                calls.append(method)
                if method == "Accessibility.getFullAXTree":
                    result = {
                        "nodes": [
                            {
                                "role": {"value": "button"},
                                "name": {"value": "Go"},
                                "backendDOMNodeId": 101,
                            }
                        ]
                    }
                elif method == "Runtime.evaluate":
                    expr = params.get("expression", "")
                    if "location.href" in expr:
                        result = {"result": {"value": {"url": "https://example.local", "title": "Demo"}}}
                    else:
                        result = {"result": {"value": 42}}
                elif method == "DOM.getBoxModel":
                    result = {"model": {"content": [0, 0, 20, 0, 20, 20, 0, 20]}}
                elif method == "DOM.resolveNode":
                    result = {"object": {"objectId": "obj_1"}}
                elif method == "Page.captureScreenshot":
                    result = {"data": base64.b64encode(_make_jpeg(32, 32)).decode()}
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
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            cdp = CdpBrowser(f"http://127.0.0.1:{http_port}")
            snap = await cdp.snapshot()
            assert snap["refs"] == [{"ref": "@e1", "role": "button", "name": "Go"}]
            await cdp.snapshot()
            await cdp.click("@e1")
            await cdp.fill("@e1", "hello")
            assert await cdp.eval("21 * 2") == 42
            await cdp.navigate("https://example.local")
            await cdp.screenshot()

            first = calls_by_conn[0]
            assert first.count("DOM.enable") == 1
            assert first.count("Accessibility.enable") == 1
            assert first.count("Runtime.enable") == 1
            assert first.count("Page.enable") == 1

            # Drop the connection; the next call reconnects and re-enables once.
            await server_sockets[0].close()
            for _ in range(200):
                tab = cdp._tabs.get("tab_1")
                if tab is None or tab.reader_task.done():
                    break
                await asyncio.sleep(0.01)
            await cdp.snapshot()
            assert len(calls_by_conn) == 2
            second = calls_by_conn[1]
            assert second.count("DOM.enable") == 0
            assert second.count("Accessibility.enable") == 1
            assert second.count("Runtime.enable") == 1
            await cdp.close()
            assert cdp._enabled_domains == set()
        finally:
            httpd.shutdown()
            httpd.server_close()
            ws_server.close()
            await ws_server.wait_closed()

    asyncio.run(_run())


def test_dexter_decode_and_cursor_reencode_run_off_event_loop():
    from test_pointer import dexter, masked_jpeg, ring_with, rows

    async def go():
        main_thread = threading.current_thread()
        calls: list[tuple[str, threading.Thread]] = []
        steps = [
            (rows(0.5, 0.5, left=(1, 0, 0, 0)), None),
            (rows(0.5, 0.5), "complete"),
        ]
        async with dexter(steps) as (fake, connect):
            pointer = DexterPointer("ws://127.0.0.1:8770/ws", max_seconds=3, connect=connect)
            source = pointer._source
            encode = pointer._encode

            def tracked_source(*args, **kwargs):
                calls.append(("source", threading.current_thread()))
                return source(*args, **kwargs)

            def tracked_encode(*args, **kwargs):
                calls.append(("encode", threading.current_thread()))
                return encode(*args, **kwargs)

            pointer._source = tracked_source
            pointer._encode = tracked_encode

            async def dispatch(_line):
                return True

            result = await pointer.point(
                "Click the Search button", frames=ring_with(masked_jpeg()), dispatch=dispatch
            )
        return result, calls, main_thread, fake

    result, calls, main_thread, fake = asyncio.run(go())
    assert result.status == "done" and result.lines
    assert calls and all(thread is not main_thread for _, thread in calls)
    assert {kind for kind, _ in calls} == {"source", "encode"}
    assert fake.obs_sizes and all(w <= 400 and h <= 300 for w, h in fake.obs_sizes)

    # Synchronous encode output stays intact for direct callers.
    pointer = DexterPointer("ws://127.0.0.1:8770/ws", draw_cursor=True)
    img = Image.new("RGB", (320, 240), (35, 75, 115))
    before = img.tobytes()
    jpeg = pointer._encode(img, Rect(40, 30, 160, 120), (100, 80))
    assert jpeg[:2] == b"\xff\xd8"
    assert img.tobytes() == before


def test_cdp_browser_launch_offscreen_passes_window_position(monkeypatch):
    from freefall.browser import cdp as cdp_mod

    launched_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 4242

        def poll(self):
            return None

    monkeypatch.setattr(cdp_mod, "_find_browser_binary", lambda _browser="auto": "chrome.exe")
    monkeypatch.setattr(
        cdp_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (launched_cmds.append(list(cmd)), _FakeProc())[1],
    )

    async def _run():
        browser = cdp_mod.CdpBrowser()
        monkeypatch.setattr(browser, "list_tabs", lambda _url=None: asyncio.sleep(0, result=[{"id": "t1", "title": "", "url": "about:blank", "ws_url": "ws://127.0.0.1:9222/t1"}]))
        await browser.launch(browser="chrome", port=9222, headless=False, offscreen=True, url="https://example.com")
        await browser.launch(browser="chrome", port=9222, headless=False, offscreen=False, url="https://example.com")

    asyncio.run(_run())
    assert len(launched_cmds) == 2
    assert any(arg.startswith("--window-position=") for arg in launched_cmds[0])
    assert any(arg.startswith("--window-size=") for arg in launched_cmds[0])
    assert not any(arg.startswith("--window-position=") for arg in launched_cmds[1])


def test_observe_diff_honors_explicit_crop():
    def _frame_with_box(box: tuple[int, int, int, int] | None = None) -> bytes:
        img = Image.new("RGB", (400, 300), (240, 240, 240))
        if box is not None:
            from PIL import ImageDraw
            ImageDraw.Draw(img).rectangle(box, fill=(220, 80, 20))
        buf = BytesIO()
        img.save(buf, "JPEG", quality=92)
        return buf.getvalue()

    async def _run():
        sess = Session(Config(decider="local"))
        sess.local = False
        bridge = _SessionBridge(sess)
        base = _frame_with_box(None)
        sess.ring.push(Frame(base, 400, 300, 1.0), seq=1)
        first = await bridge.call("observe", mode="diff", crop=[200, 100, 120, 80])
        assert first["unchanged"] is False
        assert first["image_included"] is True
        assert first["crop_rect"] == [200, 100, 120, 80]
        assert first["width"] == 120 and first["height"] == 80

        # Far change outside [200, 100, 120, 80] must report unchanged=True for that crop.
        far_changed = _frame_with_box((10, 10, 60, 60))
        sess.ring.push(Frame(far_changed, 400, 300, 2.0), seq=2)
        second = await bridge.call("observe", mode="diff", crop=[200, 100, 120, 80])
        assert second["unchanged"] is True
        assert second["image_included"] is False

        # Change inside [200, 100, 120, 80] must return that exact requested crop.
        inside_changed = _frame_with_box((220, 120, 290, 160))
        sess.ring.push(Frame(inside_changed, 400, 300, 3.0), seq=3)
        third = await bridge.call("observe", mode="diff", crop=[200, 100, 120, 80])
        assert third["unchanged"] is False
        assert third["image_included"] is True
        assert third["crop_rect"] == [200, 100, 120, 80]
        assert third["width"] == 120 and third["height"] == 80

    asyncio.run(_run())


def test_session_window_event_wakes_wait_ui_event_immediately():
    import time as _time

    async def _run():
        sess = Session(Config(decider="local"))
        seq0 = sess._ui_event_seq
        t0 = _time.monotonic()

        async def _push():
            await asyncio.sleep(0.015)
            await sess.receive(json.dumps({"type": "ui.changed", "data": {"kind": "dialog_start", "title": "Format"}}))

        task = asyncio.create_task(_push())
        seq1 = await sess.wait_ui_event(seq0, 2.0)
        await task
        elapsed = _time.monotonic() - t0
        assert seq1 == seq0 + 1
        assert elapsed < 0.5
        assert sess.recent_events[-1]["kind"] == "dialog_start"

        # Closing/hiding events must NOT falsely satisfy `expect window:"..."`.
        from freefall.commands import Target
        from freefall.server.dispatch import _expect_matches

        sess.recent_events.clear()
        await sess.receive(json.dumps({"type": "window.event", "data": {"kind": "dialog_end", "title": "Zellen formatieren"}}))
        await sess.receive(json.dumps({"type": "window.event", "data": {"kind": "window_destroy", "title": "Zellen formatieren"}}))
        sess.window_list = lambda: asyncio.sleep(0, result=[])
        assert await _expect_matches(sess, Target("window", "Zellen formatieren")) is False

        await sess.receive(json.dumps({"type": "window.event", "data": {"kind": "dialog_start", "title": "Zellen formatieren"}}))
        assert await _expect_matches(sess, Target("window", "Zellen formatieren")) is True

    asyncio.run(_run())


def test_observe_ignores_ole_helper_window_destroy_noise():
    async def _run():
        sess = Session(Config(decider="local"))
        try:
            await sess.receive(
                json.dumps(
                    {
                        "type": "window.event",
                        "data": {
                            "kind": "window_destroy",
                            "title": "OleMainThreadWndName",
                            "exe": "pwsh.exe",
                        },
                    }
                )
            )
            await sess.receive(
                json.dumps(
                    {
                        "type": "window.event",
                        "data": {
                            "kind": "window_destroy",
                            "title": "OLEChannelWnd",
                            "exe": "explorer.exe",
                        },
                    }
                )
            )
            assert not sess.recent_events
            await sess.receive(
                json.dumps(
                    {
                        "type": "window.event",
                        "data": {
                            "kind": "window_destroy",
                            "title": "Zellen formatieren",
                            "exe": "EXCEL.EXE",
                        },
                    }
                )
            )
            assert [e["title"] for e in sess.recent_events] == ["Zellen formatieren"]
        finally:
            await sess.close()

    asyncio.run(_run())


def test_compact_act_results_collapses_plain_ok_and_preserves_notes():
    from freefall.mcp import _compact_act_results

    assert _compact_act_results(["wait 10 (ok)"]) == ["wait 10 (ok)"]
    huge_clip = 'clipboard "' + ("1\t2\t3\n" * 30) + '" (ok)'
    collapsed = _compact_act_results(
        [
            'focus "Excel" (ok)',
            huge_clip,
            "press ctrl+v (ok)",
            'click ui:"Office" (ok) [strategy=uia]',
            "press enter (ok)",
            'expect visual:"orange" (ok)',
        ]
    )
    assert collapsed == [
        "ok (3 steps)",
        'click ui:"Office" (ok) [strategy=uia]',
        "ok (1 steps)",
        'expect visual:"orange" (ok)',
    ]
    single_clip = _compact_act_results([huge_clip])
    assert len(single_clip[0]) < 90 and "chars)" in single_clip[0]


def test_mcp_external_provider_skips_warmup_error_and_ui_tree_query_filters():
    async def _run():
        sess = Session(Config(provider="mcp:external", decider="local"))
        try:
            await sess._warm_brain_modules()
            assert not any("provider warmup" in err for err in sess.warmup_errors)

            async def fake_ax_query(fresh=False):
                return [
                    {"id": "e1", "role": "CheckBox", "title": "Tabelle hat Ueberschriften", "value": "checked", "box": [1, 2, 3, 4]},
                    {"id": "e2", "role": "Button", "title": "Abbrechen", "box": [5, 6, 7, 8]},
                ]

            sess.ax_query = fake_ax_query
            filtered = await sess._call("ui", subop="tree", query="Ueberschriften")
            assert len(filtered["elements"]) == 1
            assert filtered["elements"][0]["title"] == "Tabelle hat Ueberschriften"
            assert filtered["total_elements"] == 2
        finally:
            await sess.close()

    asyncio.run(_run())


def test_normalize_batch_line_allows_multiline_clipboard_and_blocks_smuggling():
    from freefall.commands import normalize_batch_line, parse_line

    raw = 'clipboard "Test 1\tTest 2\n10\t20"'
    norm = normalize_batch_line(raw)
    assert "\n" not in norm
    cmd = parse_line(norm)
    assert cmd.verb == "clipboard"
    assert cmd.args["text"] == "Test 1\tTest 2\n10\t20"

    smuggled = 'clipboard "ok"\nclick 1 1"'
    assert "\n" in normalize_batch_line(smuggled)
    assert "\n" in normalize_batch_line("click 1 1\nclick 2 2")
