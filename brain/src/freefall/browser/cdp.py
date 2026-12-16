"""Zero-dependency Chrome DevTools Protocol (CDP) driver for Chrome, Edge, and Lightpanda."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.error import URLError

_INTERACTIVE_ROLES = frozenset({
    "button",
    "link",
    "textbox",
    "searchbox",
    "combobox",
    "checkbox",
    "radio",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "tab",
    "heading",
    "option",
    "switch",
    "slider",
    "spinbutton",
    "treeitem",
})


def _default_cdp_url(cdp_url: str | None = None) -> str:
    url = (cdp_url or os.environ.get("FREEFALL_CDP_URL") or "http://127.0.0.1:9222").strip()
    return url.rstrip("/")


def _http_json_sync(url: str, timeout: float = 2.5) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _find_browser_binary(browser: str = "auto") -> str | None:
    choice = browser.strip().lower()
    if sys.platform == "win32":
        candidates = {
            "edge": [
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            ],
            "chrome": [
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
            ],
            "brave": [
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            ],
        }
        names = (
            [choice] if choice in candidates else ["edge", "chrome", "brave"]
        )
        for name in names:
            for p in candidates[name]:
                if os.path.isfile(p):
                    return p
            found = shutil.which(name)
            if found:
                return found
    else:
        for cmd in (
            [choice] if choice not in ("", "auto") else []
        ) + ["microsoft-edge", "google-chrome", "chromium", "chromium-browser", "brave-browser"]:
            found = shutil.which(cmd)
            if found:
                return found
    return None


@dataclass
class _TabConn:
    ws_url: str
    ws: Any
    reader_task: asyncio.Task
    pending: dict[int, asyncio.Future]
    next_id: int = 1
    enabled_domains: set[str] = field(default_factory=set)
    base_url: str = ""


class CdpBrowser:
    """Persistent WebSocket CDP client speaking directly to Chromium/Edge/Lightpanda."""

    def __init__(self, cdp_url: str | None = None):
        self.base_url = _default_cdp_url(cdp_url)
        self._tabs: dict[str, _TabConn] = {}
        self._refs: dict[str, tuple[str, int]] = {}  # "@e1" -> (tab_id, backendDOMNodeId)
        self._active_tab_id: str | None = None
        self._enabled_domains: set[str] = set()
        self._proc: subprocess.Popen | None = None
        self._profile_dir: str | None = None

    async def close(self) -> None:
        for tab in list(self._tabs.values()):
            tab.reader_task.cancel()
            try:
                await tab.ws.close()
            except Exception:
                pass
        self._tabs.clear()
        self._refs.clear()
        self._enabled_domains = set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    async def list_tabs(self, cdp_url: str | None = None) -> list[dict]:
        base = _default_cdp_url(cdp_url or self.base_url)
        try:
            raw = await asyncio.to_thread(_http_json_sync, f"{base}/json/list")
        except (OSError, URLError) as exc:
            raise RuntimeError(
                f"Cannot reach CDP endpoint at {base}. Launch browser with --remote-debugging-port=9222 or call freefall_browser(op='launch'). ({exc})"
            ) from exc
        pages = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            if entry.get("type", "page") != "page":
                continue
            ws_url = entry.get("webSocketDebuggerUrl")
            if not ws_url:
                continue
            pages.append(
                {
                    "id": str(entry.get("id", ws_url)),
                    "title": str(entry.get("title", "")),
                    "url": str(entry.get("url", "")),
                    "ws_url": str(ws_url),
                }
            )
        return pages

    async def launch(
        self,
        *,
        browser: str = "auto",
        port: int = 9222,
        headless: bool = False,
        url: str | None = None,
        offscreen: bool = False,
        window_position: tuple[int, int] | None = None,
        window_size: tuple[int, int] | None = None,
    ) -> dict:
        exe = _find_browser_binary(browser)
        if not exe:
            raise FileNotFoundError(
                f"Could not find Chrome/Edge/Chromium binary for browser={browser!r}"
            )
        if self._profile_dir is None:
            self._profile_dir = tempfile.mkdtemp(prefix="freefall_cdp_")
        cmd = [
            exe,
            f"--remote-debugging-port={int(port)}",
            f"--user-data-dir={self._profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
        ]
        if headless:
            cmd.append("--headless=new")
        else:
            pos = window_position
            if pos is None and offscreen:
                try:
                    from ..workspace import vdd as _vdd
                    from ..workspace.pip import compute_offscreen_origin

                    pos = compute_offscreen_origin(_vdd.detect_displays())
                except Exception:
                    pos = (12000, 0)
            if pos is not None:
                cmd.append(f"--window-position={int(pos[0])},{int(pos[1])}")
                w, h = window_size if window_size is not None else (1280, 900)
                cmd.append(f"--window-size={max(320, int(w))},{max(240, int(h))}")
            elif window_size is not None:
                cmd.append(
                    f"--window-size={max(320, int(window_size[0]))},{max(240, int(window_size[1]))}"
                )
        cmd.append(url or "about:blank")
        self.base_url = f"http://127.0.0.1:{int(port)}"
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = asyncio.get_running_loop().time() + 6.0
        while asyncio.get_running_loop().time() < deadline:
            try:
                tabs = await self.list_tabs(self.base_url)
                if tabs:
                    self._active_tab_id = tabs[0]["id"]
                    return {"pid": self._proc.pid, "cdp_url": self.base_url, "tabs": tabs}
            except Exception:
                await asyncio.sleep(0.15)
        return {"pid": self._proc.pid, "cdp_url": self.base_url, "tabs": []}

    def _cached_tab(self, tab_id: str | None, cdp_url: str | None) -> tuple[str, _TabConn] | None:
        """Warm connection for the requested (or active) tab, if it is still alive."""
        want = tab_id or self._active_tab_id
        if not want:
            return None
        conn = self._tabs.get(want)
        if conn is None or conn.reader_task.done():
            return None
        if conn.base_url != _default_cdp_url(cdp_url or self.base_url):
            return None  # a different CDP endpoint was requested
        return want, conn

    async def _drop_tab(self, tab_id: str, conn: _TabConn) -> None:
        """Forget one cached connection so the next lookup lists and reconnects."""
        if self._tabs.get(tab_id) is conn:
            self._tabs.pop(tab_id, None)
        conn.reader_task.cancel()
        try:
            await conn.ws.close()
        except Exception:
            pass

    async def _ensure_tab(
        self,
        tab_id: str | None = None,
        cdp_url: str | None = None,
        *,
        refresh: bool = False,
    ) -> tuple[str, _TabConn]:
        from websockets.asyncio.client import connect

        if not refresh:
            cached = self._cached_tab(tab_id, cdp_url)
            if cached is not None:
                tid, conn = cached
                self._active_tab_id = tid
                self._enabled_domains = conn.enabled_domains
                return tid, conn

        tabs = await self.list_tabs(cdp_url)
        if not tabs:
            raise RuntimeError("no inspectable CDP page targets found")
        chosen = None
        want = tab_id or self._active_tab_id
        if want:
            chosen = next((t for t in tabs if t["id"] == want), None)
        if chosen is None:
            chosen = tabs[0]
        tid = chosen["id"]
        self._active_tab_id = tid

        existing = self._tabs.get(tid)
        if existing is not None and not existing.reader_task.done():
            self._enabled_domains = existing.enabled_domains
            return tid, existing

        ws = await connect(chosen["ws_url"], max_size=16 * 1024 * 1024, compression=None)
        pending: dict[int, asyncio.Future] = {}

        async def _reader():
            try:
                async for msg in ws:
                    data = json.loads(msg)
                    mid = data.get("id")
                    if mid is not None and mid in pending:
                        fut = pending.pop(mid)
                        if not fut.done():
                            if "error" in data:
                                fut.set_exception(RuntimeError(str(data["error"])))
                            else:
                                fut.set_result(data.get("result", {}))
            except Exception as exc:
                for fut in list(pending.values()):
                    if not fut.done():
                        fut.set_exception(exc)
                pending.clear()

        task = asyncio.create_task(_reader())
        enabled_domains: set[str] = set()
        conn = _TabConn(
            ws_url=chosen["ws_url"],
            ws=ws,
            reader_task=task,
            pending=pending,
            enabled_domains=enabled_domains,
            base_url=_default_cdp_url(cdp_url or self.base_url),
        )
        self._tabs[tid] = conn
        self._enabled_domains = enabled_domains
        return tid, conn

    async def _ensure_domain(
        self, domain: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> str:
        tid, conn = await self._ensure_tab(tab_id=tab_id, cdp_url=cdp_url)
        if domain in conn.enabled_domains:
            return tid
        await self._rpc(f"{domain}.enable", tab_id=tid, cdp_url=cdp_url)
        current = self._tabs.get(tid) or conn
        current.enabled_domains.add(domain)
        self._enabled_domains = current.enabled_domains
        return tid

    async def _rpc(
        self,
        method: str,
        params: dict | None = None,
        *,
        tab_id: str | None = None,
        cdp_url: str | None = None,
        timeout: float = 8.0,
    ) -> tuple[str, Any]:
        payload = params or {}
        refresh = False
        retried = False
        while True:
            tid, conn = await self._ensure_tab(
                tab_id=tab_id, cdp_url=cdp_url, refresh=refresh
            )
            mid = conn.next_id
            conn.next_id += 1
            fut = asyncio.get_running_loop().create_future()
            conn.pending[mid] = fut
            try:
                await conn.ws.send(json.dumps({"id": mid, "method": method, "params": payload}))
            except Exception:
                conn.pending.pop(mid, None)
                if retried:
                    raise
                # A warm socket can die between clicks: list the targets once,
                # reconnect, and resend. Only the send is retried, never a
                # command that may already have reached the browser.
                retried = True
                refresh = True
                await self._drop_tab(tid, conn)
                continue
            try:
                res = await asyncio.wait_for(fut, timeout)
                return tid, res
            except Exception:
                conn.pending.pop(mid, None)
                raise

    async def navigate(
        self, url: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> dict:
        tid = await self._ensure_domain("Page", tab_id=tab_id, cdp_url=cdp_url)
        tid, res = await self._rpc(
            "Page.navigate", {"url": url}, tab_id=tid, cdp_url=cdp_url
        )
        await asyncio.sleep(0.15)
        return {"tab_id": tid, "url": url, "frame_id": res.get("frameId")}

    async def snapshot(
        self,
        *,
        tab_id: str | None = None,
        cdp_url: str | None = None,
        max_nodes: int = 200,
    ) -> dict:
        tid = await self._ensure_domain("Accessibility", tab_id=tab_id, cdp_url=cdp_url)
        await self._ensure_domain("Runtime", tab_id=tid, cdp_url=cdp_url)
        tid, tree = await self._rpc(
            "Accessibility.getFullAXTree", tab_id=tid, cdp_url=cdp_url
        )
        _, info = await self._rpc(
            "Runtime.evaluate",
            {"expression": "({url: location.href, title: document.title})", "returnByValue": True},
            tab_id=tid,
            cdp_url=cdp_url,
        )
        meta = (info.get("result") or {}).get("value") or {}

        refs_list: list[dict] = []
        self._refs = {k: v for k, v in self._refs.items() if v[0] != tid}
        idx = 1
        for node in tree.get("nodes", []):
            if node.get("ignored"):
                continue
            role = ((node.get("role") or {}).get("value") or "").lower()
            name = str((node.get("name") or {}).get("value") or "").strip()
            value = str((node.get("value") or {}).get("value") or "").strip()
            backend_id = node.get("backendDOMNodeId")
            if backend_id is None:
                continue
            if role not in _INTERACTIVE_ROLES and not (role == "statictext" and len(name) > 2):
                continue
            if not name and not value and role not in ("textbox", "searchbox", "combobox"):
                continue
            ref = f"@e{idx}"
            idx += 1
            self._refs[ref] = (tid, int(backend_id))
            item: dict = {"ref": ref, "role": role, "name": name}
            if value:
                item["value"] = value
            refs_list.append(item)
            if len(refs_list) >= max_nodes:
                break

        return {
            "tab_id": tid,
            "url": meta.get("url", ""),
            "title": meta.get("title", ""),
            "refs": refs_list,
        }

    def _resolve_ref(self, ref: str, tab_id: str | None) -> tuple[str, int]:
        key = ref if ref.startswith("@") else f"@{ref}"
        entry = self._refs.get(key)
        if entry is None:
            raise ValueError(f"Unknown browser ref {ref!r}; run freefall_browser(op='snapshot') first")
        return (tab_id or entry[0]), entry[1]

    async def click(
        self, ref: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> dict:
        tid, backend_id = self._resolve_ref(ref, tab_id)
        await self._ensure_domain("DOM", tab_id=tid, cdp_url=cdp_url)
        await self._ensure_domain("Runtime", tab_id=tid, cdp_url=cdp_url)
        try:
            await self._rpc(
                "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_id}, tab_id=tid, cdp_url=cdp_url
            )
            _, box = await self._rpc(
                "DOM.getBoxModel", {"backendNodeId": backend_id}, tab_id=tid, cdp_url=cdp_url
            )
            quad = (box.get("model") or {}).get("content") or []
            if len(quad) >= 8:
                xs = quad[0::2]
                ys = quad[1::2]
                cx = sum(xs) / 4.0
                cy = sum(ys) / 4.0
                for evt in ("mouseMoved", "mousePressed", "mouseReleased"):
                    params: dict[str, Any] = {"type": evt, "x": cx, "y": cy}
                    if evt != "mouseMoved":
                        params["button"] = "left"
                        params["clickCount"] = 1
                    await self._rpc("Input.dispatchMouseEvent", params, tab_id=tid, cdp_url=cdp_url)
                return {"ok": True, "ref": ref, "x": round(cx, 1), "y": round(cy, 1)}
        except Exception:
            pass
        _, resolved = await self._rpc(
            "DOM.resolveNode", {"backendNodeId": backend_id}, tab_id=tid, cdp_url=cdp_url
        )
        obj_id = (resolved.get("object") or {}).get("objectId")
        if not obj_id:
            raise RuntimeError(f"Could not resolve DOM node for {ref}")
        await self._rpc(
            "Runtime.callFunctionOn",
            {"objectId": obj_id, "functionDeclaration": "function(){ this.click(); }"},
            tab_id=tid,
            cdp_url=cdp_url,
        )
        return {"ok": True, "ref": ref, "method": "dom_click"}

    async def fill(
        self, ref: str, text: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> dict:
        tid, backend_id = self._resolve_ref(ref, tab_id)
        await self._ensure_domain("DOM", tab_id=tid, cdp_url=cdp_url)
        await self._ensure_domain("Runtime", tab_id=tid, cdp_url=cdp_url)
        await self._rpc("DOM.focus", {"backendNodeId": backend_id}, tab_id=tid, cdp_url=cdp_url)
        try:
            _, resolved = await self._rpc(
                "DOM.resolveNode", {"backendNodeId": backend_id}, tab_id=tid, cdp_url=cdp_url
            )
            obj_id = (resolved.get("object") or {}).get("objectId")
            if obj_id:
                await self._rpc(
                    "Runtime.callFunctionOn",
                    {
                        "objectId": obj_id,
                        "functionDeclaration": (
                            "function(){ this.focus(); if ('value' in this) { this.value = ''; "
                            "this.dispatchEvent(new Event('input', {bubbles:true})); } }"
                        ),
                    },
                    tab_id=tid,
                    cdp_url=cdp_url,
                )
        except Exception:
            pass
        await self._rpc("Input.insertText", {"text": text}, tab_id=tid, cdp_url=cdp_url)
        return {"ok": True, "ref": ref, "chars": len(text)}

    async def press(
        self, key: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> dict:
        for evt in ("keyDown", "keyUp"):
            await self._rpc(
                "Input.dispatchKeyEvent",
                {"type": evt, "key": key, "text": key if len(key) == 1 else ""},
                tab_id=tab_id,
                cdp_url=cdp_url,
            )
        return {"ok": True, "key": key}

    async def eval(
        self, script: str, *, tab_id: str | None = None, cdp_url: str | None = None
    ) -> Any:
        tid = await self._ensure_domain("Runtime", tab_id=tab_id, cdp_url=cdp_url)
        _, res = await self._rpc(
            "Runtime.evaluate",
            {"expression": script, "returnByValue": True, "awaitPromise": True},
            tab_id=tid,
            cdp_url=cdp_url,
        )
        return (res.get("result") or {}).get("value")

    async def screenshot(
        self, *, tab_id: str | None = None, cdp_url: str | None = None, quality: int = 75
    ) -> str:
        tid = await self._ensure_domain("Page", tab_id=tab_id, cdp_url=cdp_url)
        _, res = await self._rpc(
            "Page.captureScreenshot",
            {"format": "jpeg", "quality": max(30, min(95, int(quality)))},
            tab_id=tid,
            cdp_url=cdp_url,
        )
        return str(res.get("data", ""))
