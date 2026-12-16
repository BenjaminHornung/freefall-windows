"""DexterPointer: a fast pointer lane backed by a dexter-server.

The planner hands over one short instruction (`Click the "Apply" button`).
This client streams the target app's frames and a virtual cursor to a
dexter-server (local MLX on a Mac, or a GPU box) at the server's control rate,
asks for a step every few frames, and turns each step into Freefall command
lines that the caller dispatches through the safety gate and the client.

Privacy: frames come only from the session ring, which the client fills with
target-app frames masked to that app's windows. The session never builds a
pointer without a target app. An optional guard box refuses any frame lit
outside it before it leaves the brain.

The cursor Dexter sees is virtual: the last point this lane commanded. In
background mode the real pointer never moves, so a small arrow is drawn at the
virtual point on each frame sent, like the cursor Dexter was trained to see.
"""
from __future__ import annotations

import asyncio
import ipaddress
import re
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from io import BytesIO
from urllib.parse import urlsplit

from PIL import Image, ImageDraw

from . import wire
from .gestures import Lane, classify, presses_twice, to_px
from .wire import Rect
from ..trace import current_trace

_LEFT_CLICK = re.compile(r"\bleft[-\s]click(s|ed|ing)?\b", re.IGNORECASE)
_LEFT_BUTTON = re.compile(r"\s+(?:with|using) the left (?:mouse )?button\b", re.IGNORECASE)
_QUOTED = re.compile(r'("[^"]*")')


def _plain_click(match: re.Match[str]) -> str:
    word = match.group(0)
    suffix = match.group(1) or ""
    if word.isupper():
        return "CLICK" + suffix.upper()
    if word[:1].isupper():
        return "Click" + suffix
    return "click" + suffix


def normalize_instruction(instruction: str) -> str:
    """Rewrite explicit left-click phrasing to plain click (Dexter issue #6)."""
    parts = _QUOTED.split(instruction)
    for index in range(0, len(parts), 2):
        parts[index] = _LEFT_BUTTON.sub("", _LEFT_CLICK.sub(_plain_click, parts[index]))
    return "".join(parts)


JPEG_QUALITY = 50  # what Dexter's own client sends
LIT = 24
WARMUP_TIMEOUT_S = 240.0  # first MLX forward pass compiles kernels
STEP_TIMEOUT_S = 10.0
OPEN_TIMEOUT_S = 10.0
CURSOR = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]
PRESSES = ("click", "double", "drag", "scroll")


class PointerError(ValueError):
    """Bad pointer config or a dexter-server this client cannot use."""


@dataclass
class PointResult:
    status: str  # done | pressed (dry-run) | impossible | timeout | stopped | error
    detail: str = ""
    steps: int = 0
    step_ms: list[float] = field(default_factory=list)  # request sent -> step received
    inference_ms: list[float] = field(default_factory=list)  # as the server reports it
    lines: list[str] = field(default_factory=list)
    setup_ms: float = 0.0  # connect + view + warmup + session
    first_press_ms: float | None = None  # instruction -> first click-like line
    capture: Rect | None = None
    lane: str = "dexter"  # which pointer lane produced this result

    def summary(self) -> str:
        s = f"pointer {self.status}"
        if self.detail:
            s += f" ({self.detail})"
        if self.step_ms:
            ordered = sorted(self.step_ms)
            s += f", {self.steps} steps, step median {ordered[len(ordered) // 2]:.0f} ms, max {ordered[-1]:.0f} ms"
        if self.inference_ms:
            ordered = sorted(self.inference_ms)
            s += f", inference median {ordered[len(ordered) // 2]:.0f} ms"
        s += f", setup {self.setup_ms:.0f} ms"
        if self.first_press_ms is not None:
            s += f", first press {self.first_press_ms:.0f} ms"
        return s


def check_url(url: str) -> str:
    """Validate a dexter-server URL. Errors never echo the URL: it may hold a secret."""
    try:
        parts = urlsplit(url)
        has_userinfo = parts.username is not None or parts.password is not None or "@" in parts.netloc
    except ValueError:
        raise PointerError("dexter url is not a valid URL") from None
    # First, so no later error can print a URL that carries a key.
    if has_userinfo or "@" in url.split("/ws", 1)[0]:
        raise PointerError("dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead")
    if parts.scheme not in ("ws", "wss") or not parts.hostname:
        raise PointerError(f"dexter url must be ws:// or wss://host:port/ws (got scheme {parts.scheme or 'none'!r})")
    if parts.path != "/ws" or parts.query or parts.fragment:
        raise PointerError("dexter-server speaks on the /ws path only")
    return url


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # any other name may resolve off this Mac


async def probe(url: str, key: str | None = None, timeout: float = 3.0, connect: Callable | None = None) -> str:
    """One config handshake, no frames. Returns a plain status line."""
    pointer = DexterPointer(url, key=key, connect=connect)
    t0 = time.perf_counter()
    try:
        ws = await asyncio.wait_for(pointer._open(), timeout)
    except Exception as exc:
        raise PointerError(f"cannot reach {url} ({type(exc).__name__})") from exc
    try:
        await ws.send(wire.config(pointer.package_version))
        _, cfg = await pointer._expect(ws, {"server_config"}, timeout)
    except PointerError:
        raise
    except Exception as exc:
        raise PointerError(f"{url} answered but not as a dexter-server ({type(exc).__name__}: {str(exc)[:120]})") from exc
    finally:
        try:
            await ws.close()
        except Exception:
            pass
    ms = (time.perf_counter() - t0) * 1000
    return f"model {cfg.model or 'unnamed'}, {cfg.control_hz} Hz, handshake {ms:.0f} ms"


def cleartext_remote(url: str) -> bool:
    """ws:// to a host other than this Mac: frames would cross the network unencrypted."""
    parts = urlsplit(url)
    return parts.scheme == "ws" and not is_loopback(parts.hostname)


_LIT_LUT = [255 if v > LIT else 0 for v in range(256)]


def _rgb_is_lit(px: tuple[int, ...]) -> bool:
    return ((px[0] * 19595 + px[1] * 38470 + px[2] * 7471 + 32768) >> 16) > LIT


def lit_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    if img.mode == "RGB" and img.width >= 2 and img.height >= 2:
        w, h = img.size
        if (
            (_rgb_is_lit(img.getpixel((0, 0))) and _rgb_is_lit(img.getpixel((w - 1, h - 1))))
            or (_rgb_is_lit(img.getpixel((w - 1, 0))) and _rgb_is_lit(img.getpixel((0, h - 1))))
        ):
            return (0, 0, w, h)
    return img.convert("L").point(_LIT_LUT).getbbox()


@dataclass
class _Steps:
    """Request pacing, ported from Dexter's step player."""

    stride: int
    last_request: int | None = None
    awaiting: bool = False
    request_after: int = 0
    steps_end: int = 0
    rows: deque = field(default_factory=deque)  # (frame_id, row) to report as state

    def due(self, frame: int) -> bool:
        if self.last_request is None:
            return True
        return not self.awaiting and frame >= self.request_after and frame - self.last_request >= self.stride

    def requested(self, frame: int) -> None:
        self.last_request = frame
        self.awaiting = True

    def take(self, actions: wire.Actions, frame: int) -> None:
        start = max(frame, self.steps_end)
        end = start + len(actions.rows)
        self.steps_end = end
        self.awaiting = False
        offset = actions.first_frame_id - actions.read_frame_id
        self.request_after = end if presses_twice(actions.rows) else start + max(1, len(actions.rows) - offset)
        self.rows.extend((start + i, row) for i, row in enumerate(actions.rows))


class DexterPointer:
    name = "dexter"

    def __init__(self, url: str, *, key: str | None = None, max_seconds: float = 20.0,
                 guard: Callable[[bytes], None] | None = None, draw_cursor: bool = True,
                 package_version: str = "freefall", connect: Callable | None = None,
                 max_presses: int = 2, max_scrolls: int = 10, persistent: bool = False):
        self.url = check_url(url)
        self.key = key
        self.max_seconds = max_seconds
        self.max_presses = max_presses  # clicks, double clicks, right clicks, drags per instruction
        self.max_scrolls = max_scrolls
        self.guard = guard
        self.draw_cursor = draw_cursor
        self.package_version = package_version
        self._connect = connect
        self.persistent = persistent
        self._pool_ws = None
        self._pool_cfg = None
        self._pool_capture: Rect | None = None
        self._pool_size: tuple[int, int] | None = None
        self._src_cache: OrderedDict[int, tuple[bytes, Image.Image]] = OrderedDict()
        self._crop_cache: tuple[Image.Image, Rect, Image.Image] | None = None
        self._jpeg_buf = BytesIO()

    async def close(self) -> None:
        ws, self._pool_ws = self._pool_ws, None
        self._pool_cfg = None
        self._pool_capture = None
        self._pool_size = None
        self._crop_cache = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def warm(self, timeout: float = 3.0) -> str:
        """One WS config handshake, no frames: proves the lane is reachable."""

        async def handshake() -> str:
            ws = await self._open()
            try:
                await ws.send(wire.config(self.package_version))
                _, cfg = await self._expect(ws, {"server_config"}, timeout)
                return f"ws ok, model {cfg.model or 'unnamed'}, {cfg.control_hz} Hz"
            finally:
                try:
                    await ws.close()
                except Exception:
                    pass

        return await asyncio.wait_for(handshake(), timeout)

    # ------------------------------------------------------------ frames
    def _source(self, frame) -> Image.Image:
        """Decode one ring frame after the guard passed it."""
        if self.guard is not None:
            self.guard(frame.jpeg)
        raw = frame.jpeg
        key = id(raw)
        entry = self._src_cache.get(key)
        if entry is not None and entry[0] == raw:
            self._src_cache.move_to_end(key)
            return entry[1]
        for k, (cached_raw, cached_img) in list(self._src_cache.items()):
            if cached_raw == raw:
                self._src_cache.move_to_end(k)
                return cached_img
        with Image.open(BytesIO(raw), formats=["JPEG"]) as im:
            im.load()
            rgb = im if im.mode == "RGB" else im.convert("RGB")
        self._src_cache[key] = (raw, rgb)
        while len(self._src_cache) > 4:
            self._src_cache.popitem(last=False)
        return rgb

    def _encode_with_patch_restore(self, target: Image.Image, cursor: tuple[int, int] | None) -> bytes:
        buf = self._jpeg_buf
        buf.seek(0)
        buf.truncate(0)
        if self.draw_cursor and cursor is not None:
            cx, cy = cursor[0], cursor[1]
            pts = [(cx + dx, cy + dy) for dx, dy in CURSOR]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0 = max(0, min(xs) - 2)
            y0 = max(0, min(ys) - 2)
            x1 = min(target.width, max(xs) + 3)
            y1 = min(target.height, max(ys) + 3)
            if x1 > x0 and y1 > y0:
                patch = target.crop((x0, y0, x1, y1))
                try:
                    ImageDraw.Draw(target).polygon(pts, fill=(255, 255, 255), outline=(0, 0, 0))
                    target.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=2)
                    return buf.getvalue()
                finally:
                    target.paste(patch, (x0, y0))
        target.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=2)
        return buf.getvalue()

    def _encode(
        self,
        img: Image.Image,
        capture: Rect,
        cursor: tuple[int, int] | None,
        *,
        raw_jpeg: bytes | None = None,
    ) -> bytes:
        full = (
            capture.x == 0
            and capture.y == 0
            and capture.w == img.width
            and capture.h == img.height
        )
        if full:
            if raw_jpeg is not None and (not self.draw_cursor or cursor is None):
                return raw_jpeg
            return self._encode_with_patch_restore(img, cursor)

        crop_cache = self._crop_cache
        if crop_cache is not None and crop_cache[0] is img and crop_cache[1] == capture:
            crop = crop_cache[2]
        else:
            crop = img.crop((capture.x, capture.y, capture.x + capture.w, capture.y + capture.h))
            self._crop_cache = (img, capture, crop)
        local_cursor = None if cursor is None else (cursor[0] - capture.x, cursor[1] - capture.y)
        return self._encode_with_patch_restore(crop, local_cursor)

    # ------------------------------------------------------------ socket
    async def _open(self):
        if self._connect is not None:
            return await self._connect(self.url)
        from websockets.asyncio.client import connect

        headers = {"Authorization": f"Bearer {self.key}"} if self.key else None
        return await connect(self.url, additional_headers=headers, compression=None, max_size=1 << 20,
                             open_timeout=OPEN_TIMEOUT_S, proxy=None)

    @staticmethod
    async def _expect(ws, kinds: set[str], timeout: float):
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise PointerError(f"no {'/'.join(sorted(kinds))} from dexter-server in {timeout:.0f} s")
            kind, value = wire.decode(await asyncio.wait_for(ws.recv(), left))
            if kind in kinds:
                return kind, value
            if kind not in ("obs_ack", "keepalive", "actions"):
                raise PointerError(f"unexpected {kind} from dexter-server")

    # ------------------------------------------------------------ run
    async def point(self, instruction: str, *, frames, dispatch: Callable[[str], Awaitable[bool]],
                    should_stop: Callable[[], bool] = lambda: False, stop_after_press: bool = False) -> PointResult:
        """Run one instruction to done, impossible, timeout or a stop.

        stop_after_press: end with status "pressed" once the first click,
        double click, right click, drag or scroll line ran. Dry-run uses it:
        nothing changes on screen there, so Dexter would never see "done".
        """
        self._stop_after_press = stop_after_press
        clean_instruction = normalize_instruction(instruction)
        trace = current_trace()
        dexter_mark: float | None = None
        if trace is not None:
            trace.note(lane="dexter")

        def traced(result: PointResult) -> PointResult:
            if trace is not None:
                if dexter_mark is not None:
                    trace.add_since("dexter_ms", dexter_mark)
                trace.note(dexter_steps=result.steps)
            return result

        if not clean_instruction.strip():
            return traced(PointResult("error", "empty instruction"))
        t_start = time.perf_counter()
        frame = frames.newest()
        if frame is None:
            return traced(PointResult("error", "no frame"))
        prep_mark = trace.mark() if trace is not None else None
        try:
            img = await asyncio.to_thread(self._source, frame)
        except Exception as exc:
            return traced(PointResult("error", f"frame guard: {exc}"))
        if trace is not None:
            trace.add_since("prep_ms", prep_mark)
            dexter_mark = trace.mark()

        size = (frame.width, frame.height)
        reused = self.persistent and self._pool_ws is not None and self._pool_size == size
        if self.persistent and self._pool_ws is not None and not reused:
            await self.close()

        ws = self._pool_ws if reused else None
        if ws is None:
            try:
                ws = await self._open()
            except Exception as exc:
                return traced(PointResult("error", f"cannot reach dexter-server at {self.url}: {type(exc).__name__}"))
        try:
            result = await self._session(
                ws,
                clean_instruction,
                frames,
                frame,
                img,
                dispatch,
                should_stop,
                t_start,
                reused_cfg=(self._pool_cfg if reused else None),
                reused_capture=(self._pool_capture if reused else None),
            )
            if self.persistent and result.status in ("done", "pressed", "impossible", "stopped", "timeout"):
                self._pool_ws = ws
                self._pool_size = size
            else:
                await self._close_ws(ws)
            return traced(result)
        except (PointerError, wire.WireError) as exc:
            await self.close()
            await self._close_ws(ws)
            return traced(PointResult("error", str(exc)[:300]))
        except (OSError, TimeoutError) as exc:
            await self.close()
            await self._close_ws(ws)
            return traced(PointResult("error", f"dexter-server connection: {type(exc).__name__}"))
        except Exception as exc:  # websockets.ConnectionClosed and friends
            await self.close()
            await self._close_ws(ws)
            return traced(PointResult("error", f"dexter-server: {type(exc).__name__}: {str(exc)[:200]}"))

    @staticmethod
    async def _close_ws(ws) -> None:
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def _session(
        self,
        ws,
        instruction,
        frames,
        frame,
        img,
        dispatch,
        should_stop,
        t_start,
        *,
        reused_cfg=None,
        reused_capture: Rect | None = None,
    ) -> PointResult:
        size = (frame.width, frame.height)
        if reused_cfg is not None and reused_capture is not None:
            cfg = reused_cfg
            capture = reused_capture
        else:
            await ws.send(wire.config(self.package_version))
            _, cfg = await self._expect(ws, {"server_config"}, OPEN_TIMEOUT_S)
            if not cfg.image_on_every_capture or cfg.combine != "play_steps":
                raise PointerError("this dexter-server does not serve a step model")
            display = Rect(0, 0, *size)
            box = await asyncio.to_thread(lit_bbox, img)
            wanted = Rect(box[0], box[1], box[2] - box[0], box[3] - box[1]) if box else display
            await ws.send(wire.view(display, wanted))
            kind, value = await self._expect(ws, {"view_set", "view_refused"}, OPEN_TIMEOUT_S)
            if kind == "view_refused" and wanted != display:
                await ws.send(wire.view(display, display))
                kind, value = await self._expect(ws, {"view_set", "view_refused"}, OPEN_TIMEOUT_S)
            if kind == "view_refused":
                raise PointerError(f"dexter-server refused the {size[0]}x{size[1]} frame: {value}")
            capture = value
            if capture.x < 0 or capture.y < 0 or capture.x + capture.w > size[0] or capture.y + capture.h > size[1]:
                raise PointerError(f"dexter-server set a view {capture} outside the {size[0]}x{size[1]} frame")
            lane_init = Lane(capture, cursor=(capture.x + capture.w // 2, capture.y + capture.h // 2))
            warmup_jpeg = await asyncio.to_thread(
                self._encode, img, capture, lane_init.cursor, raw_jpeg=frame.jpeg
            )
            await ws.send(wire.warmup(warmup_jpeg))
            await self._expect(ws, {"warmup_done"}, WARMUP_TIMEOUT_S)
            if self.persistent:
                self._pool_cfg = cfg
                self._pool_capture = capture

        lane = Lane(capture, cursor=(capture.x + capture.w // 2, capture.y + capture.h // 2))
        sid = "ff_" + uuid.uuid4().hex[:20]
        await ws.send(wire.session("session_begin", sid))
        await self._expect(ws, {"session_ready"}, OPEN_TIMEOUT_S)
        result = PointResult("timeout", capture=capture)
        result.setup_ms = (time.perf_counter() - t_start) * 1000
        try:
            await self._play(ws, sid, cfg, instruction, frames, frame, img, lane, dispatch, should_stop, result)
        finally:
            result.lines = list(lane.sent)
            try:
                await ws.send(wire.session("session_end", sid))
                await self._expect(ws, {"session_ended"}, 2.0)
            except Exception:
                pass
        return result

    async def _play(self, ws, sid, cfg, instruction, frames, frame, img, lane, dispatch, should_stop, result):
        hz = cfg.control_hz
        steps = _Steps(cfg.request_stride)
        queue: asyncio.Queue = asyncio.Queue()
        failed: list[str] = []
        requested_at: dict[int, float] = {}
        state = [0.5, 0.5, 0.0, 0.0, 0.0]
        cx, cy = lane.cursor
        state[0], state[1] = (cx - lane.capture.x) / lane.capture.w, (cy - lane.capture.y) / lane.capture.h
        t0 = time.perf_counter()
        ending: list[str] = []
        used = {False: 0, True: 0}  # click-like presses, scrolls
        dropped: list[str] = []

        def drop(reason: str) -> None:
            """End with an error and send none of the lines still queued."""
            dropped.append(reason)
            result.status, result.detail = "error", reason
            while not queue.empty():
                queue.get_nowait()

        def frame_now() -> int:
            return int((time.perf_counter() - t0) * hz)

        async def sender() -> None:
            # In order, one at a time: each line waits for the gate and the client.
            while True:
                line = await queue.get()
                if line is None or dropped:
                    return
                try:
                    ok = await dispatch(line)
                except Exception as exc:
                    ok = False
                    failed.append(f"{line}: {type(exc).__name__}")
                if not ok:
                    failed.append(line)
                    return
                if result.first_press_ms is None and line.split()[0] in PRESSES:
                    result.first_press_ms = (time.perf_counter() - t0) * 1000
                    if self._stop_after_press:
                        ending.append("pressed")
                        return

        async def receiver() -> None:
            while True:
                kind, value = wire.decode(await ws.recv())
                if kind != "actions":
                    if kind in ("obs_ack", "keepalive"):
                        continue
                    raise PointerError(f"unexpected {kind} during a session")
                if value.session_id != sid:
                    raise PointerError("actions for another session")
                sent = requested_at.pop(value.read_frame_id, None)
                if sent is not None:
                    result.step_ms.append((time.perf_counter() - sent) * 1000)
                result.inference_ms.append(value.inference_ms)
                result.steps += 1
                steps.take(value, frame_now())
                if value.step_status in ("complete", "impossible"):
                    ending.append("done" if value.step_status == "complete" else "impossible")
                    return
                g = classify(value.rows, lane.held, cfg.button_threshold, cfg.scroll_threshold, cfg.scroll_gain)
                for line in lane.lines(g):
                    verb = line.split()[0]
                    used[verb == "scroll"] += verb in PRESSES
                    if used[False] > self.max_presses or used[True] > self.max_scrolls:
                        # The screen did not show the effect Dexter wanted, so it
                        # presses again. Never repeat a click without limit.
                        result.detail = f"press limit ({self.max_presses} clicks, {self.max_scrolls} scrolls) reached"
                        ending.append("stopped")
                        return
                    queue.put_nowait(line)

        await ws.send(wire.instruction(sid, instruction, 0))
        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        seq = frame.seq
        cur_raw_jpeg = frame.jpeg
        cached: tuple = (None, b"")
        last_frame_id = -1
        try:
            while True:
                if ending:
                    result.status = ending[0]
                    break
                if recv_task.done():
                    recv_task.result()  # raises what broke the stream
                    result.status = ending[0] if ending else "error"
                    break
                if failed or send_task.done():
                    result.status, result.detail = "stopped", f"command not run: {failed[0] if failed else '?'}"
                    break
                await asyncio.sleep(0)  # let the sender and receiver run between ticks
                if should_stop():
                    result.status, result.detail = "stopped", "interrupted"
                    break
                if time.perf_counter() - t0 > self.max_seconds:
                    result.status, result.detail = "timeout", f"no done after {self.max_seconds:.0f} s"
                    break
                fid = frame_now()
                if fid <= last_frame_id:
                    await asyncio.sleep((last_frame_id + 1) / hz - (time.perf_counter() - t0))
                    continue
                last_frame_id = fid
                newest = frames.newest()
                if newest is not None and newest.seq != seq:
                    if (newest.width, newest.height) != (frame.width, frame.height):
                        # The app crop changed (window resized or moved to
                        # another display): pending points are in the old frame.
                        drop("frame size changed")
                        break
                    try:
                        img = await asyncio.to_thread(self._source, newest)  # guard every new frame
                    except Exception as exc:
                        drop(f"frame guard refused a frame mid-run: {str(exc)[:200]}")
                        break
                    seq = newest.seq
                    cur_raw_jpeg = newest.jpeg
                while steps.rows and steps.rows[0][0] <= fid:
                    _, row = steps.rows.popleft()
                    state = [row[0], row[1], float(row[2] > cfg.button_threshold),
                             float(row[3] > cfg.button_threshold),
                             row[4] if abs(row[4]) >= cfg.scroll_threshold else 0.0]
                request = steps.due(fid)
                if request:
                    steps.requested(fid)
                    requested_at[fid] = time.perf_counter()
                key = (seq, _cursor_px(state, lane.capture))
                if key != cached[0]:
                    encoded = await asyncio.to_thread(
                        self._encode, img, lane.capture, key[1], raw_jpeg=cur_raw_jpeg
                    )
                    cached = (key, encoded)
                jpeg = cached[1]
                await ws.send(wire.obs(sid, jpeg, tuple(state), fid, fid / hz, request))
                state[4] = 0.0  # a scroll is reported once
        finally:
            recv_task.cancel()
            queue.put_nowait(None)
            await asyncio.gather(recv_task, return_exceptions=True)
            # Let lines already decided finish: they are short and gated.
            try:
                await asyncio.wait_for(send_task, STEP_TIMEOUT_S)
            except (TimeoutError, asyncio.TimeoutError):
                send_task.cancel()
            if failed and result.status not in ("stopped", "error"):
                result.status, result.detail = "stopped", f"command not run: {failed[0]}"


def _cursor_px(state, capture: Rect) -> tuple[int, int]:
    return to_px(state[0], state[1], capture)
