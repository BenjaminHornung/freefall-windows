"""Pointer lane (Dexter): wire format, gesture mapping, a fake dexter-server
over a unix socket, the frame guard and the session wiring. No TCP, no model."""

import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import msgpack
import pytest
from PIL import Image

from ws_test_server import ws_connection, ws_endpoint

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.cli import pointer_check
from freefall.clock import SessionClock
from freefall.commands import Command, Rejected, parse_line
from freefall.config import Config, load_config
from freefall.decide.fake import FakeDecider
from freefall.point import PointerError, get_pointer, guard_for, pointer_url
from freefall.point.dexter import DexterPointer, PointResult, cleartext_remote, normalize_instruction, probe
from freefall.point.gestures import Gesture, Lane, classify
from freefall.point.grounder import GroundPointer, check_ground_url, click_line
from freefall.point.router import (
    DualLanePointer,
    local_click_region_changed,
    route_instruction,
    wants_dexter,
)
from freefall.point.wire import Rect, WireError, decode
from freefall.privacy import box_around
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.server.session import Session
from freefall.types import Frame

W, H = 400, 300
APP = (100, 80, 300, 220)  # the target app's window in frame px; black elsewhere


def masked_jpeg(outside=False):
    im = Image.new("RGB", (W, H), "black")
    im.paste((200, 200, 200), APP)
    if outside:
        im.paste((255, 255, 255), (0, 0, 60, 60))  # something that is not the app
    buf = BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def ring_with(jpeg):
    ring = FrameRing()
    ring.push(Frame(jpeg, W, H, 0.0), seq=1)
    return ring


def pack(kind, **fields):
    return msgpack.packb({"type": kind, **fields}, use_bin_type=True)


SERVER_CONFIG = dict(
    protocol_version=106, control_hz=30,
    image_schedule=dict(request_stride=4, images_per_request=1, image_stride=1, image_on_every_capture=True),
    play=dict(button_threshold=0.5, cursor_deadzone=0.0, scroll_threshold=0.5, scroll_gain=1.0),
    combine=dict(name="play_steps", numbers={}), model="dexter-1-0.8b", allowed_features=[],
)


def rows(x, y, left=(0, 0, 0, 0), right=0, scroll=0):
    return [[x, y, float(left[i]), float(right if i == 0 else 0), float(scroll if i == 0 else 0)] for i in range(4)]


class FakeDexter:
    """Speaks protocol 106. Answers each requested obs with the next scripted step."""

    def __init__(self, steps, capture=Rect(50, 40, 300, 220)):
        self.steps = list(steps)
        self.capture = capture
        self.seen = []  # (type, detail)
        self.obs_sizes = set()

    async def handler(self, ws):
        async for data in ws:
            raw = msgpack.unpackb(data, raw=False)
            kind = raw["type"]
            self.seen.append((kind, {k: v for k, v in raw.items() if k != "frame"}))
            if kind == "config":
                await ws.send(pack("server_config", **SERVER_CONFIG))
            elif kind == "view":
                await ws.send(pack("view_set", capture=self.capture.to_map()))
            elif kind == "warmup":
                self.obs_sizes.add(Image.open(BytesIO(raw["frame"])).size)
                await ws.send(pack("warmup_done"))
            elif kind == "session_begin":
                await ws.send(pack("session_ready", session_id=raw["session_id"]))
            elif kind == "session_end":
                await ws.send(pack("session_ended", session_id=raw["session_id"]))
            elif kind == "obs":
                self.obs_sizes.add(Image.open(BytesIO(raw["frame"])).size)
                await ws.send(pack("obs_ack", session_id=raw["session_id"], frame_id=raw["frame_id"]))
                if raw["request"] and self.steps:
                    step_rows, status = self.steps.pop(0)
                    msg = dict(session_id=raw["session_id"], rows=step_rows, first_frame_id=raw["frame_id"] + 2,
                               read_frame_id=raw["frame_id"], inference_ms=12.5)
                    if status:
                        msg["step_status"] = status
                    await ws.send(pack("actions", **msg))


@asynccontextmanager
async def dexter(steps, **kw):
    fake = FakeDexter(steps, **kw)
    with TemporaryDirectory() as tmp:
        async with ws_endpoint(fake.handler, Path(tmp) / "dx") as connect:
            yield fake, connect


async def run_pointer(steps, *, guard=None, jpeg=None, dispatch_ok=True, **kw):
    lines = []

    async def dispatch(line):
        lines.append(line)
        return dispatch_ok

    async with dexter(steps) as (fake, connect):
        p = DexterPointer("ws://127.0.0.1:8770/ws", guard=guard, max_seconds=3, connect=connect)
        result = await p.point('Click the "Search" button', frames=ring_with(jpeg or masked_jpeg()),
                               dispatch=dispatch, **kw)
    return result, lines, fake


# ------------------------------------------------------------------ wire
def test_decode_rejects_malformed_server_messages():
    kind, cfg = decode(pack("server_config", **SERVER_CONFIG))
    assert kind == "server_config" and cfg.control_hz == 30 and cfg.request_stride == 4
    with pytest.raises(WireError):
        decode(pack("server_config", **{**SERVER_CONFIG, "protocol_version": 105}))
    good = dict(session_id="s1", rows=rows(0.5, 0.5), first_frame_id=3, read_frame_id=1, inference_ms=9.0)
    assert decode(pack("actions", **good))[1].rows[0][:2] == (0.5, 0.5)
    for bad in (
        {**good, "rows": [[0.5, 0.5, 0, 0]]},
        {**good, "rows": [[float("nan"), 0.5, 0, 0, 0]]},
        {**good, "first_frame_id": 1},
        {**good, "step_status": "maybe"},
        {**good, "session_id": "../x"},
        {**good, "rows": [[True, 0.5, 0, 0, 0]]},
    ):
        with pytest.raises(WireError):
            decode(pack("actions", **bad))
    with pytest.raises(WireError):
        decode(b"\xc1not msgpack")
    with pytest.raises(WireError):
        decode(pack("shell", cmd="rm"))


# -------------------------------------------------------------- gestures
def test_classify_reads_each_dexter_gesture():
    assert classify(rows(0.2, 0.3), held=False).kind == "move"
    assert classify(rows(0.2, 0.3, left=(1, 0, 0, 0)), held=False).kind == "click"
    assert classify(rows(0.2, 0.3, left=(1, 0, 1, 0)), held=False).kind == "double"
    assert classify(rows(0.2, 0.3, right=1), held=False).kind == "right"
    up = classify(rows(0.2, 0.3, scroll=1), held=False)
    down = classify(rows(0.2, 0.3, scroll=-1), held=False)
    assert (up.kind, up.ticks, down.ticks) == ("scroll", 1, -1)
    assert classify(rows(0.2, 0.3, left=(1, 1, 1, 1)), held=False).kind == "hold"
    assert classify(rows(0.2, 0.3, left=(1, 1, 1, 1)), held=True).kind == "hold"
    assert classify(rows(0.2, 0.3, left=(1, 0, 0, 0)), held=True).kind == "release"


def test_lane_maps_gestures_to_gated_freefall_lines():
    cap = Rect(50, 40, 300, 200)
    lane = Lane(cap)

    assert lane.lines(Gesture("move", 0.5, 0.5)) == ["move 200 140"]
    assert lane.lines(Gesture("move", 0.501, 0.5)) == []  # under 3 px
    assert lane.lines(Gesture("click", 0.0, 0.0)) == ["click 50 40"]
    assert lane.lines(Gesture("double", 1.0, 1.0)) == ["double 349 239"]  # clamped inside the capture
    assert lane.lines(Gesture("right", 0.5, 0.5)) == ["click 200 140 right"]
    assert lane.lines(Gesture("scroll", 0.5, 0.5, ticks=2)) == ["scroll 200 140 0 -80"]  # up
    assert lane.lines(Gesture("scroll", 0.5, 0.5, ticks=-1)) == ["scroll 200 140 0 40"]  # down
    # A hold presses nothing; the release sends one drag (or a click if it did not move).
    assert lane.lines(Gesture("hold", 0.1, 0.1)) == []
    assert lane.lines(Gesture("hold", 0.5, 0.1)) == []
    assert lane.lines(Gesture("release", 0.9, 0.1)) == ["drag 80 60 320 60"]
    assert lane.lines(Gesture("hold", 0.1, 0.1)) == []
    assert lane.lines(Gesture("release", 0.1, 0.1)) == ["click 80 60"]
    for line in lane.sent:
        assert isinstance(parse_line(line, width=400, height=300), Command), line


def test_point_line_grammar():
    p = parse_line('point "Click the \\"Apply\\" button"')
    assert isinstance(p, Command) and p.verb == "point" and p.args["text"] == 'Click the "Apply" button'
    assert isinstance(parse_line('point ""'), Rejected)
    assert isinstance(parse_line('point "' + "x" * 201 + '"'), Rejected)
    assert parse_line("Point the mouse at the button") is None  # prose


# ------------------------------------------------------------ end to end
def test_pointer_streams_masked_capture_and_maps_steps_to_lines():
    steps = [
        (rows(0.5, 0.5), None),  # move toward the button
        (rows(0.5, 0.5, left=(1, 0, 0, 0)), None),  # click it
        (rows(0.5, 0.5), "complete"),
    ]
    result, lines, fake = asyncio.run(run_pointer(steps))
    assert result.status == "done", result
    assert lines == ["click 200 150"]  # the move is under 3 px from the start point
    assert result.steps == 3 and len(result.step_ms) == 3 and result.inference_ms == [12.5] * 3
    kinds = [k for k, _ in fake.seen]
    assert kinds[:5] == ["config", "view", "warmup", "session_begin", "instruction"]
    assert kinds[-1] == "session_end"
    view = dict(fake.seen)["view"]
    assert view["display"] == {"x": 0, "y": 0, "w": W, "h": H}
    # The view asks for the lit (unmasked) app region only.
    assert abs(view["wanted"]["x"] - APP[0]) <= 2 and abs(view["wanted"]["w"] - (APP[2] - APP[0])) <= 3
    assert fake.obs_sizes == {(300, 220)}  # every frame cropped to the capture the server set
    instruction = [d for k, d in fake.seen if k == "instruction"][0]
    assert instruction["text"] == 'Click the "Search" button'
    obs = [d for k, d in fake.seen if k == "obs"]
    assert all(len(o["state"]) == 5 for o in obs)
    assert [o["frame_id"] for o in obs] == sorted({o["frame_id"] for o in obs})


def test_dry_run_stops_after_the_first_press():
    steps = [(rows(0.2, 0.2), None), (rows(0.2, 0.2, left=(1, 0, 1, 0)), None)] + [(rows(0.2, 0.2), None)] * 20
    result, lines, _ = asyncio.run(run_pointer(steps, stop_after_press=True))
    assert result.status == "pressed" and lines == ["move 110 84", "double 110 84"]
    assert result.first_press_ms is not None


def test_frame_guard_refuses_before_anything_is_sent():
    box = box_around([(APP[0], APP[1], APP[2] - APP[0], APP[3] - APP[1])], 0, 0)
    guard = guard_for(Config(pointer_guard_box=",".join(map(str, box))))
    result, lines, fake = asyncio.run(run_pointer([(rows(0.5, 0.5), "complete")], guard=guard,
                                                  jpeg=masked_jpeg(outside=True)))
    assert result.status == "error" and "frame guard" in result.detail
    assert fake.seen == [] and lines == []  # no connection, no frame
    ok, _, fake = asyncio.run(run_pointer([(rows(0.5, 0.5), "complete")], guard=guard))
    assert ok.status == "done" and fake.obs_sizes


def test_guard_failure_mid_run_has_its_own_error_and_drops_queued_lines():
    box = box_around([(APP[0], APP[1], APP[2] - APP[0], APP[3] - APP[1])], 0, 0)
    guard = guard_for(Config(pointer_guard_box=",".join(map(str, box))))
    ring = ring_with(masked_jpeg())
    lines = []

    async def dispatch(line):
        lines.append(line)
        if len(lines) == 1:
            await asyncio.sleep(0.4)  # the second click gets queued meanwhile
            ring.push(Frame(masked_jpeg(outside=True), W, H, 1.0), seq=2)
            await asyncio.sleep(0.2)
        return True

    steps = [(rows(0.3, 0.3, left=(1, 0, 0, 0)), None), (rows(0.6, 0.6, left=(1, 0, 0, 0)), None)]
    steps += [(rows(0.6, 0.6), None)] * 30

    async def go():
        async with dexter(steps) as (fake, connect):
            p = DexterPointer("ws://127.0.0.1:8770/ws", guard=guard, max_seconds=3, connect=connect)
            return await p.point("Click OK", frames=ring, dispatch=dispatch)

    result = asyncio.run(go())
    assert result.status == "error" and result.detail.startswith("frame guard refused a frame mid-run")
    assert lines == ["click 140 106"]  # the queued second click was dropped


def test_a_denied_line_stops_the_pointer():
    steps = [(rows(0.3, 0.3, left=(1, 0, 0, 0)), None)] + [(rows(0.3, 0.3), None)] * 20
    result, lines, _ = asyncio.run(run_pointer(steps, dispatch_ok=False))
    assert result.status == "stopped" and lines == ["click 140 106"]


def test_repeated_presses_stop_at_the_limit():
    # The app shows no effect (locked screen, slow app): Dexter keeps clicking.
    steps = [(rows(0.3, 0.3, left=(1, 0, 0, 0)), None)] * 20
    result, lines, _ = asyncio.run(run_pointer(steps))
    assert result.status == "stopped" and "press limit" in result.detail
    assert lines == ["click 140 106", "click 140 106"]


def test_unreachable_server_is_an_error_not_a_crash():
    async def refuse(url):
        raise ConnectionRefusedError()

    p = DexterPointer("ws://127.0.0.1:9/ws", connect=refuse)

    async def go():
        return await p.point("Click OK", frames=ring_with(masked_jpeg()), dispatch=None)

    result = asyncio.run(go())
    assert result.status == "error" and "cannot reach" in result.detail


# ---------------------------------------------------------------- brain
class ScriptedPointer:
    name = "scripted"

    def __init__(self, lines, status="done"):
        self.lines, self.status, self.calls = lines, status, []

    async def point(self, instruction, *, frames, dispatch, should_stop, stop_after_press=False):
        self.calls.append((instruction, stop_after_press))
        for line in self.lines:
            if not await dispatch(line):
                return PointResult("stopped", "denied", lines=self.lines)
        return PointResult(self.status, lines=self.lines)


def brain_with(pointer, script):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(masked_jpeg(), W, H, clock.now()))
    ks = KillSwitch()
    backend = DryRunBackend()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    provider = FakeProvider(script=script)
    brain = Brain(provider=provider, decider=decider, ring=ring, executor=Executor(backend, clock, ks),
                  gate=SafetyGate(decider), clock=clock, killswitch=ks, config=BrainConfig(max_turns=2),
                  printer=lambda m: None, pointer=pointer)
    return brain, backend, provider


def test_planner_point_line_runs_pointer_lines_through_the_gate():
    pointer = ScriptedPointer(["move 150 100", "click 200 150"])
    brain, backend, provider = brain_with(pointer, 'point "Click the Search button"\ndone "ok"\n')
    result = asyncio.run(brain.run("search"))
    assert result.status == "done"
    assert pointer.calls == [("Click the Search button", True)]  # dry-run: stop after the press
    gated = [t.command for t in result.timings]
    assert gated[:2] == ["move 150 100  [point 1]", "click 200 150  [point 2]"]
    assert all(t.extra["verdict"] in ("allow", "confirm") for t in result.timings)
    assert [e.kind for e in backend.posted][:4] == ["mouse_move", "mouse_move", "mouse_down", "mouse_up"]
    assert "Pointer lane (available" in provider.calls[0]["messages"][0].content


def test_point_without_a_pointer_feeds_back_and_runs_nothing():
    brain, backend, provider = brain_with(None, ['point "Click OK"\n', 'done "ok"\n'])
    asyncio.run(brain.run("t"))
    assert backend.posted == []
    assert "point is unavailable" in provider.calls[1]["messages"][1].content
    assert "Pointer lane" not in provider.calls[0]["messages"][0].content


def test_pointer_lines_cannot_nest_a_point():
    pointer = ScriptedPointer(['point "again"'])
    brain, backend, _ = brain_with(pointer, 'point "Click OK"\ndone "ok"\n')
    asyncio.run(brain.run("t"))
    assert backend.posted == [] and len(pointer.calls) == 1


def test_background_point_goes_through_session_brain_and_wire_sink(monkeypatch):
    """A point line in background mode: each pointer line gets a cmd id, the
    gate and a computer.commands round trip in background mode; nothing else."""
    from freefall.server import Hub
    from freefall.server.session import HEADER

    pointer = ScriptedPointer(["move 150 100", "click 200 150"])
    monkeypatch.setattr(Session, "pointer", lambda self: pointer if self.target_app else None)

    async def send(ws, kind, **data):
        await ws.send(json.dumps(dict(type=kind, data=data)))

    async def run():
        hub = Hub(Config(provider="fake", decider="fake", stt="fake:search"))
        with TemporaryDirectory() as tmp:
            async with ws_connection(hub.websocket, Path(tmp) / "ws") as ws:
                await send(ws, "session.create", mode="background", modes=["dry-run", "background"],
                           target_app="FixtureApp")
                async with asyncio.timeout(3):
                    while json.loads(await ws.recv())["type"] != "session.created":
                        pass
                await ws.send(HEADER.pack(1, 0.5, 17) + masked_jpeg())
                s = next(iter(hub.sessions))
                await s.ring.wait_first()
                assert s.target_app == "FixtureApp" and s.mode == "background"
                work = asyncio.create_task(s.call("act", lines=['point "Click the Search button"']))
                sent, safety = [], 0
                async with asyncio.timeout(5):
                    while not work.done():
                        try:
                            event = json.loads(await asyncio.wait_for(ws.recv(), 0.2))
                        except TimeoutError:
                            continue
                        data = event["data"]
                        if event["type"] == "computer.safety.started":
                            safety += 1
                        elif event["type"] == "confirm.request":
                            await send(ws, "confirm.reply", confirm_id=data["confirm_id"], approved=True)
                        elif event["type"] == "computer.commands":
                            item = data["cmds"][0]
                            sent.append((item["line"], item["mode"], item.get("target")))
                            await send(ws, "computer.command.results",
                                       results=[dict(cmd_id=item["cmd_id"], at=1, ok=True, error="")])
                return await work, sent, safety

    confirmed, sent, safety = asyncio.run(run())
    assert [(line, mode) for line, mode, _ in sent] == [("move 150 100", "background"), ("click 200 150", "background")]
    assert sent[1][2]["x"] == 200 and sent[1][2]["y"] == 150  # pixels, never a grid rewrite
    assert safety == 2  # one gate per pointer line; the point line itself is never sent
    assert pointer.calls == [("Click the Search button", False)]  # live mode: no stop after press
    assert confirmed[-1].startswith('point "Click the Search button" (pointer done')


# ------------------------------------------------------ config and session
def test_session_builds_a_pointer_only_for_a_target_app_client(monkeypatch):
    cfg = Config(pointer="dexter:ws://127.0.0.1:8770/ws")
    local = Session(cfg)
    assert local.pointer() is None  # local capture is the whole display
    remote = Session(cfg, ws=object())
    assert remote.pointer() is None  # no target app
    remote.target_app = "FixtureApp"
    assert isinstance(remote.pointer(), DexterPointer)
    remote.cfg = Config()
    assert remote.pointer() is None  # off by default

    async def create(target):
        s = Session(cfg, ws=None)
        s.ws = None
        await s.create({"modes": ["dry-run"], "target_app": target})
        return s

    assert asyncio.run(create("FixtureApp")).target_app == "FixtureApp"
    assert asyncio.run(create("")).target_app is None  # no target app: no pointer
    for bad in (5, "x" * 300, "a\nb"):
        with pytest.raises(ValueError):
            asyncio.run(create(bad))


def test_pointer_config_and_url_rules(monkeypatch):
    monkeypatch.setenv("FREEFALL_POINTER", "dexter")
    monkeypatch.setenv("FREEFALL_DEXTER_URL", "ws://127.0.0.1:8770/ws")
    cfg = load_config("/nonexistent.toml")
    assert pointer_url(cfg.pointer, cfg) == "ws://127.0.0.1:8770/ws"
    assert pointer_url("dexter:wss://gpu.example:443/ws", cfg) == "wss://gpu.example:443/ws"
    for bad in ("dexter:http://x/ws", "dexter:ws://x/other", "dexter:ws://x/ws?a=1", "other"):
        with pytest.raises(PointerError):
            pointer_url(bad, cfg)
    with pytest.raises(PointerError):
        pointer_url("dexter", Config())
    assert get_pointer("", cfg) is None and get_pointer("off", cfg) is None
    assert cleartext_remote("ws://10.0.0.5:8765/ws") and not cleartext_remote("ws://127.0.0.1:8770/ws")
    assert not cleartext_remote("wss://gpu.example/ws")
    for local in ("ws://127.0.0.2:8770/ws", "ws://localhost:8770/ws", "ws://[::1]:8770/ws"):
        assert not cleartext_remote(local) and pointer_url("dexter:" + local, cfg)
    assert cleartext_remote("ws://gpu.local:8765/ws")  # a name may resolve anywhere
    with pytest.raises(PointerError, match="userinfo|user or password"):
        pointer_url("dexter:wss://" + "me:secret" + chr(64) + "gpu.example/ws", cfg)  # user:pass in the URL


def test_url_errors_never_print_a_secret():
    from freefall.point.dexter import check_url

    at = chr(64)
    bad = [
        "http://user:hunter2" + at + "gpu.example/ws",  # wrong scheme and a password
        "wss://user:hunter2" + at + "gpu.example/ws",
        "user:hunter2" + at + "gpu.example/ws",  # no scheme at all
        "ftp://hunter2" + at + "gpu.example",
        "ws://hunter2" + at + "gpu.example:99999/ws",
        "ws://[hunter2/ws",  # not a URL
        "http://hunter2.example/ws",  # wrong scheme: the host must not be echoed either
    ]
    for url in bad:
        with pytest.raises(PointerError) as caught:
            check_url(url)
        assert "hunter2" not in str(caught.value), (url, str(caught.value))
        with pytest.raises(PointerError) as caught:
            pointer_url("dexter:" + url, Config())
        assert "hunter2" not in str(caught.value)
        line, fix = pointer_check(Config(pointer="dexter:" + url))
        assert "hunter2" not in line and "hunter2" not in (fix or "")


def test_remote_cleartext_needs_an_explicit_opt_in(monkeypatch):
    cfg = load_config("/nonexistent.toml")
    with pytest.raises(PointerError, match="unencrypted"):
        pointer_url("dexter:ws://10.0.0.5:8765/ws", cfg)
    with pytest.raises(PointerError, match="unencrypted"):
        pointer_url("dexter:ws://gpu.example:8765/ws", cfg)
    monkeypatch.setenv("FREEFALL_DEXTER_ALLOW_CLEARTEXT", "1")
    cfg = load_config("/nonexistent.toml")
    assert cfg.dexter_allow_cleartext is True
    assert pointer_url("dexter:ws://10.0.0.5:8765/ws", cfg) == "ws://10.0.0.5:8765/ws"


def test_doctor_pointer_check():
    line, fix = pointer_check(Config())
    assert line.startswith("off") and fix is None
    line, fix = pointer_check(Config(pointer="dexter"))
    assert "MISCONFIGURED" in line and "FREEFALL_DEXTER_URL" in fix

    async def up(url, key):
        return "model dexter-1-0.8b, 30 Hz, handshake 4 ms"

    async def down(url, key):
        raise PointerError("cannot reach it")

    line, fix = pointer_check(Config(pointer="dexter:ws://127.0.0.1:8770/ws"), probe=up)
    assert "ok, model dexter-1-0.8b" in line and fix is None
    line, fix = pointer_check(Config(pointer="dexter:ws://10.1.2.3:8765/ws"), probe=up)
    assert "MISCONFIGURED" in line and "unencrypted" in fix
    line, fix = pointer_check(Config(pointer="dexter:ws://10.1.2.3:8765/ws", dexter_allow_cleartext=True), probe=up)
    assert "WARNING" in line and "unencrypted" in line and fix is None
    line, fix = pointer_check(Config(pointer="dexter:ws://127.0.0.1:8770/ws"), probe=down)
    assert "NOT REACHABLE" in line and "dexter-server" in fix


def test_probe_handshake_sends_no_frames():
    async def go():
        async with dexter([]) as (fake, connect):
            status = await probe("ws://127.0.0.1:8770/ws", connect=connect)
            return status, fake

    status, fake = asyncio.run(go())
    assert "dexter-1-0.8b" in status and "30 Hz" in status
    assert [k for k, _ in fake.seen] == ["config"]


def test_mcp_point_tool_quotes_the_instruction():
    from freefall.mcp import build

    class Bridge:
        async def call(self, op, **args):
            self.last = (op, args)
            return ["ok"]

        async def close(self):
            pass

    bridge = Bridge()
    server = build(bridge)

    async def go():
        return await server.call_tool("freefall_point", {"instruction": 'Click "Apply" \\ now'})

    asyncio.run(go())
    op, args = bridge.last
    assert op == "act"
    parsed = parse_line(args["lines"][0])
    assert parsed.verb == "point" and parsed.args["text"] == 'Click "Apply" \\ now'
    assert json.dumps(args)  # plain data over the control channel


def test_normalize_instruction_preserves_quotes():
    assert normalize_instruction('Left-click the "Left-click" button') == 'Click the "Left-click" button'
    assert normalize_instruction("left click Save with the left mouse button") == "click Save"


def test_persistent_pointer_reuses_warmed_websocket():
    steps = [
        (rows(0.5, 0.5, left=(1, 0, 0, 0)), "complete"),
        (rows(0.4, 0.4, left=(1, 0, 0, 0)), "complete"),
    ]

    async def go():
        lines = []

        async def dispatch(line):
            lines.append(line)
            return True

        async with dexter(steps) as (fake, connect):
            p = DexterPointer("ws://127.0.0.1:8770/ws", max_seconds=3, connect=connect, persistent=True)
            try:
                r1 = await p.point("Click A", frames=ring_with(masked_jpeg()), dispatch=dispatch)
                r2 = await p.point("Left-click B", frames=ring_with(masked_jpeg()), dispatch=dispatch)
                return r1, r2, fake
            finally:
                await p.close()

    r1, r2, fake = asyncio.run(go())
    assert r1.status == "done" and r2.status == "done"
    kinds = [k for k, _ in fake.seen]
    assert kinds.count("config") == 1 and kinds.count("view") == 1 and kinds.count("warmup") == 1
    assert kinds.count("session_begin") == 2 and kinds.count("session_end") == 2
    texts = [d["text"] for k, d in fake.seen if k == "instruction"]
    assert texts == ["Click A", "Click B"]


# ------------------------------------------------------- dual-lane router
class FakeLane:
    def __init__(self, lines=(), *, status="done", detail="", lane="dexter"):
        self.lines = list(lines)
        self.status = status
        self.detail = detail
        self.lane = lane
        self.calls = []

    async def point(self, instruction, *, frames, dispatch, should_stop=lambda: False,
                    stop_after_press=False):
        self.calls.append(str(instruction))
        sent = []
        for line in self.lines:
            ok = await dispatch(line)
            sent.append(line)
            if not ok:
                return PointResult("stopped", "denied", lines=sent, lane=self.lane)
        return PointResult(self.status, self.detail, lines=sent, lane=self.lane)


@pytest.mark.parametrize(
    "instruction",
    [
        "drag the slider to 80",
        "slider handle left",
        "resize the window",
        "scroll until Save",
        "scroll bis Ende",
        "draw a box around the icon",
        "zeichne einen Kreis",
        "hold the mouse button",
        "hover then click Save",
    ],
)
def test_auto_routes_servo_instructions_to_dexter_without_touching_ground(instruction):
    ground = FakeLane(["click 10 10"], lane="ground")
    dexter = FakeLane(["drag 10 10 50 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(
        router.point(instruction, frames=ring_with(masked_jpeg()), dispatch=dispatch)
    )
    assert wants_dexter(instruction)
    assert ground.calls == [] and dexter.calls == [instruction]
    assert result.status == "done" and lines == ["drag 10 10 50 50"]


@pytest.mark.parametrize(
    "instruction",
    [
        "scroll down",
        "scroll bis Ende",
        "Scrolle nach unten",
        "hover over the File menu",
        "Move the mouse to the Save icon",
        "Ziehe den Regler nach rechts",
        "Verschiebe das Fenster",
        "Schieberegler auf 50",
        "drag the slider",
        "draw a house",
    ],
)
def test_auto_rejects_continuous_nonclick_instructions_to_dexter(instruction):
    ground = FakeLane(["click 10 10"], lane="ground")
    dexter = FakeLane(["click 40 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(
        router.point(instruction, frames=ring_with(masked_jpeg()), dispatch=dispatch)
    )
    assert wants_dexter(instruction) and route_instruction(instruction) == "dexter"
    assert ground.calls == [] and dexter.calls == [instruction]
    assert lines == ["click 40 50"] and result.lane == "dexter"


@pytest.mark.parametrize(
    "instruction",
    [
        'Click the "Draw" tab',
        'Click the "Connect" button',
        'Click the "Scroll" button',
        'Klicke auf "Speichern"',
        "Double-click the Paint icon",
        "Rechtsklick auf die Taskleiste",
        "\u00d6ffne Einstellungen",
    ],
)
def test_auto_accepts_discrete_click_verbs_and_strips_quoted_labels(instruction):
    ground = FakeLane(["click 20 30"], lane="ground")
    dexter = FakeLane(["click 40 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    ring = ring_with(masked_jpeg())
    lines = []

    async def dispatch(line):
        lines.append(line)
        if len(lines) == 1:
            ring.push(Frame(masked_jpeg(), W, H, 1.0), seq=2)
        return True

    result = asyncio.run(router.point(instruction, frames=ring, dispatch=dispatch))
    assert route_instruction(instruction) == "ground" and not wants_dexter(instruction)
    assert ground.calls == [instruction] and dexter.calls == []
    assert lines == ["click 20 30"] and result.lane == "ground"


def _jpeg(im: Image.Image, quality: int = 85) -> bytes:
    buf = BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def test_local_click_region_changed_ignores_distant_clock_tick_and_sees_click_box():
    base = Image.new("RGB", (320, 240), (40, 90, 180))
    far = base.copy()
    far.paste((250, 250, 250), (0, 0, 24, 24))  # ticking corner clock
    local = base.copy()
    local.paste((250, 250, 250), (140, 100, 180, 140))  # inside +/-48 px of (160, 120)

    before, distant, changed = _jpeg(base), _jpeg(far), _jpeg(local)
    assert local_click_region_changed(before, distant, 160, 120) is False
    assert local_click_region_changed(before, changed, 160, 120) is True


def test_dual_lane_verifies_click_box_not_global_frame_changes():
    base = Image.new("RGB", (W, H), (40, 90, 180))
    far = base.copy()
    far.paste((250, 250, 250), (0, 0, 24, 24))
    local = base.copy()
    local.paste((250, 250, 250), (150, 110, 175, 135))
    before, distant, changed = _jpeg(base), _jpeg(far), _jpeg(local)

    class ClickLane(FakeLane):
        def __init__(self, lines=()):
            super().__init__(lines, lane="ground")
            self.x = 160
            self.y = 120

        async def point(self, instruction, *, frames, dispatch, should_stop=lambda: False,
                        stop_after_press=False):
            result = await super().point(
                instruction,
                frames=frames,
                dispatch=dispatch,
                should_stop=should_stop,
                stop_after_press=stop_after_press,
            )
            result.x, result.y = self.x, self.y
            return result

    async def verify(after_jpeg):
        ground = ClickLane(["click 160 120"])
        dexter = FakeLane(["click 40 50"], lane="dexter")
        router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
        ring = ring_with(before)
        lines = []

        async def dispatch(line):
            lines.append(line)
            if len(lines) == 1:
                ring.push(Frame(after_jpeg, W, H, 1.0), seq=2)
            return True

        result = await router.point("Click Save", frames=ring, dispatch=dispatch)
        return ground, dexter, lines, result

    ground, dexter, lines, result = asyncio.run(verify(distant))
    assert ground.calls == ["Click Save"] and dexter.calls == ["Click Save"]
    assert lines == ["click 160 120", "click 40 50"] and result.lane == "dexter"

    ground, dexter, lines, result = asyncio.run(verify(changed))
    assert ground.calls == ["Click Save"] and dexter.calls == []
    assert lines == ["click 160 120"] and result.lane == "ground"


def test_auto_click_routes_to_ground_and_skips_dexter_when_frame_changes():
    ground = FakeLane(["click 20 30"], lane="ground")
    dexter = FakeLane(["click 40 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    ring = ring_with(masked_jpeg())
    lines = []

    async def dispatch(line):
        lines.append(line)
        if len(lines) == 1:
            ring.push(Frame(masked_jpeg(), W, H, 1.0), seq=2)
        return True

    result = asyncio.run(
        router.point('Click the "Save" button', frames=ring, dispatch=dispatch)
    )
    assert ground.calls == ['Click the "Save" button'] and dexter.calls == []
    assert lines == ["click 20 30"] and result.lines == ["click 20 30"]
    assert result.status == "done" and result.lane == "ground"


@pytest.mark.parametrize(
    "status, detail",
    [("error", "not_found"), ("error", "low_confidence"), ("error", "busy"), ("timeout", "timeout")],
)
def test_ground_failure_falls_back_cleanly_to_dexter(status, detail):
    ground = FakeLane([], status=status, detail=detail, lane="ground")
    dexter = FakeLane(["click 40 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(router.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch))
    assert ground.calls == ["Click Save"] and dexter.calls == ["Click Save"]
    assert lines == ["click 40 50"] and result.lane == "dexter"
    assert result.lines == ["click 40 50"]


def test_ground_click_without_frame_change_falls_back_once_and_shares_press_budget():
    ground = FakeLane(["click 20 30"], lane="ground")
    dexter = FakeLane(["click 1 1", "click 2 2", "click 3 3"], lane="dexter")
    router = DualLanePointer(ground, dexter, max_presses=2, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(
        router.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch)
    )
    assert ground.calls == ["Click Save"] and dexter.calls == ["Click Save"]  # at most one fallback
    assert lines == ["click 20 30", "click 1 1"]  # combined budget of 2 presses
    assert len(lines) == 2 <= router.max_presses
    assert result.lines == ["click 20 30", "click 1 1", "click 2 2"]


def test_ground_click_without_frame_change_skips_fallback_when_press_budget_is_spent():
    ground = FakeLane(["click 20 30"], lane="ground")
    dexter = FakeLane(["click 9 9"], lane="dexter")
    router = DualLanePointer(ground, dexter, max_presses=1, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(
        router.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch)
    )
    assert ground.calls == ["Click Save"] and dexter.calls == []
    assert lines == ["click 20 30"] and result.status == "done"


def test_explicit_lane_override_takes_precedence_over_routing_and_fallback():
    ground = FakeLane([], status="error", detail="not_found", lane="ground")
    dexter = FakeLane(["click 40 50"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)

    async def dispatch(line):
        return True

    only_ground = asyncio.run(
        router.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch, lane="ground")
    )
    assert ground.calls == ["Click Save"] and dexter.calls == []
    assert only_ground.detail == "not_found" and only_ground.lane == "ground"

    ground2 = FakeLane(["click 10 10"], lane="ground")
    dexter2 = FakeLane(["drag 1 2 3 4"], lane="dexter")
    router2 = DualLanePointer(ground2, dexter2, verify_timeout_s=0.01)
    only_dexter = asyncio.run(
        router2.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch, lane="dexter")
    )
    assert ground2.calls == [] and dexter2.calls == ["Click Save"]
    assert only_dexter.lane == "dexter"


def test_point_via_grammar_and_instruction_lane_survive_brain_dispatch():
    prefixed = parse_line('point via=ground "Click OK"')
    assert isinstance(prefixed, Command)
    assert prefixed.args["text"] == "Click OK"
    assert prefixed.args["via"] == "ground" and prefixed.args["lane"] == "ground"
    assert getattr(prefixed.args["text"], "lane") == "ground"
    trailing = parse_line('point "Click OK" via=dexter')
    assert isinstance(trailing, Command) and trailing.args["via"] == "dexter"
    assert isinstance(parse_line('point via=elsewhere "Click OK"'), Rejected)
    assert isinstance(parse_line('point via=ground ""'), Rejected)

    ground = FakeLane(["click 1 1"], lane="ground")
    dexter = FakeLane(["click 2 2"], lane="dexter")
    router = DualLanePointer(ground, dexter, verify_timeout_s=0.01)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    result = asyncio.run(
        router.point(trailing.args["text"], frames=ring_with(masked_jpeg()), dispatch=dispatch)
    )
    assert ground.calls == [] and dexter.calls == ["Click OK"]
    assert lines == ["click 2 2"] and result.lane == "dexter"


# ------------------------------------------------------------ grounder lane
def test_ground_url_validation_rejects_remote_http_and_never_echoes_secrets():
    for url in ("http://127.0.0.1:8771", "http://localhost:8771", "http://[::1]:8771",
                "https://gpu.example:8771/"):
        assert check_ground_url(url)
    for bad in ("http://10.0.0.5:8771", "ftp://127.0.0.1:8771", "http://127.0.0.1:8771/v1",
                "http://127.0.0.1:8771/?x=1"):
        with pytest.raises(PointerError):
            check_ground_url(bad)
    with pytest.raises(PointerError) as caught:
        check_ground_url("http://user:hunter2@127.0.0.1:8771")
    assert "hunter2" not in str(caught.value)


def test_ground_pointer_posts_authenticated_frame_and_infers_click(monkeypatch):
    monkeypatch.setenv("DEXTER_SERVER_KEY", "test-server-key")
    seen = []

    def handler(request):
        seen.append(request)
        assert str(request.url) == "http://127.0.0.1:8771/v1/ground"
        assert request.headers["authorization"] == "Bearer test-server-key"
        body = json.loads(request.content)
        assert body["instruction"] == "Double-click the file"
        assert body["min_confidence"] == 0.4
        assert body["image_jpeg_b64"]
        return httpx.Response(200, json={
            "found": True, "x": 25, "y": 35, "confidence": 0.9,
            "model": "holo-0.8b", "timings": {"total_ms": 12.5}, "tokens": 8,
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    pointer = GroundPointer("http://127.0.0.1:8771", min_confidence=0.4, client=client)
    lines = []

    async def dispatch(line):
        lines.append(line)
        return True

    async def go():
        try:
            return await pointer.point(
                "Double-click the file", frames=ring_with(masked_jpeg()), dispatch=dispatch
            )
        finally:
            await client.aclose()

    result = asyncio.run(go())
    assert len(seen) == 1
    assert result.status == "done" and result.lane == "ground"
    assert result.x == 25 and result.y == 35
    assert lines == ["double 25 35"] and result.lines == ["double 25 35"]
    assert result.steps == 1 and result.inference_ms == [12.5]
    assert click_line("Right-click the row", 4, 5) == "click 4 5 right"
    assert click_line("right-click the row", 4, 5) == "click 4 5 right"
    assert click_line("Doppelklick auf das Symbol", 7, 8) == "double 7 8"
    assert click_line("Rechtsklick auf die Taskleiste", 9, 10) == "click 9 10 right"


def test_ground_pointer_maps_failure_responses_and_guard_refusal():
    responses = [
        httpx.Response(503, json={"reason": "busy: dexter session"}),
        httpx.Response(200, json={"found": False, "reason": "not_found"}),
        httpx.Response(200, json={"found": False, "reason": "low_confidence"}),
        httpx.Response(200, json={"found": True, "x": 25, "y": 35, "confidence": 0.2}),
    ]

    def handler(request):
        return responses.pop(0)

    async def dispatch(line):
        return True

    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pointer = GroundPointer("http://127.0.0.1:8771", min_confidence=0.5, client=client)
        try:
            return [
                await pointer.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch)
                for _ in range(4)
            ]
        finally:
            await client.aclose()

    results = asyncio.run(go())
    assert [(r.status, r.detail) for r in results] == [
        ("error", "busy"),
        ("error", "not_found"),
        ("error", "low_confidence"),
        ("error", "low_confidence"),
    ]

    calls = []

    def guard(_jpeg):
        raise ValueError("outside guard box")

    def handler_should_not_run(request):
        calls.append(request)
        return httpx.Response(200, json={"found": True, "x": 1, "y": 1, "confidence": 1.0})

    async def go_guard():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler_should_not_run))
        pointer = GroundPointer("http://127.0.0.1:8771", guard=guard, client=client)
        try:
            return await pointer.point("Click Save", frames=ring_with(masked_jpeg()), dispatch=dispatch)
        finally:
            await client.aclose()

    blocked = asyncio.run(go_guard())
    assert blocked.status == "error" and "frame guard" in blocked.detail
    assert calls == []


def test_ground_probe_reads_health_endpoint(monkeypatch):
    from freefall.point import grounder

    real_client = grounder.httpx.AsyncClient

    def handler(request):
        assert str(request.url) == "http://127.0.0.1:8771/v1/health"
        return httpx.Response(200, json={
            "ok": True, "lanes": ["dexter", "ground"], "resident": "ground",
            "graphs_active": {"dexter": True, "ground": False},
            "vram": {"cap_mb": 4096, "reserved_mb": 1200, "free_mb": 2000},
        })

    monkeypatch.setattr(
        grounder.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    status = asyncio.run(grounder.probe("http://127.0.0.1:8771"))
    assert "resident=ground" in status and "ground" in status and "4096" in status


def test_ground_config_get_pointer_and_doctor_probe_health(monkeypatch):
    monkeypatch.setenv("FREEFALL_POINTER", "auto")
    monkeypatch.setenv("FREEFALL_GROUND_URL", "http://127.0.0.1:8771")
    monkeypatch.setenv("FREEFALL_GROUND_MIN_CONFIDENCE", "0.35")
    monkeypatch.setenv("FREEFALL_GROUND_TIMEOUT_S", "1.5")
    monkeypatch.setenv("FREEFALL_GROUND_FALLBACK", "dexter")
    monkeypatch.setenv("FREEFALL_GROUND_VERIFY_CHANGE", "0")
    monkeypatch.setenv("FREEFALL_DEXTER_URL", "ws://127.0.0.1:8770/ws")
    cfg = load_config("/nonexistent.toml")
    assert cfg.pointer == "auto" and cfg.ground_url == "http://127.0.0.1:8771"
    assert cfg.ground_min_confidence == 0.35 and cfg.ground_timeout_s == 1.5
    assert cfg.ground_fallback == "dexter" and cfg.ground_verify_change is False

    pointer = get_pointer(cfg.pointer, cfg)
    assert isinstance(pointer, DualLanePointer)
    assert isinstance(pointer.ground, GroundPointer) and isinstance(pointer.dexter, DexterPointer)
    assert isinstance(get_pointer("ground:http://127.0.0.1:8771", cfg), GroundPointer)
    assert isinstance(get_pointer("ground", Config()), GroundPointer)
    with pytest.raises(PointerError):
        pointer_url("ground:http://10.0.0.5:8771", cfg)

    async def up(url, key):
        return "health ok, resident=none, lanes=ground,dexter"

    async def down(url, key):
        raise PointerError("cannot reach it")

    line, fix = pointer_check(Config(pointer="ground"), probe=up)
    assert "http://127.0.0.1:8771 ok, health ok" in line and fix is None
    line, fix = pointer_check(
        Config(pointer="auto", dexter_url="ws://127.0.0.1:8770/ws"), probe=up
    )
    assert "ground:" in line and "dexter:" in line and fix is None
    line, fix = pointer_check(Config(pointer="ground"), probe=down)
    assert "NOT REACHABLE" in line and "ground" in fix.lower()


def test_mcp_point_lane_parameter_emits_via_prefix_and_keeps_default_line():
    from freefall.mcp import build

    class Bridge:
        def __init__(self):
            self.calls = []

        async def call(self, op, **args):
            self.calls.append((op, args))
            return ["ok"]

        async def close(self):
            pass

    bridge = Bridge()
    server = build(bridge)
    fn = server._tool_manager._tools["freefall_point"].fn

    async def go():
        await fn(instruction='Click "Save"', lane="ground")
        await fn(instruction='Click "Save"')

    asyncio.run(go())
    assert bridge.calls[0][0] == "act"
    assert bridge.calls[0][1]["lines"] == ['point via=ground "Click \\"Save\\""']
    assert bridge.calls[1][1]["lines"] == ['point "Click \\"Save\\""']


def test_doctor_dexter_hint_uses_fp8_and_cuda_graphs(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "platform", "win32")

    async def down(url, key):
        raise PointerError("cannot reach it")

    line, fix = pointer_check(
        Config(pointer="dexter", dexter_url="ws://127.0.0.1:8770/ws"), probe=down
    )
    assert "NOT REACHABLE" in line and fix is not None
    assert "--quantize fp8_w8a8 --cuda-graphs" in fix
    assert "bf16" not in fix


def test_router_accepts_ground_click_when_uia_changes_outside_click_box():
    from freefall.point.router import DualLanePointer

    def solid_jpeg(width=240, height=160, color=(40, 40, 40), patch=None):
        img = Image.new("RGB", (width, height), color)
        if patch is not None:
            x0, y0, x1, y1, pcolor = patch
            for px in range(x0, x1):
                for py in range(y0, y1):
                    img.putpixel((px, py), pcolor)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    class CoordGround:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y
            self.calls = 0

        async def point(self, instruction, *, frames, dispatch, should_stop=lambda: False, stop_after_press=False):
            self.calls += 1
            await dispatch(f"click {self.x} {self.y}")
            res = PointResult("done", "", lines=[f"click {self.x} {self.y}"], lane="ground")
            res.x = self.x
            res.y = self.y
            return res

    before_jpg = solid_jpeg()
    after_jpg = solid_jpeg(patch=(10, 60, 40, 90, (220, 20, 20)))

    ring1 = FrameRing()
    ring1.push(Frame(before_jpg, 240, 160, 0.0, changed=True))
    ui_calls = []

    async def ui_changed(fresh: bool):
        ui_calls.append(fresh)
        return (("e1", "Farbe 1: Schwarz"),) if not fresh else (("e1", "Farbe 1: Dunkelrot"),)

    ground1 = CoordGround(200, 80)
    dexter1 = FakeLane(lines=["click 200 80"], lane="dexter")
    router1 = DualLanePointer(ground1, dexter1, verify_change=True, verify_timeout_s=0.1, ui_snapshot_fn=ui_changed)

    async def dispatch1(line):
        ring1.push(Frame(after_jpg, 240, 160, 0.1, changed=True))
        return True

    res1 = asyncio.run(router1.point("Click the dark red swatch", frames=ring1, dispatch=dispatch1))
    assert res1.lane == "ground"
    assert dexter1.calls == []
    assert ui_calls == [False, True]

    ring2 = FrameRing()
    ring2.push(Frame(before_jpg, 240, 160, 0.0, changed=True))

    async def ui_unchanged(fresh: bool):
        return (("e1", "Farbe 1: Schwarz"),)

    ground2 = CoordGround(200, 80)
    dexter2 = FakeLane(lines=["click 200 80"], lane="dexter")
    router2 = DualLanePointer(ground2, dexter2, verify_change=True, verify_timeout_s=0.1, ui_snapshot_fn=ui_unchanged)

    async def dispatch2(line):
        ring2.push(Frame(after_jpg, 240, 160, 0.1, changed=True))
        return True

    res2 = asyncio.run(router2.point("Click the dark red swatch", frames=ring2, dispatch=dispatch2))
    assert res2.lane == "dexter"
    assert len(dexter2.calls) == 1


