"""CPU-only tests for the GPU slot, the HTTP front and the new serve options.

Nothing here touches CUDA: the memory probe is a fake, the slot's own probe
reads zero MB when CUDA is unavailable, and the grounder is a fake that follows
the GroundRunner contract. Run with CUDA_VISIBLE_DEVICES=-1 to keep it that way.
"""

import asyncio
import base64
import contextlib
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from click.testing import CliRunner

import dexter_server
from dexter_model import grounder as grounder_module
from dexter_server import gpu_slot as gpu_slot_module
from dexter_server import runner as runner_module
from dexter_server import server as cli
from dexter_server.config import GROUND_ROUTE, HEALTH_ROUTE
from dexter_server.gpu_slot import (
    ResidentSlot,
    SlotBusyError,
    VramBudget,
    VramBudgetError,
    apply_vram_cap,
    device_total_mb,
    lane_peak_estimates_mb,
    peak_reserved_mb,
    resolve_quantize,
    validate_lane_budget,
)
from dexter_server.runner import Fire, FireResult, ModelDirError, ModelRunner, Runner

JPEG = b"\xff\xd8\xff\xe0 a jpeg body \xff\xd9"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FixedMemory:
    """Stands in for the CUDA counters, so a switch can be held up on purpose."""

    def __init__(self, reserved_mb: float = 0.0) -> None:
        self.reserved = reserved_mb

    def reserved_mb(self) -> float:
        return self.reserved


class RecordingRunner:
    """A lane runner that writes sleep and wake into a shared log."""

    def __init__(self, name: str, log: list[str], *, graphs_active: bool = False):
        self.name = name
        self.log = log
        self.graphs_active = graphs_active
        self.sleeps = 0
        self.wakes = 0
        self._asleep = False

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    def sleep(self) -> bool:
        self.log.append(f"{self.name}.sleep")
        self.sleeps += 1
        self._asleep = True
        return True

    def wake(self) -> bool:
        self.log.append(f"{self.name}.wake")
        self.wakes += 1
        self._asleep = False
        return True


class FakeGroundRunner:
    """The W2 contract, with no model behind it."""

    def __init__(self, estimate_mb: int = 2740, result: object | None = None) -> None:
        self.estimate_mb = estimate_mb
        self.result = result
        self.estimate_calls: list[tuple[str, str]] = []
        self.requests: list[object] = []
        self.sleeps = 0
        self.wakes = 0
        self.graphs_active = False
        self._asleep = False

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    def peak_estimate_mb(self, model: str, quantize: str) -> int:
        self.estimate_calls.append((model, quantize))
        return self.estimate_mb

    def load(self, model, device, quantize, cuda_graphs) -> "FakeGroundRunner":
        return self

    def run(self, request):
        self.requests.append(request)
        assert self.result is not None
        return self.result

    def sleep(self) -> bool:
        self.sleeps += 1
        self._asleep = True
        return True

    def wake(self) -> bool:
        self.wakes += 1
        self._asleep = False
        return True


class RecordingRequest:
    """Stands in for GroundRequest, keeping the fields the server fills in."""

    def __init__(self, **fields) -> None:
        self.fields = fields


def ground_result(**changes) -> SimpleNamespace:
    fields = {
        "found": True,
        "x": 716,
        "y": 91,
        "norm": (716, 91),
        "confidence": 0.93,
        "model": "holo-0.8b",
        "timings": {"decode_ms": 12.5, "total_ms": 240.0},
        "tokens": 12,
        "reason": None,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def two_lane_slot(memory=None, *, timeout_s: float = 0.05):
    slot = ResidentSlot(
        cap_mb=4096,
        lanes=("dexter", "ground"),
        memory=memory if memory is not None else FixedMemory(0.0),
        timeout_s=timeout_s,
    )
    log: list[str] = []
    dexter = RecordingRunner("dexter", log)
    ground = RecordingRunner("ground", log)
    slot.register("dexter", dexter)
    slot.register("ground", ground)
    return slot, log, dexter, ground


@contextlib.asynccontextmanager
async def running_app(app: web.Application, port: int):
    front = web.AppRunner(app)
    await front.setup()
    try:
        await web.TCPSite(front, "127.0.0.1", port).start()
        yield front
    finally:
        await front.cleanup()


def build_app(slot, ground=None, *, key=None, request_cls=RecordingRequest):
    return cli.build_http_app(
        slot=slot,
        ground=ground,
        key=key,
        executor=ThreadPoolExecutor(max_workers=1),
        ground_model="holo-0.8b",
        ground_request=request_cls,
    )


def ground_body(**changes) -> dict:
    body = {
        "instruction": "click Save",
        "image_jpeg_b64": base64.b64encode(JPEG).decode(),
    }
    body.update(changes)
    return body


def test_switching_lanes_sleeps_the_old_lane_before_it_wakes_the_new_one():
    slot, log, dexter, ground = two_lane_slot()

    with slot.acquire("dexter") as lease:
        assert lease.lane == "dexter"
        assert slot.active == "dexter"
    assert slot.resident == "dexter"
    log.clear()

    with slot.acquire("ground") as lease:
        assert lease.slept == ("dexter",)
        assert lease.woke is True
        assert slot.resident == "ground"

    assert log == ["dexter.sleep", "ground.wake"]
    assert (dexter.sleeps, ground.wakes) == (1, 1)


def test_the_same_lane_does_not_sleep_and_wake_again():
    slot, log, dexter, ground = two_lane_slot()

    with slot.acquire("dexter"):
        pass
    log.clear()

    for _ in range(3):
        with slot.acquire("dexter") as lease:
            assert lease.slept == ()
            assert lease.woke is False

    assert log == []
    assert dexter.sleeps == 0
    assert ground.wakes == 0


def test_a_lane_that_does_not_release_the_vram_keeps_the_next_lane_asleep():
    slot, log, dexter, ground = two_lane_slot(FixedMemory(512.0))
    with slot.acquire("dexter"):
        pass
    log.clear()

    with pytest.raises(VramBudgetError) as caught:
        with slot.acquire("ground"):
            pass

    assert caught.value.reason == "vram_cap"
    assert "still held 512.0 MB after sleep" in str(caught.value)
    assert log == ["dexter.sleep"]
    assert ground.wakes == 0
    assert slot.resident is None
    assert slot.active is None

    with slot.acquire("ground"):
        assert slot.resident == "ground"
    assert ground.wakes == 1


def test_a_held_slot_refuses_the_other_lane_after_the_timeout():
    slot, log, dexter, ground = two_lane_slot(timeout_s=0.05)

    async def scenario() -> None:
        async with slot.acquire_async("dexter"):
            started = time.monotonic()
            with pytest.raises(SlotBusyError) as caught:
                with slot.acquire("ground"):
                    pass
            assert str(caught.value) == "busy: dexter session"
            assert caught.value.holder == "dexter"
            assert time.monotonic() - started >= 0.04
        async with slot.acquire_async("ground"):
            assert slot.resident == "ground"

    asyncio.run(scenario())


def test_a_dexter_fire_holds_the_slot_until_its_step_is_done():
    class FireStub(Runner):
        def __init__(self) -> None:
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.calls = 0
            self.last_activity_monotonic = time.monotonic()

        def run(self, fire: Fire) -> FireResult:
            time.sleep(0.3)
            self.calls += 1
            return FireResult(np.zeros((4, 5), np.float32), (0.5, 0.5), (1.0, 0.0, 0.0))

    async def scenario() -> None:
        slot = ResidentSlot(
            cap_mb=4096,
            lanes=("dexter", "ground"),
            memory=FixedMemory(0.0),
            timeout_s=0.05,
        )
        stub = FireStub()
        stub.bind_slot(slot, "dexter")
        slot.register("dexter", stub)
        step = asyncio.create_task(stub.fire(Fire([], [], [], 0.0, "click")))
        try:
            await asyncio.sleep(0.05)
            assert slot.active == "dexter"
            with pytest.raises(SlotBusyError) as caught:
                async with slot.acquire_async("ground"):
                    pass
            assert str(caught.value) == "busy: dexter session"
            await asyncio.wait_for(step, timeout=5.0)
        finally:
            step.cancel()
            stub.executor.shutdown(wait=True)
        assert stub.calls == 1
        assert slot.active is None

    asyncio.run(scenario())


def test_a_cancelled_step_keeps_the_slot_until_its_thread_returns():
    slot, log, dexter, ground = two_lane_slot(timeout_s=0.01)
    entered = threading.Event()
    release = threading.Event()
    steps: list[str] = []

    def slow_step() -> str:
        steps.append("running")
        entered.set()
        assert release.wait(timeout=10.0)
        return "actions"

    async def scenario() -> None:
        executor = ThreadPoolExecutor(max_workers=1)
        step = asyncio.create_task(slot.run_in_executor("dexter", executor, slow_step))
        try:
            assert await asyncio.to_thread(entered.wait, 5.0)
            assert slot.active == "dexter"
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            # The worker thread is still inside the step, so ground must neither
            # take the slot nor sleep dexter while its kernel is running.
            with pytest.raises(SlotBusyError):
                with slot.acquire("ground"):
                    pass
            assert log == ["dexter.wake"]

            release.set()
            deadline = time.monotonic() + 5.0
            while slot.active is not None and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            with slot.acquire("ground") as lease:
                assert lease.slept == ("dexter",)
        finally:
            release.set()
            executor.shutdown(wait=True)
        assert steps == ["running"]
        assert log == ["dexter.wake", "dexter.sleep", "ground.wake"]

    asyncio.run(scenario())


def test_ui_venus_bf16_is_refused_before_anything_is_woken():
    log: list[str] = []
    ground = RecordingRunner("ground", log)

    with pytest.raises(VramBudgetError) as caught:
        validate_lane_budget("ground", "ui-venus-2b", "none", 4096)

    assert caught.value.reason == "vram_cap"
    assert "5504 MB" in str(caught.value)
    assert ground.wakes == 0
    assert log == []
    assert validate_lane_budget("ground", "holo-0.8b", "none", 4096) == 2740


def test_the_ground_runner_estimate_is_used_when_it_is_passed_in():
    ground = FakeGroundRunner(estimate_mb=5504)

    with pytest.raises(VramBudgetError):
        validate_lane_budget(
            "ground",
            "holo-0.8b",
            "none",
            4096,
            estimate_mb=ground.peak_estimate_mb("holo-0.8b", "none"),
        )

    assert ground.estimate_calls == [("holo-0.8b", "none")]
    assert ground.wakes == 0
    assert ground.requests == []


@pytest.mark.parametrize(
    ("model", "quantize", "cap_mb", "accepted"),
    [
        ("holo-0.8b", "none", 4096, True),
        ("holo-0.8b", "int8", 4096, True),
        ("ui-venus-2b", "int8", 4096, True),
        ("ui-venus-2b", "none", 4096, False),
        ("dexter", "fp8_w8a8", 4096, True),
        ("dexter", "int8", 4096, True),
        ("dexter", "none", 4096, False),
        ("dexter", "none", 8192, True),
    ],
)
def test_the_measured_peak_decides_whether_a_lane_fits(
    model, quantize, cap_mb, accepted
):
    if accepted:
        assert validate_lane_budget("lane", model, quantize, cap_mb) > 0
    else:
        with pytest.raises(VramBudgetError):
            validate_lane_budget("lane", model, quantize, cap_mb)


def test_an_unmeasured_lane_is_not_loaded():
    assert peak_reserved_mb("ui-venus-2b", "int8") == 3780
    assert peak_reserved_mb("ui-venus-2b", "fp32") is None
    with pytest.raises(VramBudgetError) as caught:
        validate_lane_budget("ground", "ui-venus-2b", "fp32", 4096)
    assert "no measured peak" in str(caught.value)


def test_the_cap_defaults_to_4096_on_a_small_card_and_85_percent_above_it():
    assert VramBudget.resolve(None).cap_mb == 4096
    assert VramBudget.resolve(6144).cap_mb == 4096
    assert VramBudget.resolve(24564).cap_mb == int(0.85 * 24564)


def test_a_cap_above_the_default_needs_the_risk_flag_on_a_small_card():
    with pytest.raises(VramBudgetError) as caught:
        VramBudget.resolve(6000, 5000)
    assert "i-accept-vram-risk" in str(caught.value)

    assert VramBudget.resolve(6000, 5000, accept_vram_risk=True).cap_mb == 5000
    assert VramBudget.resolve(24564, 20000).cap_mb == 20000
    assert VramBudget.resolve(6144, 3000).cap_mb == 3000
    with pytest.raises(VramBudgetError):
        VramBudget.resolve(6144, 0)


def test_the_cap_costs_nothing_off_cuda_and_pins_the_fraction_on_cuda(monkeypatch):
    assert apply_vram_cap("cpu", 4096, 24564.0) is None
    assert device_total_mb("cpu") is None

    applied: list[tuple[float, int]] = []
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "torch.cuda.set_per_process_memory_fraction",
        lambda fraction, index: applied.append((fraction, index)),
    )
    assert apply_vram_cap("cuda:0", 4096, 24564.0) == pytest.approx(4096 / 24564.0)
    assert apply_vram_cap("cuda:0", 6000, 6000.0) == 0.95
    assert applied == [
        (pytest.approx(4096 / 24564.0), 0),
        (0.95, 0),
    ]


def test_sleep_idle_unloads_the_resident_lane_only_after_it_is_idle():
    slot, log, dexter, ground = two_lane_slot()
    assert slot.sleep_idle(0.0) == []

    with slot.acquire("dexter"):
        pass
    assert slot.sleep_idle(60.0) == []
    assert slot.resident == "dexter"

    time.sleep(0.05)
    assert slot.sleep_idle(0.01) == ["dexter"]
    assert slot.resident is None
    assert dexter.sleeps == 1
    assert slot.sleep_idle(0.01) == []


def test_health_reports_the_slot_schema():
    slot, log, dexter, ground = two_lane_slot()
    dexter.graphs_active = True
    assert slot.health() == {
        "ok": True,
        "lanes": ["dexter", "ground"],
        "resident": None,
        "graphs_active": {"dexter": True, "ground": False},
        "vram": {"cap_mb": 4096, "reserved_mb": 0.0, "free_mb": 4096.0},
    }

    with slot.acquire("ground"):
        assert slot.health()["resident"] == "ground"


def test_lane_peak_estimates_follow_the_lane_defaults():
    assert lane_peak_estimates_mb(("dexter", "ground")) == {
        "dexter": 3400,
        "ground": 2740,
    }


def test_the_slot_and_the_grounder_read_one_peak_table():
    assert gpu_slot_module.PEAK_ESTIMATES_MB is grounder_module.PEAK_ESTIMATES_MB


def test_quantize_auto_picks_fp8_only_on_a_small_cuda_card():
    assert resolve_quantize("cuda:0", "auto", 6144.0) == "fp8_w8a8"
    assert resolve_quantize("auto", "auto", 6000.0) == "fp8_w8a8"
    assert resolve_quantize("cuda:0", "auto", 24564.0) == "none"
    assert resolve_quantize("cuda:0", "auto", None) == "none"
    assert resolve_quantize("cpu", "auto", 6144.0) == "none"
    assert resolve_quantize("cuda:0", "int8", 6144.0) == "int8"
    assert resolve_quantize("cuda:0", "none", 6144.0) == "none"


def test_an_unknown_lane_is_refused():
    slot, log, dexter, ground = two_lane_slot()
    with pytest.raises(ValueError, match="is not served"):
        with slot.acquire("other"):
            pass


def test_ground_is_503_with_retry_after_while_dexter_holds_the_slot():
    async def scenario() -> None:
        slot, log, dexter, ground_runner = two_lane_slot(timeout_s=0.1)
        fake = FakeGroundRunner(result=ground_result())
        slot.register("ground", fake)
        app = build_app(slot, fake)
        port = free_port()
        url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                async with slot.acquire_async("dexter"):
                    refused = await session.post(url, json=ground_body())
                    assert refused.status == 503
                    assert refused.headers["Retry-After"] == "1"
                    assert await refused.json() == {"reason": "busy: dexter session"}
                    assert fake.requests == []

                accepted = await session.post(url, json=ground_body())
                assert accepted.status == 200
                assert await accepted.json() == {
                    "found": True,
                    "x": 716,
                    "y": 91,
                    "norm": [716, 91],
                    "confidence": 0.93,
                    "model": "holo-0.8b",
                    "timings": {"decode_ms": 12.5, "total_ms": 240.0},
                    "tokens": 12,
                    "reason": None,
                }
        assert fake.requests[0].fields == {
            "instruction": "click Save",
            "image_jpeg": JPEG,
            "model": "holo-0.8b",
            "min_confidence": 0.0,
        }
        assert slot.resident == "ground"

    asyncio.run(scenario())


def test_ground_is_503_for_the_vram_cap_when_the_old_lane_keeps_its_vram():
    async def scenario() -> None:
        slot, log, dexter, ground_runner = two_lane_slot(FixedMemory(900.0))
        fake = FakeGroundRunner(result=ground_result())
        slot.register("ground", fake)
        app = build_app(slot, fake)
        port = free_port()
        url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                with slot.acquire("dexter"):
                    pass
                refused = await session.post(url, json=ground_body())
                assert refused.status == 503
                assert refused.headers["Retry-After"] == "1"
                assert await refused.json() == {"reason": "vram_cap"}
        assert fake.wakes == 0

    asyncio.run(scenario())


def test_ground_refuses_a_bad_request_without_waking_anything():
    async def scenario() -> None:
        slot, log, dexter, ground_runner = two_lane_slot()
        fake = FakeGroundRunner(result=ground_result())
        slot.register("ground", fake)
        app = build_app(slot, fake)
        port = free_port()
        url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                not_json = await session.post(url, data=b"not json")
                assert not_json.status == 400
                no_instruction = await session.post(
                    url, json={"image_jpeg_b64": base64.b64encode(JPEG).decode()}
                )
                assert no_instruction.status == 400
                bad_image = await session.post(
                    url,
                    json={"instruction": "click", "image_jpeg_b64": "**not base64**"},
                )
                assert bad_image.status == 400
                bad_confidence = await session.post(
                    url, json=ground_body(min_confidence="a lot")
                )
                assert bad_confidence.status == 400
        assert fake.requests == []

    asyncio.run(scenario())


def test_ground_holds_the_slot_while_its_inference_thread_runs():
    class SlowGround(FakeGroundRunner):
        def __init__(self) -> None:
            super().__init__(result=ground_result())
            self.entered = threading.Event()
            self.release = threading.Event()

        def run(self, request):
            self.entered.set()
            assert self.release.wait(timeout=10.0)
            return super().run(request)

    async def scenario() -> None:
        slot, log, dexter, ground = two_lane_slot(timeout_s=0.01)
        fake = SlowGround()
        slot.register("ground", fake)
        app = build_app(slot, fake)
        port = free_port()
        url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                call = asyncio.create_task(session.post(url, json=ground_body()))
                try:
                    assert await asyncio.to_thread(fake.entered.wait, 5.0)
                    with pytest.raises(SlotBusyError):
                        with slot.acquire("dexter"):
                            pass
                finally:
                    fake.release.set()
                reply = await asyncio.wait_for(call, timeout=5.0)
                assert reply.status == 200
        assert len(fake.requests) == 1

    asyncio.run(scenario())


def test_ground_takes_a_screenshot_above_the_one_mib_default():
    async def scenario() -> None:
        slot, log, dexter, ground = two_lane_slot()
        fake = FakeGroundRunner(result=ground_result())
        slot.register("ground", fake)
        app = build_app(slot, fake)
        port = free_port()
        url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
        jpeg = b"\xff\xd8" + b"x" * 1_100_000 + b"\xff\xd9"
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                reply = await session.post(
                    url,
                    json=ground_body(image_jpeg_b64=base64.b64encode(jpeg).decode()),
                )
                assert reply.status == 200, await reply.text()
        assert fake.requests[0].fields["image_jpeg"] == jpeg

    asyncio.run(scenario())


def test_ground_is_501_when_the_lane_is_not_served():
    async def scenario() -> None:
        slot, log, dexter, ground = two_lane_slot()
        app = cli.build_http_app(
            slot=slot,
            ground=None,
            key=None,
            executor=ThreadPoolExecutor(max_workers=1),
            ground_model="holo-0.8b",
        )
        port = free_port()
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                reply = await session.post(
                    f"http://127.0.0.1:{port}{GROUND_ROUTE}", json=ground_body()
                )
                assert reply.status == 501
                assert "ground" in (await reply.json())["reason"]

    asyncio.run(scenario())


def test_health_returns_the_expected_schema():
    async def scenario() -> None:
        slot, log, dexter, ground = two_lane_slot()
        app = build_app(slot, None)
        port = free_port()
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                reply = await session.get(f"http://127.0.0.1:{port}{HEALTH_ROUTE}")
                assert reply.status == 200
                payload = await reply.json()
        assert payload == {
            "ok": True,
            "lanes": ["dexter", "ground"],
            "resident": None,
            "graphs_active": {"dexter": False, "ground": False},
            "vram": {"cap_mb": 4096, "reserved_mb": 0.0, "free_mb": 4096.0},
        }
        assert set(payload["vram"]) == {"cap_mb", "reserved_mb", "free_mb"}

    asyncio.run(scenario())


def test_a_key_gates_the_http_front(monkeypatch):
    async def scenario() -> None:
        slot, log, dexter, ground = two_lane_slot()
        fake = FakeGroundRunner(result=ground_result())
        slot.register("ground", fake)
        app = build_app(slot, fake, key="the-key")
        port = free_port()
        async with running_app(app, port):
            async with aiohttp.ClientSession() as session:
                health = f"http://127.0.0.1:{port}{HEALTH_ROUTE}"
                assert (await session.get(health)).status == 401
                wrong = {"Authorization": "Bearer nope"}
                assert (await session.get(health, headers=wrong)).status == 401
                right = {"Authorization": "Bearer the-key"}
                assert (await session.get(health, headers=right)).status == 200
                ground_url = f"http://127.0.0.1:{port}{GROUND_ROUTE}"
                assert (await session.post(ground_url, json=ground_body())).status == 401
                allowed = await session.post(
                    ground_url,
                    json=ground_body(),
                    headers={"Authorization": "Bearer the-key"},
                )
                assert allowed.status == 200

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("device", "requested", "expected"),
    [
        ("cuda:0", None, True),
        ("cuda", None, True),
        ("cpu", None, False),
        ("mlx", None, False),
        ("cuda:0", False, False),
        ("cpu", True, True),
    ],
)
def test_cuda_graphs_default_to_on_for_cuda(device, requested, expected):
    assert cli.resolve_cuda_graphs(device, requested) is expected


def test_serve_help_lists_the_lane_http_and_graph_options():
    result = CliRunner().invoke(cli.main, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    for option in (
        "--lanes",
        "--ground-model",
        "--ground-quantize",
        "--http-port",
        "--vram-cap-mb",
        "--i-accept-vram-risk",
        "--cuda-graphs / --no-cuda-graphs",
    ):
        assert option in result.output


@pytest.mark.parametrize(
    ("lanes", "expected"),
    [
        ("dexter,ground", ("dexter", "ground")),
        ("ground", ("ground",)),
        ("dexter, dexter ,ground", ("dexter", "ground")),
    ],
)
def test_lanes_are_parsed_and_deduplicated(lanes, expected):
    assert cli.parse_lanes(lanes) == expected


@pytest.mark.parametrize("lanes", ["", " , ", "dexter,vision"])
def test_an_unknown_or_empty_lane_list_is_refused(lanes):
    with pytest.raises(cli.click.BadParameter):
        cli.parse_lanes(lanes)


def invoke_serve(*arguments: str):
    return CliRunner().invoke(
        cli.main, ["serve", "--host", "h", "--port", "1", *arguments]
    )


def test_serve_validates_the_dexter_lane_before_it_downloads_anything(monkeypatch):
    downloads: list[str] = []
    monkeypatch.setattr(cli, "device_total_mb", lambda device: 6000.0)
    monkeypatch.setattr(cli, "download_model_dir", lambda: downloads.append("now"))
    result = invoke_serve("--device", "cuda:0", "--vram-cap-mb", "2000")
    assert result.exit_code == 1, result.output
    assert "vram_cap" in result.output
    assert "peaks at 3400 MB" in result.output
    assert downloads == []


def test_serve_reads_the_dexter_quantize_from_the_card_and_the_risk_flag(monkeypatch):
    loaded: list[dict[str, object]] = []

    def refuse(model_dir, device, **keywords):
        loaded.append(keywords)
        raise ModelDirError("no model here")

    monkeypatch.setattr(cli, "device_total_mb", lambda device: 6000.0)
    monkeypatch.setattr(cli, "download_model_dir", lambda: Path("."))
    monkeypatch.setattr(cli, "load_runner", refuse)
    lanes = ["--device", "cuda:0", "--lanes", "dexter"]

    automatic = invoke_serve(*lanes)
    assert automatic.exit_code == 1, automatic.output
    assert loaded[0]["quantize"] == "fp8_w8a8"

    refused = invoke_serve(*lanes, "--quantize", "none")
    assert refused.exit_code == 1, refused.output
    assert "peaks at 3800 MB" in refused.output

    accepted = invoke_serve(
        *lanes,
        "--quantize",
        "none",
        "--vram-cap-mb",
        "5000",
        "--i-accept-vram-risk",
    )
    assert "no model here" in accepted.output
    assert [keywords["quantize"] for keywords in loaded] == ["fp8_w8a8", "none"]


def test_serve_refuses_a_cap_above_the_default_on_a_small_card(monkeypatch):
    def refuse(*args, **keywords):
        raise ModelDirError("no model here")

    monkeypatch.setattr(cli, "device_total_mb", lambda device: 6000.0)
    monkeypatch.setattr(cli, "download_model_dir", lambda: Path("."))
    monkeypatch.setattr(cli, "load_runner", refuse)
    arguments = [
        "serve",
        "--host",
        "h",
        "--port",
        "1",
        "--device",
        "cpu",
        "--vram-cap-mb",
        "5000",
    ]
    refused = CliRunner().invoke(cli.main, arguments)
    assert refused.exit_code == 1, refused.output
    assert "i-accept-vram-risk" in refused.output

    accepted = CliRunner().invoke(cli.main, [*arguments, "--i-accept-vram-risk"])
    assert accepted.exit_code == 1, accepted.output
    assert "i-accept-vram-risk" not in accepted.output
    assert "no model here" in accepted.output


@pytest.mark.parametrize("port", ["-1", "65536", "abc"])
def test_serve_refuses_a_bad_http_port(port):
    result = CliRunner().invoke(
        cli.main,
        [
            "serve",
            "--host",
            "h",
            "--port",
            "1",
            "--device",
            "cpu",
            "--http-port",
            port,
        ],
    )
    assert result.exit_code == 2


def test_the_ground_lane_says_what_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "dexter_server.ground_runner", None)
    with pytest.raises(cli.GroundUnavailableError) as caught:
        cli.load_ground_runner("holo-0.8b", "cpu", "none", False)
    assert "dexter_server.ground_runner" in str(caught.value)
    assert "--lanes dexter" in str(caught.value)


def test_ground_bench_delegates_to_the_ground_module(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        dexter_server,
        "ground_bench",
        SimpleNamespace(main=lambda: calls.append("ran")),
        raising=False,
    )
    result = CliRunner().invoke(cli.main, ["ground-bench"])
    assert result.exit_code == 0, result.output
    assert calls == ["ran"]


def test_ground_bench_says_what_is_missing(monkeypatch):
    monkeypatch.delattr(dexter_server, "ground_bench", raising=False)
    monkeypatch.setitem(sys.modules, "dexter_server.ground_bench", None)
    result = CliRunner().invoke(cli.main, ["ground-bench"])
    assert result.exit_code == 1
    assert "dexter_server.ground_runner" in result.output


def test_serving_dexter_hands_cuda_graphs_to_the_backend(monkeypatch):
    captured: dict[str, object] = {}

    @contextlib.contextmanager
    def fake_checkpoint(path):
        yield path

    def fake_setup_backend(policy, preprocessor, stats, **keywords):
        captured.update(keywords)
        return SimpleNamespace(image_pipeline=None, rows=None)

    monkeypatch.setattr(runner_module, "loadable_checkpoint", fake_checkpoint)
    monkeypatch.setattr(
        runner_module,
        "load_policy_and_preprocessor_for_inference",
        lambda *args, **keywords: (SimpleNamespace(config=object()), None, None),
    )
    monkeypatch.setattr(
        runner_module, "load_checkpoint_stats", lambda path: {"action": {}}
    )
    monkeypatch.setattr(runner_module, "require_dexter_config", lambda config: None)
    monkeypatch.setattr(runner_module, "setup_backend", fake_setup_backend)
    monkeypatch.setattr(ModelRunner, "__init__", lambda self, *args, **keywords: None)

    ModelRunner.load(Path("checkpoint"), "cpu", (), use_cuda_graphs=True)

    assert captured["use_cuda_graphs"] is True
    assert captured["pointer_fp32"] is True


def test_graphs_active_follows_the_backend():
    runner = ModelRunner.__new__(ModelRunner)
    runner.backend = SimpleNamespace(cuda_graphs_active=True)
    assert runner.graphs_active is True
    runner.backend = SimpleNamespace()
    assert runner.graphs_active is False


def test_a_runner_without_a_slot_runs_its_step_anyway():
    class FireStub(Runner):
        def __init__(self) -> None:
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.calls = 0
            self.last_activity_monotonic = time.monotonic()

        def run(self, fire: Fire) -> FireResult:
            self.calls += 1
            return FireResult(np.zeros((4, 5), np.float32), (0.5, 0.5), (1.0, 0.0, 0.0))

    async def scenario() -> None:
        stub = FireStub()
        assert stub.slot is None
        result = await stub.fire(Fire([], [], [], 0.0, "click"))
        stub.executor.shutdown(wait=True)
        assert stub.calls == 1
        assert result.actions.shape == (4, 5)

    asyncio.run(scenario())
