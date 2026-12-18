import asyncio
import base64
import socket
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp.test_utils import TestServer
from click.testing import CliRunner
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from dexter_server import server as cli
from dexter_server.config import GROUND_ROUTE, HEALTH_ROUTE
from dexter_server.gpu_slot import VramBudget
from dexter_server.deixis_runner import DeixisPaths, DeixisRunner
from tests.support import CHECKPOINT

JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0 jpeg \xff\xd9").decode()
SERVE_ARGS = ["serve", "--host", "127.0.0.1", "--port", "1", "--device", "cpu"]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeDexterRunner:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.checkpoint = CHECKPOINT
        self.executor = None
        self.graphs_active = False
        self._asleep = False

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    def bind_slot(self, slot, lane) -> None:
        self.slot = slot
        self.lane = lane
        self.events.append("dexter.bind")

    def sleep(self) -> bool:
        self.events.append("dexter.sleep")
        self._asleep = True
        return True

    def wake(self) -> bool:
        self.events.append("dexter.wake")
        self._asleep = False
        return True


class FakeGroundRunner:
    def __init__(self) -> None:
        self.requests = []
        self.is_asleep = False
        self.graphs_active = False

    def run(self, request):
        self.requests.append(request)
        return SimpleNamespace(
            found=True,
            x=12,
            y=34,
            norm=(120, 340),
            confidence=1.0,
            model=request.model,
            timings={"total_ms": 1.0},
            tokens=4,
            reason=None,
        )

    def sleep(self) -> bool:
        self.is_asleep = True
        return True

    def wake(self) -> bool:
        self.is_asleep = False
        return True


async def probe_http(http_app) -> dict:
    server = TestServer(http_app)
    await server.start_server()
    try:
        async with aiohttp.ClientSession() as session:
            health_reply = await session.get(server.make_url(HEALTH_ROUTE))
            assert health_reply.status == 200
            health = await health_reply.json()
            ground_reply = await session.post(
                server.make_url(GROUND_ROUTE),
                json={"instruction": "click Save", "image_jpeg_b64": JPEG_B64},
            )
            assert ground_reply.status == 200, await ground_reply.text()
            ground = await ground_reply.json()
            return {"health": health, "ground": ground}
    finally:
        await server.close()


def capture_serve(monkeypatch, *, probe: bool = False) -> dict:
    captured: dict = {}

    async def fake_serve_until_stopped(
        runner,
        key,
        host,
        port,
        idle_unload_s=0.0,
        *,
        slot=None,
        http_app=None,
        http_port=0,
        ground=None,
    ):
        captured.update(
            runner=runner,
            key=key,
            host=host,
            port=port,
            idle_unload_s=idle_unload_s,
            slot=slot,
            http_app=http_app,
            http_port=http_port,
            ground=ground,
        )
        if probe:
            assert http_app is not None
            captured["http"] = await probe_http(http_app)

    monkeypatch.setattr(cli, "serve_until_stopped", fake_serve_until_stopped)
    return captured


def invoke_serve(*extra: str):
    return CliRunner().invoke(cli.main, [*SERVE_ARGS, *extra])


def test_ground_only_lanes_never_load_dexter_and_keep_http_working(monkeypatch):
    downloads: list[Path] = []
    dexter_loads: list[tuple] = []
    ground_loads: list[tuple] = []
    ground = FakeGroundRunner()

    monkeypatch.setattr(
        cli, "download_model_dir", lambda: downloads.append(Path(".")) or Path(".")
    )
    monkeypatch.setattr(
        cli,
        "load_runner",
        lambda *args, **keywords: dexter_loads.append((args, keywords))
        or FakeDexterRunner([]),
    )
    monkeypatch.setattr(
        cli,
        "load_ground_runner",
        lambda model, device, quantize, graphs: ground_loads.append(
            (model, device, quantize, graphs)
        )
        or ground,
    )
    captured = capture_serve(monkeypatch, probe=True)

    result = invoke_serve(
        "--lanes", "ground", "--ground-model", "deixis-0.8b", "--http-port", str(free_port())
    )

    assert result.exit_code == 0, result.output
    assert downloads == []
    assert dexter_loads == []
    assert ground_loads == [("deixis-0.8b", "cpu", "none", False)]
    assert captured["runner"] is None
    assert captured["ground"] is ground
    assert captured["slot"].health()["lanes"] == ["ground"]
    assert captured["slot"].health()["resident"] == "ground"
    assert captured["http"]["health"]["ok"] is True
    assert captured["http"]["health"]["lanes"] == ["ground"]
    assert captured["http"]["health"]["resident"] == "ground"
    assert captured["http"]["ground"]["found"] is True
    assert captured["http"]["ground"]["model"] == "deixis-0.8b"
    assert len(ground.requests) == 1
    assert ground.requests[0].instruction == "click Save"


def test_dexter_and_ground_lanes_still_load_both_runners(monkeypatch):
    events: list[str] = []
    dexter = FakeDexterRunner(events)
    ground = FakeGroundRunner()

    monkeypatch.setattr(
        cli, "download_model_dir", lambda: events.append("download") or Path(".")
    )
    monkeypatch.setattr(
        cli, "load_runner", lambda *args, **keywords: events.append("load_dexter") or dexter
    )
    monkeypatch.setattr(
        cli,
        "load_ground_runner",
        lambda *args: events.append("load_ground") or ground,
    )
    captured = capture_serve(monkeypatch, probe=True)

    result = invoke_serve(
        "--lanes",
        "dexter,ground",
        "--ground-model",
        "deixis-0.8b",
        "--http-port",
        str(free_port()),
    )

    assert result.exit_code == 0, result.output
    assert events == [
        "download",
        "load_dexter",
        "dexter.bind",
        "dexter.sleep",
        "load_ground",
    ]
    assert captured["runner"] is dexter
    assert captured["ground"] is ground
    assert captured["slot"].health()["lanes"] == ["dexter", "ground"]
    assert captured["slot"].health()["resident"] == "ground"
    assert captured["http"]["health"]["lanes"] == ["dexter", "ground"]
    assert captured["http"]["ground"]["found"] is True
    assert len(ground.requests) == 1


def test_ground_only_deixis_boot_never_touches_torch_cuda(monkeypatch):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "PyTorch CUDA must not be initialized for ground-only llama lane!"
        )

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    ground = FakeGroundRunner()
    loads: list[tuple] = []
    monkeypatch.setattr(
        cli,
        "load_ground_runner",
        lambda model, device, quantize, graphs: loads.append(
            (model, device, quantize, graphs)
        )
        or ground,
    )
    captured = capture_serve(monkeypatch, probe=True)

    result = CliRunner().invoke(
        cli.main,
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "1",
            "--device",
            "auto",
            "--lanes",
            "ground",
            "--ground-model",
            "deixis-0.8b",
            "--http-port",
            str(free_port()),
        ],
    )

    assert result.exit_code == 0, result.output
    assert loads == [("deixis-0.8b", "auto", "none", False)]
    assert captured["http"]["health"]["ok"] is True
    assert captured["http"]["health"]["vram"]["reserved_mb"] == 0.0
    assert captured["http"]["ground"]["found"] is True


def test_ground_only_deixis_refuses_vram_cap_without_touching_torch_cuda(monkeypatch):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "PyTorch CUDA must not be initialized for ground-only llama lane!"
        )

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    loads: list[tuple] = []
    monkeypatch.setattr(
        cli,
        "load_ground_runner",
        lambda *args, **kwargs: loads.append(args) or FakeGroundRunner(),
    )

    result = CliRunner().invoke(
        cli.main,
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "1",
            "--device",
            "auto",
            "--lanes",
            "ground",
            "--ground-model",
            "deixis-0.8b",
            "--vram-cap-mb",
            "800",
            "--http-port",
            str(free_port()),
        ],
    )

    assert result.exit_code != 0
    assert loads == []
    assert "1150" in result.output and "vram_cap" in result.output


def test_holo_fallback_after_deixis_failure_applies_vram_cap_first(monkeypatch):
    events: list[str] = []
    ground = FakeGroundRunner()
    monkeypatch.setattr(cli, "resolve_ground_model", lambda requested: cli.DEIXIS_MODEL)
    monkeypatch.setattr(
        cli, "resolve_vram_budget", lambda *args, **kwargs: VramBudget(4096, 8192.0)
    )
    monkeypatch.setattr(cli, "validate_lane_budget", lambda *args, **kwargs: 0)

    def fake_cap(device, cap_mb, total_mb):
        events.append(f"cap:{device}:{cap_mb}:{total_mb}")
        return 0.5

    monkeypatch.setattr(cli, "apply_vram_cap", fake_cap)

    def fake_load(model, device, quantize, graphs):
        events.append(f"load:{model}")
        if model == cli.DEIXIS_MODEL:
            raise cli.GroundUnavailableError("deixis failed")
        return ground

    monkeypatch.setattr(cli, "load_ground_runner", fake_load)
    captured = capture_serve(monkeypatch)

    result = invoke_serve(
        "--lanes",
        "ground",
        "--ground-model",
        "auto",
        "--http-port",
        str(free_port()),
    )

    assert result.exit_code == 0, result.output
    assert events == [
        f"load:{cli.DEIXIS_MODEL}",
        "cap:cpu:4096:8192.0",
        f"load:{cli.HOLO_MODEL}",
    ]
    assert captured["ground"] is ground


def test_build_http_app_failure_closes_loaded_ground_runner(monkeypatch):
    closed: list[str] = []

    class ClosableGround(FakeGroundRunner):
        def close(self) -> None:
            closed.append("close")

    ground = ClosableGround()
    monkeypatch.setattr(
        cli, "load_ground_runner", lambda model, device, quantize, graphs: ground
    )

    def explode(**kwargs):
        raise cli.GroundUnavailableError("ground request module missing")

    monkeypatch.setattr(cli, "build_http_app", explode)

    result = invoke_serve(
        "--lanes",
        "ground",
        "--ground-model",
        "holo-0.8b",
        "--http-port",
        str(free_port()),
    )

    assert result.exit_code != 0
    assert "ground request module missing" in result.output
    assert closed == ["close"]


def test_ground_only_rejects_disabled_http_port(monkeypatch):
    loads: list[tuple] = []
    monkeypatch.setattr(
        cli,
        "load_ground_runner",
        lambda *args: loads.append(args) or FakeGroundRunner(),
    )
    captured = capture_serve(monkeypatch)

    result = invoke_serve(
        "--lanes", "ground", "--ground-model", "holo-0.8b", "--http-port", "0"
    )

    assert result.exit_code != 0
    assert "http-port" in result.output
    assert loads == []
    assert captured == {}


def test_ground_only_ws_request_is_refused_cleanly():
    async def scenario() -> None:
        server = cli.SessionServer(None, None)
        port = free_port()
        opened = asyncio.Event()
        task = asyncio.create_task(server.run("127.0.0.1", port, opened.set))
        await asyncio.wait_for(opened.wait(), timeout=5)
        try:
            async with ws_connect(
                f"ws://127.0.0.1:{port}/ws", compression=None
            ) as ws:
                with pytest.raises(ConnectionClosed) as caught:
                    await ws.recv()
            assert caught.value.rcvd.code == 4400
            assert "dexter lane is not served" in caught.value.rcvd.reason
        finally:
            server.stop()
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(scenario())


def test_deixis_launch_line_has_parallel_one_and_flash_attention_on():
    paths = DeixisPaths(
        llama_exe=Path("llama-server.exe"),
        model=Path("Deixis-0.8B-Q4_K_M.gguf"),
        mmproj=Path("mmproj-Deixis-0.8B-Q8_0.gguf"),
    )
    runner = DeixisRunner(paths=paths, device="cuda:0")
    try:
        command = runner.command(8123)
    finally:
        runner.close()
    assert command[command.index("--parallel") + 1] == "1"
    flash_attention = "-fa" if "-fa" in command else "--flash-attn"
    assert command[command.index(flash_attention) + 1] == "on"
