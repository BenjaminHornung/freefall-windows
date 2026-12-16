import asyncio
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from dexter_server import server as cli
from dexter_server.runner import Fire, ModelRunner
from dexter_server.server import SessionServer
from tests.support import CHECKPOINT, SERVED

DOCTOR_KEYS = {
    "device",
    "torch_version",
    "cuda_available",
    "cuda_version",
    "gpu_name",
    "compute_capability",
    "vram_total_mb",
    "vram_allocated_mb",
    "vram_free_mb",
    "vram_cap_mb",
    "resident_lane",
    "reserved_mb",
    "free_mb",
    "graphs_active",
    "lane_peak_estimates_mb",
    "vram_note",
    "bf16_supported",
    "torchao_available",
    "triton_available",
    "nvjpeg_cuda_available",
    "supported_quantize_modes",
    "p50_ms",
    "p95_ms",
    "within_budget",
}


class SleepTrackingBackend:
    def __init__(self) -> None:
        self.policy = torch.nn.Linear(1, 1)
        self.sleep_calls = 0
        self.wake_calls = 0
        self.inference_calls = 0
        self.delay_s = 0.0

    def sleep(self) -> None:
        self.sleep_calls += 1

    def wake(self) -> None:
        self.wake_calls += 1

    def prepare_batch(self, frames, states, tasks, *, obs_times_B, frame_keys_B=None):
        return None

    def run_prepared(self, batch):
        if self.delay_s:
            time.sleep(self.delay_s)
        self.inference_calls += 1
        actions = np.zeros(
            (CHECKPOINT.chunk_size, CHECKPOINT.action_dim), dtype=np.float32
        )
        pointer = np.array([[0.5, 0.5]], dtype=np.float32)
        status = np.array([[0.1, 0.9, 0.0]], dtype=np.float32)
        return [actions], {}, [actions.copy()], pointer, status


class SleepableModelRunner(ModelRunner):
    """ModelRunner with a fake CUDA backend, exercising the real sleep/wake path."""

    def __init__(self, backend: SleepTrackingBackend) -> None:
        self.backend = backend
        self.target_device = SimpleNamespace(type="cuda", index=0)
        self._asleep = False
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.last_activity_monotonic = time.monotonic()
        self.checkpoint = CHECKPOINT
        self.served = SERVED

    def read_fire_with_keys(self, fire: Fire):
        return [], [], []


@pytest.fixture
def sleep_runner():
    runner = SleepableModelRunner(SleepTrackingBackend())
    yield runner
    runner.executor.shutdown(wait=True)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def start_session_server(runner: ModelRunner, idle_unload_s: float):
    port = free_port()
    opened = asyncio.Event()
    server = SessionServer(runner, None, idle_unload_s=idle_unload_s)
    task = asyncio.create_task(server.run("127.0.0.1", port, opened.set))
    try:
        await asyncio.wait_for(opened.wait(), timeout=5.0)
    except Exception:
        server.stop()
        await task
        raise
    return server, task


def test_session_server_idle_unload_sleeps_and_fire_wakes(sleep_runner):
    async def scenario() -> None:
        server, task = await start_session_server(sleep_runner, idle_unload_s=0.15)
        try:
            deadline = time.monotonic() + 5.0
            while not sleep_runner.is_asleep and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert sleep_runner.is_asleep
            assert sleep_runner.backend.sleep_calls == 1

            result = await sleep_runner.fire(Fire([], [], [], 0.0, "wake"))
            assert not sleep_runner.is_asleep
            assert sleep_runner.backend.wake_calls == 1
            assert sleep_runner.backend.inference_calls == 1
            assert result.actions.shape == (
                CHECKPOINT.chunk_size,
                CHECKPOINT.action_dim,
            )
        finally:
            server.stop()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(scenario())


def test_session_server_does_not_sleep_while_requests_are_active(sleep_runner):
    async def scenario() -> None:
        server, task = await start_session_server(sleep_runner, idle_unload_s=0.15)
        try:
            sleep_runner.backend.delay_s = 0.25
            busy = asyncio.create_task(
                sleep_runner.fire(Fire([], [], [], 0.0, "busy"))
            )
            await asyncio.sleep(0.35)
            assert not sleep_runner.is_asleep
            assert sleep_runner.backend.sleep_calls == 0
            await asyncio.wait_for(busy, timeout=5.0)
        finally:
            server.stop()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(scenario())


def test_doctor_cpu_json_reports_expected_capabilities():
    result = CliRunner().invoke(
        cli.main, ["doctor", "--device", "cpu", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert DOCTOR_KEYS <= set(payload)
    assert payload["device"] == "cpu"
    assert isinstance(payload["cuda_available"], bool)
    assert isinstance(payload["bf16_supported"], bool)
    assert isinstance(payload["torchao_available"], bool)
    assert isinstance(payload["triton_available"], bool)
    assert isinstance(payload["nvjpeg_cuda_available"], bool)
    assert "none" in payload["supported_quantize_modes"]
    assert payload["p50_ms"] >= 0.0
    assert payload["p95_ms"] >= 0.0
    assert isinstance(payload["within_budget"], bool)


def test_doctor_reports_the_vram_cap_and_the_lane_view():
    result = CliRunner().invoke(
        cli.main, ["doctor", "--device", "cpu", "--json", "--no-probe"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["vram_cap_mb"] == 4096
    assert payload["resident_lane"] is None
    assert payload["reserved_mb"] == 0.0
    assert payload["free_mb"] == 4096.0
    assert payload["graphs_active"] == {"dexter": False, "ground": False}
    assert payload["lane_peak_estimates_mb"] == {"dexter": 3400, "ground": 2740}
    assert "CUDA Sysmem Fallback Policy" in payload["vram_note"]
    assert "Prefer No Sysmem Fallback" in payload["vram_note"]


def test_the_doctor_hands_the_slot_view_through(monkeypatch):
    from dexter_server import bench

    monkeypatch.setattr(
        bench.ResidentSlot,
        "health",
        lambda self: {
            "ok": True,
            "lanes": ["dexter", "ground"],
            "resident": "dexter",
            "graphs_active": {"dexter": True, "ground": False},
            "vram": {"cap_mb": 4096, "reserved_mb": 3400.0, "free_mb": 696.0},
        },
    )
    report = bench.collect_doctor_report(device="cpu", run_probe=False)
    assert report["vram_cap_mb"] == 4096
    assert report["resident_lane"] == "dexter"
    assert report["reserved_mb"] == 3400.0
    assert report["free_mb"] == 696.0
    assert report["graphs_active"] == {"dexter": True, "ground": False}
    assert "CUDA Sysmem Fallback Policy" in report["vram_note"]


def test_serve_help_lists_idle_unload_and_nvfp4():
    result = CliRunner().invoke(cli.main, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    assert "--idle-unload-s" in result.output
    assert "nvfp4" in result.output


def test_doctor_human_output_reports_capabilities_without_probe():
    result = CliRunner().invoke(
        cli.main, ["doctor", "--device", "cpu", "--no-probe"]
    )
    assert result.exit_code == 0, result.output
    assert "dexter-server doctor" in result.output
    assert "quantize modes" in result.output
    assert "latency probe" in result.output
    assert "skipped" in result.output
    assert "VRAM cap" in result.output
    assert "resident lane" in result.output
    assert "cuda graphs" in result.output
    assert "lane peaks" in result.output
    assert "dexter=3400 MB" in result.output
    assert "vram advice" in result.output
    assert "Prefer No Sysmem Fallback" in result.output


def test_bench_synthetic_cpu_reports_extended_fields():
    result = CliRunner().invoke(
        cli.main,
        [
            "bench",
            "--synthetic",
            "--device",
            "cpu",
            "--runs",
            "2",
            "--warmup",
            "0",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "synthetic"
    assert payload["device"] == "cpu"
    assert payload["runs"] == 2
    assert payload["quantize_backend"] == "none"
    assert payload["compile_active"] is False
    assert payload["nvjpeg_cuda"] is False
    assert payload["p50_ms"] >= 0.0


@pytest.mark.parametrize("idle_unload_s", ["-0.1", "abc"])
def test_serve_refuses_invalid_idle_unload(idle_unload_s):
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
            "--idle-unload-s",
            idle_unload_s,
        ],
    )
    assert result.exit_code == 2
