"""CPU-only tests for the supervised Deixis-0.8B llama-server lane.

Nothing here starts a real ``llama-server.exe``, loads a GGUF or touches CUDA:
the child process is a stdlib ``http.server`` that answers ``/health`` and
``/v1/chat/completions`` on the port the launch line asks for. Run with
``CUDA_VISIBLE_DEVICES=-1`` to keep it that way.
"""

import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from dexter_model.grounder import PEAK_ESTIMATES_MB, ImageGeometry
from dexter_server import deixis_runner
from dexter_server import server as cli
from dexter_server.config import DEFAULT_GROUND_MODEL, GROUND_MODELS
from dexter_server.deixis_runner import (
    DEIXIS_PROMPT_TEMPLATE,
    DEFAULT_IMAGE_MIN_TOKENS,
    DEVICE_VARIABLE,
    IMAGE_MIN_TOKENS_VARIABLE,
    LLAMA_SERVER_VARIABLE,
    MODEL_LABEL,
    MODEL_VARIABLE,
    MMPROJ_VARIABLE,
    DeixisPaths,
    DeixisRunner,
    DeixisUnavailableError,
    build_deixis_payload,
    build_deixis_prompt,
    default_image_min_tokens,
    default_llama_device,
    free_port,
    parse_deixis_output,
    prepare_image,
)
from dexter_server.gpu_slot import ResidentSlot, VramBudgetError, validate_lane_budget
from dexter_server.ground_runner import GroundRequest

SCREENSHOT_SIZE = (1366, 768)
CAPPED_SIZE = (1280, 720)
DEFAULT_ANSWER = '{"x": 713, "y": 89}'
PROMPT_TAIL = "Your target is:\nclick the Save button"


def screenshot(
    size: tuple[int, int] = SCREENSHOT_SIZE, *, shade: int = 128, fmt: str = "JPEG"
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (shade, shade, shade)).save(buffer, format=fmt)
    return buffer.getvalue()


def wait_for_port(port: int, timeout_s: float = 10.0) -> None:
    """Waits for the websocket front of the server, handshake and all."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=0.2):
                return
        except (OSError, WebSocketException):
            time.sleep(0.02)
    raise AssertionError(f"nothing listened on 127.0.0.1:{port}")


class QuietServer(ThreadingHTTPServer):
    """A server whose clients may hang up early, which is normal here."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass


class FakeLlamaServer:
    """The child process, with the HTTP face of llama-server and no model."""

    def __init__(
        self,
        argv: list[str],
        *,
        answer: str = DEFAULT_ANSWER,
        delay_s: float = 0.0,
        stubborn: bool = False,
        log: list[str] | None = None,
    ) -> None:
        self.argv = list(argv)
        self.port = int(self.argv[self.argv.index("--port") + 1])
        self.answer, self.delay_s, self.stubborn = answer, delay_s, stubborn
        self.log = [] if log is None else log
        self.requests: list[dict] = []
        self.terminations = 0
        self.kills = 0
        self.returncode: int | None = None
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - http.server names these
                if self.path != "/health":
                    self.send_error(404)
                    return
                mock.reply(self, {"status": "ok"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                mock.requests.append(json.loads(self.rfile.read(length) or b"{}"))
                if mock.delay_s:
                    time.sleep(mock.delay_s)
                mock.reply(
                    self,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": mock.answer,
                                }
                            }
                        ],
                        "timings": {
                            "prompt_ms": 12.5,
                            "predicted_ms": 7.5,
                            "predicted_n": 8,
                        },
                        "usage": {"completion_tokens": 8, "total_tokens": 40},
                    },
                )

            def log_message(self, *args) -> None:
                pass

        self.server = QuietServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.log.append("spawn")

    def reply(self, handler: BaseHTTPRequestHandler, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    # -- the slice of subprocess.Popen the runner drives --------------------

    def poll(self) -> int | None:
        return None if self.thread.is_alive() else self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return int(self.returncode or 0)

    def terminate(self) -> None:
        self.terminations += 1
        self.log.append("terminate")
        if not self.stubborn:
            self.stop(0)

    def kill(self) -> None:
        self.kills += 1
        self.log.append("kill")
        self.stop(-9)

    def crash(self, code: int = 1) -> None:
        """Dies on its own, the way a real server does on an OOM."""
        self.log.append("crash")
        self.stop(code)

    def stop(self, code: int) -> None:
        if self.thread.is_alive():
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(5.0)
        self.returncode = code


class SilentProcess:
    """A child that listens on nothing and never dies."""

    def __init__(self) -> None:
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9


class DeadProcess(SilentProcess):
    """A child that is already gone when the runner first looks at it."""

    def __init__(self, code: int) -> None:
        super().__init__()
        self.returncode = code


@dataclass
class LlamaFarm:
    """The injectable launcher: every spawn becomes an HTTP mock."""

    log: list[str] = field(default_factory=list)
    answer: str = DEFAULT_ANSWER
    delay_s: float = 0.0
    stubborn: bool = False
    servers: list[FakeLlamaServer] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)

    def __call__(self, argv: list[str]) -> FakeLlamaServer:
        self.commands.append(list(argv))
        server = FakeLlamaServer(
            argv,
            answer=self.answer,
            delay_s=self.delay_s,
            stubborn=self.stubborn,
            log=self.log,
        )
        self.servers.append(server)
        return server


@pytest.fixture(autouse=True)
def never_start_a_real_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default launcher is the real binary; no test may reach it."""

    def refuse(command: list[str]) -> None:
        raise AssertionError(f"a test tried to start {command[0]}")

    monkeypatch.setattr(deixis_runner, "spawn", refuse)


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeixisPaths:
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"")
    model = tmp_path / "Deixis-0.8B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    mmproj = tmp_path / "mmproj-Deixis-0.8B-Q8_0.gguf"
    mmproj.write_bytes(b"GGUF")
    monkeypatch.setenv(LLAMA_SERVER_VARIABLE, str(exe))
    monkeypatch.setenv(MODEL_VARIABLE, str(model))
    monkeypatch.setenv(MMPROJ_VARIABLE, str(mmproj))
    monkeypatch.setenv(IMAGE_MIN_TOKENS_VARIABLE, str(DEFAULT_IMAGE_MIN_TOKENS))
    return DeixisPaths(llama_exe=exe, model=model, mmproj=mmproj)


@pytest.fixture
def lanes(paths: DeixisPaths) -> list[DeixisRunner]:
    """Builds runners that always get closed, so no mock server survives."""
    opened: list[DeixisRunner] = []

    def build(farm: LlamaFarm, **options) -> DeixisRunner:
        runner = DeixisRunner(paths=paths, launcher=farm, **options)
        opened.append(runner)
        return runner

    yield build
    for runner in opened:
        runner.close()


@pytest.fixture
def farm() -> LlamaFarm:
    return LlamaFarm()


# ---------------------------------------------------------------------------
# Parsing the one JSON object Deixis answers with
# ---------------------------------------------------------------------------


def test_a_clean_answer_maps_back_to_original_pixels():
    resized = ImageGeometry.resized(SCREENSHOT_SIZE, 1280)
    assert resized.content_size == CAPPED_SIZE
    result = parse_deixis_output('{"x": 713, "y": 89}', resized)
    assert result.found is True
    assert (result.x, result.y) == (974, 68)
    assert result.norm == (713, 89)
    assert result.confidence == 1.0
    assert result.model == MODEL_LABEL
    assert result.reason is None


def test_dynamic_quant_label_reflects_q8_gguf(tmp_path, farm):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"")
    model = tmp_path / "Deixis-0.8B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    mmproj = tmp_path / "mmproj-Deixis-0.8B-F16.gguf"
    mmproj.write_bytes(b"GGUF")
    runner = DeixisRunner(
        paths=DeixisPaths(llama_exe=exe, model=model, mmproj=mmproj),
        device="cpu",
        launcher=farm,
    )
    try:
        assert runner.model_label == "deixis-0.8b-q8_0"
        result = runner.run(GroundRequest(instruction="click Save", image_jpeg=screenshot()))
        assert result.found is True
        assert result.model == "deixis-0.8b-q8_0"
    finally:
        runner.close()


def test_the_geometry_of_a_crop_and_pad_is_honoured():
    geometry = ImageGeometry(
        original_size=(1000, 800),
        crop_box=(100, 100, 400, 400),
        resized_size=(800, 800),
        padded_size=(1000, 1000),
        pad_left=100,
        pad_top=100,
    )
    result = parse_deixis_output('{"x": 500, "y": 500}', geometry)
    assert (result.x, result.y) == (300, 300)
    corner = parse_deixis_output('{"x": 0, "y": 0}', geometry)
    assert (corner.x, corner.y) == (50, 50)


def test_fenced_and_trailing_output_is_still_read():
    fenced = parse_deixis_output('```json\n{"x": 10, "y": 20}\n```', ImageGeometry.identity((100, 100)))
    assert fenced.found is True
    assert fenced.norm == (10, 20)
    trailing = parse_deixis_output('{"x": 10, "y": 20} done', ImageGeometry.identity((100, 100)))
    assert trailing.found is True


def test_not_found_is_a_refusal():
    result = parse_deixis_output(
        '{"not_found": true}', ImageGeometry.identity(SCREENSHOT_SIZE)
    )
    assert result.found is False
    assert result.reason == "not_found"
    assert result.confidence == 0.0
    assert result.x is None and result.y is None and result.norm is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I cannot find that button on this screen.",
        '{"x": 10}',
        '{"x": "left", "y": 20}',
        "{}",
    ],
)
def test_unparseable_output_is_a_parse_failure(text):
    result = parse_deixis_output(text, ImageGeometry.identity(SCREENSHOT_SIZE))
    assert result.found is False
    assert result.reason == "parse"


@pytest.mark.parametrize(
    "text",
    [
        '{"x": 1200, "y": 89}',
        '{"x": -5, "y": 10}',
        '{"x": 1001, "y": 0}',
        '{"x": 713, "y": 2000}',
    ],
)
def test_out_of_range_coordinates_are_rejected(text):
    result = parse_deixis_output(text, ImageGeometry.identity(SCREENSHOT_SIZE))
    assert result.found is False
    assert result.reason == "parse"
    assert result.norm is None


def test_the_parse_carries_the_timings_and_tokens_it_is_given():
    result = parse_deixis_output(
        '{"x": 500, "y": 500}',
        ImageGeometry.identity(SCREENSHOT_SIZE),
        timings={"prep_ms": 1.0, "total_ms": 2.0},
        tokens=8,
    )
    assert result.timings == {"prep_ms": 1.0, "total_ms": 2.0}
    assert result.tokens == 8


# ---------------------------------------------------------------------------
# Prompt and payload
# ---------------------------------------------------------------------------


def test_the_screenshot_part_comes_before_the_text_part():
    prepared, _, _ = prepare_image(screenshot())
    body = build_deixis_payload("click the Save button", prepared)
    assert body["model"] == "deixis-0.8b"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 32
    content = body["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    url = content[0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert sent.format == "JPEG"
    assert sent.size == CAPPED_SIZE
    assert content[1]["text"].endswith(PROMPT_TAIL)


def test_the_target_is_substituted_without_touching_the_json_braces():
    instruction = 'Klicke auf "Grün" {jetzt}'
    prompt = build_deixis_prompt(instruction)
    assert prompt.endswith(instruction)
    assert "{target}" not in prompt
    assert prompt.startswith(DEIXIS_PROMPT_TEMPLATE[:40])
    assert "{'anyOf': [{'properties': {'x'" in prompt
    assert '{"not_found": true}' in prompt
    # One substitution only: an instruction that looks like a placeholder stays.
    assert build_deixis_prompt("{target}").endswith(":\n{target}")


def test_a_small_screenshot_is_sent_untouched_and_a_png_is_re_encoded():
    small = screenshot((640, 480))
    prepared, geometry, prep_ms = prepare_image(small)
    assert prepared == small
    assert geometry.original_size == (640, 480)
    assert geometry.content_size == (640, 480)
    assert prep_ms >= 0.0
    png = screenshot((320, 200), fmt="PNG")
    re_encoded, png_geometry, _ = prepare_image(png)
    assert png_geometry.original_size == (320, 200)
    assert re_encoded != png
    assert Image.open(io.BytesIO(re_encoded)).format == "JPEG"


def test_the_long_edge_is_capped_at_1280():
    prepared, geometry, _ = prepare_image(screenshot((2560, 1440)))
    assert geometry.content_size == CAPPED_SIZE
    assert Image.open(io.BytesIO(prepared)).size == CAPPED_SIZE


def test_an_empty_screenshot_is_refused():
    with pytest.raises(ValueError):
        prepare_image(b"")


# ---------------------------------------------------------------------------
# The supervised child process
# ---------------------------------------------------------------------------


def test_wake_and_run_answer_like_the_pytorch_grounder(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    assert runner.is_asleep is True
    assert runner.graphs_active is False

    assert runner.wake() is True
    assert runner.is_asleep is False
    assert runner.graphs_active is True
    assert len(farm.servers) == 1

    result = runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    )
    assert result.found is True
    assert (result.x, result.y) == (974, 68)
    assert result.norm == (713, 89)
    assert result.confidence == 1.0
    assert result.model == MODEL_LABEL
    assert result.reason is None
    assert result.tokens == 8
    assert set(result.timings) == {
        "prep_ms",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "wake_ms",
    }
    assert result.timings["prefill_ms"] == 12.5
    assert result.timings["decode_ms"] == 7.5
    assert result.timings["wake_ms"] > 0.0
    assert result.timings["total_ms"] > 0.0

    body = farm.servers[0].requests[0]
    content = body["messages"][0]["content"]
    assert content[1]["text"].endswith("click the Save button")
    # What wake() handed the launcher is what command() documents.
    launched = farm.commands[0]
    port = int(launched[launched.index("--port") + 1])
    assert launched == runner.command(port)


def test_sleep_stops_the_child_and_wake_starts_a_fresh_one(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    runner.wake()

    assert runner.sleep() is True
    assert runner.is_asleep is True
    assert runner.graphs_active is False
    assert farm.servers[0].poll() is not None
    assert runner.sleep() is False

    assert runner.wake() is True
    assert len(farm.servers) == 2
    assert runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    ).found is True


def test_close_is_an_idempotent_sleep(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    runner.close()
    assert runner.is_asleep is True
    assert farm.servers[0].poll() is not None
    runner.close()
    assert runner.is_asleep is True


def test_a_crashed_child_is_reported_and_replaced_on_the_next_wake(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    farm.servers[0].crash(1)

    result = runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    )
    assert result.found is False
    assert result.reason == "server_crashed"
    assert result.x is None and result.norm is None
    assert runner.is_asleep is True
    assert runner.graphs_active is False

    assert runner.wake() is True
    assert len(farm.servers) == 2
    assert runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    ).found is True


def test_a_child_that_times_out_reports_a_timeout(lanes, farm):
    farm.delay_s = 0.5
    runner = lanes(farm, device="cuda:0", timeout_s=0.15)
    runner.wake()
    started = time.monotonic()
    result = runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    )
    assert result.found is False
    assert result.reason == "timeout"
    assert time.monotonic() - started < 5.0
    # A wedged child is stopped, not kept around to burn the next timeout too.
    assert runner.is_asleep is True
    assert farm.servers[0].poll() is not None
    assert runner.wake() is True
    assert len(farm.servers) == 2


def test_sleep_kills_a_child_that_ignores_terminate(lanes, farm):
    farm.stubborn = True
    runner = lanes(farm, device="cuda:0", stop_timeout_s=0.05)
    runner.wake()

    assert runner.sleep() is True
    server = farm.servers[0]
    assert server.terminations == 1
    assert server.kills == 1
    assert server.poll() is not None
    assert runner.is_asleep is True


def test_a_child_that_never_answers_health_is_not_woken(lanes):
    runner = lanes(lambda argv: SilentProcess(), device="cpu", startup_timeout_s=0.3)
    with pytest.raises(DeixisUnavailableError) as caught:
        runner.wake()
    assert "GET /health" in str(caught.value)
    assert runner.is_asleep is True
    assert runner.graphs_active is False


def test_a_child_that_exits_before_it_is_ready_is_reported(lanes):
    runner = lanes(lambda argv: DeadProcess(3), device="cpu")
    with pytest.raises(DeixisUnavailableError, match="exited with code 3"):
        runner.wake()
    assert runner.is_asleep is True


def test_the_launch_command_is_the_documented_one(lanes, farm, paths):
    runner = lanes(farm, device="cuda:0")
    assert runner.command(8123) == [
        str(paths.llama_exe),
        "-m",
        str(paths.model),
        "--mmproj",
        str(paths.mmproj),
        "--host",
        "127.0.0.1",
        "--port",
        "8123",
        "--device",
        "CUDA0",
        "-ngl",
        "99",
        "--ctx-size",
        "4096",
        "--flash-attn",
        "on",
        "-b",
        "2048",
        "-ub",
        "512",
        "--reasoning-budget",
        "0",
        "--parallel",
        "1",
        "--no-webui",
        "--image-min-tokens",
        "1024",
    ]


def test_a_cpu_server_passes_no_gpu_layers(lanes, farm, monkeypatch):
    monkeypatch.delenv(DEVICE_VARIABLE, raising=False)
    runner = lanes(farm, device="cpu")
    command = runner.command(8123)
    assert command[command.index("--device") + 1] == "none"
    assert command[command.index("-ngl") + 1] == "0"


def test_the_paths_come_from_the_environment(paths):
    assert DeixisPaths.resolve() == paths


def test_load_rejects_a_model_that_is_not_deixis(farm):
    with pytest.raises(ValueError, match="Unsupported grounding model"):
        DeixisRunner.load("holo-0.8b", "cpu", "none", True, launcher=farm)


def test_load_accepts_the_alias_and_wakes_the_child(paths):
    farm = LlamaFarm()
    runner = DeixisRunner.load(
        "Deixis", "cpu", "none", True, paths=paths, launcher=farm
    )
    try:
        assert runner.is_asleep is False
        assert len(farm.servers) == 1
    finally:
        runner.close()


def test_a_request_for_another_model_is_refused(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    with pytest.raises(ValueError, match="does not match loaded model"):
        runner.run(
            GroundRequest(
                instruction="click the Save button",
                image_jpeg=screenshot(),
                model="holo-0.8b",
            )
        )
    assert runner.run(
        GroundRequest(
            instruction="click the Save button",
            image_jpeg=screenshot(),
            model="deixis-0.8b",
        )
    ).found is True


def test_min_confidence_filters_a_clean_parse(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    result = runner.run(
        GroundRequest(
            instruction="click the Save button",
            image_jpeg=screenshot(),
            min_confidence=1.5,
        )
    )
    assert result.found is False
    assert result.reason == "low_confidence"
    assert result.x is None and result.norm is None


def test_a_not_found_answer_never_reaches_the_caller_as_a_click(lanes, farm):
    farm.answer = '{"not_found": true}'
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    result = runner.run(
        GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
    )
    assert result.found is False
    assert result.reason == "not_found"
    assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# The exclusive slot
# ---------------------------------------------------------------------------


class RecordingRunner:
    """The dexter lane, with its sleep and wake written into the shared log."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log
        self.graphs_active = False
        self._asleep = False

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    def sleep(self) -> bool:
        self.log.append(f"{self.name}.sleep")
        self._asleep = True
        return True

    def wake(self) -> bool:
        self.log.append(f"{self.name}.wake")
        self._asleep = False
        return True


def test_the_slot_sleeps_deixis_before_it_wakes_dexter(lanes, farm):
    log: list[str] = []
    farm.log = log
    runner = lanes(farm, device="cuda:0")
    runner.wake()
    dexter = RecordingRunner("dexter", log)
    # CUDA is off in these tests, so the slot's own probe reads zero MB and the
    # floor check passes without a fake.
    slot = ResidentSlot(cap_mb=4096, lanes=("dexter", "ground"), device="cpu")
    slot.register("dexter", dexter)
    slot.register("ground", runner)

    with slot.acquire("ground"):
        assert slot.resident == "ground"
        assert runner.is_asleep is False
        assert slot.graphs_active == {"dexter": False, "ground": True}

    with slot.acquire("dexter") as lease:
        assert lease.slept == ("ground",)
        assert runner.is_asleep is True
        assert runner.graphs_active is False
        assert slot.health()["graphs_active"] == {"dexter": False, "ground": False}

    with slot.acquire("ground"):
        assert runner.is_asleep is False
        assert len(farm.servers) == 2
        assert runner.run(
            GroundRequest(instruction="click the Save button", image_jpeg=screenshot())
        ).found is True

    assert log == [
        "spawn",
        "terminate",
        "dexter.wake",
        "dexter.sleep",
        "spawn",
    ]


# ---------------------------------------------------------------------------
# Budget, configuration and the serve path
# ---------------------------------------------------------------------------


def test_the_deixis_lane_fits_the_4096_mb_cap():
    assert validate_lane_budget("ground", "deixis-0.8b", "none", 4096) == 1150
    assert validate_lane_budget("ground", "deixis-0.8b", "int8", 4096) == 1150
    assert validate_lane_budget("ground", "deixis-0.8b", "q4_k_m", 4096) == 1150
    assert validate_lane_budget("ground", "deixis", "none", 4096) == 1150
    assert validate_lane_budget("ground", "deixis", "q4_k_m", 4096) == 1150


def test_a_cap_that_cannot_hold_deixis_refuses_the_lane():
    with pytest.raises(VramBudgetError) as caught:
        validate_lane_budget("ground", "deixis-0.8b", "none", 1000)
    assert caught.value.reason == "vram_cap"
    assert "1150 MB" in str(caught.value)


def test_the_runner_reports_the_measured_peak(lanes, farm):
    runner = lanes(farm, device="cuda:0")
    assert runner.peak_estimate_mb == 1150
    assert runner.peak_estimate_mb == PEAK_ESTIMATES_MB[("deixis-0.8b", "q4_k_m")]


def test_deixis_is_default_via_auto_with_holo_fallback(monkeypatch):
    assert GROUND_MODELS == ("auto", "deixis-0.8b", "gui-owl-1.5-2b", "holo-0.8b")
    assert DEFAULT_GROUND_MODEL == "auto"

    monkeypatch.setattr(deixis_runner, "deixis_assets_available", lambda: (True, ""))
    assert cli.resolve_ground_model("auto") == "deixis-0.8b"

    monkeypatch.setattr(
        deixis_runner, "deixis_assets_available", lambda: (False, "missing gguf")
    )
    assert cli.resolve_ground_model("auto") == "holo-0.8b"
    assert cli.resolve_ground_model("deixis-0.8b") == "deixis-0.8b"
    assert cli.resolve_ground_model("holo-0.8b") == "holo-0.8b"


def test_the_serve_command_offers_the_deixis_ground_model():
    output = CliRunner().invoke(cli.main, ["serve", "--help"]).output
    assert "deixis-0.8b" in output
    assert "holo-0.8b" in output


def test_the_serve_path_uses_the_deixis_runner(monkeypatch):
    loaded: list[tuple] = []

    class FakeDeixisRunner:
        @classmethod
        def load(cls, model, device, quantize, cuda_graphs):
            loaded.append((model, device, quantize, cuda_graphs))
            return "the deixis lane"

    monkeypatch.setattr(deixis_runner, "DeixisRunner", FakeDeixisRunner)
    assert (
        cli.load_ground_runner("Deixis-0.8B", "cpu", "none", False)
        == "the deixis lane"
    )
    assert cli.load_ground_runner("deixis", "cuda:0", "int8", True) == "the deixis lane"
    assert loaded == [
        ("Deixis-0.8B", "cpu", "none", False),
        ("deixis", "cuda:0", "int8", True),
    ]


def test_holo_still_loads_through_the_pytorch_grounder(monkeypatch):
    calls: list[tuple] = []

    class FakeGroundRunner:
        @classmethod
        def load(cls, model, device, quantize, cuda_graphs):
            calls.append((model, device, quantize, cuda_graphs))
            return "the holo lane"

    module = ModuleType("dexter_server.ground_runner")
    module.GroundRunner = FakeGroundRunner
    monkeypatch.setitem(sys.modules, "dexter_server.ground_runner", module)
    assert cli.load_ground_runner("holo-0.8b", "cpu", "none", False) == "the holo lane"
    assert calls == [("holo-0.8b", "cpu", "none", False)]


def test_the_deixis_lane_says_what_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "dexter_server.deixis_runner", None)
    with pytest.raises(cli.GroundUnavailableError) as caught:
        cli.load_ground_runner("deixis-0.8b", "cpu", "none", False)
    assert "dexter_server.deixis_runner" in str(caught.value)
    assert "--lanes dexter" in str(caught.value)


def test_a_missing_binary_is_a_ground_unavailable_error(tmp_path, monkeypatch):
    monkeypatch.setenv(LLAMA_SERVER_VARIABLE, str(tmp_path / "gone.exe"))
    with pytest.raises(cli.GroundUnavailableError) as caught:
        cli.load_ground_runner("deixis-0.8b", "cpu", "none", False)
    assert LLAMA_SERVER_VARIABLE in str(caught.value)


def test_a_missing_gguf_names_the_override(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv(LLAMA_SERVER_VARIABLE, str(exe))
    monkeypatch.setenv(MODEL_VARIABLE, str(tmp_path / "gone.gguf"))
    with pytest.raises(DeixisUnavailableError) as caught:
        DeixisPaths.resolve()
    assert MODEL_VARIABLE in str(caught.value)

    monkeypatch.setenv(MODEL_VARIABLE, str(exe))
    monkeypatch.setenv(MMPROJ_VARIABLE, str(tmp_path / "gone-mmproj.gguf"))
    with pytest.raises(DeixisUnavailableError) as caught:
        DeixisPaths.resolve()
    assert MMPROJ_VARIABLE in str(caught.value)


def test_image_min_tokens_defaults_to_1024_and_can_be_overridden(monkeypatch):
    monkeypatch.delenv(IMAGE_MIN_TOKENS_VARIABLE, raising=False)
    assert default_image_min_tokens() == 1024
    monkeypatch.setenv(IMAGE_MIN_TOKENS_VARIABLE, "2048")
    assert default_image_min_tokens() == 2048
    monkeypatch.setenv(IMAGE_MIN_TOKENS_VARIABLE, "many")
    with pytest.raises(DeixisUnavailableError, match=IMAGE_MIN_TOKENS_VARIABLE):
        default_image_min_tokens()


def test_the_llama_device_follows_the_server_device(monkeypatch):
    monkeypatch.delenv(DEVICE_VARIABLE, raising=False)
    assert default_llama_device("cuda:0") == "CUDA0"
    assert default_llama_device("cuda") == "CUDA0"
    assert default_llama_device("auto") == "none"
    assert default_llama_device("cpu") == "none"
    # The child lands on the card the slot's cap and floor read.
    assert default_llama_device("cuda:1") == "CUDA1"
    monkeypatch.setenv(DEVICE_VARIABLE, "CUDA2")
    assert default_llama_device("cpu") == "CUDA2"


def test_a_server_without_the_override_falls_back_to_the_path(monkeypatch, tmp_path):
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"")
    monkeypatch.delenv(LLAMA_SERVER_VARIABLE, raising=False)
    monkeypatch.setattr(deixis_runner, "WINDOWS_LLAMA_SERVER", tmp_path / "gone.exe")
    monkeypatch.setattr(deixis_runner.shutil, "which", lambda name: str(exe))
    assert deixis_runner.resolve_llama_server() == exe


def test_the_child_is_closed_at_interpreter_exit(monkeypatch):
    registered: list[object] = []
    monkeypatch.setattr(
        deixis_runner.atexit, "register", lambda call: registered.append(call)
    )
    runner = deixis_runner.DeixisRunner(paths=DeixisPaths(Path("a"), Path("b"), Path("c")))
    assert registered == [runner.close]


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


def test_shutdown_closes_the_supervised_lane():
    calls: list[str] = []
    cli.close_ground_runner(SimpleNamespace(close=lambda: calls.append("close")))
    assert calls == ["close"]


def test_shutdown_falls_back_to_sleep_for_the_pytorch_grounder():
    calls: list[str] = []
    cli.close_ground_runner(SimpleNamespace(sleep=lambda: calls.append("sleep")))
    assert calls == ["sleep"]


def test_shutdown_ignores_a_lane_with_nothing_to_stop():
    cli.close_ground_runner(None)
    cli.close_ground_runner(object())


def test_a_stuck_lane_does_not_break_shutdown():
    def explode() -> None:
        raise RuntimeError("the child is wedged")

    cli.close_ground_runner(SimpleNamespace(close=explode))


def test_stopping_the_server_stops_the_ground_lane(monkeypatch, runner):
    calls: list[str] = []
    ground = SimpleNamespace(close=lambda: calls.append("close"))
    monkeypatch.setattr(cli, "stop_on_signals", lambda loop, stop: None)
    port = free_port()

    async def scenario() -> None:
        task = asyncio.create_task(
            cli.serve_until_stopped(runner, None, "127.0.0.1", port, 0.0, ground=ground)
        )
        await asyncio.to_thread(wait_for_port, port)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert calls == ["close"]


def test_gui_owl_parser_accepts_pair_and_json_and_refusal():
    geom = ImageGeometry.resized((960, 600), max_edge=1280)

    pair_res = deixis_runner.parse_gui_owl_output('{"x": [594, 712], "y": [701, 712]}', geom)
    assert pair_res.found is True
    assert pair_res.model == "gui-owl-1.5-2b-q4_k_m"
    assert pair_res.x == 570
    assert pair_res.y == 427

    json_res = deixis_runner.parse_gui_owl_output('{"x": 500, "y": 500}', geom)
    assert json_res.found is True
    assert json_res.x == 480
    assert json_res.y == 300

    refused = deixis_runner.parse_gui_owl_output('{"not_found": true}', geom)
    assert refused.found is False
    assert refused.reason == "not_found"
    assert refused.model == "gui-owl-1.5-2b-q4_k_m"


def test_gui_owl_runner_budget_and_routing(monkeypatch, tmp_path):
    exe = tmp_path / "llama-server.exe"
    model = tmp_path / "GUI-Owl-1.5-2B-Instruct.Q4_K_M.gguf"
    mmproj = tmp_path / "GUI-Owl-1.5-2B-Instruct.mmproj-Q8_0.gguf"
    for p in (exe, model, mmproj):
        p.write_bytes(b"stub")
    monkeypatch.setenv("FREEFALL_LLAMA_SERVER_EXE", str(exe))
    monkeypatch.setenv("FREEFALL_GUI_OWL_MODEL", str(model))
    monkeypatch.setenv("FREEFALL_GUI_OWL_MMPROJ", str(mmproj))

    paths = DeixisPaths.resolve("gui-owl-1.5-2b")
    assert paths.model == model
    assert paths.mmproj == mmproj

    runner = deixis_runner.DeixisRunner(paths=paths, model_name="gui-owl-1.5-2b")
    assert runner.peak_estimate_mb == 2700
    assert runner.model_label == "gui-owl-1.5-2b-q4_k_m"
    assert cli.is_llama_ground_model("gui-owl-1.5-2b") is True
    assert cli.is_llama_ground_model("gui-owl") is True
    assert cli.is_deixis_model("gui-owl-1.5-2b") is False

    payload = deixis_runner.build_gui_owl_payload("Click Save", b"\xff\xd8\xff")
    assert payload["model"] == "gui-owl-1.5-2b"
    content = payload["messages"][0]["content"]
    assert any("Click Save" in str(part.get("text") or "") for part in content)
    image_url = next(part["image_url"]["url"] for part in content if "image_url" in part)
    assert image_url.startswith("data:image/jpeg;base64,")


_REAL_SPAWN = deixis_runner.spawn


def test_spawn_sets_linux_pdeathsig_preexec_fn(monkeypatch):
    seen: dict[str, object] = {}

    class DummyProc:
        pid = 4242

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return DummyProc()

    monkeypatch.setattr(deixis_runner.sys, "platform", "linux")
    monkeypatch.setattr(deixis_runner.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(deixis_runner, "_attach_win32_kill_on_close_job", lambda _p: None)

    _REAL_SPAWN(["llama-server", "--port", "9999"])
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert callable(kwargs.get("preexec_fn"))

    # Verify calling the helper on Linux invokes prctl(PR_SET_PDEATHSIG, SIGKILL, ...).
    calls: list[tuple[object, ...]] = []
    if sys.platform.startswith("linux"):
        import ctypes
        import signal

        class FakeLibc:
            def prctl(self, *args):
                calls.append(args)
                return 0

        monkeypatch.setattr(ctypes, "CDLL", lambda _name: FakeLibc())
        fn = deixis_runner._make_linux_pdeathsig_fn(deixis_runner.os.getppid())
        assert fn is not None
        fn()
        assert calls == [
            (deixis_runner._PR_SET_PDEATHSIG, getattr(signal, "SIGKILL", 9), 0, 0, 0)
        ]


def test_make_linux_pdeathsig_fn_is_none_on_windows(monkeypatch):
    monkeypatch.setattr(deixis_runner.sys, "platform", "win32")
    assert deixis_runner._make_linux_pdeathsig_fn(1234) is None

