"""Portable CPU-only performance smoke harness for the click hot path.

One command measures the local, model-free hot-path numbers on whatever machine
it runs on. Nothing here starts the user's apps, loads model weights, or asks
for a GPU: HTTP and CDP use in-process doubles, and the serialisation and frame
ring checks use small synthetic fixtures. Each row is printed next to the
checked-in baseline from ``scripts/perf_baseline.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import random
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BRAIN_SRC = ROOT / "brain" / "src"
DEXTER_SRC = ROOT / "dexter-server" / "server" / "src"
FIXTURES_DIR = ROOT / "dexter-server" / "server" / "tests" / "fixtures" / "ground"
BASELINE_PATH = Path(__file__).resolve().parent / "perf_baseline.json"

for _src in (BRAIN_SRC, DEXTER_SRC):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

HOST = "127.0.0.1"
GROUND_HTTP_SAMPLES = 80
PREPARE_IMAGE_SAMPLES = 200
CLICK_MAD_SAMPLES = 9
CDP_WARM_RPCS = 8
SAFETY_AUTO_COMMANDS = 4
FRAME_RING_SAMPLES = 32
TIMING_RELATIVE_TOLERANCE = 1.0
SIZE_RELATIVE_TOLERANCE = 0.25
COUNT_METRICS = frozenset({"cdp_json_list_requests", "safety_gate_decider_calls"})


@dataclass(frozen=True)
class Metric:
    name: str
    value: int | float
    unit: str


@dataclass(frozen=True)
class Regression:
    name: str
    value: int | float
    baseline: int | float | None
    unit: str
    tolerance: str

    def message(self) -> str:
        baseline_text = (
            "none"
            if self.baseline is None
            else f"{_format_value(self.baseline, self.unit)} {self.unit}"
        )
        return (
            f"performance regression: {self.name} value "
            f"{_format_value(self.value, self.unit)} {self.unit} exceeds baseline "
            f"{baseline_text} (tolerance {self.tolerance})"
        )


@dataclass(frozen=True)
class WakeLatency:
    p50_ms: float
    p95_ms: float


def _fixture_jpeg(name: str, *, quality: int = 80) -> bytes:
    with Image.open(FIXTURES_DIR / f"{name}.png") as image:
        rgb = image.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _fixture_point(name: str, target_id: str) -> tuple[int, int]:
    manifest = json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))
    for target in manifest["targets"]:
        if target["id"] == target_id:
            x, y = target["expected_point"]
            return int(x), int(y)
    raise KeyError(target_id)


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass


class _GroundStubChild:
    """In-process loopback child that answers the ground lane's HTTP calls."""

    def __init__(self) -> None:
        child = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def do_GET(self) -> None:  # noqa: N802 - http.server names these
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                child.requests += 1
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"x": 260, "y": 101}',
                                }
                            }
                        ],
                        "timings": {"prompt_ms": 12.5, "predicted_ms": 7.5},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.requests = 0
        self.server = _QuietServer((HOST, 0), Handler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5.0)


def measure_ground_http_roundtrip_ms(samples: int = GROUND_HTTP_SAMPLES) -> float:
    """Median POST /v1/chat/completions round trip on a warm loopback socket."""
    from dexter_server.deixis_runner import close_http_connections, http_json

    payload = {
        "model": "deixis-0.8b-q4_k_m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(_fixture_jpeg("paint")).decode("ascii")
                        },
                    },
                    {"type": "text", "text": "Click the Save button"},
                ],
            }
        ],
    }
    stub = _GroundStubChild()
    try:
        url = f"http://{HOST}:{stub.port}/v1/chat/completions"
        for _ in range(5):
            http_json(url, payload, 15.0)
        timings: list[float] = []
        for _ in range(samples):
            started = time.perf_counter()
            reply = http_json(url, payload, 15.0)
            timings.append((time.perf_counter() - started) * 1000.0)
            if not reply.get("choices"):
                raise RuntimeError("ground stub returned no choices")
        return round(statistics.median(timings), 3)
    finally:
        close_http_connections()
        stub.stop()


def measure_prepare_image_passthrough_ms(
    samples: int = PREPARE_IMAGE_SAMPLES,
) -> float:
    """Median cost of prepare_image on an already capped 1280x800 JPEG."""
    from dexter_server.deixis_runner import DEFAULT_MAX_EDGE, prepare_image

    frame = _fixture_jpeg("paint")
    for _ in range(5):
        prepare_image(frame, DEFAULT_MAX_EDGE)
    timings: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        prepared, _geometry, _prep_ms = prepare_image(frame, DEFAULT_MAX_EDGE)
        timings.append((time.perf_counter() - started) * 1000.0)
        if prepared is not frame:
            raise RuntimeError("capped frame was re-encoded instead of passed through")
    return round(statistics.median(timings), 3)


def measure_click_region_mad_ms(samples: int = CLICK_MAD_SAMPLES) -> float:
    """Median cost of the local click-region luma MAD on 1280x800 frames."""
    from freefall.point.grounder import local_click_region_mad

    before = _fixture_jpeg("paint")
    after = _fixture_jpeg("dialog")
    x, y = _fixture_point("paint", "paint_save")
    if local_click_region_mad(before, after, x, y) is None:
        raise RuntimeError("click region MAD returned no value")
    timings: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        local_click_region_mad(before, after, x, y)
        timings.append((time.perf_counter() - started) * 1000.0)
    return round(statistics.median(timings), 3)


class _FakeCdpEndpoint:
    """Fake CDP endpoint: /json/list counting HTTP server plus one websocket."""

    def __init__(self) -> None:
        self.list_fetches = 0
        self.base_url = ""
        self.ws_port = 0
        self._ws_server: Any = None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    async def open(self) -> "_FakeCdpEndpoint":
        from websockets.asyncio.server import serve

        self._ws_server = await serve(self._websocket, HOST, 0)
        self.ws_port = int(self._ws_server.sockets[0].getsockname()[1])
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?")[0] != "/json/list":
                    self.send_error(404)
                    return
                endpoint.list_fetches += 1
                body = json.dumps(
                    [
                        {
                            "id": "tab_1",
                            "type": "page",
                            "title": "Demo",
                            "url": "https://demo.local/",
                            "webSocketDebuggerUrl": (
                                f"ws://{HOST}:{endpoint.ws_port}/devtools/page/tab_1"
                            ),
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self._httpd = ThreadingHTTPServer((HOST, 0), Handler)
        self._httpd.daemon_threads = True
        self.base_url = f"http://{HOST}:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    async def _websocket(self, ws) -> None:
        async for raw in ws:
            request = json.loads(raw)
            method = request["method"]
            params = request.get("params") or {}
            if method == "Runtime.evaluate":
                result = {"result": {"value": params.get("expression", "")}}
            else:
                result = {}
            await ws.send(json.dumps({"id": request["id"], "result": result}))

    async def stop(self) -> None:
        if self._ws_server is not None:
            self._ws_server.close()
            await self._ws_server.wait_closed()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(5.0)


def measure_cdp_json_list_requests(rpcs: int = CDP_WARM_RPCS) -> int:
    """Number of /json/list requests for a sequence of eval RPCs."""
    from freefall.browser import CdpBrowser

    async def run() -> int:
        endpoint = await _FakeCdpEndpoint().open()
        browser = CdpBrowser(endpoint.base_url)
        try:
            for index in range(rpcs):
                value = await browser.eval(f"{index} + 1")
                if value != f"{index} + 1":
                    raise RuntimeError(f"unexpected CDP eval result {value!r}")
            return int(endpoint.list_fetches)
        finally:
            await browser.close()
            await endpoint.stop()

    return asyncio.run(run())


class _CountingDecider:
    name = "perf-counting-decider"

    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, questions, *, text: str = "", images=()):
        from freefall.decide.base import Answer

        self.calls += 1
        return [Answer(questions[0].name, questions[0].kind, score=4.0)]


def measure_safety_gate_decider_calls(
    commands: int = SAFETY_AUTO_COMMANDS,
) -> int:
    """Risk-decider calls the safety gate makes for auto-approved clicks."""
    from freefall.commands import parse_line
    from freefall.safety.gate import SafetyGate

    async def run() -> int:
        decider = _CountingDecider()
        gate = SafetyGate(decider=decider, live=True, approval_mode="auto")
        for _ in range(commands):
            verdict = await gate.check(parse_line("click 10 10"))
            if verdict.action != "allow":
                raise RuntimeError(f"auto gate did not allow click: {verdict.action}")
        return int(decider.calls)

    return asyncio.run(run())


def _observe_elements() -> list[dict[str, Any]]:
    elements: list[dict[str, Any]] = []
    for index, title in enumerate(("File", "Edit", "View", "Image", "Colors", "Help"), 1):
        elements.append(
            {
                "id": f"m{index}",
                "role": "menu",
                "title": title,
                "x": 10 * index,
                "y": 4,
                "w": 54,
                "h": 22,
                "patterns": ["invoke"],
            }
        )
    for index, title in enumerate(("Pencil", "Fill", "Text", "Eraser", "Picker"), 1):
        elements.append(
            {
                "id": f"t{index}",
                "role": "Button",
                "title": title,
                "x": 8,
                "y": 30 * index,
                "w": 28,
                "h": 28,
                "patterns": ["invoke", "toggle"],
            }
        )
    for index in range(1, 41):
        elements.append(
            {
                "id": f"c{index}",
                "role": "ListItem",
                "title": f"Farbe {index}: {'Schwarz' if index == 1 else 'Grau'}",
                "value": f"#{index:02x}{index:02x}{index:02x}",
                "x": 310 + (index % 8) * 34,
                "y": 30 + (index // 8) * 32,
                "w": 32,
                "h": 30,
                "patterns": ["invoke", "select"],
            }
        )
    for index in range(1, 21):
        elements.append(
            {
                "id": f"s{index}",
                "role": "Slider",
                "title": f"Regler {index}",
                "value": str(index * 4),
                "x": 620,
                "y": 12 * index,
                "w": 160,
                "h": 12,
                "patterns": ["range_value"],
            }
        )
    for index in range(1, 16):
        elements.append(
            {
                "id": f"x{index}",
                "role": "Text",
                "title": "",
                "x": 620,
                "y": 260 + 12 * index,
                "w": 120,
                "h": 12,
            }
        )
    return elements


def _observe_ocr_lines(count: int = 60) -> list[dict[str, Any]]:
    return [
        {
            "text": f"Zeile {index} der Farbpalette",
            "x": 300 + (index % 6) * 30,
            "y": 20 + index * 14,
            "w": 150,
            "h": 12,
        }
        for index in range(1, count + 1)
    ]


def _observe_windows() -> list[dict[str, Any]]:
    return [
        {"id": 101, "title": "Unbenannt - Paint", "exe": "mspaint.exe", "rect": [0, 0, 1280, 800]},
        {"id": 102, "title": "Farben bearbeiten", "exe": "mspaint.exe", "rect": [320, 180, 520, 360]},
        {"id": 103, "title": "Datei-Explorer", "exe": "explorer.exe", "rect": [40, 40, 900, 600]},
        {"id": 104, "title": "Einstellungen", "exe": "SystemSettings.exe", "rect": [200, 120, 800, 700]},
        {"id": 105, "title": "Terminal", "exe": "WindowsTerminal.exe", "rect": [10, 10, 900, 500]},
        {"id": 106, "title": "Notizen", "exe": "notepad.exe", "rect": [60, 60, 640, 480]},
    ]


class _ObserveWs:
    def __init__(self, session) -> None:
        self.session = session
        self.elements = _observe_elements()
        self.ocr_lines = _observe_ocr_lines()
        self.windows = _observe_windows()

    async def send(self, payload) -> None:
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        reply = None
        if kind == "ax.query":
            reply = {
                "type": "ax.result",
                "data": {
                    "query_id": data["query_id"],
                    "windows": [[0, 0, 1280, 800]],
                    "frame": [1280, 800],
                    "elements": list(self.elements),
                },
            }
        elif kind == "ocr.query":
            reply = {
                "type": "ocr.result",
                "data": {
                    "query_id": data["query_id"],
                    "frame": [1280, 800],
                    "elapsed_ms": 1.0,
                    "lines": list(self.ocr_lines),
                },
            }
        elif kind == "window.op":
            reply = {
                "type": "window.op.result",
                "data": {
                    "req_id": data["req_id"],
                    "ok": True,
                    "error": "",
                    "data": {"windows": list(self.windows)},
                },
            }
        if reply is not None:
            reply.update({"id": "r_" + kind, "session": self.session.id, "ts": 1.0})
            await self.session.receive(json.dumps(reply))


def measure_observe_payload_bytes() -> int:
    """Serialized observe payload bytes for a realistic seeded text session."""
    from freefall.config import Config
    from freefall.server.session import Session
    from freefall.types import Frame

    async def run() -> int:
        session = Session(Config(decider="local"))
        ws = _ObserveWs(session)
        session.ws = ws
        session.local = False
        session.mode = "background"
        session.modes = {"dry-run", "background", "drive"}
        session.capabilities = {"ax.query", "ax.act", "ocr.query", "window.op"}
        session.ring.push(Frame(_fixture_jpeg("paint"), 1280, 800, 1.0), seq=1)
        for index in range(18):
            task = session.tasks.add(
                f"Aufgabe {index + 1}: Farbe {index + 1} setzen und Leinwand speichern"
            )
            for note in range(3):
                session.tasks.note(
                    f"Schritt {note + 1} erledigt, Farbe #{index:02x}80ff gewaehlt", task.id
                )
            session.tasks.done(task.id)
        for index in range(2):
            task = session.tasks.add(f"Aufgabe {19 + index}: Export als PNG")
            session.tasks.note("wartet auf die vorherige Aufgabe", task.id)
        session.tasks.add(
            "Aktuelle Aufgabe: Rechteck zeichnen und beschriften", activate=True
        )
        try:
            payload = await session.call(
                "observe", mode="text", include_ui_tree=True, include_ocr=True
            )
        finally:
            await session.close()
        return len(json.dumps(payload).encode("utf-8"))

    return int(asyncio.run(run()))


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def measure_frame_ring_wake_ms(
    samples: int = FRAME_RING_SAMPLES,
) -> WakeLatency:
    """p50/p95 latency from a capture-thread push to wait_for returning."""
    from freefall.capture.ring import FrameRing
    from freefall.types import Frame

    def push_after_delay(ring: FrameRing, pushed_at: list[float], delay: float) -> None:
        deadline = time.perf_counter() + delay
        while time.perf_counter() < deadline:
            pass
        pushed_at.append(time.perf_counter())
        ring.push(Frame(jpeg=b"jpeg", width=64, height=48, t=1.0))

    async def run() -> list[float]:
        rng = random.Random(20261216)
        readings: list[float] = []
        for _ in range(samples):
            ring = FrameRing()
            pushed_at: list[float] = []
            thread = threading.Thread(
                target=push_after_delay,
                args=(ring, pushed_at, rng.uniform(0.005, 0.02)),
                daemon=True,
            )
            thread.start()
            frame = await ring.wait_for(lambda item: item.t >= 1.0, timeout=2.0)
            woke_at = time.perf_counter()
            thread.join(2.0)
            if frame is None or not pushed_at:
                raise RuntimeError("frame ring did not wake before the timeout")
            readings.append((woke_at - pushed_at[0]) * 1000.0)
        return readings

    readings = asyncio.run(run())
    return WakeLatency(
        p50_ms=round(_percentile(readings, 0.50), 3),
        p95_ms=round(_percentile(readings, 0.95), 3),
    )


def collect_metrics() -> list[Metric]:
    wake = measure_frame_ring_wake_ms()
    return [
        Metric(
            "ground_http_roundtrip_ms",
            measure_ground_http_roundtrip_ms(),
            "ms",
        ),
        Metric(
            "prepare_image_passthrough_ms",
            measure_prepare_image_passthrough_ms(),
            "ms",
        ),
        Metric("click_region_mad_ms", measure_click_region_mad_ms(), "ms"),
        Metric(
            "cdp_json_list_requests",
            measure_cdp_json_list_requests(),
            "requests",
        ),
        Metric(
            "safety_gate_decider_calls",
            measure_safety_gate_decider_calls(),
            "calls",
        ),
        Metric("observe_payload_bytes", measure_observe_payload_bytes(), "bytes"),
        Metric("frame_ring_wake_p50_ms", wake.p50_ms, "ms"),
        Metric("frame_ring_wake_p95_ms", wake.p95_ms, "ms"),
    ]


def _stored_value(value: int | float, unit: str) -> int | float:
    if unit == "ms":
        return round(float(value), 3)
    return int(round(float(value)))


def _format_value(value: int | float, unit: str) -> str:
    if unit == "ms":
        return f"{float(value):.3f}"
    return str(int(round(float(value))))


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, int | float]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    metrics = raw.get("metrics") if isinstance(raw, dict) else None
    if not isinstance(metrics, dict):
        return {}
    return {
        str(name): value
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def save_baseline(metrics: list[Metric], path: Path = BASELINE_PATH) -> None:
    payload = {
        "version": 1,
        "metrics": {
            metric.name: _stored_value(metric.value, metric.unit)
            for metric in metrics
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def render_table(metrics: list[Metric], baseline: dict[str, int | float]) -> str:
    name_width = max(len("name"), max(len(metric.name) for metric in metrics))
    value_width = max(
        len("value"),
        max(len(_format_value(metric.value, metric.unit)) for metric in metrics),
    )
    unit_width = max(len("unit"), max(len(metric.unit) for metric in metrics))
    lines = [
        f"{'name':<{name_width}} {'value':>{value_width}} "
        f"{'unit':<{unit_width}} (baseline)"
    ]
    for metric in metrics:
        baseline_value = baseline.get(metric.name)
        baseline_text = (
            _format_value(baseline_value, metric.unit)
            if baseline_value is not None
            else "none"
        )
        lines.append(
            f"{metric.name:<{name_width}} "
            f"{_format_value(metric.value, metric.unit):>{value_width}} "
            f"{metric.unit:<{unit_width}} "
            f"({baseline_text})"
        )
    return "\n".join(lines)


def check_baseline(
    metrics: list[Metric],
    baseline: dict[str, int | float],
) -> list[Regression]:
    """Regressions over the checked-in baseline.

    Count rows have zero tolerance. Timing rows use a 100% relative tolerance
    because CPU microbenchmarks on shared runners vary run to run; payload size
    uses a 25% relative tolerance.
    """
    regressions: list[Regression] = []
    for metric in metrics:
        base = baseline.get(metric.name)
        if base is None:
            regressions.append(
                Regression(
                    metric.name,
                    metric.value,
                    None,
                    metric.unit,
                    "missing baseline",
                )
            )
            continue
        if metric.name in COUNT_METRICS:
            if float(metric.value) > float(base):
                regressions.append(
                    Regression(
                        metric.name,
                        metric.value,
                        base,
                        metric.unit,
                        "0 (exact count)",
                    )
                )
            continue
        relative = (
            TIMING_RELATIVE_TOLERANCE
            if metric.unit == "ms"
            else SIZE_RELATIVE_TOLERANCE
        )
        limit = float(base) * (1.0 + relative)
        if float(metric.value) > limit:
            regressions.append(
                Regression(
                    metric.name,
                    metric.value,
                    base,
                    metric.unit,
                    f"+{relative * 100:g}% relative",
                )
            )
    return regressions


def render_json(
    metrics: list[Metric], baseline: dict[str, int | float]
) -> str:
    payload = {
        "metrics": [
            {
                "name": metric.name,
                "value": _stored_value(metric.value, metric.unit),
                "unit": metric.unit,
                "baseline": baseline.get(metric.name),
            }
            for metric in metrics
        ]
    }
    return json.dumps(payload, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPU-only Freefall hot-path performance smoke harness"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print machine-readable JSON instead of the table.",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write the measured values to scripts/perf_baseline.json.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE_PATH,
        help="Baseline JSON to compare against or update (default: scripts/perf_baseline.json).",
    )
    parser.add_argument(
        "--check-baseline",
        action="store_true",
        help="Exit non-zero if a metric regresses beyond its baseline tolerance.",
    )
    args = parser.parse_args(argv)
    metrics = collect_metrics()
    if args.update_baseline:
        save_baseline(metrics, args.baseline)
    baseline = load_baseline(args.baseline)
    if args.as_json:
        print(render_json(metrics, baseline))
    else:
        print(render_table(metrics, baseline))
    regressions = (
        check_baseline(metrics, baseline) if args.check_baseline else []
    )
    for regression in regressions:
        print(regression.message(), file=sys.stderr)
    return 1 if regressions else 0


if __name__ == "__main__":
    raise SystemExit(main())
