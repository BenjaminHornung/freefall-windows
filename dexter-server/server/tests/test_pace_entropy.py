"""Focused tests for PACE (Place-Aware Coordinate Entropy) and DeixisRunner wiring."""

from __future__ import annotations

import io
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from dexter_server import deixis_runner
from dexter_server.deixis_runner import (
    DEFAULT_IMAGE_MIN_TOKENS,
    IMAGE_MIN_TOKENS_VARIABLE,
    LLAMA_SERVER_VARIABLE,
    MMPROJ_VARIABLE,
    MODEL_VARIABLE,
    DeixisPaths,
    DeixisRunner,
)
from dexter_server.ground_runner import GroundRequest
from dexter_server.pace_entropy import (
    PACE_ENABLE_VARIABLE,
    PACE_TAU_REFUSE_VARIABLE,
    PACE_TAU_SAFE_VARIABLE,
    assess_pace,
    assess_pace_from_logprobs,
)


def _tok(token: str, top_probs: list[float]) -> dict:
    """Build one OpenAI logprobs.content token entry from probabilities."""
    top = [
        {"token": f"alt_{i}" if i > 0 else token, "logprob": math.log(p)}
        for i, p in enumerate(top_probs)
    ]
    return {"token": token, "logprob": top[0]["logprob"], "top_logprobs": top}


def _json_coord_logprobs(
    x_tokens: list[tuple[str, list[float]]],
    y_tokens: list[tuple[str, list[float]]],
) -> list[dict]:
    content = [_tok('{"x": ', [1.0])]
    content.extend(_tok(t, probs) for t, probs in x_tokens)
    content.append(_tok(', "y": ', [1.0]))
    content.extend(_tok(t, probs) for t, probs in y_tokens)
    content.append(_tok("}", [1.0]))
    return content


def test_pace_safe_low_entropy_json():
    content = _json_coord_logprobs(
        [("6", [0.99, 0.01]), ("0", [0.99, 0.01]), ("6", [0.99, 0.01])],
        [("6", [0.99, 0.01]), ("9", [0.99, 0.01])],
    )
    res = assess_pace_from_logprobs(content)
    assert res is not None
    assert res.decision == "safe"
    assert res.entropy < 0.1
    assert 0.9 < res.confidence <= 1.0


def test_pace_place_weighting_and_length_comparability():
    # High uncertainty on MSD (hundreds) vs LSD (units)
    msd_uncertain = _json_coord_logprobs(
        [("6", [0.5, 0.5]), ("0", [1.0]), ("6", [1.0])],
        [("6", [1.0]), ("9", [1.0])],
    )
    lsd_uncertain = _json_coord_logprobs(
        [("6", [1.0]), ("0", [1.0]), ("6", [0.5, 0.5])],
        [("6", [1.0]), ("9", [1.0])],
    )
    res_msd = assess_pace_from_logprobs(msd_uncertain)
    res_lsd = assess_pace_from_logprobs(lsd_uncertain)
    assert res_msd is not None and res_lsd is not None
    assert res_msd.entropy > res_lsd.entropy * 10.0

    # Uniform per-digit entropy: 2-digit and 3-digit coordinates stay comparable
    two_digit = _json_coord_logprobs(
        [("6", [0.7, 0.3]), ("9", [0.7, 0.3])],
        [("4", [0.7, 0.3]), ("2", [0.7, 0.3])],
    )
    three_digit = _json_coord_logprobs(
        [("6", [0.7, 0.3]), ("0", [0.7, 0.3]), ("6", [0.7, 0.3])],
        [("4", [0.7, 0.3]), ("2", [0.7, 0.3]), ("0", [0.7, 0.3])],
    )
    r2 = assess_pace_from_logprobs(two_digit)
    r3 = assess_pace_from_logprobs(three_digit)
    assert r2 is not None and r3 is not None
    assert math.isclose(r2.entropy, r3.entropy, abs_tol=1e-5)


def test_pace_supports_pair_and_multitoken_digits():
    content = [
        _tok("[", [1.0]),
        _tok("606", [0.5, 0.5]),
        _tok(", ", [1.0]),
        _tok("69", [0.5, 0.5]),
        _tok("]", [1.0]),
    ]
    res = assess_pace_from_logprobs(content)
    assert res is not None
    assert math.isclose(res.entropy, math.log(2.0), abs_tol=1e-5)
    assert res.decision == "zoom"


def test_pace_refuse_and_env_overrides(monkeypatch: pytest.MonkeyPatch):
    # Entropy around 1.03 routes to zoom (not premature refusal) under DEFAULT_TAU_REFUSE = 1.15.
    mid_entropy = _json_coord_logprobs(
        [("6", [0.45, 0.35, 0.15, 0.05]), ("0", [1.0]), ("6", [1.0])],
        [("6", [0.45, 0.35, 0.15, 0.05]), ("9", [1.0])],
    )
    res_mid = assess_pace_from_logprobs(mid_entropy)
    assert res_mid is not None
    assert 0.90 < res_mid.entropy < 1.15
    assert res_mid.decision == "zoom"

    # Uniform 4-way split => entropy = ln(4) ≈ 1.386 > 1.15 => refuse
    content = _json_coord_logprobs(
        [("6", [0.25, 0.25, 0.25, 0.25]), ("0", [1.0]), ("6", [1.0])],
        [("6", [0.25, 0.25, 0.25, 0.25]), ("9", [1.0])],
    )
    res = assess_pace_from_logprobs(content)
    assert res is not None
    assert res.decision == "refuse"

    monkeypatch.setenv(PACE_TAU_SAFE_VARIABLE, "0.5")
    monkeypatch.setenv(PACE_TAU_REFUSE_VARIABLE, "2.0")
    res_relaxed = assess_pace_from_logprobs(content)
    assert res_relaxed is not None
    assert res_relaxed.decision == "zoom"


def test_pace_returns_none_without_logprobs_or_coords():
    assert assess_pace({"choices": [{"message": {"content": '{"x": 1, "y": 2}'}}]}) is None
    not_found_lp = [_tok('{"not_found": true}', [0.9, 0.1])]
    assert assess_pace_from_logprobs(not_found_lp) is None


def _screenshot_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (100, 120, 140)).save(buf, format="JPEG")
    return buf.getvalue()


class _LogprobMockServer:
    def __init__(self, argv: list[str], logprobs_content: list[dict]) -> None:
        self.port = int(argv[argv.index("--port") + 1])
        self.requests: list[dict] = []
        self.logprobs_content = logprobs_content
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                outer.requests.append(json.loads(self.rfile.read(length) or b"{}"))
                reply = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"x": 606, "y": 69}'},
                            "logprobs": {"content": outer.logprobs_content},
                        }
                    ],
                    "timings": {"prompt_ms": 5.0, "predicted_ms": 3.0, "predicted_n": 6},
                    "usage": {"completion_tokens": 6},
                }
                body = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def poll(self):
        return None if self.thread.is_alive() else 0

    def wait(self, timeout=None):
        self.thread.join(timeout)
        return 0

    def terminate(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5.0)

    def kill(self) -> None:
        self.terminate()


@pytest.fixture
def fake_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeixisPaths:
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


def test_deixis_runner_wires_pace_confidence_and_refusal(
    fake_paths: DeixisPaths, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(deixis_runner, "spawn", lambda cmd: (_ for _ in ()).throw(AssertionError(cmd)))

    # 1. Zoom-level entropy -> found=True, calibrated confidence < 1.0, pace_entropy in timings
    zoom_lp = _json_coord_logprobs(
        [("6", [0.6, 0.4]), ("0", [0.9, 0.1]), ("6", [0.9, 0.1])],
        [("6", [0.6, 0.4]), ("9", [0.9, 0.1])],
    )
    servers: list[_LogprobMockServer] = []
    runner = DeixisRunner(
        paths=fake_paths,
        launcher=lambda argv: servers.append(_LogprobMockServer(argv, zoom_lp)) or servers[-1],
    )
    try:
        res = runner.run(GroundRequest(instruction="click Save", image_jpeg=_screenshot_bytes()))
        assert res.found is True
        assert 0.0 < res.confidence < 1.0
        assert "pace_entropy" in res.timings
        assert servers[0].requests[0]["logprobs"] is True
        assert servers[0].requests[0]["top_logprobs"] == 5
    finally:
        runner.close()

    # 2. Refuse-level entropy -> found=False, reason="pace_refused"
    refuse_lp = _json_coord_logprobs(
        [("6", [0.2, 0.2, 0.2, 0.2, 0.2]), ("0", [1.0]), ("6", [1.0])],
        [("6", [0.2, 0.2, 0.2, 0.2, 0.2]), ("9", [1.0])],
    )
    runner2 = DeixisRunner(
        paths=fake_paths,
        launcher=lambda argv: _LogprobMockServer(argv, refuse_lp),
    )
    try:
        monkeypatch.setenv(PACE_ENABLE_VARIABLE, "1")
        refused = runner2.run(GroundRequest(instruction="click Ghost", image_jpeg=_screenshot_bytes()))
        assert refused.found is False
        assert refused.reason == "pace_refused"
        assert refused.confidence == 0.0

        monkeypatch.setenv(PACE_ENABLE_VARIABLE, "0")
        allowed = runner2.run(GroundRequest(instruction="click Ghost", image_jpeg=_screenshot_bytes()))
        assert allowed.found is True
    finally:
        runner2.close()
