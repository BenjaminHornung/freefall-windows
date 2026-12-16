"""CPU-only tests for the portable performance smoke harness.

These run the harness measurement functions in-process, without the CLI, GPU,
model weights or a running app stack.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HARNESS_PATH = Path(__file__).resolve().parents[3] / "scripts" / "perf_smoke.py"
_spec = importlib.util.spec_from_file_location("perf_smoke_harness", HARNESS_PATH)
assert _spec is not None and _spec.loader is not None
perf_smoke = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = perf_smoke
_spec.loader.exec_module(perf_smoke)

EXPECTED_METRICS = {
    "ground_http_roundtrip_ms",
    "prepare_image_passthrough_ms",
    "click_region_mad_ms",
    "cdp_json_list_requests",
    "safety_gate_decider_calls",
    "observe_payload_bytes",
    "frame_ring_wake_p50_ms",
    "frame_ring_wake_p95_ms",
}


def test_harness_functions_produce_values():
    ground_ms = perf_smoke.measure_ground_http_roundtrip_ms()
    assert isinstance(ground_ms, float) and ground_ms > 0.0

    prepare_ms = perf_smoke.measure_prepare_image_passthrough_ms()
    assert isinstance(prepare_ms, float) and prepare_ms >= 0.0

    mad_ms = perf_smoke.measure_click_region_mad_ms()
    assert isinstance(mad_ms, float) and mad_ms > 0.0

    assert perf_smoke.measure_cdp_json_list_requests() == 1
    assert perf_smoke.measure_safety_gate_decider_calls() == 0

    payload_bytes = perf_smoke.measure_observe_payload_bytes()
    assert isinstance(payload_bytes, int) and payload_bytes > 0

    wake = perf_smoke.measure_frame_ring_wake_ms()
    assert isinstance(wake, perf_smoke.WakeLatency)
    assert wake.p50_ms >= 0.0 and wake.p95_ms >= wake.p50_ms


def test_the_checked_in_baseline_covers_every_harness_metric():
    baseline = perf_smoke.load_baseline()
    assert EXPECTED_METRICS <= set(baseline)
    for name in EXPECTED_METRICS:
        assert isinstance(baseline[name], (int, float))
