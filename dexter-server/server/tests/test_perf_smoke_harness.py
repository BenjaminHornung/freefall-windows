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


def test_baseline_check_flags_timing_and_count_regressions():
    metrics = [
        perf_smoke.Metric("ground_http_roundtrip_ms", 2.01, "ms"),
        perf_smoke.Metric("prepare_image_passthrough_ms", 1.9, "ms"),
        perf_smoke.Metric("cdp_json_list_requests", 2, "requests"),
        perf_smoke.Metric("safety_gate_decider_calls", 1, "calls"),
        perf_smoke.Metric("observe_payload_bytes", 25001, "bytes"),
    ]
    baseline = {
        "ground_http_roundtrip_ms": 1.0,
        "prepare_image_passthrough_ms": 1.0,
        "cdp_json_list_requests": 1,
        "safety_gate_decider_calls": 0,
        "observe_payload_bytes": 20000,
    }
    messages = [
        regression.message()
        for regression in perf_smoke.check_baseline(metrics, baseline)
    ]
    assert len(messages) == 4
    assert any(
        "ground_http_roundtrip_ms" in message
        and "value 2.010 ms" in message
        and "baseline 1.000 ms" in message
        and "+100% relative" in message
        for message in messages
    )
    assert any(
        "cdp_json_list_requests" in message
        and "value 2 requests" in message
        and "baseline 1 requests" in message
        and "tolerance 0 (exact count)" in message
        for message in messages
    )
    assert any(
        "safety_gate_decider_calls" in message
        and "value 1 calls" in message
        and "baseline 0 calls" in message
        for message in messages
    )
    assert any(
        "observe_payload_bytes" in message
        and "value 25001 bytes" in message
        and "baseline 20000 bytes" in message
        and "+25% relative" in message
        for message in messages
    )
    assert not any("prepare_image_passthrough_ms" in message for message in messages)
