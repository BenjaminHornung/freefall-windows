"""Portable CPU-only offline benchmark suite for the Freefall local pipeline.

Deterministic, zero-GUI, zero-GPU checks that measure and print JSON + a
Markdown table for:
1. A11y compression of a synthetic 250-node Excel/Browser tree.
2. UIA ribbon/status-bar/close disambiguation accuracy and throughput.
3. OCR word-box centering accuracy vs legacy line-center error.
4. Dim-the-Chrome 1080p diff-crop latency and payload size.
5. EchoPath 0-LLM macro replay latency and CANDID stagnation blocking.
6. Local fast-loop end-to-end overhead with a mocked 0-ms model.

Exit code is 0 only when every accuracy assertion passes.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BRAIN_SRC = ROOT / "brain" / "src"
if str(BRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(BRAIN_SRC))

from PIL import Image, ImageDraw  # noqa: E402

from freefall.server.a11y_compressor import compress_a11y_tree  # noqa: E402
from freefall.server.candid_control import ActionStateTracker  # noqa: E402
from freefall.server.dim_chrome import build_dimmed_transition_crop  # noqa: E402
from freefall.server.dispatch import _match_ui_detailed, _ocr_match_center  # noqa: E402
from freefall.server.echopath import (  # noqa: E402
    EchoPathStore,
    WorkflowMacro,
    replay_macro,
)
from freefall.server.local_loop import LoopUiSnapshot, run_local_microplanner_loop  # noqa: E402
from freefall.server.microplanner import (  # noqa: E402
    MicroPlanResult,
    compact_a11y_for_planner,
)


def _p50_ms(samples: list[float]) -> float:
    return round(statistics.median(samples), 3) if samples else 0.0


def _encode_jpeg(image: Image.Image, *, quality: int = 92) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# 1) A11y Compression
# ---------------------------------------------------------------------------


def _synthetic_raw_tree(node_count: int = 250) -> list[dict[str, Any]]:
    """Deterministic Excel/Browser-like 250-node UIA tree with ghosts and noise."""
    roles = [
        "Button",
        "TabItem",
        "Edit",
        "Text",
        "ListItem",
        "CheckBox",
        "ComboBox",
        "Pane",
        "Group",
    ]
    labels = [
        "Seitenlayout",
        "Start",
        "Einfügen",
        "Speichern",
        "Schließen",
        "Export PDF",
        "Filter",
        "Search",
        "Address",
        "Bookmarks",
    ]
    elements: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for idx in range(node_count):
        role = roles[idx % len(roles)]
        title = f"{labels[idx % len(labels)]} {idx // len(labels)}"
        x = 16 + (idx % 24) * 56
        y = 40 + ((idx // 24) % 18) * 48
        w = 48 + (idx % 5) * 12
        h = 24 + (idx % 3) * 4
        element: dict[str, Any] = {
            "id": f"e{idx + 1}",
            "role": role,
            "title": title,
            "value": f"value-{idx}" if role in ("Edit", "ComboBox") else "",
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "patterns": ["Invoke", "SelectionItem"] if idx % 4 == 0 else [],
            "focused": idx == 5,
            "selected": role == "TabItem" and idx % 9 == 1,
            "enabled": idx % 31 != 0,
        }
        # Ghost nodes: zero-area boxes and offscreen flags.
        if idx % 23 == 0:
            element["w"] = 0
            element["h"] = 0
        elif idx % 29 == 0:
            element["offscreen"] = True
        # Adjacent duplicates exercise Stage 2b dedupe.
        elif previous is not None and idx % 17 == 0:
            element = {
                **previous,
                "id": f"e{idx + 1}",
            }
        elements.append(element)
        if not (idx % 23 == 0 or idx % 29 == 0 or idx % 17 == 0):
            previous = element
    return elements


def bench_a11y_compression(runs: int = 40) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    raw_elements = _synthetic_raw_tree(250)
    for _ in range(3):
        compress_a11y_tree(raw_elements, frame_w=1920, frame_h=1080, max_elements=80)

    latencies: list[float] = []
    result = None
    for _ in range(runs):
        started = time.perf_counter()
        result = compress_a11y_tree(
            raw_elements,
            frame_w=1920,
            frame_h=1080,
            max_elements=80,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)

    assert result is not None
    stats = result.stats
    rendered = "\n".join(
        f"{str(el.get('role', '')).lower()}#{el.get('id')} "
        f"'{el.get('title', '')}' [{el.get('box', [0, 0, 0, 0])[0]},"
        f"{el.get('box', [0, 0, 0, 0])[1]},{el.get('box', [0, 0, 0, 0])[2]},"
        f"{el.get('box', [0, 0, 0, 0])[3]}]"
        for el in result.elements
    )
    prompt_tree = compact_a11y_for_planner(rendered)

    checks = [
        ("raw_count_250", stats.raw_count == 250, f"raw_count={stats.raw_count}"),
        ("ghosts_dropped", stats.ghost_dropped > 0, f"ghost_dropped={stats.ghost_dropped}"),
        ("kept_subset", stats.kept_count < stats.raw_count, f"kept={stats.kept_count}"),
        ("budget_respected", stats.kept_count <= 80, f"kept={stats.kept_count}"),
        (
            "token_savings_positive",
            stats.estimated_token_savings_pct > 0.0,
            f"savings={stats.estimated_token_savings_pct}%",
        ),
        (
            "compact_prompt_bounded",
            0 < len(prompt_tree) <= 3200,
            f"prompt_chars={len(prompt_tree)}",
        ),
    ]
    for name, ok, detail in checks:
        if not ok:
            failures.append(f"a11y_compression.{name}: {detail}")

    record = {
        "raw_nodes": stats.raw_count,
        "compressed_nodes": stats.kept_count,
        "ghost_dropped": stats.ghost_dropped,
        "role_filtered": stats.role_filtered,
        "deduped": stats.deduped,
        "budget_dropped": stats.budget_dropped,
        "token_savings_pct": stats.estimated_token_savings_pct,
        "compact_prompt_chars": len(prompt_tree),
        "p50_ms": _p50_ms(latencies),
        "accuracy_passed": not failures,
    }
    return record, failures


# ---------------------------------------------------------------------------
# 2) UIA Ribbon & Close Disambiguation
# ---------------------------------------------------------------------------


def bench_uia_disambiguation(throughput_iterations: int = 2000) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    status_btn = {
        "id": "status_seitenlayout",
        "role": "Button",
        "title": "Seitenlayout",
        "x": 1610,
        "y": 1040,
        "w": 36,
        "h": 24,
    }
    ribbon_tab = {
        "id": "ribbon_seitenlayout",
        "role": "TabItem",
        "title": "Seitenlayout",
        "x": 240,
        "y": 110,
        "w": 92,
        "h": 26,
    }
    ribbon_btn = {
        "id": "ribbon_btn_seitenlayout",
        "role": "Button",
        "title": "Seitenlayout",
        "x": 240,
        "y": 160,
        "w": 92,
        "h": 26,
    }
    toolbar_zoom = {
        "id": "toolbar_zoom",
        "role": "Button",
        "title": "Zoom",
        "box": [420, 96, 64, 28],
    }
    status_zoom = {
        "id": "status_zoom",
        "role": "Button",
        "title": "Zoom",
        "box": [1720, 1040, 48, 24],
    }
    main_close = {
        "id": "win_close",
        "role": "Button",
        "title": "Schließen",
        "x": 1880,
        "y": 12,
        "w": 36,
        "h": 28,
    }
    pane_close = {
        "id": "pane_close",
        "role": "Button",
        "title": "Schließen",
        "x": 1870,
        "y": 460,
        "w": 24,
        "h": 24,
    }
    ok_left = {"id": "ok_left", "role": "Button", "title": "OK", "x": 320, "y": 480, "w": 80, "h": 30}
    ok_right = {"id": "ok_right", "role": "Button", "title": "OK", "x": 520, "y": 540, "w": 80, "h": 30}
    desc_tab = {
        "id": "file_tab",
        "role": "TabItem",
        "title": "Datei",
        "description": "Speichern",
        "x": 40,
        "y": 80,
        "w": 64,
        "h": 26,
    }
    value_edit = {
        "id": "search_box",
        "role": "Edit",
        "title": "Suche",
        "value": "Speichern",
        "x": 500,
        "y": 80,
        "w": 180,
        "h": 26,
    }
    save_btn = {
        "id": "save_btn",
        "role": "Button",
        "title": "Speichern",
        "x": 480,
        "y": 520,
        "w": 90,
        "h": 30,
    }

    cases = [
        (
            "ribbon_tabitem_beats_status_bar",
            [status_btn, ribbon_tab],
            "Seitenlayout",
            "ribbon_seitenlayout",
            None,
        ),
        (
            "same_band_role_priority",
            [ribbon_btn, ribbon_tab],
            "Seitenlayout",
            "ribbon_seitenlayout",
            None,
        ),
        (
            "top_toolbar_beats_status_bar",
            [status_zoom, toolbar_zoom],
            "Zoom",
            "toolbar_zoom",
            None,
        ),
        (
            "close_safety_refusal",
            [main_close, pane_close],
            "Schließen",
            None,
            "ambiguous",
        ),
        (
            "tied_content_ambiguity",
            [ok_left, ok_right],
            "OK",
            None,
            "ambiguous",
        ),
        (
            "exact_title_beats_description_value",
            [desc_tab, value_edit, save_btn],
            "Speichern",
            "save_btn",
            None,
        ),
    ]

    passed_cases = 0
    for name, elements, needle, expected_id, expected_reason in cases:
        el, reason, _detail = _match_ui_detailed(elements, needle, frame_h=1080)
        actual_id = str(el.get("id")) if isinstance(el, dict) else None
        ok = actual_id == expected_id and reason == expected_reason
        if not ok:
            failures.append(
                f"uia_disambiguation.{name}: expected=({expected_id},{expected_reason}) "
                f"actual=({actual_id},{reason})"
            )
        else:
            passed_cases += 1

    # Throughput over a representative 12-element ribbon/status-bar tree.
    bench_elements = [
        status_btn,
        ribbon_tab,
        ribbon_btn,
        toolbar_zoom,
        status_zoom,
        main_close,
        pane_close,
        ok_left,
        ok_right,
        desc_tab,
        value_edit,
        save_btn,
    ]
    for _ in range(50):
        _match_ui_detailed(bench_elements, "Seitenlayout", frame_h=1080)
    started = time.perf_counter()
    for _ in range(throughput_iterations):
        _match_ui_detailed(bench_elements, "Seitenlayout", frame_h=1080)
    elapsed = max(time.perf_counter() - started, 1e-9)
    throughput = round(throughput_iterations / elapsed, 1)

    total = len(cases)
    accuracy_pct = round(100.0 * passed_cases / total, 1)
    if passed_cases != total:
        failures.append(f"uia_disambiguation.accuracy: {passed_cases}/{total}")

    record = {
        "accuracy_pct": accuracy_pct,
        "cases_passed": passed_cases,
        "cases_total": total,
        "throughput_lookups_per_sec": throughput,
        "accuracy_passed": passed_cases == total,
    }
    return record, failures


# ---------------------------------------------------------------------------
# 3) OCR Word-Box Centering
# ---------------------------------------------------------------------------


def bench_ocr_word_boxes() -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    proportional_line = {
        "text": "I Seitenlayout",
        "x": 10,
        "y": 44,
        "w": 194,
        "h": 24,
        "words": [
            {"text": "I", "x": 10, "y": 44, "w": 4, "h": 24},
            {"text": "Seitenlayout", "x": 24, "y": 44, "w": 180, "h": 24},
        ],
    }
    phrase_line = {
        "text": "Layout Als Tabelle formatieren Optionen",
        "x": 10,
        "y": 50,
        "w": 350,
        "h": 20,
        "words": [
            {"text": "Layout", "x": 10, "y": 50, "w": 40, "h": 20},
            {"text": "Als", "x": 120, "y": 50, "w": 18, "h": 20},
            {"text": "Tabelle,", "x": 142, "y": 50, "w": 58, "h": 20},
            {"text": "formatieren.", "x": 204, "y": 50, "w": 74, "h": 20},
            {"text": "Optionen", "x": 300, "y": 50, "w": 60, "h": 20},
        ],
    }
    cases = [
        ("word_box_proportional", proportional_line, "Seitenlayout", (114, 56)),
        ("word_box_case_insensitive", proportional_line, "SEITENLAYOUT", (114, 56)),
        ("narrow_glyph_word_box", proportional_line, "I", (12, 56)),
        ("multi_word_phrase_union", phrase_line, "Als Tabelle formatieren", (199, 60)),
        ("punctuation_insensitive_word", phrase_line, '"Tabelle,"', (171, 60)),
        ("single_word_in_phrase", phrase_line, "formatieren", (241, 60)),
    ]

    passed = 0
    legacy_errors: list[float] = []
    box_errors: list[float] = []
    for name, line, needle, expected in cases:
        actual = _ocr_match_center(line, needle)
        if actual != expected:
            failures.append(f"ocr_word_boxes.{name}: expected={expected} actual={actual}")
            continue
        passed += 1
        legacy_center = (
            round(float(line["x"]) + float(line["w"]) / 2.0),
            round(float(line["y"]) + float(line["h"]) / 2.0),
        )
        legacy_errors.append(math.hypot(expected[0] - legacy_center[0], expected[1] - legacy_center[1]))
        box_errors.append(math.hypot(actual[0] - expected[0], actual[1] - expected[1]))

    legacy_avg = round(statistics.mean(legacy_errors), 2) if legacy_errors else 0.0
    box_avg = round(statistics.mean(box_errors), 2) if box_errors else 0.0
    px_saved = round(max(0.0, legacy_avg - box_avg), 2)
    total = len(cases)
    accuracy_pct = round(100.0 * passed / total, 1)
    if passed != total:
        failures.append(f"ocr_word_boxes.accuracy: {passed}/{total}")
    if not any(error > 0 for error in legacy_errors):
        failures.append("ocr_word_boxes.legacy_error: expected positive legacy line-center error")

    record = {
        "accuracy_pct": accuracy_pct,
        "cases_passed": passed,
        "cases_total": total,
        "legacy_center_error_px_avg": legacy_avg,
        "wordbox_error_px_avg": box_avg,
        "px_saved_avg": px_saved,
        "accuracy_passed": passed == total,
    }
    return record, failures


# ---------------------------------------------------------------------------
# 4) Dim-the-Chrome 1080p Diff Crop
# ---------------------------------------------------------------------------


def _synthetic_1080p_pair() -> tuple[bytes, bytes, bytes]:
    before = Image.new("RGB", (1920, 1080), (38, 44, 56))
    draw = ImageDraw.Draw(before)
    for y in range(64, 1080, 48):
        draw.line([(0, y), (1920, y)], fill=(52, 60, 76), width=1)
    for x in range(0, 1920, 96):
        draw.line([(x, 64), (x, 1080)], fill=(52, 60, 76), width=1)
    draw.rectangle([0, 0, 1920, 56], fill=(24, 28, 38))
    draw.rectangle([0, 1024, 1920, 1080], fill=(28, 33, 44))

    after = before.copy()
    draw_after = ImageDraw.Draw(after)
    draw_after.rectangle([800, 400, 1020, 520], fill=(224, 184, 54))
    draw_after.rectangle([820, 420, 1000, 500], fill=(248, 244, 226))
    draw_after.rectangle([840, 440, 980, 460], fill=(40, 48, 62))

    jittered = before.copy()
    jitter_pixels = jittered.load()
    for py in range(0, 1080, 4):
        for px in range(0, 1920, 4):
            r, g, b = jitter_pixels[px, py]
            jitter_pixels[px, py] = (min(255, r + 4), min(255, g + 4), min(255, b + 4))

    return _encode_jpeg(before), _encode_jpeg(after), _encode_jpeg(jittered)


def bench_dim_chrome(runs: int = 11) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    before_jpeg, after_jpeg, jittered_jpeg = _synthetic_1080p_pair()

    _, jitter_stats = build_dimmed_transition_crop(
        before_jpeg,
        jittered_jpeg,
        jitter_threshold=18,
    )
    jitter_ok = jitter_stats.get("changed_ratio") == 0.0 and jitter_stats.get("changed_box") is None
    if not jitter_ok:
        failures.append(
            f"dim_chrome.jitter_filter: changed_ratio={jitter_stats.get('changed_ratio')} "
            f"changed_box={jitter_stats.get('changed_box')}"
        )

    for _ in range(2):
        build_dimmed_transition_crop(
            before_jpeg,
            after_jpeg,
            uia_diff_lines=["+ Dialog: Export", "~ Button: Save"],
            out_size=384,
        )

    latencies: list[float] = []
    payload_bytes: list[int] = []
    last_stats: dict[str, Any] = {}
    last_crop: bytes = b""
    for _ in range(runs):
        started = time.perf_counter()
        last_crop, last_stats = build_dimmed_transition_crop(
            before_jpeg,
            after_jpeg,
            uia_diff_lines=["+ Dialog: Export", "~ Button: Save"],
            jitter_threshold=18,
            dim_factor=0.2,
            out_size=384,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        payload_bytes.append(len(last_crop))

    changed_ok = (
        last_stats.get("changed_box") is not None
        and 0.0 < float(last_stats.get("changed_ratio", 0.0)) < 0.2
    )
    if not changed_ok:
        failures.append(
            f"dim_chrome.changed_region: changed_box={last_stats.get('changed_box')} "
            f"changed_ratio={last_stats.get('changed_ratio')}"
        )
    try:
        with Image.open(io.BytesIO(last_crop)) as out_im:
            size_ok = out_im.width <= 384 and out_im.height <= 384
            out_size = [out_im.width, out_im.height]
            top_pixel = out_im.getpixel((4, 4))
            header_dark_ok = max(top_pixel) < 80
    except Exception as exc:  # pragma: no cover - defensive
        size_ok = False
        header_dark_ok = False
        out_size = []
        failures.append(f"dim_chrome.decode: {type(exc).__name__}: {exc}")
    if not size_ok:
        failures.append(f"dim_chrome.output_size: {out_size}")
    if not header_dark_ok:
        failures.append("dim_chrome.header: expected dark UIA header bar")

    payload_kb = round(statistics.mean(payload_bytes) / 1024.0, 2) if payload_bytes else 0.0
    record = {
        "p50_ms": _p50_ms(latencies),
        "payload_kb": payload_kb,
        "changed_box": last_stats.get("changed_box"),
        "changed_ratio": last_stats.get("changed_ratio"),
        "out_size": out_size,
        "jitter_filtered": jitter_ok,
        "accuracy_passed": not failures,
    }
    return record, failures


# ---------------------------------------------------------------------------
# 5) EchoPath Macro Replay & CANDID Stagnation
# ---------------------------------------------------------------------------


def bench_echopath_and_candid(runs: int = 200) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="freefall-bench-echopath-") as tmp:
        store_path = Path(tmp) / "macros.json"
        store = EchoPathStore(store_path)
        macro = WorkflowMacro(
            macro_id="bench_verified_invoice_filter",
            name="Filter Invoices",
            process_name="EXCEL.EXE",
            preconditions={
                "window_title_substring": "Invoices",
                "required_selectors": [
                    {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
                    {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
                ],
            },
            steps=[
                {"action": "click", "line": 'click ui:"Search"'},
                {"action": "click", "line": "click ui#ApplyBtn"},
            ],
            lifecycle="verified",
            success_count=2,
        )
        store.upsert(macro)
        candidate = WorkflowMacro(
            macro_id="bench_candidate_task",
            name="Candidate Task",
            process_name="EXCEL.EXE",
            preconditions={"window_title_substring": "Invoices"},
            steps=[{"action": "click", "line": "click ui#SearchBox"}],
            lifecycle="candidate",
            success_count=1,
        )
        store.upsert(candidate)

        matched = store.find_verified_match(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Filter Invoices",
            available_ui_ids={"SearchBox", "ApplyBtn"},
            available_labels={"Search", "Apply"},
        )
        missing_selector = store.find_verified_match(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Filter Invoices",
            available_ui_ids={"SearchBox"},
            available_labels={"Search"},
        )
        wrong_process = store.find_verified_match(
            process_name="WINWORD.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Filter Invoices",
            available_ui_ids={"SearchBox", "ApplyBtn"},
            available_labels={"Search", "Apply"},
        )
        candidate_only = store.find_verified_match(
            process_name="EXCEL.EXE",
            window_title="Invoices_2026.xlsx - Excel",
            goal="Candidate Task",
            available_ui_ids={"SearchBox"},
            available_labels={"Search"},
        )
        match_checks = [
            ("verified_macro_matches", matched is not None and matched.macro_id == macro.macro_id),
            ("missing_selector_fails_closed", missing_selector is None),
            ("wrong_process_fails_closed", wrong_process is None),
            ("candidate_macro_refused", candidate_only is None),
        ]
        for name, ok in match_checks:
            if not ok:
                failures.append(f"echopath.{name}")

        replay_macro_obj = WorkflowMacro.from_dict(macro.to_dict())
        first = replay_macro(
            replay_macro_obj,
            None,
            lambda step: {"ok": True, "line": step.get("line")},
            store=None,
        )
        replay_ok = (
            first.get("ok") is True
            and first.get("llm_calls") == 0
            and first.get("steps_executed") == 2
        )
        if not replay_ok:
            failures.append(f"echopath.replay_result: {first}")

        latencies: list[float] = []
        for _ in range(runs):
            candidate_macro = WorkflowMacro.from_dict(macro.to_dict())
            started = time.perf_counter()
            out = replay_macro(
                candidate_macro,
                None,
                lambda step: {"ok": True, "line": step.get("line")},
                store=None,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            if out.get("ok") is not True or out.get("llm_calls") != 0:
                failures.append(f"echopath.replay_iteration: {out}")
                break

    # CANDID stagnation tracking/blocking accuracy.
    tracker = ActionStateTracker(stagnation_limit=2)
    frozen = ("Frozen App", "uia_a", "frame_1")
    changed = ("Updated App", "uia_b", "frame_2")
    r1 = tracker.record_transition("click:apply", before_state=frozen, after_state=frozen)
    r2 = tracker.record_transition("click:apply", before_state=frozen, after_state=frozen)
    chk_blocked = tracker.check_action(
        "click:apply",
        window_title=frozen[0],
        a11y_hash=frozen[1],
        frame_hash=frozen[2],
    )
    chk_cleared = tracker.check_action(
        "click:apply",
        window_title=changed[0],
        a11y_hash=changed[1],
        frame_hash=changed[2],
    )
    candid_checks = [
        ("first_no_change_not_blocked", r1.get("blocked") is False and r1.get("stagnation_count") == 1),
        ("second_no_change_blocked", r2.get("blocked") is True and r2.get("stagnation_count") == 2),
        ("blocked_state_reported", chk_blocked.get("blocked") is True),
        ("state_change_clears_block", chk_cleared.get("blocked") is False and tracker.blocked_actions == {}),
    ]
    candid_passed = 0
    for name, ok in candid_checks:
        if ok:
            candid_passed += 1
        else:
            failures.append(f"candid.{name}")
    stagnation_accuracy = round(100.0 * candid_passed / len(candid_checks), 1)
    if candid_passed != len(candid_checks):
        failures.append(f"candid.accuracy: {candid_passed}/{len(candid_checks)}")

    record = {
        "replay_p50_ms": _p50_ms(latencies),
        "replay_llm_calls": 0 if replay_ok else -1,
        "replay_steps_executed": int(first.get("steps_executed", 0)) if replay_ok else 0,
        "stagnation_block_accuracy_pct": stagnation_accuracy,
        "stagnation_checks_passed": candid_passed,
        "stagnation_checks_total": len(candid_checks),
        "accuracy_passed": not failures,
    }
    return record, failures


# ---------------------------------------------------------------------------
# 6) Local Fast-Loop End-to-End (mocked 0-ms model)
# ---------------------------------------------------------------------------


def bench_local_fast_loop(runs: int = 15) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []

    async def _one_loop(*, steps: int = 3) -> dict[str, Any]:
        state_counter = {"snapshot": 0, "plan": 0, "act": 0}

        async def read_state(*, fresh: bool = True) -> LoopUiSnapshot:
            state_counter["snapshot"] += 1
            idx = state_counter["snapshot"]
            return LoopUiSnapshot(
                ui_epoch=idx,
                active_window=f"Bench Window Step {idx}",
                a11y_tree=f"button#e{idx} 'Next' [10,20,80,24]",
                a11y_digest=f"digest-{idx}",
            )

        async def plan_fn(*, ui_epoch: int, **_kwargs) -> MicroPlanResult:
            state_counter["plan"] += 1
            return MicroPlanResult(
                action="batch",
                lines=[f"click ui#e{ui_epoch}"],
                confidence=0.95,
                ms=0.0,
            )

        async def act_fn(*, lines: list[str], **_kwargs):
            state_counter["act"] += 1
            return {"results": [f"{line} (ok)" for line in lines]}

        res = await run_local_microplanner_loop(
            None,
            "Advance benchmark wizard",
            max_steps=steps,
            read_state=read_state,
            plan_fn=plan_fn,
            act_fn=act_fn,
            use_echopath=False,
        )
        res["_calls"] = dict(state_counter)
        return res

    async def _driver() -> tuple[list[float], dict[str, Any]]:
        warmup = await _one_loop()
        if warmup.get("status") != "completed_steps" or warmup.get("steps_executed") != 3:
            failures.append(
                f"fast_loop.warmup: status={warmup.get('status')} "
                f"steps={warmup.get('steps_executed')}"
            )
        samples: list[float] = []
        last_res = warmup
        for _ in range(runs):
            started = time.perf_counter()
            res = await _one_loop()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            samples.append(elapsed_ms / max(1, int(res.get("steps_executed", 0))))
            last_res = res
        return samples, last_res

    samples, first_result = asyncio.run(_driver())
    steps_executed = int(first_result.get("steps_executed", 0))
    calls = first_result.get("_calls", {})
    checks = [
        ("completed_steps", first_result.get("status") == "completed_steps"),
        ("three_steps_executed", steps_executed == 3),
        ("three_planner_calls", calls.get("plan") == 3),
        ("three_act_calls", calls.get("act") == 3),
        ("zero_llm_flag_false_echo", first_result.get("llm_calls") == 3),
        ("telemetry_present", all(
            key in first_result
            for key in ("plan_ms_total", "act_ms_total", "verify_ms_total", "prompt_chars_avg")
        )),
        ("prompt_chars_positive", float(first_result.get("prompt_chars_avg", 0.0)) > 0.0),
    ]
    for name, ok in checks:
        if not ok:
            failures.append(f"fast_loop.{name}")

    record = {
        "steps_per_run": 3,
        "overhead_p50_ms_per_step": _p50_ms(samples),
        "plan_ms_total": first_result.get("plan_ms_total"),
        "act_ms_total": first_result.get("act_ms_total"),
        "verify_ms_total": first_result.get("verify_ms_total"),
        "prompt_chars_avg": first_result.get("prompt_chars_avg"),
        "status": first_result.get("status"),
        "accuracy_passed": not failures,
    }
    return record, failures


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _markdown_table(report: dict[str, Any]) -> str:
    b = report["benchmarks"]
    rows = [
        (
            "A11y Compression",
            "Nodes / savings / p50",
            f"{b['a11y_compression']['raw_nodes']} -> "
            f"{b['a11y_compression']['compressed_nodes']} nodes, "
            f"{b['a11y_compression']['token_savings_pct']}% saved, "
            f"{b['a11y_compression']['p50_ms']} ms",
            "PASS" if b["a11y_compression"]["accuracy_passed"] else "FAIL",
        ),
        (
            "UIA Disambiguation",
            "Accuracy / throughput",
            f"{b['uia_disambiguation']['accuracy_pct']}% "
            f"({b['uia_disambiguation']['cases_passed']}/{b['uia_disambiguation']['cases_total']}), "
            f"{b['uia_disambiguation']['throughput_lookups_per_sec']} lookups/s",
            "PASS" if b["uia_disambiguation"]["accuracy_passed"] else "FAIL",
        ),
        (
            "OCR Word-Box Centering",
            "Accuracy / px saved",
            f"{b['ocr_word_boxes']['accuracy_pct']}% "
            f"({b['ocr_word_boxes']['cases_passed']}/{b['ocr_word_boxes']['cases_total']}), "
            f"{b['ocr_word_boxes']['px_saved_avg']} px avg saved vs line center",
            "PASS" if b["ocr_word_boxes"]["accuracy_passed"] else "FAIL",
        ),
        (
            "Dim-the-Chrome 1080p",
            "p50 / payload",
            f"{b['dim_chrome']['p50_ms']} ms, "
            f"{b['dim_chrome']['payload_kb']} KB",
            "PASS" if b["dim_chrome"]["accuracy_passed"] else "FAIL",
        ),
        (
            "EchoPath + CANDID",
            "Replay p50 / stagnation accuracy",
            f"{b['echopath_candid']['replay_p50_ms']} ms, "
            f"{b['echopath_candid']['stagnation_block_accuracy_pct']}% "
            f"({b['echopath_candid']['stagnation_checks_passed']}/"
            f"{b['echopath_candid']['stagnation_checks_total']})",
            "PASS" if b["echopath_candid"]["accuracy_passed"] else "FAIL",
        ),
        (
            "Local Fast-Loop",
            "Overhead / prompt avg",
            f"{b['local_fast_loop']['overhead_p50_ms_per_step']} ms/step, "
            f"{b['local_fast_loop']['prompt_chars_avg']} chars",
            "PASS" if b["local_fast_loop"]["accuracy_passed"] else "FAIL",
        ),
    ]
    lines = [
        "| Benchmark | Metrics | Result | Accuracy |",
        "| --- | --- | --- | --- |",
    ]
    for name, metric, value, status in rows:
        lines.append(f"| {name} | {metric} | {value} | {status} |")
    return "\n".join(lines)


def run_benchmarks() -> dict[str, Any]:
    a11y, f1 = bench_a11y_compression()
    uia, f2 = bench_uia_disambiguation()
    ocr, f3 = bench_ocr_word_boxes()
    dim, f4 = bench_dim_chrome()
    echo, f5 = bench_echopath_and_candid()
    loop, f6 = bench_local_fast_loop()
    failures = [*f1, *f2, *f3, *f4, *f5, *f6]
    report: dict[str, Any] = {
        "suite": "freefall-offline-pipeline-benchmark",
        "version": 1,
        "mode": "cpu-offline-deterministic",
        "benchmarks": {
            "a11y_compression": a11y,
            "uia_disambiguation": uia,
            "ocr_word_boxes": ocr,
            "dim_chrome": dim,
            "echopath_candid": echo,
            "local_fast_loop": loop,
        },
        "assertions": {
            "all_accuracy_assertions_passed": not failures,
            "failure_count": len(failures),
            "failures": failures,
        },
    }
    report["markdown_table"] = _markdown_table(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the pure JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    report = run_benchmarks()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print(report["markdown_table"])
    print()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if not report["assertions"]["all_accuracy_assertions_passed"]:
        print("\nFAILED accuracy assertions:", file=sys.stderr)
        for failure in report["assertions"]["failures"]:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
