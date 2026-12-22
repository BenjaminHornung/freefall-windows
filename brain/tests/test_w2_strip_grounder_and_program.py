"""Strip-first grounding and the `expect` / `when` guards of `run_program`."""
from __future__ import annotations

import asyncio

import pytest
from test_grounder_direct_llama import _confident_response, _dummy_jpeg, _run_direct_point
from test_program_tool import FakeSession

from freefall.server import program as program_mod
from freefall.server.program import run_program, validate_program_steps

NOT_FOUND = '{"not_found": true}'
CENTER = '{"x": 500, "y": 500}'
SWATCH_IN_PALETTE = "Click the red color swatch in the Paint palette"


# --- Strip-first grounding -------------------------------------------------------------


@pytest.mark.parametrize(
    ("instruction", "frame_size", "native_size", "box", "stage", "click"),
    [
        # Native (480, 182) of 1920x365 is (341.5, 129.6) of the 1366x260 strip.
        (SWATCH_IN_PALETTE, (1366, 854), (1920, 365), (0, 0, 1366, 260), "strip_top", (342, 130)),
        # Native (480, 84) of 1920x169 is (341.5, 59.6) of the strip that starts at y=734.
        ("Klicke auf die Uhr in der Taskleiste", (1366, 854), (1920, 169),
         (0, 734, 1366, 120), "strip_bottom", (342, 794)),
        ("Klicke in der Men\u00fcleiste auf Datei", (1000, 800), None,
         (0, 0, 1000, 256), "strip_top", (250, 128)),
        ("Click Wi-Fi in the system tray", (1000, 700), None,
         (0, 588, 1000, 112), "strip_bottom", (250, 644)),
    ],
    ids=["top-native", "bottom-native", "top-wire", "bottom-wire"],
)
def test_named_band_is_clicked_after_one_strip_probe(
    instruction, frame_size, native_size, box, stage, click
) -> None:
    requested: list[tuple[int, int, int, int]] = []

    async def native_crop(crop_box) -> bytes | None:
        requested.append(crop_box)
        return _dummy_jpeg(*native_size) if native_size else None

    result, dispatched, _, image_sizes, cache_entries = _run_direct_point(
        instruction,
        [_confident_response('{"x": 250, "y": 500}', 0.60)],
        width=frame_size[0],
        height=frame_size[1],
        native_crop_fn=native_crop,
    )
    assert requested == [box]
    assert image_sizes == [native_size or box[2:]]
    assert dispatched == [f"click {click[0]} {click[1]}"]
    assert (result.x, result.y) == result.strip_point == click
    assert cache_entries[0].timings["cascade_stage"] == stage
    assert cache_entries[0].timings["cascade_probes"] == 1


@pytest.mark.parametrize(
    "strip_answer",
    [
        _confident_response(NOT_FOUND, 0.95),
        _confident_response(CENTER, 0.54),
        _confident_response("no idea", 0.95),
    ],
    ids=["not-found", "unsure", "garbage"],
)
def test_unusable_strip_answer_leaves_the_click_to_the_full_frame(strip_answer) -> None:
    result, dispatched, _, image_sizes, cache_entries = _run_direct_point(
        "Click Bold in the toolbar",  # docked at the left side, so not in the strip
        [strip_answer, _confident_response('{"x": 20, "y": 600}', 0.90)],
    )
    assert image_sizes == [(1000, 256), (1000, 800)]
    assert dispatched == ["click 20 480"]
    assert result.stage1_point == (20, 480)
    assert "cascade_stage" not in cache_entries[0].timings


def test_small_target_keeps_its_misclick_guard_after_a_strip_miss() -> None:
    result, dispatched, requests, _, _ = _run_direct_point(
        SWATCH_IN_PALETTE,
        [
            _confident_response(NOT_FOUND, 0.95),
            _confident_response(CENTER, 0.95),
            _confident_response('{"x": 875, "y": 500}', 0.92),  # 150 px off Stage 1
        ],
    )
    assert (result.status, result.detail) == ("error", "cascade_disagreement")
    assert dispatched == []
    assert len(requests) == 3


@pytest.mark.parametrize(
    ("instruction", "size", "guard", "cascade"),
    [
        # The guard judges full frames only, so nothing else may be sent.
        ("Click Bold in the toolbar", (1000, 800), lambda _jpeg: None, "1"),
        ("Click Bold in the toolbar", (1000, 800), None, "0"),
        ("Click Bold in the toolbar", (640, 480), None, "1"),
        ("Click Bold in the bottom toolbar", (1000, 800), None, "1"),
    ],
    ids=["guarded", "cascade-off", "small-frame", "opposite-edge"],
)
def test_strip_is_not_used(monkeypatch, instruction, size, guard, cascade) -> None:
    monkeypatch.setenv("FREEFALL_GROUND_CASCADE", cascade)
    _, dispatched, _, image_sizes, _ = _run_direct_point(
        instruction,
        [_confident_response(CENTER, 0.95)],
        width=size[0],
        height=size[1],
        guard=guard,
    )
    assert image_sizes == [size]
    assert dispatched == [f"click {size[0] // 2} {size[1] // 2}"]


# --- `expect` and `when` in run_program -------------------------------------------------


class _Desktop(FakeSession):
    """The n-th window step brings `titles[n]` to the front shortly after its reply."""

    def __init__(self, responses=None, *, titles=()):
        super().__init__(responses)
        self.titles = list(titles)
        self.ax_elements = [{"title": "Old button"}]  # cached before the step ran
        self.live_elements = [
            {"title": "Status", "value": "Saved 3 rows"},
            {"title": "Password", "value": "hunter2", "is_password": True},
        ]

    async def ax_query(self, fresh=False):
        assert fresh
        return self.live_elements

    async def call(self, op, **kwargs):
        result = await super().call(op, **kwargs)
        if op == "window" and self.titles:
            asyncio.get_running_loop().call_later(
                0.02, setattr, self._epoch_tracker, "foreground_title", self.titles.pop(0)
            )
        return result

    @property
    def ops(self) -> list[str]:
        return [op for op, _ in self.calls]


FIREFOX = "GitHub - Mozilla Firefox"
FOCUS = {"op": "window", "args": {"op": "focus", "target": "Firefox"}}
FOCUS_CHECKED = {**FOCUS, "expect": {"active_window_contains": "firefox"}}
TYPE = {"op": "act", "args": {"lines": ["press ctrl+t"]}}


def _run(session, steps) -> dict:
    return asyncio.run(run_program(session, steps, return_final="none"))


@pytest.fixture
def short_expect_wait(monkeypatch):
    monkeypatch.setattr(program_mod, "EXPECT_TIMEOUT_S", 0.06)
    monkeypatch.setattr(program_mod, "EXPECT_POLL_S", 0.01)


def test_expected_window_may_come_to_the_front_after_the_reply():
    session = _Desktop(titles=[FIREFOX])
    res = _run(session, [FOCUS_CHECKED, TYPE])
    assert res["ok"] is True
    assert session.ops == ["window", "act"]


def test_unmet_expect_stops_before_typing_into_the_wrong_window(short_expect_wait):
    session = _Desktop()  # Excel stays in front although the focus step reports success
    recover = {**TYPE, "when": "on_prev_fail", "expect": {"ui_contains": "Saved"}}
    res = _run(session, [FOCUS_CHECKED, TYPE, recover])
    assert res["ok"] is False
    assert session.ops == ["window"]
    assert res["failed_step"]["error"] == (
        "expect failed: active window 'Book1 - Excel' does not contain 'firefox'"
    )
    # A caller that sends the rest again must not lose its guards.
    assert res["remaining_steps"][1]["when"] == "on_prev_fail"
    assert res["remaining_steps"][1]["expect"] == {"ui_contains": "Saved"}


@pytest.mark.parametrize(
    ("expect", "met"),
    [
        ({"ui_contains": "saved 3"}, True),
        ({"ui_contains": "Old button"}, False),  # only in the cached tree
        ({"ui_contains": "hunter2"}, False),  # a password must not be guessable
        ({"result_contains": "C:\\Reports"}, True),
        ({"result_contains": "D:\\Reports"}, False),
        ({"result_contains": "C:\\Reports", "ui_contains": "Old button"}, False),
    ],
    ids=["ui-value", "stale-ui", "password", "result", "other-result", "all-must-hold"],
)
def test_expect_reads_the_live_ui_and_the_step_result(short_expect_wait, expect, met):
    session = _Desktop({"read": [{"ok": True, "path": "C:\\Reports\\q4.xlsx"}]})
    res = _run(session, [{"op": "read", "expect": expect}])
    assert res["ok"] is met
    assert met or res["failed_step"]["error"].startswith("expect failed: ")


@pytest.mark.parametrize(
    ("step", "attempts"),
    [
        (FOCUS_CHECKED, 2),
        # These ran and only their outcome is missing: a second run would act twice.
        ({**TYPE, "expect": {"active_window_contains": "firefox"}}, 1),
        ({"op": "window", "args": {"op": "launch", "exe": "firefox.exe"},
          "expect": {"active_window_contains": "firefox"}}, 1),
    ],
    ids=["focus", "act", "launch"],
)
def test_retry_after_an_unmet_expect(short_expect_wait, step, attempts):
    session = _Desktop({"act": [["press ctrl+t (ok)"]]}, titles=["Program Manager", FIREFOX])
    res = _run(session, [{**step, "on_fail": "retry"}])
    assert len(session.calls) == attempts
    assert res["ok"] is (attempts == 2)


@pytest.mark.parametrize("focus_works", [True, False])
def test_recovery_step_runs_only_after_a_failure(short_expect_wait, focus_works):
    session = _Desktop(titles=[FIREFOX] if focus_works else [])
    res = _run(
        session,
        [
            {**FOCUS_CHECKED, "on_fail": "skip"},
            {"op": "browser", "args": {"op": "open"}, "when": "on_prev_fail"},
            # The step before that ran, whichever it was, succeeded.
            {"op": "clipboard", "args": {"op": "read"}, "when": "on_prev_fail"},
            {"op": "say", "args": {"text": "ready"}, "when": "always"},
        ],
    )
    assert res["ok"] is True
    assert session.ops == (["window", "say"] if focus_works else ["window", "browser", "say"])
    assert [step.get("skipped", False) for step in res["results"]] == [
        False, focus_works, True, False,
    ]
    assert res["completed_steps"] == 2


def test_always_runs_after_a_failure_but_not_after_a_stop():
    failing = {"op": "clipboard", "args": {"op": "read"}}
    always = {"op": "say", "args": {"text": "done"}, "when": "always"}
    for on_fail, ops in (("skip", ["clipboard", "say"]), ("stop", ["clipboard"])):
        session = _Desktop({"clipboard": [{"ok": False, "error": "locked"}]})
        _run(session, [{**failing, "on_fail": on_fail}, always])
        assert session.ops == ops


def test_user_stop_while_waiting_for_expect_ends_the_program(short_expect_wait):
    session = _Desktop()

    async def stopped_walk(fresh=False):
        session._stop_generation += 1
        return []

    session.ax_query = stopped_walk
    res = _run(session, [{**TYPE, "expect": {"ui_contains": "Saved"}, "on_fail": "skip"}])
    assert res["ok"] is False
    assert "interrupted" in res["failed_step"]["error"]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"when": "sometimes"}, "when 'sometimes'"),
        ({"when": ["always"]}, "when"),
        ({"expect": "Excel"}, "expect must be an object"),
        ({"expect": {"window_contains": "Excel"}}, "window_contains"),
        ({"expect": {"ui_contains": 3}}, "ui_contains must be a non-empty string"),
        ({"expect": {"result_contains": " "}}, "result_contains must be a non-empty string"),
    ],
)
def test_invalid_guards_are_rejected_before_any_step_runs(fields, message):
    session = _Desktop()
    with pytest.raises(ValueError, match=message):
        _run(session, [FOCUS, {**TYPE, **fields}])
    assert session.calls == []


def test_default_when_leaves_stored_programs_unchanged():
    """A changed step would let a re-save clear the quarantine of a stored macro."""
    assert validate_program_steps([{**TYPE, "when": "on_prev_ok"}]) == [
        {"op": "act", "args": TYPE["args"], "label": "", "on_fail": "stop"}
    ]


def test_echopath_hardening_for_word_literals_conditional_focus_and_expect_placeholders(tmp_path):
    from freefall.server.echopath import EchoPathStore, bind_program_steps

    store = EchoPathStore(tmp_path / "macros.json")

    # 1) Word COM literal text/find/replace inputs must require {{placeholders}}.
    for subop, args in (
        ("word_append_paragraph", {"subop": "word_append_paragraph", "paragraphs": ["Geheim"]}),
        ("word_find_replace", {"subop": "word_find_replace", "find": "Kunde", "replace": "Neu"}),
    ):
        with pytest.raises(ValueError, match="placeholder"):
            store.save_program(
                name=f"Word {subop}",
                steps=[{"op": "office", "args": args}],
            )

    # 2) window focus with when='on_prev_fail' must be rejected as a focus proof.
    with pytest.raises(ValueError, match="on_prev_fail"):
        store.save_program(
            name="Conditional focus rejected",
            steps=[
                {"op": "window", "args": {"op": "focus", "target": "Word"}, "when": "on_prev_fail"},
                {"op": "act", "args": {"lines": ["press ctrl+s"]}},
            ],
        )

    # 3) {{param}} placeholders inside step.expect are discovered and bound cleanly.
    macro = store.save_program(
        name="Focus app with expect placeholder",
        steps=[
            {
                "op": "window",
                "args": {"op": "focus", "target": "{{app}}"},
                "expect": {"active_window_contains": "{{app}}"},
            }
        ],
    )
    assert "app" in macro.flexible_params
    bound = bind_program_steps(macro.steps, {"app": "Paint"})
    assert bound[0]["expect"] == {"active_window_contains": "Paint"}
