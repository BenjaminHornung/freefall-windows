"""freefall_act answers with the settled screen by default, and diff crops ignore carets."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from mcp.types import TextContent
from PIL import Image, ImageDraw

from freefall.capture.annotate import analyze_diff_crop, compute_diff_crop
from freefall.config import Config
from freefall.mcp import build
from freefall.server.session import Session
from freefall.types import Frame

FRAME_SIZE = (1366, 854)


def _screen(*shapes: tuple[tuple[int, int, int, int], str]) -> bytes:
    """Encode a light desktop frame with filled ``(x0, y0, x1, y1)`` boxes, ends included."""
    image = Image.new("RGB", FRAME_SIZE, (245, 245, 245))
    draw = ImageDraw.Draw(image)
    for box, color in shapes:
        draw.rectangle(box, fill=color)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# freefall_act / freefall_run
# ---------------------------------------------------------------------------


class _DesktopSession(Session):
    """Real act/observe routing with one scripted window and recorded input."""

    def __init__(self) -> None:
        super().__init__(Config(decider="local", log_sessions=False))
        self.mode = "drive"
        self.modes = {"dry-run", "drive"}
        self.consent = True
        self.local = False
        self.capabilities = {"ax.query"}
        self.sent_lines: list[str] = []
        self.ring.push(Frame(_screen(), *FRAME_SIZE, 1.0), seq=1)

    def brain(self, **_kwargs):
        async def raw(lines):
            self.sent_lines.extend(lines)
            return [f"{line} (ok)" for line in lines]

        return SimpleNamespace(raw=raw)

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        # The act is done; the user speaks while Freefall still reads the settled screen.
        await self.steer("nimm Blau", mode="queue")
        return [{"id": "e1", "role": "Button", "title": "Speichern", "x": 5, "y": 5, "w": 80, "h": 24}]

    async def ocr_query(self):
        return {"lines": []}

    async def window_list(self):
        return [{"id": 1, "title": "Paint", "exe": "mspaint.exe", "focused": True}]


def test_act_returns_text_state_by_default_and_survives_an_epoch_abort():
    async def _run():
        session = _DesktopSession()
        act = build(session)._tool_manager._tools["freefall_act"].fn
        try:
            content = await act(lines=["press enter"], wait_change_ms=0)
            assert len(content) == 1 and isinstance(content[0], TextContent), "text, no image"
            payload = json.loads(content[0].text)
            assert payload["results"] == ["press enter (ok)"]
            assert payload["frame"]["focus"] == "Paint"
            assert payload["frame"]["ui_summary"][0]["title"] == "Speichern"
            assert payload["steering"] == ["nimm Blau"]

            # The guard stops the batch before any input and has no frame to report.
            session._epoch_tracker.record_event({"kind": "dialog_opened", "title": "Speichern?"})
            aborted = await act(lines=["press delete"], base_epoch=0)
            assert aborted["aborted"] == "epoch_mismatch"
            assert session.sent_lines == ["press enter"]
        finally:
            await session.close()

    asyncio.run(_run())


def test_run_forwards_yield_on_steer_when_requested():
    programs: list[dict] = []

    async def call(op, **kwargs):
        programs.append({"op": op, **kwargs})
        return {"ok": True}

    run = build(SimpleNamespace(call=call))._tool_manager._tools["freefall_run"].fn
    asyncio.run(run(steps=[], yield_on_steer=True))

    assert programs[0].get("yield_on_steer") is True


# ---------------------------------------------------------------------------
# Diff crop
# ---------------------------------------------------------------------------

_CARET = ((1300, 800, 1301, 819), "black")
_MENU_BOX = (1180, 640, 1339, 839)


@pytest.mark.parametrize(
    "shape",
    [
        ((403, 207, 403, 224), "black"),
        # Taller than 256 px^2, and x=412 makes it straddle two 4 px cells.
        ((412, 400, 414, 499), "black"),
        ((401, 401, 412, 412), "blue"),
    ],
    ids=["caret", "heading-caret", "speck"],
)
def test_blinking_noise_alone_counts_as_unchanged(shape):
    result = analyze_diff_crop(_screen(), _screen(shape))

    assert (result.crop_box, result.unchanged, result.noise_filtered) == (None, True, True)
    assert result.token_savings_ratio == 1.0


@pytest.mark.parametrize(
    "shapes",
    [
        [((401, 401, 420, 420), "blue")],
        # Focusing a text field: a faint background plus a hard 2 px underline.
        [((401, 401, 600, 430), "#e6e6e6"), ((401, 429, 600, 430), "black")],
        # "Select all" ticks a column of boxes that are each as small as a speck.
        [((401, y, 412, y + 11), "blue") for y in range(300, 500, 40)],
    ],
    ids=["toggle", "focused-field", "ticked-column"],
)
def test_small_real_changes_are_still_shown(shapes):
    crop_box, unchanged = compute_diff_crop(_screen(), _screen(*shapes))

    assert unchanged is False
    x, y, w, h = crop_box
    for (x0, y0, x1, y1), _color in shapes:
        assert x <= x0 and y <= y0 and x1 < x + w and y1 < y + h


def test_distant_caret_does_not_widen_the_crop():
    dialog = ((100, 100, 299, 249), "orange")

    result = analyze_diff_crop(_screen(), _screen(dialog, _CARET))

    x, y, w, h = result.crop_box
    assert x <= 100 and y <= 100 and x + w >= 300 and y + h >= 250
    assert w <= 200 + 2 * 48 + 8 and h <= 150 + 2 * 48 + 8, "dialog plus padding and rounding"
    assert result.noise_filtered is True
    assert result.area_ratio == pytest.approx(w * h / (FRAME_SIZE[0] * FRAME_SIZE[1]), abs=1e-4)
    assert result.token_savings_ratio > 0.9


def test_caret_changed_rect_does_not_hide_a_menu_opened_before_it():
    """The client's rect describes the newest frame only, not everything since the baseline."""
    x0, y0, x1, y1 = _MENU_BOX
    current = _screen((_MENU_BOX, "orange"))

    crop_box, unchanged = compute_diff_crop(_screen(), current, changed_rect=[200, 200, 2, 18])

    assert unchanged is False
    x, y, w, h = crop_box
    assert x <= x0 and y <= y0 and x1 < x + w and y1 < y + h
    assert x + w <= FRAME_SIZE[0] and y + h <= FRAME_SIZE[1]
