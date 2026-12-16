"""Before a ground click the router must capture the frame and the UI snapshot
concurrently, and both must still be captured before the click is dispatched."""

import asyncio
from io import BytesIO

from PIL import Image

from freefall.point.grounder import GroundPointResult
from freefall.point.router import DualLanePointer
from freefall.types import Frame


def _jpeg(color) -> bytes:
    image = Image.new("RGB", (64, 48), color)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _frame(color, t: float) -> Frame:
    return Frame(jpeg=_jpeg(color), width=64, height=48, t=t)


class _SlowFrameSource:
    """Frame source whose current frame has to be awaited."""

    def __init__(self, before: Frame, after: Frame, events: list[str]):
        self.before = before
        self.after = after
        self.events = events
        self.reads = 0

    async def newest(self):
        self.reads += 1
        self.events.append("frame")
        await asyncio.sleep(0.02)
        return self.before

    async def wait_for(self, predicate, timeout):
        self.events.append("wait_for")
        return self.after if predicate(self.after) else None


class _CoordinatedFrameSource:
    """Frame source that only answers once the UI snapshot has started."""

    def __init__(self, before: Frame, after: Frame, events: list[str], release):
        self.before = before
        self.after = after
        self.events = events
        self.release = release

    async def newest(self):
        self.events.append("frame_start")
        try:
            await asyncio.wait_for(self.release.wait(), 0.2)
        except TimeoutError:
            pass
        self.events.append("frame_end")
        return self.before

    async def wait_for(self, predicate, timeout):
        return self.after if predicate(self.after) else None


class _SlowUiSnapshot:
    def __init__(self, events: list[str]):
        self.events = events

    async def __call__(self, fresh: bool):
        self.events.append("ui_fresh" if fresh else "ui")
        await asyncio.sleep(0.02)
        return "after" if fresh else "before"


class _ReleasingUiSnapshot:
    """UI snapshot that unblocks the frame read it is gathered with."""

    def __init__(self, events: list[str], release):
        self.events = events
        self.release = release

    async def __call__(self, fresh: bool):
        label = "ui_fresh" if fresh else "ui"
        self.events.append(f"{label}_start")
        if not fresh:
            self.release.set()
        self.events.append(f"{label}_end")
        return "after" if fresh else "before"


class _GroundLane:
    name = "ground"

    def __init__(self, events: list[str]):
        self.events = events

    async def point(
        self,
        instruction,
        *,
        frames,
        dispatch,
        should_stop=False,
        stop_after_press=False,
    ):
        self.events.append("ground")
        return GroundPointResult(
            "done",
            steps=1,
            step_ms=[1.0],
            lines=["click 10 10"],
            lane="ground",
            x=10,
            y=10,
        )


async def _dispatch(_line: str) -> bool:
    return True


def test_pre_click_frame_and_ui_snapshot_are_awaited_concurrently():
    events: list[str] = []

    async def run():
        release = asyncio.Event()
        source = _CoordinatedFrameSource(
            _frame((30, 60, 90), 0.0), _frame((200, 30, 30), 1.0), events, release
        )
        pointer = DualLanePointer(
            _GroundLane(events),
            None,
            verify_change=True,
            verify_timeout_s=0.2,
            ui_snapshot_fn=_ReleasingUiSnapshot(events, release),
        )
        return await pointer.point("Click Go", frames=source, dispatch=_dispatch)

    result = asyncio.run(run())
    assert result.status == "done"
    # The frame read only answers once the UI query has started, so a
    # sequential prefetch would time it out and finish the frame first.
    assert events.index("ui_start") < events.index("frame_end")


def test_both_pre_click_snapshots_are_read_once_and_before_the_click():
    events: list[str] = []
    source = _SlowFrameSource(
        _frame((30, 60, 90), 0.0), _frame((200, 30, 30), 1.0), events
    )
    pointer = DualLanePointer(
        _GroundLane(events),
        None,
        verify_change=True,
        verify_timeout_s=0.2,
        ui_snapshot_fn=_SlowUiSnapshot(events),
    )

    result = asyncio.run(pointer.point("Click Go", frames=source, dispatch=_dispatch))

    assert result.status == "done"
    assert source.reads == 1
    assert events.index("ground") > events.index("frame")
    assert events.index("ground") > events.index("ui")
