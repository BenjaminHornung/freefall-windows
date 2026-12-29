"""S7 wiring tests: live verify_transition, LocalLstcState, and A11yCompressor stats in Session."""

from __future__ import annotations

import asyncio
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(color: tuple[int, int, int] = (40, 90, 180), w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _FakeBrain:
    def __init__(self, on_raw=None):
        self._on_raw = on_raw

    async def raw(self, lines: list[str]) -> list[dict]:
        if self._on_raw is not None:
            self._on_raw(lines)
        return [{"ok": True, "line": line} for line in lines]


class _FakeSession(Session):
    def __init__(self, cfg: Config | None = None, *, on_raw=None):
        super().__init__(cfg or Config(decider="local", log_sessions=False))
        self.local = False
        self.capabilities = {"ax.query", "window.op"}
        self.ui_elements: list[dict] = [
            {"id": "b1", "role": "Button", "title": "Save", "x": 10, "y": 10, "w": 60, "h": 24}
        ]
        self.windows_list: list[dict] = [
            {"id": 1, "title": "Editor", "exe": "notepad.exe", "rect": [0, 0, 320, 240]}
        ]
        self._fake_brain = _FakeBrain(on_raw=on_raw)

    def brain(self, *, consume_steer: bool = True):
        return self._fake_brain

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        return list(self.ui_elements)

    async def ocr_query(self):
        return {"lines": []}

    async def window_list(self):
        return list(self.windows_list)


class _StubVerifier:
    def __init__(self, *, verdict: str = "PASS", available: bool = True, raise_exc: Exception | None = None):
        self.verdict = verdict
        self.available = available
        self.raise_exc = raise_exc
        self.timeout_s = 1.0
        self.calls: list[dict] = []

    async def check_screen_guard(self, jpeg: bytes) -> dict:
        return {"available": False}

    async def verify_transition(
        self,
        before_jpeg: bytes,
        after_jpeg: bytes,
        expected_change: str,
        *,
        uia_diff_lines: list[str] | None = None,
    ) -> dict:
        self.calls.append(
            {
                "before_len": len(before_jpeg),
                "after_len": len(after_jpeg),
                "expected_change": expected_change,
                "uia_diff_lines": uia_diff_lines,
            }
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        if not self.available:
            return {"verdict": "ABSTAIN", "available": False, "ms": 2.0, "changed_ratio": 0.0}
        return {
            "verdict": self.verdict,
            "available": True,
            "confidence": 0.91,
            "changed_ratio": 0.14,
            "ms": 12.5,
        }


def test_verify_inline_pass_and_veto_and_lstc_summary():
    async def _run():
        # 1. PASS case
        sess = _FakeSession()
        sess.ring.push(Frame(_jpeg((20, 40, 60)), 320, 240, sess.clock.now()), seq=1)

        # Idle observe must NOT include lstc_summary
        idle_obs = await sess.call("observe", mode="text", detail="brief")
        assert "lstc_summary" not in idle_obs

        stub_pass = _StubVerifier(verdict="PASS")
        sess._verifier = stub_pass
        sess._verifier_init = True

        def _mutate_pass(_lines):
            sess.ring.push(Frame(_jpeg((200, 210, 220)), 320, 240, sess.clock.now()), seq=2)
            sess.ui_elements = [
                {"id": "b1", "role": "Button", "title": "Saved", "x": 10, "y": 10, "w": 60, "h": 24}
            ]

        sess._fake_brain._on_raw = _mutate_pass
        res_pass = await sess.call("act", lines=['click ui:"Save"'], verify_inline=True, wait_change_ms=0)
        assert len(stub_pass.calls) == 1
        assert stub_pass.calls[0]["expected_change"] == 'click ui:"Save"'
        assert res_pass["verify"]["visual_transition"] == {
            "verdict": "PASS",
            "confidence": 0.91,
            "changed_ratio": 0.14,
            "ms": 12.5,
        }
        assert res_pass["timings"]["visual_transition_ms"] == 12.5

        obs_after_pass = await sess.call("observe", mode="text", detail="brief")
        assert "lstc_summary" in obs_after_pass
        assert 'click ui:"Save"' in obs_after_pass["lstc_summary"]["verified_facts"]
        assert obs_after_pass["lstc_summary"]["last_transition"]["verdict"] == "PASS"

        # 2. VETO case
        stub_veto = _StubVerifier(verdict="VETO")
        sess._verifier = stub_veto
        sess._fake_brain._on_raw = lambda _lines: sess.ring.push(
            Frame(_jpeg((250, 20, 20)), 320, 240, sess.clock.now()), seq=3
        )
        res_veto = await sess.call("act", lines=['click ui:"Delete"'], verify_inline=True, wait_change_ms=0)
        assert res_veto["verify"]["visual_transition"]["verdict"] == "VETO"

        obs_after_veto = await sess.call("observe", mode="text", detail="brief")
        assert any(p.startswith("VETO:") for p in obs_after_veto["lstc_summary"]["failed_paths"])
        assert obs_after_veto["lstc_summary"]["last_transition"]["verdict"] == "VETO"

    asyncio.run(_run())


def test_verify_inline_degrades_cleanly_on_verifier_error_and_records_candid_stagnation():
    async def _run():
        sess = _FakeSession()
        sess.ring.push(Frame(_jpeg((10, 10, 10)), 320, 240, sess.clock.now()), seq=1)
        sess._verifier = _StubVerifier(raise_exc=RuntimeError("d1-2B offline"))
        sess._verifier_init = True

        # Repeat identical no-op action twice -> verifier fails cleanly, CANDID blocks on 2nd attempt
        res1 = await sess.call("act", lines=['click ui:"Save"'], verify_inline=True, wait_change_ms=0)
        assert "visual_transition" not in res1["verify"]
        assert "visual_transition_ms" not in res1["timings"]
        assert "candid_blocked" not in res1["verify"]

        res2 = await sess.call("act", lines=['click ui:"Save"'], verify_inline=True, wait_change_ms=0)
        assert res2["verify"]["candid_blocked"]["blocked"] is True

        obs = await sess.call("observe", mode="text", detail="brief")
        assert any("CANDID stagnation" in p for p in obs["lstc_summary"]["failed_paths"])

    asyncio.run(_run())


def test_observe_brief_runs_a11y_compressor_and_surfaces_stats():
    async def _run():
        sess = _FakeSession()
        sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)
        # 25 visible buttons + 5 zero-size ghost nodes = 30 raw elements (> 20 threshold)
        elements = [
            {"id": f"b{i}", "role": "Button", "title": f"Btn {i}", "x": 10, "y": 10 + i * 5, "w": 50, "h": 20}
            for i in range(25)
        ] + [
            {"id": f"g{i}", "role": "Button", "title": f"Ghost {i}", "x": 0, "y": 0, "w": 0, "h": 0}
            for i in range(5)
        ]
        sess.ui_elements = elements

        obs = await sess.call("observe", mode="text", detail="brief")
        assert "a11y_compression" in obs
        stats = obs["a11y_compression"]
        assert stats["raw_count"] == 30
        assert stats["ghost_dropped"] == 5
        assert stats["kept_count"] == 25
        assert stats["modal_isolated"] is False

    asyncio.run(_run())
