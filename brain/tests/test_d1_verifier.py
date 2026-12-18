"""Tests for the optional local LiquidAI d1-2B visual verifier (Intel Arc Vulkan1)."""

from __future__ import annotations

import asyncio
import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from freefall.commands import Command, Rejected, Target, parse_line
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_config
from freefall.server.d1_verifier import D1VisualVerifier, check_verifier_url
from freefall.server.dim_chrome import build_roi_zoom_crop
from freefall.server.dispatch import _expect_matches, _wait_expect, _wait_expect_outcome
from freefall.server.session import Session


def _jpeg_bytes(color: tuple[int, int, int] = (240, 140, 40), size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_check_verifier_url_enforces_loopback_for_cleartext():
    assert check_verifier_url("http://127.0.0.1:8782/") == "http://127.0.0.1:8782"
    assert check_verifier_url("http://localhost:8782") == "http://localhost:8782"
    assert check_verifier_url("https://verifier.internal:8443") == "https://verifier.internal:8443"
    with pytest.raises(ValueError, match="https://"):
        check_verifier_url("http://10.0.0.5:8782")
    with pytest.raises(ValueError):
        check_verifier_url("")
    with pytest.raises(ValueError, match="user or password"):
        check_verifier_url("https://user:secret@verifier.internal:8443")


def test_verifier_url_is_untrusted_in_cwd_config(tmp_path, monkeypatch):
    assert "verifier_url" in CWD_CONFIG_UNTRUSTED
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FREEFALL_VERIFIER_URL", raising=False)
    cwd_config = tmp_path / "freefall.toml"
    cwd_config.write_text('verifier_url = "https://attacker.example"\n', encoding="utf-8")
    # Isolate from the host's %APPDATA%/home user config so only the working-directory
    # freefall.toml is considered; verifier_url must still be ignored as untrusted.
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [cwd_config])
    cfg = load_config()
    assert cfg.verifier_url == ""


def test_parse_expect_visual_command():
    cmd = parse_line('expect visual:"An orange table is visible" 1500')
    assert isinstance(cmd, Command)
    assert cmd.verb == "expect"
    assert cmd.args["target"] == Target("visual", "An orange table is visible")
    assert cmd.args["timeout_ms"] == 1500

    bad = parse_line('expect visual:""')
    assert isinstance(bad, Rejected)


def test_d1_verifier_systemone_contract_and_offline_fallback():
    async def _run():
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/systemone":
                body = json.loads(request.content.decode("utf-8"))
                seen_payloads.append(body)
                qs = body.get("questions") or {}
                if "match" in qs:
                    text = qs["match"]["instructions"].lower()
                    prob = 0.94 if "orange" in text else 0.12
                    return httpx.Response(200, json={"answers": {"match": {"noul": prob}}})
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "modal_blocking": {"noul": 0.91},
                            "loading": {"noul": 0.08},
                        }
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            jpg = _jpeg_bytes()

            ok_res = await verifier.verify_assertion(jpg, "orange table is visible")
            assert ok_res["available"] is True
            assert ok_res["ok"] is True
            assert ok_res["prob"] == pytest.approx(0.94)

            fail_res = await verifier.verify_assertion(jpg, "blue chart is visible")
            assert fail_res["available"] is True
            assert fail_res["ok"] is False
            assert fail_res["prob"] == pytest.approx(0.12)

            guard = await verifier.check_screen_guard(jpg)
            assert guard["available"] is True
            assert guard["modal_blocking"] is True
            assert guard["loading"] is False

        assert len(seen_payloads) == 3
        assert seen_payloads[0]["files"][0].startswith("data:image/jpeg;base64,")
        assert seen_payloads[0]["questions"]["match"]["type"] == "noul"

        def failing_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="overloaded")

        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
            offline = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await offline.verify_assertion(_jpeg_bytes(), "anything")
            assert res["available"] is False
            assert res["ok"] is False

    asyncio.run(_run())


def test_wait_expect_visual_dedups_unchanged_frames_and_passes_on_new_frame():
    async def _run():
        calls: list[str] = []

        class _FakeClock:
            def __init__(self) -> None:
                self.t = 0.0

            def now(self) -> float:
                self.t += 0.05
                return self.t

        class _FakeRing:
            def __init__(self) -> None:
                self.seq = 1

            def newest(self):
                return SimpleNamespace(seq=self.seq, jpeg=b"jpg")

        ring = _FakeRing()

        class _FakeSession:
            def __init__(self) -> None:
                self.clock = _FakeClock()
                self.ring = ring
                self._ui_event_seq = 0

            async def verify_visual_assertion(self, assertion: str) -> dict:
                calls.append(assertion)
                return {"ok": ring.seq >= 2, "available": True}

            async def wait_ui_event(self, seq: int, _timeout: float) -> int:
                if len(calls) == 1 and seq == 0:
                    return 1
                ring.seq = 2
                return seq + 1

        session = _FakeSession()
        cmd = parse_line('expect visual:"Word document contains pasted table" 500')
        assert isinstance(cmd, Command)
        assert await _wait_expect(session, cmd) is True
        assert len(calls) == 2

        assert await _expect_matches(session, Target("visual", "anything"), visual=False) is False

    asyncio.run(_run())


def test_inline_verify_attaches_visual_guard_only_when_configured():
    async def _run():
        cfg_off = Config(verifier_url="")
        sess_off = Session(cfg_off)
        try:
            before = {"ui": [], "windows": [], "browser": None}
            verify = await sess_off._inline_verify_round(before, {})
            assert "visual_guard" not in verify
        finally:
            await sess_off.close()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/systemone":
                return httpx.Response(
                    200,
                    json={"answers": {"modal_blocking": {"noul": 0.88}, "loading": {"noul": 0.04}}},
                )
            return httpx.Response(404)

        cfg_on = Config(verifier_url="http://127.0.0.1:8782")
        sess_on = Session(cfg_on)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sess_on._verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            sess_on._verifier_init = True
            from freefall.types import Frame

            sess_on.ring.push(Frame(_jpeg_bytes(), 320, 200, 1.0), seq=1)
            try:
                before = {"ui": [], "windows": [], "browser": None}
                verify = await sess_on._inline_verify_round(before, {})
                assert verify["visual_guard"]["available"] is True
                assert verify["visual_guard"]["modal_blocking"] is True
                assert verify["visual_guard"]["loading"] is False
                assert "visual_guard_ms" in verify["timings_ms"]
            finally:
                await sess_on.close()

    asyncio.run(_run())


def test_wait_expect_visual_reports_setup_errors_without_waiting():
    async def _run():
        class _Session:
            clock = SimpleNamespace(now=lambda: 0.0)
            ring = SimpleNamespace(newest=lambda: SimpleNamespace(seq=1, jpeg=b"jpg"))

            def __init__(self, result):
                self.result = result

            async def verify_visual_assertion(self, assertion: str) -> dict:
                return self.result

        cmd = parse_line('expect visual:"orange table" 5000')
        cases = [
            (
                {"ok": False, "available": False, "reason": "verifier_not_configured"},
                "not configured",
            ),
            ({"ok": False, "available": False}, "unavailable"),
            ({"ok": False, "available": False, "reason": "no_frame"}, "no captured frame"),
        ]
        for result, needle in cases:
            started = time.perf_counter()
            ok, error = await _wait_expect_outcome(_Session(result), cmd)
            assert ok is False
            assert error and needle in error
            assert time.perf_counter() - started < 0.5

    asyncio.run(_run())


def test_inline_verify_skips_visual_guard_on_stale_frame():
    async def _run():
        calls: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append({"path": request.url.path})
            return httpx.Response(500)

        cfg_on = Config(verifier_url="http://127.0.0.1:8782")
        sess_on = Session(cfg_on)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sess_on._verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            sess_on._verifier_init = True
            from freefall.types import Frame

            sess_on.ring.push(Frame(_jpeg_bytes(), 320, 200, 1.0), seq=1)
            try:
                before = {"ui": [], "windows": [], "browser": None, "frame_seq": 1}
                verify = await sess_on._inline_verify_round(before, {})
                assert "visual_guard" not in verify
                assert calls == []
            finally:
                await sess_on.close()

    asyncio.run(_run())


def test_verify_assertion_compound_runs_single_forward_pass_and_reports_failed_claim():
    async def _run():
        requests_seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append(body)
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "c0": {"type": "noul", "noul": 0.91},
                        "c1": {"type": "noul", "noul": 0.28},
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8783", client=client)
            res = await verifier.verify_assertion(
                _jpeg_bytes(),
                "Orange header visible && Filter arrows visible",
            )
            assert len(requests_seen) == 1
            assert set(requests_seen[0]["questions"]) == {"c0", "c1"}
            assert res["ok"] is False
            assert res["prob"] == 0.28
            assert len(res["failed"]) == 1
            assert res["failed"][0]["assertion"] == "Filter arrows visible"

    asyncio.run(_run())


def _frame_with_box(
    bg: tuple[int, int, int] = (30, 30, 30),
    box_color: tuple[int, int, int] | None = None,
    size: tuple[int, int] = (400, 300),
) -> bytes:
    im = Image.new("RGB", size, bg)
    if box_color is not None:
        from PIL import ImageDraw

        ImageDraw.Draw(im).rectangle([120, 90, 240, 170], fill=box_color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_verify_transition_corrupt_jpeg_returns_structured_abstain():
    async def _run():
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json={"answers": {"transition": {"PASS": 1.0}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            valid = _frame_with_box()
            for before, after in (
                (b"not-a-jpeg", valid),
                (valid, b"not-a-jpeg"),
                (b"bad", b"worse"),
            ):
                res = await verifier.verify_transition(before, after, "Dialog appeared")
                assert set(res) == {
                    "verdict",
                    "available",
                    "probs",
                    "ms",
                    "changed_ratio",
                    "changed_box",
                }
                assert res["verdict"] == "ABSTAIN"
                assert res["available"] is False
                assert res["probs"] == {}
                assert res["changed_ratio"] == 0.0
                assert res["changed_box"] is None
                assert res["ms"] >= 0.0
        assert calls == []

    asyncio.run(_run())


def test_verify_transition_pass_veto_abstain_and_offline():
    async def _run():
        before = _frame_with_box()
        after = _frame_with_box(box_color=(240, 200, 40))
        seen_payloads: list[dict] = []

        scenario = {"mode": "pass"}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            mode = scenario["mode"]
            if mode == "pass":
                probs = {"PASS": 0.91, "VETO": 0.05, "ABSTAIN": 0.04}
            elif mode == "veto":
                probs = {"PASS": 0.06, "VETO": 0.89, "ABSTAIN": 0.05}
            elif mode == "ambiguous":
                probs = {"PASS": 0.48, "VETO": 0.40, "ABSTAIN": 0.12}
            else:
                probs = {"PASS": 0.20, "VETO": 0.10, "ABSTAIN": 0.70}
            return httpx.Response(200, json={"answers": {"transition": {"probabilities": probs}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)

            res_pass = await verifier.verify_transition(
                before,
                after,
                "Yellow dialog appeared",
                uia_diff_lines=["+ Dialog: Confirm", "~ Button: OK"],
            )
            assert res_pass["available"] is True
            assert res_pass["verdict"] == "PASS"
            assert res_pass["changed_ratio"] > 0.0
            assert res_pass["ms"] >= 0.0
            assert res_pass["probs"]["PASS"] == pytest.approx(0.91)

            scenario["mode"] = "veto"
            res_veto = await verifier.verify_transition(before, after, "Yellow dialog appeared")
            assert res_veto["verdict"] == "VETO"

            scenario["mode"] = "ambiguous"
            res_ambig = await verifier.verify_transition(
                before,
                after,
                "Yellow dialog appeared",
                abstain_margin=0.15,
            )
            assert res_ambig["verdict"] == "ABSTAIN"

            scenario["mode"] = "abstain_top"
            res_abstain = await verifier.verify_transition(before, after, "Yellow dialog appeared")
            assert res_abstain["verdict"] == "ABSTAIN"

        q = seen_payloads[0]["questions"]["transition"]
        assert q["type"] == "choice"
        assert set(q["criteria"].keys()) == {"PASS", "VETO", "ABSTAIN"}

        def failing(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        async with httpx.AsyncClient(transport=httpx.MockTransport(failing)) as client:
            offline = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res_off = await offline.verify_transition(before, after, "Yellow dialog appeared")
            assert res_off["available"] is False
            assert res_off["verdict"] == "ABSTAIN"

    asyncio.run(_run())


def test_verify_assertion_uncertain_claim_recovers_on_roi_zoom_pass():
    async def _run():
        payloads: list[dict] = []
        probs = [0.52, 0.88]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            payloads.append(body)
            prob = probs[len(payloads) - 1]
            return httpx.Response(200, json={"answers": {"match": {"noul": prob}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await verifier.verify_assertion(
                _jpeg_bytes(size=(640, 480)),
                "Excel filter dropdown arrows visible",
            )
        assert len(payloads) == 2
        assert res["ok"] is True
        assert res["prob"] == pytest.approx(0.88)
        assert res["zoom_checked"] is True
        assert res["zoom_prob"] == pytest.approx(0.88)
        assert payloads[1]["files"][0] != payloads[0]["files"][0]

    asyncio.run(_run())


def test_verify_assertion_clear_negative_skips_roi_zoom_pass():
    async def _run():
        calls: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"answers": {"match": {"noul": 0.15}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await verifier.verify_assertion(_jpeg_bytes(), "blue chart is visible")
        assert len(calls) == 1
        assert res["ok"] is False
        assert res["prob"] == pytest.approx(0.15)
        assert res["zoom_checked"] is False
        assert res["zoom_prob"] is None

    asyncio.run(_run())


def test_verify_assertion_clear_positive_skips_roi_zoom_pass():
    async def _run():
        calls: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"answers": {"match": {"noul": 0.91}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await verifier.verify_assertion(_jpeg_bytes(), "orange table is visible")
        assert len(calls) == 1
        assert res["ok"] is True
        assert res["prob"] == pytest.approx(0.91)
        assert res["zoom_checked"] is False
        assert res["zoom_prob"] is None

    asyncio.run(_run())


def test_verify_assertion_compound_rechecks_only_uncertain_claim_on_zoom():
    async def _run():
        payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            payloads.append(body)
            if len(payloads) == 1:
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "c0": {"type": "noul", "noul": 0.94},
                            "c1": {"type": "noul", "noul": 0.48},
                        }
                    },
                )
            return httpx.Response(
                200,
                json={"answers": {"c1": {"type": "noul", "noul": 0.88}}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await verifier.verify_assertion(
                _jpeg_bytes(size=(640, 480)),
                "Orange header visible && Filter arrows visible",
            )
        assert len(payloads) == 2
        assert set(payloads[1]["questions"]) == {"c1"}
        assert "filter arrows" in payloads[1]["questions"]["c1"]["instructions"].lower()
        assert res["ok"] is True
        assert res["failed"] == []
        assert res["zoom_checked"] is True
        assert res["zoom_prob"] == pytest.approx(0.88)
        assert res["claims"][0]["prob"] == pytest.approx(0.94)
        assert res["claims"][0].get("zoom_checked") is not True
        assert res["claims"][1]["prob"] == pytest.approx(0.88)
        assert res["claims"][1]["zoom_checked"] is True
        assert res["claims"][1]["zoom_prob"] == pytest.approx(0.88)

    asyncio.run(_run())


_ASSERTION_RESULT_KEYS = {
    "ok",
    "prob",
    "threshold",
    "claims",
    "failed",
    "zoom_checked",
    "zoom_prob",
    "zoom_ms",
    "ms",
    "available",
}


def test_verify_assertions_corrupt_jpeg_returns_unavailable_with_consistent_schema():
    async def _run():
        calls: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"answers": {"c0": {"noul": 0.9}}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            corrupt = b"not-a-valid-jpeg"

            res = await verifier.verify_assertions(corrupt, ["orange table visible"])
            assert res["available"] is False
            assert res["ok"] is False
            assert res["ms"] >= 0.0
            assert set(res) == _ASSERTION_RESULT_KEYS

            empty = await verifier.verify_assertions(corrupt, [])
            assert empty["available"] is False
            assert set(empty) == _ASSERTION_RESULT_KEYS

            single = await verifier.verify_assertion(corrupt, "orange table visible")
            assert single["available"] is False
            assert single["ok"] is False
            assert set(single) >= {
                "ok",
                "prob",
                "threshold",
                "ms",
                "available",
                "zoom_checked",
                "zoom_prob",
                "zoom_ms",
            }
        assert calls == []

    asyncio.run(_run())


def test_verify_assertions_failed_zoom_claim_keeps_zoom_prob_none():
    async def _run():
        payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            payloads.append(body)
            if len(payloads) == 1:
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "c0": {"type": "noul", "noul": 0.94},
                            "c1": {"type": "noul", "noul": 0.48},
                        }
                    },
                )
            return httpx.Response(
                200,
                json={"answers": {"c1": {"type": "noul", "noul": 0.58}}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = D1VisualVerifier("http://127.0.0.1:8782", client=client)
            res = await verifier.verify_assertions(
                _jpeg_bytes(size=(640, 480)),
                ["Orange header visible", "Filter arrows visible"],
            )
        assert len(payloads) == 2
        assert set(payloads[1]["questions"]) == {"c1"}
        assert res["ok"] is False
        assert res["zoom_checked"] is True
        assert res["zoom_prob"] is None
        zoomed = res["claims"][1]
        assert zoomed["zoom_checked"] is True
        assert zoomed["full_prob"] == pytest.approx(0.48)
        assert zoomed["zoom_prob"] == pytest.approx(0.58)
        assert zoomed["prob"] == pytest.approx(0.58)
        assert res["failed"][0]["assertion"] == "Filter arrows visible"

    asyncio.run(_run())


def test_build_roi_zoom_crop_shifts_into_bounds_and_returns_valid_jpeg():
    im = Image.new("RGB", (1000, 800), (10, 10, 10))
    from PIL import ImageDraw

    # ROI hugs the bottom-right corner; crop must shift left/up, never clip it.
    ImageDraw.Draw(im).rectangle([950, 750, 999, 799], fill=(240, 30, 30))
    # Top OS chrome band distinct from content workspace for the default ROI
    # (800px height -> default top offset is 4% = 32px).
    ImageDraw.Draw(im).rectangle([0, 0, 999, 31], fill=(0, 0, 220))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    jpg = buf.getvalue()

    roi_bytes = build_roi_zoom_crop(jpg, roi_box=(950, 750, 50, 50), zoom_fraction=0.5)
    with Image.open(io.BytesIO(roi_bytes)) as out_im:
        assert out_im.format == "JPEG"
        assert out_im.size == (500, 400)
        corner = out_im.getpixel((out_im.width - 4, out_im.height - 4))
    assert corner[0] > 180 and corner[1] < 90 and corner[2] < 90

    default_bytes = build_roi_zoom_crop(jpg)
    with Image.open(io.BytesIO(default_bytes)) as out_default:
        assert out_default.format == "JPEG"
        assert max(out_default.size) <= 960
        top_px = out_default.getpixel((4, 4))
    # Default crop starts below the OS top chrome band (blue), inside content.
    assert top_px[2] < 90 and max(top_px[0], top_px[1]) < 90
