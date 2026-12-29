"""Local Intel Arc iGPU visual verifier backed by LiquidAI d1-2B (`/v1/systemone`).

Runs strictly off the discrete GPU (typically `llama-server --device Vulkan1`
on Intel Arc Pro 140T -> 0 MB RTX VRAM) so visual assertions (`expect
visual:"..."`) and modal-popup checks execute in ~350 ms with zero cloud
vision tokens. Plain HTTP is accepted only for loopback endpoints; a remote
`https://` endpoint is allowed only when the user configures it explicitly
(then screenshots leave the machine and cloud-token counts do not apply).
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

from .._jpeg import parse_jpeg_dimensions
from ..capture.gate import downscale, encode_jpeg
from ..point.dexter import is_loopback
from .dim_chrome import build_dimmed_transition_crop, build_roi_zoom_crop

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 3.0
DEFAULT_MAX_EDGE = 640
DEFAULT_THRESHOLD = 0.65


def check_verifier_url(url: str) -> str:
    raw = str(url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("empty verifier url")
    try:
        parsed = urlparse(raw)
    except ValueError:
        raise ValueError("invalid verifier url") from None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("verifier url must not carry a user or password")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid verifier url scheme {parsed.scheme or 'none'!r}")
    if parsed.scheme == "http" and not is_loopback(parsed.hostname.lower()):
        raise ValueError("non-loopback verifier url must use https://")
    return raw


def _frame_to_data_uri(jpeg: bytes, max_edge: int = DEFAULT_MAX_EDGE) -> str:
    dims = parse_jpeg_dimensions(jpeg)
    if dims is not None and max(dims) <= max_edge:
        return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    with Image.open(io.BytesIO(jpeg)) as im:
        rgb = downscale(im.convert("RGB"), max_edge)
        encoded = encode_jpeg(rgb, quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def split_visual_assertions(assertion: str) -> list[str]:
    """Split a compound visual assertion on `&&` into individual claims."""
    raw = str(assertion or "").strip()
    if not raw:
        return []
    parts = [part.strip() for part in raw.split("&&")]
    return [part for part in parts if part]


def _extract_noul_prob(item: Any) -> float | None:
    if not isinstance(item, dict):
        return None
    for key in ("noul", "probability", "confidence", "prob", "yes"):
        val = item.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    val = item.get("value")
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    return None


_TRANSITION_OPTIONS = ("PASS", "VETO", "ABSTAIN")


def _extract_choice_probs(item: Any, options: tuple[str, ...] = _TRANSITION_OPTIONS) -> dict[str, float]:
    if not isinstance(item, dict):
        return {}
    canonical = {opt.upper(): opt for opt in options}
    for container_key in ("probabilities", "probs", "scores", "distribution"):
        nested = item.get(container_key)
        if isinstance(nested, dict):
            item = nested
            break

    probs: dict[str, float] = {}
    for k, v in item.items():
        canon = canonical.get(str(k).strip().upper())
        if canon is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
            probs[canon] = round(float(v), 4)
    if probs:
        for opt in options:
            probs.setdefault(opt, 0.0)
        return probs

    raw_choice = item.get("choice") if "choice" in item else item.get("value")
    if isinstance(raw_choice, str):
        chosen = canonical.get(raw_choice.strip().upper())
        if chosen is not None:
            conf: float | None = None
            for k in ("confidence", "probability", "prob", "score"):
                v = item.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    conf = max(0.0, min(1.0, float(v)))
                    break
            if conf is None:
                conf = 1.0
            rem = max(0.0, 1.0 - conf) / max(1, len(options) - 1)
            return {opt: round(conf if opt == chosen else rem, 4) for opt in options}
    return {}


class D1VisualVerifier:
    """Async client for a local `llama-server /v1/systemone` LiquidAI d1-2B endpoint."""

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_edge: int = DEFAULT_MAX_EDGE,
        threshold: float = DEFAULT_THRESHOLD,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = check_verifier_url(url)
        self.timeout_s = float(timeout_s)
        self.max_edge = int(max_edge)
        self.threshold = float(threshold)
        self._client = client
        self._owns_client = client is None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s, trust_env=False)
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    async def health(self) -> bool:
        try:
            resp = await self._http().get(f"{self.url}/health", timeout=min(1.5, self.timeout_s))
            return resp.status_code == 200
        except Exception as exc:
            log.debug("d1 verifier health request failed: %s", type(exc).__name__)
            return False

    async def ask(
        self,
        jpeg: bytes,
        *,
        state: str,
        questions: dict[str, str],
    ) -> tuple[dict[str, float], float]:
        """Run a single-forward-pass batch of yes/no (`noul`) questions on one frame."""
        if not jpeg or not questions:
            return {}, 0.0
        started = time.perf_counter()
        try:
            uri = await asyncio.to_thread(_frame_to_data_uri, jpeg, self.max_edge)
            payload = {
                "state": state or "Inspect the current Windows desktop screenshot.",
                "files": [uri],
                "questions": {
                    key: {"type": "noul", "instructions": text}
                    for key, text in questions.items()
                },
            }
            resp = await self._http().post(
                f"{self.url}/v1/systemone",
                json=payload,
                timeout=self.timeout_s,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            if resp.status_code != 200:
                log.debug("d1 verifier answered HTTP %s", resp.status_code)
                return {}, elapsed_ms
            body = resp.json()
        except Exception as exc:
            log.debug("d1 verifier request failed: %s", type(exc).__name__)
            return {}, round((time.perf_counter() - started) * 1000.0, 1)

        root = body.get("answers") if isinstance(body, dict) and isinstance(body.get("answers"), dict) else body
        if not isinstance(root, dict):
            return {}, elapsed_ms
        probs: dict[str, float] = {}
        for key in questions:
            p = _extract_noul_prob(root.get(key))
            if p is not None:
                probs[key] = round(p, 4)
        return probs, elapsed_ms

    async def verify_assertions(
        self,
        jpeg: bytes,
        assertions: list[str],
        *,
        threshold: float | None = None,
        enable_roi_zoom: bool = True,
        roi_zoom_band: tuple[float, float] = (0.38, 0.65),
        roi_box: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate multiple visual assertions in a single d1-2B forward pass.

        Claims landing in the uncertain band (`roi_zoom_band`) get one fast 2x
        zoomed ROI re-check; clear positives and clear negatives never do.
        """
        claims = [str(item or "").strip() for item in assertions if str(item or "").strip()]
        cutoff = self.threshold if threshold is None else float(threshold)
        if not claims:
            return {
                "ok": False,
                "prob": 0.0,
                "threshold": cutoff,
                "claims": [],
                "failed": [],
                "zoom_checked": False,
                "zoom_prob": None,
                "zoom_ms": 0.0,
                "ms": 0.0,
                "available": False,
            }
        questions = {
            f"c{idx}": f"Does the screenshot clearly show or satisfy: {claim}?"
            for idx, claim in enumerate(claims)
        }
        probs, elapsed_ms = await self.ask(
            jpeg,
            state="Verify visual assertions on Windows desktop: " + "; ".join(claims),
            questions=questions,
        )
        if not probs or any(f"c{idx}" not in probs for idx in range(len(claims))):
            return {
                "ok": False,
                "prob": None,
                "threshold": cutoff,
                "claims": [],
                "failed": [],
                "zoom_checked": False,
                "zoom_prob": None,
                "zoom_ms": 0.0,
                "ms": elapsed_ms,
                "available": False,
            }

        low, high = roi_zoom_band
        low = float(low)
        upper = min(max(float(high), low), cutoff)
        uncertain: list[int] = []
        zoom_probs: dict[str, float] = {}
        zoom_checked = False
        zoom_elapsed_ms = 0.0
        if enable_roi_zoom:
            uncertain = [
                idx
                for idx in range(len(claims))
                if low <= probs[f"c{idx}"] < upper
            ]
            if uncertain:
                zoom_checked = True
                zoom_questions = {
                    f"c{idx}": questions[f"c{idx}"]
                    for idx in uncertain
                }
                try:
                    crop_jpeg = await asyncio.to_thread(build_roi_zoom_crop, jpeg, roi_box=roi_box)
                    zoom_probs, zoom_elapsed_ms = await self.ask(
                        crop_jpeg,
                        state=(
                            "Verify visual assertions on a zoomed ROI crop of Windows desktop: "
                            + "; ".join(claims[idx] for idx in uncertain)
                        ),
                        questions=zoom_questions,
                    )
                except Exception as exc:
                    log.debug("d1 verifier ROI zoom crop failed: %s", type(exc).__name__)
                    zoom_probs = {}
                    zoom_elapsed_ms = 0.0

        uncertain_set = set(uncertain) if zoom_checked else set()
        results = []
        failed = []
        min_prob = 1.0
        passed_zoom_probs: list[float] = []
        for idx, claim in enumerate(claims):
            full_prob = probs[f"c{idx}"]
            prob = full_prob
            claim_zoom_prob: float | None = None
            if idx in uncertain_set:
                claim_zoom_prob = zoom_probs.get(f"c{idx}")
                if claim_zoom_prob is not None:
                    prob = max(full_prob, claim_zoom_prob)
            min_prob = min(min_prob, prob)
            passed = prob >= cutoff
            entry: dict[str, Any] = {"assertion": claim, "prob": prob, "ok": passed}
            if idx in uncertain_set:
                entry["zoom_checked"] = True
                entry["full_prob"] = full_prob
                entry["zoom_prob"] = claim_zoom_prob
                # Only claims that actually passed may contribute to the summary
                # `zoom_prob`; a failed zoom re-check must not surface as
                # evidence for the ensemble verdict.
                if passed and claim_zoom_prob is not None:
                    passed_zoom_probs.append(claim_zoom_prob)
            results.append(entry)
            if not passed:
                failed.append(entry)
        return {
            "ok": not failed,
            "prob": round(min_prob, 4),
            "threshold": cutoff,
            "ms": round(elapsed_ms + zoom_elapsed_ms, 1),
            "available": True,
            "claims": results,
            "failed": failed,
            "zoom_checked": zoom_checked,
            "zoom_prob": round(min(passed_zoom_probs), 4) if passed_zoom_probs else None,
            "zoom_ms": round(zoom_elapsed_ms, 1) if zoom_checked else 0.0,
        }

    async def verify_assertion(
        self,
        jpeg: bytes,
        assertion: str,
        *,
        threshold: float | None = None,
        enable_roi_zoom: bool = True,
        roi_zoom_band: tuple[float, float] = (0.38, 0.65),
        roi_box: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate `expect visual:"<assertion>"` locally in ~350 ms (0 cloud tokens).

        Compound assertions separated by `&&` are evaluated in one single forward pass.
        A claim in the uncertain band gets one fast 2x zoomed ROI re-check pass.
        """
        claims = split_visual_assertions(assertion)
        if not claims:
            return {
                "ok": False,
                "prob": 0.0,
                "threshold": self.threshold if threshold is None else float(threshold),
                "ms": 0.0,
                "available": False,
                "zoom_checked": False,
                "zoom_prob": None,
                "zoom_ms": 0.0,
            }
        if len(claims) > 1:
            return await self.verify_assertions(
                jpeg,
                claims,
                threshold=threshold,
                enable_roi_zoom=enable_roi_zoom,
                roi_zoom_band=roi_zoom_band,
                roi_box=roi_box,
            )
        text = claims[0]
        cutoff = self.threshold if threshold is None else float(threshold)
        probs, elapsed_ms = await self.ask(
            jpeg,
            state=f"Verify visual state on Windows desktop: {text}",
            questions={
                "match": f"Does the screenshot clearly show or satisfy: {text}?",
            },
        )
        if "match" not in probs:
            return {
                "ok": False,
                "prob": None,
                "threshold": cutoff,
                "ms": elapsed_ms,
                "available": False,
                "zoom_checked": False,
                "zoom_prob": None,
                "zoom_ms": 0.0,
            }
        prob = probs["match"]

        low, high = roi_zoom_band
        low = float(low)
        upper = min(max(float(high), low), cutoff)
        final_prob = prob
        zoom_checked = False
        zoom_prob: float | None = None
        zoom_elapsed_ms = 0.0
        if enable_roi_zoom and low <= prob < upper:
            zoom_checked = True
            try:
                crop_jpeg = await asyncio.to_thread(build_roi_zoom_crop, jpeg, roi_box=roi_box)
                zoom_probs, zoom_elapsed_ms = await self.ask(
                    crop_jpeg,
                    state=f"Verify visual state on a zoomed ROI crop of Windows desktop: {text}",
                    questions={
                        "match": f"Does the screenshot clearly show or satisfy: {text}?",
                    },
                )
                zoom_prob = zoom_probs.get("match")
                if zoom_prob is not None:
                    final_prob = max(prob, zoom_prob)
            except Exception as exc:
                log.debug("d1 verifier ROI zoom crop failed: %s", type(exc).__name__)

        return {
            "ok": final_prob >= cutoff,
            "prob": final_prob,
            "threshold": cutoff,
            "ms": round(elapsed_ms + zoom_elapsed_ms, 1),
            "available": True,
            "zoom_checked": zoom_checked,
            "zoom_prob": zoom_prob,
            "zoom_ms": round(zoom_elapsed_ms, 1) if zoom_checked else 0.0,
        }

    async def check_screen_guard(self, jpeg: bytes, goal: str = "") -> dict[str, Any]:
        """Detect blocking modal dialogs or loading screens in one forward pass."""
        probs, elapsed_ms = await self.ask(
            jpeg,
            state=goal or "Check if a blocking dialog or loading indicator is visible.",
            questions={
                "modal_blocking": "Is a modal popup, confirmation dialog, or error dialog currently blocking the main application?",
                "loading": "Is the application currently showing a loading spinner, progress bar, or splash screen?",
            },
        )
        if not probs:
            return {"available": False, "ms": elapsed_ms}
        modal_p = probs.get("modal_blocking", 0.0)
        load_p = probs.get("loading", 0.0)
        return {
            "available": True,
            "modal_blocking": modal_p >= self.threshold,
            "modal_prob": modal_p,
            "loading": load_p >= self.threshold,
            "loading_prob": load_p,
            "ms": elapsed_ms,
        }

    async def verify_transition(
        self,
        before_jpeg: bytes,
        after_jpeg: bytes,
        expected_change: str,
        *,
        uia_diff_lines: list[str] | None = None,
        abstain_margin: float = 0.15,
    ) -> dict[str, Any]:
        """Verify a UI transition via a Dim-the-Chrome crop and 3-token choice (PASS/VETO/ABSTAIN)."""
        goal = str(expected_change or "").strip()
        if not goal or not before_jpeg or not after_jpeg:
            return {
                "verdict": "ABSTAIN",
                "available": False,
                "probs": {},
                "ms": 0.0,
                "changed_ratio": 0.0,
                "changed_box": None,
            }

        started = time.perf_counter()
        dim_stats: dict[str, Any] = {"changed_ratio": 0.0, "changed_box": None}
        try:
            crop_jpeg, dim_stats = await asyncio.to_thread(
                build_dimmed_transition_crop,
                before_jpeg,
                after_jpeg,
                uia_diff_lines=uia_diff_lines,
            )
            uri = await asyncio.to_thread(_frame_to_data_uri, crop_jpeg, self.max_edge)
            payload = {
                "state": f"Verify UI transition: {goal}",
                "files": [uri],
                "questions": {
                    "transition": {
                        "type": "choice",
                        "instructions": (
                            f"Expected UI change: {goal}. "
                            "Unchanged background is dimmed; changed regions are bright."
                        ),
                        "criteria": {
                            "PASS": "The expected UI change clearly occurred with no blocking dialog or error.",
                            "VETO": "The expected change clearly failed or an unexpected blocking popup or error appeared.",
                            "ABSTAIN": "Visual and UI evidence is ambiguous or insufficient to decide.",
                        },
                    }
                },
            }
            resp = await self._http().post(
                f"{self.url}/v1/systemone",
                json=payload,
                timeout=self.timeout_s,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            if resp.status_code != 200:
                log.debug("d1 transition verifier answered HTTP %s", resp.status_code)
                return {
                    "verdict": "ABSTAIN",
                    "available": False,
                    "probs": {},
                    "ms": elapsed_ms,
                    "changed_ratio": dim_stats["changed_ratio"],
                    "changed_box": dim_stats["changed_box"],
                }
            body = resp.json()
        except Exception as exc:
            log.debug("d1 transition verifier request failed: %s", type(exc).__name__)
            return {
                "verdict": "ABSTAIN",
                "available": False,
                "probs": {},
                "ms": round((time.perf_counter() - started) * 1000.0, 1),
                "changed_ratio": dim_stats.get("changed_ratio", 0.0),
                "changed_box": dim_stats.get("changed_box"),
            }

        root = body.get("answers") if isinstance(body, dict) and isinstance(body.get("answers"), dict) else body
        probs = _extract_choice_probs(root.get("transition") if isinstance(root, dict) else None)
        if not probs:
            return {
                "verdict": "ABSTAIN",
                "available": False,
                "probs": {},
                "ms": elapsed_ms,
                "changed_ratio": dim_stats["changed_ratio"],
                "changed_box": dim_stats["changed_box"],
            }

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top1_opt, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(top1_prob - top2_prob, 4)

        if top1_opt == "ABSTAIN" or top1_prob < self.threshold or margin < float(abstain_margin):
            verdict = "ABSTAIN"
        else:
            verdict = top1_opt

        return {
            "verdict": verdict,
            "available": True,
            "probs": probs,
            "confidence": round(top1_prob, 4),
            "margin": margin,
            "ms": elapsed_ms,
            "changed_ratio": dim_stats["changed_ratio"],
            "changed_box": dim_stats["changed_box"],
        }


def verifier_from_env(url: str | None = None) -> D1VisualVerifier | None:
    resolved = str(url or os.environ.get("FREEFALL_VERIFIER_URL") or "").strip()
    if not resolved:
        return None
    try:
        return D1VisualVerifier(resolved)
    except ValueError as exc:
        log.warning("ignoring invalid FREEFALL_VERIFIER_URL: %s", exc)
        return None
