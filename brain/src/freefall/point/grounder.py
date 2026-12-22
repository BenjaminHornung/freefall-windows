"""GroundPointer: one-shot Holo grounding lane over HTTP.

The brain sends the newest target-app frame plus an instruction to
``POST {ground_url}/v1/ground``. The grounder (in dexter-server) answers with a
pixel point and confidence; on success this lane dispatches one click,
double-click or right-click command. Failures return a structured reason
(``not_found``, ``low_confidence``, ``busy``, ``timeout``) so the dual-lane
router can fall back to Dexter without inventing a click.

Privacy: frames come only from the session ring (already masked to the target
app) and pass the same optional guard box as Dexter before leaving the brain.
Plaintext http:// is allowed only on loopback; remote grounders must use https.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import time
import zlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from io import BytesIO
from urllib.parse import urlsplit

import httpx
from PIL import Image

from ..act.errors import classify_point_failure
from ..trace import current_trace
from .dexter import PointResult, PointerError, is_loopback
from .ground_cascade import (
    DEFAULT_AGREE_PX,
    DEFAULT_CROP_FRAC,
    compute_shift_crop,
    crop_image_bytes,
    crop_to_full,
)

logger = logging.getLogger(__name__)

DEFAULT_GROUND_URL = "http://127.0.0.1:8771"
HEALTH_TIMEOUT_S = 3.0

_DOUBLE = re.compile(r"\b(?:double[-\s]?click|double|doppelklick(?:en)?)\b", re.IGNORECASE)
_RIGHT = re.compile(r"\b(?:right[-\s]?click|right[-\s]?klick|rechtsklick(?:en)?)\b", re.IGNORECASE)

LOCAL_RADIUS_PX = 48
LOCAL_MAD_THRESHOLD = 3.5
_LOCAL_SAMPLE_LONG_EDGE = 48
MAX_ZOOM_REFINEMENT_PX = 96.0
# Below this Stage-2 confidence a moved point is noise, not a refinement.
ZOOM_REFINE_MIN_CONF = 0.55
# Calibrated on Qwen3.5/Holo-3.1 digit-token geometric-mean logprobs where
# normal hits cluster at 0.44-0.56 due to last-digit pixel entropy.
DEFAULT_DIRECT_ZOOM_BELOW = 0.48
DEFAULT_DIRECT_REFUSE_BELOW = 0.25
# When Stage 2 disagrees, Stage 1 only wins from here on. In the live gate run
# Stage 1 hit 83% of its targets from 0.65 upwards but 38% at 0.40-0.48.
DIRECT_LLAMA_STAGE1_FALLBACK_MIN_CONF = 0.65
STAGE1_FALLBACK_MIN_CONF = 0.78
STAGE1_NOT_FOUND_OVERRIDE_CONF = 0.78
# Small targets get a tighter crop than DEFAULT_CROP_FRAC so they fill more of
# the model input, but never less than this many wire pixels of context.
SMALL_TARGET_CROP_FRAC = 0.4
SMALL_TARGET_CROP_MIN_PX = 320
# Paint's color fields are 21 px apart, so DEFAULT_AGREE_PX would count the
# neighboring color as the same target.
SMALL_TARGET_AGREE_PX = 9.0
# A client without capture.crop support must not hold up the click.
NATIVE_CROP_TIMEOUT_S = 1.0
# From this long edge on, small controls are only a few model pixels wide.
LARGE_IMAGE_MIN_PX = 800
# An instruction that names a band at the top or bottom edge is first grounded on
# that strip alone: one sharp probe instead of the full frame plus a zoom.
TOP_STRIP_FRAC = 0.32
TOP_STRIP_MAX_PX = 260
BOTTOM_STRIP_FRAC = 0.16
BOTTOM_STRIP_MAX_PX = 120
STRIP_ACCEPT_MIN_CONF = 0.55

CropBox = tuple[int, int, int, int]
NativeCropFn = Callable[[CropBox], Awaitable[bytes | None]]

_SMALL_VISUAL_TARGET_RE = re.compile(
    r"swatch|color|colour|farbe|farbfeld|icon|symbol|checkbox|radio|slider|"
    r"handle|pixel|dot|tiny|small|klein|eck|corner|palette|pinsel|brush",
    re.IGNORECASE,
)
_TOP_BAND_RE = re.compile(
    r"\bribbon|\b(?:tool|menu|tab|title)[\s-]?bar|\bpalette|\bcolou?r[\s-]+(?:swatch|circle)|"
    r"farbfeld|farbpalette|symbolleiste|men(?:\u00fc|ue)leiste",
    re.IGNORECASE,
)
_BOTTOM_BAND_RE = re.compile(
    r"\b(?:task|status)[\s-]?bar|\bsystem[\s-]?tray|taskleiste|statusleiste", re.IGNORECASE
)
_AT_TOP_RE = re.compile(r"\b(?:top|oben|obere\w*)\b", re.IGNORECASE)
_AT_BOTTOM_RE = re.compile(r"\b(?:bottom|unten|untere\w*)\b", re.IGNORECASE)


@dataclass
class GroundPointResult(PointResult):
    """PointResult with the clicked frame pixel for local change verification.

    The stage fields say what each grounding pass answered and how long it took,
    for the strip and Stage 2 including their crop. They are also set on refusals;
    points and ``shift_px`` are in frame pixels.
    """

    x: int | None = None
    y: int | None = None
    strip_ms: float | None = None
    strip_point: tuple[int, int] | None = None
    stage1_ms: float | None = None
    stage1_point: tuple[int, int] | None = None
    stage2_ms: float | None = None
    stage2_point: tuple[int, int] | None = None
    shift_px: float | None = None


@dataclass
class _GroundCacheEntry:
    x: int
    y: int
    confidence: float
    timings: dict
    inference_ms: float
    saved_ms: float
    stored_at: float


@dataclass
class _CropAnswer:
    """What the grounder answered for a crop, with its point in frame pixels."""

    body: dict
    confidence: float | None
    point: tuple[int, int] | None
    native: bool


def _failure_result(status: str, detail: str) -> GroundPointResult:
    failure = classify_point_failure(status, detail)
    result = GroundPointResult(status, detail, lane="ground")
    result.reason_code = failure.reason_code
    result.hint = failure.hint
    result.cache_hit = False
    return result


def _decode_rgb(jpeg: bytes) -> tuple[bytes, int, int]:
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
        im.load()
        rgb = im if im.mode == "RGB" else im.convert("RGB")
        return rgb.tobytes(), rgb.width, rgb.height


def _luma(rgb: bytes, index: int) -> float:
    return 0.299 * rgb[index] + 0.587 * rgb[index + 1] + 0.114 * rgb[index + 2]


def local_click_region_mad(
    before_jpeg: bytes,
    after_jpeg: bytes,
    x: int,
    y: int,
    radius_px: int = LOCAL_RADIUS_PX,
) -> float | None:
    """BT.601 luma MAD in the clamped click box, sampled on a <=48x48 grid."""
    before, width, height = _decode_rgb(before_jpeg)
    after, after_width, after_height = _decode_rgb(after_jpeg)
    if (width, height) != (after_width, after_height) or width <= 0 or height <= 0:
        return None
    radius = max(0, int(radius_px))
    x0 = max(0, int(x) - radius)
    y0 = max(0, int(y) - radius)
    x1 = min(width - 1, int(x) + radius)
    y1 = min(height - 1, int(y) + radius)
    if x1 < x0 or y1 < y0:
        return None
    step_x = max(1, math.ceil((x1 - x0 + 1) / _LOCAL_SAMPLE_LONG_EDGE))
    step_y = max(1, math.ceil((y1 - y0 + 1) / _LOCAL_SAMPLE_LONG_EDGE))
    total = 0.0
    samples = 0
    for yy in range(y0, y1 + 1, step_y):
        row = yy * width * 3
        for xx in range(x0, x1 + 1, step_x):
            index = row + xx * 3
            total += abs(_luma(before, index) - _luma(after, index))
            samples += 1
    if samples == 0:
        return None
    return max(0.0, min(255.0, total / samples))


def local_click_region_changed(
    before_jpeg: bytes,
    after_jpeg: bytes,
    x: int,
    y: int,
    radius_px: int = LOCAL_RADIUS_PX,
    threshold: float = LOCAL_MAD_THRESHOLD,
) -> bool:
    """True when the click region changed by more than threshold luma levels."""
    mad = local_click_region_mad(before_jpeg, after_jpeg, x, y, radius_px)
    return mad is not None and mad > threshold


async def local_click_region_mad_async(
    before_jpeg: bytes,
    after_jpeg: bytes,
    x: int,
    y: int,
    radius_px: int = LOCAL_RADIUS_PX,
) -> float | None:
    """Await :func:`local_click_region_mad` on a worker thread."""
    return await asyncio.to_thread(
        local_click_region_mad, before_jpeg, after_jpeg, x, y, radius_px
    )


async def local_click_region_changed_async(
    before_jpeg: bytes,
    after_jpeg: bytes,
    x: int,
    y: int,
    radius_px: int = LOCAL_RADIUS_PX,
    threshold: float = LOCAL_MAD_THRESHOLD,
) -> bool:
    """Threaded :func:`local_click_region_changed` for use on the event loop.

    Two JPEG decodes plus the per-pixel diff would otherwise stall the loop for
    the whole verification; the value and the Unreadable (None) case are the
    same as the synchronous helper.
    """
    mad = await local_click_region_mad_async(before_jpeg, after_jpeg, x, y, radius_px)
    return mad is not None and mad > threshold


def check_ground_url(url: str) -> str:
    """Validate a grounder base URL. Errors never echo the URL (it may hold a secret)."""
    try:
        parts = urlsplit(url)
        has_userinfo = parts.username is not None or parts.password is not None or "@" in parts.netloc
    except ValueError:
        raise PointerError("ground url is not a valid URL") from None
    if has_userinfo or "@" in url.split("/v1/", 1)[0]:
        raise PointerError("ground url must not carry a user or password; set DEXTER_SERVER_KEY instead")
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise PointerError(f"ground url must be http://127.0.0.1:port or https://host:port (got scheme {parts.scheme or 'none'!r})")
    if scheme == "http" and not is_loopback(parts.hostname):
        raise PointerError("ground url must use https:// for remote hosts; http:// is allowed only on loopback")
    if parts.query or parts.fragment:
        raise PointerError("ground url must not carry a query or fragment")
    if parts.path not in ("", "/"):
        raise PointerError("ground url takes no path; /v1/ground and /v1/health are fixed")
    return url.rstrip("/")


# Alias mirroring dexter.py's check_url name.
check_url = check_ground_url


def _resolved_key(key: str | None) -> str | None:
    if key:
        return key
    value = os.environ.get("DEXTER_SERVER_KEY")
    return value or None


def _auth_headers(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _client_kwargs(url: str, key: str | None, timeout: float) -> dict:
    parts = urlsplit(url)
    return {
        "timeout": timeout,
        "headers": _auth_headers(key),
        "trust_env": not is_loopback(parts.hostname),
    }


def _request_kwargs(key: str | None, timeout: float) -> dict:
    return {"timeout": timeout, "headers": _auth_headers(key)}


def infer_click(instruction: str) -> str:
    """Return the command verb/button inferred from the instruction."""
    if _DOUBLE.search(instruction):
        return "double"
    if _RIGHT.search(instruction):
        return "right"
    return "left"


def click_line(instruction: str, x: int, y: int) -> str:
    kind = infer_click(instruction)
    if kind == "double":
        return f"double {x} {y}"
    if kind == "right":
        return f"click {x} {y} right"
    return f"click {x} {y}"


_DIRECT_GROUND_POINT_SCHEMA = {
    "properties": {
        "x": {
            "description": "X coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "X",
            "type": "integer",
        },
        "y": {
            "description": "Y coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "Y",
            "type": "integer",
        },
    },
    "required": ["x", "y"],
    "title": "VisualLocalizerOutput",
    "type": "object",
}
_DIRECT_GROUND_NOT_FOUND_SCHEMA = {
    "properties": {
        "not_found": {"const": True, "title": "Not Found", "type": "boolean"}
    },
    "required": ["not_found"],
    "title": "NotFound",
    "type": "object",
}
_DIRECT_GROUND_JSON_RE = re.compile(r"\{[^{}]*\}")


def _build_direct_ground_prompt(target: str) -> str:
    schema = {"anyOf": [_DIRECT_GROUND_POINT_SCHEMA, _DIRECT_GROUND_NOT_FOUND_SCHEMA]}
    return (
        "Localize an element on the GUI image according to the provided target and output a click position.\n"
        f" * You must output a valid JSON following the format: {schema}\n"
        ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
        f" Your target is:\n{target}"
    )


def parse_direct_llama_ground_reply(
    text: str, *, width: int, height: int, elapsed_ms: float = 0.0
) -> dict | None:
    """Parse Holo-3.1/Deixis JSON (`0..1000` or `not_found`) into `/v1/ground` response schema."""
    match = _DIRECT_GROUND_JSON_RE.search(str(text or ""))
    if match is None:
        return None
    try:
        pred = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(pred, dict):
        return None
    if pred.get("not_found") is True:
        return {"found": False, "reason": "not_found", "timings": {"total_ms": round(elapsed_ms, 2)}}
    raw_x = pred.get("x")
    raw_y = pred.get("y")
    if (
        isinstance(raw_x, bool)
        or isinstance(raw_y, bool)
        or not isinstance(raw_x, (int, float))
        or not isinstance(raw_y, (int, float))
        or not math.isfinite(raw_x)
        or not math.isfinite(raw_y)
    ):
        return None
    if raw_x < 0 or raw_x > 1000 or raw_y < 0 or raw_y > 1000 or width <= 0 or height <= 0:
        return None
    px = max(0, min(width - 1, int(round((float(raw_x) / 1000.0) * width))))
    py = max(0, min(height - 1, int(round((float(raw_y) / 1000.0) * height))))
    return {
        "found": True,
        "x": px,
        "y": py,
        "confidence": 0.90,
        "timings": {"total_ms": round(elapsed_ms, 2)},
    }


def _geometric_mean_probability(logprobs: list[float]) -> float:
    mean_logprob = sum(logprobs) / len(logprobs)
    if mean_logprob >= 0.0:
        return 0.99
    probability = math.exp(mean_logprob)
    return max(0.01, min(0.99, probability))


def confidence_from_chat_logprobs(choice: dict) -> float | None:
    """Return geometric-mean token confidence from a chat-completion choice.

    Coordinate/digit tokens carry the confidence of the predicted JSON
    coordinates. When the reply has no digit tokens, all finite content token
    logprobs are used instead. Missing or empty logprobs return ``None`` so
    callers can keep their legacy fallback confidence.
    """
    if not isinstance(choice, dict):
        return None
    logprobs_obj = choice.get("logprobs")
    if not isinstance(logprobs_obj, dict):
        return None
    content = logprobs_obj.get("content")
    if not isinstance(content, list) or not content:
        return None
    digit_logprobs: list[float] = []
    all_logprobs: list[float] = []
    for entry in content:
        if not isinstance(entry, dict):
            continue
        token = entry.get("token")
        logprob = entry.get("logprob")
        if (
            isinstance(logprob, bool)
            or not isinstance(logprob, (int, float))
            or not math.isfinite(logprob)
        ):
            continue
        value = float(logprob)
        all_logprobs.append(value)
        if isinstance(token, str) and any("0" <= ch <= "9" for ch in token):
            digit_logprobs.append(value)
    selected = digit_logprobs or all_logprobs
    if not selected:
        return None
    return _geometric_mean_probability(selected)


def classify_direct_pace_decision(
    confidence: float,
    instruction: str,
    *,
    has_logprobs: bool,
    zoom_below: float = DEFAULT_DIRECT_ZOOM_BELOW,
    refuse_below: float = DEFAULT_DIRECT_REFUSE_BELOW,
    width: int = 0,
    height: int = 0,
) -> str:
    """Classify a direct llama-server grounding into PACE accept/zoom/refuse.

    Small visual controls on a large image always zoom so tiny swatches/icons
    are re-localized on the crop. That holds below ``refuse_below`` too: the full
    frame shows them too small for a confident answer, so Stage 2 decides. Other
    targets refuse there, and zoom on a low token-probability confidence when
    logprobs are available. Omitted/unknown dimensions are treated as large for
    direct helper calls.
    """
    large_image = (width <= 0 and height <= 0) or max(width, height) >= LARGE_IMAGE_MIN_PX
    if large_image and _is_small_visual_target(instruction):
        return "zoom"
    if confidence < refuse_below:
        return "refuse"
    if has_logprobs and confidence < zoom_below:
        return "zoom"
    return "accept"


def _is_small_visual_target(instruction: str) -> bool:
    return _SMALL_VISUAL_TARGET_RE.search(str(instruction or "")) is not None


def _zoom_crop_box(width: int, height: int, x: int, y: int, instruction: str) -> CropBox:
    """Stage-2 crop ``(x, y, w, h)`` in frame pixels around the Stage-1 point."""
    crop_frac = DEFAULT_CROP_FRAC
    if _is_small_visual_target(instruction):
        min_frac = SMALL_TARGET_CROP_MIN_PX / min(width, height)
        crop_frac = min(1.0, max(SMALL_TARGET_CROP_FRAC, min_frac))
    left, top, crop_w, crop_h = compute_shift_crop(width, height, x, y, crop_frac=crop_frac)
    return left, top, crop_w, crop_h


def _strip_crop(width: int, height: int, instruction: str) -> tuple[str, CropBox] | None:
    """Return the ``cascade_stage`` name and crop box of the band the instruction names.

    None when the frame is small or the instruction does not clearly mean one band:
    it names none, both, or places it at the opposite edge ("the bottom toolbar").
    """
    if max(width, height) < LARGE_IMAGE_MIN_PX:
        return None
    text = str(instruction or "")
    top_band = _TOP_BAND_RE.search(text) is not None
    bottom_band = _BOTTOM_BAND_RE.search(text) is not None
    if top_band and not bottom_band and not _AT_BOTTOM_RE.search(text):
        strip_h = max(1, min(TOP_STRIP_MAX_PX, round(TOP_STRIP_FRAC * height)))
        return "strip_top", (0, 0, width, strip_h)
    if bottom_band and not top_band and not _AT_TOP_RE.search(text):
        strip_h = max(1, min(BOTTOM_STRIP_MAX_PX, round(BOTTOM_STRIP_FRAC * height)))
        return "strip_bottom", (0, height - strip_h, width, strip_h)
    return None


def _jpeg_size(jpeg: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
        return im.size


def _coord(body: dict, name: str, limit: int) -> int | None:
    value = body.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    coord = int(round(value))
    if coord < 0 or coord >= limit:
        return None
    return coord


def _confidence(body: dict) -> float | None:
    value = body.get("confidence", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _body_timings(body: dict) -> dict:
    timings = body.get("timings")
    return timings if isinstance(timings, dict) else {}


def _note_ground_timings(trace, raw_timings: dict) -> None:
    """Copy the grounder's own finite stage timings into the action trace."""
    if trace is None:
        return
    timings = {}
    for key in ("prep_ms", "prefill_ms", "decode_ms", "total_ms", "wake_ms"):
        value = raw_timings.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            timings[key] = round(float(value), 2)
    if timings:
        trace.note(ground_timings=timings)


async def probe(url: str, key: str | None = None, timeout: float = HEALTH_TIMEOUT_S) -> str:
    """GET {url}/v1/health and return a plain status line. Sends no frames."""
    base = check_ground_url(url)
    key = _resolved_key(key)
    try:
        async with httpx.AsyncClient(**_client_kwargs(base, key, timeout)) as client:
            resp = await client.get(f"{base}/v1/health")
            if resp.status_code == 404:
                llama_resp = await client.get(f"{base}/health")
                if llama_resp.status_code == 200:
                    return "health ok, resident=llama-server, lanes=ground"
    except httpx.TimeoutException as exc:
        raise PointerError(f"ground health timed out after {timeout:g} s") from exc
    except httpx.HTTPError as exc:
        raise PointerError(f"cannot reach ground-server ({type(exc).__name__})") from exc
    if resp.status_code != 200:
        raise PointerError(f"ground health returned HTTP {resp.status_code}")
    try:
        body = resp.json()
    except ValueError as exc:
        raise PointerError("ground health returned invalid JSON") from exc
    if not isinstance(body, dict):
        raise PointerError("ground health returned invalid JSON")
    resident = body.get("resident") or "none"
    lanes = body.get("lanes")
    lanes_text = ",".join(str(lane) for lane in lanes) if isinstance(lanes, list) and lanes else "?"
    vram = body.get("vram") if isinstance(body.get("vram"), dict) else {}
    cap = vram.get("cap_mb")
    reserved = vram.get("reserved_mb")
    extra = ""
    if cap is not None or reserved is not None:
        extra = f", vram {reserved}/{cap} MB"
    return f"health ok, resident={resident}, lanes={lanes_text}{extra}"


class GroundPointer:
    name = "ground"

    def __init__(
        self,
        url: str = DEFAULT_GROUND_URL,
        *,
        key: str | None = None,
        guard: Callable[[bytes], None] | None = None,
        min_confidence: float = 0.0,
        timeout_s: float = 3.0,
        timeout: float | None = None,
        package_version: str = "freefall",
        client: httpx.AsyncClient | None = None,
        cache_size: int = 16,
        cache_ttl_s: float = 2.0,
        cache_enabled: bool = True,
        cascade_enabled: bool | None = None,
        now: Callable[[], float] | None = None,
        window_identity: str | Callable[[], str] | None = None,
    ):
        self.url = check_ground_url(url)
        self.key = _resolved_key(key)
        self.guard = guard
        self.min_confidence = float(min_confidence)
        self.timeout_s = float(timeout if timeout is not None else timeout_s)
        self.package_version = package_version
        self._client = client
        self.cache_enabled = bool(cache_enabled)
        if cascade_enabled is None:
            raw_cascade = os.environ.get("FREEFALL_GROUND_CASCADE")
            self.cascade_enabled = (
                True
                if raw_cascade is None or not raw_cascade.strip()
                else raw_cascade.strip().lower() not in {"0", "false", "no", "off"}
            )
        else:
            self.cascade_enabled = bool(cascade_enabled)
        self.cache_size = max(1, int(cache_size))
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._now = now or time.monotonic
        self.window_identity = window_identity
        self._cache: OrderedDict[tuple, _GroundCacheEntry] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_saved_ms_total = 0.0
        self._direct_llama = False
        # Fetches a crop box of the current frame at native capture resolution.
        # The session sets it once its client supports capture.crop.
        self.native_crop_fn: NativeCropFn | None = None

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    @property
    def cache_saved_ms(self) -> float:
        return self.cache_saved_ms_total

    def set_window_identity(self, identity: str | Callable[[], str] | None) -> None:
        self.window_identity = identity

    def clear_cache(self) -> None:
        self._cache.clear()

    def cache_stats(self) -> dict[str, float | int]:
        total = self.cache_hits + self.cache_misses
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": round(self.cache_hits / total, 4) if total else 0.0,
            "saved_ms": round(self.cache_saved_ms_total, 2),
            "entries": len(self._cache),
        }

    def _window_key(self, frame) -> str:
        parts: list[str] = []
        identity = self.window_identity
        if callable(identity):
            try:
                identity = identity()
            except Exception:
                identity = ""
        if identity:
            parts.append(str(identity))
        meta = getattr(frame, "meta", None) or {}
        for key in ("window_identity", "window_title", "window_class", "target_app", "window"):
            value = meta.get(key)
            if value:
                parts.append(str(value))
        return "|".join(parts)

    @staticmethod
    def _frame_hash(frame) -> tuple[int, int]:
        cached = getattr(frame, "_ground_frame_hash", None)
        if cached is not None:
            return cached
        jpeg = getattr(frame, "jpeg", b"") or b""
        digest = (zlib.crc32(jpeg), len(jpeg))
        try:
            frame._ground_frame_hash = digest
        except Exception:
            pass
        return digest

    def _cache_key(self, text: str, frame) -> tuple:
        return (
            text,
            self._window_key(frame),
            self._frame_hash(frame),
            int(getattr(frame, "width", 0)),
            int(getattr(frame, "height", 0)),
            round(self.min_confidence, 4),
        )

    def _cache_get(self, text: str, frame) -> tuple[tuple, _GroundCacheEntry] | None:
        if not self.cache_enabled:
            return None
        key = self._cache_key(text, frame)
        entry = self._cache.get(key)
        if entry is None:
            return None
        now = self._now()
        if now - entry.stored_at > self.cache_ttl_s:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return key, entry

    def _cache_put(self, key: tuple, entry: _GroundCacheEntry) -> None:
        if not self.cache_enabled:
            return
        # A new frame/target identity invalidates older entries for the same request.
        for old_key in [k for k in self._cache if k[:2] == key[:2]]:
            self._cache.pop(old_key, None)
        self._cache[key] = entry
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    def _connection(self) -> httpx.AsyncClient:
        """The one client per pointer, so /v1/ground keeps its TCP connection."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                **_client_kwargs(self.url, self.key, self.timeout_s)
            )
        return self._client

    async def _post_json(self, payload: dict) -> httpx.Response:
        return await self._connection().post(
            f"{self.url}/v1/ground",
            json=payload,
            **_request_kwargs(self.key, self.timeout_s),
        )

    async def _post_llama_chat(
        self, payload: dict, *, width: int, height: int
    ) -> tuple[dict | None, PointResult | None]:
        t0 = time.perf_counter()
        instruction = str(payload.get("instruction") or "")
        b64 = str(payload.get("image_jpeg_b64") or "")
        chat_payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": _build_direct_ground_prompt(instruction)},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "logprobs": True,
            "top_logprobs": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp = await self._connection().post(
                f"{self.url}/v1/chat/completions",
                json=chat_payload,
                **_request_kwargs(self.key, max(self.timeout_s, 10.0)),
            )
        except httpx.TimeoutException:
            return None, _failure_result("timeout", "timeout")
        except httpx.HTTPError as exc:
            return None, _failure_result("error", f"error: {type(exc).__name__}")
        except Exception as exc:
            return None, _failure_result("error", f"error: {type(exc).__name__}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 404:
            # Not a llama-server (any more), so /v1/ground has to be probed again.
            self._direct_llama = False
        if resp.status_code == 503:
            return None, _failure_result("error", "busy")
        if resp.status_code != 200:
            return None, _failure_result("error", f"http_{resp.status_code}")
        try:
            data = resp.json()
        except ValueError:
            return None, _failure_result("error", "parse_error")
        choices = data.get("choices") if isinstance(data, dict) else None
        content = ""
        choice = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            msg = choice.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                content = msg["content"]
        parsed = parse_direct_llama_ground_reply(
            content, width=width, height=height, elapsed_ms=elapsed_ms
        )
        if parsed is None:
            return None, _failure_result("error", "parse_error")
        if parsed.get("found") is not True:
            return parsed, None
        logprob_confidence = (
            confidence_from_chat_logprobs(choice) if choice is not None else None
        )
        confidence = (
            logprob_confidence
            if logprob_confidence is not None
            else float(parsed.get("confidence", 0.90))
        )
        parsed["confidence"] = confidence
        parsed["pace_decision"] = classify_direct_pace_decision(
            confidence,
            instruction,
            has_logprobs=logprob_confidence is not None,
            width=width,
            height=height,
        )
        return parsed, None

    async def _post_ground(
        self, payload: dict, trace, *, width: int = 0, height: int = 0
    ) -> tuple[dict | None, PointResult | None]:
        def _resolve_dims() -> tuple[int, int]:
            if width > 0 and height > 0:
                return width, height
            try:
                raw = base64.b64decode(str(payload.get("image_jpeg_b64") or ""))
                with Image.open(BytesIO(raw)) as im:
                    return im.size
            except Exception:
                return 0, 0

        http_mark = trace.mark() if trace is not None else None
        if self._direct_llama:
            try:
                w, h = _resolve_dims()
                body, failure = await self._post_llama_chat(payload, width=w, height=h)
            finally:
                if trace is not None:
                    trace.add_since("ground_ms", http_mark)
            if body is not None or self._direct_llama:
                return body, failure
            # The chat endpoint is gone: retry this request once on /v1/ground.
            http_mark = trace.mark() if trace is not None else None

        try:
            try:
                resp = await self._post_json(payload)
            finally:
                if trace is not None:
                    trace.add_since("ground_ms", http_mark)
        except httpx.TimeoutException:
            return None, _failure_result("timeout", "timeout")
        except httpx.HTTPError as exc:
            return None, _failure_result("error", f"error: {type(exc).__name__}")
        except Exception as exc:
            return None, _failure_result("error", f"error: {type(exc).__name__}")

        if resp.status_code == 404:
            self._direct_llama = True
            w, h = _resolve_dims()
            return await self._post_llama_chat(payload, width=w, height=h)
        if resp.status_code == 503:
            return None, _failure_result("error", "busy")
        if resp.status_code != 200:
            return None, _failure_result("error", f"http_{resp.status_code}")
        try:
            body = resp.json()
        except ValueError:
            return None, _failure_result("error", "parse_error")
        if not isinstance(body, dict):
            return None, _failure_result("error", "parse_error")
        return body, None

    async def _fetch_native_crop(
        self, crop_fn: NativeCropFn | None, crop_box: CropBox
    ) -> tuple[bytes, tuple[int, int]] | None:
        """Return the native-resolution crop and its pixel size, if available.

        The guard box is defined in full-frame pixels, so it cannot judge a
        crop. A guarded pointer therefore keeps to crops of the guarded frame.
        """
        if crop_fn is None or self.guard is not None:
            return None
        try:
            jpeg = await asyncio.wait_for(crop_fn(crop_box), NATIVE_CROP_TIMEOUT_S)
            return (jpeg, _jpeg_size(jpeg)) if jpeg else None
        except Exception as exc:
            logger.debug("native crop unavailable: %s", type(exc).__name__)
            return None

    def _crop_frame_local(
        self, frame_jpeg: bytes, crop_box: CropBox, decoded_frame: list[Image.Image | None] | None
    ) -> bytes:
        """Crop ``crop_box`` from ``frame_jpeg``, decoding the full JPEG at most once per call."""
        if decoded_frame is None:
            return crop_image_bytes(frame_jpeg, crop_box)
        rgb = decoded_frame[0]
        if rgb is None:
            with Image.open(BytesIO(frame_jpeg)) as img:
                rgb = img.convert("RGB")
                rgb.load()
            decoded_frame[0] = rgb
        bx, by, bw, bh = crop_box
        left = max(0, min(rgb.width, int(bx)))
        top = max(0, min(rgb.height, int(by)))
        right = max(left, min(rgb.width, int(bx) + int(bw)))
        bottom = max(top, min(rgb.height, int(by) + int(bh)))
        if right <= left or bottom <= top:
            return crop_image_bytes(frame_jpeg, crop_box)
        cropped = rgb.crop((left, top, right, bottom))
        try:
            buf = BytesIO()
            cropped.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
        finally:
            cropped.close()

    async def _ground_crop(
        self,
        text: str,
        frame,
        crop_box: CropBox,
        native_crop_fn: NativeCropFn | None,
        trace,
        *,
        decoded_frame: list[Image.Image | None] | None = None,
    ) -> tuple[_CropAnswer | None, PointResult | None]:
        """Ground ``text`` on one region of the frame, natively captured if possible."""
        native_crop = await self._fetch_native_crop(
            native_crop_fn or self.native_crop_fn, crop_box
        )
        if native_crop is not None:
            crop_jpeg, (crop_w, crop_h) = native_crop
        else:
            crop_jpeg = self._crop_frame_local(frame.jpeg, crop_box, decoded_frame)
            crop_w, crop_h = crop_box[2:]
        payload = {
            "instruction": text,
            "image_jpeg_b64": base64.b64encode(crop_jpeg).decode("ascii"),
            "min_confidence": self.min_confidence,
        }
        body, failure = await self._post_ground(payload, trace, width=crop_w, height=crop_h)
        if failure is not None:
            return None, failure
        assert body is not None
        crop_x = _coord(body, "x", crop_w)
        crop_y = _coord(body, "y", crop_h)
        point = None
        if crop_x is not None and crop_y is not None:
            # The answer is in pixels of the crop image. A native crop has more
            # of them than its box has frame pixels, so scale back first.
            full_x, full_y = crop_to_full(
                crop_x * crop_box[2] / crop_w, crop_y * crop_box[3] / crop_h, crop_box
            )
            point = min(full_x, frame.width - 1), min(full_y, frame.height - 1)
        return _CropAnswer(body, _confidence(body), point, native_crop is not None), None

    async def _ground_strip(
        self,
        text: str,
        frame,
        crop_box: CropBox,
        native_crop_fn: NativeCropFn | None,
        stages: dict[str, float | tuple[int, int]],
        trace,
        *,
        decoded_frame: list[Image.Image | None] | None = None,
    ) -> _CropAnswer | None:
        """Ground on the named band and return the answer only when it is safe to click.

        On None the full frame decides, whatever went wrong here: a toolbar may just
        as well be docked at the side or float, and a native strip of a 4K screen can
        be too much for a server that still handles the smaller full frame.
        """
        started = time.perf_counter()
        answer, failure = await self._ground_crop(
            text, frame, crop_box, native_crop_fn, trace, decoded_frame=decoded_frame
        )
        stages["strip_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        if failure is not None or answer is None:
            return None
        if answer.body.get("found") is not True or answer.point is None:
            return None
        stages["strip_point"] = answer.point
        required = max(self.min_confidence, STRIP_ACCEPT_MIN_CONF)
        if answer.confidence is None or answer.confidence < required:
            return None
        return answer

    async def health(self) -> dict:
        """Return the parsed /v1/health JSON (falling back to llama-server /health)."""
        resp = await self._connection().get(
            f"{self.url}/v1/health",
            **_request_kwargs(self.key, self.timeout_s),
        )
        if resp.status_code == 404:
            llama_resp = await self._connection().get(
                f"{self.url}/health",
                **_request_kwargs(self.key, self.timeout_s),
            )
            if llama_resp.status_code == 200:
                self._direct_llama = True
                return {"status": "ok", "resident": "llama-server", "lanes": ["ground"]}
        if resp.status_code != 200:
            raise PointerError(f"ground health returned HTTP {resp.status_code}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise PointerError("ground health returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise PointerError("ground health returned invalid JSON")
        return body

    async def warm(self) -> str:
        """Reachability probe that primes the pooled /v1/ground connection."""
        body = await self.health()
        return f"health ok, resident={body.get('resident') or 'none'}"

    async def point(
        self,
        instruction: str,
        *,
        frames,
        dispatch: Callable[[str], Awaitable[bool]],
        should_stop: Callable[[], bool] = lambda: False,
        stop_after_press: bool = False,
        native_crop_fn: NativeCropFn | None = None,
    ) -> PointResult:
        """Ground ``instruction`` on the newest frame and dispatch one click.

        ``native_crop_fn`` overrides :attr:`native_crop_fn` for this call. It
        gets the strip or Stage-2 crop box in frame pixels and returns that region
        as a native-resolution JPEG, or ``None`` to cut it out of the frame itself.
        """
        text = str(instruction).strip()
        if not text:
            return _failure_result("error", "empty instruction")
        frame = frames.newest()
        if frame is None:
            return _failure_result("error", "no frame")
        if self.guard is not None:
            try:
                self.guard(frame.jpeg)
            except Exception as exc:
                return _failure_result("error", f"frame guard: {exc}")

        trace = current_trace()
        prep_mark = trace.mark() if trace is not None else None
        if trace is not None:
            trace.note(lane="ground")
        t0 = time.perf_counter()
        cache_key = self._cache_key(text, frame) if self.cache_enabled else None
        cached = self._cache_get(text, frame) if cache_key is not None else None
        if cached is not None:
            cache_key, entry = cached
            self.cache_hits += 1
            saved_ms = max(0.0, float(entry.saved_ms))
            self.cache_saved_ms_total += saved_ms
            if trace is not None:
                trace.add_since("prep_ms", prep_mark)
                trace.note(cache_hit=True, cache_saved_latency=round(saved_ms, 2))
                trace.add_ms("ground_ms", 0.0)
            line = click_line(text, entry.x, entry.y)
            try:
                ok = await dispatch(line)
            except Exception as exc:
                return _failure_result("error", f"dispatch: {type(exc).__name__}")
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if not ok:
                res = GroundPointResult(
                    "stopped", "command not run", steps=1, step_ms=[elapsed_ms],
                    inference_ms=[0.0], lines=[line], lane="ground",
                    x=entry.x, y=entry.y,
                )
                res.cache_hit = True
                res.cache_saved_ms = round(saved_ms, 2)
                return res
            res = GroundPointResult(
                "done",
                steps=1,
                step_ms=[elapsed_ms],
                inference_ms=[0.0],
                lines=[line],
                first_press_ms=elapsed_ms,
                lane="ground",
                x=entry.x,
                y=entry.y,
            )
            res.cache_hit = True
            res.cache_saved_ms = round(saved_ms, 2)
            return res

        if self.cache_enabled:
            self.cache_misses += 1
            if trace is not None:
                trace.note(cache_hit=False)
        if trace is not None:
            trace.add_since("prep_ms", prep_mark)
        stages: dict[str, float | tuple[int, int]] = {}
        result = await self._ground_and_click(
            text,
            frame,
            None,
            dispatch=dispatch,
            native_crop_fn=native_crop_fn,
            cache_key=cache_key,
            t0=t0,
            stages=stages,
        )
        for name, value in stages.items():
            setattr(result, name, value)
        if trace is not None:
            # Nested, because the trace adds every top-level "*_ms" key up to
            # total_ms and ground_ms already counts these requests.
            trace.note(ground_stages=stages)
        return result

    async def _ground_and_click(
        self,
        text: str,
        frame,
        payload: dict | None,
        *,
        dispatch: Callable[[str], Awaitable[bool]],
        native_crop_fn: NativeCropFn | None,
        cache_key: tuple | None,
        t0: float,
        stages: dict[str, float | tuple[int, int]],
    ) -> PointResult:
        """Try the named strip, else run Stage 1 and zoom in when needed; click the point.

        Fills ``stages`` with the stage fields of :class:`GroundPointResult` as
        they become known, so that every refusal keeps them as well.
        """
        trace = current_trace()
        cascade_probes = 0
        decoded_frame: list[Image.Image | None] = [None]
        try:
            # The guard box is defined in full-frame pixels, so a guarded pointer keeps
            # to the full frame first.
            strip = (
                _strip_crop(frame.width, frame.height, text)
                if self.cascade_enabled and self.guard is None
                else None
            )
            if strip is not None:
                strip_stage, strip_box = strip
                answer = await self._ground_strip(
                    text,
                    frame,
                    strip_box,
                    native_crop_fn,
                    stages,
                    trace,
                    decoded_frame=decoded_frame,
                )
                cascade_probes += 1
                if answer is not None:
                    raw_timings = _body_timings(answer.body)
                    _note_ground_timings(trace, raw_timings)
                    return await self._click_point(
                        text,
                        answer.point,
                        answer.confidence,
                        raw_timings,
                        cascade_stage=strip_stage,
                        cascade_probes=cascade_probes,
                        dispatch=dispatch,
                        cache_key=cache_key,
                        t0=t0,
                    )

            if payload is None:
                payload = {
                    "instruction": text,
                    "image_jpeg_b64": base64.b64encode(frame.jpeg).decode("ascii"),
                    "min_confidence": self.min_confidence,
                }
            stage1_started = time.perf_counter()
            body, failure = await self._post_ground(
                payload, trace, width=frame.width, height=frame.height
            )
            stages["stage1_ms"] = round((time.perf_counter() - stage1_started) * 1000.0, 1)
            if failure is not None:
                return failure
            assert body is not None
            cascade_probes += 1
            raw_timings = _body_timings(body)
            _note_ground_timings(trace, raw_timings)
            found = body.get("found")
            if not isinstance(found, bool):
                return _failure_result("error", "parse_error")
            if not found:
                reason = str(body.get("reason") or "not_found").strip().lower()
                if reason in (
                    "low_confidence",
                    "server_crashed",
                    "unavailable",
                    "timeout",
                    "parse",
                    "busy",
                    "pace_refused",
                ):
                    return _failure_result("error", reason)
                return _failure_result("error", "not_found")

            confidence = _confidence(body)
            if confidence is None:
                return _failure_result("error", "parse_error")
            x = _coord(body, "x", frame.width)
            y = _coord(body, "y", frame.height)
            if x is None or y is None:
                return _failure_result("error", "parse_error")
            stages["stage1_point"] = (x, y)
            if confidence < self.min_confidence:
                return _failure_result("error", "low_confidence")
            # Too weak to click on its own; only a confident Stage 2 can still save it.
            weak_stage1 = self._direct_llama and confidence < DEFAULT_DIRECT_REFUSE_BELOW
            if body.get("pace_decision") == "refuse" or (weak_stage1 and not self.cascade_enabled):
                return _failure_result("error", "pace_refused")

            cascade_stage: str | None = None
            pace_code = raw_timings.get("pace_decision_code")
            is_zoom = body.get("pace_decision") == "zoom" or (
                isinstance(pace_code, (int, float))
                and not isinstance(pace_code, bool)
                and float(pace_code) == 1.0
            )
            if self.cascade_enabled and is_zoom:
                stage2_started = time.perf_counter()
                crop_box = _zoom_crop_box(frame.width, frame.height, x, y, text)
                detail, detail_failure = await self._ground_crop(
                    text,
                    frame,
                    crop_box,
                    native_crop_fn,
                    trace,
                    decoded_frame=decoded_frame,
                )
                stages["stage2_ms"] = round((time.perf_counter() - stage2_started) * 1000.0, 1)
                if detail_failure is not None:
                    return detail_failure
                assert detail is not None
                cascade_probes += 1
                zoom_stage = "stage1_native_zoom" if detail.native else "stage1_zoom"
                detail_found = detail.body.get("found")
                detail_conf = detail.confidence
                fallback_min_conf = (
                    DIRECT_LLAMA_STAGE1_FALLBACK_MIN_CONF
                    if self._direct_llama
                    else STAGE1_FALLBACK_MIN_CONF
                )
                # A small target is only a few pixels wide on the full frame, so even a
                # confident Stage 1 is no reason to click where Stage 2 disagrees.
                small_target = _is_small_visual_target(text)
                agree_px = SMALL_TARGET_AGREE_PX if small_target else DEFAULT_AGREE_PX
                stage1_can_win = not small_target and confidence >= fallback_min_conf
                if detail_found is False:
                    if not small_target and confidence >= STAGE1_NOT_FOUND_OVERRIDE_CONF:
                        cascade_stage = f"{zoom_stage}_fallback_stage1"
                    else:
                        return _failure_result("error", "not_found")
                elif (
                    not isinstance(detail_found, bool)
                    or detail_conf is None
                    or detail.point is None
                ):
                    if stage1_can_win:
                        cascade_stage = f"{zoom_stage}_fallback_stage1"
                    else:
                        return _failure_result("error", "cascade_disagreement")
                else:
                    rx, ry = detail.point
                    shift_px = math.hypot(rx - x, ry - y)
                    stages["stage2_point"] = (rx, ry)
                    stages["shift_px"] = round(shift_px, 1)
                    if weak_stage1 and detail_conf < ZOOM_REFINE_MIN_CONF:
                        return _failure_result("error", "low_confidence")
                    if shift_px <= agree_px:
                        x, y = rx, ry
                        confidence = max(confidence, detail_conf)
                        cascade_stage = zoom_stage
                    elif (
                        shift_px <= MAX_ZOOM_REFINEMENT_PX
                        and detail_conf >= max(self.min_confidence, ZOOM_REFINE_MIN_CONF)
                    ):
                        x, y = rx, ry
                        confidence = detail_conf
                        cascade_stage = f"{zoom_stage}_refined"
                    elif stage1_can_win:
                        cascade_stage = f"{zoom_stage}_fallback_stage1"
                    else:
                        return _failure_result("error", "cascade_disagreement")

            return await self._click_point(
                text,
                (x, y),
                confidence,
                raw_timings,
                cascade_stage=cascade_stage,
                cascade_probes=cascade_probes,
                dispatch=dispatch,
                cache_key=cache_key,
                t0=t0,
            )
        finally:
            if decoded_frame[0] is not None:
                decoded_frame[0].close()

    async def _click_point(
        self,
        text: str,
        point: tuple[int, int],
        confidence: float,
        raw_timings: dict,
        *,
        cascade_stage: str | None,
        cascade_probes: int,
        dispatch: Callable[[str], Awaitable[bool]],
        cache_key: tuple | None,
        t0: float,
    ) -> PointResult:
        """Click the accepted frame point once and cache it.

        ``cascade_stage`` names the strip or zoom that confirmed it, None for a
        plain Stage-1 answer.
        """
        trace = current_trace()
        if trace is not None and cascade_stage is not None:
            trace.note(cascade_stage=cascade_stage, cascade_probes=cascade_probes)
        x, y = point
        line = click_line(text, x, y)
        try:
            ok = await dispatch(line)
        except Exception as exc:
            return _failure_result("error", f"dispatch: {type(exc).__name__}")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        timings = dict(raw_timings)
        if cascade_stage is not None:
            timings["cascade_stage"] = cascade_stage
            timings["cascade_probes"] = cascade_probes
        inference_ms = timings.get("total_ms")
        if isinstance(inference_ms, bool) or not isinstance(inference_ms, (int, float)):
            inference_ms = elapsed_ms
        if not ok:
            res = GroundPointResult(
                "stopped", "command not run", steps=1, step_ms=[elapsed_ms],
                inference_ms=[float(inference_ms)], lines=[line], lane="ground",
                x=x, y=y,
            )
            res.cache_hit = False
            return res
        res = GroundPointResult(
            "done",
            steps=1,
            step_ms=[elapsed_ms],
            inference_ms=[float(inference_ms)],
            lines=[line],
            first_press_ms=elapsed_ms,
            lane="ground",
            x=x,
            y=y,
        )
        res.cache_hit = False
        if cache_key is not None:
            saved_ms = float(inference_ms) if inference_ms is not None else elapsed_ms
            self._cache_put(
                cache_key,
                _GroundCacheEntry(
                    x=x,
                    y=y,
                    confidence=confidence,
                    timings=dict(timings),
                    inference_ms=float(inference_ms),
                    saved_ms=saved_ms,
                    stored_at=self._now(),
                ),
            )
        return res
