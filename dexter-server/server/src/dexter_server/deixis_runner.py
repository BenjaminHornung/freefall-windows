"""Supervised ``llama-server`` child process behind the Deixis-0.8B grounder.

Deixis-0.8B ships as GGUF for llama.cpp, so it does not run through
:mod:`dexter_model.grounder`. This module keeps the same
:class:`~dexter_server.ground_runner.GroundResult` contract and the same
``sleep``/``wake`` lifecycle as :class:`~dexter_server.ground_runner.GroundRunner`,
but the weights live in a loopback ``llama-server`` child process instead of the
server's own CUDA context:

* :meth:`DeixisRunner.wake` spawns the child on an ephemeral port and waits for
  ``GET /health``, so ``/v1/ground`` answers as soon as the lane is resident,
* :meth:`DeixisRunner.sleep` terminates it, so the whole llama.cpp CUDA context
  and every byte of its VRAM go away while dexter holds the slot,
* :meth:`DeixisRunner.run` posts one OpenAI-compatible chat completion with the
  screenshot *before* the instruction, which is the order Deixis was trained on.

Nothing here imports torch or allocates GPU memory: the parent process only
resizes JPEGs and speaks HTTP to the child.
"""

from __future__ import annotations

import atexit
import base64
import http.client
import io
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from PIL import Image

from dexter_model.grounder import (
    PEAK_ESTIMATES_MB,
    ImageGeometry,
    filter_result_by_confidence,
)
from dexter_server.config import (
    DEIXIS_ALIASES,
    DEIXIS_MODEL,
    GUI_OWL_ALIASES,
    GUI_OWL_MODEL,
)
from dexter_server.ground_runner import GroundRequest, GroundResult
from dexter_server.pace_entropy import (
    PACE_DECISION_CODES,
    assess_pace,
    pace_enabled,
)

log = logging.getLogger(__name__)

MODEL_LABEL = "deixis-0.8b-q4_k_m"
GUI_OWL_MODEL_LABEL = "gui-owl-1.5-2b-q4_k_m"
GGUF_QUANTIZE = "q4_k_m"
_SUPPORTED_GGUF_QUANTS = ("q8_0", "q6_k", "q5_k_m", "q4_k_m", "f16")


def _quant_from_gguf_path(path: Path) -> str:
    """Return the GGUF quantization suffix from ``path`` or ``GGUF_QUANTIZE``."""
    name = path.name.lower()
    for quant in _SUPPORTED_GGUF_QUANTS:
        if quant in name:
            return quant
    return GGUF_QUANTIZE


def _model_label_for_path(path: Path, quant: str) -> str:
    """Return a descriptive model label reflecting custom Holo v2 GRPO vs Deixis GGUF."""
    name = path.name.lower()
    if "grounder-v2-grpo" in name:
        return f"holo-3.1-0.8b-v2-grpo-{quant}"
    return f"deixis-0.8b-{quant}"
HOST = "127.0.0.1"
HEALTH_PATH = "/health"
CHAT_PATH = "/v1/chat/completions"
DEFAULT_MAX_EDGE = 1280
DEFAULT_JPEG_QUALITY = 85
DEFAULT_MAX_TOKENS = 32
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_STARTUP_TIMEOUT_S = 60.0
DEFAULT_STOP_TIMEOUT_S = 5.0
# Without 1024 the vision encoder downsamples the screenshot and accuracy drops
# from 9/9 to 4/9 on the click fixtures, so the flag is not optional.
DEFAULT_IMAGE_MIN_TOKENS = 1024
# llama-server takes 'on', 'off' or 'auto' here; the lane asks for 'on' so the
# attention kernel of a ~1024-token image prefill is not left to the probe.
FLASH_ATTN = "on"
# Both batch sizes are written out rather than inherited, so a llama.cpp default
# change cannot silently re-chunk the ~1024-token image prefill. 2048/512 are the
# values llama.cpp documents; raising -ub needs a GPU measurement first.
BATCH_SIZE = 2048
UBATCH_SIZE = 512
HEALTH_TIMEOUT_S = 2.0
POLL_S = 0.05
CUDA_DEVICE = "CUDA0"
CPU_DEVICE = "none"

LLAMA_SERVER_VARIABLE = "FREEFALL_LLAMA_SERVER_EXE"
MODEL_VARIABLE = "FREEFALL_DEIXIS_MODEL"
MMPROJ_VARIABLE = "FREEFALL_DEIXIS_MMPROJ"
GUI_OWL_MODEL_VARIABLE = "FREEFALL_GUI_OWL_MODEL"
GUI_OWL_MMPROJ_VARIABLE = "FREEFALL_GUI_OWL_MMPROJ"
DEVICE_VARIABLE = "FREEFALL_DEIXIS_DEVICE"
IMAGE_MIN_TOKENS_VARIABLE = "FREEFALL_DEIXIS_IMAGE_MIN_TOKENS"

WINDOWS_LLAMA_SERVER = Path(
    r"C:\IFI_SourceCode\Utils\llama-cpp-cuda\llama-server.exe"
)
WINDOWS_GROUNDER_V2_DIR = Path(r"C:\IFI_SourceCode\models\holo-3.1-0.8b-v2")
WINDOWS_GROUNDER_V2_MODEL = WINDOWS_GROUNDER_V2_DIR / "grounder-v2-grpo-resume-Q8_0.gguf"
WINDOWS_GROUNDER_V2_MMPROJ = WINDOWS_GROUNDER_V2_DIR / "mmproj-F16.gguf"
WINDOWS_DEIXIS_DIR = Path(r"C:\IFI_SourceCode\models\deixis-0.8b")
WINDOWS_DEIXIS_MODEL_Q8 = WINDOWS_DEIXIS_DIR / "Deixis-0.8B-Q8_0.gguf"
WINDOWS_DEIXIS_MODEL_Q6 = WINDOWS_DEIXIS_DIR / "Deixis-0.8B-Q6_K.gguf"
WINDOWS_DEIXIS_MODEL = WINDOWS_DEIXIS_DIR / "Deixis-0.8B-Q4_K_M.gguf"
WINDOWS_DEIXIS_MMPROJ_F16 = WINDOWS_DEIXIS_DIR / "mmproj-Deixis-0.8B-F16.gguf"
WINDOWS_DEIXIS_MMPROJ = WINDOWS_DEIXIS_DIR / "mmproj-Deixis-0.8B-Q8_0.gguf"
WINDOWS_GUI_OWL_DIR = Path(r"C:\IFI_SourceCode\Models\gui-owl-1.5-2b")
WINDOWS_GUI_OWL_MODEL = WINDOWS_GUI_OWL_DIR / "GUI-Owl-1.5-2B-Instruct.Q4_K_M.gguf"
WINDOWS_GUI_OWL_MMPROJ = WINDOWS_GUI_OWL_DIR / "GUI-Owl-1.5-2B-Instruct.mmproj-Q8_0.gguf"

GUI_OWL_PROMPT_TEMPLATE = (
    "You are a GUI grounding assistant. Locate the UI element described below on the screenshot.\n"
    'Return ONLY a JSON object: {"x": <int 0..1000>, "y": <int 0..1000>} in normalized 0..1000 coordinates '
    '(origin top-left), or {"not_found": true} if the element is not visible.\n'
    "Target: {target}"
)
_PAIR_RE = re.compile(r"[\[(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\])]")

# The official prompt, byte for byte. It is a Python-format-shaped string with
# JSON braces in it, so seed it with `replace`, never with `format`.
DEIXIS_PROMPT_TEMPLATE = (
    "Localize an element on the GUI image according to the provided target and "
    "output a click position.\n"
    " * You must output a valid JSON following the format: "
    "{'anyOf': [{'properties': {'x': {'type': 'integer'}, 'y': {'type': 'integer'}}, "
    "'required': ['x', 'y'], 'type': 'object'}, "
    "{'properties': {'not_found': {'const': True, 'type': 'boolean'}}, "
    "'required': ['not_found'], 'type': 'object'}]}\n"
    ' * If the target is not visible on the screen, output {"not_found": true} '
    "instead.\n"
    " Your target is:\n{target}"
)

_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}")


class DeixisUnavailableError(RuntimeError):
    """The lane cannot start: a missing binary, a missing GGUF or no answer."""


class DeixisServerError(RuntimeError):
    """llama-server did not answer, or answered with an error."""


class DeixisTimeoutError(DeixisServerError):
    """llama-server did not answer inside the HTTP timeout."""


class ChildProcess(Protocol):
    """The slice of :class:`subprocess.Popen` the supervisor drives."""

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


Launcher = Callable[[list[str]], ChildProcess]


# ---------------------------------------------------------------------------
# Paths and environment overrides
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeixisPaths:
    """The three files the lane cannot start without."""

    llama_exe: Path
    model: Path
    mmproj: Path

    @classmethod
    def resolve(cls, model_name: str = DEIXIS_MODEL) -> "DeixisPaths":
        normalized = str(model_name or DEIXIS_MODEL).strip().lower()
        if normalized in GUI_OWL_ALIASES:
            return cls(
                llama_exe=resolve_llama_server(),
                model=resolve_gguf(
                    GUI_OWL_MODEL_VARIABLE,
                    WINDOWS_GUI_OWL_MODEL,
                    "GUI-Owl-1.5-2B Q4_K_M GGUF",
                ),
                mmproj=resolve_gguf(
                    GUI_OWL_MMPROJ_VARIABLE,
                    WINDOWS_GUI_OWL_MMPROJ,
                    "GUI-Owl-1.5-2B projector GGUF",
                ),
            )
        return cls(
            llama_exe=resolve_llama_server(),
            model=resolve_gguf(
                MODEL_VARIABLE,
                WINDOWS_GROUNDER_V2_MODEL,
                "Deixis/Holo-v2-GRPO 0.8B GGUF",
                fallbacks=(WINDOWS_DEIXIS_MODEL_Q8, WINDOWS_DEIXIS_MODEL_Q6, WINDOWS_DEIXIS_MODEL),
            ),
            mmproj=resolve_gguf(
                MMPROJ_VARIABLE,
                WINDOWS_GROUNDER_V2_MMPROJ,
                "Deixis/Holo-v2-GRPO 0.8B projector GGUF",
                fallbacks=(WINDOWS_DEIXIS_MMPROJ_F16, WINDOWS_DEIXIS_MMPROJ),
            ),
        )


def _named_path(variable: str, default: Path | None) -> list[Path]:
    """The paths to try, in order: the override wins over the bundled default."""
    named = os.environ.get(variable)
    if named and named.strip():
        return [Path(named.strip()).expanduser()]
    return [] if default is None else [default]


def _first_file(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_llama_server() -> Path:
    """``FREEFALL_LLAMA_SERVER_EXE``, else the bundled CUDA build, else PATH."""
    override = os.environ.get(LLAMA_SERVER_VARIABLE)
    candidates = _named_path(
        LLAMA_SERVER_VARIABLE,
        WINDOWS_LLAMA_SERVER if sys.platform == "win32" else None,
    )
    found = _first_file(candidates)
    if found is not None:
        return found
    if not (override and override.strip()):
        named = shutil.which("llama-server")
        if named:
            return Path(named)
    looked = ", ".join(str(path) for path in candidates) or "llama-server on PATH"
    raise DeixisUnavailableError(
        f"the {DEIXIS_MODEL} ground lane needs a llama.cpp server binary; set "
        f"{LLAMA_SERVER_VARIABLE} to llama-server.exe (looked for {looked})"
    )


def resolve_gguf(
    variable: str,
    default: Path,
    what: str,
    *,
    fallbacks: tuple[Path, ...] = (),
) -> Path:
    """The GGUF the given variable points at, else the first existing bundled default."""
    named = os.environ.get(variable)
    if named and named.strip():
        candidates = [Path(named.strip()).expanduser()]
    else:
        candidates = [default, *fallbacks]
    found = _first_file(candidates)
    if found is not None:
        return found
    looked = ", ".join(str(path) for path in candidates)
    raise DeixisUnavailableError(
        f"the {DEIXIS_MODEL} ground lane needs the {what}; set {variable} to it "
        f"(looked for {looked})"
    )


def deixis_assets_available() -> tuple[bool, str]:
    """Read-only probe: whether llama-server and both Deixis GGUF files exist."""
    try:
        resolve_llama_server()
        resolve_gguf(
            MODEL_VARIABLE,
            WINDOWS_GROUNDER_V2_MODEL,
            "Deixis/Holo-v2-GRPO GGUF model",
            fallbacks=(WINDOWS_DEIXIS_MODEL_Q8, WINDOWS_DEIXIS_MODEL_Q6, WINDOWS_DEIXIS_MODEL),
        )
        resolve_gguf(
            MMPROJ_VARIABLE,
            WINDOWS_GROUNDER_V2_MMPROJ,
            "Deixis/Holo-v2-GRPO mmproj GGUF",
            fallbacks=(WINDOWS_DEIXIS_MMPROJ_F16, WINDOWS_DEIXIS_MMPROJ),
        )
    except DeixisUnavailableError as error:
        return False, str(error)
    return True, ""


def default_llama_device(device: str) -> str:
    """llama.cpp wants ``CUDA0``/``none``, not the torch device of the server."""
    named = os.environ.get(DEVICE_VARIABLE)
    if named and named.strip():
        return named.strip()
    text = str(device).strip().lower()
    if text == "auto":
        import torch  # noqa: PLC0415 - only to see whether CUDA is there

        return CUDA_DEVICE if torch.cuda.is_available() else CPU_DEVICE
    if not text.startswith("cuda"):
        return CPU_DEVICE
    index = text.partition(":")[2].strip()
    # The child must land on the card the slot's cap and floor read.
    return f"CUDA{int(index)}" if index.isdigit() else CUDA_DEVICE


def default_image_min_tokens() -> int:
    """1024 unless ``FREEFALL_DEIXIS_IMAGE_MIN_TOKENS`` says otherwise."""
    raw = os.environ.get(IMAGE_MIN_TOKENS_VARIABLE)
    if raw is None or not raw.strip():
        return DEFAULT_IMAGE_MIN_TOKENS
    try:
        return int(raw.strip())
    except ValueError as error:
        raise DeixisUnavailableError(
            f"{IMAGE_MIN_TOKENS_VARIABLE} must be an integer, got {raw!r}"
        ) from error


# ---------------------------------------------------------------------------
# The one request Deixis understands
# ---------------------------------------------------------------------------


def build_deixis_prompt(instruction: str) -> str:
    """The official prompt with the target filled in.

    ``replace`` rather than ``format``: the format spec has JSON braces in it,
    and the instruction may carry braces or umlauts of its own.
    """
    return DEIXIS_PROMPT_TEMPLATE.replace("{target}", instruction)


def build_deixis_payload(instruction: str, image_jpeg: bytes) -> dict[str, Any]:
    """The OpenAI-compatible body; the screenshot part must come first."""
    encoded = base64.b64encode(image_jpeg).decode("ascii")
    return {
        "model": DEIXIS_MODEL,
        "temperature": 0.0,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": 5,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                    {"type": "text", "text": build_deixis_prompt(instruction)},
                ],
            }
        ],
    }


def build_gui_owl_payload(instruction: str, image_jpeg: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(image_jpeg).decode("ascii")
    return {
        "model": GUI_OWL_MODEL,
        "temperature": 0.0,
        "max_tokens": 48,
        "logprobs": True,
        "top_logprobs": 5,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                    {
                        "type": "text",
                        "text": GUI_OWL_PROMPT_TEMPLATE.replace("{target}", instruction),
                    },
                ],
            }
        ],
    }


def parse_gui_owl_output(
    text: str,
    geometry: ImageGeometry,
    *,
    timings: dict[str, float] | None = None,
    tokens: int = 0,
) -> GroundResult:
    """Parse GUI-Owl-1.5-2B output (JSON {"x", "y"} or normalized [x, y] pair)."""
    base = parse_deixis_output(text, geometry, timings=timings, tokens=tokens)
    if base.found or base.reason == "not_found":
        return replace(base, model=GUI_OWL_MODEL_LABEL)
    match = _PAIR_RE.search(text or "")
    if match is not None:
        nx, ny = float(match.group(1)), float(match.group(2))
        if math.isfinite(nx) and math.isfinite(ny) and 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
            norm = (round(nx), round(ny))
            px, py = geometry.map_norm(norm)
            return GroundResult(
                found=True,
                x=px,
                y=py,
                norm=norm,
                confidence=1.0,
                model=GUI_OWL_MODEL_LABEL,
                timings=dict(timings or {}),
                tokens=int(tokens),
                reason=None,
            )
    return replace(base, model=GUI_OWL_MODEL_LABEL)


def prepare_image(
    image_jpeg: bytes, max_edge: int = DEFAULT_MAX_EDGE
) -> tuple[bytes, ImageGeometry, float]:
    """Caps the screenshot at ``max_edge`` and returns the JPEG to send."""
    started = time.perf_counter()
    if not image_jpeg:
        raise ValueError("image_jpeg is empty")
    with Image.open(io.BytesIO(image_jpeg)) as raw:
        source_format = raw.format
        # The header alone answers the passthrough question, so the frame the
        # capturer already capped is never decoded just to be handed on as is.
        original_size = raw.size
        geometry = ImageGeometry.resized(original_size, max_edge=max_edge)
        resized = geometry.content_size
        if resized == original_size and source_format == "JPEG":
            prep_ms = (time.perf_counter() - started) * 1000.0
            return image_jpeg, geometry, prep_ms
        image = raw.convert("RGB")
    if resized != original_size:
        image = image.resize(resized, Image.Resampling.LANCZOS)
    prep_ms = (time.perf_counter() - started) * 1000.0
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=DEFAULT_JPEG_QUALITY)
    return buffer.getvalue(), geometry, prep_ms


def parse_deixis_output(
    text: str,
    geometry: ImageGeometry,
    *,
    timings: dict[str, float] | None = None,
    tokens: int = 0,
    model_label: str = MODEL_LABEL,
) -> GroundResult:
    """Reads the one JSON object Deixis answers with and maps it to pixels.

    Deixis through llama-server answers discrete JSON without per-digit
    logprobs, so a clean coordinate parse is reported as ``confidence=1.0`` and
    every refusal as ``0.0``. That keeps ``min_confidence`` thresholds
    predictable: they pass anything a clean parse produced and refuse refusals.
    """
    fields: dict[str, Any] = {
        "model": model_label,
        "timings": dict(timings or {}),
        "tokens": int(tokens),
    }

    def refused(reason: str) -> GroundResult:
        return GroundResult(
            found=False,
            x=None,
            y=None,
            norm=None,
            confidence=0.0,
            reason=reason,
            **fields,
        )

    if not text or not text.strip():
        return refused("parse")
    for match in _JSON_OBJECT_RE.finditer(text):
        try:
            payload = json.loads(match.group(0))
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("not_found") is True:
            return refused("not_found")
        if "x" not in payload or "y" not in payload:
            continue
        try:
            nx = float(payload["x"])
            ny = float(payload["y"])
        except (TypeError, ValueError):
            return refused("parse")
        if not (math.isfinite(nx) and math.isfinite(ny)):
            return refused("parse")
        if not (0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0):
            return refused("parse")
        norm = (round(nx), round(ny))
        px, py = geometry.map_norm(norm)
        return GroundResult(
            found=True,
            x=px,
            y=py,
            norm=norm,
            confidence=1.0,
            reason=None,
            **fields,
        )
    return refused("parse")


def ground_timings(
    *,
    total_ms: float,
    wake_ms: float = 0.0,
    prep_ms: float = 0.0,
    prompt_ms: float = 0.0,
    predicted_ms: float = 0.0,
) -> dict[str, float]:
    """The grounder's stage names, filled from llama.cpp's counters."""
    return {
        "prep_ms": round(prep_ms, 3),
        "prefill_ms": round(prompt_ms, 3),
        "decode_ms": round(predicted_ms, 3),
        "total_ms": round(total_ms, 3),
        "wake_ms": round(wake_ms, 3),
    }


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def health_url(port: int) -> str:
    return f"http://{HOST}:{port}{HEALTH_PATH}"


def chat_url(port: int) -> str:
    return f"http://{HOST}:{port}{CHAT_PATH}"


def free_port() -> int:
    """An ephemeral loopback port the child binds right after we let go."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


_WINDOWS_JOB_HANDLE: int | None = None


def _attach_win32_kill_on_close_job(proc: subprocess.Popen[Any]) -> None:
    """Bind the child to a Windows Job Object with KILL_ON_JOB_CLOSE.

    Ensures the Windows kernel terminates llama-server.exe even if the parent
    dexter-server process is killed hard via TerminateProcess or crashes.
    """
    if sys.platform != "win32":
        return
    global _WINDOWS_JOB_HANDLE
    try:
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32
        if _WINDOWS_JOB_HANDLE is None:
            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _BASIC_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _EXTENDED_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BASIC_LIMIT),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32.CreateJobObjectW.restype = ctypes.c_void_p
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            kernel32.SetInformationJobObject.restype = ctypes.c_int
            kernel32.SetInformationJobObject.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info)
            )
            if not ok:
                kernel32.CloseHandle(ctypes.c_void_p(job))
                return
            _WINDOWS_JOB_HANDLE = int(job)

        handle = getattr(proc, "_handle", None)
        if handle is not None and _WINDOWS_JOB_HANDLE is not None:
            kernel32.AssignProcessToJobObject.restype = ctypes.c_int
            kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(_WINDOWS_JOB_HANDLE), ctypes.c_void_p(int(handle))
            )
    except Exception:
        log.debug("could not attach llama-server child to Windows Job Object", exc_info=True)


_PR_SET_PDEATHSIG = 1


def _make_linux_pdeathsig_fn(parent_pid: int) -> Callable[[], None] | None:
    """Return a preexec_fn setting PR_SET_PDEATHSIG(SIGKILL) on Linux."""
    if not sys.platform.startswith("linux"):
        return None

    def _set_pdeathsig() -> None:
        try:
            import ctypes  # noqa: PLC0415
            import signal  # noqa: PLC0415

            libc = ctypes.CDLL(None)
            libc.prctl(_PR_SET_PDEATHSIG, getattr(signal, "SIGKILL", 9), 0, 0, 0)
            # Close the fork-to-prctl race if the parent exited already.
            if os.getppid() != parent_pid:
                os._exit(1)
        except Exception:
            pass

    return _set_pdeathsig


def spawn(command: list[str]) -> ChildProcess:
    """Starts llama-server with no console window and no inherited stdio."""
    flags = 0
    popen_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        preexec = _make_linux_pdeathsig_fn(os.getpid())
        if preexec is not None:
            popen_kwargs["preexec_fn"] = preexec
    try:
        proc = subprocess.Popen(  # noqa: S603 - the command is built here
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            **popen_kwargs,
        )
    except OSError as error:
        raise DeixisUnavailableError(f"could not start {command[0]}: {error}") from error
    _attach_win32_kill_on_close_job(proc)
    return proc


# One keep-alive socket per (host, port): the child lives across clicks, so a
# fresh TCP connect for every health probe and every completion is pure
# overhead. The lock guards the table only; llama-server answers one click at a
# time anyway.
_CONNECTIONS: dict[tuple[str, int], http.client.HTTPConnection] = {}
_CONNECTION_LOCK = threading.Lock()


def _split_url(url: str) -> tuple[str, int, str]:
    """The (host, port, request path) of a loopback URL."""
    parts = urlsplit(url)
    host = parts.hostname or HOST
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = parts.path or "/"
    return host, port, f"{path}?{parts.query}" if parts.query else path


class _NoDelayHTTPConnection(http.client.HTTPConnection):
    """Loopback keep-alive socket with TCP_NODELAY to avoid 40 ms Linux Nagle/Delayed-ACK stalls."""

    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            with suppress(OSError):
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _take_connection(
    host: str, port: int, timeout_s: float
) -> tuple[http.client.HTTPConnection, bool]:
    """The cached socket for this child or a fresh one, and whether it is reused."""
    with _CONNECTION_LOCK:
        connection = _CONNECTIONS.pop((host, port), None)
    if connection is None:
        return _NoDelayHTTPConnection(host, port, timeout=timeout_s), False
    connection.timeout = timeout_s
    if connection.sock is not None:
        connection.sock.settimeout(timeout_s)
    return connection, True


def _keep_connection(
    host: str, port: int, connection: http.client.HTTPConnection
) -> None:
    with _CONNECTION_LOCK:
        previous = _CONNECTIONS.pop((host, port), None)
        _CONNECTIONS[(host, port)] = connection
    if previous is not None and previous is not connection:
        with suppress(OSError):
            previous.close()


def close_http_connection(host: str, port: int) -> None:
    """Drops the cached socket of one child, so a restarted child starts clean."""
    with _CONNECTION_LOCK:
        connection = _CONNECTIONS.pop((host, port), None)
    if connection is not None:
        with suppress(OSError):
            connection.close()


def close_http_connections() -> None:
    """Drops every cached socket; the next call reconnects."""
    with _CONNECTION_LOCK:
        cached = list(_CONNECTIONS.values())
        _CONNECTIONS.clear()
    for connection in cached:
        with suppress(OSError):
            connection.close()


atexit.register(close_http_connections)


def http_json(
    url: str, payload: dict[str, Any] | None = None, timeout_s: float = DEFAULT_TIMEOUT_S
) -> dict[str, Any]:
    """One JSON round trip to the loopback child, on a reused socket.

    The socket is kept per (host, port) and handed back after the body is read,
    so a click pays one connect for the whole lane rather than one per call. A
    socket the child already dropped costs exactly one reconnect; timeouts and
    every failure keep the exception mapping this function always had.
    """
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    host, port, path = _split_url(url)
    method = "POST" if body is not None else "GET"
    reconnected = False
    while True:
        connection, reused = _take_connection(host, port, timeout_s)
        try:
            connection.request(method, path, body=body, headers=headers)
            reply = connection.getresponse()
            raw = reply.read()
        except TimeoutError as error:
            # A socket whose read timed out cannot carry the next request.
            with suppress(OSError):
                connection.close()
            raise DeixisTimeoutError(
                f"{url} did not answer within {timeout_s:.1f}s"
            ) from error
        except (http.client.HTTPException, OSError) as error:
            with suppress(OSError):
                connection.close()
            if reused and not reconnected:
                reconnected = True
                continue
            raise DeixisServerError(f"{url} is not answering: {error}") from error
        if reply.status >= 400:
            with suppress(OSError):
                connection.close()
            raise DeixisServerError(f"{url} answered {reply.status}")
        if reply.will_close:
            with suppress(OSError):
                connection.close()
        else:
            _keep_connection(host, port, connection)
        break
    try:
        parsed = json.loads(raw.decode("utf-8") or "{}")
    except ValueError as error:
        raise DeixisServerError(f"{url} answered with a body that is not JSON") from error
    if not isinstance(parsed, dict):
        raise DeixisServerError(f"{url} answered with {type(parsed).__name__}")
    return parsed


def reply_text(reply: dict[str, Any]) -> str:
    """The assistant message of a chat completion, empty when malformed."""
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _counters(reply: dict[str, Any]) -> tuple[float, float, int]:
    """llama's ``timings`` block, plus the token count it reports."""
    raw = reply.get("timings")
    timings = raw if isinstance(raw, dict) else {}
    usage = reply.get("usage")
    tokens = 0
    if isinstance(usage, dict):
        tokens = int(_as_float(usage.get("completion_tokens")))
    if not tokens:
        tokens = int(_as_float(timings.get("predicted_n")))
    return (
        _as_float(timings.get("prompt_ms")),
        _as_float(timings.get("predicted_ms")),
        tokens,
    )


# ---------------------------------------------------------------------------
# The supervised runner
# ---------------------------------------------------------------------------


class DeixisRunner:
    """A llama-server child, supervised like any other lane runner.

    It answers the ``GroundRunner`` call (``run`` for one click) and the
    ``SlotRunner`` one (``sleep``/``wake`` for the exclusive slot), plus
    ``close`` for shutdown. The child owns the CUDA context, so a lane swap
    costs one process stop and one process start rather than a weight copy.
    """

    def __init__(
        self,
        *,
        paths: DeixisPaths,
        model_name: str = DEIXIS_MODEL,
        device: str = "cpu",
        llama_device: str | None = None,
        image_min_tokens: int = DEFAULT_IMAGE_MIN_TOKENS,
        max_edge: int = DEFAULT_MAX_EDGE,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
        launcher: Launcher | None = None,
    ) -> None:
        self.paths = paths
        normalized = str(model_name or DEIXIS_MODEL).strip().lower()
        self.model_name = GUI_OWL_MODEL if normalized in GUI_OWL_ALIASES else DEIXIS_MODEL
        self.quantize = (
            GGUF_QUANTIZE
            if self.model_name == GUI_OWL_MODEL
            else _quant_from_gguf_path(self.paths.model)
        )
        self.model_label = (
            GUI_OWL_MODEL_LABEL
            if self.model_name == GUI_OWL_MODEL
            else _model_label_for_path(self.paths.model, self.quantize)
        )
        self.device = str(device)
        self.llama_device = (
            default_llama_device(device) if llama_device is None else str(llama_device)
        )
        self.image_min_tokens = int(image_min_tokens)
        self.max_edge = int(max_edge)
        self.timeout_s = float(timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self.stop_timeout_s = float(stop_timeout_s)
        self._launcher = launcher if launcher is not None else spawn
        self._process: ChildProcess | None = None
        self._port: int | None = None
        self._asleep = True
        self._pending_wake_ms = 0.0
        self._lock = threading.RLock()
        atexit.register(self.close)

    @classmethod
    def load(
        cls,
        model: str = DEIXIS_MODEL,
        device: str = "cuda:0",
        quantize: str = "none",
        cuda_graphs: bool = True,
        *,
        paths: DeixisPaths | None = None,
        launcher: Launcher | None = None,
    ) -> "DeixisRunner":
        """Resolves the files and starts the child, ready for ``/v1/ground``."""
        normalized = str(model).strip().lower()
        if normalized not in (*DEIXIS_ALIASES, *GUI_OWL_ALIASES):
            raise ValueError(
                f"Unsupported grounding model {model!r}; the supervised "
                f"llama-server lane serves {', '.join((*DEIXIS_ALIASES, *GUI_OWL_ALIASES))} only"
            )
        canonical = GUI_OWL_MODEL if normalized in GUI_OWL_ALIASES else DEIXIS_MODEL
        resolved_paths = paths if paths is not None else DeixisPaths.resolve(canonical)
        quant = (
            GGUF_QUANTIZE
            if canonical == GUI_OWL_MODEL
            else _quant_from_gguf_path(resolved_paths.model)
        )
        log.info(
            "loading %s from llama-server (gguf=%s, cuda_graphs=%s)",
            model,
            quant,
            cuda_graphs,
        )
        asked = str(quantize or "none").strip().lower()
        if asked not in ("none", quant):
            log.warning(
                "%s always serves the %s GGUF, so --ground-quantize %s has no "
                "effect on this lane",
                canonical,
                quant,
                asked,
            )
        runner = cls(
            paths=resolved_paths,
            model_name=canonical,
            device=device,
            image_min_tokens=default_image_min_tokens(),
            launcher=launcher,
        )
        runner.wake()
        return runner

    @property
    def is_asleep(self) -> bool:
        return self._asleep

    @property
    def graphs_active(self) -> bool:
        """True while the child is up: llama.cpp captures its own CUDA graphs."""
        process = self._process
        return not self._asleep and process is not None and process.poll() is None

    @property
    def peak_estimate_mb(self) -> int:
        """Q4_K_M weights plus the Q8_0 projector, from the shared peak table.

        A property rather than the static method of the PyTorch runner: this
        lane has exactly one GGUF, so there is nothing to look up per request.
        """
        return PEAK_ESTIMATES_MB.get(
            (self.model_name, self.quantize),
            PEAK_ESTIMATES_MB[(self.model_name, GGUF_QUANTIZE)],
        )

    def command(self, port: int) -> list[str]:
        """The one launch line, so the lane is reproducible from a shell."""
        return [
            str(self.paths.llama_exe),
            "-m",
            str(self.paths.model),
            "--mmproj",
            str(self.paths.mmproj),
            "--host",
            HOST,
            "--port",
            str(port),
            "--device",
            self.llama_device,
            "-ngl",
            "99" if self.llama_device != CPU_DEVICE else "0",
            "--ctx-size",
            "4096",
            # One click prefills about 1024 image tokens plus the prompt tail, so
            # flash attention is the win there and both batch sizes are pinned
            # rather than left to whatever llama.cpp defaults to.
            "--flash-attn",
            FLASH_ATTN,
            "-b",
            str(BATCH_SIZE),
            "-ub",
            str(UBATCH_SIZE),
            "--reasoning-budget",
            "0",
            "--parallel",
            "1",
            "--no-webui",
            "--image-min-tokens",
            str(self.image_min_tokens),
        ]

    def wake(self) -> bool:
        """Starts the child on a free port; True when it had to be started."""
        with self._lock:
            if self._alive():
                return False
            self._stop_child()
            started = time.perf_counter()
            port = free_port()
            command = self.command(port)
            log.debug("starting llama-server: %s", command)
            process = self._launcher(command)
            self._process = process
            self._port = port
            log.info("starting llama-server on %s:%d", HOST, port)
            try:
                self._wait_healthy(process, port)
            except BaseException:
                self._stop_child()
                self._asleep = True
                raise
            self._asleep = False
            self._pending_wake_ms = elapsed_ms(started)
            log.info(
                "llama-server answered %s after %.0f ms",
                HEALTH_PATH,
                self._pending_wake_ms,
            )
            return True

    def sleep(self) -> bool:
        """Terminates the child, which hands all of its VRAM back."""
        with self._lock:
            running = self._stop_child()
            self._asleep = True
            return running

    def close(self) -> None:
        """Stops the child for good; shutdown and ``atexit`` both call it."""
        try:
            self.sleep()
        except Exception:  # noqa: BLE001 - a dying interpreter must not raise
            log.warning("could not stop llama-server on exit", exc_info=True)

    def run(self, request: GroundRequest) -> GroundResult:
        """Grounds one instruction, or says why it could not."""
        self._require_model(request.model)
        started = time.perf_counter()
        with self._lock:
            wake_ms = self._take_pending_wake_ms()
            if self._died():
                code = self._exit_code()
                self._stop_child()
                self._asleep = True
                log.warning("llama-server died with code %s", code)
                return self._failure(
                    "server_crashed", started, wake_ms, detail=code
                )
            if self._asleep or self._process is None:
                try:
                    self.wake()
                except (DeixisUnavailableError, DeixisServerError) as error:
                    log.warning("could not wake llama-server: %s", error)
                    return self._failure("unavailable", started, wake_ms)
                wake_ms += self._take_pending_wake_ms()
            port = self._port
            if port is None:  # pragma: no cover - wake sets both or neither
                return self._failure("unavailable", started, wake_ms)
            prepared, geometry, prep_ms = prepare_image(
                request.image_jpeg, self.max_edge
            )
            payload = (
                build_gui_owl_payload(request.instruction, prepared)
                if self.model_name == GUI_OWL_MODEL
                else build_deixis_payload(request.instruction, prepared)
            )
            try:
                reply = http_json(chat_url(port), payload, self.timeout_s)
            except DeixisTimeoutError as error:
                # A child that cannot answer inside the budget is wedged, not
                # slow: stop it, so the next request wakes a fresh one instead
                # of holding the slot for another full timeout.
                log.warning("llama-server timed out, stopping it: %s", error)
                self.sleep()
                return self._failure("timeout", started, wake_ms, prep_ms=prep_ms)
            except DeixisServerError as error:
                log.warning("llama-server failed the request: %s", error)
                if self._died():
                    code = self._exit_code()
                    self._stop_child()
                    self._asleep = True
                    return self._failure(
                        "server_crashed", started, wake_ms, detail=code, prep_ms=prep_ms
                    )
                return self._failure(
                    "unavailable", started, wake_ms, prep_ms=prep_ms
                )
        prompt_ms, predicted_ms, tokens = _counters(reply)
        timings = ground_timings(
            total_ms=elapsed_ms(started),
            wake_ms=wake_ms,
            prep_ms=prep_ms,
            prompt_ms=prompt_ms,
            predicted_ms=predicted_ms,
        )
        result = (
            parse_gui_owl_output(
                reply_text(reply), geometry, timings=timings, tokens=tokens
            )
            if self.model_name == GUI_OWL_MODEL
            else parse_deixis_output(
                reply_text(reply),
                geometry,
                timings=timings,
                tokens=tokens,
                model_label=self.model_label,
            )
        )
        if result.found:
            assessment = assess_pace(reply)
            if assessment is not None:
                pace_timings = dict(result.timings)
                pace_timings["pace_entropy"] = assessment.entropy
                pace_timings["pace_decision_code"] = PACE_DECISION_CODES[
                    assessment.decision
                ]
                if assessment.decision == "refuse" and pace_enabled():
                    return replace(
                        result,
                        found=False,
                        x=None,
                        y=None,
                        norm=None,
                        confidence=0.0,
                        reason="pace_refused",
                        timings=pace_timings,
                    )
                result = replace(
                    result,
                    confidence=assessment.confidence,
                    timings=pace_timings,
                )
        found, reason = filter_result_by_confidence(
            result.found,
            result.reason,
            result.confidence,
            float(request.min_confidence),
        )
        if found != result.found:
            return replace(
                result, found=found, reason=reason, x=None, y=None, norm=None
            )
        return result

    def _failure(
        self,
        reason: str,
        started: float,
        wake_ms: float,
        *,
        detail: object = None,
        prep_ms: float = 0.0,
    ) -> GroundResult:
        if detail is not None:
            log.info("ground lane failed: %s (%s)", reason, detail)
        return GroundResult(
            found=False,
            x=None,
            y=None,
            norm=None,
            confidence=0.0,
            model=self.model_label,
            timings=ground_timings(
                total_ms=elapsed_ms(started), wake_ms=wake_ms, prep_ms=prep_ms
            ),
            tokens=0,
            reason=reason,
        )

    def _require_model(self, model: str | None) -> None:
        allowed = GUI_OWL_ALIASES if self.model_name == GUI_OWL_MODEL else DEIXIS_ALIASES
        if model is None or str(model).strip().lower() in allowed:
            return
        raise ValueError(
            f"GroundRequest.model {model!r} does not match loaded model "
            f"{self.model_name!r}"
        )

    def _alive(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    def _died(self) -> bool:
        process = self._process
        return process is not None and process.poll() is not None

    def _exit_code(self) -> int | None:
        process = self._process
        return None if process is None else process.poll()

    def _take_pending_wake_ms(self) -> float:
        pending = self._pending_wake_ms
        self._pending_wake_ms = 0.0
        return pending

    def _stop_child(self) -> bool:
        """Ends the child and forgets it; True when one still had to be stopped."""
        process, self._process = self._process, None
        port, self._port = self._port, None
        self._pending_wake_ms = 0.0
        if port is not None:
            # The keep-alive socket belongs to that child, not to the port.
            close_http_connection(HOST, port)
        if process is None:
            return False
        code = process.poll()
        if code is not None:
            log.debug("llama-server had already exited with code %s", code)
            return True
        try:
            process.terminate()
            try:
                process.wait(timeout=self.stop_timeout_s)
            except subprocess.TimeoutExpired:
                log.warning(
                    "llama-server ignored terminate for %.1fs, killing it",
                    self.stop_timeout_s,
                )
                process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=self.stop_timeout_s)
        except OSError as error:
            log.warning("could not stop llama-server: %s", error)
        return True

    def _wait_healthy(self, process: ChildProcess, port: int) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last = "no answer yet"
        while True:
            code = process.poll()
            if code is not None:
                raise DeixisUnavailableError(
                    f"llama-server exited with code {code} before it was ready on "
                    f"{HOST}:{port}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise DeixisUnavailableError(
                    f"llama-server did not answer GET {HEALTH_PATH} within "
                    f"{self.startup_timeout_s:.0f}s on {HOST}:{port} ({last})"
                )
            try:
                http_json(health_url(port), timeout_s=min(HEALTH_TIMEOUT_S, remaining))
                return
            except DeixisServerError as error:
                last = str(error)
            time.sleep(POLL_S)
