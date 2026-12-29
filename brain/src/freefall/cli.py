"""freefall run | doctor | replay | bench"""
from __future__ import annotations

import argparse
import asyncio
import errno
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .config import Config, load_config, split_spec

DEFAULT_PING_MODELS = {
    "openai": "openai:gpt-6-luna",
    "anthropic": "anthropic:claude-haiku-5-5",
    "gemini": "gemini:gemini-3.1-flash-lite",
    "openrouter": "openrouter:google/gemini-3.1-flash-lite",
    "deepseek": "deepseek:deepseek-flash",
    "opencode-go": "opencode-go:deepseek-v4.1-flash",
}


# --------------------------------------------------------------------- helpers
def _apply_key_envs(cfg: Config, pairs: list[str] | None) -> None:
    for pair in pairs or []:
        vendor, sep, env = pair.partition("=")
        if not sep or not env:
            raise SystemExit(f"--key-env expects VENDOR=ENV_NAME, got {pair!r}")
        cfg.set_key_env(vendor.strip().lower(), env.strip())


def _config_from_args(args) -> Config:
    overrides = {
        "provider": getattr(args, "provider", None),
        "decider": getattr(args, "decider", None),
        "max_turns": getattr(args, "max_turns", None),
        "fps": getattr(args, "fps", None),
        "display": getattr(args, "display", None),
        "stt": getattr(args, "stt", None),
        "runs_dir": getattr(args, "runs_dir", None),
        "pointer": getattr(args, "pointer", None),
        "keep_awake": True if getattr(args, "keep_awake", False) else None,
    }
    cfg = load_config(getattr(args, "config", None), overrides)
    if getattr(args, "exclude_app", None):
        cfg.exclude_bundle_ids = list(cfg.exclude_bundle_ids) + list(args.exclude_app)
    _apply_key_envs(cfg, getattr(args, "key_env", None))
    return cfg


def _vendor_has_key(cfg: Config, spec: str) -> bool:
    vendor, rest = split_spec(spec)
    if vendor in {"local", "heuristic", "none", "fake"}:
        return True
    if vendor == "openrouter-decisions":
        return cfg.api_key("openrouter") is not None
    if vendor in {"openai", "openai-decisions", "decisions"}:
        if rest.startswith("openrouter:") or "/" in rest:
            return cfg.api_key("openrouter") is not None
        return cfg.api_key("openai") is not None
    if vendor in {"jev", "typesafe"}:
        return cfg.api_key("typesafe") is not None
    if vendor == "structured":
        return _vendor_has_key(cfg, rest)
    if vendor in {"ollama", "lmstudio", "vllm", "openai-compatible"}:
        return True
    key_vendor = {
        "claude": "anthropic", "google": "gemini", "gemini-live": "gemini", "gemini-computer-use": "gemini",
        "openai-realtime": "openai", "realtime": "openai", "opencode": "opencode-go",
    }.get(
        vendor, vendor
    )
    return cfg.api_key(key_vendor) is not None


# ---------------------------------------------------------------------- doctor
def _perm_checks_windows() -> list[tuple[str, str, str]]:
    """Windows has no TCC-style permission prompts; report what applies."""
    rows = []
    try:
        import ctypes

        elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        elevated = False
    rows.append(("Screen capture", "ok", "capture (no permission prompt on Windows)"))
    rows.append(
        (
            "Input injection",
            "ok" if elevated else "limited",
            "--live" + ("" if elevated else " (elevated targets need running as administrator)"),
        )
    )
    try:
        import sounddevice  # noqa: F401

        rows.append(("Microphone", "ok", "--voice (optional extra installed)"))
    except Exception:
        rows.append(("Microphone", "not checked", "--voice needs pip install 'freefall[voice]'"))
    return rows


def _perm_checks_macos() -> list[tuple[str, str, str]]:
    rows = []
    try:
        import Quartz as Q

        rows.append(("Screen Recording", "ok" if Q.CGPreflightScreenCaptureAccess() else "MISSING", "capture"))
        rows.append(("Input Monitoring", "ok" if Q.CGPreflightListenEventAccess() else "MISSING", "user-input interrupt, Esc x2"))
        rows.append(("Post events", "ok" if Q.CGPreflightPostEventAccess() else "MISSING", "--live injection"))
    except Exception as exc:
        rows.append(("Quartz", f"ERROR {exc}", ""))
    from .act.ax import is_trusted

    rows.append(("Accessibility", "ok" if is_trusted() else "MISSING", "AX inspect, --live injection"))
    try:
        import AVFoundation as AV

        status = AV.AVCaptureDevice.authorizationStatusForMediaType_(AV.AVMediaTypeAudio)
        names = {0: "not asked yet", 1: "restricted", 2: "DENIED", 3: "ok"}
        rows.append(("Microphone", names.get(int(status), str(status)), "--voice"))
    except Exception as exc:
        rows.append(("Microphone", f"unknown ({type(exc).__name__})", "--voice"))
    return rows


def _perm_checks() -> list[tuple[str, str, str]]:
    if sys.platform == "win32":
        return _perm_checks_windows()
    return _perm_checks_macos()


def _dexter_pointer_active(cfg: Config) -> bool:
    return cfg.pointer.strip().lower().partition(":")[0] in {"dexter", "ground", "auto"}


def _windows_build_number() -> int | None:
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return None


def _windows_ocr_row() -> tuple[str, str, str]:
    build = _windows_build_number()
    if build is None or build >= 10240:
        return ("Windows OCR", "ok", "Windows.Media.Ocr via native client")
    return ("Windows OCR", "unavailable", f"needs Windows 10/11 (build {build})")


def _cdp_browser_probe(
    url: str = "http://127.0.0.1:9222/json/version", timeout: float = 0.3
) -> dict | None:
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            data = json.loads(response.read(65536).decode("utf-8", "replace"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _cdp_browser_candidates() -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    if sys.platform == "win32":
        roots = [
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        ]
        relative = (
            ("Chrome", Path("Google", "Chrome", "Application", "chrome.exe")),
            ("Edge", Path("Microsoft", "Edge", "Application", "msedge.exe")),
        )
        for root in roots:
            if not root:
                continue
            for name, tail in relative:
                path = Path(root) / tail
                if path.is_file():
                    candidates.append((name, str(path)))
    for command in ("lightpanda", "lightpanda.exe", "chrome", "chrome.exe", "msedge", "msedge.exe"):
        found = shutil.which(command)
        if not found:
            continue
        label = "Lightpanda" if command.startswith("lightpanda") else ("Chrome" if "chrome" in command else "Edge")
        candidates.append((label, found))
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, path in candidates:
        key = path.lower()
        if key not in seen:
            seen.add(key)
            unique.append((label, path))
    return unique


def _cdp_browser_row(timeout: float = 0.3) -> tuple[str, str, str]:
    info = _cdp_browser_probe(timeout=timeout)
    found = _cdp_browser_candidates()
    if info:
        browser = str(info.get("Browser") or info.get("browser") or "CDP endpoint")
        detail = f"live CDP at 127.0.0.1:9222 ({browser})"
        if found:
            detail += f"; {found[0][0]} binary found"
        return ("CDP Browser", "ok", detail)
    if found:
        label, path = found[0]
        return ("CDP Browser", "ok", f"{label} binary found ({path}); no live CDP on 127.0.0.1:9222")
    return ("CDP Browser", "missing", "no Chrome/Edge/Lightpanda binary or live CDP at 127.0.0.1:9222")


def _count_metric(value) -> int | str:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple, set, dict)):
        return len(value)
    if isinstance(value, (int, float)):
        return int(value)
    return "?"


def _workspace_metric(status: dict, count_keys: tuple[str, ...], list_keys: tuple[str, ...]) -> int | str:
    for key in (*count_keys, *list_keys):
        if key in status and status[key] is not None:
            return _count_metric(status[key])
    return "?"


def _first_present(status: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in status and status[key] is not None:
            return status[key]
    return None


def _boolish_available(value) -> str:
    if isinstance(value, dict):
        for key in ("available", "ready", "supported", "enabled", "ok"):
            if key in value and value[key] is not None:
                return _boolish_available(value[key])
        return "unknown"
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "available" if value else "unavailable"
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "1", "ok", "ready", "available", "supported", "enabled"}:
            return "available"
        if low in {"false", "no", "0", "unavailable", "unsupported", "disabled", ""}:
            return "unavailable"
        return value
    return "available" if value else "unavailable"


def _rdp_child_status(value) -> str:
    if isinstance(value, dict):
        for key in ("ready", "active", "enabled", "child_sessions_enabled", "rdp_enabled", "available"):
            if key in value and value[key] is not None:
                if key == "ready":
                    return "ready" if value[key] else "not ready"
                return "yes" if value[key] else "no"
        return "unknown"
    if value is None:
        return "unknown"
    if isinstance(value, (bool, int, float)):
        return "yes" if value else "no"
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "1", "active", "ready", "enabled"}:
            return "yes"
        if low in {"false", "no", "0", "inactive", "disabled", "", "none"}:
            return "no"
        return value
    return str(value)


def _workspace_row() -> tuple[str, str, str]:
    try:
        from .workspace import workspace_status
    except ImportError:
        status = None
    else:
        try:
            status = workspace_status()
            if inspect.isawaitable(status):
                status = asyncio.run(status)
        except Exception as exc:
            return ("Workspace (VDD/PiP)", "error", f"workspace_status failed: {type(exc).__name__}: {exc}")
    if status is not None and not isinstance(status, dict):
        status = {"ok": True, "result": status}
    if status is not None:
        display_count = _workspace_metric(status, ("display_count", "displayCount"), ("displays", "monitors"))
        vdd_count = _workspace_metric(
            status,
            ("vdd_count", "vddCount"),
            ("virtual_displays", "vdd_displays", "vdds"),
        )
        if vdd_count == "?" and isinstance(status.get("vdd"), (bool, int, float, list, tuple, dict)):
            vdd_count = _count_metric(status["vdd"])
        dwm_value = _first_present(
            status,
            ("dwm_pip_supported", "dwm_pip_available", "dwm_pip", "pip_available", "pip_supported"),
        )
        if dwm_value is None and isinstance(status.get("pip"), (bool, dict)):
            dwm_value = status["pip"]
        dwm_pip = _boolish_available(dwm_value)
        rdp_value = _first_present(status, ("rdp_child_session", "rdp_child", "rdp_session", "rdp"))
        rdp_child = _rdp_child_status(rdp_value)
        detail = f"displays: {display_count}, VDD: {vdd_count}, DWM PiP: {dwm_pip}, RDP child: {rdp_child}"
        if status.get("error"):
            return ("Workspace (VDD/PiP)", "error", f"{detail}; error: {status['error']}")
        return ("Workspace (VDD/PiP)", "ok" if status.get("ok", True) else "error", detail)
    try:
        from .capture.displays import list_displays

        display_count = len(list_displays())
    except Exception as exc:
        return (
            "Workspace (VDD/PiP)",
            "error",
            f"displays: ?, VDD: ?, DWM PiP: unknown, RDP child: unknown "
            f"(fallback failed: {type(exc).__name__}: {exc})",
        )
    return (
        "Workspace (VDD/PiP)",
        "ok" if display_count > 0 else "error",
        f"displays: {display_count}, VDD: 0, DWM PiP: unknown, RDP child: unknown "
        "(freefall.workspace not installed)",
    )


def _windows_capabilities() -> list[tuple[str, str, str]]:
    return [
        ("Windows UIA", "ok", "native COM UIAutomation (ax.query / ax.act)"),
        _windows_ocr_row(),
        _cdp_browser_row(),
        _workspace_row(),
    ]


RTX_PROFILE_MIN_VRAM_BYTES = int(3.5 * 1024**3)
_IGPU_NAME_RE = re.compile(r"\b(intel|amd|radeon)\b", re.IGNORECASE)


_PROFILE_RESIDENT_SUMMARY = {
    "rtx4gb": "grounder Q8_0 on RTX + Intel Arc d1-2B verifier; micro-planner opt-in",
    "igpu": "grounder Q4_K_M on Vulkan iGPU",
    "cpu-only": "no resident models (UIA/OCR/EchoPath/fast-router only)",
}


def recommend_hardware_profile(gpus: list[dict]) -> dict:
    """Pick the `start-local-models.ps1 -Profile` that fits the installed GPUs.

    `gpus` holds Win32_VideoController rows (`Name`, `AdapterRAM` in bytes, which
    Windows caps just below 4 GB). Same rules as `Get-RecommendedProfile` in
    scripts/start-local-models.ps1. Returns `{"profile", "reason", "resident"}`.
    """
    igpu_name = ""
    small_nvidia_name = ""
    for gpu in gpus:
        name = str(gpu.get("Name") or "").strip()
        if "nvidia" in name.lower():
            if (gpu.get("AdapterRAM") or 0) >= RTX_PROFILE_MIN_VRAM_BYTES:
                return {
                    "profile": "rtx4gb",
                    "reason": f"{name}, at least 3.5 GB VRAM",
                    "resident": _PROFILE_RESIDENT_SUMMARY["rtx4gb"],
                }
            small_nvidia_name = small_nvidia_name or name
        elif _IGPU_NAME_RE.search(name):
            igpu_name = igpu_name or name
    if igpu_name:
        return {
            "profile": "igpu",
            "reason": f"{igpu_name}, no NVIDIA GPU with 3.5 GB VRAM",
            "resident": _PROFILE_RESIDENT_SUMMARY["igpu"],
        }
    if small_nvidia_name:
        return {
            "profile": "cpu-only",
            "reason": f"{small_nvidia_name} has less than 3.5 GB VRAM",
            "resident": _PROFILE_RESIDENT_SUMMARY["cpu-only"],
        }
    return {
        "profile": "cpu-only",
        "reason": "no supported GPU found",
        "resident": _PROFILE_RESIDENT_SUMMARY["cpu-only"],
    }


def _windows_powershell() -> str:
    """Absolute path: on Windows `shutil.which` searches the working directory first."""
    system_root = os.environ.get("SystemRoot") or r"C:\Windows"
    return str(Path(system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"))


def _probe_video_controllers() -> list[dict] | None:
    """Win32_VideoController rows, or None when Windows cannot be asked."""
    script = (
        "ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_VideoController "
        "-ErrorAction Stop | Select-Object Name, AdapterRAM)"
    )
    try:
        done = subprocess.run(
            [_windows_powershell(), "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            timeout=10,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        rows = json.loads(done.stdout.decode("utf-8", "replace"))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(rows, list):
        return None
    return [row for row in rows if isinstance(row, dict)]


def _recommended_profile_line() -> str:
    gpus = _probe_video_controllers()
    recommendation = recommend_hardware_profile(gpus or [])
    reason = "GPU detection failed" if gpus is None else recommendation["reason"]
    return (
        f"Recommended profile: {recommendation['profile']} "
        f"({reason}; {recommendation['resident']})"
    )


def lane_health(cfg: Config, capabilities: set[str] | tuple[str, ...] = ()) -> dict[str, str]:
    """Compact health for optional lanes, reusing the doctor checks.

    Runs off the event loop (it may open one local CDP probe) so a session's
    first observe can report it without blocking session creation.
    """
    caps = set(capabilities or ())
    try:
        try:
            cdp_row = _cdp_browser_row(timeout=0.12)
        except TypeError:
            cdp_row = _cdp_browser_row()
        cdp_status, cdp_detail = cdp_row[1:]
    except Exception:
        cdp_status, cdp_detail = "error", ""
    if cdp_status == "ok":
        cdp = "ok" if "live CDP at" in cdp_detail else "degraded"
    else:
        cdp = "down"

    try:
        perms = _perm_checks()
        mic_row = next((row for row in perms if row[0] == "Microphone"), None)
        status = mic_row[1] if mic_row else "unknown"
    except Exception:
        status = "unknown"
    if status == "ok":
        mic = "ok"
    elif status in ("not checked", "unknown"):
        mic = "off"
    elif status in ("DENIED", "MISSING", "error"):
        mic = "down"
    else:
        mic = "degraded"

    if "ocr.query" in caps:
        ocr = "ok"
    else:
        try:
            if sys.platform == "win32":
                ocr = "ok" if _windows_ocr_row()[1] == "ok" else "down"
                if ocr == "ok":
                    # Windows supports OCR but this session has no OCR lane.
                    ocr = "degraded"
            else:
                ocr = "off"
        except Exception:
            ocr = "degraded"
    return {"cdp": cdp, "mic": mic, "ocr": ocr}


async def _ping(spec: str, cfg: Config) -> str:
    from .providers import get_provider
    from .providers.base import Message

    try:
        p = get_provider(spec, cfg)
        t0 = time.perf_counter()
        first = None
        text = ""
        async for chunk in p.stream([Message("user", "Reply with the single word: ok")], max_tokens=20):
            if first is None:
                first = (time.perf_counter() - t0) * 1000
            text += chunk
        total = (time.perf_counter() - t0) * 1000
        return f"ok  first token {first or 0:.0f} ms, total {total:.0f} ms, reply {text.strip()[:20]!r}"
    except Exception as exc:
        return f"FAIL {type(exc).__name__}: {str(exc)[:160]}"


async def _local_servers(cfg: Config) -> list[tuple[str, str]]:
    import httpx

    out = []
    async with httpx.AsyncClient(timeout=0.5) as c:
        for vendor in ("ollama", "lmstudio", "vllm"):
            url = cfg.base_url(vendor)
            try:
                r = await c.get(f"{url}/models")
                n = len(r.json().get("data", [])) if r.status_code == 200 else 0
                out.append((vendor, f"reachable at {url} ({n} models)"))
            except Exception:
                out.append((vendor, f"not running ({url})"))
    return out


KEY_ENV_FOR = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "opencode-go": "OPENCODE_API_KEY",
}
PERM_PANES = {
    "Screen Recording": ("Privacy_ScreenCapture", "Screen & System Audio Recording",
                         "Freefall cannot see the screen, so the model gets no frames."),
    "Accessibility": ("Privacy_Accessibility", "Accessibility",
                      "Freefall cannot press buttons or type in live mode."),
    "Input Monitoring": ("Privacy_ListenEvent", "Input Monitoring",
                         "Esc twice (the stop key) and stop-on-touch do not work."),
    "Post events": ("Privacy_Accessibility", "Accessibility",
                    "live mode cannot post clicks or keys."),
}


def _host_app() -> str:
    """Plain name of the app that owns this terminal's permissions."""
    term = os.environ.get("TERM_PROGRAM", "")
    return {"Apple_Terminal": "Terminal", "iTerm.app": "iTerm", "vscode": "Visual Studio Code (or Cursor)",
            "WezTerm": "WezTerm", "ghostty": "Ghostty", "WarpTerminal": "Warp"}.get(term, term or "your terminal app")


def doctor_fixes(perms: list[tuple[str, str, str]], key_vendors: set[str], local_up: set[str], cfg: Config,
                 host_app: str = "your terminal app") -> list[str]:
    """Plain-word fixes for what `doctor` found. Empty list = nothing to fix."""
    fixes: list[str] = []
    for name, status, _why in perms:
        if name == "Microphone":
            if status == "DENIED":
                fixes.append(f"Microphone is blocked for {host_app}. Only needed for --voice. Turn it on in "
                             "System Settings > Privacy & Security > Microphone, then restart the app.")
            continue
        if status == "ok" or name not in PERM_PANES:
            continue
        pane, label, effect = PERM_PANES[name]
        fixes.append(f"{name} is off, so {effect} Open System Settings > Privacy & Security > {label}, turn on "
                     f"{host_app}, then quit and reopen it. Shortcut: "
                     f"open 'x-apple.systempreferences:com.apple.preference.security?{pane}'")
    # Zero-API MCP + local Dexter mode needs no cloud model key.
    if not _dexter_pointer_active(cfg):
        vendor, _ = split_spec(cfg.provider)
        usable = bool(key_vendors) or bool(local_up)
        if not usable:
            fixes.append("No model is reachable: no API key in the environment and no local server running. Pick one: "
                         "export OPENROUTER_API_KEY=... (one key, many models), or paste a key in Freefall.app > "
                         "Settings > Models, or start Ollama (ollama serve). To try it with no model at all: "
                         "freefall run --provider fake:demo --text hi")
        elif not _vendor_has_key(cfg, cfg.provider):
            env = KEY_ENV_FOR.get(vendor, f"the {vendor} key")
            alt = next((DEFAULT_PING_MODELS[v] for v in DEFAULT_PING_MODELS if v in key_vendors), None)
            hint = f", or use a model you have a key for: --provider {alt}" if alt else ""
            fixes.append(f"The configured model {cfg.provider} needs {env}, which is not set. "
                         f"Export {env}=...{hint}.")
    return fixes


def doctor_notes(cfg: Config) -> list[str]:
    """Things that work but could be better. Not problems."""
    notes = []
    if not _vendor_has_key(cfg, cfg.decider):
        notes.append(f"The safety checker {cfg.decider} has no key, so Freefall uses the offline 'local' checker. "
                     "That works; set OPENAI_API_KEY for a smarter one.")
    if _dexter_pointer_active(cfg):
        notes.append("Zero-API MCP + local Dexter mode works without cloud API keys: "
                     "the MCP host plans tasks and the local Dexter server executes pointer moves.")
    return notes


def pointer_check(cfg: Config, probe=None) -> tuple[str, str | None]:
    """(status line, fix or None) for the pointer lane. Sends no frames."""
    if not cfg.pointer or cfg.pointer.strip().lower() in ("off", "none"):
        return (
            "off (optional: FREEFALL_POINTER=auto|ground|dexter and "
            "FREEFALL_DEXTER_URL=ws://host:port/ws)",
            None,
        )
    from .point import PointerError, pointer_urls
    from .point.dexter import cleartext_remote
    from .point.dexter import probe as dexter_probe
    from .point.grounder import probe as ground_probe

    try:
        lanes = pointer_urls(cfg.pointer, cfg)
    except PointerError as exc:
        return f"MISCONFIGURED: {exc}", f"The pointer lane is on but {exc}."

    entries: list[tuple[str, str]] = []
    fixes: list[str] = []
    for vendor, url in lanes.items():
        lane_probe = probe or (ground_probe if vendor == "ground" else dexter_probe)
        try:
            status = asyncio.run(lane_probe(url, cfg.api_key("dexter")))
        except PointerError as exc:
            if vendor == "ground":
                hint = "dexter-server serve --host 127.0.0.1 --port 8771 --lanes dexter,ground"
                entries.append((vendor, f"NOT REACHABLE: {exc}"))
                fixes.append(
                    f"The ground pointer lane is on but no grounder answers at {url}. "
                    f"Start the ground lane ({hint}), fix FREEFALL_GROUND_URL, or unset FREEFALL_POINTER."
                )
            else:
                hint = (
                    "dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 "
                    "--quantize fp8_w8a8 --cuda-graphs"
                    if sys.platform == "win32"
                    else "dexter-server serve --host 127.0.0.1 --port 8770 --device mlx"
                )
                entries.append((vendor, f"NOT REACHABLE: {exc}"))
                fixes.append(
                    f"The pointer lane is on but no dexter-server answers at {url}. Start one ({hint}), "
                    "fix FREEFALL_DEXTER_URL, or unset FREEFALL_POINTER."
                )
            continue
        piece = f"{url} ok, {status}"
        if vendor == "dexter" and cleartext_remote(url):
            piece += " (WARNING: ws:// to another host sends app frames unencrypted; use wss:// or an SSH tunnel)"
        entries.append((vendor, piece))

    if len(entries) == 1:
        vendor, line = entries[0]
        if vendor == "dexter" and " ok, " in line:
            line += ". Frames flow only from a client with a target app."
        return line, (fixes[0] if fixes else None)
    line = "; ".join(f"{vendor}: {piece}" for vendor, piece in entries)
    return line, (" ".join(fixes) if fixes else None)


def _port_open(host: str, port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


_OPTIONAL_LOCAL_LANES = (
    ("microplanner", 8082),
    ("grounder", 8771),
    ("verifier", 8782),
)


def _optional_lane_rows() -> list[tuple[str, int, bool]]:
    return [
        (name, port, _port_open("127.0.0.1", port))
        for name, port in _OPTIONAL_LOCAL_LANES
    ]


def cmd_doctor(args) -> int:
    cfg = _config_from_args(args)
    print(f"freefall {__version__} doctor\n")
    print("Permissions (granted to the app that runs this terminal):")
    perms = _perm_checks()
    for name, status, why in perms:
        print(f"  {name:<17} {status:<14} {why}")
    if sys.platform == "win32":
        print("\nWindows capabilities:")
        capabilities = _windows_capabilities()
        width = max(len(name) for name, _status, _why in capabilities) + 2
        for name, cap_status, why in capabilities:
            print(f"  {name:<{width}} {cap_status:<12} {why}")
        print(f"  {_recommended_profile_line()}")
    try:
        from .capture.displays import cursor_position, list_displays

        print("\nDisplays:")
        unit = "px" if sys.platform == "win32" else "pt"
        for d in list_displays():
            main = " main" if d.is_main else ""
            print(f"  id {d.display_id}{main}: origin ({d.x:.0f},{d.y:.0f}) {d.width_pt:.0f}x{d.height_pt:.0f} {unit} @{d.scale:g}x")
        cx, cy = cursor_position()
        print(f"  cursor at ({cx:.0f},{cy:.0f})")
    except Exception as exc:
        print(f"\nDisplays: error {exc}")
    print("\nProvider keys (env var names only, values never printed):")
    for vendor in ("openai", "anthropic", "gemini", "openrouter", "deepseek", "opencode-go", "openai-compatible", "typesafe", "deepgram"):
        src = cfg.api_key_source(vendor)
        status = f"found in ${src}" if src else "missing (" + " | ".join(cfg.key_envs.get(vendor, [])) + ")"
        print(f"  {vendor:<18} {status}")
    print("\nLocal OpenAI-compatible servers:")
    local = asyncio.run(_local_servers(cfg))
    for vendor, status in local:
        print(f"  {vendor:<18} {status}")
    print(f"\nConfigured: provider={cfg.provider} decider={cfg.decider} stt={cfg.stt}")
    brain_up = _port_open("127.0.0.1", 8765)
    print("Brain on 127.0.0.1:8765: " + ("running" if brain_up else
          "not running (the desktop app starts one automatically; by hand: freefall serve)"))
    print("\nOptional local lanes:")
    for name, port, up in _optional_lane_rows():
        status = "reachable" if up else "not reachable"
        print(f"  {name:<14} 127.0.0.1:{port} {status}")
    print("\nVoice/approval:")
    print(f"  voice_tts={cfg.voice_tts} voice_lang={cfg.voice_lang} stt={cfg.stt} "
          f"voice_stt={cfg.voice_stt} approval_mode={cfg.approval_mode}")
    if args.ping:
        print("\nPing (tiny text request, a fraction of a cent each):")
        specs = args.ping_spec or [s for v, s in DEFAULT_PING_MODELS.items() if cfg.api_key(v)]
        for spec in specs:
            print(f"  {spec:<40} {asyncio.run(_ping(spec, cfg))}")
    point_line, point_fix = pointer_check(cfg)
    print(f"Pointer lane: {point_line}")
    keys = {v for v in KEY_ENV_FOR if cfg.api_key(v)}
    up = {v for v, s in local if s.startswith("reachable")}
    fixes = doctor_fixes(perms, keys, up, cfg, _host_app())
    if point_fix:
        fixes.append(point_fix)
    for note in doctor_notes(cfg):
        print(f"\nNote: {note}")
    if not fixes:
        print("\nAll good. Try a safe dry run: freefall run --text \"open the Downloads folder\"")
    else:
        print(f"\nTo fix ({len(fixes)}):")
        for i, fix in enumerate(fixes, 1):
            print(f"  {i}. {fix}")
    return 0


# ------------------------------------------------------------------------- run
async def _run_async(args, cfg: Config) -> int:
    from ._win32 import KeepAwake
    from .act.executor import Executor
    from .act.quartz import DryRunBackend
    from .brain import Brain, BrainConfig, Printer, timing_table
    from .capture.backends import make_backend
    from .capture.capturer import Capturer
    from .capture.displays import cursor_position, pick_display
    from .capture.gate import ChangeGate
    from .capture.ring import FrameRing
    from .clock import SessionClock
    from .decide import get_decider
    from .providers import get_provider
    from .providers._http import aclose_all
    from .safety import KillSwitch, SafetyGate, terminal_confirm
    from .tasks import TaskStore
    from .telemetry import Telemetry

    live = bool(args.live)
    target_app = getattr(args, "target_app", None)
    clock = SessionClock()
    out = Printer(clock)
    tele = Telemetry(cfg.runs_dir, clock)
    out(f"freefall {__version__} | mode={'LIVE' if live else 'dry-run (nothing is injected)'} | session {tele.session_id}")

    provider = get_provider(cfg.provider, cfg)
    decider_spec = cfg.decider
    if not _vendor_has_key(cfg, decider_spec):
        out(f"decider {decider_spec}: key missing, using offline 'local' decider")
        decider_spec = "local"
    decider = get_decider(decider_spec, cfg)
    out(f"provider={provider.name} decider={getattr(decider, 'name', decider_spec)}")
    tele.event("session", version=__version__, live=live, provider=provider.name, decider=decider_spec,
               config={k: v for k, v in cfg.public_dict().items() if k not in {"key_envs", "base_urls"}})

    try:
        display = pick_display(cfg.display)
        backend = make_backend(args.capture_backend, cfg.exclude_bundle_ids, target_app=target_app)
    except Exception as exc:
        out(f"capture unavailable: {exc}")
        tele.close()
        return 2
    ring = FrameRing(cfg.ring_size)
    capturer = Capturer(
        backend, display, clock, ring, fps=cfg.fps, max_edge=cfg.max_edge, jpeg_quality=cfg.jpeg_quality,
        gate=ChangeGate(cfg.change_threshold, cfg.heartbeat_s),
    )
    unit = "px" if sys.platform == "win32" else "pt"
    out(f"capture: {backend.name} display {display.display_id} {display.width_pt:.0f}x{display.height_pt:.0f} {unit} "
        f"@{display.scale:g}x, <= {cfg.max_edge} px, {cfg.fps:g} fps max, change-gated")
    capturer.start()

    killswitch = KillSwitch()
    if not live:
        exec_backend = DryRunBackend()
    elif sys.platform == "win32":
        if target_app:
            from .act.windows_bg import WindowsBackgroundBackend

            exec_backend = WindowsBackgroundBackend(target_app)
        else:
            from .act.windows import WindowsBackend

            exec_backend = WindowsBackend()
    else:
        from .act.quartz import QuartzBackend

        exec_backend = QuartzBackend()

    executor = Executor(exec_backend, clock, killswitch, live=live)
    gate = SafetyGate(decider, threshold=cfg.risk_threshold, timeout_s=cfg.risk_timeout_s, mode=cfg.risk_check,
                      confirm=terminal_confirm, live=live)
    tasks = TaskStore(Path(cfg.data_dir) / "tasks.sqlite", session=tele.session_id)
    from .act.ax import element_chain

    brain = Brain(
        provider=provider, decider=decider, ring=ring, executor=executor, gate=gate, clock=clock,
        telemetry=tele, tasks=tasks, killswitch=killswitch, printer=out, cursor=cursor_position,
        ax_chain=element_chain,
        config=BrainConfig(max_turns=cfg.max_turns, max_seconds=cfg.max_seconds, max_tokens=cfg.max_tokens,
                           frames_per_turn=cfg.frames_per_turn, app_response_timeout_s=cfg.app_response_timeout_s,
                           coordinate_space=cfg.coordinate_space,
                           dry_run=not live, show_events=not args.quiet),
    )

    monitor = None
    if not args.no_tap:
        from .act.interrupt import UserInputMonitor

        monitor = UserInputMonitor(
            killswitch,
            on_user_input=(lambda kind: brain.interrupt(f"user {kind}")) if live else None,
            on_kill=lambda: out("KILL SWITCH: Esc x2, stopping"),
        ).start()
        brain.user_idle = monitor.idle_for
        if monitor.error:
            out(f"warning: {monitor.error}; Esc x2 and user-input interruption are OFF")
            if live:
                out("refusing --live without the input tap. Use --no-tap to override.")
                capturer.stop()
                return 2
        else:
            out("input tap on: Esc twice within 1 s stops everything" + ("; your input pauses the agent" if live else ""))

    task_text = args.text
    voice_task = None
    try:
        if args.voice or args.voice_file:
            task_text = await _voice_start(args, cfg, decider, brain, out)
            if task_text is None:
                out("no utterance addressed to the agent; nothing to do")
                return 1
            voice_task = brain._voice_task  # type: ignore[attr-defined]
        if not task_text:
            out("nothing to do: pass --text or --voice/--voice-file")
            return 2
        out(f"task: {task_text}")
        with KeepAwake(cfg.keep_awake):
            result = await brain.run(task_text)
    except KeyboardInterrupt:
        killswitch.trigger("Ctrl+C")
        raise
    finally:
        executor.release_all()
        capturer.stop()
        if monitor:
            monitor.stop()
        if voice_task:
            voice_task.cancel()
        await aclose_all()

    if result.status == "unverified":
        out(f"result: unverified after {result.turns} turn(s), {result.commands} command(s); "
            f"model claimed: {result.summary}")
        out(f"  why: {result.error}")
    else:
        out(f"result: {result.status} after {result.turns} turn(s), {result.commands} command(s)"
            + (f": {result.summary}" if result.summary else "") + (f" [{result.error}]" if result.error else ""))
    print("\nPer-action clocks (ms): obs=observation net=transport inf=inference line=writing the line "
          "disp=dispatch app=app response fb=feedback")
    print(timing_table(result.timings))
    cs = capturer.stats
    print(f"\ncapture: {cs['grabs']} grabs, {cs['kept']} kept by change gate, last grab {cs['grab_ms']} ms, "
          f"encode {cs['encode_ms']} ms" + (f", errors {cs['errors']} ({capturer.last_error})" if cs["errors"] else ""))
    print(f"log: {tele.path}")
    tele.close()
    tasks.close()
    ok = {"done", "max_turns"} | ({"unverified"} if not live else set())  # dry-run cannot verify
    return 0 if result.status in ok else 1


async def _voice_start(args, cfg: Config, decider, brain, out):
    """Start the voice pipeline; return the first utterance addressed to us
    (possibly a partial, before the user finished speaking)."""
    from .audio import VoicePipeline, make_stt, mic_chunks, wav_chunks

    stt = make_stt(cfg.stt, cfg)
    first: asyncio.Future = asyncio.get_running_loop().create_future()

    def on_intent(text: str) -> None:
        out(f"voice intent: {text!r}")
        brain.task_from_partial = True
        if not first.done():
            first.set_result(text)

    def on_final(text: str) -> None:
        out(f"voice final: {text!r}")
        brain.add_utterance(text)

    pipe = VoicePipeline(stt, decider, partial_every_s=cfg.partial_every_s, on_intent=on_intent, on_final=on_final)
    source = wav_chunks(args.voice_file, realtime=True) if args.voice_file else mic_chunks()
    out(f"voice: {'file ' + args.voice_file if args.voice_file else 'microphone'} -> VAD -> {stt.name}")

    async def run_pipe():
        await pipe.run(source)
        if not first.done():
            first.set_result(None)

    brain._voice_task = asyncio.create_task(run_pipe())  # type: ignore[attr-defined]
    return await first


def cmd_run(args) -> int:
    cfg = _config_from_args(args)
    if args.live:
        if split_spec(cfg.provider)[0] == "fake":
            print(f"refusing --live: {cfg.provider} is a scripted model that does not look at the screen, "
                  "so it runs in dry-run only. Pick a real model for --live.")
            return 2
        cfg.dry_run = False
        if not args.yes_live:
            print("LIVE mode moves your mouse and types on this Mac. Esc twice stops it.")
            if input("Type 'live' to continue: ").strip() != "live":
                print("aborted")
                return 2
    try:
        return asyncio.run(_run_async(args, cfg))
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C); held keys released")
        return 130


# ---------------------------------------------------------------------- replay
def cmd_replay(args) -> int:
    from .brain import timing_table
    from .clock import ActionTiming
    from .telemetry import read_run

    path = Path(args.run)
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
        if not files:
            print(f"no runs in {path}")
            return 1
        path = files[-1]
    events = read_run(path)
    timings = []
    print(f"replay {path}")
    for ev in events:
        kind = ev["type"]
        if kind == "session":
            print(f"session: provider={ev.get('provider')} decider={ev.get('decider')} live={ev.get('live')}")
        elif kind == "turn":
            print(f"[{ev['t']:7.3f}] turn {ev['turn']} frame #{ev['frame_seq']}")
        elif kind == "turn_done":
            for line in (ev.get("text") or "").splitlines():
                if line.strip():
                    print(f"           | {line}")
        elif kind == "timing":
            fields = {k: ev.get(k) for k in ActionTiming.__dataclass_fields__}
            timings.append(ActionTiming(**fields))
        elif kind == "run_done":
            print(f"[{ev['t']:7.3f}] {ev['status']}: {ev.get('summary', '')}")
    if timings:
        print()
        print(timing_table(timings))
    return 0


# ----------------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    if args.target == "live":
        from .bench_live import bench_live

        cfg = _config_from_args(args)
        try:
            return asyncio.run(bench_live(args, cfg))
        except KeyboardInterrupt:
            return 130
    from .capture.backends import make_backend
    from .capture.displays import pick_display
    from .capture.gate import encode_jpeg

    cfg = _config_from_args(args)
    display = pick_display(cfg.display)
    backend = make_backend(args.capture_backend, cfg.exclude_bundle_ids)
    grabs, encs, sizes = [], [], []
    for _ in range(args.n):
        t0 = time.perf_counter()
        img = backend.grab(display, cfg.max_edge)
        t1 = time.perf_counter()
        jpeg = encode_jpeg(img, cfg.jpeg_quality)
        t2 = time.perf_counter()
        grabs.append((t1 - t0) * 1000)
        encs.append((t2 - t1) * 1000)
        sizes.append(len(jpeg))
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    print(f"capture {backend.name}: {img.width}x{img.height}, grab median {med(grabs):.1f} ms, "
          f"jpeg q{cfg.jpeg_quality} median {med(encs):.1f} ms, {med(sizes) // 1024} KB")
    if args.provider:
        for _ in range(args.provider_n):
            print(f"{args.provider}: {asyncio.run(_ping(args.provider, cfg))}")
    return 0


# ------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="freefall", description="Voice-and-screen computer-use agent for Windows and macOS")
    p.add_argument("--version", action="version", version=f"freefall {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="TOML config path")
        sp.add_argument("--key-env", action="append", metavar="VENDOR=ENV",
                        help="read VENDOR's key from env var ENV (e.g. anthropic=MY_CLAUDE_KEY)")
        sp.add_argument("--display", type=int, help="0 = display under cursor (default), N = Nth display")
        sp.add_argument("--exclude-app", action="append", metavar="BUNDLE_ID", help="hide an app from capture")
        sp.add_argument("--capture-backend", default="auto", choices=["auto", "sck", "mss", "window"])

    r = sub.add_parser("run", help="run the agent loop")
    common(r)
    r.add_argument("--provider", help="vendor:model, e.g. deepseek:deepseek-flash or openrouter:google/gemini-3.1-flash-lite")
    r.add_argument("--decider", help="local | openai:gpt-6-luna | decisions:openrouter:<model> | structured:<provider> | jev")
    r.add_argument("--text", help="task text")
    r.add_argument("--voice", action="store_true", help="listen on the microphone")
    r.add_argument("--voice-file", help="use a 16-bit WAV file as the microphone")
    r.add_argument("--stt", help="speech-to-text spec, e.g. openai:gpt-4o-mini-transcribe")
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="print commands, inject nothing (default)")
    mode.add_argument("--live", action="store_true", help="inject real input (SendInput/PostMessage on Windows, CGEvent on macOS)")
    r.add_argument("--yes-live", action="store_true", help="skip the interactive live-mode confirmation")
    r.add_argument("--target-app", help="target window exe/title for background capture/input on Windows")
    r.add_argument("--keep-awake", action="store_true", help="keep display/system awake during active tasks (Windows)")
    r.add_argument("--max-turns", type=int)
    r.add_argument("--fps", type=float)
    r.add_argument("--runs-dir")
    r.add_argument("--no-tap", action="store_true", help="do not install the listen-only input tap")
    r.add_argument("--quiet", action="store_true", help="hide mapped OS events")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("doctor", help="check permissions, keys and providers")
    common(d)
    d.add_argument("--ping", action="store_true", help="send a tiny request to each provider with a key")
    d.add_argument("--ping-spec", action="append", help="provider spec to ping (repeatable)")
    d.set_defaults(func=cmd_doctor)

    rp = sub.add_parser("replay", help="print a recorded run (JSONL) with its timing table")
    rp.add_argument("run", nargs="?", default="runs", help="run file or runs/ directory (latest)")
    rp.set_defaults(func=cmd_replay)

    b = sub.add_parser("bench", help="measure capture and provider latency, or Live mode vs the planner (bench live)")
    common(b)
    b.add_argument("target", nargs="?", default="capture", choices=["capture", "live"])
    b.add_argument("-n", type=int, default=10)
    b.add_argument("--provider", help="also ping this provider")
    b.add_argument("--provider-n", type=int, default=3)
    lb = b.add_argument_group("bench live (FixtureApp, background mode, scripted WAV request)")
    lb.add_argument("--runs", type=int, default=10)
    lb.add_argument("--modes", default="live,planner", help="comma list: live, planner")
    lb.add_argument("--live-provider", default="gemini-live:gemini-4-live")
    lb.add_argument("--planner", default="gemini-computer-use:gemini-3.5-flash-lite", help="provider for the planner loop")
    lb.add_argument("--decider", help="decider for the safety gate and check (default from config)")
    lb.add_argument("--stt", help="speech-to-text for the planner path")
    lb.add_argument("--freefall", help="path to the freefall binary (default app/build/freefall)")
    lb.add_argument("--fixture", help="path to FixtureApp.app (default app/build/FixtureApp.app)")
    lb.add_argument("--wav", help="request WAV (16-bit mono); default: generated with `say`")
    lb.add_argument("--timeout", type=float, default=40.0, help="seconds per run")
    lb.add_argument("--pause", type=float, default=2.0, help="seconds between runs")
    lb.add_argument("--out-dir", help="logs and results.json (default: a temp dir)")
    lb.add_argument("--json", help="also copy results.json here")
    b.set_defaults(func=cmd_bench)
    serve = sub.add_parser("serve", help="listen for v1 app sessions")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    for key in ("provider", "decider", "stt", "config"):
        serve.add_argument("--" + key)
    serve.add_argument("--runs-dir", help="write a JSONL timing log per app session here (local only)")
    serve.add_argument("--pointer", help="pointer lane for `point` lines: auto, ground[:http://...], dexter or dexter:ws://host:port/ws")
    serve.add_argument("--keep-awake", action="store_true", help="keep display/system awake during active tasks (Windows)")
    serve.add_argument("--headless", action="store_true", help="run in headless mode (skip mic/STT warmup)")
    serve.set_defaults(func=cmd_serve)
    mcp = sub.add_parser("mcp", help="expose local brain tools over stdio or HTTP")
    mcp.add_argument("--http", metavar="127.0.0.1:8766")
    mcp.add_argument("--headless", action="store_true", help="auto-start headless Brain hub and client without GUI")
    mcp.add_argument("--headless-mode", choices=["dry-run", "background", "drive"], default=None,
                     help="default mode for headless client (default: background)")
    mcp.set_defaults(func=cmd_mcp)
    install = sub.add_parser("install-mcp", help="install the Freefall MCP server into local agent configs")
    install.add_argument(
        "--client",
        choices=["claude", "codex", "cursor", "opencode", "project", "all"],
        default="all",
        help="target config (default: all)",
    )
    install.add_argument("--target-path", help="override the config path (single client only)")
    install.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned config without writing or creating backups",
    )
    install.add_argument(
        "--approval-mode",
        choices=["auto", "per-task", "per-action"],
        help="set FREEFALL_APPROVAL_MODE for the MCP server",
    )
    install.add_argument("--microplanner-url", help="set FREEFALL_MICROPLANNER_URL")
    install.add_argument("--ground-url", help="set FREEFALL_GROUND_URL")
    install.add_argument("--tts", help="set FREEFALL_TTS voice output spec")
    install.add_argument("--lang", help="set FREEFALL_VOICE_LANG language code")
    install.set_defaults(func=cmd_install_mcp)
    ledger = sub.add_parser("ledger", help="read recent voice/activity ledger entries")
    ledger.add_argument("--since", type=int, default=0)
    ledger.add_argument("--format", choices=["json", "md"], default="json")
    ledger.add_argument("--limit", type=int, default=50)
    ledger.set_defaults(func=cmd_ledger)
    st = sub.add_parser("steer", help="send a live steering note to the running Freefall session")
    st.add_argument("text", help="live correction or follow-up instruction")
    st_mode = st.add_mutually_exclusive_group()
    st_mode.add_argument("--queue", action="store_const", dest="mode", const="queue",
                         help="queue without interrupting the active batch (default)")
    st_mode.add_argument("--auto", action="store_const", dest="mode", const="auto",
                         help="interrupt on stop words, otherwise queue cleanly")
    st_mode.add_argument("--interrupt", action="store_const", dest="mode", const="interrupt",
                         help="cancel the active batch immediately and queue the note")
    st.set_defaults(mode="queue", func=cmd_steer)
    w = sub.add_parser("workspace", help="manage parallel Windows VDD and PiP workspaces")
    w.add_argument("op", nargs="?", default="status", choices=["status", "pip-open", "pip-close", "unpark", "vdd"],
                   help="workspace operation (default: status)")
    w.add_argument("--json", action="store_true", help="print status as JSON")
    w.add_argument("--target", help="target window or app name for pip-open/unpark")
    w.add_argument("--width", type=int, default=640)
    w.add_argument("--height", type=int, default=400)
    w.add_argument("--display-id", type=int)
    w.add_argument("--visible", action="store_true", help="keep the PiP target on-screen instead of parking it off-screen")
    w.set_defaults(func=cmd_workspace)
    return p


def serve_notes(cfg: Config) -> list[str]:
    """Adjust cfg for an unattended brain and say what changed, in plain words."""
    notes = []
    if not _vendor_has_key(cfg, cfg.decider):
        notes.append(f"safety checker {cfg.decider} has no key, using the offline 'local' checker")
        cfg.decider = "local"
    if not _vendor_has_key(cfg, cfg.provider):
        vendor, _ = split_spec(cfg.provider)
        env = KEY_ENV_FOR.get(vendor, f"a {vendor} key")
        notes.append(f"model {cfg.provider} needs {env}, which is not set: tasks will fail until you add it "
                     "(Freefall.app > Settings > Models) or pick another model")
    return notes


def cmd_serve(args):
    from .server import serve

    if getattr(args, "headless", False):
        os.environ["FREEFALL_HEADLESS"] = "1"
    cfg = _config_from_args(args)
    if getattr(args, "headless", False):
        cfg.stt = "none"
    if getattr(args, "runs_dir", None):
        cfg.log_sessions = True
    for note in serve_notes(cfg):
        print(f"note: {note}", flush=True)
    if cfg.pointer:
        from .point import PointerError, pointer_urls

        try:
            targets = ", ".join(f"{lane} at {url}" for lane, url in pointer_urls(cfg.pointer, cfg).items())
            print(f"pointer lane: {cfg.pointer} ({targets}) "
                  "(used only by clients with a target app)", flush=True)
        except PointerError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    print(f"brain listening on ws://{args.host}:{args.port}/v1/session "
          f"(provider={cfg.provider} decider={cfg.decider})", flush=True)
    try:
        asyncio.run(serve(args.host, args.port, cfg))
    except OSError as exc:
        if exc.errno in {errno.EADDRINUSE, 48, 98, 10048}:
            print(f"error: port {args.port} is already in use. Another brain may be running, "
                  "or pass --port.", file=sys.stderr)
            return 2
        raise
    except KeyboardInterrupt:
        return 0


def cmd_mcp(args):
    from .mcp import run
    run(args.http, headless=args.headless, headless_mode=args.headless_mode)


def cmd_install_mcp(args) -> int:
    from .mcp.installer import InstallOptions, InstallerError, install_mcp

    options = InstallOptions(
        approval_mode=args.approval_mode,
        microplanner_url=args.microplanner_url,
        ground_url=args.ground_url,
        tts=args.tts,
        lang=args.lang,
    )
    try:
        results = install_mcp(
            args.client,
            target_path=args.target_path,
            options=options,
            dry_run=args.dry_run,
        )
    except InstallerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for result in results:
        if args.dry_run:
            if not result.changed:
                print(f"dry-run: unchanged {result.client} config at {result.path}")
                continue
            action = "would update" if result.existed else "would create"
            print(f"dry-run: {action} {result.client} config at {result.path}")
            print(result.snippet.rstrip())
        else:
            if result.changed:
                action = "updated" if result.existed else "created"
            else:
                action = "unchanged"
            suffix = f" (backup: {result.backup_path})" if result.backup_path else ""
            print(f"{action} {result.client} config at {result.path}{suffix}")
    return 0


async def _query_ledger(since: int = 0, limit: int = 50) -> dict:
    from .server import socket_path
    from .server.ipc import open_control_connection

    offline = {"entries": [], "seq": 0, "offline": True}
    path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
    try:
        reader, writer, token = await open_control_connection(path)
    except Exception:
        return offline
    try:
        payload = {"op": "ledger", "since": int(since), "limit": int(limit)}
        if token is not None:
            payload["token"] = token
        writer.write(json.dumps(payload).encode() + b"\n")
        await writer.drain()
        raw = await reader.readline()
        response = json.loads(raw) if raw else {}
    except Exception:
        return offline
    finally:
        try:
            writer.close()
        except Exception:
            pass
    if not isinstance(response, dict) or response.get("offline"):
        return offline
    if "error" in response:
        return {"entries": [], "seq": 0, "offline": False, "error": response["error"]}
    value = response.get("value")
    if isinstance(value, dict):
        value.setdefault("entries", [])
        value.setdefault("seq", 0)
        return value
    return {"entries": [], "seq": 0}


async def _send_steer(text: str, mode: str = "queue") -> dict:
    from .server import socket_path
    from .server.ipc import open_control_connection

    path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
    try:
        reader, writer, token = await open_control_connection(path)
    except Exception:
        return {"ok": False, "offline": True, "error": "no running Freefall hub"}
    try:
        payload = {"op": "steer", "text": text, "mode": mode}
        if token is not None:
            payload["token"] = token
        writer.write(json.dumps(payload).encode() + b"\n")
        await writer.drain()
        raw = await reader.readline()
        response = json.loads(raw) if raw else {}
    except Exception as exc:
        return {"ok": False, "offline": True, "error": str(exc)}
    finally:
        try:
            writer.close()
        except Exception:
            pass
    if isinstance(response, dict) and "value" in response:
        return response["value"]
    return response if isinstance(response, dict) else {"ok": False}


def cmd_steer(args) -> int:
    res = asyncio.run(_send_steer(args.text, args.mode))
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0 if isinstance(res, dict) and res.get("ok") else 1


def cmd_ledger(args) -> int:
    from .server.ledger import format_markdown

    try:
        data = asyncio.run(_query_ledger(args.since, args.limit))
    except Exception:
        data = {"entries": [], "seq": 0, "offline": True}
    entries = data.get("entries") if isinstance(data, dict) else []
    if not isinstance(entries, list):
        entries = []
    if getattr(args, "format", "json") == "md":
        text = format_markdown(entries)
        if text:
            print(text)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    return 0


def _format_workspace_status(status) -> str:
    if not isinstance(status, dict):
        return str(status)
    display_count = _workspace_metric(status, ("display_count",), ("displays", "monitors"))
    vdd_count = _workspace_metric(status, ("vdd_count",), ("virtual_displays", "vdd_displays", "vdds"))
    dwm_pip = _boolish_available(
        _first_present(status, ("dwm_pip_supported", "dwm_pip_available", "dwm_pip", "pip_available"))
    )
    rdp_child = _rdp_child_status(_first_present(status, ("rdp_child_session", "rdp_child", "rdp_session", "rdp")))
    lines = [
        f"displays: {display_count}",
        f"VDD: {vdd_count}",
        f"DWM PiP: {dwm_pip}",
        f"RDP child: {rdp_child}",
    ]
    recommended = status.get("recommended_mode")
    if recommended:
        lines.append(f"recommended mode: {recommended}")
    return "\n".join(lines)


def cmd_workspace(args) -> int:
    try:
        from . import workspace as workspace_mod
    except ImportError:
        print("workspace support is unavailable in this build (freefall.workspace not installed)", file=sys.stderr)
        return 2
    op = (args.op or "status").replace("-", "_")
    if op == "status":
        status = workspace_mod.workspace_status()
        if inspect.isawaitable(status):
            status = asyncio.run(status)
        if args.json:
            print(json.dumps(status, indent=2, sort_keys=True, default=str))
        else:
            print(_format_workspace_status(status))
        if isinstance(status, dict) and status.get("ok") is False:
            return 1
        return 0
    manager = workspace_mod.get_default_manager()
    offscreen = not bool(getattr(args, "visible", False))
    if op == "pip_open":
        result = manager.handle_op(
            "pip_open",
            mode="pip",
            target=args.target,
            display_id=args.display_id,
            width=args.width,
            height=args.height,
            offscreen=offscreen,
        )
    elif op == "pip_close":
        result = manager.handle_op("pip_close")
    elif op == "unpark":
        result = manager.handle_op("unpark", target=args.target)
    elif op == "vdd":
        result = manager.handle_op(
            "create",
            mode="vdd",
            display_id=args.display_id,
            width=args.width,
            height=args.height,
        )
    else:
        print(f"unknown workspace op {args.op!r}", file=sys.stderr)
        return 2
    if inspect.isawaitable(result):
        result = asyncio.run(result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if isinstance(result, dict) and result.get("ok") is False:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
