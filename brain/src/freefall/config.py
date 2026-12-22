"""Typed configuration from TOML + environment + CLI overrides.

Lookup order (later wins): defaults, ~/.config/freefall/config.toml,
./freefall.toml (security-sensitive keys ignored), environment (FREEFALL_*),
CLI flags.

API keys are never stored in config. Config only names the environment
variable that holds each key, so `secret-run exec --use NAME` style injection
works without the key touching disk.
"""
from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# vendor -> env var names tried in order
DEFAULT_KEY_ENVS: dict[str, list[str]] = {
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "deepseek": ["DEEPSEEK_API_KEY"],
    "opencode-go": ["OPENCODE_API_KEY"],
    "opencode": ["OPENCODE_API_KEY"],
    "openai-compatible": ["OPENAI_COMPATIBLE_API_KEY"],
    "deepgram": ["DEEPGRAM_API_KEY"],
    "typesafe": ["TYPESAFE_API_KEY"],
    "dashscope": ["DASHSCOPE_API_KEY"],
    # Bearer key of a dexter-server started with DEXTER_SERVER_KEY (optional).
    "dexter": ["FREEFALL_DEXTER_KEY"],
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com",
    "opencode-go": "https://opencode.ai/inference/go/openai/v1",
    "opencode": "https://opencode.ai/inference/go/openai/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "vllm": "http://localhost:8000/v1",
    "openai-compatible": "http://localhost:8000/v1",
}

FREEFALL_ENVS = {
    "FREEFALL_POINTER": "pointer",
    "FREEFALL_DEXTER_URL": "dexter_url",
    "FREEFALL_GROUND_URL": "ground_url",
    "FREEFALL_GROUND_MIN_CONFIDENCE": "ground_min_confidence",
    "FREEFALL_GROUND_TIMEOUT_S": "ground_timeout_s",
    "FREEFALL_GROUND_FALLBACK": "ground_fallback",
    "FREEFALL_GROUND_VERIFY_CHANGE": "ground_verify_change",
    "FREEFALL_POINTER_GUARD_BOX": "pointer_guard_box",
    "FREEFALL_DEXTER_ALLOW_CLEARTEXT": "dexter_allow_cleartext",
    "FREEFALL_DEEPSEEK_THINKING": "deepseek_thinking",
    "FREEFALL_KEEP_AWAKE": "keep_awake",
    "FREEFALL_VERIFIER_URL": "verifier_url",
    "FREEFALL_MICROPLANNER_URL": "microplanner_url",
    "FREEFALL_TTS": "voice_tts",
    "FREEFALL_TTS_VOICE": "voice_tts_voice",
    "FREEFALL_TTS_CMD": "voice_tts_cmd",
    "FREEFALL_VOICE_LANG": "voice_lang",
    "FREEFALL_VOICE_BRIDGE": "voice_bridge",
    "FREEFALL_VOICE_BRIDGE_TARGET": "voice_bridge_target",
    "FREEFALL_APPROVAL_MODE": "approval_mode",
}

# Security-sensitive keys a project-local ./freefall.toml must never control:
# a cloned repository could otherwise redirect API keys/base URLs, reroute the
# pointer server or the model vendors, or weaken privacy and safety checks.
CWD_CONFIG_UNTRUSTED: frozenset[str] = frozenset(
    {
        "keys",
        "base_urls",
        "key_envs",
        "decider",
        "risk_provider",
        "risk_model",
        "risk_enabled",
        "risk_mode",
        "pointer",
        "dexter_url",
        "dexter_allow_cleartext",
        "dexter_key",
        "ground_url",
        "ground_min_confidence",
        "ground_timeout_s",
        "ground_fallback",
        "ground_verify_change",
        "verifier_url",
        "microplanner_url",
        "confirmations",
        "approval_mode",
        # Screen privacy: which screen regions and apps may ever be captured.
        "pointer_guard_box",
        "exclude_bundle_ids",
        # Vendors that receive screenshots, prompts and microphone audio.
        "provider",
        "live_provider",
        "grounder",
        "stt",
        # Replayable macros and the task store live below these directories.
        "runs_dir",
        "data_dir",
        # Voice can launch subscription CLIs and shell hooks. A cloned repo's
        # freefall.toml must never be able to configure or auto-arm those.
        "voice",
        "voice_mode",
        "voice_stt",
        "voice_backend",
        "voice_cli_command",
        "voice_hotkey",
        "on_voice_complete",
        "voice_tts",
        "voice_lang",
        "voice_tts_voice",
        "voice_tts_cmd",
        "voice_bridge",
        "voice_bridge_target",
    }
)


def _normalized_config_key(key: str) -> str:
    return key.replace("-", "_")


def _is_cwd_untrusted_key(key: str) -> bool:
    normalized = _normalized_config_key(key).lower()
    return normalized in CWD_CONFIG_UNTRUSTED or normalized.startswith("risk_")


def _user_config_paths() -> list[Path]:
    paths: list[Path] = []
    if os.name == "nt" and os.environ.get("APPDATA"):
        paths.append(Path(os.environ["APPDATA"]) / "freefall" / "config.toml")
    paths.append(Path.home() / ".config" / "freefall" / "config.toml")
    return paths


def _default_config_paths() -> list[Path]:
    paths = _user_config_paths()
    paths.append(Path("freefall.toml"))
    return paths


def _is_untrusted_cwd_config(path: Path) -> bool:
    """A default-discovered freefall.toml outside the user profile is untrusted."""
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    for user_path in _user_config_paths():
        try:
            if resolved == user_path.expanduser().resolve():
                return False
        except OSError:
            continue
    return path.name.lower() == "freefall.toml"


def _default_data_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return str(Path(base) / "freefall")
    return str(Path.home() / ".freefall")


CONFIG_PATHS = _default_config_paths()


@dataclass
class Config:
    provider: str = "openrouter:google/gemini-3.1-flash-lite"
    decider: str = "openai:gpt-6-luna"
    dry_run: bool = True

    # capture
    max_edge: int = 1280
    fps: float = 4.0
    jpeg_quality: int = 70
    change_threshold: float = 1.5  # mean abs diff (0..255) on a small gray thumbnail
    heartbeat_s: float = 2.0  # keep a frame at least this often even if unchanged
    ring_size: int = 8
    display: int = 0  # 0 = display under the cursor, else display index (1-based)
    exclude_bundle_ids: list[str] = field(default_factory=list)

    # brain
    max_turns: int = 6
    max_seconds: float = 120.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    coordinate_space: str = "auto"  # how the planner writes X Y: auto (per provider) | pixels | norm1000
    deepseek_thinking: str = "off"  # "off" (low latency UI) | "on"

    # power (Windows SetThreadExecutionState during active tasks only)
    keep_awake: bool = False

    # safety
    risk_threshold: float = 0.6  # normalized 0..1; at or above needs confirmation
    risk_timeout_s: float = 2.5
    risk_check: str = "mutating"  # "mutating" | "off"
    approval_mode: str = "per-action"  # "auto" | "per-task" (once per task) | "per-action"

    # pointer lane: the planner writes `point "Click the Apply button"` and a
    # pointer model does the mouse work. Off unless set. FREEFALL_POINTER and
    # FREEFALL_DEXTER_URL set these from the environment.
    pointer: str = ""  # "" | "auto" | "ground" | "ground:http://..." | "dexter" | "dexter:ws://..."
    dexter_url: str = ""
    # ground lane: Holo one-shot HTTP grounder (dexter-server /v1/ground).
    ground_url: str = "http://127.0.0.1:8771"
    ground_min_confidence: float = 0.0
    ground_timeout_s: float = 3.0
    ground_fallback: str = "dexter"  # "dexter" | "off"
    ground_verify_change: bool = True
    pointer_max_seconds: float = 20.0
    # When the screen does not show the effect, Dexter presses again. Cap it.
    pointer_max_presses: int = 2
    # "x0,y0,x1,y1" in frame pixels (with a target app the frame is the app
    # crop, so these are crop-relative): refuse any frame lit outside this box
    # (privacy.check). For benches and tests against one fixture app.
    pointer_guard_box: str = ""
    # ws:// to a host that is not this host is refused unless this is set.
    dexter_allow_cleartext: bool = False
    # Optional local LiquidAI d1-2B visual verifier (e.g. Intel Arc Vulkan1 llama-server).
    verifier_url: str = ""
    # Optional local LFM3-1.7B text-only micro-planner (e.g. Intel Arc Vulkan1 llama-server + GBNF).
    microplanner_url: str = ""

    # voice
    stt: str = "openai:gpt-4o-mini-transcribe"
    partial_every_s: float = 1.0

    # live mode (README: Live mode)
    live_provider: str = "gemini-live:gemini-4-live"
    grounder: str = "gemini-computer-use:gemini-3.5-flash-lite"  # "" = AX only
    live_silence_ms: int = 300  # end-of-speech silence before the live model answers

    # voice / Skyfall Live Voice
    voice_mode: str = "off"  # "ptt" | "hands_free" | "dictate_to_chat" | "off"
    voice_stt: str = "local:cohere-nano"
    voice_tts: str = "off"  # "off" | "local:<backend>[:<arg>]" | registered plugin name
    voice_lang: str = "de"
    voice_tts_voice: str = ""
    voice_tts_cmd: str = ""
    voice_bridge: str = "auto"  # "off" | "auto" | "paseo" | "subscribe" | "http:<loopback>" | "cmd:<template>"
    voice_bridge_target: str = ""  # optional Paseo agent ID or custom bridge target
    voice_backend: str = "claude-haiku"  # "claude-haiku" | "agy-hydrogen" | "pi-fast" | "fastlane-only"
    voice_cli_command: str = ""  # optional custom warm stream-CLI command template
    voice_hotkey: str = "ctrl+shift+space"
    on_voice_complete: str = ""  # optional hook template (never trusted from cwd config)

    # storage
    runs_dir: str = "runs"
    log_sessions: bool = False  # serve: write one JSONL timing log per app session to runs_dir
    data_dir: str = field(default_factory=_default_data_dir)

    key_envs: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KEY_ENVS.items()})
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))

    # ---- secrets (never stored, read from env at call time) ----
    def api_key(self, vendor: str) -> str | None:
        for name in self.key_envs.get(vendor, []):
            value = os.environ.get(name)
            if value:
                return value
        return None

    def api_key_source(self, vendor: str) -> str | None:
        """Name of the env var that supplies the key (never the value)."""
        for name in self.key_envs.get(vendor, []):
            if os.environ.get(name):
                return name
        return None

    def base_url(self, vendor: str) -> str:
        env = os.environ.get(f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL")
        return (env or self.base_urls.get(vendor) or "").rstrip("/")

    def set_key_env(self, vendor: str, env_name: str) -> None:
        envs = self.key_envs.setdefault(vendor, [])
        if env_name in envs:
            envs.remove(env_name)
        envs.insert(0, env_name)

    def public_dict(self) -> dict[str, Any]:
        """Config for logs. Contains env var names only, never values."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


_VOICE_SECTION_ALIASES: dict[str, str] = {
    "mode": "voice_mode",
    "voice_mode": "voice_mode",
    "stt": "voice_stt",
    "voice_stt": "voice_stt",
    "backend": "voice_backend",
    "voice_backend": "voice_backend",
    "cli_command": "voice_cli_command",
    "command": "voice_cli_command",
    "voice_cli_command": "voice_cli_command",
    "hotkey": "voice_hotkey",
    "voice_hotkey": "voice_hotkey",
    "on_complete": "on_voice_complete",
    "hook": "on_voice_complete",
    "on_voice_complete": "on_voice_complete",
    "tts": "voice_tts",
    "voice_tts": "voice_tts",
    "lang": "voice_lang",
    "language": "voice_lang",
    "voice_lang": "voice_lang",
    "tts_voice": "voice_tts_voice",
    "voice_tts_voice": "voice_tts_voice",
    "tts_cmd": "voice_tts_cmd",
    "voice_tts_cmd": "voice_tts_cmd",
    "bridge": "voice_bridge",
    "voice_bridge": "voice_bridge",
    "bridge_target": "voice_bridge_target",
    "voice_bridge_target": "voice_bridge_target",
}


def _apply(cfg: Config, data: dict[str, Any]) -> None:
    names = {f.name for f in fields(cfg)}
    for key, value in data.items():
        key = key.replace("-", "_")
        if key == "keys" and isinstance(value, dict):
            for vendor, env_name in value.items():
                cfg.set_key_env(vendor, str(env_name))
        elif key == "base_urls" and isinstance(value, dict):
            cfg.base_urls.update({k: str(v) for k, v in value.items()})
        elif key == "voice" and isinstance(value, dict):
            for raw_key, raw_value in value.items():
                field_name = _VOICE_SECTION_ALIASES.get(str(raw_key).replace("-", "_").lower())
                if field_name is not None:
                    setattr(cfg, field_name, raw_value)
        elif key in names:
            setattr(cfg, key, value)


def _coerce(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [p for p in raw.split(",") if p]
    return raw


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    explicit = path is not None
    paths = [Path(path)] if explicit else [Path(p) for p in CONFIG_PATHS]
    for p in paths:
        if p.is_file():
            with p.open("rb") as fh:
                data = tomllib.load(fh)
            if not explicit and _is_untrusted_cwd_config(p):
                blocked = [str(k) for k in data if _is_cwd_untrusted_key(str(k))]
                if blocked:
                    logger.warning(
                        "Ignoring untrusted key(s) %s in working-directory config %s "
                        "(use --config or the user config to set them)",
                        ", ".join(sorted(blocked)),
                        p,
                    )
                data = {k: v for k, v in data.items() if not _is_cwd_untrusted_key(str(k))}
            _apply(cfg, data)
    for f in fields(cfg):
        raw = os.environ.get(f"FREEFALL_{f.name.upper()}")
        if raw is not None and not isinstance(getattr(cfg, f.name), dict):
            setattr(cfg, f.name, _coerce(getattr(cfg, f.name), raw))
    for env, name in FREEFALL_ENVS.items():
        if os.environ.get(env):
            setattr(cfg, name, _coerce(getattr(cfg, name), os.environ[env]))
    if overrides:
        _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
    return cfg


def split_spec(spec: str) -> tuple[str, str]:
    """"openrouter:google/gemini-2.5-flash" -> ("openrouter", "google/gemini-2.5-flash")."""
    vendor, sep, rest = spec.partition(":")
    if not sep:
        return vendor.strip().lower(), ""
    return vendor.strip().lower(), rest.strip()
