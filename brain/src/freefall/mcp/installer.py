"""Install Freefall as an MCP server in local coding-agent configs.

Renderers update only the ``freefall`` entry and preserve unrelated settings,
comments, providers and MCP servers. Existing files are backed up to
``<file>.bak`` before an atomic replace; dry runs never write or create backups.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

CLIENTS = ("claude", "codex", "cursor", "opencode", "project")
APPROVAL_MODES = ("auto", "per-task", "per-action")

_BASE_ENV: dict[str, str] = {
    "FREEFALL_DECIDER": "local",
    "FREEFALL_POINTER": "auto",
}
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class InstallerError(ValueError):
    """A user-facing installation or configuration error."""


@dataclass(frozen=True)
class InstallOptions:
    approval_mode: str | None = None
    microplanner_url: str | None = None
    ground_url: str | None = None
    tts: str | None = None
    lang: str | None = None


@dataclass(frozen=True)
class InstallResult:
    client: str
    path: Path
    existed: bool
    changed: bool
    dry_run: bool
    content: str
    snippet: str
    backup_path: Path | None = None


def resolve_freefall_command() -> str:
    """Resolve the installed Freefall launcher without hardcoding a path."""
    found = shutil.which("freefall")
    if found:
        return found
    executable = "freefall.exe" if os.name == "nt" else "freefall"
    return str(Path(sys.executable).with_name(executable))


def default_client_path(
    client: str,
    *,
    home: Path | str | None = None,
    cwd: Path | str | None = None,
) -> Path:
    """Return the default config path for one supported client."""
    client = client.strip().lower()
    if client not in CLIENTS:
        raise InstallerError(
            f"unknown client {client!r}; expected one of: {', '.join(CLIENTS)}"
        )
    home_path = Path.home() if home is None else Path(home)
    if client == "claude":
        return home_path / ".claude.json"
    if client == "codex":
        return home_path / ".codex" / "config.toml"
    if client == "cursor":
        return home_path / ".cursor" / "mcp.json"
    if client == "opencode":
        return home_path / ".config" / "opencode" / "opencode.json"
    base = Path.cwd() if cwd is None else Path(cwd)
    return base / ".mcp.json"


def _clean_optional(flag: str, value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        raise InstallerError(f"{flag} requires a non-empty value")
    return cleaned


def build_env(options: InstallOptions | None = None) -> dict[str, str]:
    """Build the non-secret Freefall MCP environment variables."""
    options = options or InstallOptions()
    env = dict(_BASE_ENV)

    approval_mode = _clean_optional("--approval-mode", options.approval_mode)
    if approval_mode is not None:
        approval_mode = approval_mode.lower()
        if approval_mode not in APPROVAL_MODES:
            raise InstallerError(
                f"invalid approval mode {approval_mode!r}; expected one of: "
                f"{', '.join(APPROVAL_MODES)}"
            )
        env["FREEFALL_APPROVAL_MODE"] = approval_mode

    optional = (
        ("FREEFALL_MICROPLANNER_URL", "--microplanner-url", options.microplanner_url),
        ("FREEFALL_GROUND_URL", "--ground-url", options.ground_url),
        ("FREEFALL_TTS", "--tts", options.tts),
        ("FREEFALL_VOICE_LANG", "--lang", options.lang),
    )
    for env_name, flag, value in optional:
        cleaned = _clean_optional(flag, value)
        if cleaned is not None:
            env[env_name] = cleaned
    return env


def build_json_entry(command: str, env: Mapping[str, str]) -> dict[str, object]:
    """Build the ``mcpServers.freefall`` JSON object."""
    return {"command": command, "args": ["mcp"], "env": dict(env)}


def _toml_string(value: str) -> str:
    parts = ['"']
    for char in value:
        if char == "\\":
            parts.append("\\\\")
        elif char == '"':
            parts.append('\\"')
        elif char == "\b":
            parts.append("\\b")
        elif char == "\t":
            parts.append("\\t")
        elif char == "\n":
            parts.append("\\n")
        elif char == "\f":
            parts.append("\\f")
        elif char == "\r":
            parts.append("\\r")
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            parts.append(f"\\u{ord(char):04X}")
        else:
            parts.append(char)
    parts.append('"')
    return "".join(parts)


def _toml_key(key: str) -> str:
    return key if _TOML_BARE_KEY_RE.match(key) else _toml_string(key)


def build_toml_block(
    command: str,
    env: Mapping[str, str],
    *,
    newline: str = "\n",
) -> str:
    """Render the Codex ``[mcp_servers.freefall]`` tables."""
    lines = [
        "[mcp_servers.freefall]",
        f"command = {_toml_string(command)}",
        'args = ["mcp"]',
        "",
        "[mcp_servers.freefall.env]",
    ]
    for key, value in env.items():
        lines.append(f"{_toml_key(str(key))} = {_toml_string(str(value))}")
    return newline.join(lines) + newline


def _parse_toml_header(line: str) -> tuple[bool, tuple[str, ...]] | None:
    """Parse a TOML table header line into (is_array, dotted_key)."""
    stripped = line.strip()
    if not stripped.startswith("["):
        return None
    is_array = stripped.startswith("[[")
    index = 2 if is_array else 1
    length = len(stripped)
    segments: list[str] = []

    while index < length:
        while index < length and stripped[index] in " \t":
            index += 1
        if is_array:
            if stripped.startswith("]]", index):
                index += 2
                break
        elif index < length and stripped[index] == "]":
            index += 1
            break
        if index >= length:
            return None

        if stripped[index] in ('"', "'"):
            quote = stripped[index]
            index += 1
            chars: list[str] = []
            while index < length:
                char = stripped[index]
                if quote == '"' and char == "\\" and index + 1 < length:
                    chars.append(char)
                    chars.append(stripped[index + 1])
                    index += 2
                    continue
                if char == quote:
                    index += 1
                    break
                chars.append(char)
                index += 1
            else:
                return None
            segment = "".join(chars)
        else:
            start = index
            while index < length and stripped[index] not in ".] \t":
                index += 1
            segment = stripped[start:index]
            if not segment:
                return None
        segments.append(segment)

        while index < length and stripped[index] in " \t":
            index += 1
        if index < length and stripped[index] == ".":
            index += 1
            continue
        if is_array:
            if stripped.startswith("]]", index):
                index += 2
                break
        elif index < length and stripped[index] == "]":
            index += 1
            break
        return None
    else:
        return None

    rest = stripped[index:].strip()
    if rest and not rest.startswith("#"):
        return None
    if not segments:
        return None
    return is_array, tuple(segments)


def render_json_config(
    existing_text: str | None,
    entry: Mapping[str, object],
) -> str:
    """Update ``mcpServers.freefall`` in a JSON config, preserving all else."""
    if existing_text is None or not existing_text.strip():
        data: dict[str, object] = {}
    else:
        try:
            loaded = json.loads(existing_text)
        except json.JSONDecodeError as exc:
            raise InstallerError(f"existing config is not valid JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise InstallerError("existing config must be a JSON object")
        data = loaded

    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
        data["mcpServers"] = servers
    elif not isinstance(servers, dict):
        raise InstallerError("existing config 'mcpServers' must be a JSON object")
    servers["freefall"] = dict(entry)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def render_toml_config(
    existing_text: str | None,
    command: str,
    env: Mapping[str, str],
) -> str:
    """Replace only Freefall's TOML tables, preserving all other text/comments."""
    newline = "\r\n" if existing_text and "\r\n" in existing_text else "\n"
    block = build_toml_block(command, env, newline=newline)
    if not existing_text or not existing_text.strip():
        rendered = block
    else:
        target_keys = {
            ("mcp_servers", "freefall"),
            ("mcp_servers", "freefall", "env"),
        }
        kept: list[str] = []
        skipping = False
        for line in existing_text.splitlines(keepends=True):
            header = _parse_toml_header(line)
            if header is not None:
                is_array, key = header
                skipping = not is_array and key in target_keys
            if skipping:
                # Keep comments and spacing outside the managed key/value lines.
                if line.lstrip().startswith("#") or not line.strip():
                    kept.append(line)
                continue
            kept.append(line)
        kept_text = "".join(kept).rstrip("\r\n")
        if kept_text:
            rendered = kept_text + newline + newline + block
        else:
            rendered = block
    try:
        tomllib.loads(rendered)
    except tomllib.TOMLDecodeError as exc:
        raise InstallerError(f"generated Codex config is not valid TOML: {exc}") from exc
    return rendered


def build_opencode_entry(command: str, env: Mapping[str, str]) -> dict[str, object]:
    """Build the ``mcp.freefall`` JSON object for OpenCode."""
    return {"type": "local", "command": [command, "mcp"], "environment": dict(env)}


def render_opencode_config(
    existing_text: str | None,
    entry: Mapping[str, object],
) -> str:
    """Update ``mcp.freefall`` in an OpenCode JSON config, preserving all else."""
    if existing_text is None or not existing_text.strip():
        data: dict[str, object] = {}
    else:
        try:
            loaded = json.loads(existing_text)
        except json.JSONDecodeError as exc:
            raise InstallerError(f"existing config is not valid JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise InstallerError("existing config must be a JSON object")
        data = loaded

    servers = data.get("mcp")
    if servers is None:
        servers = {}
        data["mcp"] = servers
    elif not isinstance(servers, dict):
        raise InstallerError("existing config 'mcp' must be a JSON object")
    servers["freefall"] = dict(entry)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def render_client_config(
    client: str,
    existing_text: str | None,
    command: str,
    env: Mapping[str, str],
) -> tuple[str, str]:
    """Return (rendered_file, planned_freefall_snippet) for a client."""
    if client == "codex":
        content = render_toml_config(existing_text, command, env)
        newline = "\r\n" if existing_text and "\r\n" in existing_text else "\n"
        snippet = build_toml_block(command, env, newline=newline)
        return content, snippet
    if client == "opencode":
        entry = build_opencode_entry(command, env)
        content = render_opencode_config(existing_text, entry)
        snippet = json.dumps({"mcp": {"freefall": entry}}, indent=2, ensure_ascii=False) + "\n"
        return content, snippet
    entry = build_json_entry(command, env)
    content = render_json_config(existing_text, entry)
    snippet = json.dumps({"mcpServers": {"freefall": entry}}, indent=2, ensure_ascii=False) + "\n"
    return content, snippet


def _read_existing(path: Path) -> str | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise InstallerError(f"config path is not a file: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise InstallerError(f"cannot read {path}: {exc}") from exc


def _atomic_write(path: Path, content: str) -> None:
    payload = content.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        handle = os.fdopen(fd, "wb")
        fd = -1
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            try:
                shutil.copymode(path, tmp_path)
            except OSError:
                pass
        os.replace(tmp_path, path)
    except BaseException:
        if fd != -1:
            os.close(fd)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def plan_install(
    client: str = "all",
    *,
    target_path: str | Path | None = None,
    options: InstallOptions | None = None,
    command: str | None = None,
    dry_run: bool = False,
) -> list[InstallResult]:
    """Validate inputs and render one or more install plans without writing."""
    client_key = client.strip().lower()
    if client_key == "all":
        if target_path is not None:
            raise InstallerError("--target-path requires a single --client, not 'all'")
        clients: tuple[str, ...] = CLIENTS
    elif client_key in CLIENTS:
        clients = (client_key,)
    else:
        expected = ", ".join((*CLIENTS, "all"))
        raise InstallerError(f"unknown client {client!r}; expected one of: {expected}")

    resolved_command = command or resolve_freefall_command()
    env = build_env(options)
    results: list[InstallResult] = []
    for name in clients:
        if target_path is not None:
            path = Path(target_path).expanduser()
        else:
            path = default_client_path(name)
        existing = _read_existing(path)
        content, snippet = render_client_config(name, existing, resolved_command, env)
        changed = existing is None or content != existing
        results.append(
            InstallResult(
                client=name,
                path=path,
                existed=existing is not None,
                changed=changed,
                dry_run=dry_run,
                content=content,
                snippet=snippet,
            )
        )
    return results


def _apply_plan(result: InstallResult) -> InstallResult:
    if not result.changed:
        return result
    path = result.path
    backup_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if result.existed:
            backup_path = path.with_name(path.name + ".bak")
            shutil.copy2(path, backup_path)
        _atomic_write(path, result.content)
    except OSError as exc:
        raise InstallerError(f"failed to write {path}: {exc}") from exc
    return replace(result, backup_path=backup_path)


def install_mcp(
    client: str = "all",
    *,
    target_path: str | Path | None = None,
    options: InstallOptions | None = None,
    command: str | None = None,
    dry_run: bool = False,
) -> list[InstallResult]:
    """Plan and (unless dry-run) atomically apply Freefall MCP installs."""
    plans = plan_install(
        client,
        target_path=target_path,
        options=options,
        command=command,
        dry_run=dry_run,
    )
    if dry_run:
        return plans
    return [_apply_plan(plan) for plan in plans]
