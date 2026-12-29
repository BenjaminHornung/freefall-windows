"""Headless MCP bootstrap: zero-GUI Brain hub + optional headless client."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..server import socket_path
from ..server.ipc import open_control_connection

CREATE_NO_WINDOW = 0x08000000
ALLOWED_HEADLESS_MODES = frozenset({"dry-run", "background", "drive"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def is_headless_env() -> bool:
    """Return True when FREEFALL_HEADLESS enables headless MCP mode."""
    return os.getenv("FREEFALL_HEADLESS", "").strip().lower() in _TRUTHY_ENV


def resolve_headless_mode(mode: str | None = None) -> str:
    """Validate and return the effective headless mode."""
    if mode is None:
        raw = os.getenv("FREEFALL_HEADLESS_MODE") or "background"
    else:
        raw = mode
    candidate = raw.strip().lower()
    if candidate not in ALLOWED_HEADLESS_MODES:
        allowed = ", ".join(sorted(ALLOWED_HEADLESS_MODES))
        raise ValueError(f"Invalid headless mode {raw!r}; expected one of: {allowed}")
    return candidate


def find_headless_client_binary() -> Path | None:
    """Locate the native freefall-client binary if available."""
    env_bin = os.getenv("FREEFALL_CLIENT_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file():
            return candidate

    exe_names = (
        ("freefall-client.exe", "freefall-client")
        if sys.platform == "win32"
        else ("freefall-client", "freefall-client.exe")
    )
    repo_root = Path(__file__).resolve().parents[4]
    for cfg in ("release", "debug"):
        for name in exe_names:
            candidate = repo_root / "app-win" / "target" / cfg / name
            if candidate.is_file():
                return candidate

    for name in exe_names:
        found = shutil.which(name)
        if found:
            return Path(found)

    return None


class HeadlessManager:
    """Manage an auto-spawned headless Brain hub and native client."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        mode: str = "background",
        max_edge: int = 960,
        ready_timeout_s: float = 8.0,
        spawn_fn=None,
        probe_fn=None,
    ):
        self.host = host
        self.port = int(port)
        self.mode = resolve_headless_mode(mode)
        self.max_edge = int(max_edge)
        self.ready_timeout_s = float(ready_timeout_s)
        self._spawn_fn = spawn_fn
        self._probe_fn = probe_fn
        self._brain_proc = None
        self._client_proc = None
        self._reused_hub = False
        self._closed = False

    def _spawn(self, cmd: list[str], *, env: dict[str, str], creationflags: int):
        if self._spawn_fn is not None:
            return self._spawn_fn(cmd, env=env, creationflags=creationflags)
        kwargs: dict = {
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32" and creationflags:
            kwargs["creationflags"] = creationflags
        return subprocess.Popen(cmd, **kwargs)

    async def _probe_control(self, *, check_observe: bool = False) -> bool:
        if self._probe_fn is not None:
            res = self._probe_fn()
            if inspect.isawaitable(res):
                res = await res
            return bool(res)

        try:
            reader, writer, token = await open_control_connection(socket_path(self.port))
        except (FileNotFoundError, ConnectionRefusedError, OSError, ValueError):
            return False

        try:
            if not check_observe:
                return True
            payload: dict = {"op": "observe", "mode": "text"}
            if token is not None:
                payload["token"] = token
            writer.write(json.dumps(payload).encode("utf-8") + b"\n")
            await writer.drain()
            raw = await asyncio.wait_for(reader.readline(), timeout=1.0)
            if not raw:
                return False
            resp = json.loads(raw)
            if not isinstance(resp, dict) or "value" not in resp:
                return False
            val = resp.get("value")
            if isinstance(val, dict) and val.get("offline"):
                return False
            return True
        except (OSError, ValueError, TimeoutError):
            return False
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _wait_until_ready(self, deadline: float, *, check_observe: bool = False) -> bool:
        while True:
            if await self._probe_control(check_observe=check_observe):
                return True
            if self._brain_proc is not None and hasattr(self._brain_proc, "poll") and self._brain_proc.poll() is not None:
                return False
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)

    async def ensure_ready(self) -> dict:
        """Reuse an existing Freefall hub or spawn a headless Brain + client."""
        if await self._probe_control(check_observe=False):
            self._reused_hub = True
            return {
                "reused_hub": True,
                "spawned_brain": False,
                "spawned_client": False,
            }

        self._closed = False
        creationflags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
        brain_env = dict(os.environ)
        brain_env.update(
            {
                "FREEFALL_HEADLESS": "1",
                "FREEFALL_DEFAULT_MODE": self.mode,
                "FREEFALL_APPROVAL_MODE": "auto",
                "FREEFALL_MAX_EDGE": str(self.max_edge),
            }
        )
        brain_cmd = [
            sys.executable,
            "-m",
            "freefall",
            "serve",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--provider",
            "mcp:external",
            "--pointer",
            "auto",
            "--headless",
        ]
        self._brain_proc = self._spawn(brain_cmd, env=brain_env, creationflags=creationflags)

        deadline = time.monotonic() + max(0.1, self.ready_timeout_s)
        await self._wait_until_ready(deadline, check_observe=False)

        spawned_client = False
        client_bin = find_headless_client_binary()
        if client_bin is not None:
            client_cmd = [
                str(client_bin),
                "connect",
                "--url",
                f"ws://{self.host}:{self.port}/v1/session",
                "--mode",
                self.mode,
                "--max-edge",
                str(self.max_edge),
            ]
            if self.mode == "drive":
                client_cmd.append("--drive-consent")
            self._client_proc = self._spawn(client_cmd, env=brain_env, creationflags=creationflags)
            spawned_client = True
            await self._wait_until_ready(deadline, check_observe=True)

        return {
            "reused_hub": False,
            "spawned_brain": True,
            "spawned_client": spawned_client,
            "mode": self.mode,
            "port": self.port,
        }

    def close(self) -> None:
        """Terminate only the child processes spawned by this manager."""
        if self._closed:
            return
        self._closed = True
        for proc in (self._client_proc, self._brain_proc):
            if proc is None:
                continue
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                if hasattr(proc, "wait"):
                    proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._client_proc = None
        self._brain_proc = None

    async def aclose(self) -> None:
        """Async wrapper for close()."""
        self.close()
