"""Cross-platform local control IPC for freefall serve <-> freefall mcp.

POSIX uses an owner-only Unix domain socket (~/.freefall/control-<port>.sock).
Windows uses an authenticated loopback TCP socket on 127.0.0.1 with an ephemeral
port and a 256-bit per-instance bearer token stored atomically in a JSON file.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any


def is_windows_ipc() -> bool:
    return os.name == "nt" or not hasattr(asyncio, "start_unix_server")


def default_windows_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if base:
        return Path(base) / "freefall"
    return Path.home() / ".freefall"


def control_path_for(port: int, data_dir: str | Path | None = None) -> Path:
    if not is_windows_ipc():
        directory = Path.home() / ".freefall"
        directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("~/.freefall must be private (0700)")
        return directory / f"control-{port}.sock"
    directory = Path(data_dir) if data_dir else default_windows_data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"control-{port}.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


@asynccontextmanager
async def start_control_server(handler, path: str | Path, *, force_loopback: bool = False):
    """Serve local control requests over Unix socket (POSIX) or auth loopback (Windows)."""
    p = Path(path)
    if not force_loopback and not is_windows_ipc():
        server = await asyncio.start_unix_server(handler, p)
        async with server:
            yield p
        return

    token = secrets.token_hex(32)

    async def auth_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), 5)
            req = json.loads(raw)
            offered = req.pop("token", None) if isinstance(req, dict) else None
            if not isinstance(offered, str) or not hmac.compare_digest(offered, token):
                writer.write(json.dumps({"error": "unauthorized control request"}).encode() + b"\n")
                await writer.drain()
                writer.close()
                return
        except Exception:
            try:
                writer.write(json.dumps({"error": "control request failed"}).encode() + b"\n")
                await writer.drain()
            finally:
                writer.close()
            return

        # Replay validated request bytes (without token) to the standard hub handler.
        replay_reader = asyncio.StreamReader(limit=16 << 20)
        replay_reader.feed_data(json.dumps(req).encode() + b"\n")
        replay_reader.feed_eof()
        await handler(replay_reader, writer)

    server = await asyncio.start_server(auth_handler, "127.0.0.1", 0, limit=16 << 20)
    bound_port = server.sockets[0].getsockname()[1]
    _atomic_write_json(
        p,
        {
            "host": "127.0.0.1",
            "port": bound_port,
            "token": token,
            "pid": os.getpid(),
        },
    )
    try:
        async with server:
            yield p
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


async def open_control_connection(
    path: str | Path, *, force_loopback: bool = False
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, str | None]:
    """Connect to the control server, returning (reader, writer, optional_token)."""
    p = Path(path)
    if not force_loopback and not is_windows_ipc():
        reader, writer = await asyncio.open_unix_connection(p, limit=16 << 20)
        return reader, writer, None

    raw = p.read_text(encoding="utf-8")
    info = json.loads(raw)
    host = str(info["host"])
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("refusing non-loopback control endpoint")
    port = int(info["port"])
    token = str(info["token"])
    reader, writer = await asyncio.open_connection(host, port, limit=16 << 20)
    return reader, writer, token
