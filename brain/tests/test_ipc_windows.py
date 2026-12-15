"""Tests for cross-platform authenticated loopback control IPC."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from freefall.server.ipc import open_control_connection, start_control_server


def test_loopback_ipc_roundtrip_and_auth(tmp_path):
    ctrl_file = Path(tmp_path) / "control-8765.json"

    async def handler(reader, writer):
        req = json.loads(await reader.readline())
        writer.write(json.dumps({"value": {"echo": req}}).encode() + b"\n")
        await writer.drain()
        writer.close()

    async def run():
        async with start_control_server(handler, ctrl_file, force_loopback=True):
            assert ctrl_file.is_file()
            info = json.loads(ctrl_file.read_text(encoding="utf-8"))
            assert info["host"] == "127.0.0.1" and info["port"] > 0 and len(info["token"]) == 64

            # Valid authenticated client
            reader, writer, token = await open_control_connection(ctrl_file, force_loopback=True)
            assert token == info["token"]
            writer.write(json.dumps({"op": "tasks", "token": token}).encode() + b"\n")
            await writer.drain()
            resp = json.loads(await reader.readline())
            writer.close()
            assert resp == {"value": {"echo": {"op": "tasks"}}}

            # Wrong token rejected
            bad_reader, bad_writer = await asyncio.open_connection(info["host"], info["port"])
            bad_writer.write(json.dumps({"op": "tasks", "token": "wrong"}).encode() + b"\n")
            await bad_writer.drain()
            bad_resp = json.loads(await bad_reader.readline())
            bad_writer.close()
            assert "unauthorized" in bad_resp["error"]

        assert not ctrl_file.exists()

    asyncio.run(run())
