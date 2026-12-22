"""Shared test isolation."""
from __future__ import annotations

import pytest

from freefall.capture.capturer import stop_active_capturers


@pytest.fixture(autouse=True)
def isolated_data_dir(monkeypatch, tmp_path_factory):
    """Keep tests away from the developer's real EchoPath macros, tasks, hub, and Paseo sessions."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path_factory.mktemp("localappdata")))
    monkeypatch.delenv("PASEO_AGENT_ID", raising=False)
    monkeypatch.delenv("FREEFALL_VOICE_BRIDGE", raising=False)
    monkeypatch.delenv("FREEFALL_VOICE_BRIDGE_TARGET", raising=False)
    yield
    stop_active_capturers()
