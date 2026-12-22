"""Shared test isolation."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolated_data_dir(monkeypatch, tmp_path_factory):
    """Keep tests away from the developer's real EchoPath macros, tasks and hub files."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path_factory.mktemp("localappdata")))
