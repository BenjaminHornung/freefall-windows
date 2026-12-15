from contextlib import contextmanager

import httpx
import pytest

from interfaces.tests.fakes import FAST, FakeDesktop, FakeStream, open_rig
from vla_client import session as endpoint
from vla_client.screen import PixelFrameSource
from vla_client.session import HostedApi, HostedApiEndpoint, ThinSession
from vla_protocol import Platform


@pytest.fixture(autouse=True)
def quick_waits(monkeypatch):
    monkeypatch.setattr(endpoint, "WAIT_FLOOR_S", 0.01)
    monkeypatch.setattr(endpoint, "RETRY", FAST)


@pytest.fixture
def api():
    def make(handler) -> HostedApi:
        return HostedApi("http://api.test/", "the-key", httpx.MockTransport(handler))

    return make


@pytest.fixture
def session_on():
    opened: list[ThinSession] = []

    def make(hosted, desktop=None, stream=None, model=None) -> ThinSession:
        session = ThinSession(
            HostedApiEndpoint(hosted.api(), model),
            desktop or FakeDesktop(),
            PixelFrameSource(stream or FakeStream()),
            Platform.MACOS,
            "0.1.0",
        )
        opened.append(session)
        return session

    yield make
    for session in opened:
        session.close()


@pytest.fixture
def rig(monkeypatch):
    @contextmanager
    def start(**kwargs):
        with open_rig(monkeypatch, **kwargs) as opened:
            yield opened

    return start
