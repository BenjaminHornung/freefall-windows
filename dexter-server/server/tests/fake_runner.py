import asyncio
import threading

import numpy as np

from dexter_server.runner import Fire, FireResult
from tests.support import CHECKPOINT, SERVED

HOLD_POLL_S = 0.01


class FakeRunner:
    def __init__(self, *, checkpoint=CHECKPOINT, served=SERVED):
        self.checkpoint, self.served = checkpoint, served
        self.fires: list[Fire] = []
        self.failure: str | None = None
        self.chunk_size = checkpoint.chunk_size
        self.delay_s = 0.0
        self.task_status: tuple[float, float, float] = (0.05, 0.95, 0.0)
        self.go = threading.Event()
        self.go.set()

    async def fire(self, fire: Fire) -> FireResult:
        self.fires.append(fire)
        while not self.go.is_set():
            await asyncio.sleep(HOLD_POLL_S)
        await asyncio.sleep(self.delay_s)
        if self.failure is not None:
            raise RuntimeError(self.failure)
        actions = np.full(
            (self.chunk_size, self.checkpoint.action_dim),
            len(self.fires),
            dtype=np.float32,
        )
        return FireResult(actions, (0.5, 0.25), self.task_status)

    def stop(self) -> None:
        self.go.set()
