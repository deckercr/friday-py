"""Keeps the box's next request back while the user talks to Friday."""
import asyncio
import time

HOLD_SECONDS = 30.0  # renewed by the backend while it lasts, so a dead backend holds nothing for long


class Hold:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._until = 0.0
        self._released = asyncio.Event()

    def hold(self, seconds: float = HOLD_SECONDS) -> None:
        self._until = self._clock() + seconds

    def release(self) -> None:
        self._until = 0.0
        self._released.set()

    async def wait(self) -> None:
        while (left := self._until - self._clock()) > 0:
            self._released.clear()
            try:
                await asyncio.wait_for(self._released.wait(), left)
            except TimeoutError:
                pass  # it may have been renewed meanwhile
