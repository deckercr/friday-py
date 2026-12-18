"""Tracks live conversation turns so background work can step aside for them."""
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class TurnActivity:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._active = 0
        self._last_end: float | None = None

    @contextmanager
    def turn(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1
                self._last_end = self._clock()

    def busy(self) -> bool:
        with self._lock:
            return self._active > 0

    def quiet_for(self, seconds: float) -> bool:
        with self._lock:
            if self._active > 0:
                return False
            if self._last_end is None:
                return True
            return self._clock() - self._last_end >= seconds
