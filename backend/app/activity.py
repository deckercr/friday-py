"""Tracks live conversation turns so background work can step aside for them."""
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class TurnActivity:
    def __init__(self, clock: Callable[[], float] = time.monotonic, box=None):
        """`box` (qwen.HoldBox) is told when the user speaks and when turns run."""
        self._clock = clock
        self._box = box
        self._lock = threading.Lock()
        self._active = 0
        self._last_end: float | None = None

    def heard(self) -> None:
        """The user began to speak; the turn itself comes when they are done."""
        if self._box is not None:
            self._box.heard()

    @contextmanager
    def turn(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
        if self._box is not None:
            self._box.start()
        try:
            yield
        finally:
            if self._box is not None:
                self._box.stop()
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
