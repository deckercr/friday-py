"""Background worker: closes idle conversations and embeds newly archived
messages. The database is the work queue, so a crash or an embedding-server
outage just leaves rows unembedded until the next pass."""
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from app.memory.archive import IDLE_SECONDS
from app.memory.store import Store

logger = logging.getLogger(__name__)


class EmbedWorker:
    def __init__(
        self,
        store: Store,
        embedder,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        idle_seconds: int = IDLE_SECONDS,
        batch_size: int = 16,
        idle_poll_s: float = 2.0,
        max_backoff_s: float = 60.0,
    ):
        self._store = store
        self._embedder = embedder
        self._clock = clock
        self._idle_seconds = idle_seconds
        self._batch_size = batch_size
        self._idle_poll_s = idle_poll_s
        self._max_backoff_s = max_backoff_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> int:
        """One pass: close idle conversations, then embed one batch. Returns the
        number embedded. EmbeddingUnavailable propagates to the caller."""
        self._store.close_idle(self._clock() - timedelta(seconds=self._idle_seconds))
        rows = self._store.unembedded_messages(self._batch_size)
        if not rows:
            return 0
        vectors = self._embedder.embed([content for _, content in rows])
        self._store.set_embeddings(
            [(message_id, vector) for (message_id, _), vector in zip(rows, vectors)],
            self._embedder.model,
        )
        return len(rows)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="embed-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                embedded = self.run_once()
                backoff = 1.0
                delay = 0.0 if embedded >= self._batch_size else self._idle_poll_s
            except Exception:
                logger.exception("Embed worker pass failed; retrying in %.0fs", backoff)
                delay = backoff
                backoff = min(backoff * 2, self._max_backoff_s)
            self._stop.wait(delay)
