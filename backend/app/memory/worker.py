"""Background worker: closes idle conversations and embeds newly archived
messages. The database is the work queue, so a crash or an embedding-server
outage just leaves rows unembedded until the next pass.

A message that can never be embedded (no text, or text the server rejects, or a
vector the database refuses) is marked embed_failed_at and skipped, so it cannot
hold up the messages after it."""
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import psycopg

from app.memory.archive import IDLE_SECONDS
from app.memory.embedder import EmbeddingRejected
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
        """One pass: close idle conversations, then embed one batch of
        messages and one of facts. Returns the number of rows taken off the
        queues (embedded or marked failed).

        A plain EmbeddingUnavailable (server unreachable, timeout, 5xx) propagates
        and marks nothing, so the whole batch is retried on a later pass."""
        self._store.close_idle(self._clock() - timedelta(seconds=self._idle_seconds))
        self._store.purge_unknown(self._clock() - timedelta(days=7))
        return self._embed_batch("messages") + self._embed_batch("memories")

    def _embed_batch(self, table: str) -> int:
        rows = self._store.unembedded_messages(self._batch_size, table=table)
        if not rows:
            return 0
        blank = [row_id for row_id, content in rows if not (content or "").strip()]
        if blank:
            # llama-server rejects empty input; an all-code reply is archived as "".
            logger.info("Not embedding %d %s row(s) with no text: %s", len(blank), table, blank)
            self._store.mark_embed_failed(blank, table=table)
        rows = [(row_id, content) for row_id, content in rows if row_id not in blank]
        if not rows:
            return len(blank)
        try:
            vectors = self._embedder.embed([content for _, content in rows])
        except EmbeddingRejected as exc:
            logger.warning("Embedding batch rejected (%s); retrying one row at a time", exc)
            for row_id, content in rows:
                self._embed_one(table, row_id, content)
            return len(blank) + len(rows)
        embedded = [(row_id, vector) for (row_id, _), vector in zip(rows, vectors)]
        try:
            self._store.set_embeddings(embedded, self._embedder.model, table=table)
        except psycopg.DataError as exc:
            logger.warning("Database refused a vector batch (%s); storing one at a time", exc)
            for row_id, vector in embedded:
                self._store_one(table, row_id, vector)
        return len(blank) + len(rows)

    def _embed_one(self, table: str, row_id: int, content: str) -> None:
        try:
            [vector] = self._embedder.embed([content])
        except EmbeddingRejected as exc:
            self._mark_failed(table, row_id, exc)
            return
        self._store_one(table, row_id, vector)

    def _store_one(self, table: str, row_id: int, vector: list[float]) -> None:
        try:
            self._store.set_embeddings([(row_id, vector)], self._embedder.model, table=table)
        except psycopg.DataError as exc:
            self._mark_failed(table, row_id, exc)

    def _mark_failed(self, table: str, row_id: int, exc: Exception) -> None:
        logger.warning("%s row %s cannot be embedded (%s); skipping it from now on", table, row_id, exc)
        self._store.mark_embed_failed([row_id], table=table)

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
