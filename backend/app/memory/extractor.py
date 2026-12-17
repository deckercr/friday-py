"""Background worker: reads ended conversations a window at a time, asks the
model which facts to remember, checks its answer and stores the result. It runs
only when no live turn is happening and steps aside the moment one starts."""
import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg_pool import PoolTimeout

from app.llm import LlmInterrupted, LlmUnavailable
from app.memory.embedder import EmbeddingRejected, EmbeddingUnavailable
from app.memory.extraction import (
    CONVERSATION_FACT_LIMIT,
    EXTRACT_MAX_TOKENS,
    EXTRACTION_SYSTEM_PROMPT,
    RELATED_FACT_LIMIT,
    RELATED_MIN_SIMILARITY,
    WINDOW_EXCHANGES,
    AddOp,
    ExtractionOutputInvalid,
    UpdateOp,
    build_request,
    friday_update_allowed,
    normalize,
    parse_operations,
    reply_names,
    resolve_add,
)
from app.memory.recall import CORE_LIMIT
from app.memory.store import FactUpdate, Store
from app.memory.visibility import visible_layers

logger = logging.getLogger(__name__)

QUIET_SECONDS = 5.0
MAX_EXTRACT_ATTEMPTS = 5
OUTAGE_RETRY_SECONDS = 60
INVALID_RETRY_SECONDS = 300  # times the attempt number
EXTRACT_EMBED_TIMEOUT_SECONDS = 10.0
QUERY_MAX_CHARS = 500


class ExtractionWorker:
    def __init__(
        self,
        store: Store,
        embedder,
        llm,
        activity,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        quiet_s: float = QUIET_SECONDS,
        idle_poll_s: float = 10.0,
        max_backoff_s: float = 300.0,
    ):
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._activity = activity
        self._clock = clock
        self._quiet_s = quiet_s
        self._idle_poll_s = idle_poll_s
        self._max_backoff_s = max_backoff_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> bool:
        """Take one step on the oldest waiting conversation. Returns True if it
        did something (applied, deferred, failed or yielded). A database outage
        (OperationalError, PoolTimeout) propagates without counting an attempt;
        any other error counts one, so a conversation that keeps failing is
        given up on instead of blocking the queue."""
        if not self._activity.quiet_for(self._quiet_s):
            return False
        now = self._clock()
        job = self._store.next_conversation_to_extract(now)
        if job is None:
            return False
        try:
            return self._extract(job, now)
        except (psycopg.OperationalError, PoolTimeout):
            raise
        except Exception as exc:
            # The traceback names the error, never the facts or conversation.
            logger.error(
                "Extraction of conversation %d hit %s", job.conversation_id,
                type(exc).__name__, exc_info=True,
            )
            return self._invalid(job.conversation_id, now, f"unexpected {type(exc).__name__}")

    def _extract(self, job, now: datetime) -> bool:
        cid = job.conversation_id
        messages = self._store.conversation_messages(cid, job.extracted_through, 2 * WINDOW_EXCHANGES)
        if not messages:
            self._store.apply_extraction(cid, None, [], [], finished=True)
            logger.info("Conversation %d has nothing left to extract", cid)
            return True
        started = time.monotonic()
        finished = len(messages) < 2 * WINDOW_EXCHANGES
        vis = visible_layers(job.speaker_id)

        user_text = "\n".join(m.content for m in messages if m.role == "user" and m.content.strip())
        query = (user_text or "\n".join(m.content for m in messages)).strip()[:QUERY_MAX_CHARS]
        related = []
        try:
            if query:
                vector = self._embedder.embed_query(query, timeout_s=EXTRACT_EMBED_TIMEOUT_SECONDS)
                related = self._store.search_facts(
                    vector, vis, RELATED_FACT_LIMIT, RELATED_MIN_SIMILARITY
                )
        except EmbeddingRejected as exc:
            # A rejection would repeat on every retry: go on without related facts.
            logger.warning(
                "Extraction of conversation %d continues without related facts, "
                "embedding server rejected the window: %s", cid, exc,
            )
            related = []
        except EmbeddingUnavailable as exc:
            self._store.defer_extraction(cid, now + timedelta(seconds=OUTAGE_RETRY_SECONDS))
            logger.warning("Extraction of conversation %d deferred, embedder unavailable: %s", cid, exc)
            return True
        core = self._store.core_facts(vis, CORE_LIMIT)
        # Earlier windows' facts may not be embedded yet; offer them so they aren't added twice.
        shown = {f.id for f in (*core, *related)}
        related += [
            f for f in self._store.conversation_facts(cid, vis, CONVERSATION_FACT_LIMIT)
            if f.id not in shown
        ]
        people = self._store.list_people()

        request = build_request(job.started_at.astimezone().date(), messages, core, related, people)
        try:
            text = self._llm.complete(
                EXTRACTION_SYSTEM_PROMPT,
                [{"role": "user", "content": request}],
                EXTRACT_MAX_TOKENS,
                should_stop=self._activity.busy,
            )
        except LlmInterrupted:
            logger.info("extraction yielded to a live turn (conversation %d)", cid)
            return True
        except LlmUnavailable as exc:
            self._store.defer_extraction(cid, now + timedelta(seconds=OUTAGE_RETRY_SECONDS))
            logger.warning("Extraction of conversation %d deferred, model unavailable: %s", cid, exc)
            return True

        offered = {f.id: f for f in (*core, *related)}
        try:
            ops = parse_operations(text, set(offered))
        except ExtractionOutputInvalid as exc:
            return self._invalid(cid, now, f"{exc}; output length {len(text)}")

        # Every name in the reply counts before any add is filed, so a
        # friday-layer fact can't slip past a person introduced later.
        known_names = [p.name for p in people if p.name] + reply_names(ops)
        seen = {normalize(f.text) for f in offered.values()}
        adds, updates = [], []
        for op in ops:
            if isinstance(op, UpdateOp):
                old = offered[op.fact_id]
                if old.owner_layer == "friday" and not friday_update_allowed(
                    old.text, op.text, known_names
                ):
                    logger.warning(
                        "Dropped an extraction operation (update): it would put a person "
                        "into one of Friday's own facts"
                    )
                    continue
                updates.append(FactUpdate(op.fact_id, op.text))
                continue
            assert isinstance(op, AddOp)
            key = normalize(op.text)
            if key in seen:
                continue
            seen.add(key)
            person_id = None
            if op.subject.kind == "person":
                person_id = self._store.find_or_create_person(op.subject.name, op.subject.relationship)
            adds.append(resolve_add(op, job.speaker_id, person_id, known_names))

        added, updated = self._store.apply_extraction(
            cid, messages[-1].id, adds, updates, finished
        )
        logger.info(
            "extracted conversation %d (messages %d-%d): %d added, %d updated in %d ms",
            cid, messages[0].id, messages[-1].id, added, updated,
            (time.monotonic() - started) * 1000,
        )
        return True

    def _invalid(self, cid: int, now: datetime, detail: str) -> bool:
        gave_up = self._store.record_extraction_failure(
            cid, now, INVALID_RETRY_SECONDS, MAX_EXTRACT_ATTEMPTS
        )
        logger.warning("Extraction of conversation %d failed: %s", cid, detail)
        if gave_up:
            logger.warning(
                "gave up on conversation %d after %d attempts", cid, MAX_EXTRACT_ATTEMPTS
            )
        return True

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="extraction-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                worked = self.run_once()
                backoff = 1.0
                delay = 0.0 if worked else self._idle_poll_s
            except Exception:
                logger.exception("Extraction worker pass failed; retrying in %.0fs", backoff)
                delay = backoff
                backoff = min(backoff * 2, self._max_backoff_s)
            self._stop.wait(delay)
