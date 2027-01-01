"""Background worker: reads ended conversations a window at a time, asks the
model which facts to remember, checks its answer and stores the result. It runs
only when no live turn is happening and steps aside the moment one starts."""
import logging
import re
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
from app.identity import GUEST, STRONG, TurnIdentity, writable_layers
from app.memory.store import FactUpdate, NewFact, Store
from app.memory.visibility import visible_layers

logger = logging.getLogger(__name__)

QUIET_SECONDS = 5.0
MAX_EXTRACT_ATTEMPTS = 5
OUTAGE_RETRY_SECONDS = 60
INVALID_RETRY_SECONDS = 300  # times the attempt number
EXTRACT_EMBED_TIMEOUT_SECONDS = 10.0
QUERY_MAX_CHARS = 500
_DONE = object()


def _said_at(group: list, old: str, new: str) -> int:
    """The last message of the group with a word the change brings in, else its last one."""
    fresh = set(re.findall(r"\w+", new.lower())) - set(re.findall(r"\w+", old.lower()))
    said = [m.id for m in group if m.role == "user" and fresh & set(re.findall(r"\w+", m.content.lower()))]
    return said[-1] if said else group[-1].id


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

        # Only confirmed exchanges, and never ones that used private recall,
        # are read; each speaker's are read alone, with that speaker's view.
        # What someone said as a guest stays a guest's, also once they are family.
        groups: dict[tuple[int, bool], list] = {}
        for m in messages:
            if m.confirmed and not m.no_extract:
                groups.setdefault((m.speaker_id, m.tier == GUEST), []).append(m)
        people = self._store.list_people()
        planned = []  # ((identity, offered, ops, known_names), group)
        for (speaker_id, as_guest), group in groups.items():
            info = self._store.person_info(speaker_id)
            if info is None:
                logger.warning("Skipped extraction of a speaker with no person row (conversation %d)", cid)
                continue
            family = info.family and not as_guest
            identity = TurnIdentity(speaker_id, STRONG if family else GUEST, info.name, family, "scored")
            vis = visible_layers(speaker_id, identity.tier, identity.family)
            outcome = self._plan_group(job, now, identity, vis, group, people)
            if outcome is _DONE:
                return True
            if outcome is not None:
                planned.append((outcome, group))

        adds = []
        updates: dict[int, tuple[int, FactUpdate]] = {}  # by fact: when it was said, and the change
        for (identity, offered, group_ops, known_names), group in planned:
            allowed = writable_layers(identity)
            seen = {normalize(f.text) for f in offered.values()}
            for op in group_ops:
                if isinstance(op, UpdateOp):
                    old = offered[op.fact_id]
                    if old.owner_layer not in allowed:
                        logger.warning(
                            "Dropped an extraction operation (update): the speaker may not change that layer"
                        )
                        continue
                    if old.owner_layer == "friday" and not friday_update_allowed(
                        old.text, op.text, known_names
                    ):
                        logger.warning(
                            "Dropped an extraction operation (update): it would put a person "
                            "into one of Friday's own facts"
                        )
                        continue
                    # Two people may change one shared fact: the later word counts.
                    said = _said_at(group, old.text, op.text)
                    if op.fact_id not in updates or said >= updates[op.fact_id][0]:
                        updates[op.fact_id] = (said, FactUpdate(op.fact_id, op.text, (identity.speaker_id, allowed)))
                    continue
                assert isinstance(op, AddOp)
                key = normalize(op.text)
                if key in seen:
                    continue
                seen.add(key)
                person_id = None
                if op.subject.kind == "person":
                    person_id = self._store.find_or_create_person(op.subject.name, op.subject.relationship)
                fact = resolve_add(op, identity.speaker_id, person_id, known_names)
                if fact.owner_layer not in allowed:
                    if "person" not in allowed:
                        logger.warning("Dropped an extraction operation (add): the speaker may not file there")
                        continue
                    fact = NewFact("person", identity.speaker_id, fact.subject_person_id, fact.text, fact.core)
                adds.append(fact)

        added, updated = self._store.apply_extraction(
            cid, messages[-1].id, adds, [update for _, update in updates.values()], finished
        )
        logger.info(
            "extracted conversation %d (messages %d-%d): %d added, %d updated in %d ms",
            cid, messages[0].id, messages[-1].id, added, updated,
            (time.monotonic() - started) * 1000,
        )
        return True

    def _plan_group(self, job, now, identity, vis, group, people):
        """One speaker's model call. Returns (identity, offered, ops, known_names),
        _DONE if the window must stop (yielded, deferred or invalid), or None."""
        cid = job.conversation_id
        user_text = "\n".join(m.content for m in group if m.role == "user" and m.content.strip())
        query = (user_text or "\n".join(m.content for m in group)).strip()[:QUERY_MAX_CHARS]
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
            return _DONE
        core = self._store.core_facts(vis, CORE_LIMIT)
        # Earlier windows' facts may not be embedded yet; offer them so they aren't added twice.
        shown = {f.id for f in (*core, *related)}
        related += [
            f for f in self._store.conversation_facts(cid, vis, CONVERSATION_FACT_LIMIT)
            if f.id not in shown
        ]

        request = build_request(job.started_at.astimezone().date(), group, core, related, people)
        try:
            text = self._llm.complete(
                EXTRACTION_SYSTEM_PROMPT,
                [{"role": "user", "content": request}],
                EXTRACT_MAX_TOKENS,
                should_stop=self._activity.busy,
            )
        except LlmInterrupted:
            logger.info("extraction yielded to a live turn (conversation %d)", cid)
            return _DONE
        except LlmUnavailable as exc:
            self._store.defer_extraction(cid, now + timedelta(seconds=OUTAGE_RETRY_SECONDS))
            logger.warning("Extraction of conversation %d deferred, model unavailable: %s", cid, exc)
            return _DONE

        offered = {f.id: f for f in (*core, *related)}
        try:
            group_ops = parse_operations(text, set(offered))
        except ExtractionOutputInvalid as exc:
            self._invalid(cid, now, f"{exc}; output length {len(text)}")
            return _DONE
        # Every name in the reply counts before any add is filed, so a
        # friday-layer fact can't slip past a person introduced later.
        known_names = [p.name for p in people if p.name] + reply_names(group_ops)
        return identity, offered, group_ops, known_names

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
