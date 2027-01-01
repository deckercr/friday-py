"""Spoken memory corrections: when the user asks Friday to forget, fix, move or
remember something, ask the model what to change, check its answer against the
facts it was shown, and apply it. Runs on the session's archive thread, so it
comes after every earlier write of the conversation."""
import logging
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone

from app.llm import LlmInterrupted
from app.memory.corrections import (
    CORRECTION_MAX_TOKENS,
    CORRECTION_SYSTEM_PROMPT,
    CorrectionOutcome,
    CorrectionPlan,
    ForgetOp,
    build_correction_request,
    is_deictic_forget,
    parse_correction,
    plan_correction,
)
from app.memory.embedder import EmbeddingRejected, EmbeddingUnavailable
from app.memory.extraction import AddOp
from app.memory.prompt import strip_code
from app.memory.recall import CORE_LIMIT
from app.memory.store import Fact, Store
from app.memory.visibility import Visibility

logger = logging.getLogger(__name__)

CANDIDATE_LIMIT = 12
CANDIDATE_MIN_SIMILARITY = 0.3
FORGET_MESSAGE_MIN_SIMILARITY = 0.75
RECENT_EXCHANGES = 2
CORRECTION_TIMEOUT_SECONDS = 20  # the server waits this long for a correction
QUERY_MAX_CHARS = 500


def _only_writable(plan: CorrectionPlan, offered: dict[int, Fact],
                   writable: frozenset[str], speaker_id: int) -> CorrectionPlan:
    """Drop adds, fixes and moves that touch a layer this speaker may not write."""
    def ok(layer: str | None) -> bool:
        if layer in writable:
            return True
        logger.info("correction dropped: layer not allowed")
        return False

    adds = [a for a in plan.adds if ok(a.owner_layer)]
    fixes = [replace(f, writer=(speaker_id, writable)) for f in plan.fixes if ok(offered[f.fact_id].owner_layer)]
    moves = [m for m in plan.moves
             if ok(offered[m.fact_id].owner_layer) and ok(m.to_layer)]
    forget = plan.forget
    if forget is not None:
        forget = ForgetOp(tuple(i for i in forget.fact_ids
                                if i not in offered or ok(offered[i].owner_layer)),
                          forget.terms)
    return CorrectionPlan(forget, adds, fixes, moves)


class Corrector:
    def __init__(
        self,
        store: Store,
        embedder,
        llm,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._clock = clock

    def correct(
        self, speaker_id: int, conversation_id: int | None, request: str, recent: list[dict],
        *, vis: Visibility, writable: frozenset[str],
        should_stop: Callable[[], bool] = lambda: False,
    ) -> CorrectionOutcome:
        """should_stop is passed to the model request and checked before anything is
        applied: a stopped correction fails without touching the store.
        Never raises: any failure gives CorrectionOutcome(attempted=True, failed=True).
        Only counts and exception types are logged, never what was said."""
        started = time.monotonic()
        try:
            return self._correct(
                speaker_id, conversation_id, request, recent, started, should_stop,
                vis, writable,
            )
        except Exception as exc:
            logger.warning(
                "correction failed after %d ms (%s)",
                (time.monotonic() - started) * 1000, type(exc).__name__,
            )
            return CorrectionOutcome(attempted=True, failed=True)

    def _correct(
        self, speaker_id: int, conversation_id: int | None, request: str, recent: list[dict],
        started: float, should_stop: Callable[[], bool], vis: Visibility,
        writable: frozenset[str],
    ) -> CorrectionOutcome:
        offered: dict[int, Fact] = {}
        for fact in self._store.core_facts(vis, CORE_LIMIT):
            offered.setdefault(fact.id, fact)
        context = "\n".join(
            strip_code(str(m.get("content", ""))).strip() for m in recent if m.get("content")
        ).strip()
        if conversation_id is not None:
            # Facts this conversation just saved may not be embedded yet.
            for fact in self._store.conversation_facts(conversation_id, vis, CANDIDATE_LIMIT):
                offered.setdefault(fact.id, fact)
        for query in (request.strip(), context):
            for fact in self._search(query, vis):
                offered.setdefault(fact.id, fact)
        people = self._store.list_people()

        text = self._llm.complete(
            CORRECTION_SYSTEM_PROMPT,
            [{
                "role": "user",
                "content": build_correction_request(request, recent, list(offered.values()), people),
            }],
            CORRECTION_MAX_TOKENS,
            should_stop=should_stop,
        )
        if should_stop():
            raise LlmInterrupted("stopped before the correction was applied")
        ops = parse_correction(text, offered)
        if not ops:
            logger.info("correction: no operations in %d ms", (time.monotonic() - started) * 1000)
            return CorrectionOutcome(attempted=True)

        if should_stop():
            raise LlmInterrupted("stopped before the correction was applied")
        subject_ids: dict[str, int] = {}
        for op in ops:
            if isinstance(op, AddOp) and op.subject.kind == "person" and op.subject.name:
                subject_ids[op.subject.name.lower()] = self._store.find_or_create_person(
                    op.subject.name, op.subject.relationship
                )
        plan = plan_correction(ops, speaker_id, offered, people, subject_ids)
        plan = _only_writable(plan, offered, writable, speaker_id)

        outcome = CorrectionOutcome(attempted=True)
        if should_stop():
            raise LlmInterrupted("stopped before the correction was applied")
        last = conversation_id if is_deictic_forget(request) else None
        if plan.forget is not None and (plan.forget.fact_ids or plan.forget.terms or last is not None):
            result = self._store.forget(
                speaker_id, vis, list(plan.forget.fact_ids), list(plan.forget.terms),
                self._clock(), FORGET_MESSAGE_MIN_SIMILARITY, last_exchange_of=last,
            )
            outcome.forgot_last_exchange = result.last_exchange_blanked
            outcome.forget_requested = True
            outcome.terms = plan.forget.terms
            outcome.blanked_turns = result.turns
            outcome.forgot_facts = len(result.fact_ids)
            outcome.forgot_messages = len(result.message_ids)
            outcome.forgot_exchanges = (len(result.message_ids) + 1) // 2
        if plan.adds or plan.fixes or plan.moves:
            done = self._store.apply_correction(
                speaker_id, conversation_id, plan.adds, plan.fixes, plan.moves
            )
            outcome.fixed = [f.text for f in done.fixed]
            outcome.moved = [
                (offered[m.fact_id].text, "household" if m.to_layer == "household" else "private")
                for m in done.moved
            ]
            outcome.skipped = [f.text for f in plan.fixes if f not in done.fixed] \
                + [offered[m.fact_id].text for m in plan.moves if m not in done.moved]
            outcome.remembered = [a.text for a in plan.adds][: done.added]
        logger.info(
            "correction: forgot %d facts, %d messages; fixed %d; moved %d; saved %d in %d ms",
            outcome.forgot_facts, outcome.forgot_messages, len(outcome.fixed),
            len(outcome.moved), len(outcome.remembered), (time.monotonic() - started) * 1000,
        )
        return outcome

    def _search(self, query: str, vis) -> list[Fact]:
        """Facts similar to the query; none if there is no query or the embedder is down."""
        if not query:
            return []
        try:
            vector = self._embedder.embed_query(query[:QUERY_MAX_CHARS])
        except (EmbeddingUnavailable, EmbeddingRejected):
            return []
        return self._store.search_facts(vector, vis, CANDIDATE_LIMIT, CANDIDATE_MIN_SIMILARITY)
