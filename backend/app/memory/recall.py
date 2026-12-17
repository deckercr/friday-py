import logging
from dataclasses import dataclass

from app.memory.embedder import EmbeddingUnavailable
from app.memory.store import Exchange, Fact, Store
from app.memory.visibility import visible_layers

log = logging.getLogger(__name__)

FACT_LIMIT = 8
SNIPPET_LIMIT = 4
CORE_LIMIT = 20
FACT_MIN_SIMILARITY = 0.5
SNIPPET_MIN_SIMILARITY = 0.5


@dataclass
class RecallResult:
    core: list[Fact]
    facts: list[Fact]
    snippets: list[Exchange]


class Recall:
    """Gathers what Friday may remember for one utterance: always-on core facts,
    facts and past exchanges relevant to it, all scoped to what the speaker may see."""

    def __init__(self, store: Store, embedder):
        self._store = store
        self._embedder = embedder

    def recall(
        self, speaker_id: int | None, utterance: str, exclude_conversation_id: int | None
    ) -> RecallResult:
        vis = visible_layers(speaker_id)
        core = self._store.core_facts(vis, CORE_LIMIT)
        try:
            vector = self._embedder.embed_query(utterance)
        except EmbeddingUnavailable as exc:
            log.warning("recall without embeddings, query embedding failed: %s", exc)
            return RecallResult(core=core, facts=[], snippets=[])
        facts = self._store.search_facts(vector, vis, FACT_LIMIT, FACT_MIN_SIMILARITY)
        snippets = self._store.search_exchanges(
            vector, vis.person_ids, exclude_conversation_id, SNIPPET_LIMIT, SNIPPET_MIN_SIMILARITY
        )
        return RecallResult(core=core, facts=facts, snippets=snippets)
