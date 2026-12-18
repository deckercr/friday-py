import logging
from dataclasses import dataclass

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
        except Exception as exc:  # EmbeddingUnavailable, or anything unexpected
            log.warning("recall without embeddings, query embedding failed: %s", _describe(exc), exc_info=True)
            return RecallResult(core=core, facts=[], snippets=[])
        try:
            facts = self._store.search_facts(vector, vis, FACT_LIMIT, FACT_MIN_SIMILARITY)
            snippets = self._store.search_exchanges(
                vector, vis.person_ids, exclude_conversation_id, SNIPPET_LIMIT,
                SNIPPET_MIN_SIMILARITY,
            )
        except Exception as exc:
            # Core facts carry Friday's identity; keep them even when the search fails.
            log.warning("recall with core facts only, search failed: %s", _describe(exc), exc_info=True)
            return RecallResult(core=core, facts=[], snippets=[])
        return RecallResult(core=core, facts=facts, snippets=snippets)


def _describe(exc: Exception) -> str:
    return str(exc) or repr(exc)
