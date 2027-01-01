import logging
import re
from dataclasses import dataclass

from app.memory.store import Exchange, Fact, Store
from app.memory.visibility import Visibility

log = logging.getLogger(__name__)

FACT_LIMIT = 8
SNIPPET_LIMIT = 4
CORE_LIMIT = 20
FACT_MIN_SIMILARITY = 0.5
SNIPPET_MIN_SIMILARITY = 0.5
# 40 words take the embedding server about 0.15 s, 80 the whole 0.25 s it is given (measured 2027-01-01).
QUERY_WORDS = 40
QUERY_CHARS = 300
_ASKS = re.compile(r"\b(?:what|which|who|whose|where|when|why|how|tell\s+me|do\s+you\s+(?:know|remember))\b", re.IGNORECASE)


@dataclass
class RecallResult:
    core: list[Fact]
    facts: list[Fact]
    snippets: list[Exchange]


def search_text(utterance: str) -> str:
    """What to search the memories for. Of a long utterance only the sentences
    that ask, and of the others what still fits: the whole of it takes too long
    to embed, and finds less."""
    if len(utterance.split()) <= QUERY_WORDS and len(utterance) <= QUERY_CHARS:
        return utterance
    sentences = [" ".join(s.split()) for s in re.findall(r"[^.?!]+[.?!]*", utterance) if s.strip()]
    asking = [0 if s.endswith("?") else 1 if _ASKS.search(s) else 2 for s in sentences]
    kept, words, chars = [], 0, 0
    for at in sorted(range(len(sentences)), key=lambda at: (asking[at], at)):
        more, longer = len(sentences[at].split()), len(sentences[at]) + 1
        if words + more <= QUERY_WORDS and chars + longer <= QUERY_CHARS:
            kept.append(at)
            words, chars = words + more, chars + longer
        elif not kept:  # too long by itself: from where it asks
            found = _ASKS.search(sentences[at])
            return " ".join(sentences[at][found.start() if found else 0:].split()[:QUERY_WORDS])[:QUERY_CHARS]
    return " ".join(sentences[at] for at in sorted(kept)) or utterance[:QUERY_CHARS]


class Recall:
    """Gathers what Friday may remember for one utterance: always-on core facts,
    facts and past exchanges relevant to it, all scoped to what the speaker may see."""

    def __init__(self, store: Store, embedder):
        self._store = store
        self._embedder = embedder

    def recall(
        self, vis: Visibility, utterance: str, exclude_conversation_id: int | None
    ) -> RecallResult:
        core = self._store.core_facts(vis, CORE_LIMIT)
        try:
            vector = self._embedder.embed_query(search_text(utterance))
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
