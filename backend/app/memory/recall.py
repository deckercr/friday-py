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
    """What to search the memories for. Of a long utterance only the parts
    that ask, and of the others what still fits: the whole of it takes too long
    to embed, and finds less."""
    if _fits(utterance):
        return utterance
    sentences = [" ".join(s.split()) for s in re.findall(r"[^.?!]+[.?!]*", utterance) if s.strip()]
    parts = [part for at, sentence in enumerate(sentences) for part in _parts(at, sentence)]
    kept, words, chars = [], QUERY_WORDS, QUERY_CHARS
    for _, _, place, text, may_cut in sorted(parts):
        if may_cut:
            text = _cut(text, words, chars)
        if text and len(text.split()) <= words and len(text) <= chars:
            kept.append((place, text))
            words, chars = words - len(text.split()), chars - len(text) - 1
    return " ".join(text for _, text in sorted(kept)) or utterance[:QUERY_CHARS]


def _parts(at: int, sentence: str) -> list[tuple[int, int, tuple[int, int], str, bool]]:
    """A sentence as (rank, order within the rank, place, text, may be cut).
    One too long to search for whole is taken apart where it asks. The last
    place is most likely the question, an earlier "how" often only in passing."""
    question = sentence.endswith("?")
    if _fits(sentence):
        return [(0 if question else 2 if _ASKS.search(sentence) else 4, at, (at, 0), sentence, False)]
    starts = [found.start() for found in _ASKS.finditer(sentence)]
    if not starts:
        return [(1 if question else 5, at, (at, 0), sentence, True)]
    share = max(QUERY_WORDS // len(starts), 10)
    return [
        (1 if question and end is None else 3, -start, (at, start), _cut(sentence[start:end], share, QUERY_CHARS), True)
        for start, end in zip(starts, [*starts[1:], None])
    ]


def _fits(text: str) -> bool:
    return len(text.split()) <= QUERY_WORDS and len(text) <= QUERY_CHARS


def _cut(text: str, words: int, chars: int) -> str:
    return " ".join(text.split()[:words])[:max(chars, 0)].rstrip()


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
