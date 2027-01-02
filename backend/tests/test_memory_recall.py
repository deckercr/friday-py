import time
from datetime import datetime, timezone

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.embedder import EmbeddingUnavailable
from app.memory.recall import QUERY_CHARS, QUERY_WORDS, Recall, search_text
from app.memory.store import Store
from app.memory.visibility import Visibility, visible_layers

DIM = 1024
AT = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
QUESTION = "what's my dog called?"
RICK = visible_layers(1)


def unit(axis: int) -> list[float]:
    return [1.0 if i == axis else 0.0 for i in range(DIM)]


class FakeEmbedder:
    def embed_query(self, text, timeout_s=0.25):
        return unit(0)


class FailingEmbedder:
    def embed_query(self, text, timeout_s=0.25):
        raise EmbeddingUnavailable("down")


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


@pytest.fixture
def recall(store):
    return Recall(store, FakeEmbedder())


def add_person(pool):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Sam', 'sister') RETURNING id"
        ).fetchone()[0]


def add_exchange(store, pool, speaker, user, reply, user_vec=None, reply_vec=None, at=AT):
    conversation = store.start_conversation(speaker, "tray", at)
    user_id, reply_id = store.add_turn(conversation, speaker, user, reply, at)
    with pool.connection() as conn:
        for row_id, vec in ((user_id, user_vec), (reply_id, reply_vec)):
            if vec is not None:
                conn.execute("UPDATE messages SET embedding = %s WHERE id = %s", (vec, row_id))
    return conversation, user_id, reply_id


def test_recalls_an_earlier_exchange_with_its_reply(recall, store, pool):
    add_exchange(store, pool, 1, "my dog's name is Biscuit", "Biscuit is a great name", unit(0), unit(1))
    result = recall.recall(RICK, QUESTION, exclude_conversation_id=None)
    assert result.snippets[0].user_text == "my dog's name is Biscuit"
    assert result.snippets[0].assistant_text == "Biscuit is a great name"


def test_current_conversation_is_not_recalled(recall, store, pool):
    current, _, _ = add_exchange(store, pool, 1, "my dog's name is Biscuit", "ok", unit(0))
    assert recall.recall(RICK, QUESTION, exclude_conversation_id=current).snippets == []


def test_snippets_hide_forgotten_and_other_speakers(recall, store, pool):
    sam = add_person(pool)
    add_exchange(store, pool, sam, "Sam's dog is Rex", "ok", unit(0))
    _, user_id, _ = add_exchange(store, pool, 1, "my dog is Biscuit", "ok", unit(0))
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET forgotten_at = now() WHERE id = %s", (user_id,))
    assert recall.recall(RICK, QUESTION, exclude_conversation_id=None).snippets == []


def test_one_exchange_matched_on_both_sides_appears_once(recall, store, pool):
    add_exchange(store, pool, 1, "my dog is Biscuit", "Biscuit it is", unit(0), unit(0))
    snippets = recall.recall(RICK, QUESTION, None).snippets
    assert len(snippets) == 1 and snippets[0].assistant_text == "Biscuit it is"


def test_reply_only_match_returns_the_exchange(recall, store, pool):
    add_exchange(store, pool, 1, "tell me about pets", "your dog is Biscuit", None, unit(0))
    snippets = recall.recall(RICK, QUESTION, None).snippets
    assert [(s.user_text, s.assistant_text) for s in snippets] == [
        ("tell me about pets", "your dog is Biscuit")
    ]


def test_forgotten_reply_leaves_assistant_text_none(recall, store, pool):
    _, _, reply_id = add_exchange(store, pool, 1, "my dog is Biscuit", "nice", unit(0), None)
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET forgotten_at = now() WHERE id = %s", (reply_id,))
    snippets = recall.recall(RICK, QUESTION, None).snippets
    assert [(s.user_text, s.assistant_text) for s in snippets] == [("my dog is Biscuit", None)]


def test_below_similarity_floor_is_dropped_and_limit_applies(recall, store, pool):
    add_exchange(store, pool, 1, "unrelated", "x", unit(5))
    for i in range(6):
        add_exchange(store, pool, 1, f"dog {i}", "x", unit(0))
    snippets = recall.recall(RICK, QUESTION, None).snippets
    assert len(snippets) == 4
    assert all(s.user_text.startswith("dog") for s in snippets)


def test_core_facts_still_come_back_when_embedding_fails(store):
    result = Recall(store, FailingEmbedder()).recall(RICK, "hi", None)
    assert result.core and result.facts == [] and result.snippets == []


def test_forgotten_partner_exchanges_do_not_crowd_out_candidates(store, pool):
    for i in range(13):
        _, user_id, _ = add_exchange(store, pool, 1, f"forgotten {i}", "strong reply", None, unit(0))
        with pool.connection() as conn:
            conn.execute("UPDATE messages SET forgotten_at = now() WHERE id = %s", (user_id,))
    for i in range(4):
        add_exchange(store, pool, 1, f"ordinary {i}", "x", [0.9, 0.43589] + [0.0] * (DIM - 2))
    found = store.search_exchanges(unit(0), (1,), None, 4, 0.5)
    assert sorted(e.user_text for e in found) == [f"ordinary {i}" for i in range(4)]


def test_recall_takes_a_visibility(recall, store, pool):
    add_exchange(store, pool, 1, "my dog's name is Biscuit", "nice", unit(0))
    with pool.connection() as conn:
        conn.execute("INSERT INTO memories (owner_layer, owner_person_id, text, core) "
                     "VALUES ('person', 1, 'Rick hates olives.', true)")
    nobody = recall.recall(Visibility((), False, True), QUESTION, None)
    assert nobody.snippets == []
    assert nobody.core and all(f.owner_layer == "friday" for f in nobody.core)
    rick = recall.recall(RICK, QUESTION, None)
    assert rick.snippets and any(f.text == "Rick hates olives." for f in rick.core)


class SearchFailingStore(Store):
    def search_exchanges(self, *args, **kwargs):
        raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")


def test_core_facts_still_come_back_when_a_search_fails(pool):
    result = Recall(SearchFailingStore(pool), FakeEmbedder()).recall(RICK, "hi", None)
    assert result.core and result.facts == [] and result.snippets == []


def test_a_reply_from_another_speaker_is_not_recalled(store, pool):
    sam = add_person(pool)
    _, _, reply_id = add_exchange(store, pool, 1, "my dog is Biscuit", "Sam's secret", unit(0))
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET speaker_id = %s WHERE id = %s", (sam, reply_id))
    found = store.search_exchanges(unit(0), (1,), None, 4, 0.5)
    assert [(e.user_text, e.assistant_text) for e in found] == [("my dog is Biscuit", None)]


def test_recall_queries_are_cut_off_by_the_statement_timeout(db_url):
    # Autocommit, like the server's pool.
    with ConnectionPool(
        db_url, kwargs={"autocommit": True}, min_size=1, max_size=1, open=True
    ) as one_connection:
        store = Store(one_connection)
        started = time.monotonic()
        with pytest.raises(psycopg.errors.QueryCanceled):
            with store._recall_connection() as conn:
                conn.execute("SELECT pg_sleep(5)")
        assert time.monotonic() - started < 2.0
        # The limit belongs to recall alone: the pooled connection comes back without it.
        with one_connection.connection() as conn:
            assert conn.execute("SHOW statement_timeout").fetchone()[0] == "0"


def test_what_was_said_about_a_picture_is_never_brought_back(store, pool):
    conversation = store.start_conversation(1, "tray", AT)
    ids = store.add_turn(conversation, 1, "What does it say?", "The code is 0000.", AT, from_picture=True)
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET embedding = %s WHERE id = ANY(%s)", (unit(0), list(ids)))
    assert store.search_exchanges(unit(0), (1,), None, 4, 0.5) == []
    _, first, _ = add_exchange(store, pool, 1, "my dog's name is Biscuit", "A great name", unit(0))
    assert [e.user_text for e in store.search_exchanges(unit(0), (1,), None, 4, 0.5)] == ["my dog's name is Biscuit"]


BEFORE = ("Okay Friday, good job with that last one, you were right about it and I am really happy with how this is going. "
          "It has been a long day here with a lot going on in this room. ")
AFTER = ("If you don't know, that is fine, just tell me so and describe it the best way you can. "
         "I might ask you something else later on when it is quieter in here. ")


@pytest.mark.parametrize("words", ["", "What's my dog called?", "one two  three\nfour " * 10])
def test_a_short_question_is_searched_for_as_it_is(words):
    assert search_text(words) == words


@pytest.mark.parametrize("words", [
    "Where do we keep the boat? " + BEFORE + AFTER, BEFORE + "Where do we keep the boat? " + AFTER, BEFORE + AFTER + "Where do we keep the boat?",
    BEFORE + "I was wondering where we keep the boat. " + AFTER, BEFORE + "Tell me where we keep the boat. " + AFTER,
])
def test_a_long_one_is_searched_for_by_what_it_asks(words):
    short = search_text(words)
    assert "keep the boat" in short and len(short.split()) <= QUERY_WORDS


def test_what_else_fits_comes_along_in_its_order():
    words = "My sister Nora called. " + BEFORE + "What does she teach? " + AFTER
    assert search_text(words).startswith("My sister Nora called. ") and search_text(words).endswith("What does she teach?")


def test_a_long_one_without_stops_starts_where_it_asks():
    words = "so " * 60 + "where do we keep the boat " + "you know " * 40
    short = search_text(words)
    assert short.startswith("where do we keep the boat") and len(short.split()) == QUERY_WORDS
    assert search_text("so " * 90) == " ".join(["so"] * QUERY_WORDS)


def bounded(words):
    short = search_text(words)
    assert len(short.split()) <= QUERY_WORDS and len(short) <= QUERY_CHARS
    return short


def test_an_asking_word_in_passing_does_not_hide_the_question():
    plain = (BEFORE + AFTER).replace(".", "").replace(",", "")
    assert "where do we keep the boat" in bounded(plain + "where do we keep the boat")
    assert "where do we keep the boat" in bounded(plain + "where do we keep the boat you know how it is")


def test_a_long_question_leaves_room_for_a_short_one():
    short = bounded("so " * 60 + "where do we keep the boat? What is my dog called?")
    assert "where do we keep the boat?" in short and "What is my dog called?" in short


def test_a_short_question_does_not_hide_a_long_one():
    long = "I was telling them how nice it was out there and what a day we had " + "and so on " * 12
    short = bounded("How are you? " + long + "where do we keep the boat these days?")
    assert short.startswith("How are you?") and "where do we keep the boat these days?" in short


def test_one_endless_word_is_cut():
    assert len(search_text("x" * 4000)) <= QUERY_CHARS
    assert len(search_text("where is " + "x" * 4000)) <= QUERY_CHARS


def test_only_the_search_gets_the_short_text(store):
    class Embedder:
        def embed_query(self, text, timeout_s=0.25):
            self.asked = text
            return unit(0)

    embedder, words = Embedder(), BEFORE + "Where do we keep the boat? " + AFTER
    Recall(store, embedder).recall(Visibility((), True, False), words, None)
    assert embedder.asked == search_text(words) != words
