import time
from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.embedder import EmbeddingRejected, EmbeddingUnavailable
from app.memory.store import Store
from app.memory.worker import EmbedWorker

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


class FakeEmbedder:
    model = "fake-embed"

    def embed(self, texts):
        return [[0.1] * 1024 for _ in texts]


class FailingEmbedder:
    model = "fake-embed"

    def embed(self, texts):
        raise EmbeddingUnavailable("down")


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


@pytest.fixture(autouse=True)
def seeds_already_embedded(pool):
    """The migration seeds facts that wait for an embedding; the message tests below
    count queue rows, so start them with the seeds already taken off the queue."""
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET embedding = %s", ([0.1] * 1024,))


def make_worker(store, embedder=None, **kwargs):
    return EmbedWorker(store, embedder or FakeEmbedder(), clock=lambda: NOW, **kwargs)


def add_conversation(store, last_turn_at=NOW):
    return store.start_conversation(PRIMARY_PERSON_ID, "tray", last_turn_at)


class RejectingEmbedder:
    """Like llama-server given input it refuses: any batch holding "bad" gets HTTP 400."""

    model = "fake-embed"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        if "bad" in texts:
            raise EmbeddingRejected("embedding server rejected the input: HTTP 400")
        return [[0.1] * 1024 for _ in texts]


class NanEmbedder:
    """Returns a vector the database refuses (pgvector rejects NaN) for "nan"."""

    model = "fake-embed"

    def embed(self, texts):
        return [[float("nan")] * 1024 if t == "nan" else [0.1] * 1024 for t in texts]


def failed_rows(pool):
    with pool.connection() as conn:
        return {
            mid: failed
            for mid, failed in conn.execute(
                "SELECT id, embed_failed_at IS NOT NULL FROM messages ORDER BY id"
            ).fetchall()
        }


def embedding_rows(pool):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT id, embedding IS NOT NULL, embedding_model FROM messages ORDER BY id"
        ).fetchall()


def test_run_once_embeds_new_messages(store, pool):
    conv = add_conversation(store)
    store.add_turn(conv, PRIMARY_PERSON_ID, "hello", "hi there", NOW)

    assert make_worker(store).run_once() == 2

    assert [(has, model) for _, has, model in embedding_rows(pool)] == [
        (True, "fake-embed"),
        (True, "fake-embed"),
    ]


def test_run_once_skips_forgotten_messages(store, pool):
    conv = add_conversation(store)
    user_id, _ = store.add_turn(conv, PRIMARY_PERSON_ID, "secret", "ok", NOW)
    with pool.connection() as conn:
        conn.execute(
            "UPDATE messages SET content = NULL, forgotten_at = now() WHERE id = %s", (user_id,)
        )

    assert make_worker(store).run_once() == 1

    rows = {mid: has for mid, has, _ in embedding_rows(pool)}
    assert rows[user_id] is False


def test_worker_keeps_rows_when_embedder_fails(store, pool):
    conv = add_conversation(store)
    store.add_turn(conv, PRIMARY_PERSON_ID, "hello", "hi", NOW)

    with pytest.raises(EmbeddingUnavailable):
        make_worker(store, FailingEmbedder()).run_once()
    assert not any(has for _, has, _ in embedding_rows(pool))
    assert not any(failed_rows(pool).values())

    assert make_worker(store).run_once() == 2
    assert all(has for _, has, _ in embedding_rows(pool))


def ended_at(pool, conversation_id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT ended_at FROM conversations WHERE id = %s", (conversation_id,)
        ).fetchone()[0]


def test_sweep_closes_conversations_left_open(store, pool):
    last = NOW - timedelta(seconds=601)
    conv = add_conversation(store, last)

    make_worker(store).run_once()

    assert ended_at(pool, conv) == last


def test_sweep_leaves_recent_conversations_open(store, pool):
    conv = add_conversation(store, NOW - timedelta(seconds=599))

    make_worker(store).run_once()

    assert ended_at(pool, conv) is None


def test_started_worker_embeds_in_background(store, pool):
    conv = add_conversation(store)
    store.add_turn(conv, PRIMARY_PERSON_ID, "hello", "hi", NOW)
    worker = make_worker(store, idle_poll_s=0.05)
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if all(has for _, has, _ in embedding_rows(pool)):
                break
            time.sleep(0.05)
        assert all(has for _, has, _ in embedding_rows(pool))
    finally:
        worker.stop()
    assert not worker._thread.is_alive()


def test_empty_message_is_marked_and_later_messages_still_embed(store, pool):
    conv = add_conversation(store)
    question, empty = store.add_turn(conv, PRIMARY_PERSON_ID, "show me code", "", NOW)
    later = store.add_turn(conv, PRIMARY_PERSON_ID, "thanks", "you're welcome", NOW)
    embedder = RejectingEmbedder()

    assert make_worker(store, embedder, batch_size=2).run_once() == 2
    assert make_worker(store, embedder, batch_size=2).run_once() == 2
    assert make_worker(store, embedder, batch_size=2).run_once() == 0

    assert all("" not in call for call in embedder.calls)
    assert failed_rows(pool) == {question: False, empty: True, later[0]: False, later[1]: False}
    embedded = {mid: has for mid, has, _ in embedding_rows(pool)}
    assert embedded == {question: True, empty: False, later[0]: True, later[1]: True}


def test_rejected_message_is_marked_and_the_rest_of_the_batch_embeds(store, pool):
    conv = add_conversation(store)
    good, bad = store.add_turn(conv, PRIMARY_PERSON_ID, "fine", "bad", NOW)
    after, _ = store.add_turn(conv, PRIMARY_PERSON_ID, "also fine", "ok", NOW)

    assert make_worker(store, RejectingEmbedder()).run_once() == 4
    assert make_worker(store, RejectingEmbedder()).run_once() == 0

    failed = failed_rows(pool)
    assert failed[bad] is True
    assert [mid for mid, f in failed.items() if f] == [bad]
    embedded = {mid: has for mid, has, _ in embedding_rows(pool)}
    assert embedded[bad] is False
    assert embedded[good] and embedded[after]


def test_vector_the_database_refuses_is_marked_and_the_rest_are_stored(store, pool):
    conv = add_conversation(store)
    nan_id, ok_id = store.add_turn(conv, PRIMARY_PERSON_ID, "nan", "fine", NOW)

    assert make_worker(store, NanEmbedder()).run_once() == 2

    assert failed_rows(pool) == {nan_id: True, ok_id: False}
    embedded = {mid: has for mid, has, _ in embedding_rows(pool)}
    assert embedded == {nan_id: False, ok_id: True}


def test_message_forgotten_mid_embed_keeps_no_vector(store, pool):
    conv = add_conversation(store)
    user_id, _ = store.add_turn(conv, PRIMARY_PERSON_ID, "secret", "ok", NOW)

    class ForgetDuringEmbed(FakeEmbedder):
        def embed(self, texts):
            with pool.connection() as conn:
                conn.execute(
                    "UPDATE messages SET content = NULL, forgotten_at = now() WHERE id = %s",
                    (user_id,),
                )
            return super().embed(texts)

    make_worker(store, ForgetDuringEmbed()).run_once()

    embedded = {mid: has for mid, has, _ in embedding_rows(pool)}
    assert embedded[user_id] is False


def test_worker_embeds_facts_after_messages(store, pool):
    conv = add_conversation(store)
    store.add_turn(conv, PRIMARY_PERSON_ID, "hello", "hi", NOW)
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET embedding = NULL")
        blank_id = conn.execute(
            "INSERT INTO memories (owner_layer, text) VALUES ('household', '  ') RETURNING id"
        ).fetchone()[0]

    assert make_worker(store).run_once() == 2 + 5

    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT id, embedding IS NOT NULL, embedding_model, embed_failed_at IS NOT NULL "
            "FROM memories ORDER BY id"
        ).fetchall()
    seeds = [r for r in rows if r[0] != blank_id]
    assert len(seeds) == 4 and all(r[1] and r[2] == "fake-embed" and not r[3] for r in seeds)
    assert [r for r in rows if r[0] == blank_id] == [(blank_id, False, None, True)]
