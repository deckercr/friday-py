import time
from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.embedder import EmbeddingUnavailable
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


def make_worker(store, embedder=None, **kwargs):
    return EmbedWorker(store, embedder or FakeEmbedder(), clock=lambda: NOW, **kwargs)


def add_conversation(store, last_turn_at=NOW):
    return store.start_conversation(PRIMARY_PERSON_ID, "tray", last_turn_at)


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
