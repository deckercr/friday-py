import json
from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.activity import TurnActivity
from app.llm import LlmInterrupted, LlmUnavailable
from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.embedder import EmbeddingUnavailable
from app.memory.extraction import EXTRACTION_SYSTEM_PROMPT
from app.memory.extractor import MAX_EXTRACT_ATTEMPTS, ExtractionWorker
from app.memory.store import Store

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
VECTOR = [0.1] * 1024


class FakeEmbedder:
    model = "fake-embed"

    def embed_query(self, text, timeout_s=10.0):
        return VECTOR


class DownEmbedder:
    def embed_query(self, text, timeout_s=10.0):
        raise EmbeddingUnavailable("down")


class FakeLlm:
    def __init__(self, *replies, interrupt_with=None, error=None):
        self.replies = list(replies)
        self.calls = []
        self.interrupt_with = interrupt_with
        self.error = error

    def complete(self, system, messages, max_tokens, should_stop=None):
        self.calls.append((system, messages, max_tokens))
        if self.error:
            raise self.error
        if self.interrupt_with is not None:
            with self.interrupt_with.turn():
                if should_stop():
                    raise LlmInterrupted()
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


def ops(*items):
    return json.dumps({"operations": list(items)})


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
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET embedding = %s", (VECTOR,))


def make_worker(store, llm, embedder=None, activity=None, clock=None, **kwargs):
    kwargs.setdefault("quiet_s", 0)
    return ExtractionWorker(
        store, embedder or FakeEmbedder(), llm, activity or TurnActivity(lambda: 0.0),
        clock=clock or (lambda: NOW), **kwargs,
    )


def ended_conversation(store, exchanges):
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    ids = []
    for user, assistant in exchanges:
        ids.append(store.add_message(cid, PRIMARY_PERSON_ID, "user", user, NOW))
        ids.append(store.add_message(cid, PRIMARY_PERSON_ID, "assistant", assistant, NOW))
    store.end_conversation(cid)
    return cid, ids


def row(pool, sql, *params):
    with pool.connection() as conn:
        return conn.execute(sql, params).fetchone()


def add_fact(pool, text, layer="person", owner=PRIMARY_PERSON_ID, core=False):
    owner = owner if layer == "person" else None
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, core, embedding) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (layer, owner, text, core, VECTOR),
        ).fetchone()[0]


def test_family_fact_is_filed_with_a_new_person(pool, store):
    cid, _ = ended_conversation(store, [("my sister Jenna starts piano in January", "Nice!")])
    llm = FakeLlm(ops({
        "op": "add", "text": "Jenna, the user's sister, starts piano in January.",
        "subject": {"name": "Jenna", "relationship": "sister"}, "layer": "household",
    }))
    assert make_worker(store, llm).run_once() is True
    jenna = row(pool, "SELECT id, relationship FROM people WHERE name = 'Jenna'")
    assert jenna[1] == "sister"
    mem = row(pool, "SELECT owner_layer, subject_person_id, source_conversation_id FROM memories "
                    "WHERE text LIKE 'Jenna%%'")
    assert mem == ("household", jenna[0], cid)
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None
    assert llm.calls[0][0] == EXTRACTION_SYSTEM_PROMPT


def test_long_conversation_is_extracted_in_windows(pool, store):
    cid, ids = ended_conversation(store, [(f"u{i}", f"a{i}") for i in range(8)])
    llm = FakeLlm(ops())
    worker = make_worker(store, llm)
    worker.run_once()
    through, at = row(pool, "SELECT extracted_through, extracted_at FROM conversations WHERE id = %s", cid)
    assert through == ids[11] and at is None
    assert llm.calls[0][1][0]["content"].count("\nUser: ") + llm.calls[0][1][0]["content"].count("\nFriday: ") == 12
    worker.run_once()
    through, at = row(pool, "SELECT extracted_through, extracted_at FROM conversations WHERE id = %s", cid)
    assert through == ids[15] and at is not None
    assert llm.calls[1][1][0]["content"].count("\nUser: ") + llm.calls[1][1][0]["content"].count("\nFriday: ") == 4


def test_update_replaces_a_remembered_fact(pool, store):
    old = add_fact(pool, "The user drives a 2015 Civic.")
    ended_conversation(store, [("I got a 2024 Civic", "Congrats")])
    llm = FakeLlm(ops({"op": "update", "id": old, "text": "The user drives a 2024 Civic."}))
    make_worker(store, llm).run_once()
    replaced_by = row(pool, "SELECT replaced_by FROM memories WHERE id = %s", old)[0]
    assert replaced_by is not None
    assert row(pool, "SELECT text FROM memories WHERE id = %s", replaced_by)[0] == "The user drives a 2024 Civic."


def test_duplicate_add_is_skipped(pool, store):
    add_fact(pool, "The user drives a 2015 Civic.")
    ended_conversation(store, [("I drive a 2015 Civic", "ok")])
    before = row(pool, "SELECT count(*) FROM memories")[0]
    llm = FakeLlm(ops({"op": "add", "text": "the user drives a 2015 civic", "subject": "user",
                       "layer": "private"}))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT count(*) FROM memories")[0] == before


def test_request_holds_only_facts_the_speaker_may_see(pool, store):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Sam', 'brother') RETURNING id"
        ).fetchone()[0]
    add_fact(pool, "Sam keeps a zebra42 secret.", owner=other)
    ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    make_worker(store, llm).run_once()
    request = llm.calls[0][1][0]["content"]
    assert "zebra42" not in request
    friday_core = row(pool, "SELECT text FROM memories WHERE owner_layer = 'friday' AND core ORDER BY id")[0]
    assert friday_core in request


def test_live_turn_interrupts_extraction_without_applying_or_counting(pool, store):
    cid, _ = ended_conversation(store, [("my name is Carlton", "hi")])
    activity = TurnActivity(lambda: 0.0)
    before = row(pool, "SELECT count(*) FROM memories")[0]
    llm = FakeLlm(ops({"op": "add", "text": "x", "subject": "user"}), interrupt_with=activity)
    assert make_worker(store, llm, activity=activity).run_once() is True
    assert row(pool, "SELECT count(*) FROM memories")[0] == before
    through, attempts, at = row(
        pool, "SELECT extracted_through, extract_attempts, extracted_at FROM conversations WHERE id = %s", cid
    )
    assert through is None and attempts == 0 and at is None
    assert store.next_conversation_to_extract(NOW).conversation_id == cid


def test_waits_for_a_quiet_moment(store):
    ended_conversation(store, [("hello", "hi")])
    now = [0.0]
    activity = TurnActivity(lambda: now[0])
    with activity.turn():
        pass
    llm = FakeLlm(ops())
    worker = make_worker(store, llm, activity=activity, quiet_s=5)
    now[0] = 2.0
    assert worker.run_once() is False
    assert llm.calls == []
    now[0] = 6.0
    assert worker.run_once() is True
    assert len(llm.calls) == 1


def test_strata_outage_defers_without_counting_an_attempt(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(error=LlmUnavailable("down"))
    assert make_worker(store, llm).run_once() is True
    retry, attempts, through = row(
        pool, "SELECT extract_retry_at, extract_attempts, extracted_through FROM conversations WHERE id = %s", cid
    )
    assert abs((retry - NOW).total_seconds() - 60) < 1
    assert attempts == 0 and through is None


def test_embedder_outage_defers_without_counting_an_attempt(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    assert make_worker(store, llm, embedder=DownEmbedder()).run_once() is True
    retry, attempts = row(
        pool, "SELECT extract_retry_at, extract_attempts FROM conversations WHERE id = %s", cid
    )
    assert abs((retry - NOW).total_seconds() - 60) < 1
    assert attempts == 0
    assert llm.calls == []


def test_invalid_output_counts_attempts_and_gives_up_after_five(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    clock = Clock(NOW)
    llm = FakeLlm("not json at all")
    worker = make_worker(store, llm, clock=clock)
    for i in range(MAX_EXTRACT_ATTEMPTS):
        assert worker.run_once() is True
        clock.value += timedelta(hours=2)
    assert len(llm.calls) == MAX_EXTRACT_ATTEMPTS
    failed, attempts, through = row(
        pool, "SELECT extract_failed_at, extract_attempts, extracted_through FROM conversations WHERE id = %s", cid
    )
    assert failed is not None and through is None
    assert worker.run_once() is False
    assert row(pool, "SELECT count(*) FROM messages WHERE conversation_id = %s AND forgotten_at IS NULL", cid)[0] == 2


def test_empty_conversation_is_marked_extracted_without_a_model_call(pool, store):
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    store.end_conversation(cid)
    llm = FakeLlm(ops())
    assert make_worker(store, llm).run_once() is True
    assert llm.calls == []
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None


def test_conversation_date_is_the_local_date(pool, store, monkeypatch):
    import time

    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        evening_utc = datetime(2026, 12, 17, 3, 0, tzinfo=timezone.utc)  # 19:00 on the 16th, Pacific
        cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", evening_utc)
        store.add_message(cid, PRIMARY_PERSON_ID, "user", "hello", evening_utc)
        store.end_conversation(cid)
        llm = FakeLlm(ops())
        make_worker(store, llm).run_once()
        assert "Wednesday, 16 December 2026" in llm.calls[0][1][0]["content"]
    finally:
        monkeypatch.undo()
        time.tzset()


def test_rejected_window_counts_an_attempt(pool, store):
    from app.memory.embedder import EmbeddingRejected

    class Rejecting:
        def embed_query(self, text, timeout_s=10.0):
            raise EmbeddingRejected("HTTP 400")

    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    assert make_worker(store, llm, embedder=Rejecting()).run_once() is True
    attempts = row(pool, "SELECT extract_attempts FROM conversations WHERE id = %s", cid)[0]
    assert attempts == 1 and llm.calls == []


def test_blank_window_skips_the_related_search_but_still_extracts(pool, store):
    class Counting:
        calls = 0

        def embed_query(self, text, timeout_s=10.0):
            Counting.calls += 1
            return VECTOR

    cid, _ = ended_conversation(store, [("  ", "")])
    llm = FakeLlm(ops())
    assert make_worker(store, llm, embedder=Counting()).run_once() is True
    assert Counting.calls == 0 and len(llm.calls) == 1
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None
