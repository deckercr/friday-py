from datetime import datetime, timedelta, timezone

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.store import FactUpdate, NewFact, Store
from app.memory.visibility import visible_layers

T0 = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def ended_conversation(store, at=T0, turns=1):
    cid = store.start_conversation(1, "tray", at)
    for i in range(turns):
        store.add_turn(cid, 1, f"question {i}", f"answer {i}", at)
    store.end_conversation(cid)
    return cid


def conversation_row(pool, cid):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT extracted_through, extract_attempts, extract_retry_at, extracted_at, "
            "extract_failed_at FROM conversations WHERE id = %s",
            (cid,),
        ).fetchone()


def test_migration_rewrites_seeds_in_third_person(store):
    core = store.core_facts(visible_layers(None), limit=20)
    assert len(core) == 4
    assert all(f.text.startswith("Friday") for f in core)
    assert not any("I am" in f.text or "My voice" in f.text for f in core)


def test_open_conversations_are_not_extracted(store):
    cid = store.start_conversation(1, "tray", T0)
    store.add_turn(cid, 1, "hi", "hello", T0)
    assert store.next_conversation_to_extract(T0) is None
    store.end_conversation(cid)
    job = store.next_conversation_to_extract(T0)
    assert job.conversation_id == cid
    assert job.speaker_id == 1
    assert job.extracted_through is None


def test_jobs_come_oldest_first_and_skip_deferred_and_failed(store):
    a, b, c = (ended_conversation(store) for _ in range(3))
    assert store.next_conversation_to_extract(T0).conversation_id == a
    store.defer_extraction(a, T0 + timedelta(hours=1))
    assert store.next_conversation_to_extract(T0).conversation_id == b
    assert store.record_extraction_failure(b, T0, 300, max_attempts=1) is True
    assert store.next_conversation_to_extract(T0).conversation_id == c
    assert store.next_conversation_to_extract(T0 + timedelta(hours=2)).conversation_id == a


def test_conversation_messages_pages_and_skips_forgotten(store, pool):
    cid = store.start_conversation(1, "tray", T0)
    ids = [store.add_turn(cid, 1, f"q{i}", f"a{i}", T0) for i in range(3)]
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET forgotten_at = now() WHERE id = %s", (ids[1][0],))
        conn.execute("UPDATE messages SET content = NULL WHERE id = %s", (ids[2][1],))
    expected = [ids[0][0], ids[0][1], ids[1][1], ids[2][0], ids[2][1]]
    first = store.conversation_messages(cid, None, 4)
    assert [m.id for m in first] == expected[:4]
    assert first[0].role == "user" and first[0].content == "q0"
    rest = store.conversation_messages(cid, first[-1].id, 4)
    assert [m.id for m in rest] == expected[4:]
    assert rest[0].content == ""


def test_find_or_create_person_matches_name_case_insensitively(store):
    first = store.find_or_create_person("Jenna", "sister")
    assert store.find_or_create_person("jenna", "") == first
    people = store.list_people()
    assert [(p.name, p.relationship) for p in people] == [
        (None, "primary user"),
        ("Jenna", "sister"),
    ]
    assert people[1].id == first


def test_find_or_create_person_is_case_insensitive_and_unique(store, pool):
    first = store.find_or_create_person("Jenna", "sister")
    assert store.find_or_create_person("JENNA", "friend") == first
    with pool.connection() as conn:
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO people (name, relationship) VALUES ('jenna', 'x')")


def add_person_fact(pool, text):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, subject_person_id, text, core) "
            "VALUES ('person', 1, 1, %s, true) RETURNING id",
            (text,),
        ).fetchone()[0]


def test_apply_extraction_adds_updates_and_advances_cursor(store, pool):
    cid = ended_conversation(store)
    old = add_person_fact(pool, "likes tea")
    adds = [NewFact("person", 1, 1, "has a sister named Jenna", False)]
    assert store.apply_extraction(cid, 42, adds, [FactUpdate(old, "likes coffee")], False) == (1, 1)
    with pool.connection() as conn:
        replaced_by = conn.execute("SELECT replaced_by FROM memories WHERE id = %s", (old,)).fetchone()[0]
        new = conn.execute(
            "SELECT text, owner_layer, owner_person_id, subject_person_id, core, "
            "source_conversation_id, embedding IS NULL FROM memories WHERE id = %s",
            (replaced_by,),
        ).fetchone()
        added = conn.execute(
            "SELECT source_conversation_id, embedding IS NULL FROM memories "
            "WHERE text = 'has a sister named Jenna'"
        ).fetchone()
    assert new == ("likes coffee", "person", 1, 1, True, cid, True)
    assert added == (cid, True)
    through, attempts, retry_at, extracted_at, failed_at = conversation_row(pool, cid)
    assert (through, attempts, retry_at, extracted_at) == (42, 0, None, None)
    store.apply_extraction(cid, None, [], [], True)
    through, _, _, extracted_at, _ = conversation_row(pool, cid)
    assert through == 42 and extracted_at is not None


def test_update_of_already_replaced_fact_is_skipped(store, pool):
    cid = ended_conversation(store)
    old = add_person_fact(pool, "likes tea")
    assert store.apply_extraction(cid, 1, [], [FactUpdate(old, "likes coffee")], False) == (0, 1)
    assert store.apply_extraction(cid, 1, [], [FactUpdate(old, "likes juice")], False) == (0, 0)
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM memories WHERE text = 'likes juice'").fetchone()[0] == 0


def test_record_extraction_failure_counts_then_gives_up(store, pool):
    cid = ended_conversation(store)
    assert store.record_extraction_failure(cid, T0, 300, 3) is False
    assert conversation_row(pool, cid)[2] == T0 + timedelta(seconds=300)
    assert store.record_extraction_failure(cid, T0, 300, 3) is False
    assert conversation_row(pool, cid)[2] == T0 + timedelta(seconds=600)
    assert store.record_extraction_failure(cid, T0, 300, 3) is True
    assert conversation_row(pool, cid)[4] is not None


def test_conversation_facts_are_visible_current_and_from_that_conversation(store, pool):
    cid = ended_conversation(store)
    other = ended_conversation(store)
    store.apply_extraction(cid, None, [
        NewFact("person", 1, 1, "The user likes tea.", False),
        NewFact("household", None, None, "Dinner is at six.", False),
    ], [], False)
    store.apply_extraction(other, None, [NewFact("person", 1, 1, "Other talk.", False)], [], False)
    with pool.connection() as conn:
        sam = conn.execute("INSERT INTO people (name, relationship) VALUES ('Sam', 'brother') "
                           "RETURNING id").fetchone()[0]
    store.apply_extraction(cid, None, [NewFact("person", sam, sam, "Sam's secret.", False)], [], False)
    tea = next(f for f in store.conversation_facts(cid, visible_layers(1), 10) if "tea" in f.text)
    store.apply_extraction(cid, None, [], [FactUpdate(tea.id, "The user likes green tea.")], False)
    texts = [f.text for f in store.conversation_facts(cid, visible_layers(1), 10)]
    assert texts == ["Dinner is at six.", "The user likes green tea."]
    assert [f.text for f in store.conversation_facts(cid, visible_layers(1), 1)] == [
        "The user likes green tea."
    ]
