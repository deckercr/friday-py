from datetime import datetime, timezone

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.store import CorrectionResult, FactUpdate, Move, NewFact, Store

T0 = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def add_fact(pool, text, layer="person", owner=1, replaced_by=None):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, replaced_by) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (layer, owner if layer == "person" else None, text, replaced_by),
        ).fetchone()[0]


def row(pool, fact_id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT text, owner_layer, owner_person_id, replaced_by, source_conversation_id "
            "FROM memories WHERE id = %s",
            (fact_id,),
        ).fetchone()


def count(pool):
    with pool.connection() as conn:
        return conn.execute("SELECT count(*) FROM memories").fetchone()[0]


def test_fix_keeps_history(store, pool):
    cid = store.start_conversation(1, "tray", T0)
    old = add_fact(pool, "likes tea")
    counts = store.apply_correction(1, cid, [], [FactUpdate(old, "likes coffee")], [])
    assert counts == CorrectionResult(0, [FactUpdate(old, "likes coffee")], [])
    text, layer, owner, replaced_by, source = row(pool, old)
    assert text == "likes tea" and replaced_by is not None
    assert row(pool, replaced_by) == ("likes coffee", "person", 1, None, cid)


def test_fix_of_replaced_fact_is_skipped(store, pool):
    newer = add_fact(pool, "likes coffee")
    old = add_fact(pool, "likes tea", replaced_by=newer)
    before = count(pool)
    counts = store.apply_correction(1, None, [], [FactUpdate(old, "likes cocoa")], [])
    assert counts == CorrectionResult(0, [], [])
    assert count(pool) == before


def test_move_private_to_household_moves_whole_history(store, pool):
    newest = add_fact(pool, "likes cocoa")
    middle = add_fact(pool, "likes coffee", replaced_by=newest)
    oldest = add_fact(pool, "likes tea", replaced_by=middle)
    counts = store.apply_correction(1, None, [], [], [Move(newest, "household")])
    assert counts == CorrectionResult(0, [], [Move(newest, "household")])
    for fact in (newest, middle, oldest):
        assert row(pool, fact)[1:3] == ("household", None)


def test_move_household_to_private_sets_owner(store, pool):
    newest = add_fact(pool, "likes cocoa", layer="household")
    oldest = add_fact(pool, "likes tea", layer="household", replaced_by=newest)
    counts = store.apply_correction(1, None, [], [], [Move(newest, "person")])
    assert counts.moved == [Move(newest, "person")]
    for fact in (newest, oldest):
        assert row(pool, fact)[1:3] == ("person", 1)


def test_move_to_the_same_layer_is_skipped(store, pool):
    fact = add_fact(pool, "likes tea")
    assert store.apply_correction(1, None, [], [], [Move(fact, "person")]).moved == []


def test_move_of_friday_fact_is_skipped(store, pool):
    fact = add_fact(pool, "Friday is a voice assistant", layer="friday")
    for target in ("household", "person"):
        assert store.apply_correction(1, None, [], [], [Move(fact, target)]).moved == []
    assert row(pool, fact)[1:3] == ("friday", None)


def test_move_of_other_persons_fact_is_skipped(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Jenna', 'sister') RETURNING id"
        ).fetchone()[0]
    fact = add_fact(pool, "likes tea", owner=other)
    assert store.apply_correction(1, None, [], [], [Move(fact, "household")]).moved == []
    assert row(pool, fact)[1:3] == ("person", other)


def test_move_of_a_replaced_fact_is_skipped(store, pool):
    newer = add_fact(pool, "likes coffee")
    old = add_fact(pool, "likes tea", replaced_by=newer)
    assert store.apply_correction(1, None, [], [], [Move(old, "household")]).moved == []
    assert row(pool, old)[1] == "person"


def test_add_records_source_conversation_or_null(store, pool):
    cid = store.start_conversation(1, "tray", T0)
    fact = NewFact("person", 1, 1, "has a dog", False)
    assert store.apply_correction(1, cid, [fact], [], []) == CorrectionResult(1, [], [])
    assert store.apply_correction(1, None, [NewFact("person", 1, 1, "has a cat", False)], [], []).added == 1
    with pool.connection() as conn:
        sources = dict(
            conn.execute(
                "SELECT text, source_conversation_id FROM memories WHERE text IN ('has a dog', 'has a cat')"
            ).fetchall()
        )
    assert sources == {"has a dog": cid, "has a cat": None}


def test_correction_is_all_or_nothing(store, pool):
    fixed = add_fact(pool, "likes tea")
    moved = add_fact(pool, "lives in Ohio")
    before = count(pool)
    adds = [
        NewFact("person", 1, 1, "has a dog", False),
        NewFact("person", None, None, "invalid pair", False),
    ]
    with pytest.raises(psycopg.errors.CheckViolation):
        store.apply_correction(
            1, None, adds, [FactUpdate(fixed, "likes coffee")], [Move(moved, "household")]
        )
    assert count(pool) == before
    assert row(pool, fixed)[0] == "likes tea" and row(pool, fixed)[3] is None
    assert row(pool, moved)[1:3] == ("person", 1)


def test_a_fact_that_became_someone_elses_meanwhile_is_not_fixed(store, pool):
    other = store.find_or_create_person("Jaden", "son")
    shared, theirs = add_fact(pool, "dinner at 6", layer="household"), add_fact(pool, "likes tea", owner=other)
    family = (1, frozenset({"person", "household"}))
    with pool.connection() as conn:  # Jaden made it private between the look and the write
        conn.execute("UPDATE memories SET owner_layer = 'person', owner_person_id = %s WHERE id = %s", (other, shared))
    result = store.apply_correction(1, None, [], [FactUpdate(shared, "dinner at 7", family), FactUpdate(theirs, "likes milk", family)], [])
    assert result.fixed == [] and row(pool, shared)[3] is None and row(pool, theirs)[3] is None
    mine = add_fact(pool, "likes coffee")
    assert len(store.apply_correction(1, None, [], [FactUpdate(mine, "likes cocoa", family)], []).fixed) == 1
