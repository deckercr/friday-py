from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.store import Store

AT = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def unit(i):
    v = [0.0] * 1024
    v[i] = 1.0
    return v


def embed(pool, ids, vec):
    with pool.connection() as conn:
        for row_id in ids:
            conn.execute("UPDATE messages SET embedding = %s WHERE id = %s", (vec, row_id))


def test_existing_messages_stay_confirmed_and_recallable(store, pool):
    cid = store.start_conversation(1, "tray", AT)
    ids = store.add_turn(cid, 1, "my dog is Biscuit", "nice", AT)
    embed(pool, ids, unit(0))
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT tier, confirmed, no_extract FROM messages WHERE id = %s", (ids[0],)
        ).fetchone()
        person = conn.execute("SELECT family, admin_can_see FROM people WHERE id = 1").fetchone()
    assert row == ("strong", True, False)
    assert person == (True, True)
    found = store.search_exchanges(unit(0), (1,), None, 5, 0.3)
    assert [e.user_text for e in found] == ["my dog is Biscuit"]


def test_unconfirmed_exchanges_are_not_searched(store, pool):
    cid = store.start_conversation(1, "tray", AT)
    ids = store.add_turn(cid, 1, "hello there", "hi", AT, tier="between", confirmed=False)
    embed(pool, ids, unit(0))
    assert store.search_exchanges(unit(0), (1,), None, 5, 0.3) == []
    assert store.confirm_turns(cid, 1) == 1
    assert len(store.search_exchanges(unit(0), (1,), None, 5, 0.3)) == 1


def test_confirm_turns_touches_only_that_speaker_and_between(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Sam', 'sister') RETURNING id"
        ).fetchone()[0]
    cid = store.start_conversation(1, "tray", AT)
    store.add_turn(cid, 1, "a", "b", AT, tier="between", confirmed=False)
    store.add_turn(cid, other, "c", "d", AT + timedelta(seconds=1), tier="between", confirmed=False)
    store.add_turn(cid, 1, "e", "f", AT + timedelta(seconds=2), tier="guest", confirmed=False)
    assert store.confirm_turns(cid, 1) == 1
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT speaker_id, tier, confirmed FROM messages WHERE role = 'user' ORDER BY id"
        ).fetchall()
    assert rows == [(1, "between", True), (other, "between", False), (1, "guest", False)]


def test_unknown_person_exists_once(store):
    assert store.unknown_person_id() == store.unknown_person_id()
    info = store.person_info(store.unknown_person_id())
    assert info.relationship == "unknown" and info.name is None and info.family is False
    assert store.person_info(9999) is None


def test_unknown_person_is_unique(pool):
    import psycopg
    with pool.connection() as conn, pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute("INSERT INTO people (relationship) VALUES ('unknown')")


def test_set_family(store, pool):
    pid = store.find_or_create_person("Carrie", "wife")
    assert store.person_info(pid).family is False
    store.set_family(pid, True)
    assert store.person_info(pid).family is True


def test_purge_unknown_deletes_old_unknown_turns_only(store, pool):
    unknown = store.unknown_person_id()
    cid = store.start_conversation(1, "tray", AT)
    now = AT + timedelta(days=10)
    old = store.add_turn(cid, unknown, "x", "y", now - timedelta(days=8), tier="unknown")
    store.add_turn(cid, unknown, "x2", "y2", now - timedelta(days=6), tier="unknown")
    store.add_turn(cid, 1, "mine", "ok", now - timedelta(days=8))
    assert store.purge_unknown(now - timedelta(days=7)) == 2
    with pool.connection() as conn:
        left = conn.execute("SELECT content FROM messages ORDER BY id").fetchall()
        logged = conn.execute(
            "SELECT row_id FROM forget_log WHERE table_name = 'messages' ORDER BY row_id"
        ).fetchall()
    assert [r[0] for r in left] == ["x2", "y2", "mine", "ok"]
    assert [r[0] for r in logged] == sorted(old)


def test_conversation_messages_carry_speaker_and_flags(store):
    cid = store.start_conversation(1, "tray", AT)
    store.add_turn(cid, 1, "a", "b", AT, confirmed=False, no_extract=True)
    msg = store.conversation_messages(cid, None, 10)[0]
    assert (msg.speaker_id, msg.confirmed, msg.no_extract) == (1, False, True)


def test_recall_tells_which_exchanges_may_not_be_learned_from(store, pool):
    cid = store.start_conversation(1, "tray", AT)
    for n, marked in enumerate((True, False)):
        at = AT + timedelta(seconds=n)
        embed(pool, store.add_turn(cid, 1, f"q{n}", f"a{n}", at, no_extract=marked), unit(0))
    found = store.search_exchanges(unit(0), (1,), None, 5, 0.3)
    assert {e.user_text: e.no_extract for e in found} == {"q0": True, "q1": False}
