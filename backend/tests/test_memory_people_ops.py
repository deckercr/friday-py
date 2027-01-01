import json
from datetime import datetime, timedelta, timezone

import pytest
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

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


def q(pool, sql, args=()):
    with pool.connection() as conn:
        return conn.execute(sql, args).fetchall()


def test_create_guest_moves_those_turns_and_confirms_them(store, pool):
    u = store.unknown_person_id()
    cid = store.start_conversation(u, "tray", AT)
    t1, t2, t3 = AT, AT + timedelta(seconds=20), AT + timedelta(seconds=40)
    store.add_turn(cid, u, "one", "r1", t1, tier="unknown", confirmed=False)
    store.add_turn(cid, u, "two", "r2", t2, tier="unknown", confirmed=False)
    store.add_turn(cid, u, "three", "r3", t3, tier="unknown", confirmed=False)
    guest = store.create_guest(cid, [t1, t2])
    assert q(pool, "SELECT name, relationship, family FROM people WHERE id=%s", (guest,)) == [
        (None, "guest", False)]
    rows = q(pool, "SELECT content, speaker_id, tier, confirmed FROM messages "
                   "WHERE conversation_id=%s ORDER BY id", (cid,))
    assert rows == [("one", guest, "guest", True), ("r1", guest, "guest", True),
                    ("two", guest, "guest", True), ("r2", guest, "guest", True),
                    ("three", u, "unknown", False), ("r3", u, "unknown", False)]


def _guest_with_data(store, pool):
    cid = store.start_conversation(1, "tray", AT)
    store.add_turn(cid, 1, "rick talks", "ok", AT)
    u = store.unknown_person_id()
    store.add_turn(cid, u, "guest talks", "hi", AT + timedelta(seconds=5),
                   tier="unknown", confirmed=False)
    guest = store.create_guest(cid, [AT + timedelta(seconds=5)])
    return cid, guest


def test_remove_person_keeps_other_speakers_messages(store, pool):
    cid, guest = _guest_with_data(store, pool)
    with pool.connection() as conn:
        old = conn.execute("INSERT INTO memories (owner_layer, owner_person_id, text) "
                           "VALUES ('person', %s, 'old') RETURNING id", (guest,)).fetchone()[0]
        new = conn.execute("INSERT INTO memories (owner_layer, owner_person_id, text) "
                           "VALUES ('person', %s, 'new') RETURNING id", (guest,)).fetchone()[0]
        conn.execute("UPDATE memories SET replaced_by=%s WHERE id=%s", (new, old))
        about = conn.execute("INSERT INTO memories (owner_layer, owner_person_id, subject_person_id, text) "
                             "VALUES ('person', 1, %s, 'about guest') RETURNING id", (guest,)).fetchone()[0]
        conn.execute("INSERT INTO voice_prints (person_id, mic, kind, embedding, model, speech_seconds) "
                     "VALUES (%s, 'tray', 'anchor', %s, 'm', 3)", (guest, [0.0] * 256))
    gone = [r[0] for r in q(pool, "SELECT id FROM messages WHERE speaker_id=%s", (guest,))]
    assert len(gone) == 2
    assert store.remove_person(guest, AT) == 2
    assert [r[0] for r in q(pool, "SELECT content FROM messages WHERE conversation_id=%s", (cid,))
            ] == ["rick talks", "ok"]
    assert q(pool, "SELECT 1 FROM people WHERE id=%s", (guest,)) == []
    assert q(pool, "SELECT id FROM memories WHERE id = ANY(%s)", ([old, new],)) == []
    assert q(pool, "SELECT subject_person_id FROM memories WHERE id=%s", (about,)) == [(None,)]
    logged = {(t, i) for t, i in q(pool, "SELECT table_name, row_id FROM forget_log")}
    assert {("messages", i) for i in gone} | {("memories", old), ("memories", new)} <= logged
    assert q(pool, "SELECT 1 FROM conversations WHERE id=%s", (cid,)) != []


def test_remove_person_deletes_conversations_left_empty(store, pool):
    u = store.unknown_person_id()
    cid = store.start_conversation(u, "tray", AT)
    store.add_turn(cid, u, "x", "y", AT, tier="unknown", confirmed=False)
    guest = store.create_guest(cid, [AT])
    assert q(pool, "UPDATE conversations SET speaker_id=%s WHERE id=%s RETURNING id", (guest, cid))
    store.remove_person(guest, AT)
    assert q(pool, "SELECT 1 FROM conversations WHERE id=%s", (cid,)) == []


def test_remove_person_hands_a_shared_conversation_to_unknown(store, pool):
    cid, guest = _guest_with_data(store, pool)
    q(pool, "UPDATE conversations SET speaker_id=%s WHERE id=%s RETURNING id", (guest, cid))
    store.remove_person(guest, AT)
    assert q(pool, "SELECT speaker_id FROM conversations WHERE id=%s", (cid,)) == [
        (store.unknown_person_id(),)]


def test_remove_person_refuses_admin_and_unknown(store):
    with pytest.raises(ValueError):
        store.remove_person(1, AT)
    with pytest.raises(ValueError):
        store.remove_person(store.unknown_person_id(), AT)


def test_merge_moves_everything_and_drops_the_guest(store, pool):
    cid, guest = _guest_with_data(store, pool)
    with pool.connection() as conn:
        conn.execute("INSERT INTO memories (owner_layer, owner_person_id, subject_person_id, text) "
                     "VALUES ('person', %s, %s, 'g fact')", (guest, guest))
        conn.execute("INSERT INTO voice_prints (person_id, mic, kind, embedding, model, speech_seconds) "
                     "VALUES (%s, 'tray', 'anchor', %s, 'm', 3)", (guest, [0.0] * 256))
        conn.execute("INSERT INTO voice_levels (change_group, scope_person_id, level, old_value, new_value, changed_by) "
                     "VALUES (7, %s, 'strong', 0.5, 0.55, 1)", (guest,))
    other = store.find_or_create_person("Allie", "family")
    store.merge_person(guest, other)
    assert q(pool, "SELECT 1 FROM people WHERE id=%s", (guest,)) == []
    assert q(pool, "SELECT count(*) FROM messages WHERE speaker_id=%s", (other,)) == [(2,)]
    assert q(pool, "SELECT owner_person_id, subject_person_id FROM memories WHERE text='g fact'") == [
        (other, other)]
    assert q(pool, "SELECT count(*) FROM voice_prints WHERE person_id=%s", (other,)) == [(1,)]
    assert q(pool, "SELECT count(*) FROM voice_levels WHERE scope_person_id=%s", (guest,)) == [(0,)]


def test_merge_refuses_special_people_and_self(store):
    other = store.find_or_create_person("Allie", "family")
    with pytest.raises(ValueError):
        store.merge_person(1, other)
    with pytest.raises(ValueError):
        store.merge_person(store.unknown_person_id(), other)
    with pytest.raises(ValueError):
        store.merge_person(other, other)


def test_name_person_refuses_a_taken_name(store):
    allie = store.find_or_create_person("Allie", "family")
    guest = store.create_guest(store.start_conversation(store.unknown_person_id(), "tray", AT), [])
    with pytest.raises(ValueError):
        store.name_person(guest, "allie")
    store.name_person(guest, "Sam")
    assert store.person_info(guest).name == "Sam"
    store.name_person(allie, "ALLIE")  # her own name, any case


def test_set_admin_can_see(store):
    store.set_admin_can_see(1, False)
    assert store.person_info(1).admin_can_see is False
    store.set_admin_can_see(1, True)


def test_person_facts_are_current_private_facts_only(store, pool):
    with pool.connection() as conn:
        old = conn.execute("INSERT INTO memories (owner_layer, owner_person_id, text) "
                           "VALUES ('person', 1, 'old') RETURNING id").fetchone()[0]
        new = conn.execute("INSERT INTO memories (owner_layer, owner_person_id, text) "
                           "VALUES ('person', 1, 'new') RETURNING id").fetchone()[0]
        conn.execute("UPDATE memories SET replaced_by=%s WHERE id=%s", (new, old))
        conn.execute("INSERT INTO memories (owner_layer, text) VALUES ('household', 'shared')")
    assert store.person_facts(1, 20) == ["new"]


def test_merge_never_opens_what_a_guest_hid(store, pool):
    _, guest = _guest_with_data(store, pool)
    other = store.find_or_create_person("Allie", "family")
    store.set_admin_can_see(guest, False)
    with pytest.raises(ValueError):
        store.merge_person(guest, other)
    assert q(pool, "SELECT count(*) FROM people WHERE id = %s", (guest,)) == [(1,)]
    store.set_admin_can_see(other, False)
    store.merge_person(guest, other)
    assert q(pool, "SELECT count(*) FROM people WHERE id = %s", (guest,)) == [(0,)]


def test_merge_moves_the_guest_inside_everybodys_scores(store, pool):
    _, guest = _guest_with_data(store, pool)
    other = store.find_or_create_person("Allie", "family")
    with pool.connection() as conn:
        for scores in ({"1": 0.9, str(guest): 0.6}, {"1": 0.9, str(guest): 0.6, str(other): 0.4}, {"1": 0.9, str(guest): 0.2, str(other): 0.4}, {"1": 0.8}):
            conn.execute("INSERT INTO voice_scores (at, mic, reason, speech_seconds, best_person_id, best_score, scores, model) "
                         "VALUES (%s, 'tray', 'scored', 3, 1, 0.9, %s, 'm')", (AT, json.dumps(scores)))
    store.merge_person(guest, other)
    assert [s for (s,) in q(pool, "SELECT scores FROM voice_scores ORDER BY id")] == [
        {"1": 0.9, str(other): 0.6}, {"1": 0.9, str(other): 0.6}, {"1": 0.9, str(other): 0.4}, {"1": 0.8}]


@pytest.mark.parametrize("word", ["unknown", "Unknown "])
def test_a_named_person_never_takes_the_unknown_ones_place(store, word):
    unknown = store.unknown_person_id()
    pat = store.find_or_create_person("Pat", word)
    assert pat != unknown and [p.name for p in store.list_people() if p.id == pat] == ["Pat"]
