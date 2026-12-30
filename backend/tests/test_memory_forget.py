import threading
import time
from datetime import datetime, timedelta, timezone

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.store import Store
from app.memory.visibility import visible_layers

T0 = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
VIS = visible_layers(1)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def vec(*head):
    return [float(x) for x in head] + [0.0] * (1024 - len(head))


def add_fact(pool, text, layer="person", owner=1, replaced_by=None, embedding=None):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, replaced_by, embedding, "
            "embedding_model) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (layer, owner if layer == "person" else None, text, replaced_by, embedding,
             "m" if embedding is not None else None),
        ).fetchone()[0]


def add_exchange(store, pool, user_text, cid=None, at=T0, embedding=None):
    cid = cid or store.start_conversation(1, "tray", at)
    u, a = store.add_turn(cid, 1, user_text, "reply to " + user_text, at)
    if embedding is not None:
        with pool.connection() as conn:
            conn.execute(
                "UPDATE messages SET embedding = %s, embedding_model = 'm' WHERE id = %s",
                (embedding, u),
            )
    return cid, u, a


def message(pool, mid):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT content, embedding, embedding_model, forgotten_at FROM messages WHERE id = %s",
            (mid,),
        ).fetchone()


def logged(pool, table):
    with pool.connection() as conn:
        return sorted(
            r[0] for r in conn.execute("SELECT row_id FROM forget_log WHERE table_name = %s", (table,))
        )


def fact_ids(pool):
    with pool.connection() as conn:
        return {r[0] for r in conn.execute("SELECT id FROM memories")}


def test_forget_deletes_fact_and_its_history(store, pool):
    a = add_fact(pool, "likes tea")
    c = add_fact(pool, "likes coffee")
    b = add_fact(pool, "likes cocoa", replaced_by=c)
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET replaced_by = %s WHERE id = %s", (b, a))
    result = store.forget(1, VIS, [c], [], T0, 0.75)
    assert result.fact_ids == sorted([a, b, c])
    assert not ({a, b, c} & fact_ids(pool))
    assert logged(pool, "memories") == sorted([a, b, c])


def test_forget_ignores_invisible_and_missing_facts(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (relationship) VALUES ('guest') RETURNING id"
        ).fetchone()[0]
    private = add_fact(pool, "secret", owner=other)
    old_private = add_fact(pool, "old secret", owner=other, replaced_by=private)
    result = store.forget(1, VIS, [private, old_private, 9999], [], T0, 0.75)
    assert result.fact_ids == []
    assert {private, old_private} <= fact_ids(pool)
    assert logged(pool, "memories") == []


def test_forget_of_a_replaced_id_resolves_to_the_current_version(store, pool):
    new = add_fact(pool, "new")
    old = add_fact(pool, "old", replaced_by=new)
    result = store.forget(1, VIS, [old], [], T0, 0.75)
    assert result.fact_ids == sorted([old, new])
    assert not ({old, new} & fact_ids(pool))


def test_forget_blanks_exchanges_matching_terms(store, pool):
    cid, u1, a1 = add_exchange(store, pool, "I'm thinking about a new job", embedding=vec(1))
    _, u2, a2 = add_exchange(store, pool, "what is the weather", cid=cid, at=T0 + timedelta(minutes=1))
    result = store.forget(1, VIS, [], ["new job"], T0, 0.75)
    assert result.message_ids == sorted([u1, a1])
    for mid in (u1, a1):
        content, emb, model, at = message(pool, mid)
        assert content is None and emb is None and model is None and at is not None
    assert message(pool, u2)[0] == "what is the weather"
    assert message(pool, a2)[0] == "reply to what is the weather"
    assert message(pool, u2)[3] is None
    assert logged(pool, "messages") == sorted([u1, a1])


def test_terms_match_whole_words_only(store, pool):
    _, u, a = add_exchange(store, pool, "Jenna came over")
    assert store.forget(1, VIS, [], ["Jen"], T0, 0.75).message_ids == []
    assert message(pool, u)[0] == "Jenna came over"
    assert store.forget(1, VIS, [], ["Jenna"], T0, 0.75).message_ids == sorted([u, a])


def test_terms_are_regex_escaped_and_short_terms_ignored(store, pool):
    _, u1, a1 = add_exchange(store, pool, "call me at (555) 1.2")
    _, u2, _ = add_exchange(store, pool, "call me at x555y 1x2")
    assert store.forget(1, VIS, [], ["ab"], T0, 0.75).message_ids == []
    result = store.forget(1, VIS, [], ["1.2", "(555"], T0, 0.75)
    assert u1 in result.message_ids and a1 in result.message_ids
    assert u2 not in result.message_ids
    assert message(pool, u2)[0] is not None


def test_forget_blanks_messages_similar_to_forgotten_facts(store, pool):
    fact = add_fact(pool, "has a new job", embedding=vec(1))
    _, similar, _ = add_exchange(store, pool, "something unrelated in words", embedding=vec(1))
    _, other, _ = add_exchange(store, pool, "another thing", embedding=vec(0, 1))
    _, bare, _ = add_exchange(store, pool, "no vector here")
    result = store.forget(1, VIS, [fact], [], T0, 0.75)
    assert similar in result.message_ids
    assert other not in result.message_ids and bare not in result.message_ids
    assert message(pool, similar)[0] is None
    assert message(pool, other)[0] is not None


def test_forget_reaches_the_current_conversation(store, pool):
    cid, u, a = add_exchange(store, pool, "my new job starts monday")
    with pool.connection() as conn:
        assert conn.execute(
            "SELECT ended_at FROM conversations WHERE id = %s", (cid,)
        ).fetchone()[0] is None
    assert store.forget(1, VIS, [], ["new job"], T0, 0.75).message_ids == sorted([u, a])
    assert message(pool, u)[0] is None


def test_forget_only_touches_the_speakers_messages(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (relationship) VALUES ('guest') RETURNING id"
        ).fetchone()[0]
    cid = store.start_conversation(other, "tray", T0)
    u, _ = store.add_turn(cid, other, "my new job", "ok", T0)
    assert store.forget(1, VIS, [], ["new job"], T0, 0.75).message_ids == []
    assert message(pool, u)[0] == "my new job"


def test_forgotten_turn_is_stored_as_a_stub(store, pool):
    cid = store.start_conversation(1, "tray", T0)
    u, a = store.add_turn(cid, 1, "secret", "reply", T0 + timedelta(seconds=1), forgotten=True)
    for mid in (u, a):
        content, emb, _, at = message(pool, mid)
        assert content is None and emb is None
        assert at == T0 + timedelta(seconds=1)
    assert logged(pool, "messages") == sorted([u, a])


def run_forget(store, fact, out):
    """Run forget in a thread, keeping its result or its exception for the test."""
    def target():
        try:
            out.append(store.forget(1, VIS, [fact], [], T0, 0.75))
        except Exception as exc:  # reported by the test, not lost in the thread
            out.append(exc)

    return threading.Thread(target=target)


def result(out):
    assert len(out) == 1, "forget did not finish"
    if isinstance(out[0], Exception):
        raise out[0]
    return out[0]


def test_forget_locks_the_fact_so_a_concurrent_update_waits(store, pool, db_url):
    fact = add_fact(pool, "likes tea")
    out = []
    with psycopg.connect(db_url) as holder:
        try:
            holder.execute("SELECT id FROM memories WHERE id = %s FOR UPDATE", (fact,))
            thread = run_forget(store, fact, out)
            thread.start()
            time.sleep(0.5)
            assert thread.is_alive()  # forget is waiting for the row lock
        finally:
            holder.rollback()
    thread.join(5)
    assert result(out).fact_ids == [fact]


def hold_and_replace(holder, fact):
    """In the holder's open transaction, lock `fact` and replace it with a new version."""
    holder.execute("SELECT id FROM memories WHERE id = %s FOR UPDATE", (fact,))
    newer = holder.execute(
        "INSERT INTO memories (owner_layer, owner_person_id, text) VALUES ('person', 1, 'likes cocoa') "
        "RETURNING id"
    ).fetchone()[0]
    holder.execute("UPDATE memories SET replaced_by = %s WHERE id = %s", (newer, fact))
    return newer


def test_forget_follows_a_version_added_before_it_took_the_lock(store, pool, db_url):
    fact = add_fact(pool, "likes tea")
    out = []
    with psycopg.connect(db_url) as holder:
        try:
            newer = hold_and_replace(holder, fact)
            thread = run_forget(store, fact, out)
            thread.start()
            time.sleep(0.5)
            holder.commit()
        finally:
            holder.rollback()
    thread.join(5)
    # The fact was replaced while forget waited: the newer version is forgotten too.
    assert result(out).fact_ids == sorted([fact, newer])
    assert not ({fact, newer} & fact_ids(pool))


def test_forget_fails_rather_than_delete_a_partial_set(store, pool, db_url, monkeypatch):
    monkeypatch.setattr("app.memory.store._FORGET_LOCK_ROUNDS", 1)
    fact = add_fact(pool, "likes tea")
    out = []
    with psycopg.connect(db_url) as holder:
        try:
            newer = hold_and_replace(holder, fact)
            thread = run_forget(store, fact, out)
            thread.start()
            time.sleep(0.5)
            holder.commit()
        finally:
            holder.rollback()
    thread.join(5)
    with pytest.raises(RuntimeError):
        result(out)
    assert {fact, newer} <= fact_ids(pool)
    assert logged(pool, "memories") == []


def test_forget_matches_a_term_only_in_friday_reply(store, pool):
    cid = store.start_conversation(1, "tray", T0)
    u, a = store.add_turn(cid, 1, "what should I do this weekend", "Maybe visit Jenna.", T0)
    _, u2, a2 = add_exchange(store, pool, "unrelated", cid=cid, at=T0 + timedelta(minutes=1))
    result = store.forget(1, VIS, [], ["Jenna"], T0, 0.75)
    assert result.message_ids == sorted([u, a])
    assert message(pool, u)[0] is None and message(pool, a)[0] is None
    assert logged(pool, "messages") == sorted([u, a])
    assert message(pool, u2)[0] == "unrelated"


def test_forget_matches_similarity_on_friday_reply(store, pool):
    fact = add_fact(pool, "has a new job", embedding=vec(1))
    cid, u, a = add_exchange(store, pool, "plain words")
    with pool.connection() as conn:
        conn.execute(
            "UPDATE messages SET embedding = %s, embedding_model = 'm' WHERE id = %s",
            (vec(1), a),
        )
    result = store.forget(1, VIS, [fact], [], T0, 0.75)
    assert result.message_ids == sorted([u, a])


def test_forget_last_exchange_blanks_the_latest_exchange_of_the_conversation(store, pool):
    cid, u1, a1 = add_exchange(store, pool, "first thing")
    _, u2, a2 = add_exchange(store, pool, "second thing", cid=cid, at=T0 + timedelta(minutes=1))
    result = store.forget(1, VIS, [], [], T0 + timedelta(minutes=2), 0.75, last_exchange_of=cid)
    assert result.message_ids == sorted([u2, a2])
    assert message(pool, u1)[0] == "first thing"
    assert logged(pool, "messages") == sorted([u2, a2])


def test_forget_last_exchange_skips_an_already_forgotten_latest_turn(store, pool):
    cid, u1, _ = add_exchange(store, pool, "first thing")
    store.add_turn(cid, 1, "stub", "stub", T0 + timedelta(minutes=1), forgotten=True)
    result = store.forget(1, VIS, [], [], T0 + timedelta(minutes=2), 0.75, last_exchange_of=cid)
    assert result.message_ids == []
    assert message(pool, u1)[0] == "first thing"


def test_forget_warns_with_counts_only_when_blanking_many(store, pool, caplog):
    cid = store.start_conversation(1, "tray", T0)
    for i in range(11):
        store.add_turn(cid, 1, f"my new job {i}", "ok", T0 + timedelta(seconds=i))
    with caplog.at_level("WARNING"):
        result = store.forget(1, VIS, [], ["new job"], T0, 0.75)
    assert len(result.message_ids) == 22
    assert "22" in caplog.text and "new job" not in caplog.text


def test_forget_does_not_warn_for_a_few(store, pool, caplog):
    add_exchange(store, pool, "my new job")
    with caplog.at_level("WARNING"):
        store.forget(1, VIS, [], ["new job"], T0, 0.75)
    assert caplog.text == ""


def test_forget_blanks_only_the_speakers_exchanges_in_a_shared_conversation(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (relationship) VALUES ('family') RETURNING id"
        ).fetchone()[0]
    cid = store.start_conversation(1, "tray", T0)
    mine, _ = store.add_turn(cid, 1, "my new job is secret", "ok", T0)
    theirs, _ = store.add_turn(cid, other, "my new job is exciting", "ok", T0 + timedelta(seconds=5))
    result = store.forget(1, VIS, [], ["new job"], T0, 0.75)
    assert mine in result.message_ids and theirs not in result.message_ids
    assert message(pool, mine)[0] is None
    assert message(pool, theirs)[0] == "my new job is exciting"


def test_a_two_letter_name_can_be_forgotten_and_is_matched_exactly(store, pool):
    _, u, a = add_exchange(store, pool, "Jo's garden is lovely")
    _, other, _ = add_exchange(store, pool, "jo jo is a toy, John and MOJO too")
    assert store.forget(1, VIS, [], ["Jo"], T0, 0.75).message_ids == sorted([u, a])
    assert message(pool, other)[0] is not None


def test_two_letter_words_that_are_no_names_blank_nothing(store, pool):
    add_exchange(store, pool, "It is OK. He said no to us. AI and TV, ab")
    assert store.forget(1, VIS, [], ["It", "OK", "Ok", "He", "No", "is", "AI", "ab", "J.", "4U"], T0, 0.75).message_ids == []


def test_a_word_nearly_every_exchange_holds_blanks_nothing(store, pool):
    _, u, _ = add_exchange(store, pool, "Friday, what do you think of the garden")
    assert store.forget(1, VIS, [], ["the", "Friday", "you"], T0, 0.75).message_ids == []
    assert message(pool, u)[0] is not None
