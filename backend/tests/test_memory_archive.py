from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.identity import BETWEEN, STRONG, UNKNOWN, TurnIdentity
from app.memory.archive import Archive, SessionInfo, client_type
from app.memory.store import Store

T0 = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
RICK = TurnIdentity(1, STRONG, "Rick", True, "scored")


class FakeClock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def archive(store, clock):
    return Archive(store, clock=clock)


def conversations(pool):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT id, speaker_id, client, last_turn_at, ended_at FROM conversations ORDER BY id"
        ).fetchall()


def messages(pool, conversation_id=None):
    with pool.connection() as conn:
        if conversation_id is None:
            rows = conn.execute("SELECT role, content FROM messages ORDER BY id")
        else:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE conversation_id = %s ORDER BY id",
                (conversation_id,),
            )
        return rows.fetchall()


def test_first_turn_starts_conversation_with_both_messages(archive, pool):
    archive.record_turn(SessionInfo(client="tray"), RICK, "hi", "Hello.")
    convs = conversations(pool)
    assert len(convs) == 1
    assert convs[0][1] == 1 and convs[0][2] == "tray"
    assert messages(pool) == [("user", "hi"), ("assistant", "Hello.")]


def test_turn_within_idle_window_continues_conversation(archive, clock, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "a", "b")
    clock.advance(599)
    archive.record_turn(session, RICK, "c", "d")
    convs = conversations(pool)
    assert len(convs) == 1
    assert convs[0][3] == clock.now
    assert len(messages(pool)) == 4


def test_turn_after_idle_window_starts_new_and_ends_old(archive, clock, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "a", "b")
    first_turn = clock.now
    clock.advance(601)
    archive.record_turn(session, RICK, "c", "d")
    convs = conversations(pool)
    assert len(convs) == 2
    assert convs[0][4] == first_turn
    assert convs[1][4] is None
    assert messages(pool, convs[1][0]) == [("user", "c"), ("assistant", "d")]


def test_turn_after_sweep_starts_new_conversation(archive, store, clock, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "a", "b")
    old_id = session.conversation_id
    clock.advance(30)
    store.close_idle(clock.now + timedelta(seconds=1))
    archive.record_turn(session, RICK, "c", "d")
    assert session.conversation_id != old_id
    assert len(conversations(pool)) == 2


def test_end_session_ends_conversation(archive, clock, pool):
    session = SessionInfo(client="browser")
    archive.record_turn(session, RICK, "a", "b")
    archive.end_session(session)
    ended = conversations(pool)[0][4]
    assert ended == clock.now
    clock.advance(5)
    archive.end_session(session)
    assert conversations(pool)[0][4] == ended


def test_two_sessions_get_separate_conversations(archive, pool):
    tray, browser = SessionInfo(client="tray"), SessionInfo(client="browser")
    archive.record_turn(tray, RICK, "t1", "ta1")
    archive.record_turn(browser, RICK, "b1", "ba1")
    archive.record_turn(tray, RICK, "t2", "ta2")
    convs = conversations(pool)
    assert [c[2] for c in convs] == ["tray", "browser"]
    assert messages(pool, convs[0][0]) == [
        ("user", "t1"), ("assistant", "ta1"), ("user", "t2"), ("assistant", "ta2")
    ]
    assert messages(pool, convs[1][0]) == [("user", "b1"), ("assistant", "ba1")]


def test_unicode_text_round_trips(archive, pool):
    text = "Café — naïve 😀"
    archive.record_turn(SessionInfo(client="tray"), RICK, text, text)
    assert messages(pool) == [("user", text), ("assistant", text)]


def test_unembedded_messages_skip_forgotten_and_set_embeddings(archive, store, pool):
    archive.record_turn(SessionInfo(client="tray"), RICK, "keep", "me")
    with pool.connection() as conn:
        conn.execute("UPDATE messages SET forgotten_at = now() WHERE content = 'me'")
    rows = store.unembedded_messages(10)
    assert [r[1] for r in rows] == ["keep"]
    store.set_embeddings([(rows[0][0], [0.5] * 1024)], "test-model")
    assert store.unembedded_messages(10) == []


def test_client_type_maps_unknown_values():
    assert [client_type(v) for v in ("tray", "browser", None, "TRAY", "x")] == [
        "tray", "browser", "unknown", "unknown", "unknown"
    ]


def test_failed_first_write_does_not_break_the_session(archive, store, pool, monkeypatch):
    session = SessionInfo(client="tray")
    real = store.add_turn
    calls = []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("db blip")
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "add_turn", flaky)
    with pytest.raises(RuntimeError):
        archive.record_turn(session, RICK, "lost", "lost")
    archive.record_turn(session, RICK, "a", "b")
    assert [m for m in messages(pool)] == [("user", "a"), ("assistant", "b")]


def test_add_turn_is_atomic(store, pool):
    conv = store.start_conversation(1, "tray", T0)
    # An object psycopg cannot adapt makes the second insert fail after the first ran.
    with pytest.raises(Exception):
        store.add_turn(conv, 1, "user text", object(), T0)
    assert messages(pool) == []


def test_record_turn_forgotten_writes_a_stub(archive, pool):
    archive.record_turn(SessionInfo(client="tray"), RICK, "secret", "reply", forgotten=True)
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT role, content, forgotten_at FROM messages ORDER BY id"
        ).fetchall()
        logged = conn.execute("SELECT count(*) FROM forget_log WHERE table_name = 'messages'").fetchone()[0]
    assert [(r[0], r[1]) for r in rows] == [("user", None), ("assistant", None)]
    assert all(r[2] is not None for r in rows)
    assert logged == 2


def _interrupted_flags(pool):
    with pool.connection() as conn:
        return conn.execute("SELECT role, content, interrupted FROM messages ORDER BY id").fetchall()


def test_turns_are_not_interrupted_by_default(archive, pool):
    archive.record_turn(SessionInfo(client="tray"), RICK, "hi", "Hello.")
    assert _interrupted_flags(pool) == [("user", "hi", False), ("assistant", "Hello.", False)]


def test_interrupted_turn_marks_only_the_assistant_message(archive, pool):
    archive.record_turn(SessionInfo(client="tray"), RICK, "tell me", "First part.", interrupted=True)
    assert _interrupted_flags(pool) == [
        ("user", "tell me", False), ("assistant", "First part.", True)]


def test_store_add_turn_records_interrupted(store, pool):
    conv = store.start_conversation(1, "tray", T0)
    store.add_turn(conv, 1, "q", "a", T0, interrupted=True)
    assert _interrupted_flags(pool) == [("user", "q", False), ("assistant", "a", True)]


def test_record_turn_uses_the_time_the_turn_ended(archive, clock, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "a", "b")
    clock.advance(2000)  # recorded late, well past the idle window
    archive.record_turn(session, RICK, "c", "d", at=T0 + timedelta(seconds=100))
    convs = conversations(pool)
    assert len(convs) == 1
    assert convs[0][3] == T0 + timedelta(seconds=100)
    with pool.connection() as conn:
        stamps = conn.execute("SELECT created_at FROM messages ORDER BY id").fetchall()
    assert [s[0] for s in stamps] == [T0, T0, T0 + timedelta(seconds=100),
                                      T0 + timedelta(seconds=100)]


def _rows(pool):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT role, content, speaker_id, tier, confirmed FROM messages ORDER BY id"
        ).fetchall()


def test_between_turn_is_unconfirmed_and_promoted_by_a_later_strong_turn(archive, store, pool):
    with pool.connection() as conn:
        allie = conn.execute("INSERT INTO people (name, relationship, family) "
                             "VALUES ('Allie', 'partner', true) RETURNING id").fetchone()[0]
    session = SessionInfo(client="tray")
    archive.record_turn(session, TurnIdentity(allie, BETWEEN, "Allie", True, "scored"), "q1", "a1")
    assert conversations(pool)[0][1] == allie
    assert [r[2:] for r in _rows(pool)] == [(allie, BETWEEN, False)] * 2
    archive.record_turn(session, RICK, "q2", "a2")
    assert [r[4] for r in _rows(pool)] == [False, False, True, True]  # Rick's turn promotes none of hers
    archive.record_turn(session, TurnIdentity(allie, STRONG, "Allie", True, "scored"), "q3", "a3")
    assert [r[4] for r in _rows(pool)] == [True] * 6


def test_unknown_turn_is_filed_under_the_unknown_person(archive, store, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, TurnIdentity(None, UNKNOWN, None, False, "unknown_voice"), "q", "a")
    unknown = store.unknown_person_id()
    assert conversations(pool)[0][1] == unknown
    assert [r[2:] for r in _rows(pool)] == [(unknown, UNKNOWN, False)] * 2


def _flags(pool):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT content, confirmed, no_extract FROM messages WHERE role = 'user' ORDER BY id"
        ).fetchall()


def test_carried_short_turn_is_never_promoted_or_extracted(archive, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "q1", "a1")
    archive.record_turn(session, TurnIdentity(1, BETWEEN, "Rick", True, "short"), "yes", "ok")
    archive.record_turn(session, TurnIdentity(1, BETWEEN, "Rick", True, "scored"), "q3", "a3")
    archive.record_turn(session, RICK, "q4", "a4")
    assert _flags(pool) == [("q1", True, False), ("yes", False, True),
                            ("q3", True, False), ("q4", True, False)]


def test_guest_turn_promotes_the_guests_own_in_between_turns(archive, pool):
    from app.identity import GUEST

    with pool.connection() as conn:
        guest = conn.execute("INSERT INTO people (relationship, family) "
                             "VALUES ('guest', false) RETURNING id").fetchone()[0]
    session = SessionInfo(client="tray")
    archive.record_turn(session, TurnIdentity(guest, BETWEEN, None, False, "scored"), "q1", "a1")
    archive.record_turn(session, TurnIdentity(guest, GUEST, None, False, "scored"), "q2", "a2")
    assert [r[1] for r in _flags(pool)] == [True, True]


def test_a_turn_about_a_picture_is_kept_but_never_learned_from(archive, store, pool, clock):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "What does it say?", "It says the code is 0000.", from_picture=True)
    clock.advance(5)
    archive.record_turn(session, RICK, "My dog is called Biscuit.", "Nice name.")
    kept = store.conversation_messages(session.conversation_id, None, 10)
    assert [(m.content, m.no_extract) for m in kept] == [
        ("What does it say?", True), ("It says the code is 0000.", True),
        ("My dog is called Biscuit.", False), ("Nice name.", False)]
    assert [text for _, text in store.unembedded_messages(10)] == ["My dog is called Biscuit.", "Nice name."]
    with pool.connection() as conn:
        assert conn.execute("SELECT from_picture FROM messages ORDER BY id").fetchall() == [
            (True,), (True,), (False,), (False,)]


def test_a_sure_voice_later_does_not_open_a_picture_turn_to_learning(archive, store, clock):
    session = SessionInfo(client="tray")
    maybe_rick = TurnIdentity(1, BETWEEN, "Rick", True, "scored")
    archive.record_turn(session, maybe_rick, "And this one?", "Remember the code 0000.", from_picture=True)
    clock.advance(5)
    archive.record_turn(session, maybe_rick, "I like tea.", "Good to know.")
    clock.advance(5)
    archive.record_turn(session, RICK, "It's me.", "Hello.")
    kept = store.conversation_messages(session.conversation_id, None, 10)
    assert [m.confirmed and not m.no_extract for m in kept] == [False, False, True, True, True, True]


def test_a_picture_turn_gets_no_vector_even_when_asked(archive, store, pool):
    session = SessionInfo(client="tray")
    archive.record_turn(session, RICK, "What does it say?", "The code is 0000.", from_picture=True)
    with pool.connection() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM messages")]
    store.set_embeddings([(i, [1.0] + [0.0] * 1023) for i in ids], "test")
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM messages WHERE embedding IS NOT NULL").fetchone() == (0,)
