from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.voiceprints import VoicePrints
from app.voiceid import VoiceMatch


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def prints(pool):
    return VoicePrints(pool)


def vec(i: int) -> list[float]:
    v = [0.0] * 256
    v[i] = 1.0
    return v


def add_person(pool, name="Carrie") -> int:
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO people (name, relationship) VALUES (%s, 'family') RETURNING id", (name,)
        ).fetchone()[0]


def match(person_id=None) -> VoiceMatch:
    return VoiceMatch(
        reason="scored", speech_seconds=2.0, mic="yeti", best_person_id=person_id,
        best_name=None, best_score=0.7, second_person_id=None, second_name=None,
        second_score=None, scores={person_id: 0.7} if person_id else {}, embedding=vec(3),
    )


def test_replace_anchors_replaces_only_that_mic(pool, prints):
    pid = add_person(pool)
    prints.replace_anchors(pid, "yeti", [vec(0), vec(1)], [2.5, 2.5], "m")
    prints.replace_anchors(pid, "laptop", [vec(2)], [2.5], "m")
    prints.replace_anchors(pid, "yeti", [vec(5)], [3.0], "m")
    stored = {(p.mic, p.embedding.index(1.0)) for p in prints.all_prints() if p.person_id == pid}
    assert stored == {("yeti", 5), ("laptop", 2)}
    assert prints.has_anchors(pid)
    assert prints.person_name(pid) == "Carrie"
    assert not prints.has_anchors(pid + 100)


def test_deleting_a_person_deletes_their_prints(pool, prints):
    pid = add_person(pool)
    prints.replace_anchors(pid, "yeti", [vec(0)], [2.5], "m")
    with pool.connection() as conn:
        conn.execute("DELETE FROM people WHERE id = %s", (pid,))
    assert prints.all_prints() == []


def test_record_score_prunes_rows_older_than_14_days(pool, prints):
    pid = add_person(pool)
    old = datetime.now(timezone.utc) - timedelta(days=15)
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO voice_scores (at, mic, reason, speech_seconds, scores)"
            " VALUES (%s, 'yeti', 'scored', 2, '{}')",
            (old,),
        )
    prints.record_score(match(pid), None, "m")
    with pool.connection() as conn:
        rows = conn.execute("SELECT best_person_id, model FROM voice_scores").fetchall()
    assert rows == [(pid, "m")]


def test_has_anchors_on_is_per_mic(pool, prints):
    pid = add_person(pool, "Zed")
    prints.replace_anchors(pid, "mic-a", [vec(0)], [3.0], "m")
    assert prints.has_anchors_on(pid, "mic-a")
    assert not prints.has_anchors_on(pid, "mic-b")


def add_conversation(pool, person_id=1) -> int:
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO conversations (speaker_id, client, started_at, last_turn_at)"
            " VALUES (%s, 'tray', now(), now()) RETURNING id", (person_id,)
        ).fetchone()[0]


def add_score(pool, conv, person, score=0.7, seconds=3.0, mic="yeti", embedding=True) -> int:
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO voice_scores (conversation_id, mic, reason, speech_seconds,"
            " best_person_id, best_score, scores, embedding, model)"
            " VALUES (%s, %s, 'scored', %s, %s, %s, '{}', %s, 'm') RETURNING id",
            (conv, mic, seconds, person, score, vec(4) if embedding else None),
        ).fetchone()[0]


def kinds(pool, person):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT mic, kind, count(*) FROM voice_prints WHERE person_id = %s"
            " GROUP BY mic, kind ORDER BY mic, kind", (person,)
        ).fetchall()


def test_learn_copies_rows_and_caps_at_20_per_mic(pool, prints):
    conv = add_conversation(pool)
    prints.replace_anchors(1, "yeti", [vec(0)], [3.0], "m")
    prints.replace_anchors(1, "laptop", [vec(1)], [3.0], "m")
    first = [add_score(pool, conv, 1, mic="yeti") for _ in range(22)]
    other = add_score(pool, conv, 1, mic="laptop")
    assert prints.learn(1, [other]) == 1
    for i in first:
        assert prints.learn(1, [i]) == 1
    assert kinds(pool, 1) == [
        ("laptop", "anchor", 1), ("laptop", "recent", 1),
        ("yeti", "anchor", 1), ("yeti", "recent", 20),
    ]
    with pool.connection() as conn:
        kept = {r[0] for r in conn.execute(
            "SELECT source_score_id FROM voice_prints WHERE mic = 'yeti' AND kind = 'recent'")}
    assert kept == set(first[2:])


def test_learn_twice_adds_no_duplicates(pool, prints):
    conv = add_conversation(pool)
    for _ in range(3):
        add_score(pool, conv, 1)
    ids = prints.learn_candidates(1, conv, min_score_for=0.5)
    assert len(ids) == 3
    assert prints.learn(1, ids) == len(ids)
    assert prints.learn_candidates(1, conv, min_score_for=0.5) == []
    assert prints.learn(1, ids) == 0


def test_learn_candidates_filters(pool, prints):
    conv = add_conversation(pool)
    other_conv = add_conversation(pool)
    pid = add_person(pool)
    add_score(pool, other_conv, 1)
    add_score(pool, conv, pid)
    add_score(pool, conv, 1, seconds=1.9)
    add_score(pool, conv, 1, score=0.49)
    add_score(pool, conv, 1, embedding=False)
    good = [add_score(pool, conv, 1, score=0.60 + i / 100) for i in range(7)]
    assert prints.learn_candidates(1, conv, min_score_for=0.5) == list(reversed(good))[:5]


def test_forget_learned_since_and_all(pool, prints):
    conv = add_conversation(pool)
    prints.replace_anchors(1, "yeti", [vec(0)], [3.0], "m")
    old, new = add_score(pool, conv, 1), add_score(pool, conv, 1)
    prints.learn(1, [old])
    prints.learn(1, [new])
    with pool.connection() as conn:
        conn.execute("UPDATE voice_prints SET created_at = now() - interval '2 days'"
                     " WHERE source_score_id = %s", (old,))
    since = datetime.now(timezone.utc) - timedelta(days=1)
    assert prints.forget_learned(1, since) == 1
    assert kinds(pool, 1) == [("yeti", "anchor", 1), ("yeti", "recent", 1)]
    assert prints.forget_learned(1, None) == 1
    assert kinds(pool, 1) == [("yeti", "anchor", 1)]


def test_sample_counts_and_any_anchors(pool, prints):
    assert not prints.has_any_anchors()
    conv = add_conversation(pool)
    prints.replace_anchors(1, "yeti", [vec(0), vec(1), vec(2)], [3.0] * 3, "m")
    prints.learn(1, [add_score(pool, conv, 1), add_score(pool, conv, 1)])
    assert prints.sample_counts(1) == {"yeti": (3, 2)}
    assert prints.has_any_anchors()
