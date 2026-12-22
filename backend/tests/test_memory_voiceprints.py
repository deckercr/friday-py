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
