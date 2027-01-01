import pytest
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.memory.voicelevels import Levels, VoiceLevels


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def levels(pool):
    return VoiceLevels(pool)


@pytest.fixture
def person2(pool):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Allie', 'family') RETURNING id"
        ).fetchone()[0]


@pytest.fixture
def scores(pool):
    def add(best, best_score, others=None):
        table = {str(best): best_score, **{str(k): v for k, v in (others or {}).items()}}
        with pool.connection() as conn:
            conn.execute(
                "INSERT INTO voice_scores (mic, reason, speech_seconds, best_person_id,"
                " best_score, scores) VALUES ('yeti', 'scored', 2, %s, %s, %s)",
                (best, best_score, Jsonb(table)),
            )
    return add


def test_defaults_when_nothing_set(levels):
    assert levels.for_person(1) == Levels(0.50, 0.35, own=False)
    assert levels.household() == Levels(0.50, 0.35, own=False)


def test_household_then_own_then_undo(levels, person2):
    levels.apply(None, {"strong": 0.55}, changed_by=1)
    assert levels.for_person(person2).strong == 0.55
    assert not levels.for_person(person2).own
    g = levels.apply(person2, {"strong": 0.45, "between": 0.35}, changed_by=person2)
    assert levels.for_person(person2) == Levels(0.45, 0.35, own=True)
    levels.apply(None, {"strong": 0.60}, changed_by=1)
    assert levels.for_person(person2).strong == 0.45
    levels.undo(g)
    assert levels.for_person(person2).strong == 0.60
    assert not levels.for_person(person2).own


def test_last_change_walks_back_one_group_at_a_time(levels):
    assert levels.last_change(None) is None
    levels.apply(None, {"strong": 0.55}, changed_by=1)
    g2 = levels.apply(None, {"strong": 0.60, "between": 0.40}, changed_by=1)
    last = levels.last_change(None)
    assert {(r.level, round(r.old_value, 2), round(r.new_value, 2)) for r in last} == {
        ("strong", 0.55, 0.60), ("between", 0.35, 0.40)}
    assert {r.change_group for r in last} == {g2}
    levels.undo(g2)
    assert [(r.level, round(r.new_value, 2)) for r in levels.last_change(None)] == [("strong", 0.55)]


def test_inheriting_lists_enrolled_people_without_own_levels(levels, prints_with_people):
    p1, p2 = prints_with_people
    assert levels.inheriting() == [p1, p2]
    levels.apply(p2, {"strong": 0.45}, changed_by=p2)
    assert levels.inheriting() == [p1]


@pytest.fixture
def prints_with_people(pool, person2):
    with pool.connection() as conn:
        for pid in (1, person2):
            conn.execute(
                "INSERT INTO voice_prints (person_id, kind, mic, embedding, speech_seconds, model)"
                " VALUES (%s, 'anchor', 'yeti', %s, 2, 'm')", (pid, [0.0] * 256),
            )
    return 1, person2


def test_floor_counts_only_strong_rows_of_someone_else(levels, scores, prints_with_people):
    p2 = prints_with_people[1]
    scores(best=1, best_score=0.70, others={p2: 0.41})
    scores(best=1, best_score=0.40, others={p2: 0.48})
    scores(best=p2, best_score=0.80, others={1: 0.30})
    assert levels.floor(p2) == pytest.approx(0.41)
    assert levels.floor(1) == pytest.approx(0.30)
    assert levels.household_floor() == pytest.approx(0.41)


def test_no_floor_without_other_voices(levels):
    assert levels.floor(1) is None
    assert levels.household_floor() is None


def test_recent_average_last_20_strong_rows(levels, scores):
    for _ in range(25):
        scores(best=1, best_score=0.6)
    scores(best=1, best_score=0.3)
    for _ in range(20):
        scores(best=1, best_score=0.8)
    assert levels.recent_average(1) == pytest.approx(0.8)
    assert levels.recent_average(99) is None


def test_recent_average_mixes_window(levels, scores):
    for _ in range(5):
        scores(best=1, best_score=0.6)
    for _ in range(15):
        scores(best=1, best_score=0.8)
    scores(best=1, best_score=0.2)
    assert levels.recent_average(1) == pytest.approx((5 * 0.6 + 15 * 0.8) / 20)


def test_write_uses_statement_timeout(pool, levels, monkeypatch):
    seen = []
    real = levels._pool.connection

    class Spy:
        def __init__(self, cm):
            self.cm = cm

        def __enter__(self):
            self.conn = self.cm.__enter__()
            real_execute = self.conn.execute

            def execute(sql, *a, **k):
                cur = real_execute(sql, *a, **k)
                if str(sql).startswith("INSERT INTO voice_levels"):
                    seen.append(real_execute("SHOW statement_timeout").fetchone()[0])
                return cur
            # psycopg connections use slots-free classes; wrap via proxy
            self.proxy = type("P", (), {
                "execute": staticmethod(execute),
                "transaction": self.conn.transaction,
            })()
            return self.proxy

        def __exit__(self, *exc):
            return self.cm.__exit__(*exc)

    monkeypatch.setattr(levels._pool, "connection", lambda *a, **k: Spy(real(*a, **k)))
    levels.apply(None, {"strong": 0.55}, changed_by=1)
    assert seen == ["5s"]


def test_recent_only_person_is_not_inheriting_or_in_floor(pool, levels, scores, prints_with_people):
    with pool.connection() as conn:
        pid = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Kid', 'family') RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO voice_prints (person_id, kind, mic, embedding, speech_seconds, model)"
            " VALUES (%s, 'recent', 'yeti', %s, 2, 'm')", (pid, [0.0] * 256),
        )
    assert pid not in levels.inheriting()
    scores(best=1, best_score=0.70, others={pid: 0.99})
    assert levels.household_floor() is None or levels.household_floor() < 0.99


def test_read_racing_a_write_does_not_cache_stale_value(levels, monkeypatch):
    real_load = levels._load

    def racing_load(scope):
        monkeypatch.setattr(levels, "_load", real_load)
        result = real_load(scope)
        levels.apply(None, {"strong": 0.60}, changed_by=1)  # write lands after the read
        return result

    monkeypatch.setattr(levels, "_load", racing_load)
    assert levels.household().strong == 0.50  # the stale read itself
    monkeypatch.setattr(levels, "_load", real_load)
    assert levels.household().strong == 0.60  # but it was not cached


def test_has_other_changes(levels):
    g1 = levels.apply(None, {"strong": 0.55}, changed_by=1)
    assert not levels.has_other_changes(None, g1)
    g2 = levels.apply(None, {"strong": 0.60}, changed_by=1)
    assert levels.has_other_changes(None, g2)
    levels.undo(g1)
    assert not levels.has_other_changes(None, g2)


def test_recent_changes_lists_groups_with_undo_times(levels):
    first = levels.apply(1, {"strong": 0.51, "between": 0.35}, 1)
    levels.apply(None, {"strong": 0.50, "between": 0.36}, 1)
    third = levels.apply(1, {"strong": 0.52, "between": 0.35}, 1)
    levels.undo(third)
    entries, earlier = levels.recent_changes([1])
    assert earlier == 0 and len(entries) == 2
    assert entries[0].moves == [("strong", 0.5, pytest.approx(0.51))] and not entries[0].undone
    assert entries[1].undone and entries[1].undone_at is not None
    both, _ = levels.recent_changes([1, None])
    assert [e.scope_person_id for e in both] == [1, None, 1]
    assert both[1].moves == [("between", pytest.approx(0.35), pytest.approx(0.36))]
    newest, earlier = levels.recent_changes([1, None], limit=2)
    assert earlier == 1 and newest[0].scope_person_id is None
    assert first  # the group ids are real
