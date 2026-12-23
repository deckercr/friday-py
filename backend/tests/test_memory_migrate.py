import psycopg
import pytest

from app.memory.migrate import apply_migrations


def test_first_run_applies_every_migration(fresh_conn):
    assert apply_migrations(fresh_conn) == [
        "001_archive", "002_embed_failures", "003_memories", "004_extraction",
        "005_people_unique", "006_messages_interrupted", "007_voiceid",
        "008_voice_levels", "009_voice_level_undone_at",
        "010_privacy_by_voice"]


def test_second_run_applies_nothing(fresh_conn):
    apply_migrations(fresh_conn)
    assert apply_migrations(fresh_conn) == []


def test_primary_user_is_person_one(db_url):
    with psycopg.connect(db_url) as c:
        rows = c.execute("select id, name, relationship from people").fetchall()
    assert rows == [(1, None, "primary user"), (2, None, "unknown")]


def test_embedding_column_rejects_wrong_dimension(db_url):
    with psycopg.connect(db_url) as c:
        conv_id = c.execute(
            "insert into conversations (speaker_id, client, started_at, last_turn_at)"
            " values (1, 'tray', now(), now()) returning id"
        ).fetchone()[0]
        msg_id = c.execute(
            "insert into messages (conversation_id, speaker_id, role, content, created_at)"
            " values (%s, 1, 'user', 'hello', now()) returning id",
            (conv_id,),
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.DataException):
            c.execute("update messages set embedding = '[1,2,3]' where id = %s", (msg_id,))


@pytest.mark.parametrize(
    "url, allowed",
    [
        ("postgresql://postgres:test@localhost:55432/postgres", True),
        ("postgresql://me@localhost/friday_test", True),
        ("postgresql://me@test-db/friday", True),
        ("postgresql:///friday", False),
        ("postgresql://me:test@localhost:5432/friday", False),
    ],
)
def test_fixtures_only_reset_a_test_database(url, allowed):
    from tests.conftest import _looks_like_a_test_database

    assert _looks_like_a_test_database(url) is allowed
