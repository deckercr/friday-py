import psycopg
import pytest

from app.memory.forget_log import reapply_forget_log


def _add_message(conn, content="secret", embedded=True):
    conv_id = conn.execute(
        "insert into conversations (speaker_id, client, started_at, last_turn_at)"
        " values (1, 'tray', now(), now()) returning id"
    ).fetchone()[0]
    msg_id = conn.execute(
        "insert into messages (conversation_id, speaker_id, role, content, created_at)"
        " values (%s, 1, 'user', %s, now()) returning id",
        (conv_id, content),
    ).fetchone()[0]
    if embedded:
        vec = "[" + ",".join(["0.1"] * 1024) + "]"
        conn.execute(
            "update messages set embedding = %s::vector, embedding_model = 'm' where id = %s",
            (vec, msg_id),
        )
    return msg_id


def _row(conn, msg_id):
    return conn.execute(
        "select content, embedding, embedding_model, forgotten_at from messages where id = %s",
        (msg_id,),
    ).fetchone()


def test_reapply_blanks_forgotten_messages(db_url):
    with psycopg.connect(db_url) as conn:
        forgotten = _add_message(conn)
        kept = _add_message(conn, content="keep me")
        conn.execute("insert into forget_log (table_name, row_id) values ('messages', %s)", (forgotten,))
        conn.commit()

        assert reapply_forget_log(conn) == 1

        assert _row(conn, forgotten)[:3] == (None, None, None)
        assert _row(conn, forgotten)[3] is not None
        assert _row(conn, kept)[0] == "keep me"


def test_reapply_is_idempotent(db_url):
    with psycopg.connect(db_url) as conn:
        msg_id = _add_message(conn)
        conn.execute("insert into forget_log (table_name, row_id) values ('messages', %s)", (msg_id,))
        conn.commit()

        assert reapply_forget_log(conn) == 1
        first = _row(conn, msg_id)
        assert reapply_forget_log(conn) == 0
        assert _row(conn, msg_id) == first
        assert first[0] is None


def test_reapply_rejects_unknown_table(db_url):
    with psycopg.connect(db_url) as conn:
        conn.execute("insert into forget_log (table_name, row_id) values ('nope', 1)")
        conn.commit()
        with pytest.raises(ValueError):
            reapply_forget_log(conn)
