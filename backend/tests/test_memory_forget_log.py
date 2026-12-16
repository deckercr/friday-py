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


def test_restore_of_old_dump_keeps_later_forgets_forgotten(db_url, tmp_path):
    from app.memory.forget_log import _read_csv, _write_csv, export_forget_log, import_forget_log

    with psycopg.connect(db_url) as conn:
        msg_id = _add_message(conn)
        conn.commit()
        # The dump is taken here: text present, forget log empty.
        # Afterwards the message is forgotten in the live database.
        conn.execute("insert into forget_log (table_name, row_id) values ('messages', %s)", (msg_id,))
        conn.execute(
            "update messages set content = null, embedding = null, embedding_model = null,"
            " forgotten_at = now() where id = %s",
            (msg_id,),
        )
        # A message written after the dump, then forgotten: its id is above the dump's max.
        later_id = _add_message(conn, content="later secret")
        conn.execute("insert into forget_log (table_name, row_id) values ('messages', %s)", (later_id,))
        conn.execute(
            "update messages set content = null, embedding = null, embedding_model = null,"
            " forgotten_at = now() where id = %s",
            (later_id,),
        )
        conn.commit()

        # restore.sh: snapshot the live log before the restore.
        snapshot = tmp_path / "forget.csv"
        _write_csv(str(snapshot), export_forget_log(conn))

        # pg_restore of the old dump: text is back, the log is the dump's (empty), the
        # later message does not exist and the id sequence is back at the dump's value.
        conn.execute("delete from forget_log")
        conn.execute("delete from messages where id = %s", (later_id,))
        conn.execute("select setval('messages_id_seq', %s)", (msg_id,))
        conn.execute("update messages set content = 'secret', forgotten_at = null where id = %s", (msg_id,))
        conn.commit()
        assert reapply_forget_log(conn) == 0
        assert _row(conn, msg_id)[0] == "secret"

        # Re-insert the snapshot, then replay.
        import_forget_log(conn, _read_csv(str(snapshot)))
        assert reapply_forget_log(conn) == 1
        assert _row(conn, msg_id)[:3] == (None, None, None)
        assert _row(conn, msg_id)[3] is not None

        # New messages never reuse a forgotten id, so a later replay leaves them alone.
        new_id = _add_message(conn, content="new after restore")
        conn.commit()
        assert new_id > later_id
        assert reapply_forget_log(conn) == 0
        assert _row(conn, new_id)[0] == "new after restore"
        assert _row(conn, new_id)[1] is not None


def test_reapply_clears_a_vector_left_on_a_forgotten_message(db_url):
    with psycopg.connect(db_url) as conn:
        msg_id = _add_message(conn)
        conn.execute("insert into forget_log (table_name, row_id) values ('messages', %s)", (msg_id,))
        # Forgotten, but the embed worker wrote the vector back afterwards.
        conn.execute("update messages set content = null, forgotten_at = now() where id = %s", (msg_id,))
        conn.commit()

        assert reapply_forget_log(conn) == 1
        assert _row(conn, msg_id)[:3] == (None, None, None)
