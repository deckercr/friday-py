import csv
import os
import sys
from datetime import datetime

import psycopg

_BLANK_MESSAGES = """
    UPDATE messages m
    SET content = NULL,
        embedding = NULL,
        embedding_model = NULL,
        forgotten_at = coalesce(m.forgotten_at, l.forgotten_at)
    FROM (
        SELECT row_id, min(forgotten_at) AS forgotten_at
        FROM forget_log WHERE table_name = 'messages' GROUP BY row_id
    ) l
    WHERE m.id = l.row_id AND (m.content IS NOT NULL OR m.embedding IS NOT NULL)
"""

# Facts come back with a restore. Detach survivors that point at a forgotten fact
# (an older version of something still kept), then delete the forgotten ones.
_CLEAR_POINTERS = """
    UPDATE memories SET replaced_by = NULL
    WHERE replaced_by IN (SELECT row_id FROM forget_log WHERE table_name = 'memories')
      AND id NOT IN (SELECT row_id FROM forget_log WHERE table_name = 'memories')
"""
_DELETE_FACTS = """
    DELETE FROM memories WHERE id IN (SELECT row_id FROM forget_log WHERE table_name = 'memories')
"""

# After a restore the id sequences are back at the dump's values, so ids forgotten
# since the dump would be handed to new rows, and the next replay would blank or
# delete them. Move each sequence past every forgotten id of its table.
_ADVANCE_IDS = """
    SELECT setval('{table}_id_seq', greatest(
        (SELECT coalesce(max(id), 1) FROM {table}),
        (SELECT coalesce(max(row_id), 1) FROM forget_log WHERE table_name = '{table}')
    ))
"""


def reapply_forget_log(conn: psycopg.Connection) -> int:
    """Blank every message and delete every fact the forget log names; return how many
    message rows still held text or a vector (a vector can outlive its text if it was
    written mid-forget).

    Run after restoring a backup so text forgotten since the dump cannot come back.
    Safe to repeat: a second run finds nothing left to blank and returns 0.
    """
    with conn.transaction():
        tables = {r[0] for r in conn.execute("SELECT DISTINCT table_name FROM forget_log")}
        unknown = tables - {"messages", "memories"}
        if unknown:
            raise ValueError(f"forget_log names unknown tables: {sorted(unknown)}")
        conn.execute(_CLEAR_POINTERS)
        conn.execute(_DELETE_FACTS)
        return conn.execute(_BLANK_MESSAGES).rowcount


def export_forget_log(conn: psycopg.Connection) -> list[tuple[str, int, datetime]]:
    """Every forget_log entry as (table_name, row_id, forgotten_at). Ids only, never text."""
    return conn.execute(
        "SELECT table_name, row_id, forgotten_at FROM forget_log ORDER BY id"
    ).fetchall()


def import_forget_log(conn: psycopg.Connection, rows: list[tuple[str, int, datetime]]) -> int:
    """Append saved entries to forget_log, then move the message and fact id
    sequences past every forgotten id so no new row can reuse one. Duplicates are fine; replay aggregates them."""
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO forget_log (table_name, row_id, forgotten_at) VALUES (%s, %s, %s)",
                rows,
            )
        for table in ("messages", "memories"):
            conn.execute(_ADVANCE_IDS.format(table=table))
    return len(rows)


def _write_csv(path: str, rows) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows((t, r, at.isoformat()) for t, r, at in rows)


def _read_csv(path: str) -> list[tuple[str, int, datetime]]:
    with open(path, newline="") as f:
        return [(t, int(r), datetime.fromisoformat(at)) for t, r, at in csv.reader(f)]


if __name__ == "__main__":
    args = sys.argv[1:]
    with psycopg.connect(os.environ["FRIDAY_DATABASE_URL"]) as conn:
        if len(args) == 2 and args[0] == "--export":
            _write_csv(args[1], export_forget_log(conn))
        elif len(args) == 2 and args[0] == "--import":
            import_forget_log(conn, _read_csv(args[1]))
        elif not args:
            print(reapply_forget_log(conn))
        else:
            sys.exit("usage: python -m app.memory.forget_log [--export FILE | --import FILE]")
