import os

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
    WHERE m.id = l.row_id AND m.content IS NOT NULL
"""


def reapply_forget_log(conn: psycopg.Connection) -> int:
    """Blank every row the forget log names; return how many message rows still held text.

    Run after restoring a backup so text forgotten since the dump cannot come back.
    Safe to repeat: a second run finds nothing left to blank and returns 0.
    """
    with conn.transaction():
        tables = {r[0] for r in conn.execute("SELECT DISTINCT table_name FROM forget_log")}
        unknown = tables - {"messages"}
        if unknown:
            raise ValueError(f"forget_log names unknown tables: {sorted(unknown)}")
        return conn.execute(_BLANK_MESSAGES).rowcount


if __name__ == "__main__":
    with psycopg.connect(os.environ["FRIDAY_DATABASE_URL"]) as conn:
        print(reapply_forget_log(conn))
