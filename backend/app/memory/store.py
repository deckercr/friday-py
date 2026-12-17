from datetime import datetime

from psycopg_pool import ConnectionPool


class Store:
    """SQL access to the conversation archive. The caller owns the pool's lifetime."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool

    def start_conversation(self, speaker_id: int, client: str, at: datetime) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO conversations (speaker_id, client, started_at, last_turn_at) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (speaker_id, client, at, at),
            ).fetchone()
        return row[0]

    def touch_conversation(self, conversation_id: int, at: datetime) -> bool:
        with self._pool.connection() as conn:
            cur = conn.execute(
                "UPDATE conversations SET last_turn_at = %s WHERE id = %s AND ended_at IS NULL",
                (at, conversation_id),
            )
            return cur.rowcount > 0

    def add_message(
        self, conversation_id: int, speaker_id: int, role: str, content: str, at: datetime
    ) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO messages (conversation_id, speaker_id, role, content, created_at) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (conversation_id, speaker_id, role, content, at),
            ).fetchone()
        return row[0]

    def add_turn(
        self, conversation_id: int, speaker_id: int, user_text: str, assistant_text: str, at: datetime
    ) -> tuple[int, int]:
        """Insert the user and assistant messages of one turn in a single transaction."""
        sql = (
            "INSERT INTO messages (conversation_id, speaker_id, role, content, created_at) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id"
        )
        with self._pool.connection() as conn:
            user_id = conn.execute(
                sql, (conversation_id, speaker_id, "user", user_text, at)
            ).fetchone()[0]
            assistant_id = conn.execute(
                sql, (conversation_id, speaker_id, "assistant", assistant_text, at)
            ).fetchone()[0]
        return user_id, assistant_id

    def end_conversation(self, conversation_id: int) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE conversations SET ended_at = last_turn_at "
                "WHERE id = %s AND ended_at IS NULL",
                (conversation_id,),
            )

    def close_idle(self, before: datetime) -> int:
        with self._pool.connection() as conn:
            cur = conn.execute(
                "UPDATE conversations SET ended_at = last_turn_at "
                "WHERE ended_at IS NULL AND last_turn_at < %s",
                (before,),
            )
            return cur.rowcount

    def unembedded_messages(self, limit: int) -> list[tuple[int, str]]:
        with self._pool.connection() as conn:
            return conn.execute(
                "SELECT id, content FROM messages "
                "WHERE embedding IS NULL AND forgotten_at IS NULL AND embed_failed_at IS NULL "
                "ORDER BY id LIMIT %s",
                (limit,),
            ).fetchall()

    def set_embeddings(self, rows: list[tuple[int, list[float]]], model: str) -> None:
        """Store vectors in one transaction. A message forgotten while it was being
        embedded is skipped, so its vector never outlives its text."""
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE messages SET embedding = %s, embedding_model = %s "
                    "WHERE id = %s AND forgotten_at IS NULL",
                    [(vector, model, message_id) for message_id, vector in rows],
                )

    def mark_embed_failed(self, message_ids: list[int]) -> None:
        """Take messages that cannot be embedded out of the embedding queue."""
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE messages SET embed_failed_at = now() WHERE id = ANY(%s)",
                (message_ids,),
            )
