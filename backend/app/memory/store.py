from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg_pool import ConnectionPool

from app.memory.visibility import Visibility

# Recall runs on the reply path's own threads; a database that stops answering
# must give them back rather than hold them until the connection dies.
RECALL_STATEMENT_TIMEOUT = "1s"


@dataclass
class Fact:
    id: int
    text: str
    owner_layer: str
    core: bool
    similarity: float | None


@dataclass
class Exchange:
    conversation_id: int
    at: datetime
    user_text: str
    assistant_text: str | None
    similarity: float


class Store:
    """SQL access to the conversation archive. The caller owns the pool's lifetime."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool

    @contextmanager
    def _recall_connection(self) -> Iterator[psycopg.Connection]:
        """A connection whose statements are cancelled after RECALL_STATEMENT_TIMEOUT.
        The limit is transaction-local, so the pooled connection goes back unchanged."""
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "SELECT set_config('statement_timeout', %s, true)", (RECALL_STATEMENT_TIMEOUT,)
            )
            yield conn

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

    def unembedded_messages(self, limit: int, table: str = "messages") -> list[tuple[int, str]]:
        """Rows waiting for an embedding, as (id, text)."""
        text_col, forgotten = _queue_table(table)
        with self._pool.connection() as conn:
            return conn.execute(
                f"SELECT id, {text_col} FROM {table} "
                f"WHERE embedding IS NULL AND embed_failed_at IS NULL{forgotten} "
                "ORDER BY id LIMIT %s",
                (limit,),
            ).fetchall()

    def set_embeddings(
        self, rows: list[tuple[int, list[float]]], model: str, table: str = "messages"
    ) -> None:
        """Store vectors in one transaction. A message forgotten while it was being
        embedded is skipped, so its vector never outlives its text."""
        _, forgotten = _queue_table(table)
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    f"UPDATE {table} SET embedding = %s, embedding_model = %s "
                    f"WHERE id = %s{forgotten}",
                    [(vector, model, row_id) for row_id, vector in rows],
                )

    def mark_embed_failed(self, ids: list[int], table: str = "messages") -> None:
        """Take rows that cannot be embedded out of the embedding queue."""
        _queue_table(table)
        with self._pool.connection() as conn:
            conn.execute(
                f"UPDATE {table} SET embed_failed_at = now() WHERE id = ANY(%s)",
                (ids,),
            )

    _FACT_COLUMNS = "id, text, owner_layer, core"
    _VISIBLE = (
        "replaced_by IS NULL AND ("
        "(owner_layer = 'friday' AND %(friday)s) "
        "OR (owner_layer = 'household' AND %(household)s) "
        "OR (owner_layer = 'person' AND owner_person_id = ANY(%(people)s)))"
    )

    def core_facts(self, vis: Visibility, limit: int) -> list[Fact]:
        """Always-on facts the speaker may see: friday, then household, then person."""
        with self._recall_connection() as conn:
            rows = conn.execute(
                f"SELECT {self._FACT_COLUMNS} FROM memories "
                f"WHERE core AND {self._VISIBLE} "
                "ORDER BY CASE owner_layer WHEN 'friday' THEN 0 WHEN 'household' THEN 1 ELSE 2 END, id "
                "LIMIT %(limit)s",
                _visibility_params(vis, limit=limit),
            ).fetchall()
        return [Fact(id, text, layer, core, None) for id, text, layer, core in rows]

    def search_facts(
        self, vector: list[float], vis: Visibility, limit: int, min_similarity: float
    ) -> list[Fact]:
        """Embedded, non-core visible facts by cosine similarity, best first."""
        with self._recall_connection() as conn:
            rows = conn.execute(
                f"SELECT {self._FACT_COLUMNS}, 1 - (embedding <=> %(vector)s::vector) AS similarity "
                f"FROM memories WHERE NOT core AND embedding IS NOT NULL AND {self._VISIBLE} "
                "AND 1 - (embedding <=> %(vector)s::vector) >= %(floor)s "
                "ORDER BY embedding <=> %(vector)s::vector, id LIMIT %(limit)s",
                _visibility_params(vis, vector=vector, floor=min_similarity, limit=limit),
            ).fetchall()
        return [Fact(id, text, layer, core, sim) for id, text, layer, core, sim in rows]

    def search_exchanges(
        self,
        vector: list[float],
        speaker_ids: tuple[int, ...],
        exclude_conversation_id: int | None,
        limit: int,
        min_similarity: float,
    ) -> list[Exchange]:
        """Past exchanges whose user or assistant message matches, best first. A turn's
        two messages share conversation_id and created_at, so a hit on either yields
        that exchange once. A forgotten user message hides the whole exchange; a
        forgotten or missing reply leaves assistant_text None.

        The scan is exact (`+ 0` keeps the planner off the HNSW index): a filtered
        approximate scan can return fewer rows than match, and the table is small."""
        with self._recall_connection() as conn:
            rows = conn.execute(
                "SELECT h.conversation_id, h.created_at, u.content, a.content, h.similarity FROM ("
                "  SELECT conversation_id, created_at, "
                "         1 - (embedding <=> %(vector)s::vector) AS similarity "
                "  FROM messages "
                "  WHERE embedding IS NOT NULL AND forgotten_at IS NULL "
                "    AND speaker_id = ANY(%(speakers)s) "
                "    AND EXISTS (SELECT 1 FROM messages pu "
                "                WHERE pu.conversation_id = messages.conversation_id "
                "                  AND pu.created_at = messages.created_at "
                "                  AND pu.role = 'user' AND pu.forgotten_at IS NULL "
                "                  AND pu.speaker_id = ANY(%(speakers)s)) "
                "    AND (%(exclude)s::bigint IS NULL OR conversation_id <> %(exclude)s::bigint) "
                "    AND 1 - (embedding <=> %(vector)s::vector) >= %(floor)s "
                "  ORDER BY (embedding <=> %(vector)s::vector) + 0, id LIMIT %(candidates)s"
                ") h "
                "JOIN messages u ON u.conversation_id = h.conversation_id "
                "  AND u.created_at = h.created_at AND u.role = 'user' AND u.forgotten_at IS NULL "
                "  AND u.speaker_id = ANY(%(speakers)s) "
                "LEFT JOIN messages a ON a.conversation_id = h.conversation_id "
                "  AND a.created_at = h.created_at AND a.role = 'assistant' AND a.forgotten_at IS NULL "
                "  AND a.speaker_id = ANY(%(speakers)s) "
                "ORDER BY h.similarity DESC, h.created_at DESC",
                {
                    "vector": vector,
                    "speakers": list(speaker_ids),
                    "exclude": exclude_conversation_id,
                    "floor": min_similarity,
                    "candidates": limit * 3,
                },
            ).fetchall()
        exchanges: list[Exchange] = []
        seen: set[tuple[int, datetime]] = set()
        for conversation_id, at, user_text, assistant_text, similarity in rows:
            if (conversation_id, at) in seen:
                continue
            seen.add((conversation_id, at))
            exchanges.append(Exchange(conversation_id, at, user_text, assistant_text, similarity))
        return exchanges[:limit]


_QUEUE_TABLES = {
    # table -> (text column, extra condition for rows that were forgotten)
    "messages": ("content", " AND forgotten_at IS NULL"),
    "memories": ("text", ""),
}


def _queue_table(table: str) -> tuple[str, str]:
    try:
        return _QUEUE_TABLES[table]
    except KeyError:
        raise ValueError(f"not an embeddable table: {table!r}") from None


def _visibility_params(vis: Visibility, **extra) -> dict:
    return {
        "friday": vis.friday,
        "household": vis.household,
        "people": list(vis.person_ids),
        **extra,
    }
