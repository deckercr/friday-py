"""SQL access to voiceprints (anchors, recent) and the per-turn score log."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

if TYPE_CHECKING:
    from app.voiceid import VoiceMatch

SCORE_RETENTION_DAYS = 14
MAX_LEARNED_PER_MIC = 20
WRITE_TIMEOUT = "5s"


def _as_list(value) -> list[float]:
    to_list = getattr(value, "to_list", None)
    return [float(x) for x in (to_list() if to_list else value)]


@dataclass(frozen=True)
class StoredPrint:
    person_id: int
    name: str | None
    mic: str
    kind: str
    embedding: list[float]


class VoicePrints:
    """The caller owns the pool's lifetime; the pool must register pgvector."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool

    def all_prints(self) -> list[StoredPrint]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT v.person_id, p.name, v.mic, v.kind, v.embedding"
                " FROM voice_prints v JOIN people p ON p.id = v.person_id ORDER BY v.id"
            ).fetchall()
        return [StoredPrint(r[0], r[1], r[2], r[3], _as_list(r[4])) for r in rows]

    def replace_anchors(
        self,
        person_id: int,
        mic: str,
        embeddings: list[list[float]],
        speech_seconds: list[float],
        model: str,
    ) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "DELETE FROM voice_prints WHERE person_id = %s AND mic = %s AND kind = 'anchor'",
                (person_id, mic),
            )
            for embedding, seconds in zip(embeddings, speech_seconds, strict=True):
                conn.execute(
                    "INSERT INTO voice_prints (person_id, kind, mic, embedding, speech_seconds, model)"
                    " VALUES (%s, 'anchor', %s, %s, %s, %s)",
                    (person_id, mic, embedding, seconds, model),
                )

    def has_anchors(self, person_id: int) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM voice_prints WHERE person_id = %s AND kind = 'anchor' LIMIT 1",
                (person_id,),
            ).fetchone()
        return row is not None

    def has_anchors_on(self, person_id: int, mic: str) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM voice_prints WHERE person_id = %s AND mic = %s"
                " AND kind = 'anchor' LIMIT 1",
                (person_id, mic),
            ).fetchone()
        return row is not None

    def record_score(self, match: VoiceMatch, conversation_id: int | None, model: str) -> None:
        scores = {str(pid): score for pid, score in match.scores.items()}
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO voice_scores (conversation_id, mic, reason, speech_seconds,"
                " best_person_id, best_score, scores, embedding, model)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    conversation_id, match.mic, match.reason, match.speech_seconds,
                    match.best_person_id, match.best_score, Jsonb(scores), match.embedding, model,
                ),
            )
            conn.execute(
                "DELETE FROM voice_scores WHERE at < now() - make_interval(days => %s)",
                (SCORE_RETENTION_DAYS,),
            )

    def person_name(self, person_id: int) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT name FROM people WHERE id = %s", (person_id,)).fetchone()
        return row[0] if row else None

    def has_any_anchors(self) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM voice_prints WHERE kind = 'anchor' LIMIT 1"
            ).fetchone()
        return row is not None

    def learn_candidates(
        self,
        person_id: int,
        conversation_id: int,
        min_score_for: float,
        min_seconds: float = 2.0,
        limit: int = 5,
    ) -> list[int]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT s.id FROM voice_scores s WHERE s.conversation_id = %s"
                " AND s.best_person_id = %s AND s.best_score >= %s AND s.speech_seconds >= %s"
                " AND s.embedding IS NOT NULL"
                " AND NOT EXISTS (SELECT 1 FROM voice_prints v WHERE v.source_score_id = s.id)"
                " ORDER BY s.best_score DESC, s.id DESC LIMIT %s",
                (conversation_id, person_id, min_score_for, min_seconds, limit),
            ).fetchall()
        return [r[0] for r in rows]

    def learn(self, person_id: int, rows: list[int]) -> int:
        if not rows:
            return 0
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = '{WRITE_TIMEOUT}'")
            added = conn.execute(
                "INSERT INTO voice_prints (person_id, kind, mic, embedding, speech_seconds,"
                " model, source_score_id)"
                " SELECT %s, 'recent', mic, embedding, speech_seconds, COALESCE(model, ''), id"
                " FROM voice_scores WHERE id = ANY(%s) AND embedding IS NOT NULL ORDER BY id"
                " ON CONFLICT (source_score_id) DO NOTHING RETURNING mic",
                (person_id, rows),
            ).fetchall()
            for mic in {r[0] for r in added}:
                conn.execute(
                    "DELETE FROM voice_prints WHERE id IN (SELECT id FROM voice_prints"
                    " WHERE person_id = %s AND mic = %s AND kind = 'recent'"
                    " ORDER BY created_at DESC, id DESC OFFSET %s)",
                    (person_id, mic, MAX_LEARNED_PER_MIC),
                )
        return len(added)

    def forget_learned(self, person_id: int, since: datetime | None) -> int:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = '{WRITE_TIMEOUT}'")
            cur = conn.execute(
                "DELETE FROM voice_prints WHERE person_id = %s AND kind = 'recent'"
                " AND (%s::timestamptz IS NULL OR created_at >= %s::timestamptz)",
                (person_id, since, since),
            )
            return cur.rowcount

    def sample_counts(self, person_id: int) -> dict[str, tuple[int, int]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT mic, count(*) FILTER (WHERE kind = 'anchor'),"
                " count(*) FILTER (WHERE kind = 'recent') FROM voice_prints"
                " WHERE person_id = %s GROUP BY mic",
                (person_id,),
            ).fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}
