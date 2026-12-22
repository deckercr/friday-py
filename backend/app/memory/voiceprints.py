"""SQL access to voiceprints (anchors, recent) and the per-turn score log."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

if TYPE_CHECKING:
    from app.voiceid import VoiceMatch

SCORE_RETENTION_DAYS = 14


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
