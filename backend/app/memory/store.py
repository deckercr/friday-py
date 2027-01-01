import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from datetime import datetime

import psycopg
from psycopg_pool import ConnectionPool

from app.memory.visibility import Visibility

# Recall runs on the reply path's own threads; a database that stops answering
# must give them back rather than hold them until the connection dies.
RECALL_STATEMENT_TIMEOUT = "1s"

logger = logging.getLogger(__name__)
FORGET_WARN_MESSAGES = 20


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
    no_extract: bool = False  # nothing may be learned from it, nor from an answer that uses it


@dataclass
class ExtractionJob:
    conversation_id: int
    speaker_id: int
    started_at: datetime
    extracted_through: int | None


@dataclass
class ArchivedMessage:
    id: int
    role: str
    content: str
    created_at: datetime
    speaker_id: int = 0
    confirmed: bool = True
    no_extract: bool = False
    tier: str = "strong"  # how sure we were of the speaker then


@dataclass
class PersonInfo:
    id: int
    name: str | None
    relationship: str
    family: bool
    admin_can_see: bool


@dataclass
class Person:
    id: int
    name: str | None
    relationship: str


@dataclass
class ForgetResult:
    """Every memories row deleted and every messages row blanked, ids ascending,
    and when each blanked turn ended."""

    fact_ids: list[int]
    message_ids: list[int]
    last_exchange_blanked: bool = False
    turns: list[datetime] = field(default_factory=list)


@dataclass
class NewFact:
    owner_layer: str
    owner_person_id: int | None
    subject_person_id: int | None
    text: str
    core: bool


@dataclass
class FactUpdate:
    fact_id: int
    text: str
    # Who asks (person id, the layers they may write), checked again once the fact
    # is locked: it may have become somebody else's meanwhile. None: no limit.
    writer: tuple[int, frozenset[str]] | None = None


@dataclass
class Move:
    fact_id: int
    to_layer: str  # "person" (the speaker's private layer) or "household"


@dataclass
class CorrectionResult:
    """How many facts were added, and the fixes and moves that were really made."""

    added: int
    fixed: list[FactUpdate]
    moved: list[Move]


# How many times forget re-resolves its facts when one is replaced while it waits.
_FORGET_LOCK_ROUNDS = 5

_INSERT_FACT = (
    "INSERT INTO memories (owner_layer, owner_person_id, subject_person_id, text, core, "
    "source_conversation_id) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id"
)


def _insert_fact(conn: psycopg.Connection, fact: NewFact, conversation_id: int | None) -> int:
    return conn.execute(
        _INSERT_FACT,
        (fact.owner_layer, fact.owner_person_id, fact.subject_person_id, fact.text, fact.core,
         conversation_id),
    ).fetchone()[0]


def _replace_fact(conn: psycopg.Connection, update: FactUpdate, conversation_id: int | None) -> bool:
    """Copy the fact with new text and point the old row at the copy. A missing fact,
    one already replaced, or one its writer may not change is left alone (False)."""
    old = conn.execute(
        "SELECT owner_layer, owner_person_id, subject_person_id, core, replaced_by "
        "FROM memories WHERE id = %s FOR UPDATE",
        (update.fact_id,),
    ).fetchone()
    if old is None or old[4] is not None:
        return False
    if update.writer is not None:
        person_id, layers = update.writer
        if old[0] not in layers or (old[0] == "person" and old[1] != person_id):
            return False
    new_id = conn.execute(
        _INSERT_FACT, (old[0], old[1], old[2], update.text, old[3], conversation_id)
    ).fetchone()[0]
    conn.execute(
        "UPDATE memories SET replaced_by = %s, updated_at = now() WHERE id = %s",
        (new_id, update.fact_id),
    )
    return True


class Store:
    """SQL access to the conversation archive. The caller owns the pool's lifetime."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool
        self._unknown_id: int | None = None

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
        self,
        conversation_id: int,
        speaker_id: int,
        user_text: str,
        assistant_text: str,
        at: datetime,
        forgotten: bool = False,
        interrupted: bool = False,
        tier: str = "strong",
        confirmed: bool = True,
        no_extract: bool = False,
        from_picture: bool = False,
    ) -> tuple[int, int]:
        """Insert the user and assistant messages of one turn in a single transaction.
        With forgotten=True the rows are stubs: no text, forgotten_at = at, both ids
        in the forget log. interrupted=True marks the assistant message as a reply
        the user cut off. tier/confirmed/no_extract go on both messages.
        from_picture (never embedded or recalled) implies no_extract."""
        no_extract = no_extract or from_picture
        sql = (
            "INSERT INTO messages (conversation_id, speaker_id, role, content, created_at, "
            "forgotten_at, interrupted, tier, confirmed, no_extract, from_picture) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id"
        )
        stamp = at if forgotten else None
        with self._pool.connection() as conn, conn.transaction():
            user_id = conn.execute(
                sql,
                (conversation_id, speaker_id, "user", None if forgotten else user_text, at, stamp,
                 False, tier, confirmed, no_extract, from_picture),
            ).fetchone()[0]
            assistant_id = conn.execute(
                sql,
                (conversation_id, speaker_id, "assistant",
                 None if forgotten else assistant_text, at, stamp, interrupted, tier, confirmed,
                 no_extract, from_picture),
            ).fetchone()[0]
            if forgotten:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO forget_log (table_name, row_id, forgotten_at) "
                        "VALUES ('messages', %s, %s)",
                        [(user_id, at), (assistant_id, at)],
                    )
        return user_id, assistant_id

    def forget(
        self,
        speaker_id: int,
        vis: Visibility,
        fact_ids: list[int],
        terms: list[str],
        at: datetime,
        min_similarity: float,
        last_exchange_of: int | None = None,
    ) -> ForgetResult:
        """Delete the given facts (a replaced id means its current version, which must be
        visible to `vis`; missing or invisible ones are ignored) with their whole
        replaced_by history, and blank every exchange of the speaker in which either
        message (the user's or Friday's reply) mentions a term as a whole word or
        phrase or resembles a deleted fact, both messages of it. With last_exchange_of
        (a conversation id) the latest exchange of that conversation is blanked too.
        Every deleted id goes into forget_log. One transaction.
        Facts without an embedding contribute to message matching only through terms.
        The requested facts are row-locked before their history is read, so a
        concurrent extraction update cannot add a version the delete would miss."""
        patterns = [p for t in terms if (p := _term_pattern(t))]
        with self._pool.connection() as conn, conn.transaction():
            # An id that was replaced resolves forward to its current version. Lock
            # the visible current versions (re-checked against the latest committed
            # row once the lock is held; if one was replaced while we waited, resolve
            # again), then walk the chain in a fresh statement so it sees what a
            # concurrent writer committed meanwhile.
            params = _visibility_params(vis, ids=list(fact_ids))
            for _ in range(_FORGET_LOCK_ROUNDS):
                heads = [
                    r[0]
                    for r in conn.execute(
                        "WITH RECURSIVE fwd(id, replaced_by) AS ("
                        "  SELECT id, replaced_by FROM memories WHERE id = ANY(%(ids)s) "
                        "  UNION "
                        "  SELECT m.id, m.replaced_by FROM memories m JOIN fwd f ON m.id = f.replaced_by"
                        f") SELECT id FROM memories WHERE id IN (SELECT id FROM fwd) AND {self._VISIBLE} "
                        "ORDER BY id",
                        params,
                    )
                ]
                seeds = [
                    r[0]
                    for r in conn.execute(
                        f"SELECT id FROM memories WHERE id = ANY(%(heads)s) AND {self._VISIBLE} "
                        "ORDER BY id FOR UPDATE",
                        {**params, "heads": heads},
                    )
                ]
                if len(seeds) == len(heads):
                    break
            else:
                # Facts kept being replaced under us; a partial delete would leave
                # some of what was asked to be forgotten behind.
                raise RuntimeError(
                    f"forget could not settle {len(fact_ids)} requested facts "
                    f"in {_FORGET_LOCK_ROUNDS} rounds"
                )
            doomed = [
                r[0]
                for r in conn.execute(
                    "WITH RECURSIVE chain(id) AS ("
                    "  SELECT id FROM memories WHERE id = ANY(%(seeds)s) "
                    "  UNION "
                    "  SELECT m.id FROM memories m JOIN chain c ON m.replaced_by = c.id"
                    ") SELECT id FROM chain ORDER BY id",
                    {"seeds": seeds},
                )
            ]
            hit_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT m.id FROM messages m "
                    "WHERE m.speaker_id = %(speaker)s "
                    "AND m.forgotten_at IS NULL AND ("
                    "  (m.content IS NOT NULL AND m.content ~* ANY(%(patterns)s)) "
                    "  OR (m.embedding IS NOT NULL AND EXISTS ("
                    "    SELECT 1 FROM memories f WHERE f.id = ANY(%(doomed)s) "
                    "    AND f.embedding IS NOT NULL "
                    "    AND 1 - (f.embedding <=> m.embedding) >= %(floor)s))) ",
                    {"speaker": speaker_id, "patterns": patterns, "doomed": doomed,
                     "floor": min_similarity},
                )
            ]
            last_id = None
            if last_exchange_of is not None:
                # The latest user message of the conversation, whatever its state:
                # if that turn is already a stub there is nothing before it to take.
                latest = conn.execute(
                    "SELECT id FROM messages WHERE conversation_id = %s AND speaker_id = %s "
                    "AND role = 'user' ORDER BY created_at DESC, id DESC LIMIT 1",
                    (last_exchange_of, speaker_id),
                ).fetchone()
                if latest is not None:
                    last_id = latest[0]
                    hit_ids.append(last_id)
            blanked = []
            if hit_ids:
                blanked = sorted(
                    conn.execute(
                        "UPDATE messages SET content = NULL, embedding = NULL, "
                        "embedding_model = NULL, forgotten_at = %(at)s "
                        "WHERE forgotten_at IS NULL AND (id = ANY(%(hits)s) OR ("
                        "  (conversation_id, created_at) IN ("
                        "    SELECT conversation_id, created_at FROM messages "
                        "    WHERE id = ANY(%(hits)s)))) RETURNING id, created_at",
                        {"at": at, "hits": hit_ids},
                    )
                )
            message_ids = [r[0] for r in blanked]
            if doomed:
                conn.execute("DELETE FROM memories WHERE id = ANY(%s)", (doomed,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO forget_log (table_name, row_id, forgotten_at) "
                    "VALUES (%s, %s, %s)",
                    [("memories", i, at) for i in doomed]
                    + [("messages", i, at) for i in message_ids],
                )
        if len(message_ids) > FORGET_WARN_MESSAGES:
            logger.warning(
                "forget blanked %d messages and deleted %d facts", len(message_ids), len(doomed)
            )
        return ForgetResult(
            fact_ids=doomed, message_ids=message_ids,
            last_exchange_blanked=last_id is not None and last_id in message_ids,
            turns=sorted({r[1] for r in blanked}),
        )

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

    def conversation_facts(self, conversation_id: int, vis: Visibility, limit: int) -> list[Fact]:
        """Visible, current facts this conversation produced, oldest first (the
        newest `limit` of them), embedded or not."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {self._FACT_COLUMNS} FROM memories "
                f"WHERE source_conversation_id = %(cid)s AND {self._VISIBLE} "
                "ORDER BY id DESC LIMIT %(limit)s",
                _visibility_params(vis, cid=conversation_id, limit=limit),
            ).fetchall()
        return [Fact(id, text, layer, core, None) for id, text, layer, core in reversed(rows)]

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
                "SELECT h.conversation_id, h.created_at, u.content, a.content, h.similarity, "
                "       u.no_extract OR COALESCE(a.no_extract, false) FROM ("
                "  SELECT conversation_id, created_at, "
                "         1 - (embedding <=> %(vector)s::vector) AS similarity "
                "  FROM messages "
                "  WHERE embedding IS NOT NULL AND forgotten_at IS NULL AND NOT from_picture "
                "    AND speaker_id = ANY(%(speakers)s) "
                "    AND EXISTS (SELECT 1 FROM messages pu "
                "                WHERE pu.conversation_id = messages.conversation_id "
                "                  AND pu.created_at = messages.created_at "
                "                  AND pu.role = 'user' AND pu.forgotten_at IS NULL AND NOT pu.from_picture "
                "                  AND pu.confirmed "
                "                  AND pu.speaker_id = ANY(%(speakers)s)) "
                "    AND (%(exclude)s::bigint IS NULL OR conversation_id <> %(exclude)s::bigint) "
                "    AND 1 - (embedding <=> %(vector)s::vector) >= %(floor)s "
                "  ORDER BY (embedding <=> %(vector)s::vector) + 0, id LIMIT %(candidates)s"
                ") h "
                "JOIN messages u ON u.conversation_id = h.conversation_id "
                "  AND u.created_at = h.created_at AND u.role = 'user' AND u.forgotten_at IS NULL "
                "  AND u.confirmed "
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
        for conversation_id, at, user_text, assistant_text, similarity, no_extract in rows:
            if (conversation_id, at) in seen:
                continue
            seen.add((conversation_id, at))
            exchanges.append(Exchange(conversation_id, at, user_text, assistant_text, similarity, no_extract))
        return exchanges[:limit]

    def next_conversation_to_extract(self, now: datetime) -> ExtractionJob | None:
        """The oldest ended conversation still waiting for fact extraction."""
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT id, speaker_id, started_at, extracted_through FROM conversations "
                "WHERE ended_at IS NOT NULL AND extracted_at IS NULL AND extract_failed_at IS NULL "
                "AND (extract_retry_at IS NULL OR extract_retry_at <= %s) "
                "ORDER BY id LIMIT 1",
                (now,),
            ).fetchone()
        return ExtractionJob(*row) if row else None

    def conversation_messages(
        self, conversation_id: int, after_id: int | None, limit: int
    ) -> list[ArchivedMessage]:
        """Unforgotten messages of a conversation in id order, after `after_id`."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, role, COALESCE(content, ''), created_at, speaker_id, confirmed, no_extract, tier "
                "FROM messages "
                "WHERE conversation_id = %s AND forgotten_at IS NULL "
                "AND (%s::bigint IS NULL OR id > %s::bigint) ORDER BY id LIMIT %s",
                (conversation_id, after_id, after_id, limit),
            ).fetchall()
        return [ArchivedMessage(*row) for row in rows]

    def list_people(self) -> list[Person]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT id, name, relationship FROM people "
                "WHERE relationship <> 'unknown' ORDER BY id").fetchall()
        return [Person(*row) for row in rows]

    def person_info(self, person_id: int) -> PersonInfo | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT id, name, relationship, family, admin_can_see FROM people WHERE id = %s",
                (person_id,),
            ).fetchone()
        return PersonInfo(*row) if row else None

    def person_facts(self, person_id: int, limit: int) -> list[str]:
        """The texts of a person's current private facts, newest first."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT text FROM memories WHERE owner_layer = 'person' "
                "AND owner_person_id = %s AND replaced_by IS NULL ORDER BY id DESC LIMIT %s",
                (person_id, limit),
            ).fetchall()
        return [r[0] for r in rows]

    def set_family(self, person_id: int, family: bool) -> None:
        with self._pool.connection() as conn:
            conn.execute("UPDATE people SET family = %s WHERE id = %s", (family, person_id))

    def set_admin_can_see(self, person_id: int, on: bool) -> None:
        with self._pool.connection() as conn:
            conn.execute("UPDATE people SET admin_can_see = %s WHERE id = %s", (on, person_id))

    def name_person(self, person_id: int, name: str) -> None:
        """Give a person a name; ValueError if someone else has it (case-insensitive)."""
        with self._pool.connection() as conn, conn.transaction():
            taken = conn.execute(
                "SELECT 1 FROM people WHERE lower(name) = lower(%s) AND id <> %s",
                (name, person_id),
            ).fetchone()
            if taken:
                raise ValueError(f"the name {name!r} is taken")
            conn.execute("UPDATE people SET name = %s WHERE id = %s", (name, person_id))

    def create_guest(self, conversation_id: int, turn_times: list[datetime]) -> int:
        """Make a guest and move the conversation's unknown-person messages made at
        those times to them, as confirmed guest turns. One transaction."""
        with self._pool.connection() as conn, conn.transaction():
            guest_id = conn.execute(
                "INSERT INTO people (name, relationship, family) "
                "VALUES (NULL, 'guest', false) RETURNING id"
            ).fetchone()[0]
            conn.execute(
                "UPDATE messages SET speaker_id = %s, tier = 'guest', confirmed = true "
                "WHERE conversation_id = %s AND created_at = ANY(%s) AND speaker_id = "
                "(SELECT id FROM people WHERE relationship = 'unknown')",
                (guest_id, conversation_id, turn_times),
            )
        return guest_id

    def _guard_removable(self, person_id: int) -> None:
        if person_id == 1 or person_id == self.unknown_person_id():
            raise ValueError(f"person {person_id} cannot be merged or removed")

    def merge_person(self, from_id: int, into_id: int) -> None:
        """Fold one person into another: their messages, facts, prints and scores
        move over; their levels and row go. ValueError if the admin could then see
        what the first one hid."""
        self._guard_removable(from_id)
        if from_id == into_id:
            raise ValueError("cannot merge a person into themselves")
        with self._pool.connection() as conn, conn.transaction():
            seen = dict(conn.execute(
                "SELECT id, admin_can_see FROM people WHERE id = ANY(%s) ORDER BY id FOR UPDATE", ([from_id, into_id],)).fetchall())
            if seen.get(from_id) is False and seen.get(into_id):
                raise ValueError("their memories are private")
            conn.execute("UPDATE messages SET speaker_id = %s WHERE speaker_id = %s", (into_id, from_id))
            conn.execute("UPDATE conversations SET speaker_id = %s WHERE speaker_id = %s", (into_id, from_id))
            conn.execute("UPDATE memories SET owner_person_id = %s WHERE owner_person_id = %s", (into_id, from_id))
            conn.execute("UPDATE memories SET subject_person_id = %s WHERE subject_person_id = %s", (into_id, from_id))
            conn.execute("UPDATE voice_prints SET person_id = %s WHERE person_id = %s", (into_id, from_id))
            conn.execute("UPDATE voice_scores SET best_person_id = %s WHERE best_person_id = %s", (into_id, from_id))
            # Every row's list of scores names both; the higher one counts.
            conn.execute(
                "UPDATE voice_scores SET scores = (scores - %(old)s) || jsonb_build_object(%(new)s::text, "
                "GREATEST((scores ->> %(old)s)::float8, (scores ->> %(new)s)::float8)) WHERE scores ? %(old)s",
                {"old": str(from_id), "new": str(into_id)})
            conn.execute("DELETE FROM voice_levels WHERE scope_person_id = %s", (from_id,))
            conn.execute("DELETE FROM people WHERE id = %s", (from_id,))

    def remove_person(self, person_id: int, at: datetime) -> int:
        """Delete a person's messages and owned facts (with their history), logging
        the ids; the rest of their traces go too. Returns the messages deleted."""
        self._guard_removable(person_id)
        unknown = self.unknown_person_id()
        with self._pool.connection() as conn, conn.transaction():
            message_ids = [
                r[0] for r in conn.execute(
                    "DELETE FROM messages WHERE speaker_id = %s RETURNING id", (person_id,))
            ]
            fact_ids = [
                r[0] for r in conn.execute(
                    "WITH RECURSIVE chain(id) AS ("
                    "  SELECT id FROM memories WHERE owner_person_id = %s "
                    "  UNION "
                    "  SELECT m.id FROM memories m JOIN chain c ON m.replaced_by = c.id"
                    ") SELECT id FROM chain ORDER BY id",
                    (person_id,),
                )
            ]
            if fact_ids:
                conn.execute("DELETE FROM memories WHERE id = ANY(%s)", (fact_ids,))
            conn.execute(
                "UPDATE memories SET subject_person_id = NULL WHERE subject_person_id = %s",
                (person_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO forget_log (table_name, row_id, forgotten_at) VALUES (%s, %s, %s)",
                    [("memories", i, at) for i in fact_ids]
                    + [("messages", i, at) for i in sorted(message_ids)],
                )
            conn.execute("DELETE FROM voice_prints WHERE person_id = %s", (person_id,))
            conn.execute("DELETE FROM voice_scores WHERE best_person_id = %s", (person_id,))
            conn.execute("DELETE FROM voice_levels WHERE scope_person_id = %s", (person_id,))
            empty = [
                r[0] for r in conn.execute(
                    "SELECT c.id FROM conversations c WHERE c.speaker_id = %s "
                    "AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)",
                    (person_id,))
            ]
            conn.execute(
                "UPDATE memories SET source_conversation_id = NULL "
                "WHERE source_conversation_id = ANY(%s)", (empty,))
            conn.execute("DELETE FROM conversations WHERE id = ANY(%s)", (empty,))
            conn.execute(
                "UPDATE conversations SET speaker_id = %s WHERE speaker_id = %s",
                (unknown, person_id))
            conn.execute("DELETE FROM people WHERE id = %s", (person_id,))
        return len(message_ids)

    def unknown_person_id(self) -> int:
        """The shared person for voices that match nobody (cached once read)."""
        if self._unknown_id is None:
            with self._pool.connection() as conn:
                self._unknown_id = conn.execute(
                    "SELECT id FROM people WHERE relationship = 'unknown'"
                ).fetchone()[0]
        return self._unknown_id

    def confirm_turns(self, conversation_id: int, speaker_id: int) -> int:
        """Mark this speaker's in-between messages (both sides of each turn) of the
        conversation confirmed; returns the number of turns. no_extract turns are
        skipped: carried (unscored) in-between turns are stored that way."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "UPDATE messages SET confirmed = true WHERE conversation_id = %s "
                "AND speaker_id = %s AND tier = 'between' AND NOT confirmed "
                "AND NOT no_extract RETURNING role",
                (conversation_id, speaker_id),
            ).fetchall()
            return sum(1 for (role,) in rows if role == "user")

    def purge_unknown(self, before: datetime) -> int:
        """Delete the unknown person's messages made before `before`, logging their ids."""
        with self._pool.connection() as conn, conn.transaction():
            ids = [
                r[0]
                for r in conn.execute(
                    "DELETE FROM messages WHERE created_at < %s AND speaker_id = "
                    "(SELECT id FROM people WHERE relationship = 'unknown') RETURNING id",
                    (before,),
                )
            ]
            if ids:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO forget_log (table_name, row_id, forgotten_at) "
                        "VALUES ('messages', %s, now())",
                        [(i,) for i in ids],
                    )
        return len(ids)

    def find_or_create_person(self, name: str, relationship: str) -> int:
        """The person with this name (case-insensitive), created if there is none.
        The unique index on lower(name) settles a race between two creators."""
        if relationship.strip().lower() == "unknown":
            relationship = "acquaintance"  # that word marks the one shared unknown person
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO people (name, relationship) VALUES (%s, %s) "
                "ON CONFLICT (lower(name)) WHERE name IS NOT NULL DO NOTHING",
                (name, relationship),
            )
            return conn.execute(
                "SELECT id FROM people WHERE lower(name) = lower(%s)", (name,)
            ).fetchone()[0]

    def apply_extraction(
        self,
        conversation_id: int,
        through_message_id: int | None,
        adds: list[NewFact],
        updates: list[FactUpdate],
        finished: bool,
    ) -> tuple[int, int]:
        """Store extracted facts and advance the conversation's cursor in one
        transaction. An update copies the old fact with new text and points the old
        one at the copy; one already replaced is skipped. Returns (added, updated)."""
        updated = 0
        with self._pool.connection() as conn, conn.transaction():
            for fact in adds:
                _insert_fact(conn, fact, conversation_id)
            for update in updates:
                updated += _replace_fact(conn, update, conversation_id)
            conn.execute(
                "UPDATE conversations SET "
                "extracted_through = COALESCE(%s, extracted_through), "
                "extract_attempts = 0, extract_retry_at = NULL, "
                "extracted_at = CASE WHEN %s THEN now() ELSE extracted_at END "
                "WHERE id = %s",
                (through_message_id, finished, conversation_id),
            )
        return len(adds), updated

    def apply_correction(
        self,
        speaker_id: int,
        conversation_id: int | None,
        adds: list[NewFact],
        fixes: list[FactUpdate],
        moves: list[Move],
    ) -> CorrectionResult:
        """Apply what the speaker asked Friday to change in one transaction: moves,
        then fixes (a fix works like an extraction update), then adds. Anything
        that fails rolls the whole call back. A fact replaced or deleted meanwhile
        is skipped, and missing from the result."""
        with self._pool.connection() as conn, conn.transaction():
            moved = [m for m in moves if self._move_fact(conn, speaker_id, m)]
            fixed = [f for f in fixes if _replace_fact(conn, f, conversation_id)]
            for fact in adds:
                _insert_fact(conn, fact, conversation_id)
        return CorrectionResult(added=len(adds), fixed=fixed, moved=moved)

    @staticmethod
    def _move_fact(conn: psycopg.Connection, speaker_id: int, move: Move) -> int:
        """Re-layer a current fact and every older version of it, so no version stays
        behind in the old layer. Only the speaker's own private facts and household
        facts move, and only to the other of the two."""
        if move.to_layer not in ("person", "household"):
            return 0
        row = conn.execute(
            "SELECT owner_layer, owner_person_id, replaced_by FROM memories "
            "WHERE id = %s FOR UPDATE",
            (move.fact_id,),
        ).fetchone()
        if row is None or row[2] is not None or row[0] == move.to_layer:
            return 0
        if not (row[0] == "household" or (row[0] == "person" and row[1] == speaker_id)):
            return 0
        owner = speaker_id if move.to_layer == "person" else None
        conn.execute(
            "WITH RECURSIVE chain(id) AS ("
            "  SELECT id FROM memories WHERE id = %(id)s "
            "  UNION "
            "  SELECT m.id FROM memories m JOIN chain c ON m.replaced_by = c.id"
            ") UPDATE memories SET owner_layer = %(layer)s, owner_person_id = %(owner)s, "
            "updated_at = now() WHERE id IN (SELECT id FROM chain)",
            {"id": move.fact_id, "layer": move.to_layer, "owner": owner},
        )
        return 1

    def defer_extraction(self, conversation_id: int, retry_at: datetime) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE conversations SET extract_retry_at = %s WHERE id = %s",
                (retry_at, conversation_id),
            )

    def record_extraction_failure(
        self, conversation_id: int, now: datetime, retry_step_s: float, max_attempts: int
    ) -> bool:
        """Count a failed attempt and back off. Returns True when it gave up."""
        with self._pool.connection() as conn:
            attempts = conn.execute(
                "UPDATE conversations SET extract_attempts = extract_attempts + 1, "
                "extract_retry_at = %s::timestamptz + (extract_attempts + 1) * %s * interval '1 second' "
                "WHERE id = %s RETURNING extract_attempts",
                (now, retry_step_s, conversation_id),
            ).fetchone()[0]
            if attempts < max_attempts:
                return False
            conn.execute(
                "UPDATE conversations SET extract_failed_at = %s WHERE id = %s",
                (now, conversation_id),
            )
            return True


_QUEUE_TABLES = {
    # table -> (text column, extra condition for rows that were forgotten)
    "messages": ("content", " AND forgotten_at IS NULL AND NOT from_picture"),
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


# Two-letter words that are no name, however they are capitalised.
_SMALL_WORDS = frozenset(
    "ah am an as at be by do dr eh go ha he hi hm if in is it me mr ms my no of oh ok on or"
    " pc so to tv uh um up us vs we".split())


# Words nearly every exchange holds, her name among them: as a term, one would
# blank almost everything, and that can't be undone.
_COMMON_WORDS = _SMALL_WORDS | frozenset(
    "a i about after again all also and any anything are because been before but can could did does doing don't"
    " every everything exchange find for forget friday from get give got had has have her here hers hey him his how i'm"
    " i've into it's its just know last let let's like make more much need not now okay one only other our out"
    " over please really remember said say see she should some something such sure talk tell than thank thanks"
    " that that's the their them then there these they thing things think this those too use user very want was"
    " well were what what's when where which who why will with would yeah yes you your yours".split())


def is_usable_term(term: str) -> bool:
    """Whether a forget may blank every exchange holding this word or phrase: three
    characters or a short name, and not made of common words alone."""
    if is_short_name(term):
        return True
    words = re.findall(r"[\w'\u2019]+", term.lower().replace("\u2019", "'"))
    return len(term) >= 3 and not (words and all(w in _COMMON_WORDS for w in words))


def is_short_name(term: str) -> bool:
    """A two-letter name such as "Jo". It is matched with its capital, or "Al" and
    "Ed" would match too much."""
    return (len(term) == 2 and term.isalpha() and term[0].isupper() and term[1].islower()
            and term.lower() not in _SMALL_WORDS)


def _term_pattern(term: str) -> str | None:
    """A Postgres regex matching `term` as a whole word or phrase; None if too short or common.
    Every character that is not a letter, digit, underscore or space is escaped, and
    the word anchors \\m / \\M are used only where the term starts / ends with a word
    character (an anchor next to punctuation would never match)."""
    term = term.strip()
    if not is_usable_term(term):
        return None
    body = re.sub(r"[^\w\s]", lambda m: "\\" + m.group(0), term)
    start = r"\m" if re.match(r"\w", term[0]) else ""
    end = r"\M" if re.match(r"\w", term[-1]) else ""
    # (?c): matched as written, though the query ignores case.
    return ("(?c)" if is_short_name(term) else "") + start + body + end
