"""Per-person voice match levels (strong / in-between) with a change log and undo."""
from __future__ import annotations

import threading
from datetime import datetime
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

DEFAULT_STRONG = 0.50
DEFAULT_BETWEEN = 0.35
LEVELS = ("strong", "between")
WRITE_TIMEOUT = "5s"
AVERAGE_ROWS = 20
SCORE_WINDOW_DAYS = 14


@dataclass(frozen=True)
class Levels:
    strong: float
    between: float
    own: bool


@dataclass(frozen=True)
class LevelRow:
    level: str
    old_value: float
    new_value: float
    change_group: int
    at: "datetime | None" = None


@dataclass
class ChangeEntry:
    """One change group: its scope (None = household), when, when undone (if),
    and the (level, old, new) rows that moved (the strong row if none moved)."""
    scope_person_id: int | None
    at: datetime
    undone_at: datetime | None
    undone: bool
    moves: list[tuple[str, float, float]]


class VoiceLevels:
    """The caller owns the pool's lifetime."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool
        self._cache: dict[int | None, Levels] = {}
        self._lock = threading.Lock()
        self._generation = 0

    def _clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._cache.clear()

    def _store(self, key: int | None, levels: Levels, generation: int) -> None:
        """Cache a loaded value only if no write cleared the cache since the load began."""
        with self._lock:
            if generation == self._generation:
                self._cache[key] = levels

    def _start(self) -> int:
        with self._lock:
            return self._generation

    def _load(self, scope: int | None) -> dict[str, float]:
        """Latest not-undone value per level for one scope (household when None)."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT ON (level) level, new_value FROM voice_levels"
                " WHERE scope_person_id IS NOT DISTINCT FROM %s AND NOT undone"
                " ORDER BY level, id DESC",
                (scope,),
            ).fetchall()
        return {level: float(value) for level, value in rows}

    def household(self) -> Levels:
        with self._lock:
            cached = self._cache.get(None)
        if cached is not None:
            return cached
        generation = self._start()
        found = self._load(None)
        levels = Levels(
            found.get("strong", DEFAULT_STRONG), found.get("between", DEFAULT_BETWEEN),
            own=bool(found),
        )
        self._store(None, levels, generation)
        return levels

    def for_person(self, person_id: int) -> Levels:
        with self._lock:
            cached = self._cache.get(person_id)
        if cached is not None:
            return cached
        generation = self._start()
        found = self._load(person_id)
        base = self.household()
        levels = Levels(
            found.get("strong", base.strong), found.get("between", base.between),
            own=bool(found),
        )
        self._store(person_id, levels, generation)
        return levels

    def inheriting(self) -> list[int]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT v.person_id FROM voice_prints v"
                " WHERE v.kind = 'anchor' AND NOT EXISTS (SELECT 1 FROM voice_levels l"
                "  WHERE l.scope_person_id = v.person_id AND NOT l.undone)"
                " ORDER BY v.person_id"
            ).fetchall()
        return [r[0] for r in rows]

    def apply(self, scope_person_id: int | None, values: dict[str, float], changed_by: int) -> int:
        for level in values:
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r}")
        current = self.household() if scope_person_id is None else self.for_person(scope_person_id)
        try:
            with self._pool.connection() as conn, conn.transaction():
                conn.execute(f"SET LOCAL statement_timeout = '{WRITE_TIMEOUT}'")
                group = conn.execute("SELECT nextval('voice_level_groups')").fetchone()[0]
                for level, new in values.items():
                    conn.execute(
                        "INSERT INTO voice_levels (change_group, scope_person_id, level,"
                        " old_value, new_value, changed_by) VALUES (%s, %s, %s, %s, %s, %s)",
                        (group, scope_person_id, level, getattr(current, level), new, changed_by),
                    )
        finally:
            self._clear()
        return group

    def last_change(self, scope_person_id: int | None) -> list[LevelRow] | None:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT level, old_value, new_value, change_group, at FROM voice_levels"
                " WHERE NOT undone AND change_group = (SELECT change_group FROM voice_levels"
                "  WHERE scope_person_id IS NOT DISTINCT FROM %s AND NOT undone"
                "  ORDER BY id DESC LIMIT 1)"
                " AND scope_person_id IS NOT DISTINCT FROM %s ORDER BY id",
                (scope_person_id, scope_person_id),
            ).fetchall()
        if not rows:
            return None
        return [LevelRow(r[0], float(r[1]), float(r[2]), r[3], r[4]) for r in rows]

    def recent_changes(self, scopes: list[int | None], hours: float = 24,
                       limit: int = 10) -> tuple[list[ChangeEntry], int]:
        """Change groups in these scopes from the last `hours`, oldest first,
        at most the `limit` newest, plus how many earlier ones were left out."""
        people = [p for p in scopes if p is not None]
        household = None in scopes
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT change_group, scope_person_id, level, old_value, new_value, at,"
                " undone, undone_at FROM voice_levels"
                " WHERE at > now() - make_interval(secs => %s)"
                " AND (scope_person_id = ANY(%s) OR (%s AND scope_person_id IS NULL))"
                " ORDER BY id",
                (hours * 3600, people, household),
            ).fetchall()
        groups: dict[int, ChangeEntry] = {}
        for group, scope, level, old, new, at, undone, undone_at in rows:
            entry = groups.setdefault(group, ChangeEntry(scope, at, undone_at, undone, []))
            entry.moves.append((level, float(old), float(new)))
        entries = list(groups.values())
        for entry in entries:
            moved = [m for m in entry.moves if abs(m[2] - m[1]) > 1e-6]
            entry.moves = moved or [m for m in entry.moves if m[0] == "strong"] or entry.moves[:1]
        return entries[-limit:], max(0, len(entries) - limit)

    def has_other_changes(self, scope_person_id: int | None, group: int) -> bool:
        """Whether the scope has un-undone rows outside this change group."""
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM voice_levels WHERE NOT undone"
                " AND scope_person_id IS NOT DISTINCT FROM %s AND change_group <> %s)",
                (scope_person_id, group),
            ).fetchone()
        return bool(row[0])

    def undo(self, group: int) -> None:
        try:
            with self._pool.connection() as conn, conn.transaction():
                conn.execute(f"SET LOCAL statement_timeout = '{WRITE_TIMEOUT}'")
                conn.execute(
                    "UPDATE voice_levels SET undone = true, undone_at = now()"
                    " WHERE change_group = %s", (group,)
                )
        finally:
            self._clear()

    def _recent_scores(self) -> list[tuple[int | None, float | None, dict]]:
        with self._pool.connection() as conn:
            return conn.execute(
                "SELECT best_person_id, best_score, scores FROM voice_scores"
                " WHERE at > now() - make_interval(days => %s)",
                (SCORE_WINDOW_DAYS,),
            ).fetchall()

    def floor(self, person_id: int) -> float | None:
        return self._floor(person_id, self._recent_scores())

    def _floor(self, person_id: int, rows) -> float | None:
        best: float | None = None
        key = str(person_id)
        for best_person, best_score, scores in rows:
            if best_person is None or best_person == person_id or best_score is None:
                continue
            if best_score < self.for_person(best_person).strong or key not in scores:
                continue
            value = float(scores[key])
            if best is None or value > best:
                best = value
        return best

    def household_floor(self) -> float | None:
        with self._pool.connection() as conn:
            enrolled = [r[0] for r in conn.execute(
                "SELECT DISTINCT person_id FROM voice_prints WHERE kind = 'anchor'").fetchall()]
        rows = self._recent_scores()
        floors = [f for f in (self._floor(p, rows) for p in enrolled) if f is not None]
        return max(floors) if floors else None

    def recent_average(self, person_id: int) -> float | None:
        strong = self.for_person(person_id).strong
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT best_score FROM voice_scores WHERE best_person_id = %s"
                " AND best_score >= %s ORDER BY id DESC LIMIT %s",
                (person_id, strong, AVERAGE_ROWS),
            ).fetchall()
        if not rows:
            return None
        return sum(float(r[0]) for r in rows) / len(rows)
