from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from app.memory.store import Store

PRIMARY_PERSON_ID = 1
IDLE_SECONDS = 600


@dataclass
class SessionInfo:
    """Archive state for one WebSocket session."""

    client: str
    conversation_id: int | None = None
    last_turn_at: datetime | None = None


def client_type(raw: str | None) -> str:
    return raw if raw in ("tray", "browser") else "unknown"


class Archive:
    def __init__(
        self,
        store: Store,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        idle_seconds: int = IDLE_SECONDS,
    ):
        self._store = store
        self._clock = clock
        self._idle_seconds = idle_seconds

    def record_turn(
        self, session: SessionInfo, user_text: str, assistant_text: str, forgotten: bool = False,
        interrupted: bool = False, at: datetime | None = None,
    ) -> None:
        """Record one turn. at is when the turn ended (default: now); a turn
        recorded late still lands at its own time, in its own conversation."""
        now = at if at is not None else self._clock()
        if (
            session.conversation_id is None
            or (now - session.last_turn_at).total_seconds() > self._idle_seconds
        ):
            if session.conversation_id is not None:
                self._store.end_conversation(session.conversation_id)
            session.conversation_id = self._store.start_conversation(
                PRIMARY_PERSON_ID, session.client, now
            )
        elif not self._store.touch_conversation(session.conversation_id, now):
            # The worker's idle sweep closed it between turns.
            session.conversation_id = self._store.start_conversation(
                PRIMARY_PERSON_ID, session.client, now
            )
        # Set before the writes so a failed write cannot leave the session half-initialised.
        session.last_turn_at = now
        self._store.add_turn(
            session.conversation_id, PRIMARY_PERSON_ID, user_text, assistant_text, now,
            forgotten=forgotten, interrupted=interrupted,
        )

    def end_session(self, session: SessionInfo) -> None:
        if session.conversation_id is not None:
            self._store.end_conversation(session.conversation_id)
