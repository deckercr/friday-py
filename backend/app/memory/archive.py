from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.memory.store import Store

if TYPE_CHECKING:  # app.identity imports this module
    from app.identity import TurnIdentity

PRIMARY_PERSON_ID = 1
# Tier names, as in app.identity (which imports this module).
STRONG = "strong"
GUEST = "guest"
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
        self, session: SessionInfo, identity: "TurnIdentity", user_text: str, assistant_text: str,
        forgotten: bool = False, interrupted: bool = False, at: datetime | None = None,
        no_extract: bool = False,
    ) -> None:
        """Record one turn under its speaker (the shared unknown person when
        there is none). at is when the turn ended (default: now); a turn
        recorded late still lands at its own time, in its own conversation.
        Only strong and guest turns are confirmed; a strong turn also confirms
        the speaker's earlier in-between turns of the conversation."""
        now = at if at is not None else self._clock()
        speaker = identity.speaker_id if identity.speaker_id is not None \
            else self._store.unknown_person_id()
        if (
            session.conversation_id is None
            or (now - session.last_turn_at).total_seconds() > self._idle_seconds
        ):
            if session.conversation_id is not None:
                self._store.end_conversation(session.conversation_id)
            session.conversation_id = self._store.start_conversation(speaker, session.client, now)
        elif not self._store.touch_conversation(session.conversation_id, now):
            # The worker's idle sweep closed it between turns.
            session.conversation_id = self._store.start_conversation(speaker, session.client, now)
        # Set before the writes so a failed write cannot leave the session half-initialised.
        session.last_turn_at = now
        self._store.add_turn(
            session.conversation_id, speaker, user_text, assistant_text, now,
            forgotten=forgotten, interrupted=interrupted, tier=identity.tier,
            confirmed=identity.tier in (STRONG, GUEST), no_extract=no_extract,
        )
        if identity.tier == STRONG:
            self._store.confirm_turns(session.conversation_id, speaker)

    def end_session(self, session: SessionInfo) -> None:
        if session.conversation_id is not None:
            self._store.end_conversation(session.conversation_id)
