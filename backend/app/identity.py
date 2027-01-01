"""Who is speaking this turn and what they may do with memories, from their voice."""
import logging
import time
from dataclasses import dataclass, replace

from app.memory.archive import PRIMARY_PERSON_ID
from app.voiceid import PROVISIONAL_MATCH_SCORE, VoiceMatch

logger = logging.getLogger(__name__)

STRONG = "strong"
BETWEEN = "between"
GUEST = "guest"
UNKNOWN = "unknown"

SHORT_CARRY_SECONDS = 120
STRONG_CARRY_SECONDS = 600

DEFAULT_BETWEEN_LEVEL = 0.35


@dataclass(frozen=True)
class TurnIdentity:
    speaker_id: int | None
    tier: str
    name: str | None
    family: bool
    # "scored" | "short" | "typed" | "unavailable" | "unfinished" | "no_prints" | "unknown_voice"
    source: str
    # An in-between turn carried from a turn whose own voice was sure (strong
    # or guest); a short turn after a doubtful voice is not.
    sure_carry: bool = False
    # A short turn soon after a family member's own sure voice, with no strange
    # voice between: it may use what the household shares, never private facts.
    household_carry: bool = False
    # A short turn whose own voice fits the speaker (shortvoice.py): it may use their
    # private memories. The tier stays in-between, so it can change nothing.
    own_voice: bool = False
    # A short turn in another voice than the last speaker's.
    other_voice: bool = False
    # A short turn that fits the speaker only together with the ones before it. One of
    # those may be somebody else's, so it keeps them the speaker and opens nothing.
    kept_voice: bool = False


_NOBODY = TurnIdentity(None, UNKNOWN, None, False, "unknown_voice")


class IdentityCarry:
    """Remembers a session's last scored and last strong speakers, with times."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._scored: tuple[TurnIdentity, float] | None = None
        self._strong: tuple[TurnIdentity, float] | None = None
        self.stranger = False  # the last voice heard was nobody known, or never told

    def note(self, identity: TurnIdentity) -> None:
        """Only a turn's own voice moves the carry: a scored match, or no_prints
        (nobody enrolled, so everyone is the admin at strong)."""
        if identity.source in ("unknown_voice", "unfinished", "unavailable"):
            self.stranger = True
        if identity.source not in ("scored", "no_prints"):
            return
        self.stranger = False
        now = self._clock()
        if identity.tier in (STRONG, GUEST, BETWEEN):
            self._scored = (identity, now)
        if identity.tier == STRONG:
            self._strong = (identity, now)

    def settle(self, identity: TurnIdentity) -> None:
        """An answered short turn: in their own voice it keeps them the speaker for
        another while, in someone else's it ends that. Never for a draft, whose
        first half second may sound like anybody."""
        if identity.own_voice:
            self.stranger = False
            self._scored = (replace(identity, tier=STRONG if identity.family else GUEST), self._clock())
        elif identity.kept_voice:
            last = self._scored[0] if self._scored is not None else None
            self._scored = (last if last is not None and last.speaker_id == identity.speaker_id else identity, self._clock())
        elif identity.other_voice:
            self.end()

    def end(self) -> None:
        """Someone else has spoken: a short phrase is no longer the last speaker's."""
        self._scored = None
        self.stranger = True

    def heard(self, match: VoiceMatch | None) -> None:
        """A voice check finished, also for a turn that never got as far as
        `note` (a fixed reply, no words, an error): a stranger still counts."""
        if match is None or match.someone_elses or match.reason == "unavailable" or match.reason == "scored" and (
                match.best_score is None or match.best_score < (match.between_level or DEFAULT_BETWEEN_LEVEL)
                or self._scored is None or match.best_person_id != self._scored[0].speaker_id):
            self.stranger = True  # `note` comes after this and knows better, when it comes

    def _recent(self, entry, within):
        if entry is None:
            return None
        identity, at = entry
        if within is not None and self._clock() - at > within:
            return None
        return identity

    @property
    def latest(self) -> tuple[TurnIdentity, float] | None:
        """The last speaker and when; another object once that has changed."""
        return self._scored

    def last_strong(self, within: float) -> TurnIdentity | None:
        return self._recent(self._strong, within)

    def last_scored(self, within: float | None) -> TurnIdentity | None:
        return self._recent(self._scored, within)


class PeopleCache:
    """Short-lived cache of people rows; never raises to its caller."""

    def __init__(self, store, ttl: float = 60.0, clock=time.monotonic):
        self._store = store
        self._ttl = ttl
        self._clock = clock
        self._cache: dict[int, tuple[object, float]] = {}

    def get(self, person_id: int):
        now = self._clock()
        hit = self._cache.get(person_id)
        if hit is not None and now - hit[1] < self._ttl:
            return hit[0]
        try:
            info = self._store.person_info(person_id)
        except Exception:
            logger.warning("people lookup failed for %s", person_id, exc_info=True)
            return None
        if info is not None:  # someone just enrolled must be found on the next turn
            self._cache[person_id] = (info, now)
        return info

    def invalidate(self) -> None:
        self._cache.clear()


def _in_between(carried: TurnIdentity | None, source: str) -> TurnIdentity:
    if carried is None:
        return TurnIdentity(None, UNKNOWN, None, False, source)
    return TurnIdentity(carried.speaker_id, BETWEEN, carried.name, carried.family, source,
                        sure_carry=carried.tier in (STRONG, GUEST))


def _short_carry(last: TurnIdentity | None, carry: IdentityCarry) -> TurnIdentity:
    """With a strange voice in between it may be that one's: it opens neither what the
    household shares nor the last speaker's own exchanges."""
    carried = _in_between(last, "short")
    return replace(carried, sure_carry=carried.sure_carry and not carry.stranger, household_carry=(
        last is not None and last.tier == STRONG and last.family and not carry.stranger))


def decide_identity(match: VoiceMatch | None, *, typed: bool, finished: bool,
                    carry: IdentityCarry, people: PeopleCache, laptop: bool = False) -> TurnIdentity:
    """laptop: the session is the user's own paired laptop's."""
    identity = _decide(match, typed=typed, finished=finished, carry=carry, people=people, laptop=laptop)
    if identity.source in ("scored", "no_prints") or identity.speaker_id is None:
        return identity
    info = people.get(identity.speaker_id)  # a carried one may have got a new name since
    return replace(identity, name=info.name) if info is not None and info.name else identity


def _decide(match: VoiceMatch | None, *, typed: bool, finished: bool,
            carry: IdentityCarry, people: PeopleCache, laptop: bool) -> TurnIdentity:
    if typed:
        strong = carry.last_strong(STRONG_CARRY_SECONDS)
        if strong is not None:
            return TurnIdentity(strong.speaker_id, STRONG, strong.name, strong.family, "typed")
        last = carry.last_scored(None)
        if last is None and laptop and not carry.stranger:
            info = people.get(PRIMARY_PERSON_ID)
            return TurnIdentity(PRIMARY_PERSON_ID, BETWEEN, info.name if info else None, True, "typed")
        return _in_between(last, "typed")
    if not finished:
        return _in_between(carry.last_strong(STRONG_CARRY_SECONDS), "unfinished")
    if match is None or match.reason == "unavailable":
        return _in_between(carry.last_strong(STRONG_CARRY_SECONDS), "unavailable")
    if match.reason == "no_prints":
        info = people.get(PRIMARY_PERSON_ID)
        name = (info.name if info else None) or match.best_name
        return TurnIdentity(PRIMARY_PERSON_ID, STRONG, name, True, "no_prints")
    if match.reason == "too_short":
        if match.someone_elses:
            return TurnIdentity(None, UNKNOWN, None, False, "short", other_voice=True)
        if match.short is not None and match.short.verdict in ("match", "probably"):
            info = people.get(match.short.person_id)
            if info is None or info.relationship == "unknown":
                return TurnIdentity(None, UNKNOWN, None, False, "short")
            last = carry.last_scored(SHORT_CARRY_SECONDS)
            if match.short.added_up and last is not None and last.speaker_id == info.id:
                return replace(_short_carry(last, carry), kept_voice=True)
            own = match.short.verdict == "match" and not match.short.added_up
            return TurnIdentity(info.id, BETWEEN, info.name or match.short.name, info.family, "short",
                                sure_carry=own, household_carry=own and info.family, own_voice=own,
                                kept_voice=match.short.added_up)
        return _short_carry(carry.last_scored(SHORT_CARRY_SECONDS), carry)
    # scored
    info = people.get(match.best_person_id) if match.best_person_id is not None else None
    if info is None or info.relationship == "unknown" or match.best_score is None:
        return _NOBODY
    strong_level = match.strong_level if match.strong_level is not None else PROVISIONAL_MATCH_SCORE
    between_level = match.between_level if match.between_level is not None else DEFAULT_BETWEEN_LEVEL
    name = info.name or match.best_name
    if match.best_score >= strong_level:
        tier = STRONG if info.family else GUEST
        return TurnIdentity(info.id, tier, name, info.family, "scored")
    if match.best_score >= between_level:
        return TurnIdentity(info.id, BETWEEN, name, info.family, "scored")
    return _NOBODY


def writable_layers(identity: TurnIdentity) -> frozenset[str]:
    if identity.speaker_id is None:
        return frozenset()
    if identity.tier == STRONG:
        layers = {"person"}
        if identity.family:
            layers.add("household")
        if identity.speaker_id == PRIMARY_PERSON_ID:
            layers.add("friday")
        return frozenset(layers)
    if identity.tier == GUEST:
        return frozenset({"person"})
    return frozenset()


def identity_line(identity: TurnIdentity) -> str:
    if identity.own_voice:
        unnamed = not identity.name and identity.speaker_id == PRIMARY_PERSON_ID
        name = "you, the primary user" if unnamed else identity.name or "someone"
        voice, whose = ("your", "your") if unnamed else ("their", f"{name}'s")
        return (f"Speaker this turn: {name} (a short phrase in {voice} voice): may use {whose} private memories; "
                "memories can't be changed this turn.")
    if not identity.name and identity.speaker_id == PRIMARY_PERSON_ID \
            and identity.tier in (STRONG, BETWEEN):
        if identity.tier == STRONG:
            return ("Speaker this turn: you, the primary user (strong match): may use and "
                    "change your private memories.")
        return ("Speaker this turn: probably you, the primary user (not confirmed): no private "
                "memories this turn, and memories can't be changed.")
    name = identity.name or "someone"
    if identity.tier == STRONG:
        return (f"Speaker this turn: {name} (strong match): may use and change "
                f"{name}'s private memories.")
    if identity.tier == GUEST:
        return f"Speaker this turn: {identity.name or 'a guest'} (guest): only this guest's own memories."
    if identity.tier == BETWEEN:
        return (f"Speaker this turn: probably {name} (not confirmed): no private memories "
                "this turn, and memories can't be changed.")
    return "Speaker this turn: unknown: no private memories this turn, and memories can't be changed."


def sees_household(identity: TurnIdentity) -> bool:
    """Whether the turn may use what the household shares."""
    return (identity.tier == STRONG and identity.family) or identity.household_carry
