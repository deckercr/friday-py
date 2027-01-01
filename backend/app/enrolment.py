"""Teaching Friday a voice by talking: three read sentences become anchors."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace
from typing import Callable

from app.guests import cosine
from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.voicelevels import DEFAULT_BETWEEN
from app.voiceid import (
    ANCHOR_MIN_SPEECH_SECONDS, MIN_SCORE_SPEECH_SECONDS, PROVISIONAL_MATCH_SCORE, VoiceMatch,
    spoken_name,
)

logger = logging.getLogger(__name__)

LAPSE_SECONDS = 120.0
NEW_MIC_ENROL_SCORE = 0.3
# Cosine every two readings must reach. One voice's own came out at 0.78-0.82.
SAME_VOICE_SCORE = 0.5
SENTENCES = (
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Please call Stella and ask her to bring these things with her from the store.",
    "On sunny mornings we like to walk to the park and watch the boats go by.",
)
NOT_ENROLLED_TEXT = "I need to know your voice first. Say: Friday, learn my voice."
SAVE_FAILED_TEXT = "Sorry, I couldn't save that. Please try again later."
NOT_SURE_TEXT = "I'm not sure that's you, so I won't change how I know your voice."
THATS_YOU_TEXT = "That's you. Say: Friday, learn my voice."
CHECK_SENTENCE = "Today is a good day to check that this is really me."
STOPPED_TEXT = "Okay, I've stopped."
_TO_READ = re.compile("|".join(re.escape(sentence) for sentence in (*SENTENCES, CHECK_SENTENCE)))

_SELF = re.compile(
    r"^(friday[,.!]?\s+)?(please\s+)?(learn|remember|enrol|enroll)\s+my\s+voice\s*[.!?]*\s*$", re.I)
_INTRODUCE = re.compile(
    r"^(friday[,.!]?\s+)?(this\s+is|meet|say\s+(hi|hello)\s+to)\s+"
    r"(my\s+(?P<rel>wife|husband|partner|son|daughter|kid|child|mom|mother|dad|father"
    r"|brother|sister|friend)\s+)?(?P<name>[a-z][a-z'-]+)\s*[.!?]*\s*$", re.I)
_NOT_NAMES = frozenset(
    "a an the it is it's that this what my me your our great fine good okay ok not just so"
    " really very actually you them everyone everybody why how where when who there here".split())
_STOP = re.compile(r"^\s*(friday[,.!]?\s+)?(stop|cancel|never\s*mind)\s*[.!]?\s*$", re.I)


def on_screen(text: str) -> str:
    """Her words as the chat gets them: a sentence to read out is marked, which
    the window shows in bold and in parentheses. She speaks the plain words."""
    return _TO_READ.sub(lambda found: f"**({found[0]})**", text)


def split_to_read(text: str) -> tuple[str, str]:
    """(what she says before the sentence to read out, that sentence or "")."""
    found = _TO_READ.search(text)
    return (text[:found.start()].strip(), found[0]) if found else (text, "")


def is_plausible_name(name: str) -> bool:
    """A first name worth introducing: letters, apostrophes and hyphens only,
    and not a filler word or Friday herself."""
    return (re.fullmatch(r"[A-Za-z][A-Za-z'-]*", name) is not None
            and name.lower() not in _NOT_NAMES and name.lower() != "friday")


@dataclass(frozen=True)
class EnrolCommand:
    kind: str  # "self" | "introduce"
    name: str | None
    relationship: str
    person_id: int | None = None  # kind "self": who is redoing; None = resolve from the voice


def parse_command(text: str) -> EnrolCommand | None:
    text = text.strip()
    if _SELF.match(text):
        return EnrolCommand("self", None, "")
    found = _INTRODUCE.match(text)
    if found is None:
        return None
    name = found.group("name")
    if name.lower() in _NOT_NAMES or name.lower() == "friday" or not name[0].isupper():
        return None
    rel = found.group("rel")
    return EnrolCommand("introduce", name.title(), rel.lower() if rel else "family")


class Enrolment:
    """One session's enrolment in progress. Readings stay in memory until the
    third; only then is anything saved."""

    def __init__(self, prints, store, clock: Callable[[], float] = time.monotonic,
                 model: Callable[[], str] = lambda: ""):
        self._prints, self._store, self._clock, self._model = prints, store, clock, model
        self._command: EnrolCommand | None = None
        self._embeddings: list[list[float]] = []
        self._seconds: list[float] = []
        self._checking = False
        self._last = 0.0
        self._learned = False  # the last one went through to the end
        self.on_learned: Callable[[int], None] = lambda person_id: None

    @property
    def active(self) -> bool:
        if self._command is not None and self._clock() - self._last > LAPSE_SECONDS:
            self.end()
        return self._command is not None

    @property
    def done(self) -> int:
        """How many of the sentences are read."""
        return len(SENTENCES) if self._learned else len(self._embeddings)

    @property
    def sentence(self) -> str:
        """The one to read now."""
        if not self.active:
            return ""
        return CHECK_SENTENCE if self._checking else SENTENCES[len(self._embeddings)]

    def end(self) -> None:
        self._command = None
        self._checking = False
        self._embeddings, self._seconds = [], []

    def is_stop(self, text: str) -> bool:
        return self.active and _STOP.match(text) is not None

    def wants_draft_blocked(self, text: str) -> bool:
        return self.active or parse_command(text) is not None

    def _refusal(self, command: EnrolCommand, match: VoiceMatch) -> str | None:
        """Why this voice may not start the enrolment, or None if it may."""
        if command.kind == "introduce":
            if not (match.known and match.best_person_id == PRIMARY_PERSON_ID):
                admin = self._prints.person_name(PRIMARY_PERSON_ID)
                return (f"Sorry, only {admin or 'the admin'} can introduce someone, "
                        "and I'm not sure that's you.")
            return None
        # People may only change how Friday knows their own voice.
        if match.reason != "scored" or match.best_score is None:
            return NOT_SURE_TEXT
        person = command.person_id if command.person_id is not None else self.self_person(match)
        if match.best_person_id != person:
            return NOT_SURE_TEXT
        if self._prints.has_anchors_on(person, match.mic):
            needed = match.strong_level if match.strong_level is not None \
                else PROVISIONAL_MATCH_SCORE
        elif person == PRIMARY_PERSON_ID:
            needed = NEW_MIC_ENROL_SCORE
        else:
            # A family member on a mic with no readings of theirs yet: their own
            # in-between ("maybe you") level, a higher bar than the admin's 0.30.
            needed = match.between_level if match.between_level is not None \
                else DEFAULT_BETWEEN
        return NOT_SURE_TEXT if match.best_score < needed else None

    def self_person(self, match: VoiceMatch) -> int:
        """Who "learn my voice" is for: the admin when no voices are enrolled at all,
        otherwise whoever the voice matched best."""
        if not self._prints.has_any_anchors():
            return PRIMARY_PERSON_ID
        return match.best_person_id if match.best_person_id is not None else PRIMARY_PERSON_ID

    def _resolved(self, command: EnrolCommand, match: VoiceMatch) -> EnrolCommand:
        if command.kind == "self" and command.person_id is None:
            return replace(command, person_id=self.self_person(match))
        return command

    def _start_readings(self, command: EnrolCommand) -> str:
        opening = f"Hi {command.name}." if command.kind == "introduce" else "Okay."
        self._command = command
        self._checking = self._learned = False
        self._embeddings, self._seconds = [], []
        self._last = self._clock()
        return f"{opening} Please repeat three sentences after me. First: {SENTENCES[0]}"

    def begin(self, command: EnrolCommand, match: VoiceMatch) -> str:
        if command.kind == "introduce":
            admin = self._prints.person_name(PRIMARY_PERSON_ID)
            if not self._prints.has_anchors(PRIMARY_PERSON_ID):
                return NOT_ENROLLED_TEXT
            if admin is not None and admin.lower() == command.name.lower():
                return THATS_YOU_TEXT
        elif not self._prints.has_any_anchors():
            return self._start_readings(replace(command, person_id=PRIMARY_PERSON_ID))
        if match.reason != "scored" or not match.embedding:
            # Too short to score: ask for a longer sentence to check instead.
            self._command = command
            self._checking, self._learned = True, False
            self._embeddings, self._seconds = [], []
            self._last = self._clock()
            return f"To make sure it's you, please say: {CHECK_SENTENCE}"
        refusal = self._refusal(command, match)
        if refusal is not None:
            return refusal
        return self._start_readings(self._resolved(command, match))

    def take(self, transcript: str, match: VoiceMatch | None) -> str:
        command = self._command
        if command is None:
            return ""
        if _STOP.match(transcript):
            self.end()
            return STOPPED_TEXT
        if match is None:
            return ""
        self._last = self._clock()
        if self._checking:
            if (match.reason != "scored" or not match.embedding
                    or match.speech_seconds < MIN_SCORE_SPEECH_SECONDS):
                return f"I didn't catch enough of that. Please say: {CHECK_SENTENCE}"
            refusal = self._refusal(command, match)
            if refusal is not None:
                self.end()
                return refusal
            return self._start_readings(self._resolved(command, match))
        if (command.kind == "introduce" and match.known
                and match.best_person_id is not None
                and (match.best_name or "").lower() != command.name.lower()):
            other = spoken_name(match) or self._prints.person_name(match.best_person_id) \
                or "someone else"
            return f"That sounded like {other}. Please have {command.name} read it."
        index = len(self._embeddings)
        if match.speech_seconds < ANCHOR_MIN_SPEECH_SECONDS or not match.embedding:
            return f"I didn't catch enough of that. Please say it again: {SENTENCES[index]}"
        # Whoever started was checked; whoever reads must be too, or their voice
        # would replace the one she knows.
        if (command.kind == "self" and self._prints.has_any_anchors()
                and self._refusal(command, match) is not None):
            return f"That didn't sound like you. Please say it again: {SENTENCES[index]}"
        if any(cosine(match.embedding, e) < SAME_VOICE_SCORE for e in self._embeddings):
            # Which of the voices is the right one can't be told, so none is kept.
            self._embeddings, self._seconds = [], []
            return ("That didn't sound like the same voice as before, so let's start again. "
                    f"First: {SENTENCES[0]}")
        self._embeddings.append(match.embedding)
        self._seconds.append(match.speech_seconds)
        if len(self._embeddings) == 1:
            return f"Thanks. Next: {SENTENCES[1]}"
        if len(self._embeddings) == 2:
            return f"Thanks. Last one: {SENTENCES[2]}"
        try:
            if command.kind == "self":
                person_id = command.person_id if command.person_id is not None \
                    else PRIMARY_PERSON_ID
            else:
                person_id = self._store.find_or_create_person(command.name, command.relationship)
                if person_id == PRIMARY_PERSON_ID:
                    self.end()
                    return THATS_YOU_TEXT
            # Family first: a failed set_family leaves no prints on a non-family
            # person; prints that then fail to save leave a harmless family flag.
            if command.kind != "self":
                self._store.set_family(person_id, True)
            self._prints.replace_anchors(
                person_id, match.mic, self._embeddings, self._seconds, self._model())
        except Exception:
            logger.exception("Could not save the voice anchors")
            self.end()
            return SAVE_FAILED_TEXT
        self.end()
        self._learned = True
        self.on_learned(person_id)
        if command.kind == "self":
            return "Thanks. I'll know your voice now."
        return f"Thanks, {command.name}. I'll know your voice now."
