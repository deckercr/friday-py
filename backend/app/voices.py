"""Whose voices a conversation follows. Saying "Friday" brings a voice in; what
other voices say is not for her. Loudness decides at once (the client's limit),
the voice match confirms. Measured 2026-12-28 with a TV on: the user's seconds
scored 0.18-0.57 at RMS 1964-5536, everything else at most 0.34 and 1624."""
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.turn_stream import CHUNK_BYTES, CHUNK_SAMPLES, CHUNK_SECONDS, TURN_SILENCE_RMS

logger = logging.getLogger(__name__)

PIECE_CHUNKS = 12            # about a second
STEP_CHUNKS = 6
MIN_LOUD_CHUNKS = 2          # of a piece, or there is nobody to judge
FORGET_SECONDS = 150.0       # the client's window is 120 s
THEIRS = 0.20                # with a noisy room's loudness check
THEIRS_QUIET = 0.25          # without one
CLEAR = 0.30
SURE = 0.45                  # at any loudness
JOIN_CHUNKS = 7             # voice ID needs half a second
SHORT = 0.10                 # a loud "yes" under a second
NOT_THEIRS = 0.12            # below this a stretch away from theirs is cut out
LEVEL_SHARE = 0.4
AFTERWARDS = 0.15            # the user never scored this low; the TV often does
SAME_MIC = 0.15              # samples from this very talk match everything here better
HER_NAME_FIRST = re.compile(r"^\W*(?:(?:hey|hi|okay|ok|yo|good)\W+)?friday\b", re.IGNORECASE)
_STOP = re.compile(r"^\W*(?:please\W+)?(?:stop|wait|hold on|be quiet|friday)\b", re.IGNORECASE)

_ONLY_STOP = re.compile(
    r"^\W*(?:(?:hey|okay|ok|please|no|friday)\W+)*"
    r"(?:stop(?:\s+(?:talking|there))?|wait|hold\s+on|be\s+quiet|quiet|shut\s+up|hush|(?:that'?s\s+)?enough|never\s*mind)"
    r"(?:\W+(?:stop|wait|please|now|friday|thanks|thank\s+you))*\W*$", re.IGNORECASE)


@dataclass
class Voice:
    person_id: int | None
    heard: list = field(default_factory=list)  # embeddings from this talk, newest last


@dataclass(frozen=True)
class Piece:
    start: int       # in chunks
    score: float
    loud: float      # RMS of its loud chunks
    loud_seconds: float
    theirs: bool
    unsure: bool = False  # voice ID couldn't say, so loudness decided


def _unit(embedding) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float64)
    return vector / (np.linalg.norm(vector) or 1.0)


def loudness(pcm: bytes) -> np.ndarray:
    samples = np.frombuffer(pcm[:len(pcm) - len(pcm) % CHUNK_BYTES], dtype="<i2").astype(np.float64)
    return np.sqrt((samples.reshape(-1, CHUNK_SAMPLES) ** 2).mean(axis=1)) if samples.size else np.zeros(0)


class Voices:
    """One session's followed voices. Its blocking methods run on threads."""

    def __init__(self, voiceid, clock: Callable[[], float] = time.monotonic):
        self._voiceid = voiceid
        self._clock = clock
        self._lock = threading.Lock()
        self._voices: list[Voice] = []
        self._last = clock()

    def __len__(self) -> int:
        return len(self._voices)

    def opened(self) -> None:
        """A turn starts: a talk long over is forgotten."""
        with self._lock:
            if self._clock() - self._last > FORGET_SECONDS:
                self._voices = []

    def talked(self) -> None:
        with self._lock:
            self._last = self._clock()

    def judge(self, pcm: bytes, start: int, limit: float, level: float | None, mic: str, ask: bool = True) -> Piece | None:
        """How well a piece fits the followed voices. None when it holds too
        little sound. When voice ID can't say, or isn't to be asked, it counts
        as theirs."""
        rms = loudness(pcm)
        loud = rms[rms >= limit]
        if len(loud) < MIN_LOUD_CHUNKS or not self._voices:
            return None
        by_loudness = Piece(start, 1.0, float(loud.max()), len(loud) * CHUNK_SECONDS, True, unsure=True)
        if not ask:
            return by_loudness
        try:
            embedding = _unit(self._voiceid.embed(pcm))
            people = self._voiceid.scores(embedding, mic)
        except Exception as error:  # noqa: BLE001 - then loudness alone decides
            logger.warning("the voice can't be followed: %s", error)
            return by_loudness
        with self._lock:
            score = max((self._score(v, embedding, people) for v in self._voices), default=0.0)
        strength = float(np.sqrt((loud ** 2).mean()))
        seconds = len(loud) * CHUNK_SECONDS
        near = level is None or strength >= LEVEL_SHARE * level
        if limit > TURN_SILENCE_RMS:
            theirs = score >= SURE or (near and score >= (THEIRS if seconds >= 0.6 else SHORT))
        else:
            theirs = score >= THEIRS_QUIET or (near and seconds < 0.6 and score >= SHORT)
        return Piece(start, score, strength, seconds, theirs)

    @staticmethod
    def _score(voice: Voice, embedding: np.ndarray, people: dict[int, float]) -> float:
        known = people.get(voice.person_id, -1.0) if voice.person_id is not None else -1.0
        return max([known, *(float(embedding @ h) - SAME_MIC for h in voice.heard)])

    def join(self, pcm: bytes, mic: str, limit: float = TURN_SILENCE_RMS) -> bool:
        """She was called: the voice that did it is followed from now on. Only
        its loud part is learned, not the room around it."""
        rms = loudness(pcm)
        loud = b"".join(pcm[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES] for i in np.flatnonzero(rms >= limit))
        if len(loud) >= JOIN_CHUNKS * CHUNK_BYTES:
            pcm = loud
        try:
            embedding = _unit(self._voiceid.embed(pcm))
            people = self._voiceid.scores(embedding, mic)
        except Exception as error:  # noqa: BLE001
            logger.warning("the voice that called her can't be told: %s", error)
            return False
        best = max(people, key=people.get, default=None)
        person = best if best is not None and people[best] >= THEIRS_QUIET else None
        with self._lock:
            self._last = self._clock()
            if person is not None:
                if all(v.person_id != person for v in self._voices):
                    self._voices.append(Voice(person))
            elif not any(self._score(v, embedding, people) >= SURE for v in self._voices):
                self._voices.append(Voice(None, [embedding]))
        return True

    def _unknown(self, embedding: np.ndarray) -> Voice | None:
        """The followed voice without a name that this sounds like."""
        return next((v for v in reversed(self._voices) if v.person_id is None and self._score(v, embedding, {}) >= CLEAR), None)

    def follow(self, person_id: int) -> None:
        """Somebody was just introduced to her."""
        with self._lock:
            self._last = self._clock()
            if all(v.person_id != person_id for v in self._voices):
                self._voices.append(Voice(person_id))

    def learn(self, match, noisy: bool = False) -> None:
        """A whole turn's match: more to go by than the second she was called in.
        In a noisy room it holds the noise as well, so somebody with samples is
        known by those alone. It never brings a voice in: only calling her does,
        and the match may be of somebody else who talked during the turn."""
        if match is None or match.embedding is None or match.reason != "scored":
            return
        embedding = _unit(match.embedding)
        with self._lock:
            if match.best_score is not None and match.best_score >= (match.between_level or 0.35):
                voice = next((v for v in self._voices if v.person_id == match.best_person_id), None)
                if voice is None and (voice := self._unknown(embedding)) is not None:
                    voice.person_id = match.best_person_id  # now there was enough to tell who called
            else:
                voice = self._unknown(embedding)
            if voice is not None and not (noisy and voice.person_id is not None):
                voice.heard = [*voice.heard, embedding][-3:]


def for_her(pieces: list[Piece]) -> bool:
    """Whether a followed voice is talking: one clear piece, or half of them.
    Over many pieces, one bare match is luck."""
    theirs = [p for p in pieces if p.theirs]
    return any(p.score >= CLEAR for p in theirs) or bool(theirs) and 2 * len(theirs) >= len(pieces)


def over_her(pieces: list[Piece], limit: float) -> bool:
    """Whether a followed voice talks over her. In a noisy room a short sound
    needs a real match: a noise at 0.17 once stopped her as "Okay."."""
    return for_her(pieces) and (limit <= TURN_SILENCE_RMS or any(p.theirs and p.score >= THEIRS for p in pieces))


def only_stop(text: str) -> bool:
    """Said over her reply, this asks for nothing but quiet."""
    return bool(_ONLY_STOP.match(text))


def wants_quiet(text: str) -> bool:
    return bool(_STOP.search(text))


def keep(pcm: bytes, limit: float, pieces: list[Piece]) -> bytes:
    """The parts of a turn that are for her: in a noisy room only what is loud
    enough, with half a second either side; and nothing that clearly is someone
    else, more than a second away from a followed voice."""
    kept = _less_others(_loud_parts(pcm, limit), limit, pieces)
    if kept.all():
        return pcm
    return b"".join(pcm[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES] for i in np.flatnonzero(kept))


def others(pcm: bytes, limit: float, pieces: list[Piece]) -> tuple:
    """The chunks `keep` leaves out because of whose voice they hold, quiet
    ones too. More silence at the end doesn't change it."""
    loud = _loud_parts(pcm, limit)
    return tuple(np.flatnonzero(loud & ~_less_others(loud, limit, pieces)).tolist())


def _loud_parts(pcm: bytes, limit: float) -> np.ndarray:
    rms = loudness(pcm)
    if limit <= TURN_SILENCE_RMS:
        return np.ones(len(rms), dtype=bool)
    kept = np.zeros(len(rms), dtype=bool)
    for i in np.flatnonzero(rms >= limit):
        kept[max(0, i - STEP_CHUNKS):i + STEP_CHUNKS + 1] = True
    return kept


def _less_others(loud: np.ndarray, limit: float, pieces: list[Piece]) -> np.ndarray:
    kept = loud.copy()
    theirs = [p for p in pieces if p.theirs]
    if theirs:
        last = max(p.start for p in theirs)
        after = [p for p in pieces if p.start > last]
        if limit > TURN_SILENCE_RMS and after and all(p.score < AFTERWARDS for p in after):
            kept[last + PIECE_CHUNKS + STEP_CHUNKS:] = False  # they stopped; the TV has loud moments too
        for piece in pieces:
            if piece.score < NOT_THEIRS and not piece.theirs \
                    and all(abs(piece.start - t.start) > 2 * PIECE_CHUNKS for t in theirs):
                kept[piece.start:piece.start + PIECE_CHUNKS] = False
    return kept
