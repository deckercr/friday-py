"""Whose voice a short phrase is. Under 1.5 s of speech a voice isn't scored like
a sentence is, but it can still be compared, and several phrases together make
enough. The audio kept for that is in memory only."""
import logging
import threading
import time
from dataclasses import dataclass

from app.voiceid import (
    MIN_SCORE_SPEECH_SECONDS, PROVISIONAL_MATCH_SCORE, SAMPLE_RATE, ShortVoice, VoiceMatch, voiced_audio,
)

logger = logging.getLogger(__name__)

# Measured 2026-12-30 with 20 phrases each from two people and 117 computer voices,
# against the first person: others at most 0.25 (0.35 when that person's samples came
# from another microphone), their own 0.41 to 0.66 (0.24 to 0.62), two together 0.53 up.
MIN_SHORT_SECONDS = 0.4   # of voice; half of real short phrases hold less than 0.5
MIN_SERVICE_SECONDS = 0.5  # of sound, the quiet around the voice included
SHORT_MATCH = 0.50        # one phrase alone; never below the person's own strong level
SHORT_OTHER = 0.19        # below this it is nobody she knows
SHORT_JOIN = 0.35         # a phrase less like someone than this never adds to theirs
ADD_UP_SECONDS = 120.0
MOST_SECONDS = 6.0
_BETWEEN = 0.35


@dataclass(frozen=True)
class _Phrase:
    turn_id: int | None
    at: float
    mic: str
    person_id: int | None
    audio: bytes
    seconds: float


class ShortVoices:
    """One session's short phrases. `check` blocks and runs on threads."""

    def __init__(self, voiceid, clock=time.monotonic):
        self._voiceid = voiceid
        self._clock = clock
        self._lock = threading.Lock()
        self._phrases: list[_Phrase] = []
        self._started = 0  # checks and clears begun so far
        self._newest = 0   # the latest of them that has told its result

    def clear(self) -> None:
        self._clear(self._begin())

    def _begin(self) -> int:
        with self._lock:
            self._started += 1
            return self._started

    def _current(self, began: int) -> bool:
        """Under the lock: nothing begun later has told its result yet. A thrown-away
        draft's comparison can end after the whole turn's, and then counts for nothing."""
        if began < self._newest:
            return False
        self._newest = began
        return True

    def _clear(self, began: int) -> None:
        with self._lock:
            if self._current(began):
                self._phrases = []

    def check(self, pcm: bytes, mic: str, limit: float, turn_id: int | None,
              expected: int | None) -> ShortVoice | None:
        """What the phrase sounds like, given who spoke last (`expected`). None when
        it holds too little speech or the comparison fails. Never raises."""
        try:
            return self._check(pcm, mic, limit, turn_id, expected)
        except Exception:
            logger.exception("a short phrase could not be compared")
            return None

    def _check(self, pcm, mic, limit, turn_id, expected) -> ShortVoice | None:
        audio, seconds = voiced_audio(pcm, limit)
        if seconds < MIN_SHORT_SECONDS or len(audio) < MIN_SERVICE_SECONDS * SAMPLE_RATE * 2:
            return None
        began = self._begin()
        match = self._voiceid.compare(audio, seconds, mic)
        if match.reason != "scored" or match.best_score is None:
            return None
        verdict = _verdict(match, expected)
        if verdict == "other":
            self._clear(began)
        elif verdict != "match":
            together = self._add(_Phrase(turn_id, self._clock(), mic, match.best_person_id, audio, seconds),
                                 joins=match.best_score >= SHORT_JOIN, began=began)
            total = sum(p.seconds for p in together)
            if len(together) > 1 and total >= MIN_SCORE_SPEECH_SECONDS:
                summed = self._voiceid.compare(b"".join(p.audio for p in together), total, mic)
                with self._lock:
                    current = self._current(began)
                if current and expected is not None and summed.known and summed.best_person_id != expected:
                    self._clear(began)
                    return _short(summed, "other", added_up=True)
                if current and summed.known and summed.best_person_id == match.best_person_id:
                    return _short(summed, "match", added_up=True)
        return _short(match, verdict)

    def _add(self, phrase: _Phrase, joins: bool, began: int) -> list[_Phrase]:
        """The phrases that each sound most like the same person, this one last:
        two people taking turns are never added into one voice. A turn judged
        again (a draft, then the whole turn) replaces its earlier audio."""
        with self._lock:
            if not self._current(began):
                return [phrase]
            kept = [p for p in self._phrases if p.mic == phrase.mic and phrase.at - p.at <= ADD_UP_SECONDS
                    and (phrase.turn_id is None or p.turn_id != phrase.turn_id)]
            if joins:
                kept.append(phrase)
            while len(kept) > 1 and sum(p.seconds for p in kept) > MOST_SECONDS:
                kept.pop(0)
            self._phrases = kept
            return [p for p in kept if p.person_id == phrase.person_id] if joins else [phrase]


def _verdict(match: VoiceMatch, expected: int | None) -> str:
    strong = match.strong_level if match.strong_level is not None else PROVISIONAL_MATCH_SCORE
    between = match.between_level if match.between_level is not None else _BETWEEN
    if match.best_score < SHORT_OTHER:
        return "other"
    if expected is not None and match.best_person_id != expected:
        return "other" if match.best_score >= between else "unclear"
    if match.best_score >= max(SHORT_MATCH, strong):
        return "match" if expected is not None else "probably"
    return "unclear"


def _short(match: VoiceMatch, verdict: str, added_up: bool = False) -> ShortVoice:
    return ShortVoice(verdict, match.best_person_id, match.best_name, match.best_score,
                      match.speech_seconds, added_up)
