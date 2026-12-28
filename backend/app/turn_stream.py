"""End-of-turn logic for audio streamed from the tray app.

Pure counting, no I/O. Mirrors client/wake_listener.py: the pre-roll chunks
count as recording time but not as speech or silence (speech starts at the
follow-up onset), later chunks with RMS >= TURN_SILENCE_RMS count as speech,
quieter ones as silence.
"""

import re

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280
CHUNK_BYTES = CHUNK_SAMPLES * 2
CHUNK_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE
TURN_SILENCE_RMS = 300
# The fallback end of turn: 1.5 s of silence when the newest current
# transcript sounds finished, otherwise (unfinished, or none yet) 3.0 s.
TURN_SILENCE_SECONDS = 1.5
UNFINISHED_SILENCE_SECONDS = 3.0  # thinking pauses mid-sentence ran past 2 s
QUICK_SILENCE_SECONDS = 0.5
PAUSE_CHUNKS = 3
RESUME_CHUNKS = 3
TURN_MAX_SECONDS = 45.0
TURN_MIN_VOICED_SECONDS = 0.5
PARTIAL_EVERY_SECONDS = 0.5

_EPS = 1e-9
# Whole chunks, rounded: 0.5 s is 6.25 chunks, and six chunks (0.48 s) counts.
_PARTIAL_EVERY_CHUNKS = round(PARTIAL_EVERY_SECONDS / CHUNK_SECONDS)


_NOT_FINISHED_WORDS = frozenset({
    "and", "but", "or", "so", "because", "the", "a", "an", "to", "of", "with",
    "um", "uh", "like", "if", "then", "that",
})


# A lone answer is a whole reply, punctuated or not ("Confirm" came back
# unpunctuated live, and waited the unfinished fallback). "Thank you." is left
# out: a cough transcribes that way.
ANSWER_WORDS = frozenset({
    "yes", "yeah", "yep", "no", "nope", "confirm", "confirmed", "do it", "go ahead",
    "okay", "ok", "sure", "undo that", "undo", "put it back", "go on", "why",
})


def is_answer(text: str) -> bool:
    """True when the transcript is only an answer word or short answer phrase
    (case and punctuation ignored)."""
    words = " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())
    return words in ANSWER_WORDS


def sounds_finished(text: str) -> bool:
    """True when a transcript reads as a complete utterance: a lone answer
    word, or it ends in . ? or ! (not an ellipsis) and its last word is not a
    filler or dangling connective."""
    if is_answer(text):
        return True
    text = text.strip()
    if not text or text.endswith(("...", "\u2026")) or text[-1] not in ".?!":
        return False
    words = text.split()
    last = words[-1].lower().strip(".?!,;:\"'()[]")
    return last not in _NOT_FINISHED_WORDS


def _rms(chunk: bytes) -> float:
    samples = np.frombuffer(chunk, dtype=np.int16)
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0


class TurnStream:
    def __init__(
        self,
        turn_id: int,
        follow_up: bool,
        pre_roll_bytes: int = 0,
        pre_roll_voiced_seconds: float = 0.0,
        limit: float = TURN_SILENCE_RMS,
        level: float | None = None,
    ) -> None:
        # What counts as speech, and how loud the person usually is: the client
        # knows the room.
        self.limit = limit
        self.level = level
        self.keep = None  # (audio) -> the parts that are for her
        # Whose voice it is (see voices.py): the pieces judged so far, whether
        # she was called by name, and where the followed voice was last heard.
        self.pieces: list = []
        self.next_piece = 0
        self.called = not follow_up
        self.called_at = 0  # the chunk where she was called
        self.joined = False
        self._words = (None, None)
        self.cut: int | None = None
        # It began over her reply, and whether all it said so far was "stop".
        self.interrupting = False
        self.stop_said = False
        self.turn_id = turn_id
        self.follow_up = follow_up
        self.recorded_seconds = 0.0
        self.voiced_seconds = pre_roll_voiced_seconds
        self.ended = False
        self._pre_roll_bytes = pre_roll_bytes
        self._silence_seconds = 0.0
        # Silence that ends the turn. The session lowers it to
        # TURN_SILENCE_SECONDS when a transcript of all the speech so far sounds
        # finished; voiced audio resets it, since that transcript no longer
        # covers the words.
        self.silence_limit = UNFINISHED_SILENCE_SECONDS
        self._received = bytearray()
        self._pending = b""
        self._consumed = 0  # bytes already counted
        self._chunks_since_partial = 0
        self._voiced_since_partial = False
        self._heard_voice = False  # voiced chunk since the start or the last "resumed"
        self._paused = False
        self._silent_run = 0
        self._voiced_run = 0

    @property
    def silence_seconds(self) -> float:
        return self._silence_seconds

    def feed(self, pcm: bytes) -> list[str]:
        """Events in order: "pause", "resumed", "silence" (ends the stream), "cap"
        (ends the stream). Empty when nothing happened."""
        events: list[str] = []
        if self.ended:
            return events
        self._received += pcm
        data = self._pending + pcm
        usable = len(data) - len(data) % CHUNK_BYTES
        self._pending = data[usable:]
        for start in range(0, usable, CHUNK_BYTES):
            events += self._count(data[start:start + CHUNK_BYTES])
            if events and events[-1] in ("silence", "cap"):
                self.ended = True
                break
        return events

    def _count(self, chunk: bytes) -> list[str]:
        events: list[str] = []
        in_pre_roll = self._consumed < self._pre_roll_bytes
        self._consumed += CHUNK_BYTES
        self.recorded_seconds += CHUNK_SECONDS
        self._chunks_since_partial += 1
        if not in_pre_roll:
            if _rms(chunk) < self.limit:
                self._silence_seconds += CHUNK_SECONDS
                self._voiced_run = 0
                self._silent_run += 1
                if self._heard_voice and not self._paused and self._silent_run >= PAUSE_CHUNKS:
                    self._paused = True
                    events.append("pause")
            else:
                self._silence_seconds = 0.0
                self.silence_limit = UNFINISHED_SILENCE_SECONDS
                self.voiced_seconds += CHUNK_SECONDS
                self._voiced_since_partial = True
                self._heard_voice = True
                self._silent_run = 0
                self._voiced_run += 1
                if self._paused and self._voiced_run >= RESUME_CHUNKS:
                    self._paused = False
                    self._voiced_run = 0
                    events.append("resumed")
        if self._silence_seconds >= self.silence_limit - _EPS:
            events.append("silence")
        elif self.recorded_seconds >= TURN_MAX_SECONDS - _EPS:
            events.append("cap")
        return events

    def audio(self) -> bytes:
        """What was said to her: all of it, unless others were heard too."""
        return bytes(self._received) if self.keep is None else self.keep(bytes(self._received))

    @property
    def words(self) -> tuple:
        """What a transcript must match to still be current: how much was said,
        and which of it is for her (a piece judged since can take some away)."""
        seen = (self.voiced_seconds, len(self.pieces), self.cut)
        if self._words[0] != seen:
            kept = None
            if self.keep is not None:
                audio = self.audio()
                chunks = (audio[i:i + CHUNK_BYTES] for i in range(0, len(audio) - CHUNK_BYTES + 1, CHUNK_BYTES))
                kept = hash(tuple(c for c in chunks if _rms(c) >= self.limit))
            self._words = (seen, (self.voiced_seconds, kept))
        return self._words[1]

    @property
    def chunks(self) -> int:
        return self._consumed // CHUNK_BYTES

    def piece(self, start: int, count: int) -> bytes:
        return bytes(self._received[start * CHUNK_BYTES:(start + count) * CHUNK_BYTES])

    def has_enough_speech(self) -> bool:
        return self.voiced_seconds >= TURN_MIN_VOICED_SECONDS - _EPS

    def wants_partial(self) -> bool:
        return (
            not self.ended
            and self._voiced_since_partial
            and self._chunks_since_partial >= _PARTIAL_EVERY_CHUNKS
        )

    def mark_partial(self) -> None:
        self._chunks_since_partial = 0
        self._voiced_since_partial = False
