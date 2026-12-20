"""End-of-turn logic for audio streamed from the tray app.

Pure counting, no I/O. Mirrors client/wake_listener.py: the pre-roll chunks
count as recording time but not as speech or silence (speech starts at the
follow-up onset), later chunks with RMS >= TURN_SILENCE_RMS count as speech,
quieter ones as silence.
"""

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280
CHUNK_BYTES = CHUNK_SAMPLES * 2
CHUNK_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE
TURN_SILENCE_RMS = 300
TURN_SILENCE_SECONDS = 2.0
TURN_MAX_SECONDS = 45.0
TURN_MIN_VOICED_SECONDS = 0.5
PARTIAL_EVERY_SECONDS = 0.5

_EPS = 1e-9
# Whole chunks, rounded: 0.5 s is 6.25 chunks, and six chunks (0.48 s) counts.
_PARTIAL_EVERY_CHUNKS = round(PARTIAL_EVERY_SECONDS / CHUNK_SECONDS)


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
    ) -> None:
        self.turn_id = turn_id
        self.follow_up = follow_up
        self.recorded_seconds = 0.0
        self.voiced_seconds = pre_roll_voiced_seconds
        self.ended = False
        self._pre_roll_bytes = pre_roll_bytes
        self._silence_seconds = 0.0
        self._received = bytearray()
        self._pending = b""
        self._consumed = 0  # bytes already counted
        self._chunks_since_partial = 0
        self._voiced_since_partial = False

    def feed(self, pcm: bytes) -> str | None:
        if self.ended:
            return None
        self._received += pcm
        data = self._pending + pcm
        usable = len(data) - len(data) % CHUNK_BYTES
        self._pending = data[usable:]
        for start in range(0, usable, CHUNK_BYTES):
            reason = self._count(data[start:start + CHUNK_BYTES])
            if reason:
                self.ended = True
                return reason
        return None

    def _count(self, chunk: bytes) -> str | None:
        in_pre_roll = self._consumed < self._pre_roll_bytes
        self._consumed += CHUNK_BYTES
        self.recorded_seconds += CHUNK_SECONDS
        self._chunks_since_partial += 1
        if not in_pre_roll:
            if _rms(chunk) < TURN_SILENCE_RMS:
                self._silence_seconds += CHUNK_SECONDS
            else:
                self._silence_seconds = 0.0
                self.voiced_seconds += CHUNK_SECONDS
                self._voiced_since_partial = True
        if self._silence_seconds >= TURN_SILENCE_SECONDS - _EPS:
            return "silence"
        if self.recorded_seconds >= TURN_MAX_SECONDS - _EPS:
            return "cap"
        return None

    def audio(self) -> bytes:
        return bytes(self._received)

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
