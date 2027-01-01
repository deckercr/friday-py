"""How loud the room is, and how loud a sound must be to count as someone
talking to her. In a quiet room that is the old fixed level; with a TV on it
rises above the TV and near how loud the person talks, but never past half of
that. Measured 2026-12-28: every second of the user's was 2133 or more, the TV
mostly under 1100 with moments of 1300-1800 that a limit from the TV alone let in."""
import collections

import numpy as np

BASE_LIMIT = 300.0   # RMS of an 80 ms chunk
MAX_LIMIT = 3000.0
QUIET_NOISE = 200.0  # up to here the room is quiet
NOISE_MARGIN = 1.5
LEVEL_SHARE = 0.5
PERSON_SHARE = 0.4   # with noise about, a sound this near the person's own level counts...
QUIET_SHARE = 0.25    # over her own voice in a quiet room: her echo is not a person
PERSON_LIMIT = 1800.0  # ...but a soft "yes" (2161) always does
KEEP_CHUNKS = 375    # 30 s of the sound between turns
MIN_CHUNKS = 25


class Room:
    def __init__(self):
        self._between = collections.deque(maxlen=KEEP_CHUNKS)
        self.level = None  # how loud the last person who talked to her was

    def hear(self, rms: float) -> None:
        """A chunk heard while nobody's turn is being recorded."""
        self._between.append(rms)

    @property
    def noise(self) -> float:
        if len(self._between) < MIN_CHUNKS:
            return 0.0
        return float(np.percentile(self._between, 80))

    @property
    def noisy(self) -> bool:
        return self.noise > QUIET_NOISE

    @property
    def limit(self) -> float:
        noise = self.noise
        if noise <= QUIET_NOISE:
            return BASE_LIMIT
        limit = max(BASE_LIMIT, NOISE_MARGIN * noise)
        if self.level is not None:
            limit = max(limit, min(PERSON_SHARE * self.level, PERSON_LIMIT))
            limit = min(limit, max(BASE_LIMIT, LEVEL_SHARE * self.level))
        return min(limit, MAX_LIMIT)

    @property
    def over_her(self) -> float:
        """The limit while she talks: loud speakers leave some echo of her."""
        if self.level is None:
            return self.limit
        return max(self.limit, min(QUIET_SHARE * self.level, PERSON_LIMIT))

    def called(self, loudness: list) -> None:
        """Her name was just said: its loudest part, not the room before it."""
        self.level = max([*loudness, 1.0])

    def talked(self, loudness: list, limit: float, fresh: bool = False) -> None:
        """Someone talked to her: the chunks' RMS. fresh: she was just called,
        so this may be someone else than before."""
        loud = [r for r in loudness if r >= limit]
        if not loud:
            return
        level = float(np.percentile(loud, 90))
        self.level = level if fresh or self.level is None else (self.level + level) / 2
