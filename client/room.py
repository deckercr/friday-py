"""How loud the room is, and how loud a sound must be to count as someone
talking to her. In a quiet room that is the old fixed level; with a TV on it
rises above the TV, but never past half of how loud the person talks."""
import collections

import numpy as np

BASE_LIMIT = 300.0   # RMS of an 80 ms chunk
MAX_LIMIT = 3000.0
QUIET_NOISE = 200.0  # up to here the room is quiet
NOISE_MARGIN = 1.5
LEVEL_SHARE = 0.5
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
    def limit(self) -> float:
        noise = self.noise
        if noise <= QUIET_NOISE:
            return BASE_LIMIT
        limit = max(BASE_LIMIT, NOISE_MARGIN * noise)
        if self.level is not None:
            limit = min(limit, max(BASE_LIMIT, LEVEL_SHARE * self.level))
        return min(limit, MAX_LIMIT)

    def called(self, loudness: list) -> None:
        """Her name was just said: its loudest part, not the room before it."""
        self.level = max([*loudness, 1.0])

    def talked(self, loudness: list, limit: float, fresh: bool = False) -> None:
        """Someone talked to her: the chunks' RMS. fresh: she was just called,
        so this may be someone else than before."""
        loud = [r for r in loudness if r >= limit]
        if not loud:
            return
        level = float(np.percentile(loud, 80))
        self.level = level if fresh or self.level is None else (self.level + level) / 2
