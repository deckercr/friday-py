"""Tune a freshly chosen mic's volume to its room.

The built-in laptop mic sits at 100% while its 0 dB level is 10%: in a quiet
room that is RMS ~9800 per block against ~10 at 10%, and barge-in fires above
RMS 300, so she paused every second. After a mic is picked the tray measures
the room noise (median block RMS over 2 s of the chunks it already reads from
the canceller) and, while that is above MIC_TUNE_MAX_RMS, lowers the mic's
volume to 70% of what it is, waits, and measures 1 s again. Finally it raises
the volume a little (BUMP_FACTOR) if the room stays quiet, because short soft
questions ("Friday, are you ready?") fell under the 0.5 s speech count once a
mic was tuned down; the bump is undone if the room then passes BUMP_MAX_RMS.
"""
import collections
import statistics
import subprocess
import threading
import time

import numpy as np

from mic_status import source_volume

MIC_TUNE_MAX_RMS = 150        # half the barge-in threshold (300)
FIRST_MEASURE_SECONDS = 2.0
REMEASURE_SECONDS = 1.0
SETTLE_SECONDS = 0.3
MAX_STEPS = 8
STEP_FACTOR = 0.7
MIN_PERCENT = 1
BUMP_FACTOR = 1.15            # pactl percent is cubic: +15% is about +3.6 dB
BUMP_MAX_RMS = 200            # two-thirds of the barge-in threshold (300)
# After a mic switch the helper may take a few seconds to deliver again.
MEASURE_GRACE_SECONDS = 8.0
CHUNK_SAMPLES = 1280
SAMPLE_RATE = 16000
PACTL_TIMEOUT_SECONDS = 3


def block_rms(chunk: bytes) -> float:
    samples = np.frombuffer(chunk[: len(chunk) // 2 * 2], dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0


class ChunkTap:
    """Hands recent mic chunks to the tuner. The mic thread calls feed() for
    every chunk (cheap, does nothing unless a measurement is waiting)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Condition()
        self._wanted = None       # list being filled, or None
        self._limit = 0

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            if self._wanted is None:
                return
            self._wanted.append(chunk)
            if len(self._wanted) >= self._limit:
                self._lock.notify_all()

    def collect(self, seconds: float, stop: threading.Event, grace: float = MEASURE_GRACE_SECONDS) -> list:
        """The next `seconds` of chunks (fewer if the mic stalls or `stop` is set)."""
        limit = max(1, round(seconds * SAMPLE_RATE / CHUNK_SAMPLES))
        deadline = self._clock() + seconds + grace
        with self._lock:
            self._wanted, self._limit = [], limit
            try:
                while len(self._wanted) < limit and not stop.is_set():
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        break
                    self._lock.wait(min(remaining, 0.1))
                return list(self._wanted)
            finally:
                self._wanted = None


def median_rms(chunks) -> "int | None":
    values = [block_rms(chunk) for chunk in chunks if chunk]
    return round(statistics.median(values)) if values else None


def pactl_volume_io(runner=subprocess.run):
    """(get_volume(name) -> percent|None, set_volume(name, percent)) on real pactl."""

    def get_volume(name):
        try:
            result = runner(["pactl", "-f", "json", "list", "sources"], capture_output=True, text=True,
                            timeout=PACTL_TIMEOUT_SECONDS, check=False)
            return source_volume(result.stdout, name)[0] if result.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None

    def set_volume(name, percent):
        runner(["pactl", "set-source-volume", name, f"{percent}%"], capture_output=True, text=True,
               timeout=PACTL_TIMEOUT_SECONDS, check=False)

    return get_volume, set_volume


class MicTuner:
    def __init__(self, tap: ChunkTap, get_volume=None, set_volume=None, sleep=time.sleep):
        if get_volume is None or set_volume is None:
            get_volume, set_volume = pactl_volume_io()
        self._tap = tap
        self._get_volume = get_volume
        self._set_volume = set_volume
        self._sleep = sleep
        self.stop = threading.Event()   # set when the tray quits

    def tune(self, name: str) -> str:
        """Measure, lower while too loud, and say what came of it."""
        noise = median_rms(self._tap.collect(FIRST_MEASURE_SECONDS, self.stop))
        percent = self._get_volume(name)
        if noise is None:
            return "Couldn't hear the mic to tune it"
        steps = 0
        while noise > MIC_TUNE_MAX_RMS and steps < MAX_STEPS and percent is not None and percent > MIN_PERCENT \
                and not self.stop.is_set():
            percent = max(MIN_PERCENT, int(percent * STEP_FACTOR))
            self._set_volume(name, percent)
            steps += 1
            self._sleep(SETTLE_SECONDS)
            again = median_rms(self._tap.collect(REMEASURE_SECONDS, self.stop))
            if again is None:
                return f"Mic set to {percent}%, but it stopped delivering sound"
            noise = again
        too_loud = noise > MIC_TUNE_MAX_RMS
        if percent is not None and not too_loud and not self.stop.is_set():
            bumped = min(100, max(percent + 1, round(percent * BUMP_FACTOR)))
            if bumped > percent:
                self._set_volume(name, bumped)
                self._sleep(SETTLE_SECONDS)
                louder = median_rms(self._tap.collect(REMEASURE_SECONDS, self.stop))
                if louder is not None and louder <= BUMP_MAX_RMS:
                    percent, noise = bumped, louder
                else:
                    self._set_volume(name, percent)
        level = f"Mic set to {percent}%, " if percent is not None else "Mic "
        if too_loud:
            return f"{level}room noise still {noise} — it may interrupt her"
        return f"{level}room noise {noise}"
