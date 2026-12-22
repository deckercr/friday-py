import threading

import numpy as np

import mic_tune
from mic_tune import ChunkTap, MicTuner, median_rms


def block(rms: int) -> bytes:
    return (np.ones(1280, dtype=np.int16) * rms).tobytes()


class FakeTap:
    """Hands out chunks whose loudness follows the mic volume: noise = per_percent * volume."""

    def __init__(self, volume_ref, per_percent, floor=0):
        self.volume_ref = volume_ref
        self.per_percent = per_percent
        self.floor = floor
        self.seconds = []

    def collect(self, seconds, stop, grace=0):
        self.seconds.append(seconds)
        level = max(self.floor, int(self.volume_ref["v"] * self.per_percent))
        return [block(level)] * round(seconds * 16000 / 1280)


def make(volume, per_percent, floor=0):
    state = {"v": volume}
    sets, sleeps = [], []

    def set_volume(name, percent):
        sets.append((name, percent))
        state["v"] = percent

    tap = FakeTap(state, per_percent, floor)
    tuner = MicTuner(tap, get_volume=lambda name: state["v"], set_volume=set_volume, sleep=sleeps.append)
    return tuner, tap, sets, sleeps


def test_quiet_room_changes_nothing():
    tuner, tap, sets, _ = make(10, 1)  # noise 10
    assert tuner.tune("mic") == "Mic set to 10%, room noise 10"
    assert sets == [] and tap.seconds == [2.0]


def test_loud_room_steps_down_until_under_the_limit():
    tuner, tap, sets, sleeps = make(100, 98)  # 9800 at 100%
    text = tuner.tune("mic")
    percents = [p for _, p in sets]
    assert percents[0] == 70 and all(b < a for a, b in zip(percents, percents[1:]))
    assert percents[-1] <= 1 or int(percents[-1] * 98) <= 150 or len(percents) == 8
    assert tap.seconds == [2.0] + [1.0] * len(sets)
    assert sleeps == [0.3] * len(sets)
    assert text.startswith(f"Mic set to {percents[-1]}%")


def test_stops_when_quiet_enough_and_reports_noise():
    tuner, _, sets, _ = make(100, 2)  # 200 at 100%, 140 at 70%
    assert tuner.tune("mic") == "Mic set to 70%, room noise 140"
    assert sets == [("mic", 70)]


def test_never_below_one_percent_and_says_so_when_still_loud():
    tuner, _, sets, _ = make(5, 500, floor=400)  # 500 at 1%
    text = tuner.tune("mic")
    assert min(p for _, p in sets) >= 1
    assert sets[-1][1] == 1
    assert text == "Mic set to 1%, room noise still 500 — it may interrupt her"


def test_at_most_eight_steps():
    tuner, _, sets, _ = make(100, 0, floor=9000)  # never gets quieter
    tuner.tune("mic")
    assert len(sets) == 8


def test_no_chunks_means_no_tuning():
    class Dead:
        def collect(self, seconds, stop, grace=0):
            return []

    sets = []
    tuner = MicTuner(Dead(), get_volume=lambda n: 100, set_volume=lambda n, p: sets.append(p), sleep=lambda s: None)
    assert tuner.tune("mic") == "Couldn't hear the mic to tune it"
    assert sets == []


def test_stop_ends_the_loop():
    tuner, _, sets, _ = make(100, 0, floor=9000)
    tuner.stop.set()
    tuner.tune("mic")
    assert sets == []


def test_median_rms():
    assert median_rms([block(10), block(10), block(9000)]) == 10
    assert median_rms([]) is None


def test_tap_collects_only_while_waiting_and_stops_on_event():
    tap = ChunkTap()
    tap.feed(block(1))  # nobody waiting: dropped
    got = []
    t = threading.Thread(target=lambda: got.extend(tap.collect(0.2, threading.Event(), grace=2)))
    t.start()
    while tap._wanted is None:
        pass
    for _ in range(3):
        tap.feed(block(5))
    t.join(2)
    assert len(got) == 3 and tap._wanted is None
    stop = threading.Event()
    stop.set()
    assert tap.collect(2.0, stop) == []


def test_tap_gives_up_after_the_grace_period():
    now = {"t": 0.0}
    tap = ChunkTap(clock=lambda: now["t"])

    class Waiter:
        pass

    # Deadline already passed on the first look: returns what it has (nothing).
    now["t"] = 0.0
    result = []

    def run():
        result.append(tap.collect(1.0, threading.Event(), grace=0))

    t = threading.Thread(target=run)
    t.start()
    now["t"] = 100.0
    t.join(2)
    assert result == [[]]
