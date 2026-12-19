import numpy as np

from app.turn_stream import CHUNK_SAMPLES, TurnStream


def _chunks(amplitude, seconds):
    count = round(seconds / (CHUNK_SAMPLES / 16000))
    return np.full(count * CHUNK_SAMPLES, amplitude, dtype=np.int16).tobytes()


def test_ends_after_two_seconds_of_silence():
    s = TurnStream(1, follow_up=False)
    assert s.feed(_chunks(1000, 1.0)) is None
    assert s.feed(_chunks(0, 1.92)) is None
    assert s.feed(_chunks(0, 0.08)) == "silence"
    assert s.has_enough_speech()


def test_cap_at_45_seconds():
    s = TurnStream(1, follow_up=False)
    assert s.feed(_chunks(1000, 44.96)) is None
    assert s.feed(_chunks(1000, 0.08)) == "cap"


def test_wake_word_alone_in_pre_roll_is_not_enough_speech():
    pre = _chunks(5000, 0.5)
    s = TurnStream(1, follow_up=False, pre_roll_bytes=len(pre))
    s.feed(pre)
    assert s.feed(_chunks(0, 2.0)) == "silence"
    assert not s.has_enough_speech()


def test_follow_up_onset_counts_as_speech():
    pre = _chunks(1000, 0.32)
    s = TurnStream(1, follow_up=True, pre_roll_bytes=len(pre), pre_roll_voiced_seconds=0.32)
    s.feed(pre)
    s.feed(_chunks(1000, 0.24))
    assert s.has_enough_speech()


def test_a_burst_ends_by_audio_time():
    s = TurnStream(1, follow_up=True)
    assert s.feed(_chunks(1000, 1.0) + _chunks(0, 2.4)) == "silence"
    assert s.feed(_chunks(1000, 1.0)) is None  # after the end, ignored
    assert len(s.audio()) == len(_chunks(1000, 1.0) + _chunks(0, 2.4))


def test_frames_split_mid_chunk_carry_over():
    data = _chunks(1000, 0.4) + _chunks(0, 2.0)
    s = TurnStream(1, follow_up=False)
    reasons = [s.feed(data[i:i + 1001]) for i in range(0, len(data), 1001)]
    assert reasons.count("silence") == 1 and reasons[-1] == "silence"
    assert abs(s.voiced_seconds - 0.4) < 1e-6


def test_partials_need_half_a_second_of_new_speech():
    s = TurnStream(1, follow_up=False)
    s.feed(_chunks(1000, 0.4))
    assert not s.wants_partial()
    s.feed(_chunks(1000, 0.08))
    assert s.wants_partial()
    s.mark_partial()
    s.feed(_chunks(0, 0.8))
    assert not s.wants_partial()  # new audio, no speech
    s.feed(_chunks(1000, 0.08))
    assert s.wants_partial()
