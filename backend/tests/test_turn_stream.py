import numpy as np
import pytest

from app.turn_stream import (
    CHUNK_SAMPLES,
    TURN_SILENCE_SECONDS,
    UNFINISHED_SILENCE_SECONDS,
    TurnStream,
    sounds_finished,
)


def _chunks(amplitude, seconds):
    count = round(seconds / (CHUNK_SAMPLES / 16000))
    return np.full(count * CHUNK_SAMPLES, amplitude, dtype=np.int16).tobytes()


def _voiced(n):
    return np.full(n * CHUNK_SAMPLES, 1000, dtype=np.int16).tobytes()


def _silent(n):
    return np.zeros(n * CHUNK_SAMPLES, dtype=np.int16).tobytes()


def test_ends_after_one_and_a_half_seconds_of_silence_when_words_sound_finished():
    s = TurnStream(1, follow_up=False)
    assert s.feed(_chunks(1000, 1.0)) == []
    s.silence_limit = TURN_SILENCE_SECONDS
    assert "silence" not in s.feed(_silent(18))
    assert s.feed(_silent(1))[-1] == "silence"
    assert s.has_enough_speech()


def test_cap_at_45_seconds():
    s = TurnStream(1, follow_up=False)
    assert s.feed(_chunks(1000, 44.96)) == []
    assert s.feed(_chunks(1000, 0.08)) == ["cap"]


def test_wake_word_alone_in_pre_roll_is_not_enough_speech():
    pre = _chunks(5000, 0.5)
    s = TurnStream(1, follow_up=False, pre_roll_bytes=len(pre))
    s.feed(pre)
    assert s.feed(_chunks(0, 3.0))[-1] == "silence"
    assert not s.has_enough_speech()


def test_follow_up_onset_counts_as_speech():
    pre = _chunks(1000, 0.32)
    s = TurnStream(1, follow_up=True, pre_roll_bytes=len(pre), pre_roll_voiced_seconds=0.32)
    s.feed(pre)
    s.feed(_chunks(1000, 0.24))
    assert s.has_enough_speech()


def test_a_burst_ends_by_audio_time():
    s = TurnStream(1, follow_up=True)
    assert s.feed(_chunks(1000, 1.0) + _chunks(0, 3.4))[-1] == "silence"
    assert s.feed(_chunks(1000, 1.0)) == []  # after the end, ignored
    assert len(s.audio()) == len(_chunks(1000, 1.0) + _chunks(0, 3.4))


def test_frames_split_mid_chunk_carry_over():
    data = _chunks(1000, 0.4) + _chunks(0, 3.0)
    s = TurnStream(1, follow_up=False)
    events = [e for i in range(0, len(data), 1001) for e in s.feed(data[i:i + 1001])]
    assert events.count("silence") == 1 and events[-1] == "silence"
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


def test_pause_then_resumed_events():
    s = TurnStream(1, follow_up=False)
    assert s.feed(_voiced(5)) == []
    assert s.feed(_silent(2)) == []
    assert s.feed(_silent(1)) == ["pause"]
    assert s.feed(_voiced(2)) == []
    assert s.feed(_voiced(1)) == ["resumed"]


def test_pause_fires_once_and_rearms_after_resumed():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(5))
    assert s.feed(_silent(5)) == ["pause"]
    assert s.feed(_voiced(3)) == ["resumed"]
    assert s.feed(_silent(3)) == ["pause"]


def test_pre_roll_chunks_never_count_toward_pause_or_resume():
    pre = _silent(4)
    s = TurnStream(1, follow_up=False, pre_roll_bytes=len(pre))
    assert s.feed(pre) == []
    assert s.feed(_silent(5)) == []  # no voiced chunk yet: no pause
    s2 = TurnStream(1, follow_up=False, pre_roll_bytes=len(_voiced(4)))
    assert s2.feed(_voiced(4)) == []
    assert s2.feed(_silent(3)) == []  # pre-roll voice does not arm a pause


def test_fallback_is_1_5_seconds_for_finished_words():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(10))
    s.silence_limit = TURN_SILENCE_SECONDS
    events = s.feed(_silent(19))  # 1.52 s
    assert events[-1] == "silence" and s.ended


def test_limits_are_one_and_a_half_and_three_seconds():
    assert TURN_SILENCE_SECONDS == 1.5
    assert UNFINISHED_SILENCE_SECONDS == 3.0


def test_without_a_transcript_the_fallback_is_3_seconds():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(10))
    assert s.silence_limit == UNFINISHED_SILENCE_SECONDS
    assert "silence" not in s.feed(_silent(37))  # 2.96 s
    assert s.feed(_silent(1))[-1] == "silence"  # 3.04 s


def test_unfinished_words_wait_3_seconds():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(10))
    s.silence_limit = UNFINISHED_SILENCE_SECONDS
    assert "silence" not in s.feed(_silent(25))  # 2.0 s: the old limit
    assert "silence" not in s.feed(_silent(12))  # 2.96 s
    assert s.feed(_silent(1))[-1] == "silence"


def test_limit_lowered_mid_pause_ends_at_the_next_chunk():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(10))
    assert "silence" not in s.feed(_silent(21))  # 1.68 s
    s.silence_limit = TURN_SILENCE_SECONDS
    assert s.feed(_silent(1)) == ["silence"]


def test_voiced_audio_resets_the_limit():
    # The transcript that set the shorter limit no longer covers the words.
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(10))
    s.silence_limit = TURN_SILENCE_SECONDS
    s.feed(_voiced(1))
    assert s.silence_limit == UNFINISHED_SILENCE_SECONDS
    assert "silence" not in s.feed(_silent(24))


def test_silence_seconds_tracks_current_pause():
    s = TurnStream(1, follow_up=False)
    s.feed(_voiced(3))
    s.feed(_silent(7))
    assert s.silence_seconds == pytest.approx(0.56)


def test_sounds_finished_accepts_full_stops_and_questions():
    assert sounds_finished("What's the capital of Australia?")
    assert sounds_finished("Tell me a joke.")
    assert sounds_finished("Stop!")


def test_sounds_finished_rejects_ellipsis_and_fillers():
    for text in ["I had a...", "I was thinking and", "So um.", "Tell me about the.",
                 "Did you hear me", "", "   "]:
        assert not sounds_finished(text), text


@pytest.mark.parametrize("text", [
    "Yes.", "yes", "Yeah", "Yep!", "No.", "Nope", "Confirm", "confirmed.", "Do it.",
    "Go ahead", "Okay", "OK.", "O.K.", "Sure.", "Undo that", "Undo.", "Put it back.",
    "Go on", "Why?",
])
def test_a_lone_answer_word_sounds_finished(text):
    from app.turn_stream import is_answer
    assert is_answer(text)
    assert sounds_finished(text)


@pytest.mark.parametrize("text", ["Thank you", "Yes and", "Confirm the", "Why don't we"])
def test_other_unpunctuated_words_do_not_count_as_answers(text):
    from app.turn_stream import is_answer
    assert not is_answer(text)
    assert not sounds_finished(text)
