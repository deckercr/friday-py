from dataclasses import replace

import numpy as np
import pytest

from app.shortvoice import ADD_UP_SECONDS, SHORT_JOIN, SHORT_MATCH, SHORT_OTHER, ShortVoices
from app.voiceid import VoiceMatch

CHUNK = 1280  # 0.08 s


def pcm(level: int, seconds: float) -> bytes:
    return np.full(CHUNK * round(seconds / 0.08), level, dtype="<i2").tobytes()


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class Voice:
    """Scores audio by its loudness: {level: (person, score)}. More than 1.5 s of
    it (phrases added up) scores `together`."""

    def __init__(self, levels, together=(1, 0.62), strong=0.50):
        self.levels, self.together, self.strong, self.asked = levels, together, strong, []

    def compare(self, audio, seconds, mic):
        self.asked.append(round(seconds, 2))
        person, score = self.together if seconds >= 1.5 else self.levels[int(np.frombuffer(audio, dtype="<i2").max())]
        if person is None:
            return VoiceMatch("unavailable", seconds, mic)
        return VoiceMatch("scored", seconds, mic, best_person_id=person, best_name=f"P{person}", best_score=score,
                          scores={person: score}, strong_level=self.strong, between_level=0.35)


HIS, UNCLEAR, HERS, NOBODY, DOWN = 1000, 1100, 1200, 1300, 1400
LEVELS = {HIS: (1, 0.70), UNCLEAR: (1, 0.40), HERS: (2, 0.55), NOBODY: (1, 0.10), DOWN: (None, None)}


def ears(**kw):
    clock, voice = Clock(), Voice(LEVELS, **kw)
    short = ShortVoices(voice, clock)
    turns = iter(range(100, 200))

    def check(level, seconds=0.8, mic="a", turn=None, expected=1):
        return short.check(pcm(level, seconds), mic, 300, next(turns) if turn is None else turn, expected)

    return clock, voice, short, check


def test_a_phrase_like_the_last_speaker_matches():
    *_, check = ears()
    heard = check(HIS)
    assert (heard.verdict, heard.person_id, heard.name, heard.score, heard.added_up) == ("match", 1, "P1", 0.70, False)
    assert heard.seconds == pytest.approx(0.8)


def test_the_limit_is_never_below_their_own_strong_level():
    *_, check = ears(strong=0.75)
    assert check(HIS).verdict == "unclear"


def test_another_known_voice_is_other():
    *_, check = ears()
    assert check(HERS).verdict == "other"


def test_a_voice_like_nobody_is_other():
    *_, check = ears()
    assert check(NOBODY).verdict == check(NOBODY, expected=None).verdict == "other"


def test_nobody_yet_and_a_good_match_is_probably():
    *_, check = ears()
    assert check(HIS, expected=None).verdict == "probably"
    *_, check = ears()
    assert check(UNCLEAR, expected=None).verdict == "unclear"


def test_unclear_phrases_add_up_to_a_match():
    _, voice, _, check = ears()
    assert check(UNCLEAR).verdict == "unclear"
    heard = check(UNCLEAR)
    assert (heard.verdict, heard.person_id, heard.score, heard.added_up) == ("match", 1, 0.62, True)
    assert voice.asked == [0.8, 0.8, 1.6]


def test_an_opening_is_confirmed_by_added_up_phrases():
    *_, check = ears()
    assert check(HIS, expected=None).verdict == "probably"
    heard = check(HIS, expected=None)
    assert (heard.verdict, heard.added_up) == ("match", True)


def test_added_up_phrases_need_the_normal_strong_level():
    *_, check = ears(together=(1, 0.45))
    check(UNCLEAR)
    assert check(UNCLEAR).verdict == "unclear"


def test_a_turn_judged_twice_counts_once():
    _, voice, _, check = ears()
    for _ in range(3):
        check(UNCLEAR, turn=5)
    assert max(voice.asked) == 0.8


def test_another_voice_starts_the_collection_again():
    for other in (HERS, NOBODY):
        _, voice, _, check = ears()
        check(UNCLEAR), check(other), check(UNCLEAR)
        assert max(voice.asked) == 0.8


def test_other_microphones_and_old_phrases_dont_add_up():
    clock, voice, _, check = ears()
    check(UNCLEAR), check(UNCLEAR, mic="b")
    clock.t = ADD_UP_SECONDS + 1
    check(UNCLEAR, mic="b")
    assert max(voice.asked) == 0.8


def test_a_cleared_collection_is_empty():
    _, voice, short, check = ears()
    check(UNCLEAR)
    short.clear()
    check(UNCLEAR)
    assert max(voice.asked) == 0.8


def test_no_more_than_the_newest_six_seconds_are_compared():
    _, voice, _, check = ears(together=(1, 0.40))
    for _ in range(12):
        check(UNCLEAR)
    assert max(voice.asked) <= 6.0


def test_too_little_sound_is_not_compared():
    _, voice, _, check = ears()
    assert check(HIS, seconds=0.32) is None and voice.asked == []


def test_a_quick_go_ahead_is_compared_when_the_service_gets_its_half_second():
    # Measured: half of real short phrases hold only 0.4 to 0.5 s of voice.
    _, _, short, check = ears()
    assert check(HIS, seconds=0.4) is None  # no quiet around it: the service would refuse it
    quiet = pcm(0, 0.16)
    assert short.check(quiet + pcm(HIS, 0.4) + quiet, "a", 300, 1, 1).verdict == "match"


def test_the_limits_are_the_measured_ones():
    # 2026-12-30, 20 phrases each from two people and 117 computer voices, against
    # the first: others at most 0.35, their own 0.24 to 0.77.
    assert (SHORT_MATCH, SHORT_OTHER, SHORT_JOIN) == (0.50, 0.19, 0.35)


def test_a_service_that_is_down_says_nothing():
    *_, check = ears()
    assert check(DOWN) is None


def test_a_comparison_that_breaks_says_nothing():
    _, voice, _, check = ears()
    voice.compare = None
    assert check(HIS) is None


class Room:
    """Real mixing: each level is a voice's direction, prints for 1 and 2."""

    def __init__(self, **voices):
        self.voices = {int(k[1:]): np.array(v) for k, v in voices.items()}

    def compare(self, audio, seconds, mic):
        x = np.frombuffer(audio, dtype="<i2")
        v = sum((x == level).sum() * voice for level, voice in self.voices.items())
        v = v / np.linalg.norm(v)
        person, score = max(((1, float(v[0])), (2, float(v[1]))), key=lambda s: s[1])
        return VoiceMatch("scored", seconds, mic, best_person_id=person, best_name=f"P{person}", best_score=score,
                          scores={1: float(v[0]), 2: float(v[1])}, strong_level=0.50, between_level=0.35)


def _voice(one, two, noise):
    v = [one, two, 0.0, 0.0, 0.0]
    v[noise] = (1 - one * one - two * two) ** 0.5
    return v


@pytest.mark.parametrize("first,second,expected", [
    (_voice(0.65, 0.05, 2), _voice(0.05, 0.65, 3), None),   # he opens, then she speaks
    (_voice(0.49, 0.05, 2), _voice(0.25, 0.30, 3), 1),      # his unclear phrase, then hers, unclear too
    (_voice(0.49, 0.05, 2), _voice(0.30, 0.05, 3), 1),      # then somebody's a little like him
])
def test_two_peoples_phrases_are_never_one_voice(first, second, expected):
    short = ShortVoices(Room(l1000=first, l1100=second), Clock())
    short.check(pcm(1000, 1.36), "a", 300, 1, expected)
    heard = short.check(pcm(1100, 0.56), "a", 300, 2, expected)
    assert heard.verdict != "match" and not heard.added_up


def test_his_own_phrases_still_add_up_after_hers():
    short = ShortVoices(Room(l1000=_voice(0.45, 0.05, 2), l1100=_voice(0.05, 0.30, 3), l1200=_voice(0.45, 0.05, 4)), Clock())
    short.check(pcm(1000, 0.8), "a", 300, 1, 1)
    short.check(pcm(1100, 0.56), "a", 300, 2, 1)
    heard = short.check(pcm(1200, 0.8), "a", 300, 3, 1)
    assert (heard.verdict, heard.person_id, heard.added_up) == ("match", 1, True)


def test_a_turn_that_ends_unlike_him_takes_its_draft_out():
    voice = Room(l1000=_voice(0.45, 0.05, 2), l1100=_voice(0.30, 0.05, 3), l1200=_voice(0.45, 0.05, 4))
    short = ShortVoices(voice, Clock())
    short.check(pcm(1000, 0.8), "a", 300, 1, 1)   # the draft
    short.check(pcm(1100, 1.2), "a", 300, 1, 1)   # the whole turn
    assert short.check(pcm(1200, 0.8), "a", 300, 2, 1).verdict == "unclear"


def test_added_up_phrases_of_somebody_else_are_other():
    # Person 2's own in-between level is higher, so each phrase alone is only unclear.
    clock, voice = Clock(), Voice({HERS: (2, 0.40)}, together=(2, 0.75))
    scored = voice.compare
    voice.compare = lambda *a: replace(scored(*a), between_level=0.45)
    short = ShortVoices(voice, clock)
    assert short.check(pcm(HERS, 0.8), "a", 300, 1, 1).verdict == "unclear"
    heard = short.check(pcm(HERS, 0.8), "a", 300, 2, 1)
    assert (heard.verdict, heard.person_id, heard.added_up) == ("other", 2, True)
    assert short.check(pcm(HERS, 0.8), "a", 300, 3, 1).verdict == "unclear"  # and it starts again


def _during(voice, nth, act):
    """Runs `act` while the nth comparison is still being made."""
    scored, count = voice.compare, [0]

    def compare(*args):
        count[0] += 1
        if count[0] == nth:
            act()
        return scored(*args)

    voice.compare = compare


@pytest.mark.parametrize("ended_by", ["scored", "other"])
def test_a_thrown_away_drafts_late_result_adds_nothing(ended_by):
    _, voice, short, check = ears()
    whole = short.clear if ended_by == "scored" else lambda: check(HERS, turn=1)
    _during(voice, 1, whole)
    check(UNCLEAR, turn=1)  # the draft: slow, and done only after the whole turn was judged
    assert check(UNCLEAR, turn=2).verdict == "unclear"


def test_a_late_draft_never_replaces_the_whole_turn():
    _, voice, short, check = ears(together=(1, 0.40))
    _during(voice, 1, lambda: check(UNCLEAR, seconds=1.2, turn=1))
    check(UNCLEAR, seconds=0.56, turn=1)
    check(UNCLEAR, turn=2)
    assert max(voice.asked) == pytest.approx(2.0, abs=0.05)


@pytest.mark.parametrize("nth", [1, 2])  # comparing the phrase, or all of them together
def test_no_match_when_the_collection_was_ended_while_adding_up(nth):
    _, voice, short, check = ears()
    check(UNCLEAR)
    _during(voice, nth, short.clear)
    assert check(UNCLEAR).verdict == "unclear"
