from app.server import history_speaker
from app.identity import (
    BETWEEN, GUEST, STRONG, UNKNOWN, IdentityCarry, PeopleCache, TurnIdentity,
    decide_identity, identity_line, sees_household, writable_layers,
)
from app.memory.store import PersonInfo
from app.memory.visibility import Visibility, visible_layers
from app.voiceid import ShortVoice, VoiceMatch


class FakeStore:
    def __init__(self, people):
        self.people = people
        self.calls = 0

    def person_info(self, person_id):
        self.calls += 1
        if self.people == "boom":
            raise RuntimeError("db down")
        return self.people.get(person_id)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


PEOPLE = {
    1: PersonInfo(1, "Rick", "self", True, True),
    2: PersonInfo(2, "Allie", "partner", True, True),
    3: PersonInfo(3, "Sam", "guest", False, True),
    9: PersonInfo(9, None, "unknown", False, True),
}


def setup():
    clock = Clock()
    return clock, IdentityCarry(clock=clock), PeopleCache(FakeStore(PEOPLE))


def scored(person=1, score=0.74, name="Rick"):
    return VoiceMatch("scored", 3.0, "mic", best_person_id=person, best_name=name,
                      best_score=score, strong_level=0.50, between_level=0.35)


def short():
    return VoiceMatch("too_short", 0.5, "mic")


def decide(match, carry, people, typed=False, finished=True):
    return decide_identity(match, typed=typed, finished=finished, carry=carry, people=people)


def test_strong_family_match_is_strong():
    _, carry, people = setup()
    ident = decide(scored(), carry, people)
    assert (ident.tier, ident.speaker_id, ident.name, ident.family, ident.source) == (
        STRONG, 1, "Rick", True, "scored")


def test_strong_guest_match_is_guest():
    _, carry, people = setup()
    ident = decide(scored(3, 0.8, "Sam"), carry, people)
    assert ident.tier == GUEST and ident.family is False and ident.speaker_id == 3


def test_between_score_is_between_with_name():
    _, carry, people = setup()
    ident = decide(scored(score=0.40), carry, people)
    assert ident.tier == BETWEEN and ident.name == "Rick" and ident.speaker_id == 1


def test_low_score_is_unknown_voice():
    _, carry, people = setup()
    ident = decide(scored(score=0.20), carry, people)
    assert ident.tier == UNKNOWN and ident.source == "unknown_voice" and ident.speaker_id is None


def test_unknown_person_best_is_unknown_voice():
    _, carry, people = setup()
    assert decide(scored(9, 0.9, None), carry, people).source == "unknown_voice"
    assert decide(scored(None, 0.9, None), carry, people).tier == UNKNOWN
    assert decide(scored(77, 0.9, "x"), carry, people).tier == UNKNOWN


def test_short_turn_takes_last_scored_within_two_minutes_at_between():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    clock.t = 100
    ident = decide(short(), carry, people)
    assert ident.tier == BETWEEN and ident.speaker_id == 1 and ident.name == "Rick"
    assert ident.source == "short"
    clock.t = 130
    assert decide(short(), carry, people).tier == UNKNOWN


def test_carry_identity_not_renoted_as_scored():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    clock.t = 100
    carry.note(decide(short(), carry, people))
    clock.t = 210
    assert decide(short(), carry, people).tier == UNKNOWN


def test_unavailable_is_in_between_for_last_strong_speaker():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    clock.t = 590
    ident = decide(VoiceMatch("unavailable", 3.0, "mic"), carry, people)
    assert ident.tier == BETWEEN and ident.speaker_id == 1 and ident.source == "unavailable"
    clock.t = 601
    assert decide(VoiceMatch("unavailable", 3.0, "mic"), carry, people).tier == UNKNOWN


def test_no_voice_id_at_all_acts_unavailable():
    _, carry, people = setup()
    assert decide(None, carry, people).source == "unavailable"


def test_unfinished_voice_id_is_in_between_for_carried_speaker():
    clock, carry, people = setup()
    assert decide(None, carry, people, finished=False).tier == UNKNOWN
    carry.note(decide(scored(), carry, people))
    clock.t = 30
    ident = decide(None, carry, people, finished=False)
    assert ident.tier == BETWEEN and ident.speaker_id == 1 and ident.source == "unfinished"


def test_no_prints_is_admin_strong():
    _, carry, people = setup()
    ident = decide(VoiceMatch("no_prints", 3.0, "mic"), carry, people)
    assert ident.tier == STRONG and ident.speaker_id == 1 and ident.name == "Rick"
    assert ident.family is True and ident.source == "no_prints"


def test_typed_within_ten_minutes_of_strong_is_strong():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    clock.t = 599
    ident = decide(None, carry, people, typed=True)
    assert ident.tier == STRONG and ident.speaker_id == 1 and ident.source == "typed"


def test_typed_after_ten_minutes_is_in_between():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    clock.t = 601
    ident = decide(None, carry, people, typed=True)
    assert ident.tier == BETWEEN and ident.speaker_id == 1 and ident.source == "typed"


def test_typed_with_nobody_is_unknown():
    _, carry, people = setup()
    assert decide(None, carry, people, typed=True).tier == UNKNOWN


def test_people_cache_ttl_invalidate_and_errors():
    clock = Clock()
    store = FakeStore(PEOPLE)
    cache = PeopleCache(store, ttl=60.0, clock=clock)
    cache.get(1)
    cache.get(1)
    assert store.calls == 1
    clock.t = 61
    cache.get(1)
    assert store.calls == 2
    cache.invalidate()
    cache.get(1)
    assert store.calls == 3
    assert PeopleCache(FakeStore("boom")).get(1) is None


def test_visible_layers_by_tier():
    assert visible_layers(2, "strong", family=True) == Visibility((2,), True, True)
    assert visible_layers(2, "guest", family=False) == Visibility((2,), False, True)
    assert visible_layers(2, "between") == Visibility((), False, True)
    assert visible_layers(2, "unknown") == Visibility((), False, True)
    assert visible_layers(None) == Visibility((), False, True)
    assert visible_layers(2) == Visibility((2,), True, True)
    assert visible_layers(2, "strong", family=False) == Visibility((2,), False, True)


def test_writable_layers():
    t = TurnIdentity
    assert writable_layers(t(1, STRONG, "Rick", True, "scored")) == {"person", "household", "friday"}
    assert writable_layers(t(2, STRONG, "Allie", True, "scored")) == {"person", "household"}
    assert writable_layers(t(3, GUEST, "Sam", False, "scored")) == {"person"}
    assert writable_layers(t(1, BETWEEN, "Rick", True, "short")) == frozenset()
    assert writable_layers(t(None, UNKNOWN, None, False, "unknown_voice")) == frozenset()


def test_identity_lines_exact():
    t = TurnIdentity
    assert identity_line(t(1, STRONG, "Rick", True, "scored")) == (
        "Speaker this turn: Rick (strong match): may use and change Rick's private memories.")
    assert identity_line(t(3, GUEST, "Sam", False, "scored")) == (
        "Speaker this turn: Sam (guest): only this guest's own memories.")
    assert identity_line(t(3, GUEST, None, False, "scored")) == (
        "Speaker this turn: a guest (guest): only this guest's own memories.")
    assert identity_line(t(1, BETWEEN, "Rick", True, "short")) == (
        "Speaker this turn: probably Rick (not confirmed): no private memories this turn, "
        "and memories can't be changed.")
    assert identity_line(t(None, UNKNOWN, None, False, "unknown_voice")) == (
        "Speaker this turn: unknown: no private memories this turn, and memories can't be changed.")


def test_identity_line_never_prints_none():
    t = TurnIdentity
    assert identity_line(t(2, STRONG, None, True, "no_prints")) == (
        "Speaker this turn: someone (strong match): may use and change someone's private memories.")
    assert identity_line(t(2, BETWEEN, None, True, "short")) == (
        "Speaker this turn: probably someone (not confirmed): no private memories this turn, "
        "and memories can't be changed.")


def test_typed_turn_after_no_prints_is_admin_strong():
    clock, carry, people = setup()
    carry.note(decide(VoiceMatch("no_prints", 3.0, "mic"), carry, people))
    clock.t = 120
    ident = decide(None, carry, people, typed=True)
    assert (ident.speaker_id, ident.tier, ident.source) == (1, STRONG, "typed")


def test_people_cache_does_not_keep_a_missing_person():
    store = FakeStore({})
    cache = PeopleCache(store)
    assert cache.get(4) is None
    store.people = {4: PersonInfo(4, "Allie", "partner", True, True)}
    assert cache.get(4).name == "Allie"
    assert store.calls == 2


def test_primary_user_without_a_name_is_you_not_someone():
    t = TurnIdentity
    assert identity_line(t(1, STRONG, None, True, "scored")) == (
        "Speaker this turn: you, the primary user (strong match): may use and change "
        "your private memories.")
    assert identity_line(t(1, BETWEEN, None, True, "short")) == (
        "Speaker this turn: probably you, the primary user (not confirmed): no private "
        "memories this turn, and memories can't be changed.")
    assert identity_line(t(2, STRONG, None, True, "scored")).startswith("Speaker this turn: someone")


def test_a_short_turn_after_a_sure_family_voice_sees_household_facts_but_no_private_ones():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    ident = decide(short(), carry, people)
    assert ident.household_carry
    assert visible_layers(ident.speaker_id, ident.tier, ident.family, ident.household_carry) == Visibility((), True, True)
    clock.t = 130
    assert not decide(short(), carry, people).household_carry


def test_no_household_facts_after_a_doubtful_or_strange_voice():
    _, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    carry.note(decide(scored(None, 0.1, None), carry, people))  # nobody known spoke since
    assert not decide(short(), carry, people).household_carry
    carry.note(decide(scored(), carry, people))
    assert decide(short(), carry, people).household_carry
    carry.note(decide(scored(1, 0.4), carry, people))
    assert decide(short(), carry, people).tier == BETWEEN and not decide(short(), carry, people).household_carry


def test_no_household_facts_after_a_voice_that_was_never_told():
    for missing in (dict(match=None, finished=False), dict(match=VoiceMatch("unavailable", 3.0, "mic-a"), finished=True)):
        _, carry, people = setup()
        carry.note(decide(scored(), carry, people))
        carry.note(decide_identity(missing["match"], typed=False, finished=missing["finished"], carry=carry, people=people))
        ident = decide(short(), carry, people)
        assert ident.tier == BETWEEN and not ident.household_carry


def test_a_voice_that_never_got_a_turn_of_its_own_still_ends_the_household_carry():
    _, carry, people = setup()
    for stranger in (None, scored(None, 0.1, None), scored(1, 0.1), scored(2, 0.9), VoiceMatch("unavailable", 0.0, "mic")):
        carry.note(decide(scored(), carry, people))
        carry.heard(scored())  # the same voice again changes nothing
        carry.heard(short())
        assert decide(short(), carry, people).household_carry
        carry.heard(stranger)
        assert not decide(short(), carry, people).household_carry


def heard(verdict, person=1, name="Rick"):
    return VoiceMatch("too_short", 0.8, "mic", short=ShortVoice(verdict, person, name, 0.7, 0.8, False))


def after_rick():
    clock, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    return clock, carry, people


def test_a_matched_short_phrase_reads_but_never_writes():
    _, carry, people = after_rick()
    ident = decide(heard("match"), carry, people)
    assert (ident.tier, ident.speaker_id, ident.source, ident.own_voice, ident.sure_carry) == (BETWEEN, 1, "short", True, True)
    assert writable_layers(ident) == frozenset() and sees_household(ident)
    assert visible_layers(1, ident.tier, True, own_voice=True) == Visibility((1,), True, True)


def test_a_matched_guest_reads_only_their_own():
    _, carry, people = setup()
    ident = decide(heard("match", 3, "Sam"), carry, people)
    assert ident.own_voice and not sees_household(ident) and not ident.household_carry
    assert visible_layers(3, BETWEEN, False, own_voice=True) == Visibility((3,), False, True)


def test_nobodys_own_voice_opens_nothing():
    assert visible_layers(None, UNKNOWN, False, own_voice=True) == Visibility((), False, True)


def test_a_matched_short_phrase_starts_the_two_minutes_again():
    clock, carry, people = after_rick()
    clock.t = 100
    carry.settle(decide(heard("match"), carry, people))
    clock.t = 200
    ident = decide(short(), carry, people)
    assert (ident.speaker_id, ident.own_voice, ident.household_carry) == (1, False, True)


def test_an_unclear_short_phrase_doesnt():
    clock, carry, people = after_rick()
    clock.t = 100
    ident = decide(heard("unclear"), carry, people)
    assert (ident.speaker_id, ident.own_voice) == (1, False)
    carry.settle(ident)
    clock.t = 200
    assert decide(short(), carry, people).tier == UNKNOWN


def test_someone_elses_short_phrase_ends_them():
    _, carry, people = after_rick()
    ident = decide(heard("other", 2, "Allie"), carry, people)
    assert (ident.tier, ident.speaker_id, ident.other_voice, ident.own_voice, ident.household_carry) == (UNKNOWN, None, True, False, False)
    assert decide(short(), carry, people).speaker_id == 1  # deciding alone, as a draft does, ends nothing
    carry.settle(ident)
    assert decide(short(), carry, people).tier == UNKNOWN


def test_a_strange_short_phrase_ends_the_household_carry_even_unanswered():
    _, carry, people = after_rick()
    carry.heard(heard("other"))
    assert not decide(short(), carry, people).household_carry
    carry.settle(decide(heard("match"), carry, people))
    assert decide(short(), carry, people).household_carry


def test_an_opening_match_is_only_probably_them():
    _, carry, people = setup()
    ident = decide(heard("probably"), carry, people)
    assert (ident.tier, ident.speaker_id, ident.name, ident.own_voice, ident.sure_carry, ident.household_carry) == (
        BETWEEN, 1, "Rick", False, False, False)


def added_up(person=1, name="Rick"):
    return VoiceMatch("too_short", 0.8, "mic", short=ShortVoice("match", person, name, 0.6, 1.6, True))


def test_added_up_phrases_keep_the_speaker_but_open_nothing_private():
    # Someone a little like him may be in the sum.
    clock, carry, people = after_rick()
    clock.t = 100
    ident = decide(added_up(), carry, people)
    assert (ident.speaker_id, ident.tier, ident.own_voice, ident.household_carry) == (1, BETWEEN, False, True)
    assert visible_layers(1, ident.tier, True, ident.household_carry, ident.own_voice).person_ids == ()
    carry.settle(ident)
    clock.t = 200
    assert decide(short(), carry, people).speaker_id == 1  # the two minutes began again


def test_added_up_phrases_open_a_conversation_as_probably_them():
    _, carry, people = setup()
    ident = decide(added_up(), carry, people)
    assert (ident.speaker_id, ident.own_voice, ident.sure_carry, ident.household_carry) == (1, False, False, False)
    carry.settle(ident)
    later = decide(short(), carry, people)
    assert (later.speaker_id, later.sure_carry, later.household_carry) == (1, False, False)


def test_added_up_phrases_dont_undo_a_stranger():
    clock, carry, people = after_rick()
    carry.heard(heard("other", 2, "Allie"))
    ident = decide(added_up(), carry, people)
    carry.settle(ident)
    assert not ident.household_carry and not decide(short(), carry, people).household_carry


def test_a_match_for_someone_removed_is_nobody():
    for verdict in ("match", "probably"):
        for person in (77, 9):  # gone, or never introduced
            _, carry, people = after_rick()
            assert decide(heard(verdict, person, None), carry, people).tier == UNKNOWN


def test_typed_on_the_laptop_before_any_voice_is_probably_the_admin():
    _, carry, people = setup()
    ident = decide_identity(None, typed=True, finished=True, carry=carry, people=people, laptop=True)
    assert (ident.tier, ident.speaker_id, ident.name, ident.source, ident.own_voice, ident.sure_carry) == (
        BETWEEN, 1, "Rick", "typed", False, False)


def test_typed_on_the_laptop_after_a_stranger_is_unknown():
    _, carry, people = setup()
    carry.stranger = True
    assert decide_identity(None, typed=True, finished=True, carry=carry, people=people, laptop=True).tier == UNKNOWN


def test_typed_on_the_laptop_after_someone_else_is_them():
    _, carry, people = setup()
    carry.note(decide(scored(2, 0.4, "Allie"), carry, people))
    assert decide_identity(None, typed=True, finished=True, carry=carry, people=people, laptop=True).speaker_id == 2


def test_the_line_for_a_short_phrase_in_their_voice():
    t = TurnIdentity
    assert identity_line(t(1, BETWEEN, "Rick", True, "short", own_voice=True)) == (
        "Speaker this turn: Rick (a short phrase in their voice): may use Rick's private memories; "
        "memories can't be changed this turn.")
    assert identity_line(t(1, BETWEEN, None, True, "short", own_voice=True)) == (
        "Speaker this turn: you, the primary user (a short phrase in your voice): may use your private memories; "
        "memories can't be changed this turn.")


def test_an_unclear_short_phrase_after_a_strange_voice_opens_no_private_exchanges():
    _, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    assert decide(short(), carry, people).sure_carry
    carry.note(decide(scored(None, 0.1, None), carry, people))  # somebody else spoke
    ident = decide(short(), carry, people)
    assert not ident.sure_carry and history_speaker(ident) is None


def test_a_new_name_shows_at_once_in_short_and_typed_turns():
    _, carry, people = setup()
    carry.note(decide(scored(), carry, people))
    people._store = FakeStore({**PEOPLE, 1: PersonInfo(1, "Zoe", "self", True, True)})
    people.invalidate()
    assert decide(short(), carry, people).name == "Zoe"
    assert decide(None, carry, people, typed=True).name == "Zoe"
    assert decide(None, carry, people, finished=False).name == "Zoe"
