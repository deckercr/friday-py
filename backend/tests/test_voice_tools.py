import json
from dataclasses import dataclass
from datetime import datetime

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.enrolment import EnrolCommand
from app.llm import ToolCall
from app.memory.voicelevels import Levels
from app.memory.voiceprints import VoicePrints
from app.tools import ToolBox, ToolContext, ToolFailed
from app.tools.voice import NOT_CONFIRMED_TEXT, voice_tools
from app.voiceid import ShortVoice, VoiceMatch

PROMPT = "Okay. Please repeat three sentences after me. First: something."


def match(pid=1, score=0.78, known=True, mic="yeti", reason="scored"):
    return VoiceMatch(reason, 3.0, mic, best_person_id=pid, best_name="Rick", best_score=score,
                      strong_level=0.50 if known else 0.90, between_level=0.35)


class FakePrints:
    def __init__(self, anchors=True):
        self.anchors = anchors
        self.calls = []
        self.candidates = [11, 12, 13]

    def has_any_anchors(self):
        return self.anchors

    def sample_counts(self, pid):
        return {"yeti": (3, 7 if self.calls else 2)}

    def learn_candidates(self, pid, conv, min_score_for, **kw):
        self.calls.append(("candidates", pid, conv, min_score_for))
        return self.candidates

    def learn(self, pid, rows):
        self.calls.append(("learn", pid, rows))
        return len(rows)

    def forget_learned(self, pid, since):
        self.calls.append(("forget", pid, since))
        return 4


class FakeLevels:
    def __init__(self, own=False, floor=0.31, average=0.74):
        self.own, self._floor, self.average = own, floor, average

    def household(self):
        return Levels(0.50, 0.35, own=False)

    def for_person(self, pid):
        return Levels(0.50, 0.35, own=self.own)

    def floor(self, pid):
        return self._floor

    def recent_average(self, pid):
        return self.average

    def household_floor(self):
        return self._floor

    def inheriting(self):
        return []

    def last_change(self, scope):
        return getattr(self, "last", None)

    def recent_changes(self, scopes, hours=24, limit=10):
        self.asked_scopes = scopes
        return getattr(self, "recent", []), getattr(self, "earlier", 0)


class FakeEnrolment:
    def __init__(self):
        self.begun = []

    def begin(self, command, m):
        self.begun.append((command, m))
        return PROMPT


@dataclass
class FakeSession:
    enrolment: object = None
    conv: int | None = 5
    pending: object = None
    turn_no: int = 1

    def conversation_id(self):
        return self.conv


def run(name, args, m=None, prints=None, levels=None, session=None, may_write=lambda: True,
        clock=None, has_speaker=True, people_name=lambda pid: "Rick"):
    prints = prints or FakePrints()
    kwargs = {"clock": clock} if clock else {}
    box = ToolBox(voice_tools(prints, levels or FakeLevels(), people_name, **kwargs))
    ctx = ToolContext(speaker=(lambda: m) if has_speaker else None, session=session or FakeSession(FakeEnrolment()),
                      may_write=may_write)
    return box.run_with_status(ToolCall("1", name, json.dumps(args)), ctx)


def test_tools_in_order():
    names = [t.name for t in voice_tools(FakePrints(), FakeLevels(), lambda p: None)]
    assert names == ["voice_id_status", "start_voice_enrolment",
                     "learn_voice_from_conversation", "forget_learned_voice",
                     "propose_match_level", "confirm_match_level", "undo_match_level"]


def test_status_strong_match_reports_own_stats():
    text, status = run("voice_id_status", {}, m=match(), levels=FakeLevels(own=True))
    assert status == "ok"
    for part in ("78%", "average 74%", "3 readings, 2 learned", "strong 0.50", "Rick's own", "0.31"):
        assert part in text
    assert "embedding" not in text.lower()
    household, _ = run("voice_id_status", {}, m=match(), levels=FakeLevels(own=False, floor=None))
    assert "the household's" in household and "No other voice measured yet" in household


def test_status_names_the_speaker_by_the_stored_name():
    text, _ = run("voice_id_status", {}, m=match(), levels=FakeLevels(own=True))
    assert text.startswith("This turn: Rick, 78% match.")
    assert "against Rick is 0.31" in text and "Rick's own" in text and " you" not in text


def test_status_prefers_the_stored_name_over_the_name_read_with_the_prints():
    # The name was changed after the prints were read: the stored one wins.
    text, _ = run("voice_id_status", {}, m=match(), people_name=lambda pid: "Ricky")
    assert text.startswith("This turn: Ricky, 78% match.") and "Rick," not in text


def test_status_for_an_unnamed_speaker_keeps_you():
    unnamed = VoiceMatch("scored", 3.0, "yeti", best_person_id=1, best_name=None, best_score=0.78,
                         strong_level=0.50, between_level=0.35)
    text, _ = run("voice_id_status", {}, m=unnamed, levels=FakeLevels(own=True),
                  people_name=lambda pid: None)
    assert text.startswith("This turn: you, 78% match.")
    assert "against you is 0.31" in text and "your own" in text
    assert "No level changes of yours to undo." in text


def test_status_names_only_the_matched_speaker():
    m = VoiceMatch("scored", 3.0, "yeti", best_person_id=2, best_name="Allie", best_score=0.70,
                   strong_level=0.50, between_level=0.35, second_person_id=1, second_name="Rick",
                   second_score=0.4)
    names = {1: "Rick", 2: "Allie"}
    text, _ = run("voice_id_status", {}, m=m, people_name=names.get)
    assert "Allie" in text and "Rick" not in text


def test_status_weak_match_reports_only_turn_and_household_levels():
    text, status = run("voice_id_status", {}, m=match(score=0.4, known=False))
    assert status == "ok"
    assert "40%" in text and "the household's" in text
    assert "average" not in text and "readings" not in text
    none_text, _ = run("voice_id_status", {}, m=None)
    assert "household's" in none_text and "readings" not in none_text


def test_enrol_me_hands_over_the_first_prompt():
    enrolment = FakeEnrolment()
    assert run("start_voice_enrolment", {"person": "Me"}, m=match(),
               session=FakeSession(enrolment)) == (PROMPT, "handover")
    assert enrolment.begun[0][0] == EnrolCommand("self", None, "")


def test_enrol_introduce_refuses_things_that_are_not_names():
    for person in ("everyone", "Friday", "J4den", "a b"):
        assert run("start_voice_enrolment", {"person": person}, m=match(),
                   session=FakeSession(FakeEnrolment())) == ("That doesn't sound like a name.", "error")


def test_learn_reports_the_total_across_mics():
    class Prints(FakePrints):
        def sample_counts(self, pid):
            return {"yeti": (3, 4), "laptop": (3, 3)}

    text, _ = run("learn_voice_from_conversation", {}, m=match(), prints=Prints())
    assert text.endswith("you now have 7 learned samples.")


def test_enrol_introduce_builds_the_command():
    enrolment = FakeEnrolment()
    run("start_voice_enrolment", {"person": "allie", "relationship": "Daughter"}, m=match(),
        session=FakeSession(enrolment))
    assert enrolment.begun[0][0] == EnrolCommand("introduce", "Allie", "daughter")
    run("start_voice_enrolment", {"person": "bob"}, m=match(), session=FakeSession(enrolment))
    assert enrolment.begun[1][0] == EnrolCommand("introduce", "Bob", "family")


def test_enrol_without_confirmed_voice_fails_closed():
    enrolment = FakeEnrolment()
    result = run("start_voice_enrolment", {"person": "me"}, m=None, session=FakeSession(enrolment))
    assert result == (NOT_CONFIRMED_TEXT, "error")
    assert enrolment.begun == []


def test_first_enrolment_starts_without_any_voice_result():
    enrolment = FakeEnrolment()
    result = run("start_voice_enrolment", {"person": "me"}, m=None, prints=FakePrints(anchors=False),
                 session=FakeSession(enrolment))
    assert result == (PROMPT, "handover")
    assert enrolment.begun[0][1].reason == "no_prints"


def test_enrol_without_enrolment_is_unavailable():
    assert run("start_voice_enrolment", {"person": "me"}, m=match(),
               session=FakeSession(None)) == ("Voice ID isn't available right now.", "error")


def test_learn_needs_strong_match():
    prints = FakePrints()
    for m in (None, match(score=0.4, known=False)):
        assert run("learn_voice_from_conversation", {}, m=m, prints=prints) == (NOT_CONFIRMED_TEXT, "error")
        assert run("forget_learned_voice", {"scope": "all"}, m=m, prints=prints) == (NOT_CONFIRMED_TEXT, "error")
    assert prints.calls == []


def test_learn_adds_and_reports():
    prints = FakePrints()
    text, status = run("learn_voice_from_conversation", {}, m=match(), prints=prints)
    assert status == "ok"
    assert text == ("Added 3 of your turns as voice samples; you now have 7 learned samples.")
    assert prints.calls[0] == ("candidates", 1, 5, 0.50)


def test_learn_with_nothing_to_learn():
    prints = FakePrints()
    prints.candidates = []
    assert run("learn_voice_from_conversation", {}, m=match(), prints=prints) == (
        "I didn't find any clear, long enough turns of yours in this conversation yet.", "error")
    assert run("learn_voice_from_conversation", {}, m=match(), prints=prints,
               session=FakeSession(FakeEnrolment(), conv=None)) == (
        "There's nothing from this conversation to learn yet.", "error")


def test_forget_today_passes_local_midnight():
    prints = FakePrints()
    noon = datetime(2026, 12, 22, 12, 30).astimezone()
    text, status = run("forget_learned_voice", {"scope": "today"}, m=match(), prints=prints,
                       clock=lambda: noon.timestamp())
    assert status == "ok"
    assert text == "Forgot 4 learned voice samples; your three readings are kept."
    assert prints.calls[0] == ("forget", 1, noon.replace(hour=0, minute=0))
    run("forget_learned_voice", {"scope": "all"}, m=match(), prints=prints)
    assert prints.calls[1] == ("forget", 1, None)


def test_change_tools_stop_at_commit_point():
    # Called directly: the ToolBox would supply its own may_write.
    prints = FakePrints()
    enrolment = FakeEnrolment()
    tools = {t.name: t for t in voice_tools(prints, FakeLevels(), lambda p: "Rick")}
    ctx = ToolContext(speaker=lambda: match(), session=FakeSession(enrolment), may_write=lambda: False)
    for name, args in (("learn_voice_from_conversation", {}), ("forget_learned_voice", {"scope": "all"}),
                       ("start_voice_enrolment", {"person": "me"})):
        with pytest.raises(ToolFailed) as failed:
            tools[name].handler(args, ctx)
        assert str(failed.value) == "Stopped."
    assert [c[0] for c in prints.calls] == ["candidates"]
    assert enrolment.begun == []


def test_tools_never_touch_another_persons_samples():
    prints = FakePrints()
    run("learn_voice_from_conversation", {}, m=match(pid=2), prints=prints)
    run("forget_learned_voice", {"scope": "all"}, m=match(pid=2), prints=prints)
    assert {c[1] for c in prints.calls} == {2}


def test_notes():
    tools = {t.name: t for t in voice_tools(FakePrints(), FakeLevels(), lambda p: None)}
    assert tools["voice_id_status"].note == "checked voice ID" and not tools["voice_id_status"].changes_state
    for name in ("start_voice_enrolment", "learn_voice_from_conversation", "forget_learned_voice"):
        assert tools[name].note == "updated voice ID" and tools[name].changes_state


# Real database: learning twice in one conversation must not add a turn twice.

def vec(i):
    v = [0.0] * 256
    v[i] = 1.0
    return v


def test_learn_twice_adds_no_duplicates(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    try:
        prints = VoicePrints(pool)
        with pool.connection() as conn:
            conv = conn.execute(
                "INSERT INTO conversations (speaker_id, client, started_at, last_turn_at)"
                " VALUES (1, 'tray', now(), now()) RETURNING id").fetchone()[0]
            for _ in range(3):
                conn.execute(
                    "INSERT INTO voice_scores (conversation_id, mic, reason, speech_seconds,"
                    " best_person_id, best_score, scores, embedding, model)"
                    " VALUES (%s, 'yeti', 'scored', 3.0, 1, 0.7, '{}', %s, 'm')", (conv, vec(4)))
        prints.replace_anchors(1, "yeti", [vec(0)], [3.0], "m")
        session = FakeSession(FakeEnrolment(), conv=conv)
        first, _ = run("learn_voice_from_conversation", {}, m=match(), prints=prints, session=session)
        assert first.startswith("Added 3 of your turns") and "3 learned samples" in first
        second = run("learn_voice_from_conversation", {}, m=match(), prints=prints, session=session)
        assert second[1] == "error" and "didn't find any" in second[0]
        assert prints.sample_counts(1)["yeti"] == (1, 3)
    finally:
        pool.close()


def test_status_lists_allowed_changes_and_the_last_change():
    from app.memory.voicelevels import LevelRow
    lv = FakeLevels(own=True)
    text, status = run("voice_id_status", {}, m=match(), levels=lv)
    assert status == "ok", text
    assert "Changes allowed right now: strong 0.45 to 0.55; in-between 0.35 to 0.40." in text
    assert "Rick has no level changes to undo." in text
    lv.last = [LevelRow("strong", 0.50, 0.51, 3)]
    text, _ = run("voice_id_status", {}, m=match(), levels=lv)
    assert "The last change can be undone: strong 0.51 back to 0.50." in text


def test_status_says_when_the_last_change_was_made():
    from datetime import datetime
    from app.memory.voicelevels import LevelRow
    lv = FakeLevels(own=True)
    at = datetime.now().astimezone().replace(hour=23, minute=27)
    lv.last = [LevelRow("strong", 0.50, 0.51, 3, at), LevelRow("between", 0.35, 0.35, 3, at)]
    text, _ = run("voice_id_status", {}, m=match(), levels=lv)
    assert "The last change can be undone: strong 0.51 back to 0.50 (made at 11:27 PM today)." in text
    lv.last = [LevelRow("strong", 0.50, 0.51, 3, datetime(2026, 12, 21, 9, 5).astimezone())]
    text, _ = run("voice_id_status", {}, m=match(), levels=lv)
    assert "strong 0.51 back to 0.50 (made on December 21 at 9:05 AM)." in text


def test_status_lists_the_last_24_hours_of_changes():
    from datetime import datetime
    from app.memory.voicelevels import ChangeEntry
    lv = FakeLevels(own=True)
    today = datetime.now().astimezone()
    at = lambda h, m: today.replace(hour=h, minute=m)  # noqa: E731
    lv.recent = [ChangeEntry(1, at(23, 27), None, False, [("strong", 0.50, 0.51)]),
                 ChangeEntry(None, at(23, 40), None, False, [("between", 0.35, 0.36)]),
                 ChangeEntry(1, at(23, 57), at(23, 58), True, [("strong", 0.50, 0.51)])]
    lv.earlier = 2
    text, _ = run("voice_id_status", {}, m=match(), levels=lv)
    assert ("Changes in the last 24 hours (and 2 earlier): strong 0.50 to 0.51, at 11:27 PM today; "
            "household in-between 0.35 to 0.36, at 11:40 PM today; "
            "strong 0.50 to 0.51, at 11:57 PM today (undone at 11:58 PM today).") in text
    assert lv.asked_scopes == [1, None]  # the admin also sees household changes
    lv.recent, lv.earlier = [], 0
    text, _ = run("voice_id_status", {}, m=match(pid=2), levels=lv)
    assert "No level changes in the last 24 hours." in text and lv.asked_scopes == [2]


class PrevSession(FakeSession):
    def __init__(self, previous=None):
        super().__init__(FakeEnrolment())
        self.previous = previous

    def previous_voice(self, within):
        return self.previous


def test_status_on_a_too_short_turn_uses_the_previous_known_voice():
    short = match(known=False, reason="too_short")
    lv = FakeLevels(own=True)
    text, _ = run("voice_id_status", {}, m=short, levels=lv, session=PrevSession(match()))
    assert text.startswith("This turn was too short to score; from your last scored turn: Rick, 78%")
    assert "78%" in text and "Rick's own" in text and "Changes in the last 24 hours" in text \
        or "No level changes in the last 24 hours" in text
    assert "wasn't scored" not in text


def test_status_on_a_too_short_turn_without_a_previous_voice_is_as_before():
    short = match(known=False, reason="too_short")
    text, _ = run("voice_id_status", {}, m=short, session=PrevSession(None))
    assert "This turn's voice wasn't scored (too short)." in text and "the household's" in text


def test_status_on_someone_elses_short_phrase_tells_nothing_of_the_previous_voice():
    theirs = VoiceMatch("too_short", 0.8, "yeti", short=ShortVoice("other", 2, "Allie", 0.55, 0.8, False))
    text, _ = run("voice_id_status", {}, m=theirs, session=PrevSession(match()))
    assert "from your last scored turn" not in text and "wasn't scored (too short)" in text
