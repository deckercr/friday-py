import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.identity import BETWEEN, GUEST, STRONG, UNKNOWN, TurnIdentity
from app.llm import ToolCall
from app.memory.store import PersonInfo
from app.server import VoiceSession, agrees_to_removal, level_intent
from app.tools import ToolBox, ToolContext, ToolFailed
from app.tools.people import look_up_person_tool, people_tools, strong_speaker
from app.voiceid import VoiceMatch

PEOPLE = {
    1: PersonInfo(1, "Rick", "primary", True, True),
    2: PersonInfo(2, "Allie", "family", True, True),
    3: PersonInfo(3, None, "guest", False, True),
    4: PersonInfo(4, "Sam", "guest", False, True),
    9: PersonInfo(9, None, "unknown", False, False),
}


class FakeStore:
    def __init__(self):
        self.calls = []
        self.facts = {2: ["Allie likes tea", "Allie's birthday is in May"]}

    def list_people(self):
        return [SimpleNamespace(id=i.id, name=i.name, relationship=i.relationship)
                for i in PEOPLE.values() if i.relationship != "unknown"]

    def set_admin_can_see(self, pid, on):
        self.calls.append(("see", pid, on))

    def person_facts(self, pid, limit):
        return self.facts.get(pid, [])

    def name_person(self, pid, name):
        if name.lower() in ("rick", "allie", "sam"):
            raise ValueError("taken")
        self.calls.append(("name", pid, name))

    def merge_person(self, a, b):
        self.calls.append(("merge", a, b))

    def remove_person(self, pid, at):
        self.calls.append(("remove", pid))
        return 5


class FakePeople:
    def __init__(self):
        self.invalidated = 0

    def get(self, pid):
        return PEOPLE.get(pid)

    def invalidate(self):
        self.invalidated += 1


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def ident(pid, tier, source="scored", family=True):
    return TurnIdentity(pid, tier, "x", family, source)


@pytest.fixture
def env():
    store, people, clock = FakeStore(), FakePeople(), Clock()
    box = ToolBox(people_tools(store, people, clock))
    session = VoiceSession()
    session.turn_no = 1

    def run(name, args, identity, match=None, said=None, agrees=True):
        ctx = ToolContext(session=session, identity=lambda: identity, speaker=lambda: match, said=said, agrees=agrees)
        return box.run_with_status(ToolCall("c", name, json.dumps(args)), ctx)

    return SimpleNamespace(store=store, people=people, clock=clock, session=session, run=run)


def test_only_the_person_can_turn_admin_can_see_back_on(env):
    text, status = env.run("set_admin_can_see", {"person": "Allie", "on": True}, ident(1, STRONG))
    assert status == "error" and "Only Allie" in text
    _, status = env.run("set_admin_can_see", {"person": "me", "on": True}, ident(2, STRONG))
    assert status == "ok" and env.store.calls == [("see", 2, True)]
    assert env.people.invalidated == 1


def test_admin_can_turn_anyones_off_but_never_on(env):
    _, status = env.run("set_admin_can_see", {"person": "allie", "on": False}, ident(1, STRONG))
    assert status == "ok" and env.store.calls == [("see", 2, False)]
    _, status = env.run("set_admin_can_see", {"person": "Rick", "on": False}, ident(2, STRONG))
    assert status == "error"  # not the admin's to change... and the admin can't be hidden from
    _, status = env.run("set_admin_can_see", {"person": "Sam", "on": False}, ident(2, STRONG))
    assert status == "error" and len(env.store.calls) == 1


def test_recall_person_memories_refused_when_private(env):
    PEOPLE[2] = PersonInfo(2, "Allie", "family", True, False)
    try:
        text, status = env.run("recall_person_memories", {"person": "Allie"}, ident(1, STRONG))
    finally:
        PEOPLE[2] = PersonInfo(2, "Allie", "family", True, True)
    assert status == "error" and text == "Their memories are private."
    assert not env.session.private_used


def test_recall_person_memories_marks_the_turn_private_and_no_extract(env):
    text, status = env.run("recall_person_memories", {"person": "Allie", "topic": "tea"},
                           ident(1, STRONG))
    assert status == "ok" and "likes tea" in text and "birthday" not in text
    assert env.session.private_used and env.session.no_extract
    _, status = env.run("recall_person_memories", {"person": "Rick"}, ident(1, STRONG))
    assert status == "error"
    _, status = env.run("recall_person_memories", {"person": "Allie"}, ident(2, STRONG))
    assert status == "error"


def test_recall_person_memories_refuses_a_typed_admin_turn(env):
    text, status = env.run("recall_person_memories", {"person": "Allie"},
                           ident(1, STRONG, source="typed"))
    assert status == "error" and text == "Asking about someone else's memories only works by voice."
    assert not env.session.private_used


def test_between_speaker_is_refused_by_admin_tools(env):
    for name, args in [("recall_person_memories", {"person": "Allie"}),
                       ("merge_guest", {"guest": "Sam", "into": "Allie"}),
                       ("remove_person", {"person": "Sam"}),
                       ("name_guest", {"name": "Zed"}),
                       ("set_admin_can_see", {"person": "Allie", "on": False})]:
        text, status = env.run(name, args, ident(1, BETWEEN))
        assert status == "error" and "couldn't confirm your voice" in text, name
    _, status = env.run("recall_person_memories", {"person": "Allie"}, ident(None, UNKNOWN))
    assert status == "error"
    assert env.store.calls == []


def sure_before(env, pid=1):
    env.session.previous_voice = lambda within: VoiceMatch(
        "scored", 3.0, "m", best_person_id=pid, best_score=0.8, strong_level=0.5, between_level=0.35)


def test_a_short_turn_may_still_set_a_name_by_the_voice_before_it(env):
    sure_before(env)
    _, status = env.run("set_my_name", {"name": "Ricky"}, ident(1, BETWEEN, source="short"))
    assert status == "ok"
    env.session.previous_voice = lambda within: None
    _, status = env.run("set_my_name", {"name": "Ricky"}, ident(1, BETWEEN, source="short"))
    assert status == "error"


@pytest.mark.parametrize("name,args", [
    ("recall_person_memories", {"person": "Allie"}), ("merge_guest", {"guest": "Sam", "into": "Allie"}),
    ("remove_person", {"person": "Allie"}), ("set_admin_can_see", {"person": "Allie", "on": False}),
    ("set_admin_can_see", {"person": "me", "on": False})])
def test_a_short_turn_never_borrows_a_voice_for_private_or_lasting_things(env, name, args):
    sure_before(env)
    text, status = env.run(name, args, ident(1, BETWEEN, source="short"))
    assert status == "error" and "longer sentence" in text and "tea" not in text
    assert env.store.calls == [] and env.session.pending_removal is None


def test_a_short_yes_removes_nobody_and_asks_for_the_longer_sentence(env):
    sure_before(env)
    text, status = env.run("remove_person", {"person": "Allie"}, ident(1, STRONG))
    assert status == "ok" and '"Yes, remove Allie and all their memories."' in text
    env.session.turn_no = 2
    text, status = env.run("confirm_remove_person", {}, ident(1, BETWEEN, source="short"))
    assert status == "error" and '"Yes, remove Allie and all their memories."' in text
    assert env.store.calls == []
    # The removal still waits, for the same person's longer yes.
    env.session.turn_no = 3
    _, status = env.run("confirm_remove_person", {}, ident(1, STRONG))
    assert status == "ok" and env.store.calls == [("remove", 2)]


def test_only_a_yes_in_their_own_words_removes_anybody(env):
    env.run("remove_person", {"person": "Allie"}, ident(1, STRONG))
    env.session.turn_no = 2
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG), said="What would be deleted?", agrees=False)
    assert status == "error" and '"Yes, remove Allie and all their memories."' in text
    assert env.store.calls == [] and env.session.pending_removal is not None
    assert ToolContext().agrees is False  # nobody said so: no


@pytest.mark.parametrize("words,agrees", [
    ("Yes.", True), ("Yes, do it.", True), ("Yes, remove Allie and all her memories.", True),
    ("What would be deleted?", False), ("Yes, but what would be deleted?", False), ("No, don't.", False), ("Tell me about Allie.", False),
    ("Yes, remove Ann Marie and all their memories.", True), ("Yes, remove Ann Marie.", True),
    ("Yes, remove Allie tomorrow.", False), ("Yes, remove Allie and all her memories?", False)])
def test_what_counts_as_a_yes_to_a_removal(words, agrees):
    assert agrees_to_removal(words) is agrees


def test_a_yes_that_names_someone_else_removes_nobody(env):
    env.run("remove_person", {"person": "Allie"}, ident(1, STRONG))
    env.session.turn_no = 2
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG), said="Yes, remove Sam and all his memories.")
    assert status == "error" and "Allie" in text and env.store.calls == []
    _, status = env.run("confirm_remove_person", {}, ident(1, STRONG), said="Yes, remove Allie and all her memories.")
    assert status == "ok" and env.store.calls == [("remove", 2)]


@pytest.mark.parametrize("words,forced", [
    ("Yes, remove Allie and all her memories.", True),
    ("Yes, remove Allie and all their memories.", True),
    ("Friday, yes, please delete Allie with all of her messages and memories.", True),
    ("Yes, go ahead and remove that guest and all their memories.", True),
    ("Yes, remove Allie and all her memories, but keep the messages.", False),
    ("Yes, remove Allie and all her memories tomorrow when I'm home.", False),
    ("Yes, don't remove Allie and all her memories.", False),
    ("Remove Allie and all her memories.", False),
    ("Yes, remove Allie and all her memories?", False)])
def test_the_longer_yes_forces_the_removal(words, forced):
    s = SimpleNamespace(pending=None, pending_removal=(2, 1, 100.0), level_changed_at=None)
    assert (level_intent(words, s, lambda: 150.0) == "confirm_remove_person") is forced


def test_guest_names_itself_but_not_a_family_name(env):
    text, status = env.run("name_guest", {"name": "Zed"}, ident(3, GUEST, family=False))
    assert status == "ok" and env.store.calls == [("name", 3, "Zed")]
    text, status = env.run("name_guest", {"name": "allie"}, ident(3, GUEST, family=False))
    assert status == "error" and "taken" in text
    env.session.last_guest_id = 3
    _, status = env.run("name_guest", {"name": "Kim"}, ident(1, STRONG))
    assert status == "ok" and env.store.calls[-1] == ("name", 3, "Kim")
    _, status = env.run("name_guest", {"name": "Kim"}, ident(2, STRONG))
    assert status == "error"


def test_merge_guest_and_unknown_names(env):
    _, status = env.run("merge_guest", {"guest": "Sam", "into": "Allie"}, ident(1, STRONG))
    assert status == "ok" and env.store.calls == [("merge", 4, 2)]
    text, status = env.run("merge_guest", {"guest": "Nobody", "into": "Allie"}, ident(1, STRONG))
    assert status == "error" and "Nobody" in text


def test_merge_only_folds_guests_and_never_a_private_guest_into_the_admin(env):
    text, status = env.run("merge_guest", {"guest": "Allie", "into": "Rick"}, ident(1, STRONG))
    assert status == "error" and "guest" in text
    PEOPLE[4] = PersonInfo(4, "Sam", "guest", False, False)
    try:
        text, status = env.run("merge_guest", {"guest": "Sam", "into": "Rick"}, ident(1, STRONG))
        assert status == "error" and text == "Their memories are private."
        # Nor into anybody else whose memories the admin can see.
        text, status = env.run("merge_guest", {"guest": "Sam", "into": "Allie"}, ident(1, STRONG))
        assert status == "error" and text == "Their memories are private."
        allie, PEOPLE[2] = PEOPLE[2], replace(PEOPLE[2], admin_can_see=False)
        try:
            _, status = env.run("merge_guest", {"guest": "Sam", "into": "Allie"}, ident(1, STRONG))
        finally:
            PEOPLE[2] = allie
        assert status == "ok"
    finally:
        PEOPLE[4] = PersonInfo(4, "Sam", "guest", False, True)
    assert env.store.calls == [("merge", 4, 2)]


def test_removal_without_a_session_fails_plainly():
    box = ToolBox(people_tools(FakeStore(), FakePeople()))
    ctx = ToolContext(identity=lambda: ident(1, STRONG))
    for name, args in [("remove_person", {"person": "Sam"}), ("confirm_remove_person", {})]:
        text, status = box.run_with_status(ToolCall("c", name, json.dumps(args)), ctx)
        assert status == "error" and "couldn't confirm" in text


def test_a_draft_cannot_record_a_pending_removal(env):
    tool = ToolBox(people_tools(env.store, env.people)).get("remove_person")
    assert tool.changes_state


def test_loose_yes_does_not_force_the_removal():
    s = SimpleNamespace(pending=None, pending_removal=(4, 1, 100.0), level_changed_at=None)
    at = lambda: 150.0
    assert level_intent("Sure, but what happens to his messages?", s, at) is None
    assert level_intent("Yes", s, at) == "confirm_remove_person"
    # A long sentence is no plain yes, even with "remove" in it: the model decides.
    assert level_intent("Yeah, go ahead and remove him, I think that's right for now.", s, at) \
        is None


def test_remove_in_a_question_or_a_new_request_does_not_force_the_removal():
    s = SimpleNamespace(pending=None, pending_removal=(4, 1, 100.0), level_changed_at=None)
    at = lambda: 150.0  # noqa: E731
    assert level_intent("What happens if I remove him?", s, at) is None
    assert level_intent("Remove Dave instead.", s, at) is None
    assert level_intent("Yes, remove him.", s, at) == "confirm_remove_person"


def test_remove_needs_a_yes_on_a_later_turn_within_two_minutes(env):
    _, status = env.run("remove_person", {"person": "Sam"}, ident(1, STRONG))
    assert status == "ok" and env.session.pending_removal[0] == 4
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG))
    assert status == "error" and "next turn" in text
    env.session.turn_no = 2
    env.clock.t = 200
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG))
    assert status == "error" and "expired" in text and env.store.calls == []
    env.run("remove_person", {"person": "Sam"}, ident(1, STRONG))
    env.session.turn_no = 3
    env.clock.t = 230
    _, status = env.run("confirm_remove_person", {}, ident(2, STRONG))
    assert status == "error" and env.store.calls == []
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG))
    assert status == "ok" and env.store.calls == [("remove", 4)]
    assert env.session.pending_removal is None
    _, status = env.run("remove_person", {"person": "Rick"}, ident(1, STRONG))
    assert status == "error"


def test_who_is_talking_reports_the_line(env):
    text, status = env.run("who_is_talking", {}, ident(1, STRONG),
                           VoiceMatch("scored", 3, "m", best_person_id=1, best_score=0.71))
    assert status == "ok" and "strong match" in text and "0.71" in text


def test_level_intent_confirms_a_pending_removal():
    s = SimpleNamespace(pending=None, pending_removal=(4, 1, 100.0), level_changed_at=None)
    assert level_intent("Yes, do it.", s, lambda: 150.0) == "confirm_remove_person"
    assert level_intent("No, don't.", s, lambda: 150.0) is None
    assert level_intent("Yes.", s, lambda: 300.0) is None


def test_set_my_name_renames_only_the_speaker(env):
    text, status = env.run("set_my_name", {"name": "  Zoe "}, ident(1, STRONG))
    assert status == "ok" and text == "Your name is now Zoe."
    assert env.store.calls == [("name", 1, "Zoe")] and env.people.invalidated == 1
    from app.identity import identity_line
    assert identity_line(TurnIdentity(1, STRONG, "Zoe", True, "scored")).startswith(
        "Speaker this turn: Zoe (strong")


def test_set_my_name_refusals(env):
    _, status = env.run("set_my_name", {"name": "Zoe"}, ident(1, BETWEEN))
    assert status == "error"
    text, status = env.run("set_my_name", {"name": "Allie"}, ident(1, STRONG))
    assert status == "error" and "Someone else already has that name" in text
    for bad in ("", "  ", "x" * 41):
        _, status = env.run("set_my_name", {"name": bad}, ident(1, STRONG))
        assert status == "error"
    assert env.store.calls == []


def test_set_my_name_never_renames_another_person(env):
    env.run("set_my_name", {"name": "Zoe"}, ident(3, GUEST, family=False))
    assert env.store.calls == [("name", 3, "Zoe")]


class FakeRecall:
    def __init__(self, *texts):
        self.found, self.asked = [SimpleNamespace(text=t) for t in texts], []

    def recall(self, vis, words, exclude):
        self.asked.append((vis, words))
        return SimpleNamespace(core=self.found[:1], facts=self.found, snippets=[SimpleNamespace(text="an old chat")])


def _look_up(recall, identity):
    return look_up_person_tool(recall).handler({"who": "his son"}, ToolContext(identity=lambda: identity))


def test_look_up_person_gives_shared_facts_to_family_once_each():
    for identity in (TurnIdentity(1, STRONG, "Rick", True, "scored"),
                     TurnIdentity(1, BETWEEN, "Rick", True, "short", household_carry=True)):
        recall = FakeRecall("Rick has a son named Sam.", "Sam likes trains.")
        said = _look_up(recall, identity)
        assert said.count("Rick has a son named Sam.") == 1 and "trains" in said and "old chat" not in said
        assert recall.asked[0][0].person_ids == ()  # never a private fact


@pytest.mark.parametrize("identity", [
    None, TurnIdentity(None, UNKNOWN, None, False, "unknown_voice"), TurnIdentity(4, GUEST, "Pat", False, "scored"),
    TurnIdentity(1, BETWEEN, "Rick", True, "short"), TurnIdentity(1, BETWEEN, "Rick", True, "scored")])
def test_look_up_person_tells_nobody_else(identity):
    recall = FakeRecall("Rick has a son named Sam.")
    assert "Sam" not in _look_up(recall, identity) and recall.asked == []


def test_look_up_person_says_when_nothing_is_saved():
    assert "don't know" in _look_up(FakeRecall(), TurnIdentity(1, STRONG, "Rick", True, "scored"))


def test_a_short_turn_never_borrows_another_persons_earlier_voice():
    # Rick was heard, then Allie's short phrase: "probably Allie" is not Rick.
    session = VoiceSession()
    session.note_voice(VoiceMatch("scored", 3.0, "m", best_person_id=1, best_name="Rick", best_score=0.8,
                                  strong_level=0.5, between_level=0.35))
    people = SimpleNamespace(get=PEOPLE.get)

    def ctx(pid):
        identity = TurnIdentity(pid, BETWEEN, PEOPLE[pid].name, True, "short")
        return ToolContext(session=session, identity=lambda: identity)

    assert strong_speaker(ctx(1), people=people) == 1
    with pytest.raises(ToolFailed):
        strong_speaker(ctx(2), people=people)


@pytest.mark.parametrize("target,said,removed", [
    ("Allie", "Yes, remove Rick and all his memories.", False),  # the admin's own name counts too
    ("Ann Marie", "Yes, remove Ann Marie and all their memories.", True),
    ("Ann", "Yes, remove Ann Marie and all their memories.", False),
    ("Ann Marie", "Yes, remove Ann and all their memories.", False),
    ("Ann", "Yes, remove Ann and all their memories.", True),
    # Overlaps another person's whole name, so it isn't clear who is meant.
    ("Ann Marie", "Yes, remove Ann Marie Smith and all their memories.", False),
    ("\u0130pek", "Yes, remove ipek and all their memories.", True)])
def test_a_removal_takes_the_whole_name(env, monkeypatch, target, said, removed):
    monkeypatch.setitem(PEOPLE, 21, PersonInfo(21, "Ann", "friend", False, True))
    monkeypatch.setitem(PEOPLE, 22, PersonInfo(22, "Ann Marie", "friend", False, True))
    monkeypatch.setitem(PEOPLE, 23, PersonInfo(23, "Marie Smith", "friend", False, True))
    monkeypatch.setitem(PEOPLE, 24, PersonInfo(24, "\u0130pek", "friend", False, True))
    monkeypatch.setattr(env.store, "list_people", lambda: list(PEOPLE.values()))
    env.run("remove_person", {"person": target}, ident(1, STRONG))
    env.session.turn_no = 2
    text, status = env.run("confirm_remove_person", {}, ident(1, STRONG), said=said, agrees=agrees_to_removal(said))
    assert (status == "ok") is removed, text
    assert bool([c for c in env.store.calls if c[0] == "remove"]) is removed
