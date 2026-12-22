import pytest

from app.enrolment import SENTENCES, Enrolment, parse_command
from app.voiceid import VoiceMatch


class FakePrints:
    def __init__(self, anchors=True, name="Rick", fail=False):
        self.anchors, self.name, self.fail = anchors, name, fail
        self.mics = {"mic-a"}
        self.saved = []

    def has_anchors(self, person_id):
        return self.anchors

    def has_anchors_on(self, person_id, mic):
        return mic in self.mics

    def person_name(self, person_id):
        return self.name

    def replace_anchors(self, person_id, mic, embeddings, seconds, model):
        if self.fail:
            raise RuntimeError("db down")
        self.saved.append((person_id, mic, embeddings, seconds, model))


class FakeStore:
    def find_or_create_person(self, name, relationship):
        self.made = (name, relationship)
        return 7


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def reading(seconds=3.0, embedding=(1.0,), mic="mic-a", person=1, score=0.9):
    return VoiceMatch("scored", seconds, mic, best_person_id=person, best_score=score,
                      embedding=list(embedding) if embedding else None)


def make(prints=None, clock=None):
    prints = prints or FakePrints()
    store = FakeStore()
    return Enrolment(prints, store, clock or Clock(), model=lambda: "m"), prints, store


def test_parse_self_command():
    assert parse_command("Friday, learn my voice.").kind == "self"
    assert parse_command("please enroll my voice").kind == "self"


def test_parse_introduce_with_relation():
    c = parse_command("Friday, this is my son Jaden.")
    assert (c.kind, c.name, c.relationship) == ("introduce", "Jaden", "son")
    c = parse_command("Meet Carrie.")
    assert (c.name, c.relationship) == ("Carrie", "family")


@pytest.mark.parametrize("text", ["this is great", "this is fine", "meet me there",
                                  "this is my dog", "what time is it", "this is awesome",
                                  "this is wrong", "this is why it fails", "meet you there",
                                  "say hi to everyone", "meet them at noon",
                                  "This is weird, Friday", "this is Friday"])
def test_this_is_great_is_not_a_command(text):
    assert parse_command(text) is None


def test_introduce_refused_before_the_user_enrolled():
    e, _, _ = make(FakePrints(anchors=False))
    reply = e.begin(parse_command("this is Carrie"), reading())
    assert reply == "I need to know your voice first. Say: Friday, learn my voice."
    assert not e.active


@pytest.mark.parametrize("person,score", [(3, 0.9), (1, 0.4)])
def test_introduce_refused_when_voice_is_not_the_user(person, score):
    e, _, _ = make()
    reply = e.begin(parse_command("this is Carrie"), reading(person=person, score=score))
    assert reply == "Sorry, only Rick can introduce someone, and I'm not sure that's you."
    assert not e.active


def test_three_readings_save_three_anchors_for_that_mic():
    e, prints, store = make()
    assert e.begin(parse_command("this is my wife Carrie"), reading()) == (
        f"Hi Carrie. Please repeat three sentences after me. First: {SENTENCES[0]}")
    assert e.take("x", reading(embedding=(1.0,), person=None, score=None)) == f"Thanks. Next: {SENTENCES[1]}"
    assert e.take("x", reading(embedding=(2.0,), person=None, score=None)) == f"Thanks. Last one: {SENTENCES[2]}"
    assert prints.saved == []
    assert e.take("x", reading(embedding=(3.0,), mic="mic-b", person=None, score=None)) == "Thanks, Carrie. I'll know your voice now."
    assert prints.saved == [(7, "mic-b", [[1.0], [2.0], [3.0]], [3.0, 3.0, 3.0], "m")]
    assert store.made == ("Carrie", "wife")
    assert not e.active


def test_self_enrolment_saves_for_person_one():
    e, prints, _ = make(FakePrints(anchors=False))
    assert e.begin(parse_command("learn my voice"), reading(person=None, score=None)).startswith(
        "Okay. Please repeat")
    e.take("x", reading())
    e.take("x", reading())
    assert e.take("x", reading()) == "Thanks. I'll know your voice now."
    assert prints.saved[0][0] == 1


def test_short_reading_asks_again_and_saves_nothing_for_it():
    e, prints, _ = make()
    e.begin(parse_command("learn my voice"), reading())
    assert e.take("x", reading(seconds=1.2)) == (
        f"I didn't catch enough of that. Please say it again: {SENTENCES[0]}")
    assert e.take("x", reading(embedding=None)).startswith("I didn't catch enough")
    e.take("x", reading())
    e.take("x", reading())
    e.take("x", reading())
    assert len(prints.saved[0][2]) == 3


def test_cancel_saves_nothing():
    e, prints, _ = make()
    e.begin(parse_command("learn my voice"), reading())
    e.take("x", reading())
    assert e.take("Friday, never mind.", reading()) == "Okay, I've stopped."
    assert not e.active and prints.saved == []


def test_enrolment_lapses_after_120_seconds():
    clock = Clock()
    e, prints, _ = make(clock=clock)
    e.begin(parse_command("learn my voice"), reading())
    clock.now = 119
    assert e.active
    clock.now = 240
    assert not e.active and prints.saved == []


def test_save_failure_speaks_apology():
    e, _, _ = make(FakePrints(fail=True))
    e.begin(parse_command("learn my voice"), reading())
    e.take("x", reading())
    e.take("x", reading())
    assert e.take("x", reading()) == "Sorry, I couldn't save that. Please try again later."
    assert not e.active


def test_self_enrol_bootstrap_open_with_no_anchors():
    e, _, _ = make(FakePrints(anchors=False))
    assert e.begin(parse_command("learn my voice"), reading(person=None, score=None)).startswith("Okay.")


def test_impostor_cannot_replace_the_users_voice():
    e, _, _ = make()
    for m in (reading(person=3, score=0.9), reading(person=1, score=0.45)):
        assert e.begin(parse_command("learn my voice"), m) == (
            "I'm not sure that's you, so I won't change how I know your voice.")
        assert not e.active


def test_user_on_a_new_mic_needs_only_point_three():
    e, _, _ = make()
    assert e.begin(parse_command("learn my voice"), reading(mic="mic-new", score=0.35)).startswith("Okay.")
    e, _, _ = make()
    assert e.begin(parse_command("learn my voice"), reading(mic="mic-new", score=0.25)).startswith("I'm not sure")


def test_introducing_the_user_changes_nothing():
    e, prints, _ = make()
    assert e.begin(parse_command("this is Rick"), reading()) == "That's you. Say: Friday, learn my voice."
    assert not e.active


def test_introduce_resolving_to_person_one_saves_nothing():
    e, prints, store = make(FakePrints(name=None))
    store.find_or_create_person = lambda n, r: 1
    e.begin(parse_command("this is Ricky"), reading())
    e.take("x", reading(person=None, score=None))
    e.take("x", reading(person=None, score=None))
    assert e.take("x", reading(person=None, score=None)) == "That's you. Say: Friday, learn my voice."
    assert prints.saved == []


@pytest.mark.parametrize("text", ["learn my voice", "this is Carrie"])
def test_too_short_command_asks_again(text):
    e, _, _ = make()
    short = VoiceMatch("too_short", 0.8, "mic-a")
    assert e.begin(parse_command(text), short) == "Sorry, I didn't catch that. Please say it again."
    assert not e.active


@pytest.mark.parametrize("text", [
    "This is Python code, can you check it?", "This is JavaScript not Python.",
    "Meet Jaden at the bus stop.", "This is Mark's idea.", "This is Wednesday right?",
    "Say hi to Mom for me", "Friday, remember my voice is hoarse today",
    "Friday, learn my voice for the party"])
def test_ordinary_sentences_are_not_commands(text):
    assert parse_command(text) is None


def test_introduction_must_end_the_utterance():
    assert parse_command("Friday, this is my son Jaden.").name == "Jaden"
    assert parse_command("Meet Carrie.").name == "Carrie"
    assert parse_command("Say hi to Carrie").name == "Carrie"
    assert parse_command("Friday, learn my voice.").kind == "self"
    assert parse_command("Friday, learn my voice").kind == "self"


@pytest.mark.parametrize("person,named,expected", [
    (2, "Carrie", "Carrie"), (1, None, "you"), (3, "Sam", "Sam")])
def test_introduction_reading_from_someone_else_is_rejected(person, named, expected):
    e, prints, store = make()
    e.begin(parse_command("this is Jaden"), reading())
    other = VoiceMatch("scored", 3.0, "mic-a", best_person_id=person, best_name=named,
                       best_score=0.9, embedding=[1.0])
    assert e.take("x", other) == f"That sounded like {expected}. Please have Jaden read it."
    assert e.active
    # not counted: three good readings are still needed
    assert e.take("x", reading(person=None, score=None)) == f"Thanks. Next: {SENTENCES[1]}"
    e.take("x", reading(person=None, score=None))
    e.take("x", reading(person=None, score=None))
    assert len(prints.saved[0][2]) == 3


def test_introduction_reading_from_the_introduced_person_is_accepted():
    e, _, _ = make()
    e.begin(parse_command("this is Jaden"), reading())
    jaden = VoiceMatch("scored", 3.0, "mic-a", best_person_id=7, best_name="Jaden",
                       best_score=0.9, embedding=[1.0])
    assert e.take("x", jaden) == f"Thanks. Next: {SENTENCES[1]}"
