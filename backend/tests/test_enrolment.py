import pytest

from app.enrolment import CHECK_SENTENCE, SENTENCES, Enrolment, parse_command
from app.voiceid import VoiceMatch


class FakePrints:
    def __init__(self, anchors=True, name="Rick", fail=False):
        self.anchors, self.name, self.fail = anchors, name, fail
        self.mics = {"mic-a"}
        self.saved = []

    def has_anchors(self, person_id):
        return self.anchors

    def has_any_anchors(self):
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

    def set_family(self, person_id, family):
        self.family = (person_id, family)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def reading(seconds=3.0, embedding=(1.0,), mic="mic-a", person=1, score=0.9, strong=None,
            between=None):
    return VoiceMatch("scored", seconds, mic, best_person_id=person, best_score=score,
                      embedding=list(embedding) if embedding else None, strong_level=strong,
                      between_level=between)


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
    learned = []
    e.on_learned = learned.append
    assert e.take("x", reading(embedding=(3.0,), mic="mic-b", person=None, score=None)) == "Thanks, Carrie. I'll know your voice now."
    assert len(learned) == 1  # she can go on talking without calling her first
    assert prints.saved == [(7, "mic-b", [[1.0], [2.0], [3.0]], [3.0, 3.0, 3.0], "m")]
    assert store.made == ("Carrie", "wife")
    assert not e.active


def test_introduced_person_is_family():
    e, prints, store = make()
    e.begin(parse_command("this is my wife Carrie"), reading())
    e.take("x", reading(embedding=(1.0,), person=None, score=None))
    e.take("x", reading(embedding=(2.0,), person=None, score=None))
    e.take("x", reading(embedding=(3.0,), mic="mic-b", person=None, score=None))
    assert store.family == (7, True)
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
    for m in (reading(person=3, score=0.2), reading(person=1, score=0.45)):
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


SHORT = VoiceMatch("too_short", 0.8, "mic-a")
CHECK_PROMPT = f"To make sure it's you, please say: {CHECK_SENTENCE}"
CATCH_PROMPT = f"I didn't catch enough of that. Please say: {CHECK_SENTENCE}"
NOT_ADMIN = "Sorry, only Rick can introduce someone, and I'm not sure that's you."


def test_first_self_enrolment_starts_from_a_short_command():
    e, _, _ = make(FakePrints(anchors=False))
    assert e.begin(parse_command("learn my voice"), SHORT) == (
        f"Okay. Please repeat three sentences after me. First: {SENTENCES[0]}")
    assert e.active


def test_self_with_anchors_and_short_command_asks_for_a_check_sentence():
    e, prints, _ = make()
    assert e.begin(parse_command("learn my voice"), SHORT) == CHECK_PROMPT
    assert e.active
    assert e.take("x", reading(score=0.9)) == (
        f"Okay. Please repeat three sentences after me. First: {SENTENCES[0]}")
    e.take("x", reading(embedding=(1.0,)))
    e.take("x", reading(embedding=(2.0,)))
    assert e.take("x", reading(embedding=(3.0,))) == "Thanks. I'll know your voice now."
    assert prints.saved[0][2] == [[1.0], [2.0], [3.0]]


@pytest.mark.parametrize("person,score", [(3, 0.2), (1, 0.4)])
def test_self_check_turn_from_someone_else_is_refused(person, score):
    e, _, _ = make()
    e.begin(parse_command("learn my voice"), SHORT)
    assert e.take("x", reading(person=person, score=score)) == (
        "I'm not sure that's you, so I won't change how I know your voice.")
    assert not e.active


def test_introduce_with_short_command_asks_for_a_check_sentence():
    e, _, _ = make()
    assert e.begin(parse_command("this is Allie"), SHORT) == CHECK_PROMPT
    assert e.active
    assert e.take("x", reading(score=0.9)) == (
        f"Hi Allie. Please repeat three sentences after me. First: {SENTENCES[0]}")


def test_introduce_check_turn_not_the_admin_is_refused():
    e, _, _ = make()
    e.begin(parse_command("this is Allie"), SHORT)
    assert e.take("x", reading(person=3, score=0.9)) == NOT_ADMIN
    assert not e.active


def test_introduce_names_are_checked_before_the_check_sentence():
    e, _, _ = make(FakePrints(anchors=False))
    assert e.begin(parse_command("this is Allie"), SHORT) == (
        "I need to know your voice first. Say: Friday, learn my voice.")
    e, _, _ = make()
    assert e.begin(parse_command("this is Rick"), SHORT) == (
        "That's you. Say: Friday, learn my voice.")
    assert not e.active


def test_unscored_command_match_also_asks_for_a_check_sentence():
    e, _, _ = make()
    assert e.begin(parse_command("learn my voice"), reading(embedding=None)) == CHECK_PROMPT


def test_short_check_turn_asks_again_and_stays_checking():
    e, _, _ = make()
    e.begin(parse_command("learn my voice"), SHORT)
    assert e.take("x", reading(seconds=1.0)) == CATCH_PROMPT
    assert e.take("x", reading(embedding=None)) == CATCH_PROMPT
    assert e.take("x", SHORT) == CATCH_PROMPT
    assert e.active


def test_stop_and_lapse_end_checking():
    clock = Clock()
    e, _, _ = make(clock=clock)
    e.begin(parse_command("learn my voice"), SHORT)
    assert e.is_stop("never mind") and e.wants_draft_blocked("hello")
    assert e.take("never mind", reading()) == "Okay, I've stopped."
    assert not e.active
    e.begin(parse_command("learn my voice"), SHORT)
    clock.now = 240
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


def _redo(prints, match):
    e, _, _ = make(prints)
    reply = e.begin(parse_command("learn my voice"), match)
    return e, reply


def test_family_member_redoes_own_readings():
    prints = FakePrints()
    prints.mics = {"mic-a"}
    e, reply = _redo(prints, reading(person=2, score=0.46, strong=0.45))
    assert reply.startswith("Okay. Please repeat three sentences")
    e.take("x", reading(embedding=(1.0,), person=2))
    e.take("x", reading(embedding=(2.0,), person=2))
    assert e.take("x", reading(embedding=(3.0,), person=2)) == "Thanks. I'll know your voice now."
    assert prints.saved[0][0] == 2


def test_admin_new_mic_uses_new_mic_rule():
    _, reply = _redo(FakePrints(), reading(person=1, score=0.31, mic="laptop"))
    assert reply.startswith("Okay.")
    _, reply = _redo(FakePrints(), reading(person=1, score=0.29, mic="laptop"))
    assert reply == NOT_SURE


def test_family_member_on_a_new_mic_needs_their_own_in_between_level():
    _, reply = _redo(FakePrints(), reading(person=2, score=0.31, mic="laptop"))
    assert reply == NOT_SURE
    _, reply = _redo(FakePrints(), reading(person=2, score=0.36, mic="laptop"))
    assert reply.startswith("Okay.")
    _, reply = _redo(FakePrints(), reading(person=2, score=0.38, mic="laptop", between=0.40))
    assert reply == NOT_SURE
    _, reply = _redo(FakePrints(), reading(person=2, score=0.41, mic="laptop", between=0.40))
    assert reply.startswith("Okay.")


def test_unknown_voice_cannot_redo_when_people_enrolled():
    _, reply = _redo(FakePrints(), reading(person=2, score=0.20))
    assert reply == NOT_SURE


def test_own_strong_level_gates_a_redo():
    _, reply = _redo(FakePrints(), reading(person=2, score=0.47, strong=0.50))
    assert reply == NOT_SURE


def test_first_self_enrolment_unchanged():
    prints = FakePrints(anchors=False)
    e, reply = _redo(prints, reading(person=None, score=None))
    assert reply.startswith("Okay.")
    for n in (1.0, 2.0, 3.0):
        e.take("x", reading(embedding=(n,), person=None, score=None))
    assert prints.saved[0][0] == 1


NOT_SURE = "I'm not sure that's you, so I won't change how I know your voice."


def test_failed_family_flag_saves_no_prints():
    class FailingStore(FakeStore):
        def set_family(self, person_id, family):
            raise RuntimeError("db down")

    prints = FakePrints()
    e = Enrolment(prints, FailingStore(), Clock(), model=lambda: "m")
    e.begin(parse_command("this is my wife Carrie"), reading())
    e.take("x", reading(embedding=(1.0,), person=None, score=None))
    e.take("x", reading(embedding=(2.0,), person=None, score=None))
    assert e.take("x", reading(embedding=(3.0,), mic="mic-b", person=None, score=None)) \
        == "Sorry, I couldn't save that. Please try again later."
    assert prints.saved == [] and not e.active


def test_family_flag_is_set_before_the_prints():
    order = []

    class OrderPrints(FakePrints):
        def replace_anchors(self, *args):
            order.append("prints")

    class OrderStore(FakeStore):
        def set_family(self, person_id, family):
            order.append("family")

    e = Enrolment(OrderPrints(), OrderStore(), Clock(), model=lambda: "m")
    e.begin(parse_command("this is my wife Carrie"), reading())
    e.take("x", reading(embedding=(1.0,), person=None, score=None))
    e.take("x", reading(embedding=(2.0,), person=None, score=None))
    e.take("x", reading(embedding=(3.0,), mic="mic-b", person=None, score=None))
    assert order == ["family", "prints"]


# Three voices far apart from each other; the readings of one are close together.
MINE, MINE_AGAIN, SOMEONE_ELSE = (1.0, 0.1, 0.0), (1.0, 0.3, 0.1), (0.0, 0.1, 1.0)
START_OVER = f"That didn't sound like the same voice as before, so let's start again. First: {SENTENCES[0]}"


@pytest.mark.parametrize("person,score,strong", [(1, 0.05, None), (3, 0.9, None), (1, 0.55, 0.6)])
def test_another_voice_cannot_read_the_sentences_of_a_redo(person, score, strong):
    e, prints, _ = make()
    e.begin(parse_command("learn my voice"), reading(strong=strong))
    other = reading(person=person, score=score, strong=strong, embedding=SOMEONE_ELSE)
    for _ in range(4):
        assert e.take("x", other) == f"That didn't sound like you. Please say it again: {SENTENCES[0]}"
    assert prints.saved == [] and e.active
    for _ in range(3):
        e.take("x", reading(embedding=MINE, strong=strong))
    assert prints.saved[0][2] == [list(MINE)] * 3


def test_another_voice_at_the_last_sentence_of_a_redo_replaces_nothing():
    e, prints, _ = make()
    e.begin(parse_command("learn my voice"), reading())
    e.take("x", reading(embedding=MINE))
    e.take("x", reading(embedding=MINE_AGAIN))
    assert e.take("x", reading(score=0.1, embedding=SOMEONE_ELSE)) == (
        f"That didn't sound like you. Please say it again: {SENTENCES[2]}")
    assert prints.saved == []


def test_the_new_mic_level_holds_for_each_reading_too():
    e, prints, _ = make()
    e.begin(parse_command("learn my voice"), reading(mic="new", score=0.35))
    assert e.take("x", reading(mic="new", score=0.25)).startswith("That didn't sound like you.")
    for _ in range(3):
        e.take("x", reading(mic="new", score=0.31))
    assert len(prints.saved) == 1


@pytest.mark.parametrize("words", ["this is Carrie", "learn my voice"])
def test_readings_by_two_voices_start_over(words):
    # Nobody here has been scored: an introduction, and the very first enrolment.
    e, prints, _ = make(FakePrints(anchors=words != "learn my voice"))
    e.begin(parse_command(words), reading())
    e.take("x", reading(embedding=MINE, person=None, score=None))
    e.take("x", reading(embedding=MINE_AGAIN, person=None, score=None))
    assert e.take("x", reading(embedding=SOMEONE_ELSE, person=None, score=None)) == START_OVER
    assert prints.saved == [] and e.active
    for _ in range(3):
        e.take("x", reading(embedding=SOMEONE_ELSE, person=None, score=None))
    assert prints.saved[0][2] == [list(SOMEONE_ELSE)] * 3


def test_every_sentence_to_read_is_marked_on_screen():
    from app.enrolment import CHECK_SENTENCE, on_screen

    for sentence in (*SENTENCES, CHECK_SENTENCE):
        assert on_screen(f"Thanks. Next: {sentence}") == f"Thanks. Next: **({sentence})**"
    assert on_screen("Hi there. (Really.)") == "Hi there. (Really.)"


def test_she_speaks_the_plain_sentence():
    import asyncio
    import json

    from app.server import _speak_fixed

    class Socket:
        sent = []

        async def send_text(self, text):
            self.sent.append(json.loads(text))

        async def send_bytes(self, data):
            pass

    class Tts:
        said = []

        def speak(self, text):
            self.said.append(text)
            yield 16000, b"\0\0"

    asyncio.run(_speak_fixed(Socket(), Tts(), f"Thanks. Next: {SENTENCES[1]}"))
    assert Tts.said == [f"Thanks. Next: {SENTENCES[1]}"]
    assert Socket.sent[0]["text"] == f"Thanks. Next: **({SENTENCES[1]})**"
