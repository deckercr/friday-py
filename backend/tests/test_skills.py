import pytest

from app.skills import skill_lines, skills_for


def _names(transcript, last_reply=None):
    return [s.name for s in skills_for(transcript, last_reply)]


@pytest.mark.parametrize("words", [
    "Friday, call me Rick.", "My name is Rick.", "My name's Rick.", "Set my name to Rick.",
    "Can you change my name?", "What's your name for me?",
])
def test_name_requests_load_the_name_skill(words):
    assert _names(words) == ["name"]


def test_yes_after_her_name_offer_loads_the_name_skill():
    offer = ("You're right. It still says the primary user, not Rick. The name change didn't "
             "take effect. Want me to try setting it again?")
    assert _names("Yes. Yes.", offer) == ["name"]
    assert _names("Yes.", "Want me to set your name to Rick?") == ["name"]


@pytest.mark.parametrize("words", [
    "What's my strong level?", "Bring my in-between level up to 40 percent.",
    "What's the threshold?", "What percent is my match?", "Set the match level to 51%.",
])
def test_level_talk_loads_the_levels_skill(words):
    assert _names(words) == ["levels"]


def test_yes_after_a_level_proposal_loads_the_levels_skill():
    assert _names("Yes.", "I can raise your strong level to 52 percent. Say confirm.") == ["levels"]


def test_her_match_percentage_alone_loads_no_skill():
    assert _names("Okay, thanks.", "It says you, the primary user, with a 74 percent match.") == []


@pytest.mark.parametrize("words", [
    "Remove the guest.", "Delete that person.", "Can you remove someone for me?",
    "Remove him.",
])
def test_removal_requests_load_the_removal_skill(words):
    assert _names(words) == ["removal"]


@pytest.mark.parametrize("words", [
    "Learn my voice.", "Can you enroll Allie?", "Let me redo my reading.",
    "I want to introduce my daughter.", "Add a voice sample.",
])
def test_enrolment_requests_load_the_enrolment_skill(words):
    assert _names(words) == ["enrolment"]


@pytest.mark.parametrize("words,reply", [
    ("What's the weather like?", "It's sunny."),
    ("Write me a Python function that adds two numbers.", None),
    ("What time is it?", "It's 11:30."),
    ("Who's talking right now?", None),
    ("Thanks Friday.", "You're welcome, Rick."),
])
def test_ordinary_chat_loads_no_skill(words, reply):
    assert _names(words, reply) == []


def test_skill_lines_are_prefixed():
    lines = skill_lines(skills_for("Call me Rick.", None))
    assert lines.startswith("Skill: changing the speaker's name.")
    assert "set_my_name" in lines
