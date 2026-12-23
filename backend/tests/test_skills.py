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
    "Bring my in-between level up to 40 percent.", "Set the match level to 51%.",
    "Raise my strong level.", "Can you lower the threshold a bit?",
    "Take my strong level down to 48.", "Change my match level.",
])
def test_level_change_requests_load_the_levels_skill(words):
    assert _names(words) == ["levels"]


@pytest.mark.parametrize("words", [
    "What's my strong level?", "What's the threshold?", "What percent is my match?",
    "Check my strong level.", "Can you verify my level?", "Verify my match level for me.",
])
def test_level_questions_load_no_skill(words):
    assert _names(words) == []


@pytest.mark.parametrize("words", [
    "What is my strong level set to?", "What's it set at?", "How did my strong level go?",
    "Can you check what my level is set to?", "Is my strong level set to 51?",
    "Friday, what is my match level set to?", "Hey Friday, how did my strong level go?",
    "Could you tell me what my strong level is set to?",
])
def test_level_questions_with_change_verbs_load_no_skill(words):
    assert _names(words) == []


@pytest.mark.parametrize("words", [
    "Can you set my strong level to 51%?", "Can you bring my strong level up to 51%?",
    "Friday, set my strong level to 51 percent.", "Could you raise my match level?",
    "Hey Friday, can you lower my strong level to 48?",
])
def test_polite_level_change_requests_still_load_the_levels_skill(words):
    assert _names(words) == ["levels"]


@pytest.mark.parametrize("words", ["Confirm", "Confirm.", "Yes.", "Okay, do it.", "Go ahead."])
def test_a_yes_while_a_level_proposal_waits_loads_the_levels_skill(words):
    assert [s.name for s in skills_for(words, None, proposal_waits=True)] == ["levels"]


def test_a_yes_with_no_proposal_waiting_loads_no_skill():
    assert _names("Yes.", "I can raise your strong level to 52 percent. Say confirm.") == []
    assert _names("Confirm.") == []


def test_undo_loads_the_levels_skill_only_while_a_change_is_undoable():
    assert [s.name for s in skills_for("Undo that.", None, undoable=True)] == ["levels"]
    assert [s.name for s in skills_for("Put it back.", None, undoable=True)] == ["levels"]
    assert _names("Undo that.") == []


@pytest.mark.parametrize("words", ["Okay, thanks.", "Thank you.", "Great.", "Sounds good."])
def test_ordinary_words_after_her_level_answer_load_no_skill(words):
    reply = "Your strong level is 52 percent and your in-between level is 35 percent."
    assert _names(words, reply) == []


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
