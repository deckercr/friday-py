import pytest

from app.skills import PLAN, QWEN, TROUBLE, skill_lines, skills_for, talk_skills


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
    "can you check and make sure that the strong level is actually 50%",
])
def test_level_questions_load_the_levels_skill(words):
    assert _names(words) == ["levels"]


@pytest.mark.parametrize("words", [
    "What is my strong level set to?", "How did my strong level go?",
    "Can you check what my level is set to?", "Is my strong level set to 51?",
    "Friday, what is my match level set to?", "Hey Friday, how did my strong level go?",
    "Could you tell me what my strong level is set to?",
])
def test_level_questions_with_change_verbs_load_the_levels_skill(words):
    assert _names(words) == ["levels"]


def test_a_question_with_no_level_in_it_loads_no_skill():
    assert _names("What's it set at?") == []


def test_the_levels_how_to_says_not_to_propose_for_a_check():
    lines = skill_lines(skills_for("Check my strong level.", None))
    assert "never propose a change unless they asked for one" in lines
    assert "voice_id_status" in lines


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
    ("Write me a Python function that adds two numbers.", None),
    ("What time is it?", "It's 11:30."),
    ("Thanks Friday.", "You're welcome, Rick."),
    ("Who is the president of France?", None),
    ("Make sure the lights are off.", None),
    ("I'm going to bed.", "Your name is Rick, and you're talking now."),
])
def test_ordinary_chat_loads_no_skill(words, reply):
    assert _names(words, reply) == []


@pytest.mark.parametrize("words", [
    "Who's talking right now?", "Who is speaking?", "Who am I?", "Who do you think I am?",
    "What's my name?", "What is my name?", "What name do you have for me?",
    "Can you check my name?", "verify that it actually says that I'm Rick and not the primary user?",
    "Does it say Rick?", "Does it still show the primary user?", "Make sure that I'm Rick.",
])
def test_who_is_talking_questions_load_the_identity_skill(words):
    assert _names(words) == ["identity"]


def test_checking_a_name_loads_no_name_change():
    assert _names("Can you verify my name is Rick?") == ["identity"]
    assert _names("My name is Rick.") == ["name"]


def test_her_reply_never_loads_the_identity_skill():
    assert _names("Okay.", "It says the primary user. Who is talking now?") == []


def test_identity_how_to_says_to_call_who_is_talking():
    lines = skill_lines(skills_for("Who am I?", None))
    assert "who_is_talking" in lines and "names can change" in lines


def test_skill_lines_are_prefixed():
    lines = skill_lines(skills_for("Call me Rick.", None))
    assert lines.startswith("Skill: changing the speaker's name.")
    assert "set_my_name" in lines


@pytest.mark.parametrize("words,skill", [
    ("My laptop keeps disconnecting from the Wi-Fi.", TROUBLE), ("The dryer stopped heating.", TROUBLE),
    ("Can you help me figure out why my car won't start?", TROUBLE), ("The printer isn't printing.", TROUBLE), ("My phone won't charge.", TROUBLE),
    ("Help me plan a birthday party.", PLAN), ("I'm thinking about building a small NAS.", PLAN), ("I can't decide between them.", PLAN),
    ("Give me ideas for dinner.", PLAN), ("Should we get a dog or a cat?", PLAN),
])
def test_a_problem_and_a_plan_get_their_way_of_talking(words, skill):
    assert talk_skills(words, []) == [skill] and skills_for(words, None) == []


@pytest.mark.parametrize("words", [
    "What time is it?", "What's the weather tomorrow?", "Tell me a story.", "I won't be home tonight.", "It's not working day today.",
    "That sounds like a good idea.", "What do you think about dogs?", "Thanks, that worked.", "I'm not working tomorrow.", "Right now I'm doing some troubleshooting.", "I'm thinking about you.", "What's the plan?",
])
def test_ordinary_talk_gets_neither(words):
    assert talk_skills(words, []) == []


def test_it_goes_on_while_she_is_asking():
    start = ("My car won't start.", "Does it click? That would tell us.")
    assert talk_skills("It just clicks.", [start]) == [TROUBLE]
    assert talk_skills("Yes, dim.", [start, ("It just clicks.", "Are the lights dim?")]) == [TROUBLE]
    over = [start, ("It just clicks.", "It's the battery. Charge it.")]
    assert talk_skills("Thanks.", over) == [] and talk_skills("It's charged now.", over) == [TROUBLE]
    assert talk_skills("Who won the game?", [*over, ("Okay.", "Good luck."), ("Hi.", "Hello.")]) == []
    assert talk_skills("It blows fine.", [("The dryer stopped heating.", "Check if the vent outside is clear. If so, it's the element.")]) == [TROUBLE]
    assert talk_skills("Okay, thanks.", [start]) == []
    assert talk_skills("Blue.", [("Tell me a joke.", "Which kind?")]) == []
    assert talk_skills("Help me plan a trip.", [start]) == [PLAN]


def test_the_answer_about_a_job_still_belongs_to_it():
    asked = ("Get Qwen Code to fix the weather thing.", "What should it do instead?")
    assert talk_skills("Say the wind in miles.", [asked]) == [QWEN]
    assert talk_skills("Thanks.", [(asked[0], "It's on it. A note will appear in the chat.")]) == []
    assert talk_skills("What time is it?", [("Open Qwen Code.", "It's open. Anything else?")]) == []


@pytest.mark.parametrize("job", ["Qwen Code, fix the weather thing.", "Qwen Code should fix the weather thing.", "Ask Qwen Code to fix the app."])
def test_a_job_is_known_in_either_order_and_keeps_its_answer(job):
    asked = [(job, "What is going wrong?")]
    assert talk_skills("Say the wind in miles.", asked) == [QWEN]
    assert talk_skills("It keeps crashing when I sign in.", asked) == [QWEN]
    assert talk_skills("Never mind, my car won't start.", asked) == [TROUBLE]
    assert talk_skills("Help me plan a trip.", asked) == [PLAN]
    assert talk_skills("Thanks.", asked) == []


def test_thanks_ends_what_came_before():
    car, trip = ("My car won't start.", "Does it click?"), ("Help me plan a trip.", "Where to?")
    for bye in (("Thanks.", "Anytime."), ("Okay, thank you.", "Anytime. Anything else?")):
        for start in (car, trip):
            assert talk_skills("Tell me a joke.", [start, bye]) == []
            assert talk_skills("My phone won't charge.", [start, bye]) == [TROUBLE]
    assert talk_skills("To Rome.", [car, ("Thanks. Now help me plan a trip.", "Where to?")]) == [PLAN]
    assert talk_skills("Thanks, but the printer won't print.", [car]) == [TROUBLE]


@pytest.mark.parametrize("asked", ["What about my son?", "Can you tell me who my daughter is?", "Do you remember my wife's name", "How old is my oldest brother?"])
def test_a_question_about_family_loads_people(asked):
    assert [s.name for s in skills_for(asked, None)] == ["people"]


@pytest.mark.parametrize("said", ["My son is home.", "I made dinner with my wife tonight.", "What time is it?", "What's my voice match?"])
def test_other_talk_does_not_load_people(said):
    assert "people" not in [s.name for s in skills_for(said, "Your son's name is Sam. Anything else?")]


def test_she_knows_the_review_plan_is_there_and_passes_a_section_on():
    # Asked to "disprove section one" she wanted to know which plan: she can't see her own box.
    line = skill_lines([QWEN])
    assert "review plan" in line and "without asking which" in line and "means disprove" in line
    assert skills_for("Ask Qwen Code to do the second pass on section one.", "") == [QWEN]
