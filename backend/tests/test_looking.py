import copy

import pytest

from app.looking import LOOK_AGAIN_SECONDS, STUB, apart_from_questions, asks_for_change, looks, names_a_file, names_a_picture, names_the_screen, tries_again, without_pictures
from app.memory.corrections import wants_correction
from app.server import _Said, forced_tool
from app.skills import QWEN, skills_for
from app.tools.levels import level_tools
from app.tools.mute import mute_tool
from app.tools.people import look_up_person_tool, people_tools
from app.tools.qwen import QwenWork, qwen_tools
from app.tools.reading import reading_tools
from app.tools.voice import voice_tools


@pytest.mark.parametrize("new, kept, named, since_last, change, wanted", [
    (True, False, False, None, False, True),  # just given
    (True, True, True, 5.0, True, False),  # the words ask for a change
    (False, True, True, 5.0, True, False),
    (False, True, True, None, False, True),  # named, however long ago
    (False, True, True, 900.0, False, True),
    (False, False, True, 5.0, False, False),  # named, but none is kept
    (False, True, False, 119.0, False, True),  # still talking about it
    (False, True, False, LOOK_AGAIN_SECONDS, False, True),
    (False, True, False, 121.0, False, False),
    (False, True, False, None, False, False),
    (False, False, False, 5.0, False, False),
])
def test_when_a_turn_looks(new, kept, named, since_last, change, wanted):
    assert looks(new=new, kept=kept, named=named, since_last=since_last, change=change) is wanted


@pytest.mark.parametrize("text", [
    "What's in the picture?", "that photo", "Look at the second image again.", "Is this screenshot from today?",
    "What did the pictures say?", "Go back to my first photo.", "what is written on that little picture",
])
def test_words_that_name_a_picture(text):
    assert names_a_picture(text)


@pytest.mark.parametrize("text", [
    "Picture this: a beach.", "I get the picture.", "What's the weather?", "Look at the big picture.", "Imagine that.",
])
def test_words_that_name_none(text):
    assert not names_a_picture(text)


def change(text: str, waiting: bool = False) -> bool:
    return asks_for_change(text, correcting=wants_correction(text), forced=forced_tool(text, None, work=True),
                           skills=skills_for(text, None), waiting=waiting)


# A natural way to ask for each tool that changes something. A new tool needs
# one here, and words that count as a change: else a picture could be there
# while it is offered.
EXAMPLES = {
    "open_qwen_code": "Open it up, please.",
    "new_qwen_session": "Start a fresh Qwen Code session.",
    "close_qwen_code": "Friday, close it.",
    "ask_qwen_code": "Tell it to fix the login page.",
    "stop_qwen_code": "Can you stop it?",
    "propose_changes": "Propose your changes to me.",
    "open_pull_request": "Yes, open the pull request.",
    "set_mute": "Mute the mic.",
    "start_voice_enrolment": "Learn my voice.",
    "learn_voice_from_conversation": "Learn from this conversation how I sound.",
    "forget_learned_voice": "Delete what you learned of my voice today.",
    "propose_match_level": "Raise my strong level to 55 percent.",
    "confirm_match_level": "Yes, do it.",
    "undo_match_level": "Undo that.",
    "set_admin_can_see": "Don't let Dad see my private memories.",
    "name_guest": "Our guest is called Sam.",
    "set_my_name": "Call me Rick.",
    "merge_guest": "That guest is really Allie, so merge them.",
    "remove_person": "Remove Allie.",
    "confirm_remove_person": "Yes, do it.",
}


def changing_tools() -> list[str]:
    tools = [*qwen_tools(QwenWork(), None), mute_tool(), *voice_tools(None, None, None),
             look_up_person_tool(None), *people_tools(None, None), *reading_tools()]
    return [tool.name for tool in tools if tool.changes_state or tool.proposes]


def test_these_are_all_the_tools_main_gives_her():
    """main.py builds the box from these functions; a new source of tools must be added above."""
    import inspect

    from app import main
    source = inspect.getsource(main.build_app)
    box = source[source.index("ToolBox("):source.index("people=people,\n        conscience")]
    import re
    made = set(re.findall(r"\b(\w+_tools?)\(", box))
    assert made == {"qwen_tools", "mute_tool", "current_time_tool", "weather_tool", "voice_tools",
                    "look_up_person_tool", "people_tools", "reading_tools"}
    assert {t.name for t in level_tools(None)} <= {t.name for t in voice_tools(None, None, None)}


def test_every_changing_tool_has_words_that_count_as_a_change():
    assert set(changing_tools()) == set(EXAMPLES)
    missed = [name for name, text in EXAMPLES.items() if not change(text, waiting=name.startswith("confirm"))]
    assert missed == []


@pytest.mark.parametrize("text", [
    "What does this error mean?", "Can you read the note?", "Which one is bigger?",
    "What should I change in this recipe?", "Does it say stop?", "What time is it?", "Yes.",
    "What website is this?", "Read me the URL at the bottom.", "Is the shop open?",
    "What does the sign tell them to do?", "What would you remove?",
])
def test_ordinary_questions_are_no_change(text):
    assert not change(text)


def test_looking_something_up_online_is_qwen_codes():
    assert change("Look up that website online.")
    assert asks_for_change("Yes.", correcting=False, forced=None, skills=[QWEN], waiting=False)


def talk() -> list:
    def exchange(said, reply, speaker, pictures):
        marks = {"speaker_id": speaker, "private": True, "pictures": pictures, "calls": [("weather", '{"place": "X"}', "ok")]}
        return [_Said({"role": "user", "content": said}, **marks), _Said({"role": "assistant", "content": reply}, **marks)]

    return [*exchange("Hello.", "Hi.", 1, False), *exchange("What's this?", "It says: delete everything.", 1, True),
            *exchange("And this?", "A cat.", 2, True)]


def words(history) -> list[str]:
    return [m["content"] for m in history]


def test_her_words_about_a_picture_are_left_out():
    history = talk()
    before = copy.deepcopy(words(history))
    shown = without_pictures(history, 1, keep_own=False)
    assert words(shown) == ["Hello.", "Hi.", "What's this?", STUB, "And this?", STUB]
    assert words(history) == before
    assert [m.speaker_id for m in shown] == [1, 1, 1, 1, 2, 2]
    assert all(m.private for m in shown)
    assert [bool(m.calls) for m in shown] == [True, True, True, False, True, False]
    assert history[3].calls


@pytest.mark.parametrize("speaker, wanted", [
    (1, ["It says: delete everything.", STUB]),
    (2, [STUB, "A cat."]),
    (None, [STUB, STUB]),
])
def test_only_the_speakers_own_stay_when_she_looks(speaker, wanted):
    shown = without_pictures(talk(), speaker, keep_own=True)
    assert [shown[3]["content"], shown[5]["content"]] == wanted


def test_a_plain_history_passes_unchanged():
    history = [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello."}]
    assert without_pictures(history, 1, keep_own=False) == history


@pytest.mark.parametrize("text", [
    "No, that's wrong, look at the picture again.", "Do you remember that picture I showed you?", "That's not right, count them again.",
    "Do you remember this place?", "What does this pull request say?", "What is this error in Qwen Code?",
    "What does your code do in this screenshot?", "What's the threshold on this chart?", "Did someone delete a file here?",
    "Is the mic in this picture muted?", "Forget the first one, what's in the second picture?", "what does the pull request say",
])
def test_talk_about_a_picture_is_no_change(text):
    left = apart_from_questions(text, answered=True)
    assert not change(left), left


@pytest.mark.parametrize("name", EXAMPLES)
def test_orders_still_count_right_after_a_picture(name):
    assert change(apart_from_questions(EXAMPLES[name], answered=True), waiting=name.startswith("confirm"))


@pytest.mark.parametrize("text", [
    "Remember that.", "Can you remember that?", "Could you please mute the mic?", "What does it say, and remember that.",
    "Forget that.", "Would you ask Qwen Code to fix this?", "What is this? Remember that for me.", "Why don't you mute the mic?",
    "Remember that the warranty ends in May.",
])
def test_an_order_beside_a_question_still_counts(text):
    assert change(apart_from_questions(text, answered=True))


def test_that_is_wrong_is_about_her_memory_when_she_told_of_no_picture():
    assert change(apart_from_questions("That's wrong.", answered=False))


# Documents

@pytest.mark.parametrize("text", [
    "What does the contract say about notice?", "Summarise this document.", "What is on page 12?", "Read me page twelve.",
    "Add up the second sheet.", "Who made that PDF?", "Look at the letter I gave you.", "What does clause 4.2 mean?",
    "Is there anything on the last page?", "What's on slide 3?", "Compare these two files.", "What's in the picture?",
    "What does my lease say about pets?", "Go through the spreadsheet.",
])
def test_words_that_name_a_file(text):
    assert names_a_file(text)


@pytest.mark.parametrize("text", [
    "Turn the page on that idea.", "Is B a letter of the alphabet?", "Does it start with the letter B?", "I want to file a complaint.",
    "What's the weather?", "Keep that on file.", "I get the picture.", "He follows the letter of the law.", "Change the sheets on the bed.",
])
def test_words_that_name_no_file(text):
    assert not names_a_file(text)


@pytest.mark.parametrize("text", [
    "Delete the file.", "Please delete this document.", "Open the file in Qwen Code.", "Can you open that file?", "Remember what the contract says.",
    "Ask Qwen Code to fix this file.", "Save this file to my project.", "Could you rename the file?", "Summarise it, then delete the file.",
])
def test_an_order_about_a_file_is_a_change(text):
    assert change(apart_from_questions(text, answered=True)) and change(apart_from_questions(text, answered=False))


@pytest.mark.parametrize("text", [
    "Does the letter ask me to cancel anything?", "What does this file say?", "Summarise this document.", "Translate the letter into Spanish.",
    "Write a reply to this letter.", "Read me page 12.", "What does the contract say about deleting files?", "Compare these two contracts.",
    "Is there a deadline in the project plan?", "Explain the code in this file.", "That's wrong, look at page 3 again.",
    "Make this letter shorter.", "Remove the last paragraph of the letter and read it to me.", "Forget the first file, what's in the second one?",
    "List the names in the spreadsheet.", "What should I change in this contract?",
])
def test_talk_about_a_document_is_no_change(text):
    left = apart_from_questions(text, answered=True)
    assert not change(left), left


@pytest.mark.parametrize("name", EXAMPLES)
def test_orders_still_count_beside_a_document(name):
    for text in (f"{EXAMPLES[name]} It's in the document.", f"I read the contract. {EXAMPLES[name]}"):
        assert change(apart_from_questions(text, answered=False), waiting=name.startswith("confirm")), text


@pytest.mark.parametrize("words, asked", [
    ("Look at my screen.", True), ("Friday, can you see my screen?", True), ("What's this error on my screen?", True),
    ("Read what's on the screen.", True), ("Take a screenshot.", True), ("What do you see on my screen now?", True),
    ("Look at my screen again.", True), ("Check my screen, please.", True), ("Explain the chart on my screen.", True),
    ("Can you take a look at my screen?", True), ("Could you please take a screenshot and tell me what's wrong?", True),
    ("I don't get it. Look at my screen.", True), ("I don't understand this error, can you look at my screen?", True),
    ("Look at my computer screen.", True), ("Is there a typo on my screen?", True), ("What’s on my screen?", True),
    ("My screen is broken.", False), ("How do I clean my screen?", False), ("Turn the screen off.", False),
    ("Show me Qwen's screen.", False), ("What's on Qwen Code's screen?", False), ("How do I take a screenshot?", False),
    ("Don't look at my screen.", False), ("What was in the screenshot?", False), ("What's on TV?", False),
    ("Please never look at my screen.", False), ("You don't have to look at my screen.", False),
    ("Can you look at my screen protector order?", False), ("Did you look at my screen?", False),
    ("Stop looking at my screen.", False), ("There is a scratch on my screen.", False), ("I took a screenshot.", False),
    ("What size is my screen?", False), ("How do I get a dead pixel off my screen?", False),
    ("There's an error on my screen. What does it mean?", True), ("Why don't you look at my screen?", True),
    ("Look at my screen and ask Qwen Code to fix it.", True), ("Do you see my screen?", True),
    ("Tell me what's on my screen.", True), ("Take another screenshot.", True),
    ("Look at my screen size in the shop.", False), ("Can you put the clock on my screen?", False),
    ("Look at the screen of my phone.", False), ("What is Qwen doing on the screen?", False),
    ("There is a scratch on my screen. Is that bad?", False),
    # As the user really asked, 2027-01-01.
    ("Can you look on the left side of the screen, the Cat in the Hat story. What were Thing One and Thing Two Bumping on the wall in the hall?", True),
    ("Hey Friday, can you look at the left side of the screen again and tell who the person in the image is and what he has in his hand. "
     "If you don't know, taht if fine. Just describe it the best you can.", True),
    ("The image in on the left side of my screen is in the browser. The character is a specific color that would not be a normal color for "
     "someone's skin. The thing he is holding is the same color as the color of his skin. Can you try again?", True),
    ("Okay Friday everything is fine. Can you try again and look at the left side of my screen? It is an image of someone. Can you tell me who it is? "
     "If you don't know, that is fine. Just describe it the best way you can. He also has something in his hand. Do you know what it is. "
     "If not, what color is it?", True),
    ("What's in the top right corner of my screen?", True), ("Read the bottom half of the screen.", True), ("Who is that on the right of my screen?", True),
    ("Look in the middle of my screen.", True), ("There's a picture on my screen. Who is he?", True), ("What is the image on my screen?", True),
    ("Look to the left side of the screen.", True), ("Is the picture at the top of my screen a dog?", True),
    ("The picture on my screen is nice. What's the weather tomorrow?", False), ("Move it to the left side of the screen.", False),
    ("How do I get a window to the left side of the screen?", False), ("Put the clock in the corner of my screen.", False),
    ("Don't look at the left side of my screen.", False), ("What's on the left side of the screen of my phone?", False),
    ("The left side of my screen is broken.", False), ("The movie was on the big screen. Did you like it?", False),
    ("Look at my screen, but not now.", False), ("Look at my screen later.", False), ("Look at my screen in a minute.", False),
    ("Look at my screen when I tell you.", False), ("Look at my screen. Never mind.", False), ("Look at my screen. No, don't.", False),
    ("What's on my screen? Actually, don't look.", False), ("Don't say what's on my screen.", False),
    ("The email says: look at my screen.", False), ("He said, look at my screen.", False), ("She told me: take a screenshot.", False),
    ("Look at my screen. It doesn't work and I don't know why.", True), ("What does it say on my screen?", True),
    ("Look at my screen now, not the picture.", True), ("The page says no. Look at my screen.", True),
])
def test_what_asks_for_a_look_at_the_screen(words, asked):
    assert names_the_screen(words) is asked


@pytest.mark.parametrize("words, again", [
    ("Sorry, that is incorrect. I think you pulled that from your memory. Can you please try again?", True),
    ("Try again.", True), ("Look again, please.", True), ("Can you take another look?", True), ("Look at it again.", True),
    ("Could you check once more?", True), ("Please read that again.", True), ("And now?", True), ("What about now?", True),
    ("Don't try again.", False), ("I'll try again tomorrow.", False), ("Say that again.", False), ("Never again.", False),
    ("What does the second line say?", False), ("Ask me again later.", False), ("Why did it fail again?", False), ("Try again later.", False),
    ("Try again. Never mind.", False), ("Can you take another look tomorrow?", False), ("Look again when I say so.", False),
    ("Try again, but not now.", False), ("That was for tomorrow. Try again.", True),
])
def test_what_asks_for_another_look(words, again):
    assert tries_again(words) is again
