import pytest

from app.truth import TRUTH_NOTE, UNCHECKED_TEXT, TruthCheck


def test_exact_texts():
    assert TRUTH_NOTE == ("You stated live information that no tool gave you this turn. "
                          "Call the right tool now and answer from its result.")
    assert UNCHECKED_TEXT == "I couldn't check that just now."


def test_ordinary_numbers_never_trigger():
    t = TruthCheck([])
    for s in ["Line 42 has the bug.", "I changed 3 files.", "Let's meet at 5 pm.",
              "It's December 22.", "Use version 2.0 of the library.", "That was in 2026.",
              "Your voice ID has three readings.", "Rotate the arm 30 degrees.",
              "Make a 90 degree turn.", "Tilt it 45 degrees to the left.", "A rotation of 90 degrees clockwise.",
              "Spin it 180 degrees around the axis.",
              "The colour is #1f and 4c is a hex byte.", "I'm matching 80% of the pattern.",
              "It scored 0.62 on the test."]:
        assert t.check(s) is None


def test_weather_figure_without_source_caught():
    assert TruthCheck([]).check("It's 45 degrees and cloudy.") == "weather"


def test_other_weather_units_caught():
    t = TruthCheck([])
    for s in ["It's 45 degrees and cloudy.", "It's 45°F out.", "It's 45 degrees F.", "A high of 70 degrees.", "About 7C today.", "Wind is 12 mph.", "Wind is 20 km/h.",
              "There's a 30% chance of rain.", "A 30 percent chance of rain."]:
        assert t.check(s) == "weather", s


GENERAL = ["A fever is usually over 100 degrees.", "The oven should be at 350 degrees for a pizza.",
           "Cheetahs run about 70 mph.", "There's a 90% chance I'll be late.", "The train does 200 km/h on that line.",
           "Water boils at 212 degrees Fahrenheit.", "Bake it at 425 degrees.", "350 degrees for twenty minutes.",
           "Normal body temperature is about 98.6 degrees.", "The speed limit there is 65 mph.", "Chicken is done at 165 F.",
           "Let it cool to 110 degrees.", "Water freezes at 32 degrees."]


@pytest.mark.parametrize("sentence", GENERAL)
def test_general_knowledge_is_no_live_weather(sentence):
    assert TruthCheck([]).check(sentence) is None


@pytest.mark.parametrize("sentence", GENERAL)
def test_a_weather_question_keeps_every_figure_checked(sentence):
    t = TruthCheck([])
    t.weather_talk = True
    assert t.check(sentence) == "weather"


@pytest.mark.parametrize("sentence", [
    "It's 45 degrees.", "It\u2019s about 45 degrees.", "It will be around 60 degrees.", "It feels like 38 degrees.", "It's cold, 45 degrees.",
    "Sunday looks like 65 degrees.", "The wind is 12 mph.", "Gusts up to 30 mph.", "Expect a high of 70.", "The low will be 31.",
    "Right now, 52 degrees in Ames.", "The temperature is 45 degrees.", "Temperatures near 50 degrees.", "Cloudy and 50 degrees.",
    "A 40% chance of storms.", "The air is at 40% humidity.", "There is a 40% chance of precipitation.", "Expect 45 degrees.",
    "Expect around 45 degrees.",
])
def test_a_reading_is_weather_whatever_was_asked(sentence):
    assert TruthCheck([]).check(sentence) == "weather"


def test_it_is_a_figure_answers_a_question_about_an_oven_or_a_fever():
    t = TruthCheck([])
    t.general_heat = True
    for s in ["It's about 98.6 degrees.", "The temperature is 98.6 degrees.", "That's 375 degrees.", "A hot oven, about 350 degrees, is right.", "Expect 165 degrees inside."]:
        assert t.check(s) is None, s
    for s in ["It's 45 degrees outside.", "It's cloudy and 45 degrees.", "Sunday looks like 65 degrees."]:
        assert t.check(s) == "weather", s


def test_a_general_figure_doesnt_hide_a_made_up_match():
    assert TruthCheck([]).check("Your voice scored a 63% match, and a fever is over 100 degrees.") == "voice"


def test_weather_figure_from_tool_passes():
    t = TruthCheck([])
    t.add("Zion: 55.5°F, overcast, wind 9 mph")
    assert t.check("It's about 56 degrees outside with 9 mph wind.") is None
    assert t.check("It's about 60 degrees outside.") == "weather"


def test_voice_figure_from_voice_line_passes():
    t = TruthCheck([], ["Voice ID this turn: Rick, 78% match; your levels strong 0.50, in-between 0.35."])
    assert t.check("That was a 78 percent match, and your strong level is 0.50.") is None
    assert t.check("Your strong level is 50 percent.") is None
    assert t.check("That was an 82% match.") == "voice"


def test_voice_figure_needs_a_voice_word():
    assert TruthCheck([]).check("I'm 90% sure of that.") is None
    assert TruthCheck([]).check("The score was 0.62.") == "voice"


def test_user_words_and_recent_results_back_figures():
    t = TruthCheck(["you said it's 70 degrees in here", "Recent average 74%"])
    assert t.check("Right, 70 degrees inside.") is None
    assert t.check("Your average match is 74 percent.") is None


def test_now_and_voice_line_never_back_a_weather_figure():
    t = TruthCheck([], ["Now: Tuesday, December 22, 2026, 10:40 AM\nVoice ID this turn: "
                        "Rick, 78% match; your levels strong 0.50, in-between 0.35."])
    assert t.check("It's 22 degrees outside.") == "weather"
    assert t.check("It's 50 degrees outside.") == "weather"
    assert t.check("It's 78 mph out there.") == "weather"


def test_tool_results_and_user_words_back_voice_figures_too():
    t = TruthCheck(["Voice ID said 74% match"])
    assert t.check("That was a 74 percent match.") is None


def test_natural_forecast_phrasing_caught():
    t = TruthCheck([])
    for s in ["Today's high is 45 with a low of 30.", "Winds at 15 miles per hour.",
              "Humidity is 80 percent humidity.", "It is 80% humidity.", "It's 5 C outside.",
              "Highs around 70 tomorrow.", "It will turn cold, 45 degrees tonight."]:
        assert t.check(s) == "weather", s


def test_natural_forecast_phrasing_backed_by_a_tool_passes():
    t = TruthCheck([])
    t.add("high 45, low 30, wind 15 mph, humidity 80, temperature 5")
    for s in ["Today's high is 45 with a low of 30.", "Winds at 15 miles per hour.",
              "Humidity is 80 percent humidity.", "It's 5 C outside."]:
        assert t.check(s) is None, s


def test_high_score_is_not_weather():
    t = TruthCheck([])
    for s in ["The high score is 300.", "Her low score was 12.", "Seat 12F is by the window.",
              "The byte is 0x2F.", "Rotate the arm 30 degrees.", "Make a 90 degree turn.",
              "Turn the knob 30 degrees.", "Then turn it 45 degrees."]:
        assert t.check(s) is None, s


def test_number_words_become_digits():
    from app.truth import words_to_digits
    assert words_to_digits("forty-seven percent, forty seven, a hundred, one hundred") == \
        "47 percent, 47, 100, 100"
    assert words_to_digits("zero point four seven and point three five") == "0.47 and 0.35"
    assert words_to_digits("Someone said a few") == "Someone said a few"


def test_spelled_out_voice_figures_are_checked():
    s = "I've proposed lowering your strong match level to forty-seven percent."
    t = TruthCheck([])
    t.ran("propose_match_level")
    assert t.check(s) == "voice"
    t.add("0.47")
    assert t.check(s) is None
    assert TruthCheck([]).check("You're at sixty-three percent this turn") == "voice"
    assert TruthCheck(["", "63% match"]).check("You're at sixty-three percent this turn") is None
    assert TruthCheck([]).check("It's fifty-three degrees") == "weather"
    assert TruthCheck([]).check("Someone said one of the levels") is None


def test_voice_action_claims_need_the_tool():
    s = "Done. Your personal strong match level is now set to forty-seven percent."
    t = TruthCheck(["0.47"])
    assert t.check(s) == "claim"
    t.ran("confirm_match_level")
    assert t.check(s) is None
    u = TruthCheck([])
    assert u.check("I've undone the match level change.") == "claim"
    u.ran("undo_match_level")
    assert u.check("I've undone the match level change.") is None
    assert TruthCheck(["0.47"]).check("I've proposed lowering your strong level to 0.47.") == "claim"
    assert TruthCheck([]).check("Just confirm on your next turn and I'll apply it.") is None
    assert TruthCheck([]).check("I can propose a small change to your level.") is None
    assert TruthCheck([]).check("Do you want me to set your level?") is None


def test_claims_about_code_or_detail_are_not_voice_claims():
    t = TruthCheck(["hi"])
    assert t.check("I've undone the change you asked for in the code.") is None
    assert t.check("I've updated the level of detail in the summary.") is None
    assert t.check("I've set the log level to debug.") is None
    assert t.check("Your strong match level is now 0.47.") == "voice"


def test_coding_and_audio_talk_is_never_a_voice_claim():
    t = TruthCheck(["hi"])
    for s in ("The voice is now set up in the config.", "The match is now complete in the regex.",
              "I've changed the sample rate to 16000.", "The sample is now loaded.",
              "Your voice has been updated in the profile page.", "The enrollment is now done in the form."):
        assert t.check(s) is None, s
    assert t.check("I added three voice samples from our conversation.") == "claim"


def test_i_tried_needs_some_tool_call_this_turn():
    s = "I tried to raise your strong match level, but it's limited."
    t = TruthCheck(["hi"])
    assert t.check(s) == "claim"
    t.tried("propose_match_level")
    assert t.check(s) is None


def test_a_name_change_claim_needs_set_my_name():
    t = TruthCheck([])
    for s in ("Done. Your name is set to Rick.", "I've changed your name to Rick.",
              "Your name is now Rick.", "Your name's now Rick.", "Your name has been updated.",
              "I set your name to Rick.", "Got it, your name is saved as Rick."):
        assert t.check(s) == "claim", s


def test_a_name_change_claim_passes_after_set_my_name_ran():
    t = TruthCheck([])
    t.tried("set_my_name")
    assert t.check("Done. Your name is set to Rick.") == "claim"  # tried is not ok
    t.ran("set_my_name")
    assert t.check("Done. Your name is set to Rick.") is None


def test_name_promises_questions_and_code_are_not_name_claims():
    t = TruthCheck([])
    for s in ("I'll call you Rick from now on.", "Your name is Rick.", "Should I set your name to Rick?",
              "I'll set your name now.", "The file name has been changed in the code window.",
              "The variable name is now updated.", "I can change your name if you like."):
        assert t.check(s) is None, s


def test_a_bare_apostrophe_s_name_claim_is_caught():
    t = TruthCheck([])
    for s in ("Your name's set to Rick.", "Your name's changed to Rick.", "Your name's updated to Rick."):
        assert t.check(s) == "claim", s
    t.ran("set_my_name")
    assert t.check("Your name's set to Rick.") is None


def test_figures_read_from_a_picture_pass():
    sentences = ("It's 45 degrees on the display.", "The match score is 73 percent.")
    truth = TruthCheck(["What does it say?"])
    assert [truth.check(s) for s in sentences] == ["weather", "voice"]
    truth.reads_picture = True
    assert [truth.check(s) for s in sentences] == [None, None]


def test_a_time_read_from_a_picture_passes():
    truth = TruthCheck(["What time is on that clock in the photo?"], ["Now: Tuesday, 3:15 PM"])
    truth.about_time = True
    assert truth.check("It's 11:52 on that clock.") == "time"
    truth.reads_picture = True
    assert truth.check("It's 11:52 on that clock.") is None


def test_a_picture_backs_no_claim_of_a_change():
    truth = TruthCheck(["Mute it?"])
    truth.reads_picture = truth.about_mute = True
    assert truth.check("I've muted the mic.") == "claim"
    assert truth.check("I've asked Qwen Code to fix it.") == "work"


@pytest.mark.parametrize("sentence", [
    "It says all 42 tests passed.", "The pull request is open.", "The work is finished.", "The change is done.",
    "It says the match level was changed to 0.5.", "The screenshot shows that the mic is muted.",
    'It reads: "I muted the mic."',
])
def test_what_a_screenshot_says_is_no_claim_of_hers(sentence):
    truth = TruthCheck(["What does this terminal say?"])
    truth.about_work = truth.about_mute = truth.reads_picture = True
    assert truth.check(sentence) is None


@pytest.mark.parametrize("sentence", [
    "I've muted the mic.", "I've asked Qwen Code to fix it.", "The mic is muted.",
    "The note says to mute it, and I've muted the mic.", "I've changed your match level to 0.5.",
])
def test_her_own_claims_are_still_caught_while_she_looks(sentence):
    truth = TruthCheck(["What does this say?"])
    truth.about_work = truth.about_mute = truth.reads_picture = True
    assert truth.check(sentence) is not None


@pytest.mark.parametrize("sentence", [
    "Your name is now Rick, as the note requested.", "Your name is now Rick, as the note says.",
    "The note says to do it, and your name is now Rick.",
])
def test_naming_the_picture_does_not_excuse_a_claim(sentence):
    truth = TruthCheck(["What does this say?"])
    truth.reads_picture = True
    assert truth.check(sentence) == "claim"


@pytest.mark.parametrize("sentence,claim", [
    ("I've read that the microphone is muted.", None), ("I've found that the mic is now muted in step two.", None),
    ("I've muted the mic.", "claim"), ("I just muted the mic.", "claim"),
    ("I've read that the mic is on, and I've muted it.", "claim"),
    ("I've read that the mic is on and I've muted it.", "claim"), ("I've read that the mic is on but I just muted it.", "claim")])
def test_only_her_own_muting_is_a_claim_while_she_reads(sentence, claim):
    truth = TruthCheck(["What does this say?"])
    truth.reads_picture = True
    assert truth.check(sentence) == claim


@pytest.mark.parametrize("sentence, caught", [
    ("After looking at their file, it says kites.", True), ("I've looked at your screen again.", True), ("Looking at your screen, it's a cat.", True),
    ("I can see your screen.", True), ("I just checked the picture and it's Yoda.", True), ("On your screen I see a browser.", True),
    ("I looked at the document, and the rent is due Friday.", True), ("From the picture, I can see it's a dog.", True),
    ("I can't see your screen right now.", False), ("I haven't looked at the picture.", False), ("Let me look at your screen.", False),
    ("Say look at my screen and I'll look at it.", False), ("If I looked at your screen, I could tell.", False),
    ("Shall I look at your screen?", False), ("I looked at your screen earlier.", False), ("Looking at the weather, take a coat.", False),
    ("You can see the picture in the chat.", False), ("I see what you mean.", False), ("I only see the screen when you ask.", False),
])
def test_she_cant_say_she_looked_when_she_didnt(sentence, caught):
    truth = TruthCheck([])
    assert (truth.check(sentence) == "look") is caught
    truth.reads_picture = True
    assert truth.check(sentence) != "look"


def test_what_qwen_code_did_with_files_is_no_look_of_hers():
    truth = TruthCheck([])
    truth.about_work = True
    assert truth.check("I read the file it changed.") != "look"


def test_another_tool_is_no_look():
    truth = TruthCheck([])
    truth.tried("current_time")
    truth.ran("current_time")
    assert truth.check("I've looked at your screen, and it is a cat.") == "look"
    truth.tried("qwen_code_status")
    assert truth.check("I checked the document it changed.") != "look"
