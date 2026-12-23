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
