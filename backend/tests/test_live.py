from datetime import datetime, timezone

import pytest

from app.live import asks_live, without_live
from app.memory.recall import RecallResult
from app.memory.store import Exchange, Fact
from app.skills import LIVE, skills_for
from app.truth import TruthCheck

NOW = "Now: Monday, December 28, 2026, 11:52 AM (CST)."


@pytest.mark.parametrize("text", ["What is the weather?", "Will it rain tomorrow?", "How hot is it?", "Do I need an umbrella?",
                                  "What time is it?", "What's the date?", "What day is it?", "How well does my voice match?",
                                  "Is it cold outside?", "What's my strong level?"])
def test_live_questions(text):
    assert asks_live(text)


@pytest.mark.parametrize("text", ["What time is my dentist appointment?", "What time does the shop open?", "What is the date of the party?",
                                  "I like rainy days.", "What day is my birthday?", "Open the window.", "", None])
def test_other_questions(text):
    assert not asks_live(text)


def fact(text):
    return Fact(id=1, text=text, owner_layer="person", core=False, similarity=0.9)


def exchange(said):
    return Exchange(1, datetime.now(timezone.utc), said, "It's 58 and sunny.", 0.9)


def test_old_live_answers_never_come_back():
    core = [fact("I am Friday.")]
    kept = without_live(RecallResult(
        core=core, facts=[fact("Rick likes rainy weather."), fact("The weather in Ames was 58 degrees."), fact("Rick's match score was 71%.")],
        snippets=[exchange("What's the weather?"), exchange("What time is it?"), exchange("Tell me about Mars.")]))
    assert kept.core == core
    assert [f.text for f in kept.facts] == ["Rick likes rainy weather."]
    assert [s.user_text for s in kept.snippets] == ["Tell me about Mars."]


def truth(*sources, weather=False, time=False):
    t = TruthCheck(list(sources), [NOW])
    t.about_weather, t.about_time = weather, time
    return t


@pytest.mark.parametrize("text", ["It's sunny out there.", "Looks like rain this afternoon.", "Clear skies all day."])
def test_weather_without_a_figure_needs_a_source_too(text):
    assert truth("how is it outside", weather=True).check(text) == "weather"
    assert truth("Ames now: 41°F, light rain", weather=True).check(text) is None
    assert truth("tell me a story").check(text) is None
    looked = truth("how is it outside", weather=True)
    looked.ran("weather")
    assert looked.check(text) is None


@pytest.mark.parametrize("text", ["Let me check if it's raining.", "I couldn't check whether it's raining.", "Is it raining where you are?"])
def test_not_a_weather_claim(text):
    assert truth("weather?", weather=True).check(text) is None


@pytest.mark.parametrize("text,kind", [
    ("It's 11:52.", None), ("It's eleven fifty-two.", None), ("It's 3:15 in the afternoon.", "time"), ("It's three fifteen.", "time"),
    ("It's Monday, December 28th.", None), ("It's Wednesday.", "time"), ("Today is Monday, and tomorrow is Tuesday.", None),
])
def test_the_time_must_be_the_real_one(text, kind):
    assert truth("what time is it", time=True).check(text) == kind
    assert truth("when is lunch").check(text) is None


def test_weather_questions_load_the_skill():
    assert LIVE in skills_for("Will it rain today?", None)
    assert LIVE not in skills_for("Thanks!", "It's 41 with light rain.")
