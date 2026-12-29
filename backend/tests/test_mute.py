import json

import pytest
from fastapi.testclient import TestClient

from app.llm import ToolCall
from app.server import create_app, forced_tool, mute_intent
from app.skills import skills_for
from app.tools import Tool, ToolBox, ToolContext
from app.tools.mute import mute_tool
from app.truth import TruthCheck
from tests.test_server import FakeStt, FakeTts, ScriptedToolLlm, _read_turn, _texts_of, _type

ORDERS = ["Mute your voice.", "Friday, mute the mic.", "mute both", "Unmute yourself.", "Turn your mic back on.",
          "Can you mute your voice, please?", "Turn off the microphone", "Mute your voice and the mic.", "Mute.",
          "Un-mute the mic", "Mute both of them", "Switch your voice off", "It's late, so mute your voice", "unmute"]
NOT_ORDERS = ["Be quiet.", "Stop talking.", "Mute the TV.", "Are you muted?", "Don't mute the mic.", "Is the mic on?",
              "Why did you mute your voice?", "Should I mute the mic?", "How do I mute the mic on my phone?",
              "Mute both TVs", "Turn off the lights", "Your voice is nice", "Mute the mic on the TV", "He is a deaf mute"]


@pytest.mark.parametrize("text", ORDERS)
def test_a_plain_order_forces_the_tool(text):
    assert mute_intent(text) == "set_mute"
    assert forced_tool(text, None) == "set_mute"


@pytest.mark.parametrize("text", NOT_ORDERS)
def test_other_words_force_nothing(text):
    assert mute_intent(text) is None


def test_the_skill_loads_for_mutes_only():
    for text in ORDERS + ["Are you muted?"]:
        assert "muting" in [s.name for s in skills_for(text, None)], text
    for text in ("Mute the TV.", "Be quiet.", "What's the weather?"):
        assert "muting" not in [s.name for s in skills_for(text, None)], text
    # A yes to her own offer, but not every turn after a mute.
    assert "muting" in [s.name for s in skills_for("Yes please.", "Do you want me to mute the mic?")]
    assert "muting" not in [s.name for s in skills_for("Thanks.", "My voice is muted now.")]


def _run(args, allowed=True):
    told = []
    ctx = ToolContext(typed=True, mute=lambda what, muted: told.append((what, muted)), may_write=lambda: allowed)
    box = ToolBox([mute_tool()])
    return told, box.run_with_status(ToolCall("c", "set_mute", json.dumps(args)), ctx)


def test_the_tool_tells_the_client_and_warns_about_the_mic():
    told, (text, status) = _run({"what": "voice", "muted": True})
    assert (told, status) == ([("voice", True)], "ok") and "tray" not in text
    for what in ("mic", "both"):
        told, (text, status) = _run({"what": what, "muted": True})
        assert (told, status) == ([(what, True)], "ok")
        assert "tray menu" in text and "Settings" in text and "typ" in text
    told, (text, status) = _run({"what": "both", "muted": False})
    assert (told, status) == ([("both", False)], "ok") and "tray" not in text


def test_the_tool_refuses_other_things():
    assert _run({"what": "tv", "muted": True})[1][1] == "error"
    assert _run({"what": "mic"})[1][1] == "error"
    assert mute_tool().thinks and mute_tool().typed_ok and mute_tool().changes_state


def _call(what="mic", muted=True):
    return [ToolCall("c1", "set_mute", json.dumps({"what": what, "muted": muted}))]


def _session(llm, text, query="client=tray&mutes=1"):
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([mute_tool()])))
    with client.websocket_connect(f"/ws/session?{query}") as ws:
        _type(ws, text)
        return _read_turn(ws)


def test_an_order_reaches_the_client_and_she_thinks_first():
    llm = ScriptedToolLlm([_call()], ["The mic goes off now."])
    messages = _session(llm, "mute the mic")
    assert ("mute", {"type": "mute", "what": "mic", "muted": True}) in messages
    assert _texts_of(messages) == ["The mic goes off now."]
    assert llm.choices[0] == {"type": "function", "function": {"name": "set_mute"}}
    assert llm.thinks[0] is True


def test_a_client_that_cannot_mute_is_not_offered_it():
    llm = ScriptedToolLlm(["I can't do that here."])
    messages = _session(llm, "mute the mic", query="client=browser")
    assert not [m for m in messages if m[0] == "mute"]
    assert "set_mute" not in json.dumps(llm.tools)
    assert "set_mute" not in json.dumps(llm.calls)


def test_a_mute_she_only_claims_is_not_spoken():
    llm = ScriptedToolLlm(["I've muted the mic."], [_call()], ["The mic is off now."])
    messages = _session(llm, "it would be good to have the microphone off, or muted")
    assert _texts_of(messages) == ["The mic is off now."]


@pytest.mark.parametrize("sentence", ["I've muted my voice.", "Your mic is now muted.", "Muted.",
                                      "Done, I unmuted both.", "The microphone has been turned off."])
def test_the_truth_check_catches_a_claimed_mute(sentence):
    truth = TruthCheck([], [])
    truth.about_mute = True
    assert truth.check(sentence) == "claim"
    truth.ran("set_mute")
    assert truth.check(sentence) is None


@pytest.mark.parametrize("sentence", ["Should I mute the mic?", "You can mute the mic in Settings.",
                                      "I can't tell whether my voice is muted.", "I haven't muted anything.",
                                      "Mute the TV with its remote."])
def test_the_truth_check_lets_other_mute_talk_through(sentence):
    truth = TruthCheck([], [])
    truth.about_mute = True
    assert truth.check(sentence) is None


@pytest.mark.parametrize("sentence", ["Muting the mic now.", "I'm muting my voice.", "I'll mute both now.", "Unmuting your mic."])
def test_saying_she_is_doing_it_is_judged_once_she_is_done(sentence):
    truth = TruthCheck([], [])
    truth.about_mute = True
    assert truth.check(sentence) is None
    assert truth.promised([sentence]) == "set_mute"
    truth.tried("set_mute")
    assert truth.promised([sentence]) is None


def test_she_may_say_so_and_call_in_one_breath():
    llm = ScriptedToolLlm(["Muting the mic now.", _call()], ["You won't be heard now."])
    messages = _session(llm, "I'd like the mic muted while I'm on a call.")
    assert [m["muted"] for kind, m in messages if kind == "mute"] == [True]
    assert _texts_of(messages) == ["Muting the mic now.", "You won't be heard now."]
    assert len(llm.calls) == 2


def test_saying_so_without_the_call_makes_the_call():
    llm = ScriptedToolLlm(["Muting the mic now."], [_call()], ["You won't be heard now."])
    messages = _session(llm, "I'd like the mic muted while I'm on a call.")
    assert [m["muted"] for kind, m in messages if kind == "mute"] == [True]
    assert llm.choices[1] == {"type": "function", "function": {"name": "set_mute"}} and llm.thinks[1] is True
