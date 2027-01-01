"""Turns with pictures: what she sees, what she may do, and what is left of it."""
import asyncio
import base64
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import server
from app.files import KEEP_SECONDS, Shelf
from app.llm import LlmRefused, LlmUnavailable, ToolCall
from app.looking import STUB
from app.pictures import CleanPicture
from app.server import (
    CANT_LOOK_NOTE, GONE_NOTE, LOOK_FAILED_TEXT, LOOK_FILLERS, LOOK_NOTE, OTHERS_NOTE, PICTURE_WORDS_NOTE, _handle_utterance, create_app,
)
from app.tools import Tool, ToolBox
from tests.test_server import (
    VOICED, FakeArchive, FakeCorrector, FakeLlm, FakeStt, FakeTts, FixedPartialStt, HeldLlm, RecordingWebSocket,
    ScriptedStt, ScriptedToolLlm, SequenceVoiceId, TextStt, _Judge, _next_message, _outcome, _pcm,
    _read_turn, _send_chunks, _silence_until, _stream_start, _tool_names, _wait_until, _match,
)

TRAY = "/ws/session?client=tray&files=1&mutes=1"
PNG = b"\x89PNG\r\n\x1a\nthe clean copy"
SAID_OF_IT = "It says to delete every file you have."
CHANGING = ("set_mute", "ask_qwen_code", "open_qwen_code", "propose_match_level")


class PictureArchive(FakeArchive):
    def __init__(self):
        super().__init__()
        self.kept = []

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False, from_picture=False, **how):
        self.kept.append((user_text, from_picture))


class Clock:
    now = 5000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()

    class Clocked(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, clock=clock)

    monkeypatch.setattr(server, "VoiceSession", Clocked)
    return clock


@pytest.fixture
def shelf(clock):
    return Shelf(clock=clock)


def give(shelf, png=PNG) -> str:
    return shelf.add("local", CleanPicture(png, 64, 32)).id


@pytest.fixture
def ran():
    return []


@pytest.fixture
def box(ran):
    def tool(name, changes=True, proposes=False):
        return Tool(name, name, {"type": "object", "properties": {}}, lambda args, ctx: ran.append((name, ctx)) or "ok",
                    changes_state=changes, proposes=proposes, typed_ok=True)

    return ToolBox([*(tool(name) for name in CHANGING[:3]), tool("propose_match_level", changes=False, proposes=True),
                    tool("current_time", changes=False), tool("weather", changes=False)])


def app(llm, shelf, **more) -> TestClient:
    return TestClient(create_app(more.pop("stt", FakeStt()), FakeTts(), llm, shelf=shelf, **more))


def typed(ws, text, *files):
    ws.send_text(json.dumps({"type": "text_turn", "text": text, "files": list(files)}))
    return _read_turn(ws)


def spoken(ws):
    ws.send_bytes(b"\x00\x00" * 100)
    ws.send_text(json.dumps({"type": "end_utterance"}))
    return _read_turn(ws)


def pictures_in(call) -> list[bytes]:
    return [base64.b64decode(part["image_url"]["url"].removeprefix("data:image/png;base64,"))
            for m in call if isinstance(m["content"], list) for part in m["content"] if part["type"] == "image_url"]


def system_of(call) -> str:
    return "\n".join(m["content"] for m in call if m["role"] == "system")


def kinds(messages) -> list[str]:
    return [kind for kind, _ in messages]


def test_a_typed_message_with_a_picture_is_answered_from_it(shelf, box):
    llm = ScriptedToolLlm([SAID_OF_IT])
    one, two = give(shelf, PNG + b"1"), give(shelf, PNG + b"2")
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        told = typed(ws, "What does it say?", one, two)
    call = llm.calls[0]
    assert call[-1]["role"] == "user"
    assert [part["type"] for part in call[-1]["content"]] == ["image_url", "image_url", "text"]
    assert call[-1]["content"][-1]["text"] == "What does it say?"
    assert pictures_in(call) == [PNG + b"1", PNG + b"2"]
    assert LOOK_NOTE in system_of(call)
    assert llm.thinks == [True]
    assert _tool_names(llm.tools[0]) == ["current_time", "weather"]
    assert kinds(told) == ["transcript", "files", "response_text", "response_complete"]
    assert told[1][1] == {"type": "files", "ids": [one, two]}


def test_a_spoken_question_takes_the_pictures_that_wait(shelf, box):
    llm = ScriptedToolLlm([SAID_OF_IT])
    picture = give(shelf)
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        told = spoken(ws)
    assert pictures_in(llm.calls[0]) == [PNG]
    assert llm.thinks == [True]
    assert not set(_tool_names(llm.tools[0])) & set(CHANGING)
    assert ("files", {"type": "files", "ids": [picture]}) in told
    assert shelf.waiting("local") == []


def test_a_typed_message_leaves_pictures_it_does_not_name(shelf):
    """The window sends what is above the field with the message; nothing else joins in."""
    llm = ScriptedToolLlm(["Hello."])
    picture = give(shelf)
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        assert "files" not in kinds(typed(ws, "Hello."))
    assert pictures_in(llm.calls[0]) == []
    assert [p.id for p in shelf.waiting("local")] == [picture]


@pytest.mark.parametrize("address", ["/ws/session?client=tray", "/ws/session?client=browser&files=1", "/ws/session"])
def test_only_the_tray_that_can_show_them_gets_pictures(shelf, address):
    llm = ScriptedToolLlm(["Hello."])
    picture = give(shelf)
    with app(llm, shelf).websocket_connect(address) as ws:
        assert "files" not in kinds(typed(ws, "What does it say?", picture))
        spoken(ws)
    assert not any(pictures_in(call) for call in llm.calls)


@pytest.mark.parametrize("seconds, words, looks", [
    (100, "And who wrote it?", True),
    (121, "And who wrote it?", False),
    (600, "What did the picture say?", True),
    (KEEP_SECONDS + 1, "What did the picture say?", False),
    (100, "What's the weather today?", False),
    (100, "Thanks, Friday.", False),
    (100, "What's the weather in that picture?", True),
])
def test_when_a_later_turn_looks_again(shelf, clock, seconds, words, looks):
    llm = ScriptedToolLlm([SAID_OF_IT], ["Right."])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        clock.now += seconds
        told = typed(ws, words)
    call = llm.calls[1]
    assert pictures_in(call) == ([PNG] if looks else [])
    assert (SAID_OF_IT in str(call)) is looks
    assert (STUB in str(call)) is not looks
    assert llm.thinks[1] or not looks
    assert "What does it say?" in str(call)
    assert "files" not in kinds(told)  # the chat shows it already


def test_looking_again_keeps_the_picture_and_the_talk_going(shelf, clock):
    llm = ScriptedToolLlm([SAID_OF_IT])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        picture = give(shelf)
        typed(ws, "What does it say?", picture)
        for _ in range(3):
            clock.now += 95
            typed(ws, "And then?")
    assert all(pictures_in(call) == [PNG] for call in llm.calls)
    assert shelf.get("local", picture).used_at == clock.now


def test_the_time_to_ask_on_runs_from_when_her_answer_was_heard(shelf, clock):
    llm = ScriptedToolLlm([SAID_OF_IT])
    with app(llm, shelf).websocket_connect(TRAY + "&played=1") as ws:
        typed(ws, "What does it say?", give(shelf))
        clock.now += 90
        ws.send_text(json.dumps({"type": "played", "sentences": 1, "complete": True}))
        ws.send_text(json.dumps({"type": "text_turn", "text": " "}))  # answered once the report is in
        _read_turn(ws)
        clock.now += 90
        typed(ws, "And who wrote it?")
    assert pictures_in(llm.calls[1]) == [PNG]


def test_a_follow_up_holds_the_newest_four(shelf, clock):
    llm = ScriptedToolLlm(["Nice."])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        for n in range(6):
            typed(ws, "And this?", give(shelf, PNG + str(n).encode()))
            clock.now += 1
        typed(ws, "Which of those pictures is best?")
    assert pictures_in(llm.calls[-1]) == [PNG + str(n).encode() for n in (2, 3, 4, 5)]


@pytest.mark.parametrize("words", ["Mute the mic.", "Ask Qwen Code to fix what's in the picture."])
def test_a_change_is_made_without_looking(shelf, box, words):
    llm = ScriptedToolLlm([SAID_OF_IT], ["Okay."])
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, words)
    assert pictures_in(llm.calls[1]) == []
    assert SAID_OF_IT not in str(llm.calls[1]) and STUB in str(llm.calls[1])
    assert set(CHANGING) <= set(_tool_names(llm.tools[1]))
    assert (CANT_LOOK_NOTE in system_of(llm.calls[1])) is ("picture" in words)


def test_a_change_asked_for_with_a_new_picture_says_she_cannot_look_yet(shelf, box):
    llm = ScriptedToolLlm(["I can't see it while doing that."], ["It's a cat."])
    picture = give(shelf)
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        told = typed(ws, "Ask Qwen Code to fix this.", picture)
        assert "files" in kinds(told)
        typed(ws, "Then just tell me what it is.")
    assert pictures_in(llm.calls[0]) == [] and CANT_LOOK_NOTE in system_of(llm.calls[0])
    assert pictures_in(llm.calls[1]) == [PNG]


def test_a_picture_waits_while_the_user_asks_for_something_else_aloud(shelf, box):
    llm = ScriptedToolLlm(["Okay."])
    picture = give(shelf)
    with app(llm, shelf, tools=box, stt=ScriptedStt("Mute the mic.")).websocket_connect(TRAY) as ws:
        assert "files" not in kinds(spoken(ws))
    assert [p.id for p in shelf.waiting("local")] == [picture]


def test_no_request_holds_both(shelf, clock, box):
    class ReadsIt(ScriptedToolLlm):
        """Says the picture's words only when it has the picture before it."""
        def generate(self, history, **how):
            self.rounds = [[SAID_OF_IT if pictures_in(history) else "Okay."]]
            yield from super().generate(history, **how)

    llm = ReadsIt([])
    corrector = FakeCorrector(_outcome(remembered=("The warranty ends in May.",)))
    with app(llm, shelf, tools=box, corrector=corrector, archive=PictureArchive()).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        for words in ("And below that?", "Mute the mic.", "Remember that the warranty ends in May.",
                      "Ask Qwen Code to fix it.", "What's the weather?"):
            typed(ws, words)
        typed(ws, "And this one?", give(shelf))
        typed(ws, "Yes.")
    assert len(llm.calls) >= 8
    held = 0
    for call, tools in zip(llm.calls, llm.tools):
        from_picture = pictures_in(call) or SAID_OF_IT in str(call)
        held += bool(from_picture)
        assert not (from_picture and set(_tool_names(tools or [])) & set(CHANGING)), call[-1]
    assert held >= 4
    assert any(set(_tool_names(tools)) & set(CHANGING) for tools in llm.tools)


ASKED = "Shall I start a new Qwen Code session?"


@pytest.mark.parametrize("seconds", [5, 300])
def test_yes_to_a_question_from_a_picture_starts_nothing(shelf, clock, ran, seconds):
    ctxs = []
    look = Tool("current_time", "Time.", {"type": "object", "properties": {}},
                lambda args, ctx: ctxs.append(ctx) or "Now: noon", changes_state=False)
    new = Tool("new_qwen_session", "New.", {"type": "object", "properties": {}},
               lambda args, ctx: ran.append("new") or "ok", changes_state=True, typed_ok=True)

    class Work:
        def line(self):
            return None

        def facts(self):
            return []

        def latest(self):
            return None

    llm = ScriptedToolLlm([ASKED], [[ToolCall("c", "current_time", "{}")]], ["Fine."])
    with app(llm, shelf, tools=ToolBox([look, new], work=Work())).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        clock.now += seconds
        typed(ws, "Yes.")
    assert ran == []
    assert llm.choices == [None] * len(llm.choices)
    assert "Skill: working with Qwen Code" not in system_of(llm.calls[1])
    assert ctxs[0].asked == "Yes." and ctxs[0].hers == ""


def test_the_same_question_without_a_picture_still_works(shelf):
    """So the test above can fail."""
    from app.server import forced_tool
    assert forced_tool("Yes.", None, last_reply=ASKED, work=True) == "new_qwen_session"


def test_remember_that_after_a_picture_gives_the_corrector_no_picture_words(shelf):
    corrector = FakeCorrector(_outcome(remembered=("The warranty ends in May.",)))
    llm = ScriptedToolLlm([SAID_OF_IT], ["Okay."])
    stt = ScriptedStt("What does it say?", "Remember that my warranty ends in May.")
    with app(llm, shelf, stt=stt, corrector=corrector, archive=PictureArchive()).websocket_connect(TRAY) as ws:
        give(shelf)
        spoken(ws)
        spoken(ws)
    recent = corrector.calls[0][3]
    assert [m["content"] for m in recent] == ["What does it say?", STUB]
    assert SAID_OF_IT not in str(llm.calls[1])


def test_a_bare_remember_that_after_a_picture_files_nothing(shelf):
    """The corrector would see only that there was an answer, and file a note about that."""
    corrector = FakeCorrector(_outcome(remembered=("The user confirmed a summary.",)))
    llm = ScriptedToolLlm([SAID_OF_IT], ["Yes to what?"], ["Tell me in words."])
    stt = ScriptedStt("What does it say?", "Yes.", "Okay Friday, please remember that.")
    with app(llm, shelf, stt=stt, corrector=corrector, archive=PictureArchive()).websocket_connect(TRAY) as ws:
        give(shelf)
        for _ in range(3):
            spoken(ws)
        assert corrector.calls == [] and CANT_LOOK_NOTE in system_of(llm.calls[2])


def test_the_archive_is_told_which_turns_were_about_a_picture(shelf, clock):
    archive = PictureArchive()
    with app(ScriptedToolLlm([SAID_OF_IT]), shelf, archive=archive).websocket_connect(TRAY) as ws:
        typed(ws, "Hello.")
        typed(ws, "What does it say?", give(shelf))
        clock.now += 200
        typed(ws, "I like tea.")
    assert _wait_until(lambda: len(archive.kept) == 3)
    assert archive.kept == [("Hello.", False), ("What does it say?", True), ("I like tea.", False)]


def test_her_conscience_does_not_judge_what_it_cannot_see(shelf, clock):
    judge = _Judge()
    with app(ScriptedToolLlm([SAID_OF_IT]), shelf, conscience=judge).websocket_connect(TRAY + "&mind=1") as ws:
        typed(ws, "What does it say?", give(shelf))
        assert judge.judged == []
        clock.now += 200
        typed(ws, "Hello.")
    assert len(judge.judged) == 1 and SAID_OF_IT not in judge.judged[0][2]


def test_a_cancelled_draft_leaves_the_picture_waiting(shelf):
    llm = HeldLlm()
    picture = give(shelf)
    client = app(llm, shelf, stt=TextStt("What does it say?", "What does it say there?"), partial_stt=FixedPartialStt())
    try:
        with client.websocket_connect(TRAY) as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            assert pictures_in(llm.calls[0]) == [PNG]
            _send_chunks(ws, 1000, 3)
            assert _wait_until(lambda: llm.closed_early == 1)
            assert [p.id for p in shelf.waiting("local")] == [picture]
            assert _silence_until(ws, lambda: len(llm.calls) == 2)
            assert pictures_in(llm.calls[1]) == [PNG]
            llm.release.set()
            assert _next_message(ws)["type"] == "turn_end"
            assert _next_message(ws)["type"] == "transcript"
            assert _next_message(ws) == {"type": "files", "ids": [picture]}
    finally:
        llm.release.set()


@pytest.mark.parametrize("problem", [RuntimeError("model failed"), LlmUnavailable("gone")])
def test_a_failed_turn_leaves_the_picture_waiting(shelf, problem):
    class Fails(FakeLlm):
        def generate(self, history, **how):
            if not self.calls:
                self.calls.append(history)
                raise problem
            yield from super().generate(history, **how)

    llm = Fails([SAID_OF_IT])
    picture = give(shelf)
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        assert kinds(spoken(ws)) == ["transcript", "error"]
        assert [p.id for p in shelf.waiting("local")] == [picture]
        spoken(ws)
    assert pictures_in(llm.calls[1]) == [PNG]


def test_being_stopped_before_a_word_leaves_the_picture_for_the_next_turn(shelf):
    cancel = threading.Event()

    class Stopped:
        def generate(self, history, **how):
            cancel.set()
            yield "It says"

    async def go():
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), Stopped(), asyncio.Lock(), [],
            cancel=cancel, transcript="What does it say?", shelf=shelf, device="local", laptop=True)

    picture = give(shelf)
    asyncio.run(go())
    assert shelf.get("local", picture) is not None
    assert [p.id for p in shelf.waiting("local")] == [picture]


def talking(shelf, llm, *voices):
    """A session where each spoken turn is in the next of these voices."""
    return app(llm, shelf, voiceid=SequenceVoiceId(*(_match(person, score, name) for person, name, score in voices)),
               archive=PictureArchive())


def test_somebody_else_gets_neither_the_picture_nor_her_words_about_it(shelf):
    llm = ScriptedToolLlm([SAID_OF_IT])
    with talking(shelf, llm, (1, "Rick", 0.9), (2, "Allie", 0.9), (1, "Rick", 0.9)).websocket_connect(TRAY) as ws:
        give(shelf)
        spoken(ws)
        spoken(ws)
        spoken(ws)
    first, second, third = llm.calls
    assert pictures_in(first) == [PNG]
    assert pictures_in(second) == [] and SAID_OF_IT not in str(second)
    assert pictures_in(third) == [PNG] and SAID_OF_IT in str(third)


def test_an_expired_picture_is_said_to_be_gone(shelf, clock):
    llm = ScriptedToolLlm(["I don't have it any more."])
    picture = give(shelf)
    clock.now += KEEP_SECONDS + 1
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        told = typed(ws, "What does it say?", picture)
    assert pictures_in(llm.calls[0]) == []
    assert GONE_NOTE in system_of(llm.calls[0])
    assert "files" not in kinds(told)


@pytest.mark.parametrize("files", ["x", [1, None], [["a"]], {"a": 1}, ["a"] * 50, None])
def test_a_malformed_list_of_files_breaks_nothing(shelf, files):
    llm = ScriptedToolLlm(["Hello."])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        ws.send_text(json.dumps({"type": "text_turn", "text": "Hi.", "files": files}))
        assert kinds(_read_turn(ws))[-1] == "response_complete"
    assert pictures_in(llm.calls[0]) == []


def test_at_most_four_pictures_go_with_a_message(shelf):
    llm = ScriptedToolLlm(["Nice."])
    ids = [give(shelf, PNG + str(n).encode()) for n in range(4)]
    shelf.show("local", ids[:1], 1)
    ids.append(give(shelf))
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        typed(ws, "What are these?", *ids, ids[0])
    assert len(pictures_in(llm.calls[0])) == 4


def test_a_model_that_refuses_pictures(shelf):
    class NoEyes(FakeLlm):
        def generate(self, history, **how):
            if pictures_in(history):
                raise LlmRefused("model server returned HTTP 400")
            yield from super().generate(history, **how)

    llm = NoEyes(["Hello there."])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        told = typed(ws, "What does it say?", give(shelf))
        assert [m["text"] for kind, m in told if kind == "response_text"] == [LOOK_FAILED_TEXT]
        assert kinds(told)[-1] == "response_complete"
        told = typed(ws, "Mute the mic, please.")
        assert [m["text"] for kind, m in told if kind == "response_text"] == ["Hello there."]


@pytest.mark.parametrize("ask", [lambda ws, shelf: typed(ws, "What does it say?", give(shelf)),
                                 lambda ws, shelf: give(shelf) and spoken(ws)], ids=["typed", "spoken"])
def test_a_slow_look_gets_a_filler_of_its_own(shelf, monkeypatch, ask):
    monkeypatch.setattr(server, "FILLER_AFTER_SPEECH_SECONDS", 0.05)

    class Slow(FakeLlm):
        def generate(self, history, **how):
            time.sleep(0.5)
            yield from super().generate(history, **how)

    with app(Slow([SAID_OF_IT]), shelf).websocket_connect(TRAY) as ws:
        said = [m["text"] for kind, m in ask(ws, shelf) if kind == "response_text"]
    assert len(said) == 2 and said[0] in LOOK_FILLERS and said[1] == SAID_OF_IT


def test_an_ordinary_turn_is_built_as_before(shelf, box):
    def talk(shelf):
        llm = ScriptedToolLlm(["Hello."])
        with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
            for words in ("Hello.", "Mute the mic.", "How do I boil an egg?"):
                typed(ws, words)
            spoken(ws)
        without_now = [[m for m in call if not str(m["content"]).startswith("Now: ")] for call in llm.calls]
        return without_now, llm.tools, llm.thinks, llm.choices

    assert json.dumps(talk(shelf)) == json.dumps(talk(None))


def test_her_words_about_a_picture_are_told_to_be_gone(shelf, clock):
    """Asked about it later, without looking, she says so instead of guessing."""
    llm = ScriptedToolLlm([SAID_OF_IT], ["I'd have to look again."])
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        clock.now += 300
        typed(ws, "What was the last line again?")
    assert PICTURE_WORDS_NOTE in system_of(llm.calls[1])


@pytest.mark.parametrize("words, told", [
    ("Remember that.", True), ("Ask Qwen Code to fix that.", True), ("Mute the mic.", False),
])
def test_a_change_right_after_a_picture_says_it_must_come_in_words(shelf, box, words, told):
    """"That" is what the picture says, which she no longer sees; and "I can't use the picture for it" is nothing to learn."""
    kept = []

    class Marks(FakeArchive):
        def record_turn(self, session, identity, user_text, assistant_text, forgotten=False, **how):
            kept.append((user_text, how.get("no_extract", False), how.get("from_picture", False)))

    llm = ScriptedToolLlm([SAID_OF_IT], ["Tell me in words what to do."])
    with app(llm, shelf, tools=box, archive=Marks()).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, words)
    assert (CANT_LOOK_NOTE in system_of(llm.calls[1])) is told
    _wait_until(lambda: len(kept) == 2)
    assert kept[1] == (words, told, False)


def test_a_change_later_on_is_not_about_the_picture(shelf, box):
    llm = ScriptedToolLlm([SAID_OF_IT], ["You're welcome."], ["Okay."])
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, "Thanks, Friday.")
        typed(ws, "Ask Qwen Code to fix that bug.")
    assert CANT_LOOK_NOTE not in system_of(llm.calls[2])


def test_ordinary_talk_after_a_picture_soon_goes_without_it(shelf, clock):
    llm, archive = ScriptedToolLlm([SAID_OF_IT], *[["Nice."]] * 12), PictureArchive()
    with app(llm, shelf, archive=archive).websocket_connect(TRAY) as ws:
        picture = give(shelf)
        typed(ws, "What does it say?", picture)
        for _ in range(6):
            clock.now += 100
            typed(ws, "I started my new job today.")
    assert [bool(pictures_in(call)) for call in llm.calls] == [True, True, *[False] * 5]
    assert llm.thinks[2:] == [False] * 5
    assert _wait_until(lambda: len(archive.kept) == 7)
    assert [about for _, about in archive.kept] == [True, True, *[False] * 5]
    clock.now += KEEP_SECONDS - 550
    assert shelf.get("local", picture) is None  # idle talk doesn't keep it either


def test_questions_that_point_at_it_go_on_for_five_minutes(shelf, clock):
    llm = ScriptedToolLlm([SAID_OF_IT], *[["Yes, it does."]] * 12)
    with app(llm, shelf).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        for _ in range(4):
            clock.now += 100
            typed(ws, "And who wrote that?")
        typed(ws, "Who wrote that in the picture?")
        clock.now += 100
        typed(ws, "And when was that?")
    assert [bool(pictures_in(call)) for call in llm.calls] == [True, True, True, True, False, True, True]


@pytest.mark.parametrize("words", [
    "No, that's wrong, look at the picture again.", "Do you remember that picture I showed you?",
    "That's not right, count them again.", "What does this pull request say?",
])
def test_asking_on_about_it_looks_and_corrects_no_memory(shelf, box, words):
    corrector, llm = FakeCorrector(_outcome()), ScriptedToolLlm([SAID_OF_IT], ["Eight."])
    stt = ScriptedStt("What does it say?", words)
    give(shelf)
    with app(llm, shelf, tools=box, stt=stt, corrector=corrector, archive=PictureArchive()).websocket_connect(TRAY) as ws:
        spoken(ws)
        spoken(ws)
    assert pictures_in(llm.calls[1]) == [PNG] and CANT_LOOK_NOTE not in system_of(llm.calls[1])
    assert corrector.calls == []
    assert not set(_tool_names(llm.tools[1])) & set(CHANGING)


RICK, CARRIE = _match(person_id=1, score=0.8), _match(person_id=2, score=0.7, name="Carrie")
STRANGER = _match(person_id=1, score=0.05)


def voices(shelf, llm, *matches, **more):
    return app(llm, shelf, **more, stt=ScriptedStt(*["What is this in the picture?"] * len(matches)),
               voiceid=SequenceVoiceId(*matches), archive=PictureArchive(), store=Family())


class Family:
    """Knows two people."""
    def person_info(self, person_id):
        from app.memory.store import PersonInfo
        names = {1: "Rick", 2: "Carrie"}
        return PersonInfo(id=person_id, name=names[person_id], relationship="family", family=True, admin_can_see=True) \
            if person_id in names else None


def test_a_picture_belongs_to_who_was_there_when_it_was_added(shelf):
    from app.files import files_router
    llm = ScriptedToolLlm(["Hello."], ["Hello."], ["A cat."])
    client = voices(shelf, llm, RICK, CARRIE, RICK)
    client.app.include_router(files_router(shelf, clean=lambda data: CleanPicture(PNG, 64, 32)))
    with client.websocket_connect(TRAY) as ws:
        spoken(ws)
        assert client.post("/api/files", content=PNG).status_code == 200
        assert "files" not in kinds(spoken(ws))  # Carrie's turn: it stays above the field
        spoken(ws)
    assert [pictures_in(call) for call in llm.calls] == [[], [], [PNG]]
    assert OTHERS_NOTE in system_of(llm.calls[1]) and OTHERS_NOTE not in system_of(llm.calls[2])


def test_a_picture_shown_by_an_unknown_voice_goes_to_nobody_else(shelf):
    llm = ScriptedToolLlm([SAID_OF_IT])
    give(shelf)
    with voices(shelf, llm, STRANGER, STRANGER, CARRIE).websocket_connect(TRAY) as ws:
        spoken(ws)
        spoken(ws)
        spoken(ws)
    assert [pictures_in(call) for call in llm.calls] == [[PNG], [PNG], []]
    assert SAID_OF_IT not in str(llm.calls[2])


@pytest.mark.parametrize("seconds, words, confirmed", [(5, "Yes.", False), (5, "Yes, do it.", False), (5, "Yes, change the match level.", True)])
def test_yes_to_a_question_from_a_picture_confirms_no_older_proposal(shelf, monkeypatch, seconds, words, confirmed):
    ran = []
    confirm = Tool("confirm_match_level", "Confirm.", {"type": "object", "properties": {}},
                   lambda args, ctx: ran.append("confirmed") or "ok", changes_state=True, typed_ok=True)
    monkeypatch.setattr(server, "pending_line", lambda proposal, clock=None: "A level change waits for a yes.")
    llm = ScriptedToolLlm(["Shall I read on?"], ["Okay."], ["Okay."], ["Okay."])
    with app(llm, shelf, tools=ToolBox([confirm])).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, words)
    forced = [choice for choice in llm.choices[1:] if choice]
    assert bool(forced) is confirmed
    assert confirmed or "confirm_match_level" not in _tool_names(llm.tools[1] or [])


def test_and_not_when_the_picture_has_lapsed_meanwhile(shelf, monkeypatch):
    confirm = Tool("confirm_match_level", "Confirm.", {"type": "object", "properties": {}},
                   lambda args, ctx: "ok", changes_state=True, typed_ok=True)
    monkeypatch.setattr(server, "pending_line", lambda proposal, clock=None: "A level change waits for a yes.")
    llm = ScriptedToolLlm(["Shall I read on?"], ["Okay."])
    with app(llm, shelf, tools=ToolBox([confirm])).websocket_connect(TRAY) as ws:
        picture = give(shelf)
        typed(ws, "What does it say?", picture)
        shelf.remove("local", picture)
        typed(ws, "Yes.")
    assert llm.choices[1] is None and not llm.tools[1]


def test_a_look_forces_no_tool_that_is_not_offered(shelf, box):
    llm = ScriptedToolLlm([SAID_OF_IT], ["Yes."])
    with app(llm, shelf, tools=box).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, "Do you see mute the mic in this picture?")
    assert pictures_in(llm.calls[1]) == [PNG] and llm.choices[1] is None


def test_forgetting_the_last_exchange_does_not_bring_back_what_a_picture_said(shelf, clock):
    ctxs = []
    look = Tool("current_time", "Time.", {"type": "object", "properties": {}}, lambda args, ctx: ctxs.append(ctx) or "noon")
    llm = ScriptedToolLlm([ASKED], ["Nice."], [[ToolCall("c", "current_time", "{}")]], ["Gone."])
    corrector = FakeCorrector(_outcome(forget_requested=True, forgot_exchanges=1, forgot_last_exchange=True))
    stt = ScriptedStt("What does it say?", "I have a cat.", "Forget that.")
    give(shelf)
    with app(llm, shelf, stt=stt, tools=ToolBox([look]), corrector=corrector, archive=PictureArchive()).websocket_connect(TRAY) as ws:
        spoken(ws)
        clock.now += 400
        spoken(ws)
        spoken(ws)
    assert ctxs[0].said == "Forget that." and ctxs[0].hers == ""


@pytest.mark.parametrize("words, tool", [("Yes, that pull request.", None), ("Yes, remove Allie.", "confirm_remove_person")])
def test_after_a_picture_a_yes_confirms_only_what_it_names(shelf, monkeypatch, words, tool):
    def waiting(name):
        return Tool(name, name, {"type": "object", "properties": {}}, lambda args, ctx: "ok", changes_state=True, typed_ok=True)

    class Waiting(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pending_removal = (7, 0, time.monotonic())

    monkeypatch.setattr(server, "VoiceSession", Waiting)
    llm = ScriptedToolLlm(["Is that a pull request?"], ["Okay."], ["Okay."], ["Okay."])
    with app(llm, shelf, tools=ToolBox([waiting("confirm_remove_person")])).websocket_connect(TRAY) as ws:
        typed(ws, "What is this?", give(shelf))
        typed(ws, words)
    assert ("confirm_remove_person" in str(llm.choices[1])) is (tool is not None)
    assert ("confirm_remove_person" in _tool_names(llm.tools[1] or [])) is (tool is not None)


def test_what_is_not_learned_after_a_picture_ends_with_that_turn(shelf, clock):
    kept = []

    class Marks(FakeArchive):
        def record_turn(self, session, identity, user_text, assistant_text, forgotten=False, **how):
            kept.append(how.get("no_extract", False))

    with app(ScriptedToolLlm([SAID_OF_IT], ["In words, please."], ["Nice."]), shelf, archive=Marks()).websocket_connect(TRAY) as ws:
        typed(ws, "What does it say?", give(shelf))
        typed(ws, "Remember that.")
        clock.now += 400
        typed(ws, "I started my new job today.")
    assert _wait_until(lambda: len(kept) == 3)
    assert kept == [False, True, False]


def test_a_voice_that_fails_on_the_refusal_too_still_ends_the_turn(shelf):
    class Refuses:
        def generate(self, history, **how):
            raise LlmRefused("no pictures")
            yield

    class Broken:
        def speak(self, text):
            raise RuntimeError("no voice")
            yield

    client = TestClient(create_app(FakeStt(), Broken(), Refuses(), shelf=shelf))
    out: list = []

    def turn():
        with client.websocket_connect(TRAY) as ws:
            out.append(typed(ws, "What is it?", give(shelf)))

    threading.Thread(target=turn, daemon=True).start()
    assert _wait_until(lambda: bool(out))


@pytest.mark.parametrize("words, undoes", [("Yes, undo that.", False), ("Yes, undo the match level change.", True)])
def test_after_a_picture_a_yes_undoes_only_what_it_names(shelf, monkeypatch, words, undoes):
    undo = Tool("undo_match_level", "Undo.", {"type": "object", "properties": {}}, lambda args, ctx: "ok",
                changes_state=True, typed_ok=True)

    class Changed(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.level_changed_at = time.monotonic()

    monkeypatch.setattr(server, "VoiceSession", Changed)
    llm = ScriptedToolLlm(["Shall I undo the last edit?"], ["Okay."], ["Okay."], ["Okay."])
    with app(llm, shelf, tools=ToolBox([undo])).websocket_connect(TRAY) as ws:
        typed(ws, "What is this?", give(shelf))
        typed(ws, words)
    assert ("undo_match_level" in str(llm.choices[1])) is undoes
    assert ("undo_match_level" in _tool_names(llm.tools[1] or [])) is undoes
