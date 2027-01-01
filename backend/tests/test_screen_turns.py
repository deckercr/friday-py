"""Turns that ask for a look at the laptop's screen: who may, when a picture is
taken, and what she gets of it."""
import base64
import json
import threading
import time

import pytest

from app import server
from app.looking import STUB
from app.pictures import CleanPicture
from app.screen import ScreenAsks, screen_router
from app.server import (
    CANT_LOOK_NOTE, LOOK_NOTE, NO_LOOK_TEXT, NO_SCREEN_TEXT, OLD_SCREEN_NOTE, SCREEN_FILLER, SCREEN_NOTE, SCREEN_UNKNOWN_TEXT,
)
from tests.test_picture_turns import (  # noqa: F401 - fixtures among them
    CARRIE, CHANGING, PNG, RICK, STRANGER, Family, PictureArchive, app, box, clock, give, kinds, pictures_in, ran, shelf, system_of,
)
from tests.test_server import (
    VOICED, FakeCorrector, FakeLlm, FakeTts, FixedPartialStt, RecordingWebSocket, ScriptedStt, ScriptedToolLlm, SequenceVoiceId, TextStt, _match, _next_message, _pcm,
    _read_turn, _send_chunks, _silence_until, _stream_start, _tool_names, _wait_until,
)

TRAY = "/ws/session?client=tray&files=1&mutes=1&screens=1"
LOOK = "Look at my screen."
SAID = "There is an error about a missing key."
IN_BETWEEN = _match(person_id=1, score=0.42)
CLOSER = (("top left", PNG + b"tl"), ("bottom right", PNG + b"br"))


class Laptop:
    """The tray: answers each wish for the screen. how: "sends", "can't" or "silent"."""

    def __init__(self, llm, shelf, how="sends", **more):
        self.asks, self.how, self.tickets, self.answers = ScreenAsks(), how, [], []
        self.shots = 0
        self.client = app(llm, shelf, screen_asks=self.asks, **more)
        self.client.app.include_router(screen_router(self.asks, clean=self.clean))

    def clean(self, data):
        self.shots += 1
        return CleanPicture(PNG + b"whole%d" % self.shots, 64, 32, CLOSER)

    def post(self, ticket):
        return self.client.post(f"/api/screen/{ticket}", content=b"png").status_code

    def read(self, ws):
        """A whole turn, the screen sent when it is asked for."""
        told = []
        while not told or told[-1][0] not in ("response_complete", "error"):
            message = ws.receive()
            if message.get("bytes") is not None:
                continue
            said = json.loads(message["text"])
            told.append((said["type"], said))
            if said["type"] == "screen":
                self.tickets.append(said["ticket"])
                if self.how == "sends":
                    self.answers.append(self.post(said["ticket"]))
                elif self.how == "can't":
                    self.answers.append(self.client.delete(f"/api/screen/{said['ticket']}").status_code)
        return told

    def typed(self, ws, text, *files):
        ws.send_text(json.dumps({"type": "text_turn", "text": text, "files": list(files)}))
        return self.read(ws)

    def spoken(self, ws):
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        return self.read(ws)


def said(told) -> list[str]:
    return [m["text"] for kind, m in told if kind == "response_text"]


def words_in(call) -> list[str]:
    return [part["text"] for part in call[-1]["content"] if part["type"] == "text"]


def voices(*who) -> dict:
    return {"voiceid": SequenceVoiceId(*who), "store": Family()}


def check_looked(llm, told):
    assert said(told) == [SCREEN_FILLER, SAID]
    assert kinds(told).count("screen") == 1
    call = llm.calls[0]
    assert pictures_in(call) == [PNG + b"whole1", PNG + b"tl", PNG + b"br"]
    assert words_in(call) == ["The user's screen, just now:", "Closer, top left:", "Closer, bottom right:", LOOK]
    assert LOOK_NOTE in system_of(call) and SCREEN_NOTE in system_of(call)
    assert not set(_tool_names(llm.tools[0])) & set(CHANGING)
    (files,) = [m for kind, m in told if kind == "files"]
    assert len(files["ids"]) == 1


def test_typed(shelf, box):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, tools=box)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, LOOK)
    check_looked(llm, told)
    assert laptop.answers == [204]


@pytest.mark.parametrize("who", [RICK, CARRIE])
def test_asked_by_a_voice_she_knows(shelf, box, who):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, tools=box, stt=ScriptedStt(LOOK), **voices(who))
    with laptop.client.websocket_connect(TRAY) as ws:
        check_looked(llm, laptop.spoken(ws))


@pytest.mark.parametrize("who", [STRANGER, IN_BETWEEN])
def test_not_for_a_voice_she_doesnt_know_well(shelf, box, who):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, tools=box, stt=ScriptedStt(LOOK), **voices(who))
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.spoken(ws)
    assert said(told) == [SCREEN_UNKNOWN_TEXT] and laptop.tickets == [] and llm.calls == []


def test_not_by_voice_when_she_knows_no_voices(shelf):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, stt=ScriptedStt(LOOK))
    with laptop.client.websocket_connect(TRAY) as ws:
        assert said(laptop.spoken(ws)) == [SCREEN_UNKNOWN_TEXT]
    assert laptop.tickets == [] and llm.calls == []


@pytest.mark.parametrize("how", ["can't", "silent"])
def test_when_none_comes_she_says_so(shelf, monkeypatch, how):
    monkeypatch.setattr(server, "SCREEN_WAIT_SECONDS", 0.3)
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, how)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, LOOK)
        assert said(told) == [SCREEN_FILLER, NO_SCREEN_TEXT] and llm.calls == []
        assert laptop.post(laptop.tickets[0]) == 404  # too late


@pytest.mark.parametrize("address", ["/ws/session?client=tray&files=1&mutes=1", "/ws/session", "/ws/session?screens=1"])
def test_a_client_that_cant_take_one(shelf, address):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(address) as ws:
        told = laptop.typed(ws, LOOK)
    assert said(told) == [NO_SCREEN_TEXT] and laptop.tickets == [] and llm.calls == []


@pytest.mark.parametrize("words", ["Look at my screen and ask Qwen Code to fix it.", "Look at my screen and remember what it says.",
                                   "Mute the mic and take a screenshot."])
def test_never_together_with_a_change(shelf, box, words):
    llm = ScriptedToolLlm(["I can't do both at once."])
    laptop = Laptop(llm, shelf, tools=box)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, words)
    assert laptop.tickets == [] and "files" not in kinds(told)
    assert CANT_LOOK_NOTE in system_of(llm.calls[0]) and pictures_in(llm.calls[0]) == []


def test_it_is_only_taken_once_the_turn_is_settled(shelf):
    """No draft, neither from the fast words nor from the exact ones."""
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf, stt=TextStt(LOOK), partial_stt=FixedPartialStt(LOOK), **voices(RICK))
    with laptop.client.websocket_connect(TRAY) as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, 26, gap=0.005)
        assert _next_message(ws)["type"] == "turn_end"
        assert _next_message(ws) == {"type": "transcript", "text": LOOK}
        told = laptop.read(ws)
    assert kinds(told).count("screen") == 1 and said(told) == [SCREEN_FILLER, SAID]


def test_words_that_go_on_take_none(shelf):
    llm = FakeLlm(["It is 16 inches."])
    laptop = Laptop(llm, shelf, stt=TextStt(LOOK, "Look at my screen size in the shop."), partial_stt=FixedPartialStt(LOOK), **voices(RICK))
    with laptop.client.websocket_connect(TRAY) as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, 8)
        _send_chunks(ws, 1000, 5)
        _send_chunks(ws, 0, 26, gap=0.005)
        assert _next_message(ws)["type"] == "turn_end"
        told = laptop.read(ws)
    assert laptop.tickets == [] and "screen" not in kinds(told)


def test_a_moment_later_the_same_one_is_looked_at_and_again_takes_a_new_one(shelf):
    llm = ScriptedToolLlm([SAID], ["KeyError."], ["It is gone."], ["Nothing more."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        assert "screen" not in kinds(laptop.typed(ws, "What does the second line say?"))
        assert "screen" in kinds(laptop.typed(ws, "Look at my screen again."))
        laptop.typed(ws, "And what does that say?")
    whole = [[p for p in pictures_in(call) if b"whole" in p] for call in llm.calls]
    assert whole == [[PNG + b"whole1"], [PNG + b"whole1"], [PNG + b"whole2"], [PNG + b"whole2"]]
    assert PNG + b"tl" in pictures_in(llm.calls[1]) and SCREEN_NOTE in system_of(llm.calls[1])


def test_files_that_wait_go_on_waiting(shelf):
    llm = ScriptedToolLlm([SAID])
    waiting = [give(shelf) for _ in range(4)]
    laptop = Laptop(llm, shelf, stt=ScriptedStt(LOOK), **voices(RICK))
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.spoken(ws)
    assert [p.id for p in shelf.waiting("local")] == waiting
    assert len(pictures_in(llm.calls[0])) == 3


def test_a_file_typed_with_it_is_looked_at_too(shelf):
    llm = ScriptedToolLlm([SAID])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, "Is that the error on my screen?", give(shelf, PNG + b"mine"))
    assert pictures_in(llm.calls[0]) == [PNG + b"mine", PNG + b"whole1", PNG + b"tl", PNG + b"br"]


def test_her_own_words_take_none(shelf):
    llm = ScriptedToolLlm(["Look at my screen. Take a screenshot."], ["Look at my screen."], ["Sure."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, "What does it say?", give(shelf))
        laptop.typed(ws, "Yes.")
        laptop.typed(ws, "Yes, do it.")
    assert laptop.tickets == []


def test_stopped_while_it_is_taken(shelf):
    llm = ScriptedToolLlm([SAID], ["Hello."])
    laptop = Laptop(llm, shelf, "silent", stt=ScriptedStt("Stop."))
    with laptop.client.websocket_connect(TRAY + "&played=1") as ws:
        ws.send_text(json.dumps({"type": "text_turn", "text": LOOK}))
        while (message := _next_message_or_sound(ws)).get("type") != "screen":
            pass
        began = time.monotonic()
        ws.send_text(json.dumps({"type": "maybe_interrupt", "audio": base64.b64encode(_pcm(1000, 1.0)).decode()}))
        told = _read_turn(ws)
        assert time.monotonic() - began < 3
        assert ("response_complete" in kinds(told)) and NO_SCREEN_TEXT not in said(told)
        assert laptop.post(message["ticket"]) == 404
        ws.send_text(json.dumps({"type": "played", "sentences": 0, "complete": False}))
        laptop.typed(ws, "Hello.")
        assert pictures_in(llm.calls[0]) == []
    assert shelf.waiting("local") == [] and shelf.shown_to("local", 1) == []


def _next_message_or_sound(ws) -> dict:
    message = ws.receive()
    return json.loads(message["text"]) if message.get("text") is not None else {}


def test_the_connection_drops_while_it_is_taken(shelf):
    laptop = Laptop(ScriptedToolLlm([SAID]), shelf, "silent")
    with laptop.client.websocket_connect(TRAY) as ws:
        ws.send_text(json.dumps({"type": "text_turn", "text": LOOK}))
        while (message := _next_message_or_sound(ws)).get("type") != "screen":
            pass
    assert _wait_until(lambda: laptop.post(message["ticket"]) == 404, timeout=3)


def test_nothing_of_it_is_remembered(shelf):
    llm = ScriptedToolLlm([SAID], ["What should I remember?"])
    archive, corrector = PictureArchive(), FakeCorrector()
    laptop = Laptop(llm, shelf, archive=archive, corrector=corrector)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        laptop.typed(ws, "Remember that.")
    assert corrector.calls == []
    assert archive.kept[0] == (LOOK, True)
    assert SAID not in str(llm.calls[1]) and STUB in str(llm.calls[1])


def test_exact_words_that_ask_for_it_end_a_draft(shelf):
    """The fast words are the same but for a full stop, and asked for nothing."""
    class Slow(TextStt):
        def transcribe(self, audio, max_no_speech_prob=None):
            time.sleep(0.3)
            return super().transcribe(audio)

    llm = FakeLlm([SAID])
    laptop = Laptop(llm, shelf, stt=Slow(LOOK), partial_stt=FixedPartialStt("Look. At my screen."), **voices(RICK))
    with laptop.client.websocket_connect(TRAY) as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        assert _silence_until(ws, lambda: llm.calls)  # drafted
        _send_chunks(ws, 0, 20, gap=0.03)
        told = laptop.read(ws)
    assert len(laptop.tickets) == 1 and said(told) == [SCREEN_FILLER, SAID]


def test_stopped_before_it_is_asked_for_none_is_taken(shelf):
    """The user said stop while she was still working out whose voice it was."""
    import asyncio

    ws, asks, cancel = server._LockedSocket(RecordingWebSocket()), ScreenAsks(), threading.Event()
    cancel.set()
    assert asyncio.run(server._picture_of_screen(ws, FakeTts(), asks, "local", cancel)) is None
    assert "screen" not in ws._ws.events and asks._open == {}


def test_a_slow_voice_holds_no_ticket_open(shelf, monkeypatch):
    import asyncio

    monkeypatch.setattr(server, "SCREEN_WAIT_SECONDS", 0.05)

    class Slow(FakeTts):
        def speak(self, text):
            time.sleep(0.3)
            yield from super().speak(text)

    async def story():
        ws, asks = server._LockedSocket(RecordingWebSocket()), ScreenAsks()
        looking = asyncio.create_task(server._picture_of_screen(ws, Slow(), asks, "local", threading.Event()))
        await asyncio.sleep(0.03)
        (ticket,) = asks._open
        await asyncio.sleep(0.12)
        assert asks.take(ticket, "local") is None  # too late, though she is still speaking
        assert await looking is None
    asyncio.run(story())


def test_what_she_says_first_is_no_sentence_of_her_answer(shelf):
    """Stopped after the first sentence, only that one is kept as heard."""
    llm = ScriptedToolLlm(["One of the keys is missing from the table. Two of the other lines look perfectly fine to me. That is all."], ["Hello."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY + "&played=1") as ws:
        laptop.typed(ws, LOOK)
        ws.send_text(json.dumps({"type": "played", "sentences": 2, "complete": False}))  # the filler and the first
        laptop.typed(ws, "What does that say?")
    heard = [m["content"] for m in llm.calls[1] if m["role"] == "assistant"]
    assert len(heard) == 1 and "One of the keys" in heard[0] and "Two" not in heard[0]


LEFT = "Can you look on the left side of the screen, the Cat in the Hat story. What were Thing One and Thing Two Bumping on the wall in the hall?"
WHO = "Hey Friday, can you look at the left side of the screen again and tell who the person in the image is and what he has in his hand."
TRY_AGAIN = "Sorry, that is incorrect. I think you pulled that from your memory. Can you please try again?"
COLOR = ("The image in on the left side of my screen is in the browser. The character is a specific color that would not be a normal color "
         "for someone's skin. Can you try again?")


def whole_ones(llm) -> list[list[bytes]]:
    return [[p for p in pictures_in(call) if b"whole" in p] for call in llm.calls]


def test_the_talk_that_kept_looking_at_an_old_screen(shelf, clock):
    """2027-01-01: one picture was taken, and three questions later she still looked at it."""
    llm = ScriptedToolLlm([SAID], ["Kites."], ["Nobody."], ["Nobody."], ["It is Yoda."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        for words, pause in ((LOOK, 212), (LEFT, 1343), (WHO, 130), (TRY_AGAIN, 198), (COLOR, 0)):
            assert "screen" in kinds(laptop.typed(ws, words)), words
            clock.now += pause
    assert whole_ones(llm) == [[PNG + b"whole%d" % n] for n in range(1, 6)]


def test_try_again_takes_none_when_the_talk_isnt_of_the_screen(shelf):
    llm = ScriptedToolLlm(["A cat."], ["A dog."], ["Seven."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, "What is it?", give(shelf))
        laptop.typed(ws, "Try again.")
        assert pictures_in(llm.calls[1]) == [PNG]
    with Laptop(ScriptedToolLlm(["Five."], ["Six."]), shelf).client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, "Pick a number.")
        laptop.typed(ws, "Try again.")
    assert laptop.tickets == []


def test_try_again_after_a_file_given_since_is_about_the_file(shelf):
    llm = ScriptedToolLlm([SAID], ["A cat."], ["A dog."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        laptop.typed(ws, "What is it?", give(shelf))
        laptop.typed(ws, "Try again.")
    assert len(laptop.tickets) == 1 and PNG in pictures_in(llm.calls[2])


def test_a_voice_she_isnt_sure_of_gets_no_new_one_by_trying_again(shelf):
    llm = ScriptedToolLlm([SAID], ["I can't tell."])
    laptop = Laptop(llm, shelf, stt=ScriptedStt(LOOK, "Try again."), **voices(RICK, IN_BETWEEN))
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.spoken(ws)
        assert said(laptop.spoken(ws)) == ["I can't tell."]  # an ordinary turn
    assert len(laptop.tickets) == 1


def test_try_again_about_the_screen_is_never_drafted(shelf):
    llm = FakeLlm([SAID])
    laptop = Laptop(llm, shelf, stt=TextStt("Can you try again?"), partial_stt=FixedPartialStt("Can you try again?"), **voices(RICK))
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, 26, gap=0.005)
        assert _next_message(ws)["type"] == "turn_end"
        told = laptop.read(ws)
    assert kinds(told).count("screen") == 1 and whole_ones(llm) == [[PNG + b"whole1"], [PNG + b"whole2"]]


def test_she_is_told_how_old_the_picture_is(shelf, clock):
    llm = ScriptedToolLlm([SAID], ["The second says so."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        clock.now += 100
        assert "screen" not in kinds(laptop.typed(ws, "What does the second line say?"))
    first, second = llm.calls
    assert "just now" in words_in(first)[0] and OLD_SCREEN_NOTE not in system_of(first)
    assert words_in(second)[0] == "The user's screen, 2 minutes ago:" and OLD_SCREEN_NOTE in system_of(second)


def test_a_look_she_only_claims_is_stopped(shelf, box):
    llm = ScriptedToolLlm(["[After looking at their file] They were bumping kites."], ["I've looked at your screen, and it was kites."])
    laptop = Laptop(llm, shelf, tools=box)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, "What were Thing One and Thing Two bumping?")
    assert said(told) == [NO_LOOK_TEXT] and "looking" not in json.dumps(told[-1][1])


def test_she_may_answer_without_claiming_a_look(shelf, box):
    llm = ScriptedToolLlm(["I've looked at your screen, and it was kites."], ["In the book they fly kites in the hall."])
    laptop = Laptop(llm, shelf, tools=box)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, "What were Thing One and Thing Two bumping?")
    assert said(told) == ["In the book they fly kites in the hall."]


def test_a_note_never_reaches_the_chat_when_she_did_look(shelf):
    llm = ScriptedToolLlm(["[After looking at their screen] It is a browser."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, LOOK)
    assert said(told) == [SCREEN_FILLER, "It is a browser."] and told[-1][1]["written"].strip() == "It is a browser."


def test_try_again_after_another_topic_is_not_about_the_screen(shelf):
    llm = ScriptedToolLlm([SAID], ["I can't tell."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        laptop.typed(ws, "What's the weather tomorrow?")
        laptop.typed(ws, "Try again.")
    assert len(laptop.tickets) == 1


def test_thanks_in_between_keeps_the_talk_about_the_screen(shelf):
    laptop = Laptop(ScriptedToolLlm([SAID], ["You're welcome."], [SAID]), shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        laptop.typed(ws, LOOK)
        laptop.typed(ws, "Thanks.")
        laptop.typed(ws, "Can you look again?")
    assert len(laptop.tickets) == 2


def test_code_after_a_note_is_kept(shelf):
    llm = ScriptedToolLlm(["[After looking at their screen]\n```python\nprint(42)\n```\n"], ["Something else."])
    laptop = Laptop(llm, shelf)
    with laptop.client.websocket_connect(TRAY) as ws:
        told = laptop.typed(ws, LOOK)
    assert len(llm.calls) == 1 and "print(42)" in told[-1][1]["written"]
