import asyncio
import base64
import logging
import json
import queue
import re
import threading
import time

import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from app.identity import BETWEEN, STRONG, UNKNOWN, IdentityCarry, PeopleCache, TurnIdentity
from app.memory.store import PersonInfo
from app.memory.visibility import Visibility, visible_layers
from app.server import _Session
from app.server import MAX_HISTORY_MESSAGES, MAX_UTTERANCE_BYTES, _handle_utterance, create_app


def _model_view(history):
    """The messages a turn sent, without the per-turn date and voice ID line
    (tested on its own), so tests can compare the rest exactly."""
    return [
        m for m in history
        if not (m.get("role") == "system" and str(m.get("content", "")).startswith("Now: "))
    ]


class FakeStt:
    def transcribe(self, audio, max_no_speech_prob=None):
        return "hello world"


class FakeTts:
    def speak(self, text):
        yield (16000, b"\x00\x01")
        yield (16000, b"\x02\x03")


class FakeTtsThatFails:
    def speak(self, text):
        raise RuntimeError("synth failed")
        yield  # pragma: no cover - unreachable; makes this a generator function


class FakeLlm:
    def __init__(self, deltas):
        self._deltas = deltas
        self.calls = []

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.calls.append(_model_view(history))
        yield from self._deltas


class FakeLlmThatFails:
    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        raise RuntimeError("model failed")
        yield  # pragma: no cover - unreachable; makes this a generator function


class LlmThatFailsFirstCallOnly:
    """Fails the first generate() call (e.g. a transient model error), then
    behaves like FakeLlm on every later call. Records the history it was
    called with on every attempt, including the failed one."""

    def __init__(self, deltas):
        self._deltas = deltas
        self.calls = []
        self._call_count = 0

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self._call_count += 1
        self.calls.append(_model_view(history))
        if self._call_count == 1:
            raise RuntimeError("model failed")
            yield  # pragma: no cover - unreachable; makes this a generator function
        yield from self._deltas


class FakeWebSocketErrorSendFails:
    """Minimal websocket double for a direct _handle_utterance() call: the
    first send_text() (the transcript) succeeds, but every send after that
    (i.e. the error-path send in the except block) raises, simulating an
    already-dead socket."""

    def __init__(self):
        self.sent_texts = []
        self._send_count = 0

    async def send_text(self, data):
        self._send_count += 1
        self.sent_texts.append(data)
        if self._send_count > 1:
            raise RuntimeError("connection already closed")

    async def send_bytes(self, data):
        pass


class LlmThatBlocksMidStreamOnFirstCall:
    """First call to generate() yields one sentence, then blocks (on the
    worker thread) before producing the second, until release_mid_stream is
    set. Every later call yields both deltas immediately. Models a slow
    real generation that is still running in the background after the
    session's coroutine has already moved on (e.g. after a send failure),
    and proves a second session cannot start its own generate() call until
    that background work is fully joined."""

    def __init__(self):
        self.call_count = 0
        self.mid_stream_reached = threading.Event()
        self.release_mid_stream = threading.Event()

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.call_count += 1
        call_number = self.call_count
        yield "First. "
        if call_number == 1:
            self.mid_stream_reached.set()
            assert self.release_mid_stream.wait(timeout=5), "release event never set"
        yield "Second."


def _fail_first_audio_send(monkeypatch):
    """Make the first websocket send_bytes() raise, simulating a send failure
    (e.g. a mid-response disconnect) without a real socket teardown."""
    from starlette.websockets import WebSocket

    original = WebSocket.send_bytes
    state = {"failed": False}

    async def send_bytes(self, data):
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("send failed")
        await original(self, data)

    monkeypatch.setattr(WebSocket, "send_bytes", send_bytes)


def _drain_utterance(ws):
    """Read one full utterance's worth of messages: transcript, then
    (response_text, audio, audio) pairs until response_complete."""
    transcript_msg = json.loads(ws.receive_text())
    response_texts = []
    while True:
        msg = json.loads(ws.receive_text())
        if msg["type"] == "response_complete":
            break
        assert msg["type"] == "response_text"
        response_texts.append(msg["text"])
        ws.receive_bytes()
        ws.receive_bytes()
    return transcript_msg, response_texts


def test_full_utterance_round_trip():
    llm = FakeLlm(["You said: ", "hello world."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))

        transcript_msg, response_texts = _drain_utterance(ws)

    assert transcript_msg == {"type": "transcript", "text": "hello world"}
    assert response_texts == ["You said: hello world."]
    assert llm.calls == [[{"role": "user", "content": "hello world"}]]


def test_multiple_sentences_each_get_their_own_response_text_and_audio():
    llm = FakeLlm(["This is the first sentence. ", "And this is the second one."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))

        _, response_texts = _drain_utterance(ws)

    assert response_texts == ["This is the first sentence.", "And this is the second one."]


def test_a_very_short_sentence_is_spoken_with_the_next():
    llm = FakeLlm(["Sure, Rick. ", "Jaden is your son."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _, response_texts = _drain_utterance(ws)

    assert response_texts == ["Sure, Rick. Jaden is your son."]


def test_first_audio_time_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hello there, Rick."])))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)

    assert sum("first audio after" in r.getMessage() for r in caplog.records) == 1


def test_second_utterance_includes_prior_turns_in_history():
    llm = FakeLlm(["ok."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        _drain_utterance(ws)

        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        _drain_utterance(ws)

    assert llm.calls[1] == [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "ok."},
        {"role": "user", "content": "hello world"},
    ]


CODE_REPLY = "Here it is. It's in the code window.\n```python\nprint(1)\n```\n"


def _drain_with_complete(ws):
    """Like _drain_utterance, but also returns the response_complete message."""
    texts = []
    while True:
        msg = json.loads(ws.receive_text())
        if msg["type"] == "response_complete":
            return texts, msg
        if msg["type"] == "response_text":
            texts.append(msg["text"])
            ws.receive_bytes()
            ws.receive_bytes()


def test_response_complete_carries_the_written_reply():
    llm = FakeLlm([CODE_REPLY])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        assert json.loads(ws.receive_text())["type"] == "transcript"
        texts, complete = _drain_with_complete(ws)

    assert complete["written"] == CODE_REPLY
    assert texts and not any("print" in t for t in texts)


def test_heard_reply_keeps_code_in_history():
    llm = FakeLlm([CODE_REPLY])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)
        _utter(ws)
        _drain_utterance(ws)

    assert llm.calls[1][1] == {"role": "assistant", "content": CODE_REPLY}


def test_tts_failure_sends_error_message():
    app = create_app(FakeStt(), FakeTtsThatFails(), FakeLlm(["hello."]))
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))

        ws.receive_text()  # transcript

        error_msg = json.loads(ws.receive_text())
        assert error_msg == {"type": "error", "message": "synth failed"}


def test_llm_failure_sends_error_message():
    app = create_app(FakeStt(), FakeTts(), FakeLlmThatFails())
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))

        ws.receive_text()  # transcript

        error_msg = json.loads(ws.receive_text())
        assert error_msg == {"type": "error", "message": "model failed"}


def test_oversized_utterance_closes_connection():
    app = create_app(FakeStt(), FakeTts(), FakeLlm([]))
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00" * (MAX_UTTERANCE_BYTES + 1))

        try:
            ws.receive_bytes()
            raised = False
        except WebSocketDisconnect as exc:
            raised = True
            assert exc.code == 1009

        assert raised


def test_second_session_waits_for_first_worker_to_be_joined(monkeypatch):
    """Proves llm_lock actually serializes sessions end-to-end: even when
    the first session's coroutine exits early via a send failure (its
    background worker still mid-generation at that point), the second
    session must not be able to call llm.generate() until that worker has
    been joined -- i.e. the lock isn't released early out from under still-
    running GPU work."""
    llm = LlmThatBlocksMidStreamOnFirstCall()
    _fail_first_audio_send(monkeypatch)
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    def run_first_session():
        with client.websocket_connect("/ws/session") as ws:
            ws.send_bytes(b"\x00\x00" * 100)
            ws.send_text(json.dumps({"type": "end_utterance"}))
            ws.receive_text()  # transcript
            ws.receive_text()  # response_text for "First." (send_text succeeds)
            error_msg = json.loads(ws.receive_text())  # raises while sending its audio
            assert error_msg == {"type": "error", "message": "send failed"}

    def run_second_session():
        with client.websocket_connect("/ws/session") as ws:
            ws.send_bytes(b"\x00\x00" * 100)
            ws.send_text(json.dumps({"type": "end_utterance"}))
            _drain_utterance(ws)

    # `with client:` gives every websocket_connect() below the same shared
    # portal/event loop. Without it, TestClient spins up a brand-new event
    # loop per websocket_connect() call, and asyncio.Lock cannot be handed
    # off safely across loops/threads (a waiter's future on one loop is
    # never woken by a release() on another), so the two sessions must run
    # on one loop for this test to exercise real (single-loop) concurrency.
    with client:
        first = threading.Thread(target=run_first_session)
        first.start()

        # The first session's send of the first sentence's audio raises
        # (_fail_first_audio_send) almost immediately, but its worker
        # thread is still genuinely running: it has produced "First." and
        # is now blocked before producing "Second.". Wait for that blocked
        # state to be reached.
        assert llm.mid_stream_reached.wait(timeout=5), "worker never reached the blocked point"

        second = threading.Thread(target=run_second_session)
        second.start()

        # While the first session's worker is still blocked, the second
        # session must not have been able to acquire llm_lock and call
        # generate() yet.
        time.sleep(0.3)
        assert llm.call_count == 1

        llm.release_mid_stream.set()
        first.join(timeout=5)
        second.join(timeout=5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert llm.call_count == 2


def test_failed_turn_does_not_leave_orphaned_user_entry_in_history():
    """A failed turn appends the user message to history before generation
    starts, but the failure means the exchange never completed -- so the
    next successful turn should see a clean user/assistant alternation, not
    two consecutive user entries left over from the failed attempt."""
    llm = LlmThatFailsFirstCallOnly(["ok."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        ws.receive_text()  # transcript
        error_msg = json.loads(ws.receive_text())
        assert error_msg["type"] == "error"

        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        _drain_utterance(ws)

    assert llm.calls[1] == [{"role": "user", "content": "hello world"}]


def test_history_is_trimmed_after_exceeding_cap():
    """Drive enough successful turns through one connection that the history
    cap must have been exceeded and trimmed at least once. Each completed
    turn appends a user and an assistant entry, so the history sent to
    generate() should never grow to reflect every turn ever spoken --
    it should stay bounded to (roughly) the most recent turns."""
    llm = FakeLlm(["ok."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    turn_count = 15
    with client.websocket_connect("/ws/session") as ws:
        for _ in range(turn_count):
            ws.send_bytes(b"\x00\x00" * 100)
            ws.send_text(json.dumps({"type": "end_utterance"}))
            _drain_utterance(ws)

    # If nothing were ever trimmed, the last call would have seen
    # turn_count * 2 - 1 = 29 entries (every prior turn's user+assistant
    # pair, plus this turn's not-yet-answered user message).
    last_history_sent = llm.calls[-1]
    assert len(last_history_sent) < (turn_count * 2 - 1)
    # Trimming only ever removes whole (user, assistant) pairs from the
    # front, so alternation is preserved: the sent history still starts
    # with a user turn and strictly alternates, ending on the just-appended
    # (not yet answered) user turn.
    roles = [message["role"] for message in last_history_sent]
    assert roles[0] == "user"
    assert roles[-1] == "user"
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))
    # The bound is MAX_HISTORY_MESSAGES entries after trimming, plus at most
    # one extra for this turn's user message appended before the next trim.
    assert len(last_history_sent) <= MAX_HISTORY_MESSAGES + 1


def test_error_send_failure_does_not_propagate_out_of_handle_utterance():
    """If even the best-effort error notification fails to send (e.g. the
    socket died before the except block ran), _handle_utterance must not
    raise out and crash the session's message loop."""
    ws = FakeWebSocketErrorSendFails()
    history: list = []
    llm_lock = asyncio.Lock()

    asyncio.run(
        _handle_utterance(
            ws,
            b"\x00\x00" * 100,
            FakeStt(),
            FakeTts(),
            FakeLlmThatFails(),
            llm_lock,
            history,
        )
    )

    # asyncio.run() completing at all (rather than raising) is the main
    # assertion here: the error-path send failure was caught and logged
    # instead of escaping _handle_utterance. Both sends were attempted --
    # the transcript (which succeeded) and the error message (which the
    # fake raises from, simulating a dead socket) -- and the failed turn
    # did not leave history dirty.
    assert json.loads(ws.sent_texts[0])["type"] == "transcript"
    assert len(ws.sent_texts) == 2
    assert history == []


# ---- Strata connection (plan 2026-12-15-strata-connection, Task 2)

from app.llm import LlmUnavailable  # noqa: E402


class StubStt:
    def __init__(self, *transcripts):
        self._transcripts = list(transcripts)

    def transcribe(self, audio):
        return self._transcripts.pop(0)


class RecordingTts:
    def __init__(self):
        self.texts = []

    def speak(self, text):
        self.texts.append(text)
        yield (16000, b"\x00\x01")
        yield (16000, b"\x02\x03")


class LlmUnavailableOnce:
    def __init__(self, deltas):
        self._deltas = deltas
        self.calls = []

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.calls.append(_model_view(history))
        if len(self.calls) == 1:
            raise LlmUnavailable("connection refused")
        yield from self._deltas


def _utter(ws):
    ws.send_bytes(b"\x00\x00" * 100)
    ws.send_text(json.dumps({"type": "end_utterance"}))


def test_model_unavailable_sends_unavailable_text():
    llm = LlmUnavailableOnce(["ok."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        ws.receive_text()  # transcript
        assert json.loads(ws.receive_text()) == {
            "type": "error",
            "message": "I can't reach my model right now.",
        }
        _utter(ws)
        _drain_utterance(ws)

    assert llm.calls[1] == [{"role": "user", "content": "hello world"}]


def test_blank_transcript_skips_model():
    llm = FakeLlm(["ok."])
    client = TestClient(create_app(StubStt("   ", "hello world"), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _, response_texts = _drain_utterance(ws)
        assert response_texts == ["I didn't catch that."]
        assert llm.calls == []

        _utter(ws)
        _drain_utterance(ws)

    assert llm.calls == [[{"role": "user", "content": "hello world"}]]


def test_markdown_is_cleaned_before_speaking_and_storing():
    llm = FakeLlm(["**Yes.** ", "```py\nx=1\n```", " Done."])
    tts = RecordingTts()
    client = TestClient(create_app(FakeStt(), tts, llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _, response_texts = _drain_utterance(ws)
        _utter(ws)
        _drain_utterance(ws)

    # Both sentences are short, so they are spoken together.
    assert response_texts == ["Yes. Done."]
    assert tts.texts[:1] == ["Yes. Done."]
    # History keeps what she wrote (markdown and code included), not the spoken text.
    assert llm.calls[1][1] == {"role": "assistant", "content": "**Yes.** ```py\nx=1\n``` Done."}


def test_code_only_reply_still_completes():
    tts = RecordingTts()
    client = TestClient(create_app(FakeStt(), tts, FakeLlm(["```python\nprint(1)\n```"])))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _, response_texts = _drain_utterance(ws)

    assert response_texts == []
    assert tts.texts == []


def test_connections_do_not_share_history():
    llm = FakeLlm(["ok."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)

    assert llm.calls[1] == [{"role": "user", "content": "hello world"}]


def test_accepts_a_45_second_utterance():
    # The tray app records up to 45 s; the backend must take it.
    llm = FakeLlm(["ok."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))
    one_second = b"\x00\x00" * 16_000

    with client.websocket_connect("/ws/session") as ws:
        for _ in range(45):
            ws.send_bytes(one_second)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        transcript_msg, response_texts = _drain_utterance(ws)

    assert transcript_msg["type"] == "transcript"
    assert response_texts == ["ok."]


def test_blank_follow_up_gets_no_spoken_reply():
    # A cough or a door during conversation mode: no "I didn't catch that."
    llm = FakeLlm(["ok."])
    tts = RecordingTts()
    client = TestClient(create_app(StubStt("   ", "hello world"), tts, llm))

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance", "follow_up": True}))
        assert json.loads(ws.receive_text()) == {"type": "transcript", "text": "   "}
        assert json.loads(ws.receive_text()) == {"type": "response_complete", "written": "", "tools": []}

        _utter(ws)
        _drain_utterance(ws)

    assert tts.texts == ["ok."]
    assert llm.calls == [[{"role": "user", "content": "hello world"}]]


class Rate32kTts:
    def speak(self, text):
        yield (32000, b"\x00\x01")
        yield (32000, b"\x02\x03")


class SilentTts:
    def speak(self, text):
        return iter(())


def test_response_text_carries_sample_rate():
    client = TestClient(create_app(FakeStt(), Rate32kTts(), FakeLlm(["Hello."])))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        ws.receive_text()  # transcript
        msg = json.loads(ws.receive_text())
    assert msg == {"type": "response_text", "text": "Hello.", "sample_rate": 32000}


def test_audio_is_sent_before_sentence_finishes():
    release = threading.Event()
    state = {"first_audio_before_release": None}

    class SlowSecondPieceTts:
        def speak(self, text):
            yield (32000, b"\x00\x01")
            assert release.wait(timeout=5)
            yield (32000, b"\x02\x03")

    safety = threading.Timer(3, release.set)  # never hang the suite if it doesn't stream
    safety.start()
    client = TestClient(create_app(FakeStt(), SlowSecondPieceTts(), FakeLlm(["Hello."])))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        ws.receive_text()  # transcript
        ws.receive_text()  # response_text
        assert ws.receive_bytes() == b"\x00\x01"
        state["first_audio_before_release"] = not release.is_set()
        release.set()
        assert ws.receive_bytes() == b"\x02\x03"
        assert json.loads(ws.receive_text())["type"] == "response_complete"
    safety.cancel()
    assert state["first_audio_before_release"] is True


def test_fixed_reply_uses_speak():
    client = TestClient(create_app(StubStt(""), Rate32kTts(), FakeLlm(["unused."])))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        ws.receive_text()  # transcript
        msg = json.loads(ws.receive_text())
        assert msg == {"type": "response_text", "text": "I didn't catch that.", "sample_rate": 32000}
        assert ws.receive_bytes() == b"\x00\x01"
        assert ws.receive_bytes() == b"\x02\x03"
        assert json.loads(ws.receive_text())["type"] == "response_complete"


def test_sentence_with_no_audio_still_sends_text():
    client = TestClient(create_app(FakeStt(), SilentTts(), FakeLlm(["Hello."])))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        ws.receive_text()  # transcript
        assert json.loads(ws.receive_text()) == {"type": "response_text", "text": "Hello.", "sample_rate": 16000}
        assert json.loads(ws.receive_text())["type"] == "response_complete"


def _wait_until(predicate, timeout=5.0):
    """Archive writes run on the session's own thread after the reply, so poll for them."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class FakeArchive:
    def __init__(self):
        self.calls = []
        self.identities = []

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        self.calls.append(("record", session.client, user_text, assistant_text))
        self.identities.append(identity)

    def end_session(self, session):
        self.calls.append(("end", session.client))


class FailingArchive:
    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        raise RuntimeError("database down")

    def end_session(self, session):
        raise RuntimeError("database down")


def _one_turn(ws):
    ws.send_bytes(b"\x00\x00" * 100)
    ws.send_text(json.dumps({"type": "end_utterance"}))
    messages = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            messages.append(("audio", message["bytes"]))
            continue
        parsed = json.loads(message["text"])
        messages.append((parsed["type"], parsed))
        if parsed["type"] in ("response_complete", "error"):
            return messages


def test_completed_turn_is_recorded_after_response_complete():
    archive = FakeArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi there."]), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("record", "tray", "hello world", "Hi there.") in archive.calls)


def test_recorded_reply_keeps_the_code_that_was_not_spoken():
    reply = ["Here you go.\n", "```python\nprint('zebra42')\n```\n", "That prints hi."]
    archive = FakeArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(reply), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    spoken = [m[1]["text"] for m in messages if m[0] == "response_text"]
    assert spoken and all("zebra42" not in text for text in spoken)
    full = "".join(reply)
    assert _wait_until(lambda: ("record", "tray", "hello world", full) in archive.calls)


def test_blank_transcript_is_not_recorded():
    class BlankStt:
        def transcribe(self, audio):
            return "  "

    archive = FakeArchive()
    client = TestClient(create_app(BlankStt(), FakeTts(), FakeLlm(["x"]), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c for c in archive.calls if c[0] == "record"] == []


def test_error_turn_is_not_recorded():
    archive = FakeArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlmThatFails(), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c for c in archive.calls if c[0] == "record"] == []


def test_disconnect_ends_session():
    archive = FakeArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("end", "tray") in archive.calls)


def test_missing_client_param_is_unknown():
    archive = FakeArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), archive))
    with client.websocket_connect("/ws/session") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("record", "unknown", "hello world", "Hi.") in archive.calls)


def test_archive_failure_does_not_break_reply():
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), FailingArchive()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(2):
            kinds = [kind for kind, _ in _one_turn(ws)]
            assert "response_text" in kinds
            assert "audio" in kinds
            assert kinds[-1] == "response_complete"


class CountingStt:
    def __init__(self):
        self.count = 0

    def transcribe(self, audio, max_no_speech_prob=None):
        self.count += 1
        return f"utterance {self.count}"


class SlowArchive:
    """Each turn takes a second to write, like a database that has stopped answering."""

    def __init__(self, delay=1.0):
        self.delay = delay
        self.calls = []

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        time.sleep(self.delay)
        self.calls.append(("record", user_text))

    def end_session(self, session):
        self.calls.append(("end",))


def test_slow_archive_does_not_delay_the_next_reply():
    archive = SlowArchive()
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(["Hi."]), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        started = time.monotonic()
        kinds = [kind for kind, _ in _one_turn(ws)]
        second_reply_s = time.monotonic() - started
        assert archive.calls == []  # the first write is still sleeping
    assert kinds[-1] == "response_complete"
    assert "audio" in kinds
    assert second_reply_s < 0.5


def test_slow_archive_keeps_turn_order_and_ends_after_the_last_turn():
    archive = SlowArchive(delay=0.2)
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(["Hi."]), archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(3):
            _one_turn(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert archive.calls == [
        ("record", "utterance 1"),
        ("record", "utterance 2"),
        ("record", "utterance 3"),
        ("end",),
    ]


class FakeRecall:
    """Stands in for app.memory.recall.Recall: returns one core fact per call."""

    def __init__(self):
        self.calls = []

    def recall(self, vis, utterance, exclude_conversation_id):
        from app.memory.recall import RecallResult
        from app.memory.store import Fact

        self.calls.append((vis, utterance, exclude_conversation_id))
        fact = Fact(
            id=1, text=f"remembered {len(self.calls)}", owner_layer="friday", core=True,
            similarity=None,
        )
        return RecallResult(core=[fact], facts=[], snippets=[])


class SlowRecall:
    """Blocks until released (or 2 s), like a database that has stopped answering."""

    def __init__(self):
        self.release = threading.Event()

    def recall(self, speaker_id, utterance, exclude_conversation_id):
        self.release.wait(timeout=2.0)
        raise RuntimeError("too late to matter")


class FailingRecall:
    def recall(self, speaker_id, utterance, exclude_conversation_id):
        raise RuntimeError("database down")


IDENTITY = "You are Friday, a voice assistant running on this household's own computer."


class RecallThatBreaks:
    """Succeeds once with Friday's identity as a core fact, then hangs (up to 2 s)
    or fails on every later call."""

    def __init__(self, then: str):
        self.then = then
        self.calls = 0
        self.release = threading.Event()

    def recall(self, speaker_id, utterance, exclude_conversation_id):
        from app.memory.recall import RecallResult
        from app.memory.store import Fact

        self.calls += 1
        if self.calls == 1:
            core = Fact(id=1, text=IDENTITY, owner_layer="friday", core=True, similarity=None)
            snippet_fact = Fact(id=2, text="Sam likes tea.", owner_layer="household",
                                core=False, similarity=0.9)
            return RecallResult(core=[core], facts=[snippet_fact], snippets=[])
        if self.then == "hang":
            self.release.wait(timeout=2.0)
        raise RuntimeError("database down")


class ConversationArchive(FakeArchive):
    """Assigns conversation 42 on the first recorded turn, like the real archive."""

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        session.conversation_id = 42
        super().record_turn(session, identity, user_text, assistant_text, forgotten, interrupted)


def _system_entries(call):
    return [m for m in call if m["role"] == "system"]


def test_memory_block_reaches_the_model_but_not_the_history():
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=FakeRecall()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    first, second = llm.calls
    assert first[0]["role"] == "system"
    assert "remembered 1" in first[0]["content"]
    assert first[1:] == [{"role": "user", "content": "hello world"}]
    assert second[0]["role"] == "system"
    assert "remembered 2" in second[0]["content"]
    assert len(_system_entries(second)) == 1
    assert "remembered 1" not in second[0]["content"]
    assert second[1:] == [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "hello world"},
    ]


def test_slow_first_recall_is_skipped_within_the_budget():
    # No recall has succeeded yet, so there is nothing cached to fall back on.
    recall = SlowRecall()
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=recall))
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            ws.send_bytes(b"\x00\x00" * 100)
            ws.send_text(json.dumps({"type": "end_utterance"}))
            assert json.loads(ws.receive_text())["type"] == "transcript"
            started = time.monotonic()
            first = json.loads(ws.receive_text())
            first_response_s = time.monotonic() - started
            assert first["type"] == "response_text"
            assert first_response_s < 1.0
    finally:
        recall.release.set()
    assert llm.calls == [[{"role": "user", "content": "hello world"}]]


def test_first_recall_error_still_answers():
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=FailingRecall()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        kinds = [kind for kind, _ in _one_turn(ws)]
    assert "response_text" in kinds
    assert kinds[-1] == "response_complete"
    assert llm.calls == [[{"role": "user", "content": "hello world"}]]


def test_identity_survives_a_recall_that_hangs_after_succeeding():
    recall = RecallThatBreaks(then="hang")
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=recall))
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _one_turn(ws)
            ws.send_bytes(b"\x00\x00" * 100)
            ws.send_text(json.dumps({"type": "end_utterance"}))
            assert json.loads(ws.receive_text())["type"] == "transcript"
            started = time.monotonic()
            first = json.loads(ws.receive_text())
            second_response_s = time.monotonic() - started
            assert first["type"] == "response_text"
            assert second_response_s < 1.0  # the gate waited 0.3 s, not the 2 s hang
    finally:
        recall.release.set()
    second = llm.calls[1]
    assert len(_system_entries(second)) == 1
    assert IDENTITY in second[0]["content"]
    assert "Sam likes tea." not in second[0]["content"]  # only core facts are cached


def test_identity_survives_a_recall_error_after_succeeding():
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=RecallThatBreaks("fail")))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        kinds = [kind for kind, _ in _one_turn(ws)]
    assert kinds[-1] == "response_complete"
    second = llm.calls[1]
    assert second[0]["role"] == "system"
    assert IDENTITY in second[0]["content"]
    assert "Sam likes tea." not in second[0]["content"]


def test_cached_core_facts_are_kept_per_speaker():
    from app.server import RecallGate

    gate = RecallGate(RecallThatBreaks(then="fail"))

    async def turns():
        first = await gate.memory_block(visible_layers(1), "hi", None)
        other_speaker = await gate.memory_block(visible_layers(2), "hi", None)
        same_speaker = await gate.memory_block(visible_layers(1), "hi", None)
        return first, other_speaker, same_speaker

    first, other_speaker, same_speaker = asyncio.run(turns())
    assert IDENTITY in first.text
    assert other_speaker.text is None
    assert IDENTITY in same_speaker.text


def test_without_recall_the_history_is_unchanged():
    llm = FakeLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=None))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert llm.calls == [
        [{"role": "user", "content": "hello world"}],
        [
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "hello world"},
        ],
    ]


def test_recall_excludes_the_current_conversation():
    recall = FakeRecall()
    archive = ConversationArchive()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), archive, recall=recall))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        assert _wait_until(lambda: any(c[0] == "record" for c in archive.calls))
        _one_turn(ws)
    assert recall.calls == [
        (visible_layers(1), "hello world", None),
        (visible_layers(1), "hello world", 42),
    ]


def test_turn_is_marked_busy_while_the_model_answers():
    from app.activity import TurnActivity

    activity = TurnActivity()

    class BusyCheckingLlm(FakeLlm):
        saw_busy = False

        def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
            BusyCheckingLlm.saw_busy = activity.busy()
            yield from super().generate(history)

    client = TestClient(create_app(FakeStt(), FakeTts(), BusyCheckingLlm(["Hi."]), activity=activity))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        _drain_utterance(ws)
    assert BusyCheckingLlm.saw_busy is True
    assert not activity.busy()


def test_failed_turn_still_ends_the_activity():
    from app.activity import TurnActivity

    activity = TurnActivity()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlmThatFails(), activity=activity))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))
        ws.receive_text()
        ws.receive_text()
    assert not activity.busy()


# --- spoken memory corrections ---


class FakeCorrector:
    """Stands in for app.memory.corrector.Corrector."""

    def __init__(self, outcome=None, error=None, delay=0.0):
        from app.memory.corrections import CorrectionOutcome

        self.outcome = outcome or CorrectionOutcome(attempted=True)
        self.error = error
        self.delay = delay
        self.calls = []

    def correct(self, speaker_id, conversation_id, request, recent, should_stop=None, **kw):
        self.kwargs = kw
        self.calls.append((speaker_id, conversation_id, request, list(recent)))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.outcome


class FormArchive:
    """Records the forgotten flag too, in order, and can be slow on the first write."""

    def __init__(self, first_delay=0.0):
        self.first_delay = first_delay
        self.calls = []
        self.identities = []

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        if self.first_delay and not self.calls:
            time.sleep(self.first_delay)
        self.calls.append(("record", user_text, forgotten))
        self.identities.append(identity)

    def end_session(self, session):
        self.calls.append(("end",))


class ScriptedStt:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.limits = []

    def transcribe(self, audio, max_no_speech_prob=None):
        self.limits.append(max_no_speech_prob)
        return self.texts.pop(0)


def _outcome(**kw):
    from app.memory.corrections import CorrectionOutcome

    return CorrectionOutcome(attempted=True, **kw)


def _correction_app(stt, llm, corrector, archive=None, recall=None):
    archive = archive if archive is not None else FormArchive()
    return TestClient(create_app(stt, FakeTts(), llm, archive, recall=recall, corrector=corrector))


def _notes(call):
    return [m["content"] for m in call if m["role"] == "system" and "Memory change" in m["content"]]


def test_ordinary_turn_never_calls_the_corrector():
    corrector = FakeCorrector()
    client = _correction_app(ScriptedStt("what is the weather"), FakeLlm(["Sunny."]), corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert corrector.calls == []


def test_no_operations_means_no_note():
    corrector = FakeCorrector(_outcome())
    llm = FakeLlm(["Okay."])
    archive = FormArchive()
    client = _correction_app(ScriptedStt("forget I said that"), llm, corrector, archive)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert len(corrector.calls) == 1
    assert _notes(llm.calls[0]) == []
    assert _wait_until(lambda: ("record", "forget I said that", False) in archive.calls)


def test_correction_note_reaches_the_model():
    corrector = FakeCorrector(_outcome(remembered=["The user likes tea."]))
    llm = FakeLlm(["Noted."])
    client = _correction_app(
        ScriptedStt("remember that I like tea"), llm, corrector, recall=FakeRecall()
    )
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    call = llm.calls[0]
    assert [m["role"] for m in call] == ["system", "system", "user"]
    assert "remembered 1" in call[0]["content"]  # the memory block comes first
    assert "Saved: The user likes tea." in call[1]["content"]


def test_failed_correction_tells_friday():
    corrector = FakeCorrector(error=RuntimeError("boom"))
    llm = FakeLlm(["Sorry."])
    client = _correction_app(ScriptedStt("forget my secret"), llm, corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        kinds = [k for k, _ in _one_turn(ws)]
    assert kinds[-1] == "response_complete"
    assert "couldn't change your memory" in _notes(llm.calls[0])[0]


def test_failed_correction_turn_is_archived_as_a_stub():
    corrector = FakeCorrector(error=RuntimeError("boom"))
    archive = FormArchive()
    stt = ScriptedStt("forget my secret", "what now")
    llm = FakeLlm(["Sorry."])
    client = _correction_app(stt, llm, corrector, archive)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert archive.calls[0] == ("record", "forget my secret", True)
    # Not kept in the session history either.
    assert all("secret" not in m["content"] for m in llm.calls[1])


def test_correction_timeout_is_a_failed_outcome(monkeypatch):
    import app.server as server

    monkeypatch.setattr(server, "CORRECTION_TIMEOUT_SECONDS", 0.05)
    corrector = FakeCorrector(delay=0.5)
    llm = FakeLlm(["Sorry."])
    archive = FormArchive()
    client = _correction_app(ScriptedStt("forget my secret"), llm, corrector, archive)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert "couldn't change your memory" in _notes(llm.calls[0])[0]
    assert _wait_until(lambda: ("record", "forget my secret", True) in archive.calls)


def test_forget_purges_session_history():
    corrector = FakeCorrector(_outcome(forgot_facts=1, forgot_exchanges=1, terms=("new job",),
                                       forget_requested=True))
    corrector_ready = {"on": False}
    original = corrector.correct

    def correct(*a, **k):
        if not corrector_ready["on"]:
            raise AssertionError("only called on the forget turn")
        return original(*a, **k)

    corrector.correct = correct
    llm = FakeLlm(["Okay."])
    stt = ScriptedStt("I might take a new job", "forget the new job", "what's up")
    client = _correction_app(stt, llm, corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        corrector_ready["on"] = True
        _one_turn(ws)
        _one_turn(ws)
    third = [m["content"] for m in llm.calls[2] if m["role"] != "system"]
    assert third == ["what's up"]
    assert "Forgotten: 1 saved facts" in _notes(llm.calls[1])[0]


def test_an_exchange_the_archive_blanked_leaves_the_session_history_too():
    """Blanked for being like the forgotten fact, with none of the terms in it."""
    from app.memory.corrections import CorrectionOutcome

    class Timed(FormArchive):
        ats = []

        def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                        interrupted=False, at=None, no_extract=False):
            super().record_turn(session, identity, user_text, assistant_text, forgotten, interrupted)
            self.ats.append(at)

    archive = Timed()

    class Forgets(FakeCorrector):
        def correct(self, *a, **k):
            return CorrectionOutcome(attempted=True, forget_requested=True, forgot_facts=1,
                                     forgot_exchanges=1, blanked_turns=archive.ats[:1])

    llm = FakeLlm(["Okay."])
    stt = ScriptedStt("I start working on Monday", "what's for dinner", "forget the new job", "what's up")
    with _correction_app(stt, llm, Forgets(), archive).websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(4):
            _one_turn(ws)
    last = [m["content"] for m in llm.calls[3] if m["role"] != "system"]
    assert last == ["what's for dinner", "Okay.", "what's up"]


def test_forget_turn_is_archived_as_a_forgotten_stub():
    corrector = FakeCorrector(_outcome(forgot_facts=1, forget_requested=True, terms=("tea",)))
    archive = FormArchive()
    client = _correction_app(ScriptedStt("forget the tea"), FakeLlm(["Done."]), corrector, archive)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: ("record", "forget the tea", True) in archive.calls)


def test_forget_waits_for_earlier_archive_writes():
    order = []
    corrector = FakeCorrector(_outcome(forget_requested=True))
    original = corrector.correct

    def correct(*a, **k):
        order.append("correct")
        return original(*a, **k)

    corrector.correct = correct

    class OrderedArchive(FormArchive):
        def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                        interrupted=False, at=None, no_extract=False):
            super().record_turn(session, identity, user_text, assistant_text, forgotten, interrupted)
            order.append(("record", user_text))

    archive = OrderedArchive(first_delay=0.3)
    client = _correction_app(
        ScriptedStt("hello there", "forget that"), FakeLlm(["Hi."]), corrector, archive
    )
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert order[:2] == [("record", "hello there"), "correct"]


def test_correction_clears_cached_core_facts():
    recall = RecallThatBreaks("fail")
    corrector = FakeCorrector(_outcome(fixed=["Sam likes coffee."]))
    llm = FakeLlm(["Okay."])
    stt = ScriptedStt("hello", "that's wrong, Sam likes coffee")
    client = _correction_app(stt, llm, corrector, recall=recall)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    # The first turn cached Friday's identity; the correction dropped it, so the
    # failing recall on turn two leaves no memory block, only the note.
    assert not any(IDENTITY in m["content"] for m in llm.calls[1] if m["role"] == "system")
    assert any(IDENTITY in m["content"] for m in llm.calls[0] if m["role"] == "system")


class StoppableCorrector:
    """Waits for the stop signal, like a model request that should be abandoned."""

    def __init__(self):
        self.stopped = threading.Event()
        self.applied = False

    def correct(self, speaker_id, conversation_id, request, recent, should_stop=None, **kw):
        self.kwargs = kw
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if should_stop():
                self.stopped.set()
                raise RuntimeError("stopped")
            time.sleep(0.01)
        self.applied = True
        return _outcome()


def test_correction_timeout_stops_the_request(monkeypatch):
    import app.server as server

    monkeypatch.setattr(server, "CORRECTION_TIMEOUT_SECONDS", 0.1)
    corrector = StoppableCorrector()
    client = _correction_app(ScriptedStt("forget my secret"), FakeLlm(["Sorry."]), corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert corrector.stopped.wait(2)
    assert not corrector.applied


def test_failed_correction_clears_cached_core_facts():
    recall = RecallThatBreaks("fail")
    corrector = FakeCorrector(error=RuntimeError("boom"))
    llm = FakeLlm(["Okay."])
    client = _correction_app(
        ScriptedStt("hello", "forget my secret"), llm, corrector, recall=recall
    )
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert not any(IDENTITY in m["content"] for m in llm.calls[1] if m["role"] == "system")


def test_corrector_gets_the_conversation_id_of_an_earlier_pending_write():
    class IdArchive(FormArchive):
        def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                        interrupted=False, at=None, no_extract=False):
            time.sleep(0.2)
            session.conversation_id = 42
            super().record_turn(session, identity, user_text, assistant_text, forgotten, interrupted)

    corrector = FakeCorrector()
    client = _correction_app(
        ScriptedStt("hello there", "forget that"), FakeLlm(["Hi."]), corrector, IdArchive()
    )
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert corrector.calls[0][1] == 42


def test_forget_drops_pair_where_only_friday_reply_mentions_the_term():
    corrector = FakeCorrector(_outcome(forgot_facts=1, forgot_exchanges=1, terms=("Jenna",),
                                       forget_requested=True))
    ready = {"on": False}
    original = corrector.correct

    def correct(*a, **k):
        if not ready["on"]:
            raise AssertionError("only called on the forget turn")
        return original(*a, **k)

    corrector.correct = correct
    llm = FakeLlm(["Maybe visit Jenna.", "Okay.", "Fine."])
    stt = ScriptedStt("what should I do", "forget Jenna", "what's up")
    client = _correction_app(stt, llm, corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        ready["on"] = True
        _one_turn(ws)
        _one_turn(ws)
    third = [m["content"] for m in llm.calls[2] if m["role"] != "system"]
    assert third == ["what's up"]


def test_forget_that_drops_the_last_exchange_from_history():
    corrector = FakeCorrector(_outcome(forgot_exchanges=1, forgot_last_exchange=True,
                                       forget_requested=True))
    ready = {"on": False}
    original = corrector.correct

    def correct(*a, **k):
        if not ready["on"]:
            raise AssertionError("only called on the forget turn")
        return original(*a, **k)

    corrector.correct = correct
    llm = FakeLlm(["Hi."])
    stt = ScriptedStt("hello", "secret stuff", "forget that", "what's up")
    client = _correction_app(stt, llm, corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
        ready["on"] = True
        _one_turn(ws)
        _one_turn(ws)
    last = [m["content"] for m in llm.calls[3] if m["role"] != "system"]
    assert last == ["hello", "Hi.", "what's up"]


def _history_app(outcome, stt_texts, replies):
    corrector = FakeCorrector(outcome)
    ready = {"on": False}
    original = corrector.correct

    def correct(*a, **k):
        if not ready["on"]:
            raise AssertionError("only called on the forget turn")
        return original(*a, **k)

    corrector.correct = correct
    llm = FakeLlm(replies)
    client = _correction_app(ScriptedStt(*stt_texts), llm, corrector)
    return client, llm, ready


def test_forget_that_with_terms_matching_the_last_exchange_keeps_the_one_before():
    client, llm, ready = _history_app(
        _outcome(forgot_exchanges=1, forgot_last_exchange=True, forget_requested=True,
                 terms=("two",)),
        ["secret one", "secret two", "forget that", "what's up"], ["Hi."])
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
        ready["on"] = True
        _one_turn(ws)
        _one_turn(ws)
    last = [m["content"] for m in llm.calls[3] if m["role"] != "system"]
    assert last == ["secret one", "Hi.", "what's up"]


def test_forget_without_last_exchange_or_matching_terms_leaves_history():
    client, llm, ready = _history_app(
        _outcome(forget_requested=True, terms=("zzzz",)),
        ["hello", "forget zzzz", "what's up"], ["Hi."])
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        ready["on"] = True
        _one_turn(ws)
        _one_turn(ws)
    last = [m["content"] for m in llm.calls[2] if m["role"] != "system"]
    assert last == ["hello", "Hi.", "what's up"]


def test_unchanged_correction_tells_friday_nothing_changed():
    corrector = FakeCorrector(_outcome())
    llm = FakeLlm(["Okay."])
    client = _correction_app(ScriptedStt("can you change that"), llm, corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    systems = [m["content"] for m in llm.calls[0] if m["role"] == "system"]
    assert any("No change was made to your memory" in s for s in systems)


# --- barge-in: probe, cancel, archive what was played ---

PROBE = {"type": "maybe_interrupt", "audio": base64.b64encode(b"\x00\x00" * 16000).decode()}
TRAY_PLAYED = "/ws/session?client=tray&played=1"
THREE = ["One two three four. ", "Five six seven eight. ", "Nine ten eleven twelve."]


class GatedLlm:
    """Writes its first sentence, then keeps the stream open (yielding empty
    deltas, like a model that is still thinking) until the gate opens or 5 s
    pass, then writes the rest. Records whether the server closed the stream
    before it finished."""

    def __init__(self, first="One two three four. ", rest=("Five six seven eight.",)):
        self.first = first
        self.rest = rest
        self.gate = threading.Event()
        self.closed_early = threading.Event()
        self.finished = False
        self.calls = []

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.calls.append(_model_view(history))
        try:
            yield self.first
            deadline = time.monotonic() + 5
            while not self.gate.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
                yield ""
            yield from self.rest
            self.finished = True
        except GeneratorExit:
            self.closed_early.set()
            raise


class FlagArchive:
    def __init__(self):
        self.calls = []
        self.stamps = []

    def record_turn(self, session, identity, user_text, assistant_text, forgotten=False,
                    interrupted=False, at=None, no_extract=False):
        self.calls.append(("record", user_text, assistant_text, forgotten, interrupted))
        self.stamps.append(at)

    def end_session(self, session):
        self.calls.append(("end",))


def _receive_until_complete(ws):
    """Every message up to and including response_complete, audio as ("audio", bytes)."""
    out = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            out.append(("audio", message["bytes"]))
            continue
        parsed = json.loads(message["text"])
        out.append((parsed["type"], parsed))
        if parsed["type"] in ("response_complete", "error"):
            return out


def _first_sentence(ws):
    assert json.loads(ws.receive_text())["type"] == "transcript"
    assert json.loads(ws.receive_text())["type"] == "response_text"
    ws.receive_bytes()
    ws.receive_bytes()


def _records(archive):
    return [c for c in archive.calls if c[0] == "record"]


def test_session_receives_while_turn_runs():
    llm = GatedLlm()
    client = TestClient(create_app(ScriptedStt("hello world", ""), FakeTts(), llm))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        # The reply cannot finish until the gate opens, so an answer to the probe
        # before response_complete means the session kept receiving mid-turn.
        assert json.loads(ws.receive_text()) == {"type": "resume"}
        assert not llm.finished
        llm.gate.set()
        kinds = [k for k, _ in _receive_until_complete(ws)]
    assert kinds[-1] == "response_complete"


def test_probe_with_words_confirms_and_cancels_generation():
    llm = GatedLlm()
    client = TestClient(create_app(ScriptedStt("hello world", "wait"), FakeTts(), llm))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        messages = _receive_until_complete(ws)
    kinds = [k for k, _ in messages]
    assert "interrupt_confirmed" in kinds
    assert kinds[-1] == "response_complete"
    after = kinds[kinds.index("interrupt_confirmed") + 1:]
    assert after == ["response_complete"]  # nothing more of the reply after the confirmation
    assert llm.closed_early.wait(2)
    assert not llm.finished


def test_probe_only_counts_text_whisper_is_sure_is_speech():
    from app import server

    stt = ScriptedStt("hello world", "wait")
    client = TestClient(create_app(stt, FakeTts(), GatedLlm()))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        _receive_until_complete(ws)
    # The turn itself is transcribed as before; the probe drops anything Whisper
    # rates as likely noise (a cough heard as "Thank you." on 2026-12-19).
    assert stt.limits == [None, server.PROBE_MAX_NO_SPEECH_PROB]
    assert server.PROBE_MAX_NO_SPEECH_PROB == 0.15


def test_probe_without_words_resumes():
    llm = GatedLlm()
    client = TestClient(create_app(ScriptedStt("hello world", ""), FakeTts(), llm))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        assert json.loads(ws.receive_text()) == {"type": "resume"}
        llm.gate.set()
        messages = _receive_until_complete(ws)
    texts = [m["text"] for k, m in messages if k == "response_text"]
    assert texts == ["Five six seven eight."]
    assert llm.finished
    assert not llm.closed_early.is_set()


def test_probe_when_no_turn_is_running_still_gets_an_answer():
    client = TestClient(create_app(ScriptedStt("hello world", "stop"), FakeTts(), FakeLlm(["Hi."])))
    with client.websocket_connect("/ws/session") as ws:
        _one_turn(ws)
        ws.send_text(json.dumps(PROBE))
        assert json.loads(ws.receive_text()) == {"type": "interrupt_confirmed"}


def test_unreadable_probe_resumes():
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."])))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_text(json.dumps({"type": "maybe_interrupt", "audio": "not base64!"}))
        assert json.loads(ws.receive_text()) == {"type": "resume"}
        ws.send_text(json.dumps({"type": "maybe_interrupt"}))
        assert json.loads(ws.receive_text()) == {"type": "resume"}


def test_played_trims_pending_turn():
    archive = FlagArchive()
    llm = FakeLlm(THREE)
    client = TestClient(create_app(CountingStt(), FakeTts(), llm, archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        messages = _one_turn(ws)
        assert [m["text"] for k, m in messages if k == "response_text"] == [
            "One two three four.", "Five six seven eight.", "Nine ten eleven twelve."]
        ws.send_text(json.dumps({"type": "played", "sentences": 1, "complete": False}))
        assert _wait_until(lambda: _records(archive))
        _one_turn(ws)
    assert _records(archive)[0] == ("record", "utterance 1", "One two three four.", False, True)
    assert llm.calls[1] == [
        {"role": "user", "content": "utterance 1"},
        {"role": "assistant", "content": "One two three four. (cut off)"},
        {"role": "user", "content": "utterance 2"},
    ]


def test_played_complete_archives_full_reply():
    reply = ["Here you go, a tiny program.\n", "```python\nprint('zebra42')\n```\n",
             "That prints a word."]
    archive = FlagArchive()
    llm = FakeLlm(reply)
    client = TestClient(create_app(CountingStt(), FakeTts(), llm, archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _one_turn(ws)
        ws.send_text(json.dumps({"type": "played", "sentences": 2, "complete": True}))
        assert _wait_until(lambda: _records(archive))
        _one_turn(ws)
    assert _records(archive)[0] == ("record", "utterance 1", "".join(reply), False, False)
    history_reply = llm.calls[1][1]["content"]
    assert "zebra42" in history_reply and "(cut off)" not in history_reply


def test_pending_turn_archived_on_next_utterance_and_on_disconnect():
    archive = FlagArchive()
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(["Hi there, how are you."]),
                                   archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _one_turn(ws)
        time.sleep(0.1)
        assert _records(archive) == []  # waiting for played or the next utterance
        _one_turn(ws)
        assert _wait_until(lambda: len(_records(archive)) == 1)
        time.sleep(0.1)
        assert [r[1] for r in _records(archive)] == ["utterance 1"]
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert archive.calls == [
        ("record", "utterance 1", "Hi there, how are you.", False, False),
        ("record", "utterance 2", "Hi there, how are you.", False, False),
        ("end",),
    ]


def test_played_is_applied_exactly_once():
    archive = FlagArchive()
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(THREE), archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _one_turn(ws)
        ws.send_text(json.dumps({"type": "played", "sentences": 1, "complete": False}))
        ws.send_text(json.dumps({"type": "played", "sentences": 3, "complete": True}))
        _one_turn(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert [r[1:] for r in _records(archive)] == [
        ("utterance 1", "One two three four.", False, True),
        ("utterance 2", "".join(THREE), False, False),
    ]


def test_played_sent_before_the_cancelled_turn_finishes_is_applied():
    archive = FlagArchive()
    llm = GatedLlm()
    client = TestClient(create_app(ScriptedStt("hello world", "wait", "next"), FakeTts(), llm,
                                   archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        # The client stops at once and reports, maybe before response_complete.
        ws.send_text(json.dumps({"type": "played", "sentences": 0, "complete": False}))
        _receive_until_complete(ws)
        assert _wait_until(lambda: _records(archive))
    assert _records(archive)[0] == ("record", "hello world", "", False, True)


def test_cancelled_turn_without_played_keeps_only_what_was_sent():
    archive = FlagArchive()
    llm = GatedLlm()
    client = TestClient(create_app(ScriptedStt("hello world", "wait", "next"), FakeTts(), llm,
                                   archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _utter(ws)
        _first_sentence(ws)
        ws.send_text(json.dumps(PROBE))
        _receive_until_complete(ws)
        _one_turn(ws)
    assert _records(archive)[0] == ("record", "hello world", "One two three four.", False, True)
    assert llm.calls[1][1] == {"role": "assistant", "content": "One two three four. (cut off)"}


def test_forget_turn_still_leaves_no_trace_when_interrupted():
    corrector = FakeCorrector(_outcome(forgot_facts=1, forget_requested=True, terms=("tea",)))
    archive = FlagArchive()
    llm = FakeLlm(THREE)
    client = _correction_app(ScriptedStt("forget the tea", "what's up"), llm, corrector, archive)
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _one_turn(ws)
        ws.send_text(json.dumps({"type": "played", "sentences": 1, "complete": False}))
        assert _wait_until(lambda: _records(archive))
        corrector.outcome = _outcome()
        _one_turn(ws)
    assert _records(archive)[0][1] == "forget the tea"
    assert _records(archive)[0][3] is True  # forgotten: a stub
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"] == ["what's up"]


def test_generation_stops_when_cancelled_and_reports_what_was_made():
    import queue

    from app.server import _generate_and_synthesize

    cancel = threading.Event()

    class CancellingTts:
        def speak(self, text):
            yield (16000, b"\x00\x01")
            cancel.set()  # the user barges in while the first sentence is voiced
            yield (16000, b"\x02\x03")
            yield (16000, b"\x04\x05")

    llm = GatedLlm(first="One two three four. ", rest=("Five six seven eight.",))
    results: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, CancellingTts(), [], results, cancel)
    items = []
    while not results.empty():
        items.append(results.get())
    assert [k for k, _, _ in items] == ["sentence", "audio", "audio", "done"]
    assert items[-1][1] == (["One two three four."], "One two three four. ")
    assert llm.closed_early.is_set()
    assert not llm.finished


def test_without_the_played_opt_in_each_turn_is_archived_when_it_ends():
    archive = FlagArchive()
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(THREE), archive))
    with client.websocket_connect("/ws/session?client=browser") as ws:
        _one_turn(ws)
        assert _wait_until(lambda: _records(archive))
        # A played report means nothing to a session that didn't opt in.
        ws.send_text(json.dumps({"type": "played", "sentences": 1, "complete": False}))
        _one_turn(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert [r[1:] for r in _records(archive)] == [
        ("utterance 1", "".join(THREE), False, False),
        ("utterance 2", "".join(THREE), False, False),
    ]


def test_late_finalization_keeps_the_time_the_turn_ended():
    from datetime import datetime, timezone

    archive = FlagArchive()
    client = TestClient(create_app(CountingStt(), FakeTts(), FakeLlm(THREE), archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        _one_turn(ws)
        ended = datetime.now(timezone.utc)
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "played", "sentences": 3, "complete": True}))
        assert _wait_until(lambda: _records(archive))
    stamp = archive.stamps[0]
    assert stamp is not None
    assert abs((ended - stamp).total_seconds()) < 0.2


def test_a_crashed_turn_is_reported_and_the_session_keeps_going(monkeypatch):
    import app.server as server

    real = server._handle_utterance
    calls = {"n": 0}

    async def crash_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("bug in the turn")
        return await real(*args, **kwargs)

    monkeypatch.setattr(server, "_handle_utterance", crash_once)
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi there, how are you."])))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        assert json.loads(ws.receive_text()) == {"type": "error", "message": "bug in the turn"}
        kinds = [k for k, _ in _one_turn(ws)]
    assert kinds[-1] == "response_complete"


def test_disconnect_mid_reply_cancels_generation():
    llm = GatedLlm()
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _first_sentence(ws)
    assert llm.closed_early.wait(2)  # well before the 5 s gate
    assert not llm.finished


def _leaves_mid_reply(app, query, leave_when):
    """A session whose client goes away once `leave_when(sent)` is true: from then
    on every send fails, as on the real server."""
    async def go():
        inbox, sent, gone = asyncio.Queue(), [], asyncio.Event()
        for message in ({"type": "websocket.connect"},
                        {"type": "websocket.receive", "bytes": b"\x00\x00" * 100},
                        {"type": "websocket.receive", "text": json.dumps({"type": "end_utterance"})}):
            inbox.put_nowait(message)

        async def send(message):
            if gone.is_set():
                raise OSError("the client has gone")
            sent.append(message)
            if leave_when(sent):
                gone.set()
                inbox.put_nowait({"type": "websocket.disconnect", "code": 1006})

        scope = {"type": "websocket", "path": "/ws/session", "raw_path": b"/ws/session", "root_path": "",
                 "query_string": query.encode(), "headers": [], "subprotocols": [], "scheme": "ws",
                 "client": ("test", 1), "server": ("test", 80), "state": {}}
        await asyncio.wait_for(app(scope, inbox.get, send), 10)
    asyncio.run(go())


def _sent_a(kind):
    return lambda sent: any(json.loads(m["text"])["type"] == kind for m in sent if m.get("text"))


@pytest.mark.parametrize("query", ["client=tray&played=1", "client=browser"])
def test_a_client_that_leaves_mid_reply_keeps_the_exchange_as_cut_off(query):
    archive, llm = FlagArchive(), GatedLlm()
    _leaves_mid_reply(create_app(FakeStt(), FakeTts(), llm, archive), query, _sent_a("response_text"))
    assert archive.calls == [("record", "hello world", "One two three four.", False, True), ("end",)]
    assert not llm.finished


def test_a_client_that_leaves_before_the_reply_keeps_what_was_said():
    archive = FlagArchive()
    _leaves_mid_reply(create_app(FakeStt(), FakeTts(), GatedLlm(), archive), "client=tray&played=1", _sent_a("transcript"))
    assert archive.calls == [("record", "hello world", "", False, True), ("end",)]


def test_a_forget_leaves_no_trace_when_the_client_leaves_too():
    corrector = FakeCorrector(_outcome(forgot_facts=1, forget_requested=True, terms=("tea",)))
    archive = FlagArchive()
    app = _correction_app(ScriptedStt("forget the tea"), GatedLlm(), corrector, archive).app
    _leaves_mid_reply(app, "client=tray&played=1", _sent_a("response_text"))
    (record,) = _records(archive)
    assert record[1] == "forget the tea" and record[3] is True


def test_late_played_for_the_previous_turn_is_ignored():
    archive = FlagArchive()
    llm = GatedLlm()
    client = TestClient(create_app(CountingStt(), FakeTts(), llm, archive))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        llm.gate.set()
        _one_turn(ws)
        llm.gate.clear()
        _utter(ws)  # turn 2 starts and waits at the gate
        # A report for turn 1 that came too late must not trim turn 2.
        ws.send_text(json.dumps({"type": "played", "sentences": 0, "complete": False}))
        time.sleep(0.1)
        llm.gate.set()
        _receive_until_complete(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    full = "One two three four. Five six seven eight."
    assert [r[1:] for r in _records(archive)] == [
        ("utterance 1", full, False, False),
        ("utterance 2", full, False, False),
    ]


def test_cancel_before_the_first_delta_stops_generation():
    import queue

    from app.llm import LlmInterrupted
    from app.server import _generate_and_synthesize

    class ThinkingLlm:
        """Takes long to write its first word, stopping when asked, like Strata."""

        def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if should_stop():
                    raise LlmInterrupted("stopped while the model was answering")
                time.sleep(0.01)
            yield "Too late to matter now."

    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    results: queue.Queue = queue.Queue()
    started = time.monotonic()
    _generate_and_synthesize(ThinkingLlm(), FakeTts(), [], results, cancel)
    assert time.monotonic() - started < 1
    assert results.get_nowait() == ("done", ([], ""), None)


def test_server_shutdown_mid_turn_still_closes_the_conversation():
    # On shutdown every task is cancelled, the running turn included, so
    # waiting for it raises CancelledError; the session must still clean up.
    release = threading.Event()

    class BlockingStt:
        def transcribe(self, audio, max_no_speech_prob=None):
            release.wait(5)
            return "hello world"

    class ShutdownSocket:
        query_params = {"client": "tray", "played": "1"}
        headers = {}

        def __init__(self):
            self._steps = [
                {"type": "websocket.receive", "bytes": b"\x00\x00" * 100},
                {"type": "websocket.receive", "text": json.dumps({"type": "end_utterance"})},
            ]

        async def accept(self):
            pass

        async def receive(self):
            if self._steps:
                return self._steps.pop(0)
            await asyncio.sleep(0.05)  # the turn is now waiting on the STT thread
            for task in asyncio.all_tasks():
                if task is not asyncio.current_task():
                    task.cancel()
            raise asyncio.CancelledError

        async def send_text(self, data):
            pass

        async def send_bytes(self, data):
            pass

    archive = FakeArchive()
    app = create_app(BlockingStt(), FakeTts(), FakeLlm(["Hi."]), archive)
    session = next(r.endpoint for r in app.router.routes if getattr(r, "path", "") == "/ws/session")

    async def run():
        try:
            await session(ShutdownSocket())
        except asyncio.CancelledError:
            return "cancelled"
        finally:
            release.set()  # lets asyncio.run's executor shutdown finish
        return "returned"

    outcome = asyncio.run(run())
    assert outcome == "cancelled"
    assert ("end", "tray") in archive.calls


# ---- Streamed turns (full duplex step 2, Task 3)

def _pcm(amplitude, seconds):
    """16 kHz mono int16 at a constant level: RMS equals the amplitude."""
    return np.full(int(round(seconds * 16000)), amplitude, dtype=np.int16).tobytes()


def _stream_start(ws, turn_id, follow_up=False, **extra):
    ws.send_text(json.dumps(
        {"type": "turn_start", "turn_id": turn_id, "follow_up": follow_up, **extra}
    ))


def _next_message(ws):
    """The next text message, skipping in-progress transcripts (whether one
    lands before the end of turn depends on thread timing)."""
    while True:
        message = json.loads(ws.receive_text())
        if message["type"] != "partial_transcript":
            return message


class RecordingStt:
    """Final STT: records how many seconds of audio each call saw."""

    def __init__(self, text="hello world"):
        self.text = text
        self.seconds = []

    def transcribe(self, audio, max_no_speech_prob=None):
        self.seconds.append(len(audio) / 16000)
        return self.text


class FixedPartialStt:
    def __init__(self, text="hel"):
        self.text = text

    def transcribe(self, audio, max_no_speech_prob=None):
        return self.text


class BlockingPartialStt:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def transcribe(self, audio, max_no_speech_prob=None):
        self.started.set()
        self.release.wait(5)
        self.finished.set()
        return "late words"


def _streaming_app(stt=None, partial_stt=None, archive=None, reply=("Hi there.",)):
    stt = stt if stt is not None else RecordingStt()
    partial_stt = partial_stt if partial_stt is not None else FixedPartialStt()
    return create_app(stt, FakeTts(), FakeLlm(list(reply)), archive, partial_stt=partial_stt)


def _drain_reply(ws):
    """After a kept turn's turn_end: transcript, the reply, response_complete."""
    transcript = _next_message(ws)
    assert transcript["type"] == "transcript"
    texts = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            continue
        parsed = json.loads(message["text"])
        if parsed["type"] == "partial_transcript":
            continue
        if parsed["type"] == "response_complete":
            return transcript, texts
        assert parsed["type"] == "response_text"
        texts.append(parsed["text"])


# "hello world" does not sound finished, so the fallback waits 3.0 s. 3.1 s
# rather than 3.0 s of silence where the speech before it is not a whole
# number of 80 ms chunks: the chunk that holds the speech's tail counts as
# voiced, so 3.0 s more audio leaves only 2.94 s of whole silent chunks.
SILENCE_TO_END = 3.1


def test_streamed_turn_ends_on_silence_and_answers():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript == {"type": "transcript", "text": "hello world"}
    assert texts == ["Hi there."]
    assert stt.seconds == [1.0 + SILENCE_TO_END]


def test_streamed_turn_with_too_little_speech_is_dropped():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.4))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
    assert len(stt.seconds) == 1  # transcribed to see whether it named her; it didn't


def test_partial_transcripts_arrive_while_speaking():
    client = TestClient(_streaming_app(partial_stt=FixedPartialStt("hel")))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.56))
        assert json.loads(ws.receive_text()) == {
            "type": "partial_transcript", "turn_id": 1, "text": "hel",
        }
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}


def test_blank_partial_transcript_is_not_sent():
    client = TestClient(_streaming_app(partial_stt=FixedPartialStt("  ")))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.56))
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        first = json.loads(ws.receive_text())
        assert first == {"type": "turn_end", "turn_id": 1, "dropped": True}


def test_client_end_utterance_ends_the_stream():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance", "turn_id": 1}))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript["text"] == "hello world"
    assert texts == ["Hi there."]
    assert stt.seconds == [1.0]


def test_turn_cancel_drops_the_stream():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.3))
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
    assert stt.seconds == []


def test_late_end_utterance_for_an_ended_turn_is_ignored():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 1.0) + _pcm(0, SILENCE_TO_END))
        assert json.loads(ws.receive_text()) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        _drain_reply(ws)
        ws.send_text(json.dumps({"type": "end_utterance", "turn_id": 1}))
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        _stream_start(ws, 2)
        ws.send_bytes(_pcm(1000, 1.0) + _pcm(0, SILENCE_TO_END))
        assert json.loads(ws.receive_text()) == {"type": "turn_end", "turn_id": 2, "dropped": False}
        _drain_reply(ws)
    assert len(stt.seconds) == 2


def test_partial_finishing_after_turn_end_is_not_sent():
    partial = BlockingPartialStt()
    client = TestClient(_streaming_app(partial_stt=partial))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, 1.0))
            assert partial.started.wait(5)
            ws.send_bytes(_pcm(0, SILENCE_TO_END))
            assert json.loads(ws.receive_text()) == {
                "type": "turn_end", "turn_id": 1, "dropped": False,
            }
            partial.release.set()
            assert partial.finished.wait(5)
            seen = [json.loads(ws.receive_text())["type"]]
            while seen[-1] != "response_complete":
                message = ws.receive()
                if message.get("text") is not None:
                    seen.append(json.loads(message["text"])["type"])
            # Anything the late transcript sent would come before turn 2's turn_end.
            _stream_start(ws, 2)
            ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 2}))
            following = json.loads(ws.receive_text())
    finally:
        partial.release.set()
    assert "partial_transcript" not in seen
    assert following == {"type": "turn_end", "turn_id": 2, "dropped": True}


def test_disconnect_mid_stream_archives_nothing():
    archive = FakeArchive()
    client = TestClient(_streaming_app(archive=archive))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 1.0))
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c for c in archive.calls if c[0] == "record"] == []


def test_old_end_utterance_flow_still_works():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        transcript_msg, response_texts = _drain_utterance(ws)
    assert transcript_msg == {"type": "transcript", "text": "hello world"}
    assert response_texts == ["Hi there."]
    assert stt.seconds == [1.0]


def test_pre_roll_wake_word_alone_is_dropped():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1, pre_roll_bytes=16000, pre_roll_voiced_seconds=0.0)
        ws.send_bytes(_pcm(5000, 0.5))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
    assert len(stt.seconds) == 1  # transcribed to see whether it named her; it didn't


class RaisingStt:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, max_no_speech_prob=None):
        self.calls += 1
        raise RuntimeError("stt broke")


def _short_wake_turn(stt, follow_up=False, end=None):
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1, follow_up=follow_up, pre_roll_bytes=16000, pre_roll_voiced_seconds=0.0)
        ws.send_bytes(_pcm(5000, 0.5))  # the pre-roll: counts as no speech
        ws.send_bytes(_pcm(1000, 0.4))
        if end is None:
            ws.send_bytes(_pcm(0, SILENCE_TO_END))
        else:
            ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        turn_end = _next_message(ws)
        if turn_end["dropped"]:
            return turn_end, _next_message(ws), None
        return turn_end, *_drain_reply(ws)


def test_short_wake_turn_that_names_her_is_answered():
    stt = RecordingStt("Friday.")
    turn_end, transcript, texts = _short_wake_turn(stt)
    assert turn_end == {"type": "turn_end", "turn_id": 1, "dropped": False}
    assert transcript == {"type": "transcript", "text": "Friday."}
    assert texts == ["Hi there."]
    assert len(stt.seconds) == 1


def test_short_wake_turn_with_a_question_is_answered_without_a_second_transcription():
    stt = RecordingStt("Friday, are you there?")
    turn_end, transcript, texts = _short_wake_turn(stt)
    assert turn_end["dropped"] is False
    assert transcript == {"type": "transcript", "text": "Friday, are you there?"}
    assert texts == ["Hi there."]
    assert len(stt.seconds) == 1


@pytest.mark.parametrize("text", ["Thank you.", ""])
def test_short_wake_turn_that_does_not_name_her_is_dropped(text):
    stt = RecordingStt(text)
    turn_end, complete, _ = _short_wake_turn(stt)
    assert turn_end == {"type": "turn_end", "turn_id": 1, "dropped": True}
    assert complete == {"type": "response_complete", "written": "", "tools": []}
    assert len(stt.seconds) == 1


class NoSpeechStt:
    """Like Whisper with a no-speech limit: text comes back only when the
    segment's no-speech probability is under the limit."""

    def __init__(self, text, prob):
        self.text, self.prob, self.limits = text, prob, []

    def transcribe(self, audio, max_no_speech_prob=None):
        self.limits.append(max_no_speech_prob)
        if max_no_speech_prob is not None and self.prob >= max_no_speech_prob:
            return ""
        return self.text


def test_short_follow_up_that_is_speech_is_kept():
    stt = NoSpeechStt("Yes.", 0.02)
    turn_end, transcript, texts = _short_wake_turn(stt, follow_up=True)
    assert turn_end["dropped"] is False
    assert transcript == {"type": "transcript", "text": "Yes."}
    assert stt.limits[0] == 0.15


def test_short_follow_up_with_high_no_speech_is_dropped():
    stt = NoSpeechStt("Yes.", 0.6)
    turn_end, complete, _ = _short_wake_turn(stt, follow_up=True)
    assert turn_end["dropped"] is True
    assert complete["type"] == "response_complete"


@pytest.mark.parametrize("text", ["Thank you.", "thanks", "Thank you"])
def test_short_follow_up_thank_you_is_dropped(text):
    stt = NoSpeechStt(text, 0.02)
    turn_end, complete, _ = _short_wake_turn(stt, follow_up=True)
    assert turn_end["dropped"] is True


def test_short_non_follow_up_yes_is_still_dropped():
    stt = NoSpeechStt("Yes.", 0.02)
    turn_end, complete, _ = _short_wake_turn(stt, follow_up=False)
    assert turn_end["dropped"] is True


def test_cancelled_short_wake_turn_is_dropped_without_transcribing():
    stt = RecordingStt("Friday.")
    turn_end, complete, _ = _short_wake_turn(stt, end="cancel")
    assert turn_end["dropped"] is True
    assert complete["type"] == "response_complete"
    assert stt.seconds == []


def test_short_wake_turn_whose_transcription_fails_is_dropped():
    stt = RaisingStt()
    turn_end, complete, _ = _short_wake_turn(stt)
    assert turn_end == {"type": "turn_end", "turn_id": 1, "dropped": True}
    assert complete["type"] == "response_complete"
    assert stt.calls == 1


def test_new_turn_start_drops_the_open_stream():
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.3))
        _stream_start(ws, 2)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
        ws.send_bytes(_pcm(1000, 1.0) + _pcm(0, SILENCE_TO_END))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 2, "dropped": False}
        _drain_reply(ws)
    assert stt.seconds == [1.0 + SILENCE_TO_END]


def _turn_ended_by_its_late_transcript(stt, fast, voiced=0.4, **start):
    """A turn whose accurate transcript arrives only after silence has
    ended the turn, and does not agree with the draft made from the fast one."""
    llm = FakeLlm(["Hi there."])
    with _quick_app(stt, llm, partial_stt=FixedPartialStt(fast)).websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1, **start)
        ws.send_bytes(_pcm(1000, voiced))
        for _ in range(20):
            ws.send_bytes(_pcm(0, 0.08))
            time.sleep(0.03)
        assert _wait_until(lambda: len(llm.calls) == 1)
        assert stt.calls == 1 and stt.returned == 0
        stt.release.set()
        turn_end = _next_message(ws)
        transcript, _ = _drain_reply(ws)
    return turn_end, transcript


def test_a_late_transcript_that_ends_its_own_short_turn_is_not_made_again():
    stt = GatedStt("Friday, yep?")
    turn_end, transcript = _turn_ended_by_its_late_transcript(stt, "Friday, yes?")
    assert turn_end["dropped"] is False and transcript["text"] == "Friday, yep?"
    assert stt.calls == 1


def test_a_late_transcript_that_ends_an_interruption_is_not_made_again(monkeypatch):
    real = _Session.open_stream

    async def after_a_stop(self, parsed):
        self._stopped_at = time.monotonic()
        await real(self, parsed)

    monkeypatch.setattr(_Session, "open_stream", after_a_stop)
    stt = GatedStt("What day is it?")
    turn_end, transcript = _turn_ended_by_its_late_transcript(stt, "What time is it?", voiced=VOICED, follow_up=True)
    assert turn_end["dropped"] is False and transcript["text"] == "What day is it?"
    assert stt.calls == 1


@pytest.mark.parametrize("frame", ["this is not json", "[1, 2]", '"a string"', "42", "null"])
def test_a_frame_that_is_no_message_is_ignored(frame, caplog):
    with TestClient(_streaming_app()).websocket_connect("/ws/session") as ws:
        ws.send_text(frame)
        ws.send_text(json.dumps({"type": "text_turn", "text": "hi"}))
        assert _next_message(ws)["type"] == "transcript"
    assert any("no message" in r.getMessage() for r in caplog.records)
    assert not any("a string" in r.getMessage() for r in caplog.records)  # it may hold what was said


def test_malformed_turn_start_is_ignored(caplog):
    caplog.set_level(logging.WARNING)
    stt = RecordingStt()
    client = TestClient(_streaming_app(stt=stt))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_text(json.dumps({"type": "turn_start", "follow_up": False}))
        _stream_start(ws, "1")
        _stream_start(ws, 1, pre_roll_bytes=-2)
        # No stream opened: the audio goes to the old buffer and the old flow answers.
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        transcript_msg, _ = _drain_utterance(ws)
    assert transcript_msg["type"] == "transcript"
    assert stt.seconds == [1.0]
    assert sum("malformed turn_start" in r.getMessage() for r in caplog.records) == 3


def test_oversized_stream_closes_connection():
    client = TestClient(_streaming_app())
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(b"\x00" * (MAX_UTTERANCE_BYTES + 1))
        try:
            ws.receive_text()
            raised = False
        except WebSocketDisconnect as exc:
            raised = True
            assert exc.code == 1009
        assert raised


def test_turn_end_and_transcription_are_logged(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    client = TestClient(_streaming_app())
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 0.4) + _pcm(0, SILENCE_TO_END))
        _next_message(ws)
        _next_message(ws)
        _stream_start(ws, 2)
        ws.send_bytes(_pcm(1000, 1.0) + _pcm(0, SILENCE_TO_END))
        _next_message(ws)
        _drain_reply(ws)
    messages = [r.getMessage() for r in caplog.records]
    assert "turn 1 ended (silence) after 3.4 s, 0.40 s speech, dropped" in messages
    assert any(m.startswith("turn 2 ended (silence) after 4.1 s, 1.04 s speech")
               and not m.endswith("dropped") for m in messages)
    assert any(m.startswith("transcribed 4.1 s of audio in ") for m in messages)


# ---- Drafts (full-duplex step 3, Task 2)

class RecordingWebSocket:
    def __init__(self):
        self.events = []

    async def send_text(self, data):
        self.events.append(json.loads(data)["type"])

    async def send_bytes(self, data):
        self.events.append("audio")


def _run_draft(llm, cancel=None, stt=None, transcript="hello.", on_commit=None):
    ws = RecordingWebSocket()
    commits = []

    async def default_commit(text):
        commits.append(text)
        ws.events.append("committed")

    async def go():
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, stt or FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            cancel=cancel, transcript=transcript, on_commit=on_commit or default_commit,
        )

    return ws, commits, asyncio.run(go())


def test_draft_sends_nothing_before_commit_and_commits_once():
    ws, commits, pending = _run_draft(FakeLlm(["One sentence here. ", "Two sentences here."]))
    assert commits == ["hello."]
    assert ws.events[:3] == ["committed", "transcript", "response_text"]
    assert ws.events.count("committed") == 1
    assert ws.events[-1] == "response_complete"
    assert pending is not None and pending.transcript == "hello."


def test_draft_cancelled_before_commit_sends_nothing():
    cancel = threading.Event()

    class CancellingLlm:
        def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
            cancel.set()
            yield "Hello there, friend."

    ws, commits, pending = _run_draft(CancellingLlm(), cancel=cancel)
    assert ws.events == []
    assert commits == []
    assert pending is None


def test_draft_error_before_commit_commits_then_reports_unless_cancelled():
    ws, commits, pending = _run_draft(FakeLlmThatFails())
    assert ws.events == ["committed", "transcript", "error"]
    assert pending is None

    cancel = threading.Event()

    class CancelThenFail:
        def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
            cancel.set()
            raise RuntimeError("boom")
            yield  # pragma: no cover

    ws, commits, pending = _run_draft(CancelThenFail(), cancel=cancel)
    assert ws.events == [] and commits == [] and pending is None


def test_given_transcript_skips_stt():
    class ExplodingStt:
        def transcribe(self, audio, max_no_speech_prob=None):
            raise AssertionError("STT must not run")

    ws = RecordingWebSocket()
    pending = asyncio.run(
        _handle_utterance(
            ws, b"", ExplodingStt(), FakeTts(), FakeLlm(["Hi there, friend."]),
            asyncio.Lock(), [], transcript="hello.",
        )
    )
    assert ws.events[0] == "transcript"
    assert pending is not None and pending.transcript == "hello."


# ---- Quick turns and early drafts (full-duplex step 3, Task 3)

CHUNK_SECONDS = 0.08
VOICED = 12 * CHUNK_SECONDS  # 0.96 s: whole chunks, so the first silent chunk is silent
FALLBACK_CHUNKS = 19  # 1.5 s of silence is 18.75 chunks: the 19th ends the turn
UNFINISHED_CHUNKS = 38  # words that don't sound finished (or none yet): 3.0 s is 37.5 chunks


class TextStt:
    """Final STT: each call returns the next scripted text, then keeps the last."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, audio, max_no_speech_prob=None):
        self.calls += 1
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


class HeldLlm:
    """Every call keeps the stream open, writing nothing, until released; then
    writes its reply. Records each call and how many streams were closed early."""

    def __init__(self, reply="It is noon right now."):
        self.reply = reply
        self.release = threading.Event()
        self.calls = []
        self.closed_early = 0

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.calls.append(_model_view(history))
        try:
            deadline = time.monotonic() + 5
            while not self.release.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
                yield ""
            yield self.reply
        except GeneratorExit:
            self.closed_early += 1
            raise


def _quick_app(stt, llm, archive=None, corrector=None, partial_stt=None):
    return TestClient(create_app(
        stt, FakeTts(), llm, archive, corrector=corrector,
        partial_stt=partial_stt if partial_stt is not None else FixedPartialStt(),
    ))


def _send_chunks(ws, amplitude, count, gap=0.03):
    """Chunks one at a time, like the tray app, with a little time between."""
    for _ in range(count):
        ws.send_bytes(_pcm(amplitude, CHUNK_SECONDS))
        time.sleep(gap)


def _silence_until(ws, predicate, limit=FALLBACK_CHUNKS - 1):
    """Silent chunks until predicate holds; never enough for the fallback."""
    for _ in range(limit):
        if predicate():
            return True
        _send_chunks(ws, 0, 1)
    return _wait_until(predicate, timeout=1.0)


def _assert_no_more_replies(ws, turn_id):
    """Anything a stray reply sent would arrive before the next turn's turn_end."""
    _stream_start(ws, turn_id)
    ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": turn_id}))
    assert _next_message(ws) == {"type": "turn_end", "turn_id": turn_id, "dropped": True}


def test_finished_words_end_turn_quickly(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    client = _quick_app(TextStt("What time is it?"), FakeLlm(["It is noon right now."]))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        # Never enough silence for the 1.5 s fallback.
        _send_chunks(ws, 0, FALLBACK_CHUNKS - 1)
        time.sleep(0.3)
        # Ignored once the turn has ended; otherwise it drops it and the test fails.
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
        _assert_no_more_replies(ws, 2)
    assert transcript == {"type": "transcript", "text": "What time is it?"}
    assert texts == ["It is noon right now."]
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("turn 1 drafted after 0.") for m in messages)
    assert any(m.startswith("turn 1: first audio ") and m.endswith("after speech ended (quick)")
               for m in messages)


def test_unfinished_words_wait_for_fallback(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = TextStt("I was thinking about the")
    llm = FakeLlm(["Go on."])
    client = _quick_app(stt, llm)
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        # Past the 1.5 s for finished words: unfinished ones wait 3.0 s.
        _send_chunks(ws, 0, UNFINISHED_CHUNKS - 1)
        time.sleep(0.3)
        assert llm.calls == []
        _send_chunks(ws, 0, 1)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript["text"] == "I was thinking about the"
    assert texts == ["Go on."]
    # The fallback reuses the transcript made at the pause.
    assert stt.calls == 1
    messages = [r.getMessage() for r in caplog.records]
    assert not any("drafted" in m for m in messages)
    assert any(m.startswith("turn 1: first audio ") and m.endswith("(fallback)")
               for m in messages)


def test_resumed_speech_cancels_uncommitted_draft(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    archive = FakeArchive()
    llm = HeldLlm()
    stt = TextStt("What time is it?", "What time is it in Tokyo?")
    client = _quick_app(stt, llm, archive)
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            _send_chunks(ws, 1000, 3)
            assert _wait_until(lambda: llm.closed_early == 1)
            assert [c for c in archive.calls if c[0] == "record"] == []
            assert _silence_until(ws, lambda: len(llm.calls) == 2)
            llm.release.set()
            # The cancelled draft sent nothing: the first message is the second draft's.
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        llm.release.set()
    assert transcript["text"] == "What time is it in Tokyo?"
    assert texts == ["It is noon right now."]
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c[2] for c in archive.calls if c[0] == "record"] == ["What time is it in Tokyo?"]
    assert "turn 1 draft cancelled (speech resumed)" in [r.getMessage() for r in caplog.records]


def test_resume_without_new_words_redrafts_same_transcript():
    archive = FakeArchive()
    llm = HeldLlm()
    client = _quick_app(TextStt("What time is it?"), llm, archive)
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            _send_chunks(ws, 1000, 3)
            assert _wait_until(lambda: llm.closed_early == 1)
            assert _silence_until(ws, lambda: len(llm.calls) == 2)
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        llm.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert len([c for c in archive.calls if c[0] == "record"]) == 1


def test_correction_waits_for_fallback():
    corrector = FakeCorrector()
    llm = FakeLlm(["Okay, done."])
    client = _quick_app(TextStt("Forget that my favorite color is blue."), llm,
                        FormArchive(), corrector)
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, FALLBACK_CHUNKS - 1)
        time.sleep(0.3)
        assert llm.calls == [] and corrector.calls == []
        _send_chunks(ws, 0, 1)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, _ = _drain_reply(ws)
    assert transcript["text"] == "Forget that my favorite color is blue."
    assert len(corrector.calls) == 1


def test_client_end_during_draft_keeps_draft():
    llm = HeldLlm()
    client = _quick_app(TextStt("What time is it?"), llm)
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            ws.send_text(json.dumps({"type": "end_utterance", "turn_id": 1}))
            time.sleep(0.2)
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        llm.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]
    assert len(llm.calls) == 1 and llm.closed_early == 0


def test_turn_cancel_during_draft_drops_turn():
    archive = FakeArchive()
    llm = HeldLlm()
    client = _quick_app(TextStt("What time is it?"), llm, archive)
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
            assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
            assert _wait_until(lambda: llm.closed_early == 1)
            _assert_no_more_replies(ws, 2)
    finally:
        llm.release.set()
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c for c in archive.calls if c[0] == "record"] == []


def test_disconnect_during_draft_cancels_it():
    archive = FakeArchive()
    llm = HeldLlm()
    client = _quick_app(TextStt("What time is it?"), llm, archive)
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
        assert _wait_until(lambda: llm.closed_early == 1)
    finally:
        llm.release.set()
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c for c in archive.calls if c[0] == "record"] == []


def test_barge_in_probe_leaves_a_draft_alone():
    llm = HeldLlm()
    client = _quick_app(TextStt("What time is it?"), llm)
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            ws.send_text(json.dumps(PROBE))
            assert _next_message(ws) == {"type": "interrupt_confirmed"}
            assert not _wait_until(lambda: llm.closed_early, timeout=0.3)
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            _, texts = _drain_reply(ws)
    finally:
        llm.release.set()
    assert texts == ["It is noon right now."]


def test_short_word_after_pause_reaches_the_reply():
    # One or two voiced chunks after a pause are too few for "resumed", but
    # they are words: the transcript made before them must not be answered.
    stt = TextStt("Turn off the lights.", "Turn off the lights. Kitchen too.")
    client = _quick_app(stt, FakeLlm(["Okay, done."]))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, 3)
        time.sleep(0.3)
        _send_chunks(ws, 1000, 2)
        _send_chunks(ws, 0, FALLBACK_CHUNKS)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, _ = _drain_reply(ws)
    assert transcript["text"] == "Turn off the lights. Kitchen too."


def test_short_word_cancels_uncommitted_draft():
    llm = HeldLlm()
    stt = TextStt("Turn off the lights.", "Turn off the lights. Kitchen too.")
    client = _quick_app(stt, llm)
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            _send_chunks(ws, 1000, 2)
            assert _wait_until(lambda: llm.closed_early == 1)
            assert _silence_until(ws, lambda: len(llm.calls) == 2)
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        llm.release.set()
    assert transcript["text"] == "Turn off the lights. Kitchen too."
    assert texts == ["It is noon right now."]


class FirstCallBlocksStt:
    """Call 1 waits until released and returns `first`; later calls return
    `rest` at once."""

    def __init__(self, first, rest):
        self.first, self.rest = first, rest
        self.calls = 0
        self.lock = threading.Lock()
        self.release = threading.Event()

    def transcribe(self, audio, max_no_speech_prob=None):
        with self.lock:
            self.calls += 1
            n = self.calls
        if n == 1:
            self.release.wait(5)
            return self.first
        return self.rest


def test_fallback_transcribes_again_after_speech_that_followed_the_pause():
    # The only speculation is still running but stale (words came after it
    # started): the fallback transcribes all the audio again.
    stt = FirstCallBlocksStt("I was thinking about the", "I was thinking about the garden")
    client = _quick_app(stt, FakeLlm(["Go on."]))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, 3)
            assert _wait_until(lambda: stt.calls == 1)
            _send_chunks(ws, 1000, 2)
            _send_chunks(ws, 0, UNFINISHED_CHUNKS)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, _ = _drain_reply(ws)
            calls = stt.calls
            stt.release.set()
    finally:
        stt.release.set()
    assert transcript["text"] == "I was thinking about the garden"
    assert calls == 2


def test_only_one_speculation_runs_at_a_time():
    stt = FirstCallBlocksStt("Turn off the lights.", "Turn off the lights. Kitchen too.")
    client = _quick_app(stt, FakeLlm(["Okay, done."]))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, 3)
            assert _wait_until(lambda: stt.calls == 1)
            _send_chunks(ws, 1000, 2)
            _send_chunks(ws, 0, 4)
            time.sleep(0.3)
            assert stt.calls == 1
            # The stale one finishes; the stream is still quiet, so a fresh one starts.
            stt.release.set()
            assert _wait_until(lambda: stt.calls == 2)
            _send_chunks(ws, 0, 4)  # quiet long enough for a quick end
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, _ = _drain_reply(ws)
    finally:
        stt.release.set()
    assert transcript["text"] == "Turn off the lights. Kitchen too."


def test_fallback_waits_for_a_running_current_speculation():
    stt = FirstCallBlocksStt("I was thinking about the", "should not be used")
    client = _quick_app(stt, FakeLlm(["Go on."]))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, UNFINISHED_CHUNKS, gap=0.01)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            stt.release.set()
            transcript, _ = _drain_reply(ws)
    finally:
        stt.release.set()
    assert transcript["text"] == "I was thinking about the"
    assert stt.calls == 1


def test_draft_never_runs_a_correction():
    from app.memory.archive import SessionInfo
    from app.server import TurnRecorder

    corrector = FakeCorrector()
    ws = RecordingWebSocket()

    async def on_commit(text):
        pass

    async def go():
        recorder = TurnRecorder(FakeArchive(), SessionInfo(client="tray"))
        result = await _handle_utterance(
            ws, b"", FakeStt(), FakeTts(), FakeLlm(["Okay then, noted."]), asyncio.Lock(), [],
            recorder=recorder, corrector=corrector,
            transcript="Forget that my favorite color is blue.", on_commit=on_commit,
        )
        await recorder.close()
        return result

    asyncio.run(go())
    assert corrector.calls == []
    assert ws.events[0] == "transcript"


def test_draft_that_ends_without_answering_drops_the_turn(monkeypatch, caplog):
    import app.server as server

    caplog.set_level(logging.INFO, logger="app.server")
    real = server._handle_utterance
    crashed = threading.Event()

    async def crash_drafts(*args, **kwargs):
        if kwargs.get("on_commit") is not None:
            crashed.set()
            raise RuntimeError("bug in the turn")
        return await real(*args, **kwargs)

    monkeypatch.setattr(server, "_handle_utterance", crash_drafts)
    client = _quick_app(TextStt("What time is it?"), FakeLlm(["It is noon right now."]))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        assert _silence_until(ws, crashed.is_set)
        assert _next_message(ws) == {"type": "error", "message": "bug in the turn"}
        time.sleep(0.2)
        # Ignored once the turn was dropped; otherwise it drops it here.
        ws.send_text(json.dumps({"type": "turn_cancel", "turn_id": 1}))
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws) == {"type": "response_complete", "written": "", "tools": []}
        _assert_no_more_replies(ws, 2)
    messages = [r.getMessage() for r in caplog.records]
    assert "turn 1 dropped: its draft ended without answering" in messages


# ---- Fast drafts confirmed by the accurate transcript (step 3 tuning)

class GatedStt:
    """Accurate STT: every call waits until released, then returns the next
    scripted text (the last one repeats), or raises if it is an exception."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0
        self.returned = 0
        self.lock = threading.Lock()
        self.release = threading.Event()

    def transcribe(self, audio, max_no_speech_prob=None):
        with self.lock:
            self.calls += 1
            result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        self.release.wait(5)
        with self.lock:
            self.returned += 1
        if isinstance(result, Exception):
            raise result
        return result


def _messages(caplog):
    return [r.getMessage() for r in caplog.records]


def test_fast_text_drafts_before_the_accurate_transcript_finishes(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("What time is it?")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            assert stt.calls == 1 and stt.returned == 0
            assert any(m.startswith("turn 1 drafted after 0.") and m.endswith("(fast)")
                       for m in _messages(caplog))
            stt.release.set()
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]


def test_fast_draft_waits_for_confirmation_before_sending_anything():
    stt = GatedStt("What time is it?")
    llm = FakeLlm(["It is noon right now."])
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            time.sleep(0.3)  # the reply is ready, but unconfirmed
            stt.release.set()
            # Nothing went out before turn_end (the draft's commit).
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            _drain_reply(ws)
    finally:
        stt.release.set()


def test_confirmed_fast_draft_carries_the_accurate_text():
    archive = FakeArchive()
    stt = GatedStt("What time is it?")
    llm = FakeLlm(["It is noon right now."])
    # Equal to the accurate text once case and punctuation are dropped.
    fast = FixedPartialStt("what  time, is it?")
    client = _quick_app(stt, llm, archive, partial_stt=fast)
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            assert llm.calls[0][-1]["content"] == "what  time, is it?"
            stt.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            # The next turn's history holds the accurate text.
            ws.send_bytes(_pcm(1000, VOICED))
            ws.send_text(json.dumps({"type": "end_utterance"}))
            _drain_utterance(ws)
    finally:
        stt.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]
    assert llm.calls[-1][0] == {"role": "user", "content": "What time is it?"}
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c[2] for c in archive.calls if c[0] == "record"][0] == "What time is it?"


def test_changed_accurate_text_cancels_and_redrafts(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    archive = FakeArchive()
    stt = GatedStt("What time is it in Tokyo?")
    llm = HeldLlm()
    client = _quick_app(stt, llm, archive, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            stt.release.set()
            assert _wait_until(lambda: len(llm.calls) == 2)
            assert llm.closed_early == 1
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it in Tokyo?"
    assert texts == ["It is noon right now."]
    assert llm.calls[1][-1]["content"] == "What time is it in Tokyo?"
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c[2] for c in archive.calls if c[0] == "record"] == ["What time is it in Tokyo?"]
    messages = _messages(caplog)
    assert "turn 1 draft cancelled (transcript changed)" in messages
    assert any(m.startswith("turn 1 drafted after ") and m.endswith("(accurate)")
               for m in messages)


def test_changed_unfinished_accurate_text_waits_for_the_fallback(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("What time is it in")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            sent = 0
            while len(llm.calls) < 1 and sent < FALLBACK_CHUNKS - 1:
                _send_chunks(ws, 0, 1)
                sent += 1
            assert _wait_until(lambda: len(llm.calls) == 1, timeout=1.0)
            stt.release.set()
            assert _wait_until(lambda: llm.closed_early == 1)
            llm.release.set()
            # Unfinished words: no redraft, and the fallback waits the full 3.0 s.
            _send_chunks(ws, 0, UNFINISHED_CHUNKS - 1 - sent)
            time.sleep(0.3)
            assert len(llm.calls) == 1
            _send_chunks(ws, 0, 1)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it in"
    assert texts == ["It is noon right now."]
    assert stt.calls == 1  # the fallback used the accurate speculation
    assert "turn 1 draft cancelled (transcript changed)" in _messages(caplog)


def test_failed_accurate_transcript_never_commits_the_fast_draft(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt(RuntimeError("stt broke"), "What time is it?")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            sent = 0
            while len(llm.calls) < 1 and sent < FALLBACK_CHUNKS - 1:
                _send_chunks(ws, 0, 1)
                sent += 1
            assert _wait_until(lambda: len(llm.calls) == 1, timeout=1.0)
            stt.release.set()
            assert _wait_until(lambda: llm.closed_early == 1)
            llm.release.set()
            time.sleep(0.3)
            assert len(llm.calls) == 1  # no redraft from the fast text alone
            _send_chunks(ws, 0, FALLBACK_CHUNKS - sent)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]
    assert stt.calls == 2  # the fallback transcribed again
    assert any(m.startswith("turn 1 draft cancelled (") for m in _messages(caplog))


def test_voiced_chunk_cancels_a_draft_waiting_for_confirmation(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("What time is it?")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            _send_chunks(ws, 1000, 1)
            assert _wait_until(lambda: llm.closed_early == 1)
            assert "turn 1 draft cancelled (speech resumed)" in _messages(caplog)
            stt.release.set()
            llm.release.set()
            assert _silence_until(ws, lambda: len(llm.calls) == 2)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it?"
    assert texts == ["It is noon right now."]


def test_correction_in_the_fast_text_never_drafts():
    stt = GatedStt("What time is it?")
    llm = FakeLlm(["It is noon right now."])
    fast = FixedPartialStt("Forget that my favorite color is blue.")
    client = _quick_app(stt, llm, partial_stt=fast)
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, 10)
            time.sleep(0.3)
            assert llm.calls == []
            stt.release.set()
            time.sleep(0.3)
            assert llm.calls == []  # the accurate text alone would have drafted
            _send_chunks(ws, 0, FALLBACK_CHUNKS - 10)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, _ = _drain_reply(ws)
    finally:
        stt.release.set()
    assert transcript["text"] == "What time is it?"


def test_finished_words_end_on_the_1_5_s_fallback_without_a_draft():
    # A correction sounds finished but never drafts: the fallback takes 1.5 s.
    llm = FakeLlm(["Okay, done."])
    client = _quick_app(TextStt("Forget that my favorite color is blue."), llm,
                        FormArchive(), FakeCorrector())
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, VOICED))
        _send_chunks(ws, 0, FALLBACK_CHUNKS)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        _drain_reply(ws)


def test_no_transcript_yet_waits_2_s(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("What time is it?")
    fast = BlockingPartialStt()
    client = _quick_app(stt, FakeLlm(["Go on."]), partial_stt=fast)
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, UNFINISHED_CHUNKS - 1, gap=0.01)
            time.sleep(0.3)
            assert not any("ended (silence)" in m for m in _messages(caplog))
            _send_chunks(ws, 0, 1)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            stt.release.set()
            fast.release.set()
            _drain_reply(ws)
    finally:
        stt.release.set()
        fast.release.set()


# ---- Fix round 1: a waiting draft is always resolved, and confirmation
# re-checks the accurate text

def test_stale_accurate_run_outliving_the_silence_limit_still_confirms(caplog):
    # A1 starts at the first pause and goes stale when two more words follow.
    # A fast draft then waits; the stream reaches its 1.5 s limit before A1
    # finishes. A fresh accurate run must still start and resolve the draft.
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("Turn off the lights.")
    llm = FakeLlm(["Okay, done."])
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("Turn off the lights."))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, 3)
            assert _wait_until(lambda: stt.calls == 1)
            _send_chunks(ws, 1000, 2)
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            _send_chunks(ws, 0, FALLBACK_CHUNKS)  # past the limit: the stream has ended
            time.sleep(0.2)
            stt.release.set()
            assert _wait_until(lambda: stt.calls == 2, timeout=2.0)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
    assert transcript["text"] == "Turn off the lights."
    assert texts == ["Okay, done."]


def test_stale_accurate_run_with_a_held_draft_still_confirms():
    stt = GatedStt("Turn off the lights.")
    llm = FakeLlm(["Okay, done."])
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("Turn off the lights."))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, 3)
            assert _wait_until(lambda: stt.calls == 1)
            _send_chunks(ws, 1000, 2)
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            ws.send_text(json.dumps({"type": "end_utterance", "turn_id": 1}))
            time.sleep(0.2)
            stt.release.set()
            assert _wait_until(lambda: stt.calls == 2, timeout=2.0)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
    assert transcript["text"] == "Turn off the lights."
    assert texts == ["Okay, done."]


def test_unfinished_accurate_text_never_confirms_a_fast_draft(caplog):
    # Equal after normalising, but the ellipsis means the user is mid-thought.
    caplog.set_level(logging.INFO, logger="app.server")
    stt = GatedStt("I was thinking about...")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("I was thinking about."))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            sent = 0
            while len(llm.calls) < 1 and sent < FALLBACK_CHUNKS - 1:
                _send_chunks(ws, 0, 1)
                sent += 1
            assert _wait_until(lambda: len(llm.calls) == 1, timeout=1.0)
            stt.release.set()
            assert _wait_until(lambda: llm.closed_early == 1)
            llm.release.set()
            _send_chunks(ws, 0, UNFINISHED_CHUNKS - 1 - sent)
            time.sleep(0.3)
            assert len(llm.calls) == 1
            _send_chunks(ws, 0, 1)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "I was thinking about..."
    assert texts == ["It is noon right now."]
    assert any(m.startswith("turn 1 draft cancelled (") for m in _messages(caplog))


def test_correction_only_in_the_accurate_text_cancels_and_runs_on_the_fallback():
    corrector = FakeCorrector()
    stt = GatedStt("Remember that I start work Monday.")
    llm = HeldLlm()
    client = _quick_app(stt, llm, FormArchive(), corrector,
                        partial_stt=FixedPartialStt("Remember, that I start work Monday."))
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            sent = 0
            while len(llm.calls) < 1 and sent < FALLBACK_CHUNKS - 1:
                _send_chunks(ws, 0, 1)
                sent += 1
            assert _wait_until(lambda: len(llm.calls) == 1, timeout=1.0)
            stt.release.set()
            assert _wait_until(lambda: llm.closed_early == 1)
            llm.release.set()
            time.sleep(0.3)
            assert len(llm.calls) == 1 and corrector.calls == []
            _send_chunks(ws, 0, FALLBACK_CHUNKS - sent)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, _ = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "Remember that I start work Monday."
    assert len(corrector.calls) == 1


def test_held_draft_with_changed_text_reuses_the_accurate_transcript():
    stt = GatedStt("What time is it in Tokyo?")
    llm = HeldLlm()
    client = _quick_app(stt, llm, partial_stt=FixedPartialStt("What time is it?"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 1)
            ws.send_text(json.dumps({"type": "end_utterance", "turn_id": 1}))
            time.sleep(0.2)
            stt.release.set()
            assert _wait_until(lambda: llm.closed_early == 1)
            llm.release.set()
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            transcript, texts = _drain_reply(ws)
            _assert_no_more_replies(ws, 2)
    finally:
        stt.release.set()
        llm.release.set()
    assert transcript["text"] == "What time is it in Tokyo?"
    assert texts == ["It is noon right now."]
    assert stt.calls == 1


class SttThatMustNotRun:
    def transcribe(self, audio, max_no_speech_prob=None):
        raise AssertionError("a typed turn must not be transcribed")


def _type(ws, text):
    ws.send_text(json.dumps({"type": "text_turn", "text": text}))


def test_text_turn_answers_with_the_typed_text():
    llm = FakeLlm(["Christmas is on December 25th."])
    client = TestClient(create_app(SttThatMustNotRun(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _type(ws, "What day is Christmas?")
        transcript_msg, response_texts = _drain_utterance(ws)

    assert transcript_msg == {"type": "transcript", "text": "What day is Christmas?"}
    assert response_texts == ["Christmas is on December 25th."]
    assert llm.calls == [[{"role": "user", "content": "What day is Christmas?"}]]


def test_text_turn_after_a_voice_turn_shares_history():
    llm = FakeLlm(["ok."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)
        _type(ws, "and now typed")
        _drain_utterance(ws)

    assert llm.calls[1] == [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "ok."},
        {"role": "user", "content": "and now typed"},
    ]


@pytest.mark.parametrize("text", ["", "   ", "x" * 4001])
def test_text_turn_ignores_blank_and_oversized(text):
    llm = FakeLlm(["ok."])
    client = TestClient(create_app(SttThatMustNotRun(), FakeTts(), llm))

    with client.websocket_connect("/ws/session") as ws:
        _type(ws, text)
        # The ignored one answers response_complete alone, so a client never waits.
        assert json.loads(ws.receive_text()) == {"type": "response_complete", "written": "", "tools": []}
        _type(ws, "real question")
        transcript_msg, _ = _drain_utterance(ws)

    assert transcript_msg == {"type": "transcript", "text": "real question"}
    assert llm.calls == [[{"role": "user", "content": "real question"}]]


class ToolCallingLlm:
    """First reply is only a tool call (Qwen4 reaching for a tool it doesn't
    have); the next is a real answer."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, history, should_stop=lambda: False, tools=None):
        self.calls.append(_model_view(history))
        yield from self.replies.pop(0)


def _generate(llm, history):
    import queue

    from app.server import _generate_and_synthesize

    results: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), history, results, threading.Event())
    items = []
    while not results.empty():
        items.append(results.get())
    return items


def test_a_reply_that_is_only_a_tool_call_is_asked_again_without_tools():
    from app.server import NO_TOOLS_NOTE

    llm = ToolCallingLlm([
        ["<tool_call> <function=memory_search> <parameter=query> Rick dog", " </parameter> </function> </tool_call>"],
        ["It was a pitbull mix. ", "You haven't told me more."],
    ])
    history = [{"role": "user", "content": "What happened to my last dog?"}]
    items = _generate(llm, history)
    sentences = [payload for kind, payload, _ in items if kind == "sentence"]
    assert sentences == ["It was a pitbull mix.", "You haven't told me more."]
    assert not any("tool_call" in s or "memory_search" in s for s in sentences)
    assert len(llm.calls) == 2
    assert llm.calls[1][0] == {"role": "system", "content": NO_TOOLS_NOTE}
    assert llm.calls[1][1:] == history
    spoken, written = items[-1][1]
    assert spoken == sentences
    assert "tool_call" not in written and written == "It was a pitbull mix. You haven't told me more."


def test_a_tool_call_inside_a_real_reply_is_not_spoken_and_not_retried():
    llm = ToolCallingLlm([["Let me check my notes. <tool_call>x</tool_call> ", "It was a pitbull mix."]])
    items = _generate(llm, [{"role": "user", "content": "dog?"}])
    sentences = [payload for kind, payload, _ in items if kind == "sentence"]
    assert sentences == ["Let me check my notes.", "It was a pitbull mix."]
    assert len(llm.calls) == 1
    assert "tool_call" not in items[-1][1][1]


def test_a_second_tool_call_only_reply_is_not_retried_again():
    llm = ToolCallingLlm([["<tool_call>x</tool_call>"], ["<tool_call>y</tool_call>"]])
    items = _generate(llm, [{"role": "user", "content": "dog?"}])
    assert [kind for kind, _, _ in items] == ["done"]
    assert items[-1][1] == ([], "")
    assert len(llm.calls) == 2


# ---- Voice id (step 1, Task 4)

from app.voiceid import VoiceMatch


def _match(person_id=1, score=0.8, name=None, reason="scored", second=(2, 0.3, "Carrie")):
    return VoiceMatch(
        reason, 3.0, "mic-a", best_person_id=person_id, best_name=name, best_score=score,
        second_person_id=second[0], second_name=second[2], second_score=second[1],
        scores={person_id: score},
    )


class FakeVoiceId:
    def __init__(self, match=None, block=None):
        self.match = match or _match()
        self.block = block
        self.identified = []
        self.recorded = []

    def identify(self, pcm, mic):
        self.identified.append((len(pcm), mic))
        if self.block is not None:
            self.block.wait(5)
        return self.match

    def record(self, match, conversation_id):
        self.recorded.append((match, conversation_id))


def _voice_app(voiceid, archive=None):
    return create_app(FakeStt(), FakeTts(), FakeLlm(["Hi there."]), archive, voiceid=voiceid)


def _turn_and_voice_id(ws, wait_for_voice_id=True):
    """One end_utterance turn; returns (all messages, the voice_id message or None)."""
    ws.send_bytes(_pcm(1000, 1.0))
    ws.send_text(json.dumps({"type": "end_utterance"}))
    messages, voice_id, complete = [], None, False
    while not (complete and (voice_id is not None or not wait_for_voice_id)):
        message = ws.receive()
        if message.get("bytes") is not None:
            continue
        parsed = json.loads(message["text"])
        messages.append(parsed)
        complete = complete or parsed["type"] == "response_complete"
        if parsed["type"] == "voice_id":
            voice_id = parsed
    return messages, voice_id


def test_turn_sends_voice_id_with_name_and_score():
    voiceid = FakeVoiceId(_match(person_id=2, score=0.71, name="Carrie", second=(1, 0.2, None)))
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _, voice_id = _turn_and_voice_id(ws)
    assert voice_id == {
        "type": "voice_id", "turn_id": None, "reason": "scored", "name": "Carrie", "score": 0.71,
        "second_name": None, "second_score": 0.2, "mic": "mic-a",
    }


def test_unnamed_user_is_you():
    voiceid = FakeVoiceId(_match(person_id=1, score=0.9, name=None))
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _, voice_id = _turn_and_voice_id(ws)
    assert voice_id["name"] == "you"


def test_turn_start_mic_reaches_identify():
    voiceid = FakeVoiceId()
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _stream_start(ws, 4, mic="alsa_input.usb-Blue")
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        while True:
            parsed = json.loads(ws.receive_text())
            if parsed["type"] == "voice_id":
                break
    assert voiceid.identified[0][1] == "alsa_input.usb-Blue"
    assert parsed["turn_id"] == 4 and parsed["mic"] == "mic-a"


def test_turn_start_without_a_mic_is_unknown():
    voiceid = FakeVoiceId()
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        while json.loads(ws.receive_text())["type"] != "voice_id":
            pass
    assert voiceid.identified[0][1] == "unknown"


def test_old_end_utterance_flow_uses_mic_browser():
    voiceid = FakeVoiceId()
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _turn_and_voice_id(ws)
    assert voiceid.identified == [(32000, "browser")]


def test_unknown_voice_sends_null_name():
    voiceid = FakeVoiceId(_match(person_id=3, score=0.42, name="Sam"))
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _, voice_id = _turn_and_voice_id(ws)
    assert voice_id["name"] is None and voice_id["score"] == 0.42


def test_turn_sounding_like_another_enrolled_person_is_filed_under_them():
    archive = FakeArchive()
    voiceid = FakeVoiceId(_match(person_id=3, score=0.7, name="Sam"))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c[2] for c in archive.calls if c[0] == "record"] == ["hello world"]
    assert [(i.speaker_id, i.tier) for i in archive.identities] == [(3, STRONG)]


def test_turn_sounding_like_another_person_still_reaches_the_history():
    llm = FakeLlm(["Hi there."])
    voiceid = FakeVoiceId(_match(person_id=3, score=0.7, name="Sam"))
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, FakeArchive(), voiceid=voiceid))
    with client.websocket_connect("/ws/session") as ws:
        _turn_and_voice_id(ws)
        _turn_and_voice_id(ws)
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"][:2] == [
        "hello world", "Hi there."]


def test_turn_sounding_like_the_user_is_archived():
    archive = FakeArchive()
    voiceid = FakeVoiceId(_match(person_id=1, score=0.7))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert _wait_until(lambda: ("record", "tray", "hello world", "Hi there.") in archive.calls)


def test_voiceid_unavailable_turn_is_answered_and_archived():
    archive = FakeArchive()
    voiceid = FakeVoiceId(VoiceMatch("unavailable", 3.0, "mic-a"))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        messages, voice_id = _turn_and_voice_id(ws)
    assert voice_id["reason"] == "unavailable" and voice_id["name"] is None
    assert any(m["type"] == "response_text" for m in messages)
    assert _wait_until(lambda: ("record", "tray", "hello world", "Hi there.") in archive.calls)


def test_slow_voiceid_does_not_delay_the_reply(monkeypatch):
    monkeypatch.setattr("app.server.VOICE_ID_WAIT_SECONDS", 0.2)
    block = threading.Event()
    archive = FakeArchive()
    voiceid = FakeVoiceId(block=block)
    try:
        with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
            messages, voice_id = _turn_and_voice_id(ws, wait_for_voice_id=False)
            assert voice_id is None
            assert messages[-1]["type"] == "response_complete"
            # The identify is still blocked (5 s): the wait is what bounds the archive write.
            assert _wait_until(lambda: ("record", "tray", "hello world", "Hi there.") in archive.calls,
                               timeout=1.5)
            assert not block.is_set()
    finally:
        block.set()


def test_no_voiceid_service_turns_behave_as_before():
    archive = FakeArchive()
    with TestClient(_voice_app(None, archive)).websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert not any(m[0] == "voice_id" for m in messages)
    assert _wait_until(lambda: ("record", "tray", "hello world", "Hi there.") in archive.calls)


def test_score_is_recorded_with_the_conversation_id():
    archive = ConversationArchive()
    voiceid = FakeVoiceId(_match(person_id=1, score=0.9))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert _wait_until(lambda: len(voiceid.recorded) == 1)
    assert voiceid.recorded[0][0] is voiceid.match and voiceid.recorded[0][1] == 42


def test_typed_turns_are_not_identified():
    voiceid = FakeVoiceId()
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        ws.send_text(json.dumps({"type": "text_turn", "text": "hi"}))
        while True:
            message = ws.receive()
            if message.get("text") and json.loads(message["text"])["type"] == "response_complete":
                break
    assert voiceid.identified == []


def _correction_voice_app(voiceid, corrector, archive):
    stt = ScriptedStt("remember that I like tea")
    return TestClient(create_app(
        stt, FakeTts(), FakeLlm(["Hi there."]), archive, corrector=corrector, voiceid=voiceid))


def test_another_persons_correction_runs_for_that_person():
    corrector, archive = FakeCorrector(), FormArchive()
    voiceid = FakeVoiceId(_match(person_id=3, score=0.7, name="Sam"))
    with _correction_voice_app(voiceid, corrector, archive).websocket_connect(
            "/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert _wait_until(lambda: ("end",) in archive.calls)
    assert [c[0] for c in corrector.calls] == [3]
    assert [i.speaker_id for i in archive.identities] == [3]


def test_the_users_correction_still_runs():
    corrector, archive = FakeCorrector(), FormArchive()
    voiceid = FakeVoiceId(_match(person_id=1, score=0.9))
    with _correction_voice_app(voiceid, corrector, archive).websocket_connect(
            "/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert len(corrector.calls) == 1 and corrector.calls[0][0] == 1


def test_correction_is_skipped_when_the_voice_id_is_not_ready(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    monkeypatch.setattr("app.server.VOICE_ID_WAIT_SECONDS", 0.2)
    block = threading.Event()
    corrector, archive = FakeCorrector(), FormArchive()
    voiceid = FakeVoiceId(_match(person_id=1, score=0.9), block=block)
    try:
        with _correction_voice_app(voiceid, corrector, archive).websocket_connect(
                "/ws/session?client=tray") as ws:
            _turn_and_voice_id(ws, wait_for_voice_id=False)
        assert corrector.calls == []
        assert any("correction skipped: unknown speaker" in r.getMessage()
                   for r in caplog.records)
    finally:
        block.set()


# ---- Enrolment by voice (Task 5)

from app.enrolment import SENTENCES as ENROL_SENTENCES


class EnrolPrints:
    def __init__(self):
        self.saved = []

    def has_anchors(self, person_id):
        return True

    def has_any_anchors(self):
        return True

    def has_anchors_on(self, person_id, mic):
        return True

    def person_name(self, person_id):
        return "Rick"

    def replace_anchors(self, person_id, mic, embeddings, seconds, model):
        self.saved.append((person_id, mic, len(embeddings), model))


class EnrolStore:
    def find_or_create_person(self, name, relationship):
        return 9


class EnrolVoiceId(FakeVoiceId):
    model = "wespeaker"

    def identify(self, pcm, mic):
        super().identify(pcm, mic)
        return VoiceMatch("scored", 3.0, "mic-a", best_person_id=1, best_score=0.9,
                          scores={1: 0.9}, embedding=[0.5] * 4)


def _enrol_app(stt, llm, archive=None, voiceid=None, prints=None):
    return TestClient(create_app(
        stt, FakeTts(), llm, archive, voiceid=voiceid or EnrolVoiceId(),
        voiceprints=prints or EnrolPrints(), store=EnrolStore()))


def _spoken_texts(ws):
    texts = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            continue
        parsed = json.loads(message["text"])
        if parsed["type"] == "response_text":
            texts.append(parsed["text"])
        if parsed["type"] == "response_complete":
            return texts


def test_enrolment_turns_skip_llm_history_and_archive():
    llm, archive, prints = FakeLlm(["Hi there."]), FakeArchive(), EnrolPrints()
    stt = ScriptedStt("Friday, learn my voice.", "one", "two", "three", "what time is it")
    with _enrol_app(stt, llm, archive, prints=prints).websocket_connect(
            "/ws/session?client=tray") as ws:
        for _ in range(4):
            ws.send_bytes(_pcm(1000, 1.0))
            ws.send_text(json.dumps({"type": "end_utterance"}))
            texts = _spoken_texts(ws)
        assert texts == ["Thanks. I'll know your voice now."]
        assert llm.calls == []
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        _spoken_texts(ws)
    assert len(llm.calls) == 1
    assert llm.calls[0] == [{"role": "user", "content": "what time is it"}]
    assert prints.saved == [(1, "mic-a", 3, "wespeaker")]
    assert _wait_until(lambda: ("end", "tray") in archive.calls)
    assert [c[2] for c in archive.calls if c[0] == "record"] == ["what time is it"]


def test_enrolment_needs_voice_id():
    llm = FakeLlm(["Hi there."])
    client = TestClient(create_app(
        ScriptedStt("learn my voice"), FakeTts(), llm, None,
        voiceprints=EnrolPrints(), store=EnrolStore()))
    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        assert _spoken_texts(ws) == ["Sorry, I can't learn voices right now."]
    assert llm.calls == []


def test_command_transcript_is_never_drafted(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    llm = HeldLlm()
    client = TestClient(create_app(
        TextStt("Friday, learn my voice."), FakeTts(), llm, None,
        partial_stt=FixedPartialStt("Friday, learn my voice."),
        voiceid=EnrolVoiceId(), voiceprints=EnrolPrints(), store=EnrolStore()))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, FALLBACK_CHUNKS - 1)
            time.sleep(0.3)
            assert llm.calls == []
            _send_chunks(ws, 0, 1)
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            assert _next_message(ws)["type"] == "transcript"
            texts = _spoken_texts(ws)
    finally:
        llm.release.set()
    assert texts[0] == f"Okay. Please repeat three sentences after me. First: **({ENROL_SENTENCES[0]})**"  # on screen
    assert llm.calls == []
    assert not any("drafted" in r.getMessage() for r in caplog.records)


def _readings(ws):
    got = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            continue
        parsed = json.loads(message["text"])
        if parsed["type"] == "reading":
            got.append((parsed["note"], parsed["sentence"], parsed["done"], parsed["of"]))
        if parsed["type"] == "response_complete":
            return got


def _say(ws, kind="end_utterance"):
    ws.send_bytes(_pcm(1000, 1.0))
    ws.send_text(json.dumps({"type": kind}))
    return _readings(ws)


def test_the_window_is_told_each_sentence_to_read():
    client = _enrol_app(ScriptedStt("Friday, learn my voice.", *ENROL_SENTENCES), FakeLlm(["Hi."]))
    with client.websocket_connect("/ws/session?readings=1") as ws:
        assert _say(ws) == [("Okay. Please repeat three sentences after me. First:", ENROL_SENTENCES[0], 0, 3)]
        assert _say(ws) == [("Thanks. Next:", ENROL_SENTENCES[1], 1, 3)]
        assert _say(ws) == [("Thanks. Last one:", ENROL_SENTENCES[2], 2, 3)]
        assert _say(ws) == [("Thanks. I'll know your voice now.", "", 3, 3)]


def test_the_window_is_told_when_the_reading_stops():
    client = _enrol_app(ScriptedStt("Friday, learn my voice.", "Stop."), FakeLlm(["Hi."]))
    with client.websocket_connect("/ws/session?readings=1") as ws:
        _say(ws)
        assert _say(ws) == [("Okay, I've stopped.", "", 0, 3)]


def test_a_client_that_shows_no_readings_is_told_of_none():
    client = _enrol_app(ScriptedStt("Friday, learn my voice."), FakeLlm(["Hi."]))
    with client.websocket_connect("/ws/session") as ws:
        assert _say(ws) == []


def test_a_reading_her_tool_starts_is_told_too():
    llm = ScriptedToolLlm(["Sure.", [ToolCall("c1", "start_voice_enrolment", '{"person": "me"}')]], ["No."])
    client = TestClient(create_app(
        FakeStt(), FakeTts(), llm, voiceid=EnrolVoiceId(), voiceprints=EnrolPrints(), store=EnrolStore(), tools=_voice_box()))
    with client.websocket_connect("/ws/session?client=tray&readings=1") as ws:
        assert _say(ws) == [("First:", ENROL_SENTENCES[0], 0, 3)]


def test_typed_message_ends_an_active_enrolment():
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("learn my voice")
    with _enrol_app(stt, llm).websocket_connect("/ws/session") as ws:
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        assert _spoken_texts(ws)[0].startswith("Okay.")
        ws.send_text(json.dumps({"type": "text_turn", "text": "hello"}))
        assert _spoken_texts(ws) == ["Okay, I've stopped."]
    assert llm.calls == []


def test_lapse_during_the_wait_makes_an_ordinary_turn():
    from app.enrolment import Enrolment, parse_command as pc

    class Never(Enrolment):
        calls = 0

        @property
        def active(self):
            Never.calls += 1
            return Never.calls == 1  # active for the check, lapsed after the wait

    enrolment = Never(EnrolPrints(), EnrolStore())

    async def run():
        import asyncio
        from app.server import _enrol_reply
        task = asyncio.get_running_loop().create_future()
        task.set_result(VoiceMatch("scored", 3.0, "mic-a", best_person_id=1, best_score=0.9,
                                   embedding=[1.0]))
        return await _enrol_reply(enrolment, "what time is it", task)

    import asyncio
    assert asyncio.run(run()) is None


class SequenceVoiceId(FakeVoiceId):
    """Answers each turn with the next match in the list (the last one repeats)."""

    def __init__(self, *matches):
        super().__init__()
        self.matches = list(matches)

    def identify(self, pcm, mic):
        self.identified.append((len(pcm), mic))
        return self.matches.pop(0) if len(self.matches) > 1 else self.matches[0]


CARRIE = _match(person_id=2, score=0.7, name="Carrie")
RICK = _match(person_id=1, score=0.8)
SHORT = VoiceMatch("too_short", 0.5, "mic-a")


def _carry_turns(stt, voiceid, archive=None, corrector=None, recall=None, llm=None):
    llm = llm or FakeLlm(["Hi there."])
    archive = archive if archive is not None else FormArchive()
    client = TestClient(create_app(stt, FakeTts(), llm, archive, voiceid=voiceid,
                                   corrector=corrector, recall=recall))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(len(stt.texts)):
            _turn_and_voice_id(ws)
    return llm, archive


def _recorded(archive):
    time.sleep(0.3)
    return [c[1] for c in archive.calls if c[0] == "record"]


def _filed(archive):
    time.sleep(0.3)
    return [(i.speaker_id, i.tier) for i in archive.identities]


def test_short_turn_after_a_known_other_person_is_filed_as_her_in_between():
    stt = ScriptedStt("tell me a story", "and another one")
    _, archive = _carry_turns(stt, SequenceVoiceId(CARRIE, SHORT))
    assert _recorded(archive) == ["tell me a story", "and another one"]
    assert _filed(archive) == [(2, STRONG), (2, BETWEEN)]


def test_short_turn_after_the_user_is_filed_as_his_in_between():
    stt = ScriptedStt("tell me a story", "and another one")
    _, archive = _carry_turns(stt, SequenceVoiceId(RICK, SHORT))
    assert _filed(archive) == [(1, STRONG), (1, BETWEEN)]


def test_unavailable_voiceid_is_the_last_strong_speaker_in_between():
    stt = ScriptedStt("tell me a story", "and another one")
    unavailable = VoiceMatch("unavailable", 3.0, "mic-a")
    _, archive = _carry_turns(stt, SequenceVoiceId(CARRIE, unavailable))
    assert _filed(archive) == [(2, STRONG), (2, BETWEEN)]


def test_known_user_turn_moves_the_carry():
    stt = ScriptedStt("tell me a story", "hello again", "and another one")
    _, archive = _carry_turns(stt, SequenceVoiceId(CARRIE, RICK, SHORT))
    assert _filed(archive) == [(2, STRONG), (1, STRONG), (1, BETWEEN)]


def test_short_correction_after_another_person_is_skipped(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    corrector = FakeCorrector()
    stt = ScriptedStt("my secret is blue", "Remember that.")
    _, archive = _carry_turns(stt, SequenceVoiceId(CARRIE, SHORT), corrector=corrector)
    assert corrector.calls == []
    assert any("correction skipped: between speaker" in r.getMessage() for r in caplog.records)
    assert _filed(archive) == [(2, STRONG), (2, BETWEEN)]


def test_skipped_exchange_is_not_in_the_correctors_recent_history():
    corrector = FakeCorrector()
    stt = ScriptedStt("my secret is blue", "Remember that.")
    _carry_turns(stt, SequenceVoiceId(CARRIE, RICK), corrector=corrector)
    assert len(corrector.calls) == 1
    recent = corrector.calls[0][3]
    assert all("secret is blue" not in m["content"] for m in recent)


def _recall_run(identify_match):
    from app.server import RecallGate

    recall = FakeRecall()
    ws = RecordingWebSocket()
    llm = FakeLlm(["Hi."])

    async def go():
        done = asyncio.get_running_loop().create_future()
        done.set_result(identify_match)
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            gate=RecallGate(recall), transcript="hello.", identify=done,
        )

    asyncio.run(go())
    return recall, llm


def test_other_person_turn_recalls_only_what_they_may_see():
    recall, llm = _recall_run(_match(person_id=3, score=0.7, name="Sam"))
    assert [c[0] for c in recall.calls] == [visible_layers(3)]


def test_user_turn_still_gets_the_memory_block():
    recall, llm = _recall_run(_match(person_id=1, score=0.8))
    assert len(recall.calls) == 1
    assert "remembered 1" in _system_entries(llm.calls[0])[0]["content"]


def test_turn_start_mic_is_capped_at_200_characters():
    voiceid = FakeVoiceId()
    with TestClient(_voice_app(voiceid)).websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1, mic="m" * 500)
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_bytes(_pcm(0, SILENCE_TO_END))
        while json.loads(ws.receive_text())["type"] != "voice_id":
            pass
    assert voiceid.identified[0][1] == "m" * 200


def test_typed_sentence_that_looks_like_an_introduction_reaches_the_model():
    llm = FakeLlm(["Sure."])
    with _enrol_app(SttThatMustNotRun(), llm).websocket_connect("/ws/session") as ws:
        _type(ws, "This is Python code, can you check it?")
        _spoken_texts(ws)
        _type(ws, "This is Carrie")
        assert _spoken_texts(ws) == ["Sure."]
    assert len(llm.calls) == 2


def _late_identify(match, delay):
    async def finish():
        await asyncio.sleep(delay)
        return match

    return asyncio.ensure_future(finish())


def test_turn_waits_for_a_late_voice_id_before_deciding():
    carry = IdentityCarry()
    carry.note(TurnIdentity(2, STRONG, "Carrie", True, "scored"))

    async def go():
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Hi."]),
            asyncio.Lock(), [], transcript="hello.",
            identify=_late_identify(_match(person_id=1, score=0.8), 0.2), identity_carry=carry,
        )

    pending = asyncio.run(go())
    assert (pending.identity.speaker_id, pending.identity.tier) == (1, STRONG)
    assert carry.last_strong(600).speaker_id == 1


def test_short_turn_right_after_another_person_is_her_in_between():
    carry = IdentityCarry()
    carry.note(TurnIdentity(2, STRONG, "Carrie", True, "scored"))

    async def go():
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Hi."]),
            asyncio.Lock(), [], transcript="hello.",
            identify=_late_identify(SHORT, 0.0), identity_carry=carry,
        )

    pending = asyncio.run(go())
    assert (pending.identity.speaker_id, pending.identity.tier) == (2, BETWEEN)


def test_voice_id_later_than_the_wait_is_the_carried_speaker_in_between(monkeypatch):
    monkeypatch.setattr("app.server.VOICE_ID_WAIT_SECONDS", 0.05)
    carry = IdentityCarry()
    carry.note(TurnIdentity(2, STRONG, "Carrie", True, "scored"))

    async def go():
        identify = _late_identify(_match(person_id=1, score=0.8), 0.3)
        pending = await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(),
            FakeLlm(["Hi."]), asyncio.Lock(), [], transcript="hello.",
            identify=identify, identity_carry=carry,
        )
        await identify
        return pending

    pending = asyncio.run(go())
    assert (pending.identity.speaker_id, pending.identity.tier,
            pending.identity.source) == (2, BETWEEN, "unfinished")
    assert carry.last_strong(600).speaker_id == 2  # a late voice id never moves the carry


def test_forget_that_skips_other_persons_exchange():
    from app.memory.archive import SessionInfo
    from app.server import TurnRecorder, _Said

    history = [
        _Said(role="user", content="own question", speaker_id=1),
        _Said(role="assistant", content="own answer", speaker_id=1),
        _Said(role="user", content="her question", speaker_id=2),
        _Said(role="assistant", content="her answer", speaker_id=2),
    ]
    corrector = FakeCorrector(_outcome(forgot_exchanges=1, forgot_last_exchange=True,
                                       forget_requested=True))

    async def go():
        recorder = TurnRecorder(FakeArchive(), SessionInfo(client="tray"))
        await _handle_utterance(
            RecordingWebSocket(), b"", FakeStt(), FakeTts(), FakeLlm(["Okay."]),
            asyncio.Lock(), history, recorder=recorder, corrector=corrector,
            transcript="forget that",
        )
        await recorder.close()

    asyncio.run(go())
    assert [m["content"] for m in history] == ["her question", "her answer"]


# ---- Tools step 1: the tool loop, backstop lines, response note

from datetime import datetime as _datetime, timezone as _timezone  # noqa: E402

from app.llm import ToolCall  # noqa: E402
from app.tools import Tool, ToolBox  # noqa: E402
from app.tools.clock import current_time_tool  # noqa: E402

TEN_FORTY = _datetime(2026, 12, 22, 10, 40, tzinfo=_timezone.utc)


class ScriptedToolLlm:
    """Each generate() call plays the next round's script (strings and, for a
    tool call, a final list of ToolCall); the last script repeats. Records each
    call's messages (as sent) and tools."""

    def __init__(self, *rounds):
        self.rounds = list(rounds)
        self.calls = []
        self.tools = []
        self.choices = []
        self.thinks = []

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        self.calls.append([dict(m) for m in history])
        self.tools.append(tools)
        self.choices.append(tool_choice)
        self.thinks.append(think)
        script = self.rounds.pop(0) if len(self.rounds) > 1 else self.rounds[0]
        yield from script


def _writer(events, name="writer"):
    def handler(args, ctx):
        events.append("ran")
        return "written"

    return Tool(name, "Changes things.", {"type": "object", "properties": {}}, handler,
                changes_state=True, note="changed things")


def _tool_names(schemas):
    return [s["function"]["name"] for s in schemas]


def test_tool_round_runs_tool_and_speaks_continuation():
    llm = ScriptedToolLlm(
        ["Let me check.", [ToolCall("c1", "current_time", "{}")]],
        ["It's ten forty."],
        ["ok."],
    )
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        first = _one_turn(ws)
        _one_turn(ws)
    texts = [m["text"] for kind, m in first if kind == "response_text"]
    assert texts == ["Let me check.", "It's ten forty."]
    complete = first[-1][1]
    assert complete["type"] == "response_complete"
    assert complete["tools"] == ["checked the time"]
    assert complete["written"] == "Let me check. It's ten forty."

    assert len(llm.calls) == 3
    round_two = llm.calls[1]
    assert round_two[-2] == {
        "role": "assistant", "content": "Let me check.",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "current_time", "arguments": "{}"}}],
    }
    assert round_two[-1]["role"] == "tool"
    assert round_two[-1]["tool_call_id"] == "c1"
    assert round_two[-1]["content"].startswith("Now: Tuesday, December 22, 2026, 10:40 AM")
    # History keeps the user/assistant pair, and that a tool ran, not what it said.
    view = _model_view(llm.calls[2])
    assert "10:40" not in str(view) and [m["role"] for m in view[1:3]] == ["assistant", "tool"]
    assert view[:1] + view[3:] == [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "Let me check. It's ten forty."},
        {"role": "user", "content": "hello world"},
    ]


def test_empty_tool_call_ids_are_paired():
    llm = ScriptedToolLlm(
        [[ToolCall("", "current_time", "{}"), ToolCall("", "current_time", "{}")]],
        ["Ten forty."],
    )
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert messages[-1][1]["tools"] == ["checked the time"]
    round_two = llm.calls[1]
    ids = [c["id"] for c in round_two[-3]["tool_calls"]]
    assert ids[0] and ids[1] and ids[0] != ids[1]
    assert [m["tool_call_id"] for m in round_two[-2:]] == ids


def test_at_most_three_tool_rounds():
    llm = ScriptedToolLlm([[ToolCall("c", "current_time", "{}")]])
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert messages[-1][0] == "response_complete"
    # The fourth round ends in tool calls again with nothing spoken: one retry without tools.
    assert len(llm.calls) == 5
    assert all(t is not None for t in llm.tools[:3])
    assert llm.tools[3] is None and llm.tools[4] is None


def test_barge_in_during_tool_round_stops():
    cancel = threading.Event()

    def handler(args, ctx):
        cancel.set()  # the user talks over her while the tool runs
        return "slow result"

    box = ToolBox([Tool("slow", "Slow.", {"type": "object", "properties": {}}, handler, note="looked")])
    llm = ScriptedToolLlm(["Let me look.", [ToolCall("s1", "slow", "{}")]], ["Never said."])
    ws = RecordingWebSocket()

    async def go():
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            cancel=cancel, transcript="look it up.", tools=box,
        )

    pending = asyncio.run(go())
    assert len(llm.calls) == 1
    assert pending is not None and pending.interrupted
    assert pending.written == "Let me look."

    # Finalized like any cut-off reply: the history's answer ends with the mark.
    from app.server import CUT_OFF_MARK, _Session

    history = []
    session = _Session(RecordingWebSocket(), FakeStt(), FakeTts(), llm, asyncio.Lock(), history,
                       None, None, None, None)
    session._pending = pending
    session.finalize()
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"].endswith(CUT_OFF_MARK)


def test_typed_turn_offers_only_read_only_tools():
    events = []
    llm = ScriptedToolLlm(["ok."])
    box = ToolBox([current_time_tool(), _writer(events)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)
        _type(ws, "what time is it")
        _drain_utterance(ws)
    assert _tool_names(llm.tools[0]) == ["current_time", "writer"]
    assert _tool_names(llm.tools[1]) == ["current_time"]


def _run_tool_draft(llm, box, events, confirm=None):
    ws = RecordingWebSocket()

    async def on_commit(text):
        events.append("committed")

    async def go():
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            transcript="change it.", on_commit=on_commit, confirm=confirm, tools=box,
        )

    return ws, asyncio.run(go())


def test_draft_pauses_before_state_changing_tool():
    events = []
    llm = ScriptedToolLlm([[ToolCall("w1", "writer", "{}")]], ["Done it for you."])
    ws, pending = _run_tool_draft(llm, ToolBox([_writer(events)]), events)
    assert events == ["committed", "ran"]
    assert pending is not None
    assert ws.events[-1] == "response_complete"

    # A draft cancelled at its commit never runs the tool.
    events = []
    llm = ScriptedToolLlm([[ToolCall("w1", "writer", "{}")]], ["Done it for you."])

    async def refuse():
        return None

    ws, pending = _run_tool_draft(llm, ToolBox([_writer(events)]), events, confirm=refuse)
    assert events == []
    assert pending is None
    assert ws.events == []
    assert len(llm.calls) == 1


def test_draft_cancelled_while_waiting_at_the_commit_never_runs_the_tool():
    events = []
    cancel = threading.Event()
    llm = ScriptedToolLlm([[ToolCall("w1", "writer", "{}")]], ["Done it for you."])
    ws = RecordingWebSocket()

    async def on_commit(text):
        events.append("committed")

    async def confirm():
        # A voiced chunk arrives while the worker waits at the commit.
        cancel.set()
        return "change it."

    async def go():
        return await asyncio.wait_for(_handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            cancel=cancel, transcript="change it.", on_commit=on_commit, confirm=confirm,
            tools=ToolBox([_writer(events)]),
        ), timeout=5)

    pending = asyncio.run(go())
    assert events == []
    assert pending is None
    assert ws.events == []
    assert len(llm.calls) == 1


def test_typed_turn_never_notes_a_refused_tool():
    events = []
    # The model calls the state-changing tool anyway, though it wasn't offered.
    llm = ScriptedToolLlm([[ToolCall("w1", "writer", "{}")]], ["I can't do that from here."])
    client = TestClient(create_app(SttThatMustNotRun(), FakeTts(), llm,
                                   tools=ToolBox([current_time_tool(), _writer(events)])))
    with client.websocket_connect("/ws/session") as ws:
        _type(ws, "change it")
        messages = _receive_until_complete(ws)
    assert events == []
    assert messages[-1][1]["tools"] == []
    assert llm.calls[1][-1]["content"] == "That can't be done from a typed message."


def test_draft_runs_read_only_tools_without_waiting():
    events = []
    llm = ScriptedToolLlm([[ToolCall("c1", "current_time", "{}")]], ["It is ten forty now."])
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    ws, pending = _run_tool_draft(llm, box, events)
    assert pending is not None
    assert len(llm.calls) == 2
    assert ws.events[:3] == ["transcript", "response_text", "audio"]


def test_now_and_voice_lines_in_system_prompt():
    llm = ScriptedToolLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=FakeRecall()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    for call in llm.calls:
        assert call[0]["role"] == "system"
        assert call[0]["content"].startswith("Now: ")
        assert "\nVoice ID this turn: " in call[0]["content"]
        assert "remembered" in call[1]["content"]  # the memory block comes after it
        assert sum(m["content"].startswith("Now: ") for m in call if m["role"] == "system") == 1
    assert "\nVoice ID this turn: voice not checked yet." in llm.calls[0][0]["content"]


def test_typed_turn_voice_line():
    llm = ScriptedToolLlm(["Hi."])
    client = TestClient(create_app(SttThatMustNotRun(), FakeTts(), llm))
    with client.websocket_connect("/ws/session") as ws:
        _type(ws, "hello")
        _drain_utterance(ws)
    assert "\nVoice ID this turn: typed message, no voice.\nSpeaker this turn: " \
        in llm.calls[0][0]["content"]


def _line_match(reason, score=None, person=None, name=None):
    return VoiceMatch(reason=reason, speech_seconds=2.0, mic="m", best_person_id=person,
                      best_name=name, best_score=score)


def test_voice_line_texts():
    from app.server import voice_line

    assert voice_line(None, typed=True, done=False) == "Voice ID this turn: typed message, no voice."
    assert voice_line(None, typed=False, done=False) == "Voice ID this turn: voice not checked yet."
    assert voice_line(_line_match("scored", 0.784, 1, "Rick"), typed=False, done=True) \
        == "Voice ID this turn: Rick, 78% match; your levels strong 0.50, in-between 0.35."
    assert voice_line(_line_match("scored", 0.62, 2), typed=False, done=True) \
        == "Voice ID this turn: person 2, 62% match; your levels strong 0.50, in-between 0.35."
    assert voice_line(_line_match("scored", 0.41, 1, "Rick"), typed=False, done=True) \
        == "Voice ID this turn: unknown voice."
    assert voice_line(_line_match("too_short"), typed=False, done=True) \
        == "Voice ID this turn: too short to score."
    assert voice_line(_line_match("no_prints"), typed=False, done=True) \
        == "Voice ID this turn: no voices enrolled yet."
    assert voice_line(_line_match("unavailable"), typed=False, done=True) \
        == "Voice ID this turn: voice ID is unavailable."
    assert voice_line(None, typed=False, done=True) == "Voice ID this turn: voice ID is unavailable."


def test_voice_line_carries_levels():
    from app.server import voice_line

    m = VoiceMatch("scored", 2.0, "yeti", best_person_id=1, best_name="Rick", best_score=0.78,
                   strong_level=0.5, between_level=0.35)
    assert voice_line(m, typed=False, done=True) == \
        "Voice ID this turn: Rick, 78% match; your levels strong 0.50, in-between 0.35."
    m = VoiceMatch("scored", 2.0, "yeti", best_person_id=2, best_name="Allie", best_score=0.47,
                   strong_level=0.45, between_level=0.30)
    assert voice_line(m, typed=False, done=True) == \
        "Voice ID this turn: Allie, 47% match; your levels strong 0.45, in-between 0.30."


def test_no_tools_box_sends_no_tools():
    llm = ScriptedToolLlm(["Hi."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert llm.tools == [None]
    assert messages[-1][1]["tools"] == []


def test_a_no_tools_round_ending_in_tool_calls_is_asked_once_more():
    from app.server import NO_TOOLS_NOTE

    llm = ScriptedToolLlm(
        [[ToolCall("a", "current_time", "{}")]],
        [[ToolCall("b", "current_time", "{}")]],
        [[ToolCall("c", "current_time", "{}")]],
        [[ToolCall("d", "current_time", "{}")]],
        ["It is ten forty."],
    )
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert [m["text"] for kind, m in messages if kind == "response_text"] == ["It is ten forty."]
    assert len(llm.calls) == 5
    assert llm.tools[3] is None and llm.tools[4] is None
    assert llm.calls[4][0] == {"role": "system", "content": NO_TOOLS_NOTE}


def test_a_retry_that_still_ends_in_tool_calls_does_not_loop():
    llm = ScriptedToolLlm([[ToolCall("c", "current_time", "{}")]])
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert messages[-1][0] == "response_complete"
    assert len(llm.calls) == 5


def test_raw_tool_call_text_after_a_real_tool_round_is_asked_again_without_tools():
    from app.server import NO_TOOLS_NOTE

    llm = ScriptedToolLlm(
        [[ToolCall("a", "current_time", "{}")]],
        ["<tool_call><function=x></function></tool_call>"],
        ["It is ten forty."],
    )
    box = ToolBox([current_time_tool(now=lambda: TEN_FORTY)])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert [m["text"] for kind, m in messages if kind == "response_text"] == ["It is ten forty."]
    assert len(llm.calls) == 3
    assert llm.tools[2] is None
    assert llm.calls[2][0] == {"role": "system", "content": NO_TOOLS_NOTE}


def test_a_failed_tool_leaves_no_note():
    from app.tools import ToolFailed

    def fail(args, ctx):
        raise ToolFailed("The weather service didn't answer.")

    box = ToolBox([Tool("weather", "W.", {"type": "object", "properties": {}}, fail,
                        note="checked the weather")])
    llm = ScriptedToolLlm([[ToolCall("w", "weather", "{}")]], ["I couldn't reach it."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert messages[-1][1]["tools"] == []
    assert llm.calls[1][-1]["content"] == "The weather service didn't answer."


def test_barge_in_does_not_wait_for_a_running_tool():
    cancel = threading.Event()
    box = ToolBox([Tool("slow", "Slow.", {"type": "object", "properties": {}},
                        lambda a, c: time.sleep(3) or "late", timeout_s=10.0, note="looked")])
    llm = ScriptedToolLlm(["Let me look.", [ToolCall("s1", "slow", "{}")]], ["Never said."])
    threading.Timer(0.3, cancel.set).start()

    async def go():
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            cancel=cancel, transcript="look it up.", tools=box,
        )

    started = time.monotonic()
    pending = asyncio.run(go())
    assert time.monotonic() - started < 2
    assert pending is not None and pending.interrupted
    assert len(llm.calls) == 1


# ---- Short wake-word turns: an early transcript, and the quick path when
# they ask something

PRE_ROLL_CHUNKS = 7  # the wake word's pre-roll, counted as no speech


def _wake_start(ws, turn_id=1, follow_up=False):
    _stream_start(ws, turn_id, follow_up=follow_up,
                  pre_roll_bytes=PRE_ROLL_CHUNKS * 2560, pre_roll_voiced_seconds=0.0)
    ws.send_bytes(_pcm(5000, PRE_ROLL_CHUNKS * CHUNK_SECONDS))


def test_bare_wake_turn_gets_an_early_transcript_and_ends_on_the_1_5_s_fallback(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = TextStt("Friday.")
    client = _quick_app(stt, FakeLlm(["Yes, what's up?"]),
                        partial_stt=FixedPartialStt("Friday."))
    with client.websocket_connect("/ws/session") as ws:
        _wake_start(ws)
        _send_chunks(ws, 0, 4)
        assert _wait_until(lambda: stt.calls == 1, timeout=1.0)
        _send_chunks(ws, 0, FALLBACK_CHUNKS - 4)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript == {"type": "transcript", "text": "Friday."}
    assert texts == ["Yes, what's up?"]
    # The name check reused the early transcript.
    assert stt.calls == 1
    messages = _messages(caplog)
    assert not any("drafted" in m for m in messages)
    assert any(m.startswith("turn 1 ended (silence)") for m in messages)


def test_short_wake_turn_that_asks_something_takes_the_quick_path(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = TextStt("Friday, are you there?")
    client = _quick_app(stt, FakeLlm(["Yes, I'm here."]),
                        partial_stt=FixedPartialStt("Friday, are you there?"))
    with client.websocket_connect("/ws/session") as ws:
        _wake_start(ws)
        ws.send_bytes(_pcm(1000, 4 * CHUNK_SECONDS))  # 0.32 s: under the minimum
        _send_chunks(ws, 0, FALLBACK_CHUNKS - 1)
        # Never enough silence for the fallback: only a draft can end it.
        assert _wait_until(lambda: any("ended (quick)" in m for m in _messages(caplog)),
                           timeout=1.0)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
        _assert_no_more_replies(ws, 2)
    assert transcript == {"type": "transcript", "text": "Friday, are you there?"}
    assert texts == ["Yes, I'm here."]
    messages = _messages(caplog)
    assert any(m.startswith("turn 1 drafted after 0.") for m in messages)
    assert any(m.startswith("turn 1: first audio ") and m.endswith("(quick)") for m in messages)


def test_short_wake_turn_with_only_her_name_does_not_draft(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = TextStt("Friday.")
    client = _quick_app(stt, FakeLlm(["Yes, what's up?"]),
                        partial_stt=FixedPartialStt("Friday."))
    with client.websocket_connect("/ws/session") as ws:
        _wake_start(ws)
        ws.send_bytes(_pcm(1000, 4 * CHUNK_SECONDS))
        _send_chunks(ws, 0, FALLBACK_CHUNKS - 1)
        time.sleep(0.3)
        assert not any("ended" in m for m in _messages(caplog))
        _send_chunks(ws, 0, 1)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript["text"] == "Friday."
    assert texts == ["Yes, what's up?"]
    assert stt.calls == 1  # the name check reused the speculation
    messages = _messages(caplog)
    assert not any("drafted" in m for m in messages)
    assert any(m.startswith("turn 1 ended (silence)") for m in messages)


def test_follow_up_with_no_speech_past_its_opening_gets_no_early_transcript():
    stt = TextStt("Friday.")
    client = _quick_app(stt, FakeLlm(["Unused."]), partial_stt=FixedPartialStt("Friday."))
    with client.websocket_connect("/ws/session") as ws:
        _wake_start(ws, follow_up=True)
        _send_chunks(ws, 0, 8)
        time.sleep(0.3)
        assert stt.calls == 0
        _send_chunks(ws, 0, UNFINISHED_CHUNKS - 8)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws)["type"] == "response_complete"
    assert stt.calls == 1  # only the short-follow-up check at the end, none early


def test_short_follow_up_that_asks_something_does_not_draft(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    llm = FakeLlm(["Unused."])
    client = _quick_app(NoSpeechStt("Friday, are you there?", 0.6), llm,
                        partial_stt=FixedPartialStt("Friday, are you there?"))
    with client.websocket_connect("/ws/session") as ws:
        _wake_start(ws, follow_up=True)
        ws.send_bytes(_pcm(1000, 4 * CHUNK_SECONDS))
        _send_chunks(ws, 0, FALLBACK_CHUNKS)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws)["type"] == "response_complete"
    assert llm.calls == []
    assert not any("drafted" in m for m in _messages(caplog))


def test_short_wake_turn_name_check_transcribes_when_the_speculation_is_stale():
    # The pause's transcript is stale (more speech came after it started):
    # the name check transcribes the whole turn again.
    stt = FirstCallBlocksStt("Uh.", "Hey Friday.")
    client = _quick_app(stt, FakeLlm(["Yes?"]), partial_stt=FixedPartialStt("uh"))
    try:
        with client.websocket_connect("/ws/session") as ws:
            _wake_start(ws)
            ws.send_bytes(_pcm(1000, 2 * CHUNK_SECONDS))
            _send_chunks(ws, 0, 3)
            assert _wait_until(lambda: stt.calls == 1)
            ws.send_bytes(_pcm(1000, 2 * CHUNK_SECONDS))
            ws.send_bytes(_pcm(0, SILENCE_TO_END))
            assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
            calls = stt.calls
            stt.release.set()
            transcript, _ = _drain_reply(ws)
    finally:
        stt.release.set()
    assert transcript["text"] == "Hey Friday."
    assert calls == 2


# ---- Tools step 2: voice tools wired into the session and the reply

from app.server import VoiceSession, _speaker_waiter  # noqa: E402
from app.tools.voice import voice_tools  # noqa: E402
from app.tools.levels import level_tools  # noqa: E402
from app.memory.voicelevels import Levels  # noqa: E402


class _VoicePrints(EnrolPrints):
    pass


class _VoiceLevels:
    def household(self):
        raise AssertionError("not used")


def _voice_box():
    return ToolBox(voice_tools(_VoicePrints(), _VoiceLevels(), lambda pid: "Rick"))


def test_enrolment_tool_hands_over_and_ends_the_reply():
    llm = ScriptedToolLlm(
        ["Sure.", [ToolCall("c1", "start_voice_enrolment", '{"person": "me"}')]],
        ["This must not be asked."],
    )
    client = TestClient(create_app(
        FakeStt(), FakeTts(), llm, voiceid=EnrolVoiceId(), voiceprints=EnrolPrints(),
        store=EnrolStore(), tools=_voice_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        ws.send_bytes(_pcm(1000, 1.0))
        ws.send_text(json.dumps({"type": "end_utterance"}))
        messages = []
        while True:
            message = ws.receive()
            if message.get("bytes") is not None:
                continue
            parsed = json.loads(message["text"])
            messages.append(parsed)
            if parsed["type"] == "response_complete":
                break
    spoken = [m["text"] for m in messages if m["type"] == "response_text"]
    assert spoken[0] == "Sure."
    # The hand-over text is split into sentences like a normal reply.
    assert spoken[1] == "Okay. Please repeat three sentences after me."
    assert spoken[2] == f"First: **({ENROL_SENTENCES[0]})**"
    assert len(spoken) == 3
    assert len(llm.calls) == 1
    assert messages[-1]["written"].startswith("Sure. Okay. Please repeat") and "**" not in messages[-1]["written"]


def test_later_turn_enrolment_continues_without_the_model():
    llm = ScriptedToolLlm(
        ["Sure.", [ToolCall("c1", "start_voice_enrolment", '{"person": "me"}')]],
        ["This must not be asked."],
    )
    prints = EnrolPrints()
    stt = ScriptedStt("please teach me your ears", "one", "two", "three")
    client = TestClient(create_app(
        stt, FakeTts(), llm, voiceid=EnrolVoiceId(), voiceprints=prints,
        store=EnrolStore(), tools=_voice_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(4):
            ws.send_bytes(_pcm(1000, 1.0))
            ws.send_text(json.dumps({"type": "end_utterance"}))
            texts = _spoken_texts(ws)
    # Only the first utterance reached the model (it called the tool); the
    # three readings went to the enrolment.
    assert len(llm.calls) == 1
    assert texts == ["Thanks. I'll know your voice now."]
    assert prints.saved == [(1, "mic-a", 3, "wespeaker")]


def test_turn_no_counts_committed_turns_only():
    session = VoiceSession()
    ws = RecordingWebSocket()

    async def on_commit(text):
        pass

    async def draft(cancel):
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Hi."]), asyncio.Lock(), [],
            transcript="hello.", on_commit=on_commit, cancel=cancel, voice_session=session)

    cancelled = threading.Event()
    cancelled.set()
    asyncio.run(draft(cancelled))
    assert session.turn_no == 0
    asyncio.run(draft(threading.Event()))
    assert session.turn_no == 1

    async def undrafted():
        return await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Hi."]), asyncio.Lock(), [],
            transcript="hello.", voice_session=session)

    asyncio.run(undrafted())
    assert session.turn_no == 2


def _waiter_with(task_factory, monkeypatch, wait=0.05):
    monkeypatch.setattr("app.server.VOICE_ID_WAIT_SECONDS", wait)

    async def go():
        task = task_factory()
        waiter = _speaker_waiter(task)
        return await asyncio.to_thread(waiter)

    return asyncio.run(go())


def test_speaker_waiter_ignores_the_carry(monkeypatch):
    async def never():
        await asyncio.sleep(30)

    # Unfinished after the wait: None, even though a speaker was carried.
    assert _waiter_with(lambda: asyncio.create_task(never()), monkeypatch) is None
    assert _speaker_waiter(None)() is None


def test_speaker_waiter_returns_a_finished_too_short_match(monkeypatch):
    short = VoiceMatch("too_short", 0.4, "mic-a")

    async def quick():
        return short

    assert _waiter_with(lambda: asyncio.create_task(quick()), monkeypatch) is short


def test_speaker_waiter_is_none_for_failed_and_cancelled(monkeypatch):
    async def boom():
        raise RuntimeError("no")

    def cancelled():
        task = asyncio.create_task(asyncio.sleep(30))
        task.cancel()
        return task

    assert _waiter_with(lambda: asyncio.create_task(boom()), monkeypatch) is None
    assert _waiter_with(cancelled, monkeypatch) is None


def test_ok_results_kept_for_ten_minutes():
    session = VoiceSession()
    session.recent.append((0.0, "Voice ID said 78%."))
    assert session.recent_texts(599.0) == ["Voice ID said 78%."]
    assert session.recent_texts(601.0) == []


def test_typed_turn_offers_no_voice_change_tools():
    llm = ScriptedToolLlm(["ok."])
    box = ToolBox([current_time_tool(), *voice_tools(_VoicePrints(), _VoiceLevels(), lambda p: "Rick")])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session") as ws:
        _utter(ws)
        _drain_utterance(ws)
        _type(ws, "how is voice id")
        _drain_utterance(ws)
    changes = {t.name for t in voice_tools(_VoicePrints(), _VoiceLevels(), lambda p: "Rick")
               if t.changes_state}
    assert len(changes) == 5
    assert changes.isdisjoint(_tool_names(llm.tools[1]))
    assert changes <= set(_tool_names(llm.tools[0]))


# --- truth check and the two small fixes beside it ---------------------------

from app.truth import TRUTH_NOTE, UNCHECKED_TEXT  # noqa: E402

GUESS = "It's 45 degrees and cloudy outside right now."


def _weather_box():
    def handler(args, ctx):
        return "Zion: 55F, overcast"

    return ToolBox([Tool("weather", "Weather.", {"type": "object", "properties": {}}, handler)])


def _texts_of(messages):
    return [m["text"] for kind, m in messages if kind == "response_text"]


def test_caught_sentence_is_not_spoken_and_she_is_told_to_look_it_up():
    llm = ScriptedToolLlm(
        ["Well, hello there my friend.", " ", GUESS, " And more words after it."],
        [[ToolCall("w", "weather", "{}")]],
        ["It's 55 degrees and overcast out there."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == [
        "Well, hello there my friend.", "It's 55 degrees and overcast out there."]
    assert len(llm.calls) == 3
    # The note is a leading system entry; no system message follows a non-system one.
    assert llm.calls[1][0] == {"role": "system", "content": TRUTH_NOTE}
    roles = [m["role"] for m in llm.calls[1]]
    assert "system" not in roles[roles.index(next(r for r in roles if r != "system")):]
    assert llm.calls[1][-1] == {"role": "assistant", "content": "Well, hello there my friend."}
    assert llm.tools[1] is not None  # tools are still offered
    # round 2 calls the weather tool; round 3 answers from its result
    assert llm.calls[2][-1]["role"] == "tool"
    complete = messages[-1][1]
    assert complete["written"] == "Well, hello there my friend. It's 55 degrees and overcast out there."


def test_the_round_after_a_catch_must_call_a_tool():
    llm = ScriptedToolLlm(
        [GUESS],
        [[ToolCall("w", "weather", "{}")]],
        ["It's 55 degrees and overcast out there."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert llm.choices == [None, "required", None]
    assert _texts_of(messages) == ["It's 55 degrees and overcast out there."]


def test_a_general_figure_is_answered():
    llm = ScriptedToolLlm(["A fever is usually over 100 degrees."])
    client = TestClient(create_app(ScriptedStt("When is it a fever?"), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == ["A fever is usually over 100 degrees."]


@pytest.mark.parametrize("before", [None, "What's the weather on Saturday?"])
def test_an_oven_temperature_is_answered_even_after_the_weather(before):
    answer = "It's about 375 degrees, in a hot oven."
    llm = ScriptedToolLlm(*([["Let me see about that first."]] if before else []), [answer])
    asked = [*([before] if before else []), "What temperature do I bake bread at?"]
    client = TestClient(create_app(ScriptedStt(*asked), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in asked:
            messages = _one_turn(ws)
    assert _texts_of(messages) == [answer]
    assert "Call the weather tool this turn" not in str(llm.calls[-1])


def test_a_follow_up_to_the_weather_is_still_checked():
    llm = ScriptedToolLlm(
        ["Let me see about that first."], ["Probably around 65 degrees then."],
        [[ToolCall("w", "weather", "{}")]], ["It's 55 degrees and overcast out there."])
    client = TestClient(create_app(
        ScriptedStt("What's the weather on Saturday?", "And the day after?"), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        messages = _one_turn(ws)
    assert _texts_of(messages) == ["It's 55 degrees and overcast out there."]


def test_caught_in_final_round_speaks_unchecked_text():
    llm = ScriptedToolLlm(["Well, hello there my friend.", " ", GUESS])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))  # no tools: a no-tools round
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == ["Well, hello there my friend.", UNCHECKED_TEXT]
    assert len(llm.calls) == 1


def test_caught_in_the_only_a_tool_call_retry_speaks_unchecked_text():
    llm = ScriptedToolLlm(
        [[ToolCall("a", "weather", "{}")]],
        ["<tool_call><function=x></function></tool_call>"],
        [GUESS],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == [UNCHECKED_TEXT]


def test_caught_sentence_never_in_written_reply():
    llm = ScriptedToolLlm(["Well, hello there my friend.", " ", GUESS], ["Done now."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        first = _one_turn(ws)
        _one_turn(ws)
    assert "45" not in first[-1][1]["written"]
    # nor in the next turn's history
    assert all("45" not in str(m.get("content")) for m in _model_view(llm.calls[-1])
               if m.get("role") == "assistant")


def test_truth_check_log_line_has_no_figures(caplog):
    llm = ScriptedToolLlm(["Well, hello there my friend.", " ", GUESS])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))
    with caplog.at_level(logging.INFO, logger="app.server"):
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _one_turn(ws)
    lines = [r.getMessage() for r in caplog.records if "truth check" in r.getMessage()]
    assert lines == ["truth check caught weather with no source"]


def test_ordinary_turn_without_figures_is_unchanged_by_the_check():
    llm = ScriptedToolLlm(["I changed 3 files in version 2.0 today."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == ["I changed 3 files in version 2.0 today."]


def test_figure_in_the_users_own_words_passes():
    class Said(FakeStt):
        def transcribe(self, *a, **k):
            return "it is 70 degrees in here"

    llm = ScriptedToolLlm(["Right, 70 degrees inside is cozy."])
    client = TestClient(create_app(Said(), FakeTts(), llm))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == ["Right, 70 degrees inside is cozy."]


def test_handover_text_is_spoken_as_separate_sentences():
    def handler(args, ctx):
        return "Okay, I'm ready for you. Please repeat three sentences after me."

    box = ToolBox([Tool("enrol", "Enrol.", {"type": "object", "properties": {}}, handler)])
    box.run_with_status = lambda call, ctx, should_stop=None: (
        "Okay, I'm ready for you. Please repeat three sentences after me.", "handover")
    llm = ScriptedToolLlm([[ToolCall("e", "enrol", "{}")]])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=box))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages) == [
        "Okay, I'm ready for you.", "Please repeat three sentences after me."]


def test_add_result_drops_entries_older_than_ten_minutes():
    now = [0.0]
    session = VoiceSession(clock=lambda: now[0])
    session.add_result("old")
    now[0] = 601.0
    session.add_result("new")
    assert [t for _, t in session.recent] == ["new"]


def test_a_caught_round_that_said_nothing_adds_no_assistant_message():
    llm = ScriptedToolLlm([GUESS], ["Done now, all good."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert llm.calls[1][0] == {"role": "system", "content": TRUTH_NOTE}
    assert [m["role"] for m in llm.calls[1]] == ["system", "system", "user"]
    assert llm.calls[1][1]["content"].startswith("Now: ")
    assert _texts_of(messages) == ["Done now, all good."]


def test_a_figure_only_in_the_memory_block_is_caught():
    class Recall(FakeRecall):
        def recall(self, *a):
            result = super().recall(*a)
            result.core[0].text = "the weather was 45 degrees outside last week"
            return result

    llm = ScriptedToolLlm([GUESS], ["Done now, all good."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, recall=Recall()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert any("45 degrees" in m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert _texts_of(messages) == [UNCHECKED_TEXT]


class _TinyLevels:
    def __init__(self):
        self.applied = []

    def household(self):
        return Levels(0.50, 0.35, own=False)

    def for_person(self, pid):
        return Levels(0.50, 0.35, own=False)

    def inheriting(self):
        return [2]

    def floor(self, pid):
        return 0.30

    def household_floor(self):
        return 0.30

    def recent_average(self, pid):
        return 0.70

    def apply(self, scope, values, changed_by):
        self.applied.append((scope, values, changed_by))


def _known_task():
    async def known():
        return VoiceMatch("scored", 3.0, "yeti", best_person_id=2, best_name="Rick",
                          best_score=0.78, strong_level=0.50, between_level=0.35)

    return asyncio.ensure_future(known())


def _level_turn(session, levels, llm, draft, transcript):
    ws = RecordingWebSocket()
    box = ToolBox(level_tools(levels))

    async def on_commit(text):
        pass

    async def go():
        identify = _known_task()
        await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(), [],
            transcript=transcript, on_commit=on_commit if draft else None,
            identify=identify, tools=box, voice_session=session)

    asyncio.run(go())


_PROPOSE = [ToolCall("a", "propose_match_level", '{"level": "strong", "value": 0.45}')]
_CONFIRM = [ToolCall("b", "confirm_match_level", '{"id": "p1"}')]


def test_a_draft_cannot_confirm_its_own_proposal_in_the_same_reply():
    session, levels = VoiceSession(), _TinyLevels()
    llm = ScriptedToolLlm([_PROPOSE], [_CONFIRM], ["Okay."])
    _level_turn(session, levels, llm, True, "lower my level.")
    assert levels.applied == []
    assert session.pending is not None and session.pending.turn_no == session.turn_no == 1
    # On the next committed turn the confirm goes through.
    _level_turn(session, levels, ScriptedToolLlm([_CONFIRM], ["Done."]), True, "yes, confirm.")
    assert levels.applied != []


def test_a_cancelled_drafts_proposal_cannot_be_confirmed_by_the_redraft():
    session, levels = VoiceSession(), _TinyLevels()
    cancelled = threading.Event()
    cancelled.set()
    ws = RecordingWebSocket()

    async def on_commit(text):
        pass

    async def first():
        await _handle_utterance(
            ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), ScriptedToolLlm([_PROPOSE], ["Hi."]),
            asyncio.Lock(), [], transcript="lower it.", on_commit=on_commit, cancel=cancelled,
            identify=_known_task(), tools=ToolBox(level_tools(levels)), voice_session=session)

    asyncio.run(first())
    assert session.turn_no == 0
    _level_turn(session, levels, ScriptedToolLlm([_CONFIRM], ["Okay."]), True, "lower it.")
    assert levels.applied == []


def test_an_undrafted_turn_stamps_its_own_number():
    session, levels = VoiceSession(), _TinyLevels()
    _level_turn(session, levels, ScriptedToolLlm([_PROPOSE], ["Okay."]), False, "lower it.")
    assert session.pending.turn_no == session.turn_no == 1


def test_ok_tool_results_back_later_figures_but_hand_overs_do_not():
    session = VoiceSession()
    ws = RecordingWebSocket()

    def ok_handler(args, ctx):
        return "Zion: 55F, overcast"

    box = ToolBox([Tool("weather", "Weather.", {"type": "object", "properties": {}}, ok_handler)])
    llm = ScriptedToolLlm([[ToolCall("w", "weather", "{}")]], ["It is 55 degrees out. All good."])

    async def go(llm_, box_):
        await _handle_utterance(ws, b"\x00\x00" * 100, FakeStt(), FakeTts(), llm_, asyncio.Lock(), [],
                                transcript="weather?", tools=box_, voice_session=session)

    asyncio.run(go(llm, box))
    assert session.recent_texts() == ["Zion: 55F, overcast"]
    assert len(llm.calls) == 2  # the 55 degrees sentence was not caught

    box2 = ToolBox([Tool("hand", "Hand.", {"type": "object", "properties": {}}, ok_handler)])
    box2.run_with_status = lambda call, ctx, should_stop=None: ("Hand over 99F text.", "handover")
    session2_before = list(session.recent)
    asyncio.run(go(ScriptedToolLlm([[ToolCall("h", "hand", "{}")]]), box2))
    assert session.recent == session2_before


def _weather_and_change_box():
    def handler(args, ctx):
        return "Zion: 55F, overcast"

    def change(args, ctx):
        return "changed"

    return ToolBox([
        Tool("weather", "Weather.", {"type": "object", "properties": {}}, handler),
        Tool("confirm_match_level", "Confirm.", {"type": "object", "properties": {}}, change,
             changes_state=True),
    ])


def test_a_forced_lookup_offers_only_read_only_tools():
    llm = ScriptedToolLlm(
        [GUESS],
        [[ToolCall("w", "weather", "{}")]],
        ["It's 55 degrees and overcast out there."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_and_change_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert llm.choices[1] == "required"
    assert [t["function"]["name"] for t in llm.tools[1]] == ["weather"]
    assert {t["function"]["name"] for t in llm.tools[0]} == {"weather", "confirm_match_level"}


def test_a_caught_voice_change_claim_is_not_forced():
    llm = ScriptedToolLlm(
        ["I've undone the match level change."],
        ["Sorry, I haven't changed anything yet."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_and_change_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert llm.choices[:2] == [None, None]
    assert _texts_of(messages) == ["Sorry, I haven't changed anything yet."]


def test_pending_line_names_the_waiting_proposal_until_it_expires():
    from app.server import pending_line
    from app.tools.levels import Proposal
    p = Proposal("p1", None, "strong", 0.52, 0.50, 3, 100.0)
    line = pending_line(p, clock=lambda: 130.0)
    assert line == ("Waiting for confirmation: the household's strong level from 0.50 to 0.52. "
                    "If the speaker agrees now, call confirm_match_level.")
    assert pending_line(p, clock=lambda: 221.0) is None
    assert pending_line(None) is None


def test_a_caught_voice_change_claim_gets_the_claim_note():
    from app.truth import CLAIM_NOTE
    llm = ScriptedToolLlm(
        ["I've undone the match level change."],
        ["Sorry, I haven't changed anything yet."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_and_change_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert llm.calls[1][0] == {"role": "system", "content": CLAIM_NOTE}


def test_voice_session_keeps_the_latest_scored_voice_for_two_minutes():
    from app.server import VoiceSession
    now = [0.0]
    vs = VoiceSession(clock=lambda: now[0])
    scored = VoiceMatch("scored", 3.0, "yeti", best_person_id=1, best_score=0.77)
    vs.note_voice(scored)
    vs.note_voice(VoiceMatch("too_short", 1.0, "yeti"))  # never replaces it
    now[0] = 100.0
    assert vs.previous_voice(120) is scored
    now[0] = 121.0
    assert vs.previous_voice(120) is None


def test_level_intent_reads_a_plain_yes_or_undo():
    from types import SimpleNamespace
    from app.server import level_intent
    from app.tools.levels import Proposal
    waiting = SimpleNamespace(pending=Proposal("p1", 1, "strong", 0.51, 0.50, 3, 100.0),
                              level_changed_at=None)
    at = lambda: 130.0  # noqa: E731
    assert level_intent("Yeah, go in and set that.", waiting, at) == "confirm_match_level"
    assert level_intent("Yes, do it.", waiting, at) == "confirm_match_level"
    assert level_intent("No, don't do that.", waiting, at) is None
    assert level_intent("What's the weather?", waiting, at) is None
    assert level_intent("Yes, do it.", waiting, lambda: 300.0) is None  # expired
    changed = SimpleNamespace(pending=None, level_changed_at=100.0)
    assert level_intent("Undo that.", changed, at) == "undo_match_level"
    assert level_intent("Undo that.", changed, lambda: 800.0) is None
    assert level_intent("Undo that.", SimpleNamespace(pending=None, level_changed_at=None), at) is None
    assert level_intent("Yes, do it.", None, at) is None


def test_a_named_first_tool_is_forced_on_the_first_round_only():
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext
    llm = ScriptedToolLlm(
        [[ToolCall("c", "confirm_match_level", "{}")]],
        ["Done, it's changed."],
    )
    box = _weather_and_change_box()
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "Yes, do it."}], q,
                             threading.Event(), box, ToolContext(), None, None,
                             "confirm_match_level")
    assert llm.choices[0] == {"type": "function", "function": {"name": "confirm_match_level"}}
    assert llm.choices[1] is None


def test_caught_claims_in_the_last_round_say_the_change_was_not_made():
    from app.truth import NOT_MADE_TEXT
    claim = "I've undone the match level change."
    llm = ScriptedToolLlm([claim], [claim], [claim], [claim])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_and_change_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert _texts_of(messages)[-1] == NOT_MADE_TEXT


def test_voice_details_come_from_the_status_tool_for_a_known_voice():
    from app.server import _voice_details
    from app.voiceid import VoiceMatch as VM
    box = ToolBox([Tool("voice_id_status", "Status.", {"type": "object", "properties": {}},
                        lambda args, ctx: f"This turn: {ctx.speaker().best_score:.2f}.")])
    known = VM("scored", 3.0, "yeti", best_person_id=1, best_score=0.77, strong_level=0.50)
    assert asyncio.run(_voice_details(box, known)) == "This turn: 0.77."
    unknown = VM("scored", 3.0, "yeti", best_person_id=1, best_score=0.20, strong_level=0.50)
    assert asyncio.run(_voice_details(box, unknown)) is None
    assert asyncio.run(_voice_details(None, known)) is None


class _NamedPrints:
    def sample_counts(self, pid):
        return {}


class _NamedLevels:
    def household(self):
        return Levels(0.50, 0.35, own=False)

    def for_person(self, pid):
        return Levels(0.50, 0.35, own=True)

    def floor(self, pid):
        return None

    def recent_average(self, pid):
        return None

    def recent_changes(self, scopes, hours=24, limit=10):
        return [], 0

    def last_change(self, scope):
        return None


def test_voice_details_name_the_speaker_by_the_stored_name():
    from app.server import _voice_details
    from app.voiceid import VoiceMatch as VM
    names = {1: "Rick"}
    box = ToolBox(voice_tools(_NamedPrints(), _NamedLevels(), names.get))
    rick = VM("scored", 3.0, "yeti", best_person_id=1, best_name=None, best_score=0.75,
              strong_level=0.50)
    details = asyncio.run(_voice_details(box, rick))
    assert details.startswith("This turn: Rick, 75% match.")
    assert "primary user" not in details
    names.clear()
    assert asyncio.run(_voice_details(box, rick)).startswith("This turn: you, 75% match.")

    class Prev:
        def previous_voice(self, within):
            return rick
    short = VM("too_short", 0.3, "yeti")
    names[1] = "Rick"
    assert asyncio.run(_voice_details(box, short, Prev())).startswith(
        "This turn was too short to score; from your last scored turn: Rick, 75% match.")


def test_level_intent_proposes_when_asked_to_set_a_level_to_a_number():
    from types import SimpleNamespace
    from app.server import level_intent
    from app.tools.levels import Proposal
    idle = SimpleNamespace(pending=None, level_changed_at=None)
    at = lambda: 130.0  # noqa: E731
    assert level_intent("Can you raise my strong level to 52%?", idle, at) == "propose_match_level"
    assert level_intent("Actually, can you set it to 51%?", idle, at,
                        last_reply="I'll suggest raising your strong match level to 0.55.") \
        == "propose_match_level"
    assert level_intent("Actually, can you set it to 51%?", idle, at,
                        last_reply="Sure, the timer is set.") is None
    assert level_intent("Set the volume to 40%.", idle, at) is None
    # a new number while a proposal waits is a new proposal, not a yes
    waiting = SimpleNamespace(pending=Proposal("p1", 1, "strong", 0.55, 0.50, 3, 100.0),
                              level_changed_at=None)
    assert level_intent("Set the strong level to 51% instead.", waiting, at) == "propose_match_level"


def test_a_bare_proposed_sentence_is_a_claim():
    from app.truth import TruthCheck
    t = TruthCheck(["0.51"], ["strong 0.50"])
    assert t.check("Proposed raising your strong match level from 50% to 51%.") == "claim"
    t.ran("propose_match_level")
    assert t.check("Proposed raising your strong match level from 50% to 51%.") is None


def test_level_intent_reads_bring_and_a_bare_confirm():
    from types import SimpleNamespace
    from app.server import level_intent
    idle = SimpleNamespace(pending=None, level_changed_at=None)
    at = lambda: 130.0  # noqa: E731
    assert level_intent("Hey Friday, can you bring it back up to 52%?", idle, at,
                        last_reply="Your strong level is at 50 percent.") == "propose_match_level"
    assert level_intent("Confirm, confirm.", idle, at,
                        last_reply="I can propose raising your strong level to 52%.") == "confirm_match_level"
    assert level_intent("Confirm, confirm.", idle, at, last_reply="Sure, the timer is set.") is None


def test_an_unchecked_voice_refusal_is_a_claim():
    from app.truth import TruthCheck
    t = TruthCheck([], [])
    assert t.check("I couldn't verify your voice clearly this time.") == "claim"
    t.tried("confirm_match_level")
    assert t.check("I couldn't verify your voice clearly this time.") is None


# ---- Privacy by voice, step A: recall, archive and history by identity

NOTHING_PRIVATE = Visibility((), False, True)
HOUSEHOLD_ONLY = Visibility((), True, True)  # a short turn soon after a family member's own


class PrivateRecall(FakeRecall):
    """Returns one private (person-layer) fact for a strong speaker, nothing private otherwise."""

    def recall(self, vis, utterance, exclude_conversation_id):
        from app.memory.store import Fact

        result = super().recall(vis, utterance, exclude_conversation_id)
        if vis.person_ids:
            result.facts = [Fact(id=7, text="Rick's secret.", owner_layer="person", core=False,
                                 similarity=0.9)]
        return result


def _said_pair(question, answer, speaker_id, private):
    from app.server import _Said

    return [_Said(role="user", content=question, speaker_id=speaker_id, private=private),
            _Said(role="assistant", content=answer, speaker_id=speaker_id, private=private)]


def _direct_turn(match, history=(), recall=None, llm=None, on_commit=None, carry=None):
    from app.server import RecallGate

    llm = llm or FakeLlm(["Hi."])

    async def go():
        identify = match if isinstance(match, asyncio.Future) else None
        if identify is None:
            identify = asyncio.get_running_loop().create_future()
            identify.set_result(match)
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), llm, asyncio.Lock(),
            list(history), gate=RecallGate(recall) if recall is not None else None,
            transcript="hello.", identify=identify, on_commit=on_commit,
            identity_carry=carry if carry is not None else IdentityCarry(),
        )

    return asyncio.run(go()), llm


def test_between_turn_gets_no_private_block():
    recall = PrivateRecall()
    pending, llm = _direct_turn(_match(person_id=1, score=0.4), recall=recall)
    assert [c[0] for c in recall.calls] == [NOTHING_PRIVATE]
    assert pending.identity.tier == BETWEEN and pending.private is False
    assert all("Rick's secret." not in m["content"] for m in llm.calls[0])


def test_voiceid_down_turn_gets_no_private_block():
    recall = PrivateRecall()
    pending, llm = _direct_turn(VoiceMatch("unavailable", 3.0, "mic-a"), recall=recall)
    assert [c[0] for c in recall.calls] == [NOTHING_PRIVATE]
    assert pending.identity.speaker_id is None and pending.private is False


def test_voiceid_going_down_after_a_strong_turn_still_answers_without_private_memories():
    recall = PrivateRecall()
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("tell me a story", "and another one")
    unavailable = VoiceMatch("unavailable", 3.0, "mic-a")
    _carry_turns(stt, SequenceVoiceId(RICK, unavailable), recall=recall, llm=llm)
    assert [c[0] for c in recall.calls] == [visible_layers(1), NOTHING_PRIVATE]
    assert len(llm.calls) == 2


def test_strong_turn_with_a_private_fact_is_marked_private():
    pending, llm = _direct_turn(_match(person_id=1, score=0.8), recall=PrivateRecall())
    assert pending.identity.tier == STRONG and pending.private is True
    assert any("Rick's secret." in m["content"] for m in llm.calls[0])


def test_a_tool_that_used_private_memories_marks_the_turn():
    from app.server import RecallGate, VoiceSession

    session = VoiceSession()
    session.private_used = session.no_extract = True  # left over from an earlier turn

    class MarkingLlm(FakeLlm):
        def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
            assert session.private_used is False and session.no_extract is False
            session.private_used = session.no_extract = True  # what Task 7's tool will do
            yield from super().generate(history)

    async def go():
        identify = asyncio.get_running_loop().create_future()
        identify.set_result(_match(person_id=1, score=0.8))
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), MarkingLlm(["Hi."]),
            asyncio.Lock(), [], gate=RecallGate(FakeRecall()), transcript="hello.",
            identify=identify, identity_carry=IdentityCarry(), voice_session=session,
        )

    pending = asyncio.run(go())
    assert pending.private is True and pending.no_extract is True


def test_other_speaker_does_not_see_private_exchanges():
    history = [*_said_pair("my secret?", "It's blue.", 1, True),
               *_said_pair("what time is it?", "Ten.", 1, False)]
    _, llm = _direct_turn(_match(person_id=2, score=0.8, name="Carrie"), history=history)
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == [
        "what time is it?", "Ten.", "hello."]


def test_same_speaker_sees_all_own_exchanges():
    history = [*_said_pair("my secret?", "It's blue.", 1, True),
               *_said_pair("what time is it?", "Ten.", 1, False)]
    _, llm = _direct_turn(_match(person_id=1, score=0.8), history=history)  # strong Rick
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == [
        "my secret?", "It's blue.", "what time is it?", "Ten.", "hello."]


def test_in_between_turn_does_not_see_its_own_private_exchanges():
    history = [*_said_pair("my secret?", "It's blue.", 1, True),
               *_said_pair("what time is it?", "Ten.", 1, False)]
    pending, llm = _direct_turn(_match(person_id=1, score=0.4), history=history)  # in-between Rick
    assert pending.identity.tier == BETWEEN
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == [
        "what time is it?", "Ten.", "hello."]
    assert pending.private is False


def test_turn_that_saw_a_private_exchange_is_marked_private():
    history = [*_said_pair("my secret?", "It's blue.", 1, True)]
    pending, _ = _direct_turn(_match(person_id=1, score=0.8), history=history)
    assert pending.private is True
    pending, _ = _direct_turn(_match(person_id=1, score=0.8),
                              history=_said_pair("time?", "Ten.", 1, False))
    assert pending.private is False


def test_private_mark_carries_forward_to_the_next_speaker():
    class FirstPrivate(PrivateRecall):
        """Private only on the first recall."""

        def recall(self, vis, utterance, exclude_conversation_id):
            result = super().recall(vis, utterance, exclude_conversation_id)
            if len(self.calls) > 1:
                result.facts = []
            return result

    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "say that again", "what did he say")
    _carry_turns(stt, SequenceVoiceId(RICK, RICK, CARRIE), recall=FirstPrivate(), llm=llm)
    # The second Rick turn recalled nothing private but saw the first exchange,
    # so it is private too: Carrie sees neither.
    assert [m["content"] for m in llm.calls[2] if m["role"] != "system"] == ["what did he say"]


def test_private_exchange_is_hidden_from_the_next_speaker():
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "what did he ask")
    _carry_turns(stt, SequenceVoiceId(RICK, CARRIE), recall=PrivateRecall(), llm=llm)
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"] == ["what did he ask"]


def test_turn_is_archived_with_its_identity():
    archive = FakeArchive()
    voiceid = FakeVoiceId(_match(person_id=1, score=0.4))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
    assert _wait_until(lambda: archive.identities)
    identity = archive.identities[0]
    assert (identity.speaker_id, identity.tier, identity.source) == (1, BETWEEN, "scored")


def test_typed_turn_soon_after_a_strong_voice_is_that_speaker():
    archive = FakeArchive()
    voiceid = FakeVoiceId(_match(person_id=2, score=0.8, name="Carrie"))
    with TestClient(_voice_app(voiceid, archive)).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
        _type(ws, "hello")
        _drain_utterance(ws)
    assert _wait_until(lambda: len(archive.identities) == 2)
    assert [(i.speaker_id, i.tier, i.source) for i in archive.identities] == [
        (2, STRONG, "scored"), (2, STRONG, "typed")]


def test_identity_line_in_system_block():
    llm = ScriptedToolLlm(["Hi."])
    _direct_turn(_match(person_id=1, score=0.4, name="Rick"), llm=llm)
    lines = llm.calls[0][0]["content"].split("\n")
    assert lines[1].startswith("Voice ID this turn: ")
    assert lines[2] == ("Speaker this turn: probably Rick (not confirmed): no private memories "
                        "this turn, and memories can't be changed.")


def test_draft_waits_for_voice_id_before_recall():
    from app.server import RecallGate

    seen = []
    tasks = []

    class CheckingRecall(FakeRecall):
        def recall(self, vis, utterance, exclude_conversation_id):
            seen.append((tasks[0].done(), vis))
            return super().recall(vis, utterance, exclude_conversation_id)

    async def commit(_transcript):
        pass

    async def go():
        tasks.append(_late_identify(_match(person_id=1, score=0.8), 0.2))
        return await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Hi."]),
            asyncio.Lock(), [], gate=RecallGate(CheckingRecall()), transcript="hello.",
            identify=tasks[0], on_commit=commit, identity_carry=IdentityCarry(),
        )

    pending = asyncio.run(go())
    assert seen == [(True, visible_layers(1))]
    assert pending.identity.tier == STRONG


def test_no_voice_id_turns_are_the_admins_at_strong():
    archive = FakeArchive()
    recall = FakeRecall()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), archive, recall=recall))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert _wait_until(lambda: archive.identities)
    assert [(i.speaker_id, i.tier) for i in archive.identities] == [(1, STRONG)]
    assert recall.calls[0][0] == visible_layers(1)


def test_history_for_drops_only_other_speakers_private_exchanges():
    from app.server import history_for

    history = [*_said_pair("a", "b", 1, True), *_said_pair("c", "d", 2, True),
               *_said_pair("e", "f", 1, False), {"role": "user", "content": "plain"}]
    assert [m["content"] for m in history_for(history, 2)] == ["c", "d", "e", "f", "plain"]
    assert [m["content"] for m in history_for(history, None)] == ["e", "f", "plain"]


def test_memory_block_private_flag():
    from dataclasses import replace as _replace

    from app.memory.recall import RecallResult
    from app.memory.store import Exchange, Fact
    from app.server import RecallGate

    def fact(layer):
        return Fact(id=1, text=f"a {layer} fact", owner_layer=layer, core=True, similarity=None)

    class Fixed:
        def __init__(self, result):
            self.result = result

        def recall(self, vis, utterance, exclude_conversation_id):
            return self.result

    snippet = Exchange(conversation_id=1, at=_datetime(2026, 12, 1, tzinfo=_timezone.utc),
                       user_text="q", assistant_text="a", similarity=0.9)
    cases = [
        (RecallResult([fact("friday"), fact("household")], [], []), False),
        (RecallResult([fact("person")], [], []), True),
        (RecallResult([], [fact("person")], []), True),
        (RecallResult([fact("friday")], [], [snippet]), True),
    ]
    for result, private in cases:
        block = asyncio.run(RecallGate(Fixed(result)).memory_block(visible_layers(1), "hi", None))
        assert block.text is not None and block.private is private and not block.no_extract
    marked = RecallResult([], [], [snippet, _replace(snippet, no_extract=True)])
    assert asyncio.run(RecallGate(Fixed(marked)).memory_block(visible_layers(1), "hi", None)).no_extract


def test_archive_tier_names_match_identity():
    from app import identity
    from app.memory import archive

    assert (archive.STRONG, archive.GUEST) == (identity.STRONG, identity.GUEST)


def test_history_for_none_hides_every_private_exchange_even_unmarked_speaker():
    from app.server import history_for

    history = [*_said_pair("a", "b", None, True), *_said_pair("c", "d", None, False)]
    assert [m["content"] for m in history_for(history, None)] == ["c", "d"]


def test_between_correction_is_refused_with_the_fixed_line():
    from app.server import UNCONFIRMED_CORRECTION_NOTE

    corrector = FakeCorrector()
    llm = FakeLlm(["Ok."])
    stt = ScriptedStt("my secret is blue", "Remember that.")
    _carry_turns(stt, SequenceVoiceId(CARRIE, SHORT), corrector=corrector, llm=llm)
    assert corrector.calls == []
    assert any(UNCONFIRMED_CORRECTION_NOTE in str(m.get("content"))
               for m in llm.calls[-1])
    assert "I'm not sure it's you, so I can't change memories right now." \
        in UNCONFIRMED_CORRECTION_NOTE


def test_strong_correction_passes_identity_to_the_corrector():
    corrector = FakeCorrector()
    _carry_turns(ScriptedStt("Remember that I like tea."), SequenceVoiceId(CARRIE),
                 corrector=corrector)
    assert corrector.kwargs["writable"] == frozenset({"person", "household"})
    assert corrector.kwargs["vis"] == visible_layers(2, "strong", True)


class _GuestStore:
    def __init__(self):
        self.created = []

    def person_info(self, person_id):
        return None

    def create_guest(self, conversation_id, turn_times):
        self.created.append((conversation_id, list(turn_times)))
        return 77


class _GuestPrints:
    def __init__(self):
        self.calls = []

    def replace_anchors(self, person_id, mic, embeddings, speech_seconds, model):
        self.calls.append((person_id, mic, len(embeddings), sum(speech_seconds), model))


def test_two_unknown_voice_turns_make_a_guest():
    archive = ConversationArchive()
    unknown = VoiceMatch(
        "scored", 3.0, "mic-a", best_person_id=1, best_score=0.05, scores={1: 0.05},
        embedding=[1.0, 0.0], strong_level=0.5, between_level=0.35,
    )
    voiceid = FakeVoiceId(unknown)
    voiceid.model = "m1"
    store, prints = _GuestStore(), _GuestPrints()
    app = create_app(FakeStt(), FakeTts(), FakeLlm(["Hi there."]), archive,
                     voiceid=voiceid, voiceprints=prints, store=store)
    with TestClient(app).websocket_connect("/ws/session?client=tray") as ws:
        _turn_and_voice_id(ws)
        _turn_and_voice_id(ws)
        assert _wait_until(lambda: len(prints.calls) == 1)
    assert prints.calls == [(77, "mic-a", 2, 6.0, "m1")]
    assert len(store.created) == 1 and store.created[0][0] == 42
    assert len(store.created[0][1]) == 2


# ---- Final-review fixes: carried follow-ups, no_extract and household marks


def _rick_carry():
    from app.identity import TurnIdentity

    carry = IdentityCarry()
    carry.note(TurnIdentity(1, STRONG, "Rick", True, "scored"))
    return carry


def test_short_yes_after_ricks_private_exchange_sees_that_exchange():
    recall = PrivateRecall()
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "yes")
    _carry_turns(stt, SequenceVoiceId(RICK, SHORT), recall=recall, llm=llm)
    assert [c[0] for c in recall.calls] == [visible_layers(1), HOUSEHOLD_ONLY]
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"] == [
        "what is my secret", "Hi there.", "yes"]


def test_carried_short_turn_sees_own_private_but_gets_no_private_recall():
    history = _said_pair("my secret?", "It's blue.", 1, True)
    recall = PrivateRecall()
    pending, llm = _direct_turn(SHORT, history=history, recall=recall, carry=_rick_carry())
    assert (pending.identity.tier, pending.identity.source) == (BETWEEN, "short")
    assert [c[0] for c in recall.calls] == [HOUSEHOLD_ONLY]
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == [
        "my secret?", "It's blue.", "hello."]
    assert pending.private is True  # it saw a private exchange


def test_scored_in_between_turn_after_rick_does_not_see_his_private_exchange():
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "and again")
    _carry_turns(stt, SequenceVoiceId(RICK, _match(person_id=1, score=0.4)),
                 recall=PrivateRecall(), llm=llm)
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"] == ["and again"]


def test_unavailable_carried_turn_sees_own_private_exchanges():
    history = _said_pair("my secret?", "It's blue.", 1, True)
    pending, llm = _direct_turn(VoiceMatch("unavailable", 3.0, "mic-a"), history=history,
                                carry=_rick_carry())
    assert (pending.identity.speaker_id, pending.identity.source) == (1, "unavailable")
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == [
        "my secret?", "It's blue.", "hello."]


def test_typed_in_between_turn_does_not_see_private_exchanges():
    from app.identity import TurnIdentity
    from app.server import history_for, history_speaker

    typed = TurnIdentity(1, BETWEEN, "Rick", True, "typed")
    history = _said_pair("my secret?", "It's blue.", 1, True)
    assert history_speaker(typed) is None
    assert history_for(history, history_speaker(typed)) == []


def test_next_exchange_after_a_person_recall_is_no_extract():
    from app.server import _Said

    history = [_Said(role="user", content="what do you know about Allie?", speaker_id=1,
                     private=True, no_extract=True),
               _Said(role="assistant", content="She likes tea.", speaker_id=1,
                     private=True, no_extract=True)]
    pending, _ = _direct_turn(_match(person_id=1, score=0.8), history=history)
    assert pending.no_extract is True
    pending, _ = _direct_turn(_match(person_id=1, score=0.8),
                              history=_said_pair("time?", "Ten.", 1, True))
    assert pending.no_extract is False


def test_finalize_marks_history_with_no_extract_and_household():
    from app.identity import TurnIdentity
    from app.server import PendingTurn, _Session

    history = []
    session = _Session(RecordingWebSocket(), FakeStt(), FakeTts(), FakeLlm([]), asyncio.Lock(),
                       history, None, None, None, None)
    session._pending = PendingTurn(
        transcript="q", sentences=["a"], written="a", leave_no_trace=False, interrupted=False,
        at=_datetime(2026, 12, 23, tzinfo=_timezone.utc),
        identity=TurnIdentity(1, STRONG, "Rick", True, "scored"),
        private=True, household=True, no_extract=True)
    session.finalize()
    assert [(m.no_extract, m.household) for m in history] == [(True, True)] * 2


class HouseholdRecall(FakeRecall):
    """A household fact for anyone whose visibility includes the household."""

    def recall(self, vis, utterance, exclude_conversation_id):
        from app.memory.store import Fact

        result = super().recall(vis, utterance, exclude_conversation_id)
        if vis.household:
            result.facts = [Fact(id=8, text="The wifi password is cheese.",
                                 owner_layer="household", core=False, similarity=0.9)]
        return result


def _household_pair(speaker_id):
    from app.server import _Said

    return [_Said(role="user", content="wifi password?", speaker_id=speaker_id, household=True),
            _Said(role="assistant", content="It's cheese.", speaker_id=speaker_id,
                  household=True)]


def test_a_turn_that_recalled_a_household_fact_is_marked_household():
    pending, _ = _direct_turn(_match(person_id=1, score=0.8), recall=HouseholdRecall())
    assert pending.household is True and pending.private is False
    pending, _ = _direct_turn(_match(person_id=1, score=0.8), history=_household_pair(2))
    assert pending.household is True  # it saw one: the mark carries forward


def test_household_exchanges_are_hidden_from_guest_between_and_unknown_turns():
    from app.identity import GUEST, UNKNOWN, TurnIdentity
    from app.server import history_for, history_speaker

    history = [*_household_pair(1), *_said_pair("time?", "Ten.", 1, False)]

    def seen(identity):
        return [m["content"] for m in history_for(
            history, history_speaker(identity),
            household=identity.tier == STRONG and identity.family)]

    everything = ["wifi password?", "It's cheese.", "time?", "Ten."]
    assert seen(TurnIdentity(2, STRONG, "Carrie", True, "scored")) == everything
    assert seen(TurnIdentity(1, BETWEEN, "Rick", True, "short", sure_carry=True)) \
        == everything  # his own
    for identity in (TurnIdentity(5, GUEST, None, False, "scored"),
                     TurnIdentity(2, STRONG, "Sam", False, "scored"),
                     TurnIdentity(1, BETWEEN, "Rick", True, "scored"),
                     TurnIdentity(2, BETWEEN, "Carrie", True, "short"),
                     TurnIdentity(None, UNKNOWN, None, False, "unknown_voice")):
        assert seen(identity) == ["time?", "Ten."], identity


def test_household_exchange_is_hidden_from_a_scored_in_between_turn_end_to_end():
    history = _household_pair(1)
    pending, llm = _direct_turn(_match(person_id=1, score=0.4), history=history)
    assert [m["content"] for m in llm.calls[0] if m["role"] != "system"] == ["hello."]
    assert pending.household is False


# ---- Short confirmations while something waits for a yes


def _confirm_app(monkeypatch, stt, llm, waiting):
    import app.server as server
    from app.tools.levels import Proposal

    class Waiting(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if waiting:
                self.pending = Proposal("p1", 1, "strong", 0.55, 0.50, 0, time.monotonic())

    monkeypatch.setattr(server, "VoiceSession", Waiting)
    confirm = Tool("confirm_match_level", "Confirms.", {"type": "object", "properties": {}},
                   lambda args, ctx: "confirmed")
    return create_app(stt, FakeTts(), llm, partial_stt=FixedPartialStt(),
                      tools=ToolBox([confirm]))


def _short_turn(ws):
    _stream_start(ws, 1)
    ws.send_bytes(_pcm(1000, 0.32))
    ws.send_bytes(_pcm(0, SILENCE_TO_END))
    return _next_message(ws)


def test_short_confirm_while_a_proposal_waits_is_kept_and_forces_the_confirm(monkeypatch):
    llm = ScriptedToolLlm(["Done."])
    client = TestClient(_confirm_app(monkeypatch, RecordingStt("Confirm."), llm, waiting=True))
    with client.websocket_connect("/ws/session") as ws:
        assert _short_turn(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, _ = _drain_reply(ws)
    assert transcript["text"] == "Confirm."
    assert llm.choices[0] == {"type": "function", "function": {"name": "confirm_match_level"}}


def test_short_confirm_with_nothing_waiting_is_dropped(monkeypatch):
    llm = ScriptedToolLlm(["Done."])
    client = TestClient(_confirm_app(monkeypatch, RecordingStt("Confirm."), llm, waiting=False))
    with client.websocket_connect("/ws/session") as ws:
        assert _short_turn(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws)["type"] == "response_complete"
    assert llm.calls == []


def test_short_cough_while_a_proposal_waits_is_dropped(monkeypatch):
    llm = ScriptedToolLlm(["Done."])
    client = TestClient(_confirm_app(monkeypatch, RecordingStt("Thank you."), llm, waiting=True))
    with client.websocket_connect("/ws/session") as ws:
        assert _short_turn(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws)["type"] == "response_complete"
    assert llm.calls == []


def test_awaits_yes_and_confirms():
    from types import SimpleNamespace
    from app.server import awaits_yes, confirms

    at = lambda: 150.0  # noqa: E731
    assert awaits_yes(SimpleNamespace(pending=None, pending_removal=(4, 1, 100.0),
                                      level_changed_at=None), at)
    assert awaits_yes(SimpleNamespace(pending=None, pending_removal=None,
                                      level_changed_at=0.0), at)
    assert not awaits_yes(SimpleNamespace(pending=None, pending_removal=None,
                                          level_changed_at=None), at)
    assert not awaits_yes(None, at)
    assert awaits_yes(SimpleNamespace(pending=None, pending_removal=None,
                                      level_changed_at=0.0), at) == "undo"
    assert confirms("Confirm.") and confirms("Yes.") and confirms("Undo that.")
    assert not confirms("Thank you.") and not confirms("No, don't.")


def test_short_carried_from_a_doubtful_voice_sees_no_private_exchange():
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "tell me more", "and?")
    _carry_turns(stt, SequenceVoiceId(RICK, _match(person_id=1, score=0.4), SHORT),
                 recall=PrivateRecall(), llm=llm)
    assert [m["content"] for m in llm.calls[2] if m["role"] != "system"] == [
        "tell me more", "Hi there.", "and?"]


def test_short_carried_from_a_strong_voice_still_sees_the_private_exchange():
    llm = FakeLlm(["Hi there."])
    stt = ScriptedStt("what is my secret", "and?")
    _carry_turns(stt, SequenceVoiceId(RICK, SHORT), recall=PrivateRecall(), llm=llm)
    assert [m["content"] for m in llm.calls[1] if m["role"] != "system"] == [
        "what is my secret", "Hi there.", "and?"]


def test_only_undo_words_count_in_the_undo_only_window():
    from app.server import confirms

    assert confirms("Undo that.", "undo") and confirms("Put it back.", "undo")
    assert not confirms("Yes.", "undo") and not confirms("Okay.", "undo")
    assert not confirms("Confirm.", "undo") and not confirms("Undo.", None)


def test_short_okay_in_the_undo_only_window_is_dropped(monkeypatch):
    import app.server as server

    class Undoable(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.level_changed_at = time.monotonic()

    monkeypatch.setattr(server, "VoiceSession", Undoable)
    for text, dropped in (("Okay.", True), ("Undo that.", False)):
        llm = ScriptedToolLlm(["Done."])
        client = TestClient(create_app(RecordingStt(text), FakeTts(), llm,
                                       partial_stt=FixedPartialStt()))
        with client.websocket_connect("/ws/session") as ws:
            assert _short_turn(ws) == {"type": "turn_end", "turn_id": 1, "dropped": dropped}
            if not dropped:
                _drain_reply(ws)


def test_voice_details_use_the_previous_voice_for_a_too_short_turn():
    from app.server import VoiceSession, _voice_details
    from app.voiceid import VoiceMatch as VM
    box = ToolBox([Tool("voice_id_status", "Status.", {"type": "object", "properties": {}},
                        lambda args, ctx: "status")])
    short = VM("too_short", 0.3, "yeti")
    session = VoiceSession()
    assert asyncio.run(_voice_details(box, short, session)) is None
    session.note_voice(VM("scored", 3.0, "yeti", best_person_id=1, best_score=0.77, strong_level=0.50))
    assert asyncio.run(_voice_details(box, short, session)) == "status"


# --- Live fixes round 2: skills, thinking, filler, name backstops -------------

from app.truth import CLAIM_NOTE, NOT_MADE_TEXT  # noqa: E402


def _name_box(events=None):
    def set_name(args, ctx):
        if events is not None:
            events.append(args)
        return f"Your name is now {args['name']}."

    return ToolBox([
        Tool("set_my_name", "Set the speaker's own name.",
             {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
             set_name, changes_state=True),
        Tool("weather", "Weather.", {"type": "object", "properties": {}},
             lambda args, ctx: "Zion: 55F, overcast"),
    ])


def test_a_skill_turn_carries_the_how_to_and_thinks():
    llm = ScriptedToolLlm(["Your strong level is fifty percent, as the details say."])
    client = TestClient(create_app(ScriptedStt("Raise my strong level, please."), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: changing a voice match level." in system
    assert llm.thinks[0] is True


def test_a_problem_gets_its_way_of_talking_without_a_wait():
    llm = ScriptedToolLlm(["It may be the battery. Does it click?", "Then charge the battery."])
    stt = ScriptedStt("My car won't start.", "It just clicks.")
    client = TestClient(create_app(stt, FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    for call in llm.calls[:2]:
        assert "Skill: helping with a problem" in " ".join(m["content"] for m in call if m["role"] == "system")
    assert llm.thinks == [False, False]


def test_an_ordinary_turn_neither_loads_a_skill_nor_thinks():
    llm = ScriptedToolLlm(["Hello there, nice to hear you."])
    client = TestClient(create_app(ScriptedStt("Hello, how are you?"), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert "Skill:" not in " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert llm.thinks == [False]


def test_the_retry_after_a_truth_check_catch_thinks():
    llm = ScriptedToolLlm(
        [GUESS],
        [[ToolCall("w", "weather", "{}")]],
        ["It's 55 degrees and overcast out there."],
    )
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert llm.thinks == [False, True, True]


def test_a_round_forced_to_a_named_tool_does_not_think():
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext
    llm = ScriptedToolLlm([[ToolCall("c", "set_my_name", '{"name": "Rick"}')]],
                          ["Done, your name is set to Rick."])
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "Call me Rick."}], q,
                             threading.Event(), _name_box(), ToolContext(), None, None,
                             "set_my_name", True)
    # The forced call returned ok: the wording round does not think either.
    assert llm.thinks == [False, False]


class _SlowThinker(ScriptedToolLlm):
    """A thinking request waits `delay` before its first delta."""

    def __init__(self, *rounds, delay=0.3):
        super().__init__(*rounds)
        self.delay = delay

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        script = list(super().generate(history, should_stop, tools, tool_choice, think))
        if think:
            time.sleep(self.delay)
        yield from script


def _drain(q):
    items = []
    while True:
        item = q.get(timeout=5)
        items.append(item)
        if item[0] in ("done", "error"):
            return items


def _run_worker(llm, *, think=True, ctx=None, gate=None, cancel=None, tools=None,
                speech_ended=True):
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "hi"}], q,
                             cancel or threading.Event(), tools, ctx or ToolContext(), gate, None,
                             None, think, time.monotonic() if speech_ended else None)
    return _drain(q)


@pytest.fixture
def quick_filler(monkeypatch):
    import app.server as server
    monkeypatch.setattr(server, "FILLER_AFTER_SPEECH_SECONDS", 0.05)


@pytest.fixture
def spoken_turns(monkeypatch):
    """Turns through the socket carry the moment the user's speech ended."""
    import app.server as server
    real = server._handle_utterance

    async def with_speech_end(*args, **kwargs):
        kwargs["speech_ended_at"] = time.monotonic()
        return await real(*args, **kwargs)

    monkeypatch.setattr(server, "_handle_utterance", with_speech_end)


def test_a_slow_thinking_reply_gets_one_filler_first(quick_filler):
    from app.server import FILLERS
    items = _run_worker(_SlowThinker(["Here is the answer for you."]))
    kinds = [k for k, _, _ in items]
    assert kinds.count("filler") == 1
    assert kinds.index("filler") < kinds.index("sentence")
    assert all(k != "audio" for k in kinds[:kinds.index("sentence")])
    filler = next(p for k, p, _ in items if k == "filler")
    assert filler in FILLERS
    spoken, written = items[-1][1]
    assert spoken == ["Here is the answer for you."]
    assert filler not in written


def test_a_fast_thinking_reply_gets_no_filler(quick_filler):
    items = _run_worker(_SlowThinker(["Here is the answer for you."], delay=0))
    assert "filler" not in [k for k, _, _ in items]


def test_a_slow_reply_gets_a_filler_whether_or_not_it_thinks(quick_filler):
    items = _run_worker(_SlowThinker(["Here is the answer for you."], delay=0.3))
    assert [k for k, _, _ in items].count("filler") == 1


def test_a_turn_with_no_speech_end_gets_no_filler(quick_filler):
    items = _run_worker(_SlowThinker(["Here is the answer for you."]), speech_ended=False)
    assert "filler" not in [k for k, _, _ in items]


def test_a_first_sentence_before_the_deadline_gets_no_filler(monkeypatch):
    import app.server as server
    monkeypatch.setattr(server, "FILLER_AFTER_SPEECH_SECONDS", 0.5)
    items = _run_worker(_SlowThinker(["Here is the answer for you."], delay=0.1), think=False)
    assert "filler" not in [k for k, _, _ in items]


def test_a_turn_that_commits_late_says_its_filler_at_the_commit(quick_filler):
    from app.server import _CommitGate
    from app.tools import ToolContext
    gate = _CommitGate()
    threading.Timer(0.3, gate.committed.set).start()
    items = _run_worker(_SlowThinker(["Here is the answer for you."], delay=0.5),
                        ctx=ToolContext(draft=True), gate=gate)
    kinds = [k for k, _, _ in items]
    assert kinds.count("filler") == 1 and kinds.index("filler") < kinds.index("sentence")


def test_a_late_commit_with_a_sentence_ready_gets_no_filler(quick_filler):
    from app.server import _CommitGate
    from app.tools import ToolContext
    gate = _CommitGate()
    threading.Timer(0.3, gate.committed.set).start()
    items = _run_worker(_SlowThinker(["Here is the answer for you."], delay=0),
                        ctx=ToolContext(draft=True), gate=gate)
    assert "filler" not in [k for k, _, _ in items]


def test_a_draft_that_never_commits_gets_no_filler(quick_filler):
    from app.server import _CommitGate
    from app.tools import ToolContext
    items = _run_worker(_SlowThinker(["Here is the answer for you."]),
                        ctx=ToolContext(draft=True), gate=_CommitGate())
    assert "filler" not in [k for k, _, _ in items]


def test_no_filler_after_a_cancel(quick_filler):
    cancel = threading.Event()
    cancel.set()
    items = _run_worker(_SlowThinker(["Here is the answer for you."]), cancel=cancel)
    assert "filler" not in [k for k, _, _ in items]


def test_the_filler_comes_at_most_once_per_turn(quick_filler):
    llm = _SlowThinker([[ToolCall("w", "weather", "{}")]], ["It's 55F and overcast out there."])
    items = _run_worker(llm, tools=_name_box())
    assert [k for k, _, _ in items].count("filler") == 1
    assert llm.thinks == [True, True]


def test_the_filler_rotates():
    from app.server import FILLERS, next_filler
    picks = {FILLERS[next_filler()] for _ in range(len(FILLERS))}
    assert picks == set(FILLERS)


def test_the_filler_is_heard_but_never_kept_in_history_or_archive(quick_filler, spoken_turns):
    from app.server import FILLERS
    archive = FlagArchive()
    llm = _SlowThinker(THREE)
    client = TestClient(create_app(ScriptedStt("Raise my strong level, please.", "utterance 2"),
                                   FakeTts(), llm, archive, tools=_weather_box()))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        messages = _one_turn(ws)
        texts = _texts_of(messages)
        assert texts[0] in FILLERS
        assert texts[1:] == ["One two three four.", "Five six seven eight.",
                             "Nine ten eleven twelve."]
        # The client counts the filler as played: 2 = the filler and one sentence.
        ws.send_text(json.dumps({"type": "played", "sentences": 2, "complete": False}))
        assert _wait_until(lambda: _records(archive))
        _one_turn(ws)
    assert _records(archive)[0] == ("record", "Raise my strong level, please.",
                                    "One two three four.", False, True)
    said = [m["content"] for m in llm.calls[1] if m["role"] == "assistant"]
    assert said == ["One two three four. (cut off)"]


def test_name_intent_reads_plain_name_requests():
    from app.server import name_intent
    for words in ("Friday, call me Rick.", "My name is Rick.", "My name's Rick.",
                  "Set my name to Rick.", "Change my name to Rick please.", "call me Rick"):
        assert name_intent(words) == "set_my_name", words
    for words in ("Call me back later.", "Can you call me when it's done?", "What's my name?",
                  "Don't call me Rick.", "My name is not Rick.", "Call me I guess.",
                  "Set the name of the function to parse.", "my name is rick"):
        assert name_intent(words) is None, words


def test_forced_tool_prefers_a_level_step_then_a_name():
    from types import SimpleNamespace
    from app.server import forced_tool
    idle = SimpleNamespace(pending=None, pending_removal=None, level_changed_at=None)
    assert forced_tool("Call me Rick.", idle) == "set_my_name"
    for words in ("What time is it?", "Hey Friday, what time is it?", "What's the time?", "Tell me the time.", "Friday, what time is it right now?"):
        assert forced_tool(words, idle) == "current_time", words
    for words in ("What time is it in Tokyo?", "What time is the game?", "What time does it open?", "It's time to go."):
        assert forced_tool(words, idle) is None, words
    assert forced_tool("Raise my strong level to 52%.", idle) == "propose_match_level"
    assert forced_tool("What's the weather?", idle) is None


def test_a_name_request_forces_set_my_name():
    events = []
    llm = ScriptedToolLlm([[ToolCall("n", "set_my_name", '{"name": "Rick"}')]],
                          ["Got it, your name is set to Rick."])
    client = TestClient(create_app(ScriptedStt("Friday, call me Rick."), FakeTts(), llm,
                                   tools=_name_box(events)))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert llm.choices[0] == {"type": "function", "function": {"name": "set_my_name"}}
    assert events == [{"name": "Rick"}]
    assert _texts_of(messages) == ["Got it, your name is set to Rick."]
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: changing the speaker's name." in system


def test_a_name_claim_without_set_my_name_is_caught_and_the_retry_thinks():
    claim = "Done. Your name is set to Rick."
    llm = ScriptedToolLlm([claim], [claim], [claim], [claim])
    client = TestClient(create_app(ScriptedStt("Yes. Yes."), FakeTts(), llm, tools=_name_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        messages = _one_turn(ws)
    assert claim not in _texts_of(messages)
    assert _texts_of(messages)[-1] == NOT_MADE_TEXT
    assert llm.calls[1][0] == {"role": "system", "content": CLAIM_NOTE}
    assert llm.thinks[1:] == [True] * (len(llm.thinks) - 1)


def test_a_name_claim_after_an_ok_set_my_name_is_spoken():
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext
    from app.truth import TruthCheck
    llm = ScriptedToolLlm([[ToolCall("n", "set_my_name", '{"name": "Rick"}')]],
                          ["Done. Your name is set to Rick."])
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "Yes."}], q,
                             threading.Event(), _name_box(), ToolContext(), None,
                             TruthCheck(["Yes."]))
    spoken, _ = _drain(q)[-1][1]
    assert spoken == ["Done. Your name is set to Rick."]


def test_name_intent_skips_days_months_abbreviations_and_reported_speech():
    from app.server import name_intent
    for words in ("Call me Monday.", "Call me in May.", "call me ASAP", "Call me ASAP, okay?",
                  "He said call me Rick.", "She said, call me Allie.", "My boss told me \"call me Dave\"."):
        assert name_intent(words) is None, words
    assert name_intent("Call me Al.") == "set_my_name"
    assert name_intent("He's here. Call me Rick.") == "set_my_name"


FILLERS_ALL = ("One moment.", "Give me a second.", "Let me work on that.")


def test_no_filler_follows_a_real_sentence(quick_filler, spoken_turns):
    # The catch's retry thinks slowly, but a sentence already went out.
    llm = _SlowThinker(["Sure, I can do that now. ", GUESS],
                       [[ToolCall("w", "weather", "{}")]],
                       ["It's 55 degrees and overcast out there."], delay=0)
    client = TestClient(create_app(ScriptedStt("hello world"), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        texts = _texts_of(_one_turn(ws))
    assert texts[0] == "Sure, I can do that now."
    assert not set(texts) & set(FILLERS_ALL)


# --- Live fixes round 3: fewer fillers, quick short answers -------------------


def test_a_level_question_turn_loads_the_levels_skill_and_thinks():
    llm = ScriptedToolLlm(["Your strong level is the one shown in your voice details."])
    client = TestClient(create_app(ScriptedStt("What's my strong level?"), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: changing a voice match level." in system
    assert "never propose a change unless they asked for one" in system
    assert llm.thinks == [True]


def test_thanks_after_her_level_answer_loads_no_skill():
    llm = ScriptedToolLlm(["Your strong level is the one shown in your voice details."],
                          ["You're welcome."])
    stt = TextStt("What's my strong level?", "Okay, thanks.")
    client = TestClient(create_app(stt, FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    assert "Skill:" not in " ".join(m["content"] for m in llm.calls[1] if m["role"] == "system")
    assert llm.thinks == [True, False]


def test_confirm_while_a_proposal_waits_loads_the_levels_skill(monkeypatch):
    llm = ScriptedToolLlm([[ToolCall("c", "confirm_match_level", "{}")]], ["Done."])
    client = TestClient(_confirm_app(monkeypatch, ScriptedStt("Confirm."), llm, waiting=True))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: changing a voice match level." in system


def test_filler_waits_three_and_a_half_seconds_after_speech_ended():
    from app.server import FILLER_AFTER_SPEECH_SECONDS
    assert FILLER_AFTER_SPEECH_SECONDS == 3.5


def test_a_forced_tool_that_fails_leaves_thinking_on():
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext, ToolFailed

    def fail(args, ctx):
        raise ToolFailed("no")

    box = ToolBox([Tool("set_my_name", "Set the name.",
                        {"type": "object", "properties": {"name": {"type": "string"}},
                         "required": ["name"]}, fail, changes_state=True)])
    llm = ScriptedToolLlm([[ToolCall("c", "set_my_name", '{"name": "Rick"}')]],
                          ["Sorry, that didn't work this time."])
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "Call me Rick."}], q,
                             threading.Event(), box, ToolContext(), None, None,
                             "set_my_name", True)
    assert llm.thinks == [False, True]


def test_a_catch_after_an_ok_forced_tool_still_thinks_on_the_retry():
    from app.server import _generate_and_synthesize
    from app.tools import ToolContext
    from app.truth import TruthCheck
    llm = ScriptedToolLlm([[ToolCall("n", "set_my_name", '{"name": "Rick"}')]],
                          [GUESS],
                          [[ToolCall("w", "weather", "{}")]],
                          ["It's 55 degrees and overcast out there."])
    q: queue.Queue = queue.Queue()
    _generate_and_synthesize(llm, FakeTts(), [{"role": "user", "content": "Call me Rick."}], q,
                             threading.Event(), _name_box(), ToolContext(), None,
                             TruthCheck(["Call me Rick."]), "set_my_name", True)
    assert llm.thinks == [False, False, True, True]


def _short_follow_up(ws, chunks=FALLBACK_CHUNKS - 1):
    """A 0.32 s follow-up, then silence never long enough for the 1.5 s fallback."""
    _stream_start(ws, 1, follow_up=True)
    ws.send_bytes(_pcm(1000, 4 * CHUNK_SECONDS))
    _send_chunks(ws, 0, chunks)


def test_a_short_follow_up_yes_ends_after_the_quick_pause(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    stt = NoSpeechStt("Yes.", 0.02)
    client = _quick_app(stt, FakeLlm(["Great, let's go."]), partial_stt=FixedPartialStt("Yes."))
    with client.websocket_connect("/ws/session") as ws:
        _short_follow_up(ws)
        assert _wait_until(lambda: any("ended (quick)" in m for m in _messages(caplog)),
                           timeout=1.0)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        transcript, texts = _drain_reply(ws)
    assert transcript == {"type": "transcript", "text": "Yes."}
    assert texts == ["Great, let's go."]
    assert 0.15 in stt.limits  # the quick check heard it as speech
    assert any(m.startswith("turn 1 drafted after 0.") for m in _messages(caplog))


def test_a_short_unpunctuated_confirm_with_a_proposal_waiting_ends_quickly(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    llm = ScriptedToolLlm([[ToolCall("c", "confirm_match_level", "{}")]], ["Done, it's set."])
    client = TestClient(_confirm_app(monkeypatch, NoSpeechStt("Confirm", 0.02), llm,
                                     waiting=True))
    with client.websocket_connect("/ws/session") as ws:
        _short_follow_up(ws)
        assert _wait_until(lambda: any("ended (quick)" in m for m in _messages(caplog)),
                           timeout=1.0)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": False}
        _drain_reply(ws)
    assert llm.choices[0] == {"type": "function", "function": {"name": "confirm_match_level"}}


@pytest.mark.parametrize("text,prob", [("Thank you.", 0.02), ("Yes.", 0.6)])
def test_a_cough_or_noise_follow_up_takes_no_quick_path_and_drops(caplog, text, prob):
    caplog.set_level(logging.INFO, logger="app.server")
    llm = FakeLlm(["Unused."])
    client = _quick_app(NoSpeechStt(text, prob), llm, partial_stt=FixedPartialStt(text))
    with client.websocket_connect("/ws/session") as ws:
        _short_follow_up(ws, chunks=UNFINISHED_CHUNKS)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
        assert _next_message(ws)["type"] == "response_complete"
    assert llm.calls == []
    assert not any("drafted" in m for m in _messages(caplog))


def test_a_short_wake_turn_answer_word_keeps_todays_rules(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    llm = FakeLlm(["Unused."])
    client = _quick_app(NoSpeechStt("Yes.", 0.02), llm, partial_stt=FixedPartialStt("Yes."))
    with client.websocket_connect("/ws/session") as ws:
        _stream_start(ws, 1)
        ws.send_bytes(_pcm(1000, 4 * CHUNK_SECONDS))
        _send_chunks(ws, 0, UNFINISHED_CHUNKS)
        assert _next_message(ws) == {"type": "turn_end", "turn_id": 1, "dropped": True}
    assert not any("drafted" in m for m in _messages(caplog))


# --- Live fixes round 5: who's talking, one name, level checks, fitting fillers ---


class _SlowLlm(ScriptedToolLlm):
    """Every request waits `delay` before its first delta, thinking or not."""

    def __init__(self, *rounds, delay=0.3):
        super().__init__(*rounds)
        self.delay = delay

    def generate(self, history, should_stop=None, tools=None, tool_choice=None, think=False):
        script = list(super().generate(history, should_stop, tools, tool_choice, think))
        time.sleep(self.delay)
        yield from script


def test_fillers_are_neutral_lines_only():
    from app.server import FILLERS
    assert FILLERS == ("One moment.", "Give me a second.", "Just a second.")


@pytest.mark.parametrize("words", [
    "Okay, thank you.", "Thanks.", "Thank you, Friday.", "OK thanks", "Alright, thanks!",
    "That's all.", "That's it.", "We're good.", "I'm good.", "Great, thanks.",
    "Perfect, thanks.", "Cool thanks.", "Friday, thank you.",
])
def test_thanks_and_closings_are_recognised(words):
    from app.server import is_closing
    assert is_closing(words)


@pytest.mark.parametrize("words", [
    "Okay.", "What time is it?", "Thanks, what's the weather?", "Okay, check the weather.", "",
    "Okay thank you, can you check my level?",
])
def test_other_turns_are_not_closings(words):
    from app.server import is_closing
    assert not is_closing(words)


def test_a_slow_reply_to_thanks_gets_no_filler(quick_filler, spoken_turns):
    llm = _SlowLlm(["You're welcome."])
    client = TestClient(create_app(ScriptedStt("Okay, thank you."), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        texts = _texts_of(_one_turn(ws))
    assert texts == ["You're welcome."]


def test_a_slow_question_gets_a_neutral_filler(quick_filler, spoken_turns):
    from app.server import FILLERS
    llm = _SlowLlm(["It's a quarter past two in the afternoon."])
    client = TestClient(create_app(ScriptedStt("What time is it?"), FakeTts(), llm,
                                   tools=_weather_box()))
    with client.websocket_connect(TRAY_PLAYED) as ws:
        texts = _texts_of(_one_turn(ws))
    assert texts[0] in FILLERS and texts[0] != "Let me work on that."
    assert texts[1:] == ["It's a quarter past two in the afternoon."]


def test_a_who_is_talking_question_loads_the_identity_skill_and_thinks():
    llm = ScriptedToolLlm(["You're Rick."])
    client = TestClient(create_app(
        ScriptedStt("Can you verify that it actually says that I'm Rick and not the primary user?"),
        FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: saying who is talking." in system and "who_is_talking" in system
    assert "Skill: changing the speaker's name." not in system
    assert llm.thinks == [True]


def test_a_level_check_loads_the_levels_skill_and_the_next_chat_turn_loads_nothing():
    llm = ScriptedToolLlm(["Your strong level is 50 percent."], ["It's sunny out."])
    stt = TextStt("can you check and make sure that the strong level is actually 50%",
                  "Nice. What should I cook tonight?")
    client = TestClient(create_app(stt, FakeTts(), llm, tools=_weather_box()))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
        _one_turn(ws)
    first = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    second = " ".join(m["content"] for m in llm.calls[1] if m["role"] == "system")
    assert "Skill: changing a voice match level." in first
    assert "Skill:" not in second
    assert llm.thinks == [True, False]


@pytest.mark.parametrize("words", [
    "Verify my name is Rick.", "Check that my name is Rick.", "Can you make sure my name is Rick?",
    "Is my name Rick?", "Does it say my name is Rick?", "Confirm my name is Rick.",
    "Friday, what's my name? Is it Rick?", "Can you double-check my name is Rick?",
])
def test_name_checks_force_no_name_change(words):
    from types import SimpleNamespace
    from app.server import forced_tool, name_intent
    assert name_intent(words) is None
    idle = SimpleNamespace(pending=None, pending_removal=None, level_changed_at=None)
    assert forced_tool(words, idle) is None


@pytest.mark.parametrize("words", [
    "My name is Rick.", "Call me Rick.", "Change my name to Rick.", "Friday, call me Rick.",
])
def test_name_requests_still_force_set_my_name(words):
    from app.server import name_intent
    assert name_intent(words) == "set_my_name"


def test_a_name_check_loads_the_identity_skill_and_forces_no_write():
    events = []
    llm = ScriptedToolLlm(["You're Rick."])
    client = TestClient(create_app(ScriptedStt("Can you verify my name is Rick?"), FakeTts(), llm,
                                   tools=_name_box(events)))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert llm.choices[0] is None and events == []
    system = " ".join(m["content"] for m in llm.calls[0] if m["role"] == "system")
    assert "Skill: saying who is talking." in system


def _read_turn(ws):
    messages = []
    while not messages or messages[-1][0] not in ("response_complete", "error"):
        message = ws.receive()
        if message.get("bytes") is None:
            told = json.loads(message["text"])
            messages.append((told["type"], told))
    return messages


def _qwen_tool(ran, **kw):
    def handler(args, ctx):
        ran.append(args)
        ctx.window("open")
        ctx.back("qwen:session")
        return "Open."
    return Tool("open_qwen_code", "Open.", {"type": "object", "properties": {}}, handler, changes_state=True,
                note="opened Qwen Code", typed_ok=True, thinks=True, backs_figures=False, **kw)


def test_a_typed_turn_opens_the_pane_after_thinking():
    ran = []
    llm = ScriptedToolLlm(["Sure.", [ToolCall("c1", "open_qwen_code", "{}")]], [[ToolCall("c2", "open_qwen_code", "{}")]],
                          ["Qwen Code is open."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_qwen_tool(ran)])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "bring up the coder")  # no skill loads for this
        messages = _read_turn(ws)
    assert ran == [{}]  # not on the round that hadn't thought
    assert ("window", {"type": "window", "qwen": "open"}) in [(k, m) for k, m in messages if k == "window"]
    assert messages[-1][1]["tools"] == ["opened Qwen Code"]
    assert _texts_of(messages) == ["Sure.", "Qwen Code is open."]


def test_a_claim_about_work_nothing_backs_is_not_spoken():
    from app.truth import WORK_NOTE
    ran = []
    llm = ScriptedToolLlm(["I've opened Qwen Code."], [[ToolCall("c1", "open_qwen_code", "{}")]], ["It's open now."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_qwen_tool(ran)])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "open Qwen Code")
        messages = _read_turn(ws)
    assert ran == [{}] and _texts_of(messages) == ["It's open now."]
    assert llm.calls[1][0] == {"role": "system", "content": WORK_NOTE}


class _Judge:
    def __init__(self):
        self.turns, self.judged = 0, []

    def new_turn(self):
        self.turns += 1
        return self.turns

    def judge(self, turn, said, given, reply):
        self.judged.append((turn, said, given, reply))


def test_her_lights_go_to_a_client_that_shows_them():
    judge = _Judge()
    llm = ScriptedToolLlm(["Let me check.", [ToolCall("c1", "current_time", "{}")]], ["It's ten forty."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, conscience=judge,
                                   tools=ToolBox([current_time_tool(now=lambda: TEN_FORTY)])))
    with client.websocket_connect("/ws/session?client=tray&mind=1") as ws:
        _type(ws, "what time is it")
        messages = _read_turn(ws)
        lights = [m for kind, m in messages if kind == "mind"]
        assert [m["mode"] for m in lights] == ["answering", "tool", "answering"]
        assert {m["turn"] for m in lights} == {1} and lights[-1]["caught"] == 0
        turn, said, given, reply = judge.judged[0]
        assert (turn, said, reply) == (1, "what time is it", "Let me check. It's ten forty.")
        assert "Tool current_time (ok): Now: Tuesday, December 22, 2026, 10:40 AM" in given
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "what time is it")
        assert not [m for kind, m in _read_turn(ws) if kind == "mind"]
    assert len(judge.judged) == 1


def test_a_stopped_guess_shows_in_her_lights():
    judge = _Judge()
    llm = ScriptedToolLlm([GUESS], [[ToolCall("w", "weather", "{}")]], ["It's 55 degrees and overcast out there."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=_weather_box(), conscience=judge))
    with client.websocket_connect("/ws/session?client=tray&mind=1") as ws:
        _type(ws, "how is it outside")
        lights = [m for kind, m in _read_turn(ws) if kind == "mind"]
    assert lights[-1]["caught"] == 1
    assert "thinking" in [m["mode"] for m in lights]


@pytest.mark.parametrize("found,facts", [(0, 0), (2, 2)])
def test_her_memory_light_counts_only_what_this_turn_looked_up(found, facts):
    from app.memory.recall import RecallResult
    from app.memory.store import Fact

    class Recall(FakeRecall):
        def recall(self, vis, utterance, exclude_conversation_id):
            core = Fact(id=1, text="I am Friday.", owner_layer="friday", core=True, similarity=None)
            extra = [Fact(id=9 + n, text=f"Tea {n}", owner_layer="household", core=False, similarity=0.9) for n in range(found)]
            return RecallResult(core=[core], facts=extra, snippets=[])

    judge = _Judge()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), recall=Recall(), conscience=judge))
    with client.websocket_connect("/ws/session?client=tray&mind=1") as ws:
        _type(ws, "do I like tea")
        lights = [m for kind, m in _read_turn(ws) if kind == "mind"]
    assert (lights[0]["facts"], lights[0]["chats"], lights[0]["changed"]) == (facts, 0, False)
    assert "I am Friday." in judge.judged[0][2]


@pytest.mark.parametrize("words,last,tool", [
    # Said by the user on 2026-12-28; half of these ran nothing when it was left to the model.
    ("Hey Friday, open Qwen Code", "", "open_qwen_code"),
    ("Can you start a new session in Qwen Code?", "", "new_qwen_session"),
    ("Should I start a new session in Qwen Code?", "", None), ("Do I need to start a new session in Qwen Code?", "", None),
    ("Do you think I need a new Qwen Code session?", "", None), ("Would it help to open a fresh session?", "Qwen Code is open.", None),
    ("Should we open Qwen Code?", "", None), ("Would you start a new session in Qwen Code?", "", "new_qwen_session"),
    ("Never mind that job. Start a new Qwen Code session.", "", "new_qwen_session"),
    ("Yes, start a new one.", "It's done. Keep the session going unless you want a clean slate.", "new_qwen_session"),
    ("Yes.", "It's finished, so starting a new session keeps things tidy. Want me to start one?", "new_qwen_session"), ("No.", "It's finished, so starting a new session keeps things tidy. Want me to start one?", None), ("No, don't start a new one.", "It's finished, so starting a new session keeps things tidy. Want me to start one?", None),
    ("Yes.", "You could start a new session. Want me to open it?", None), ("Yes.", "Should I start a new session or keep this one?", None),
    ("Start a new one.", "Your list is finished.", None), ("Yes.", "Want me to start one?", None),
    ("Open a fresh Qwen Code session.", "", "new_qwen_session"),
    ("Give me a clean new session in Qwen Code.", "", "new_qwen_session"),
    ("Start another one.", "Qwen Code is open.", "new_qwen_session"),
    ("Open a new file in Qwen Code.", "", None),
    ("Create a new folder in Qwen Code.", "", None),
    ("Make a new test for the session.", "Qwen Code is open.", None),
    ("Create a new Qwen Code file.", "", None),
    ("Start a new session.", "Qwen Code is open.", "new_qwen_session"),
    ("Stop it and start a new Qwen Code session.", "", "new_qwen_session"),
    ("Yes.", "Qwen Code is still working. Should I stop it and start a new session?", "new_qwen_session"),
    ("No.", "Qwen Code is still working. Should I stop it and start a new session?", None),
    ("Did you start a new session in Qwen Code?", "", None),
    ("Don't start a new Qwen Code session.", "", None),
    ("Start a new timer.", "", None),
    ("Can you can you open up Qwen Code and continue the session?", "", "open_qwen_code"),
    ("A Friday, I don't actually see it. Can you please open up Qwen Code and continue the session?", "", "open_qwen_code"),
    ("Hey Friday, can you close Qwen Code while it's still running?", "", "close_qwen_code"),
    ("Hey Friday, close Qwen Code", "", "close_qwen_code"),
    ("Friday, can you minimize Qwen Code?", "", "close_qwen_code"),
    ("Hey Friday, you didn't close it. Can you please close it?", "Closing Qwen Code now.", "close_qwen_code"),
    ("Friday. Can you tell me if Qwen Code is done?", "", "qwen_code_status"),
    ("Stop Qwen Code.", "", "stop_qwen_code"),
    ("Don't open Qwen Code.", "", None),
    ("Is Qwen Code open?", "", None),
    ("Why did you close Qwen Code?", "", None),
    ("Close it.", "It's sunny.", None),
    ("Open that website.", "Qwen Code found a website.", None),
    ("What's Qwen Code?", "", None),
    ("Ask Qwen Code to open the clock file.", "", None),
    # Somebody else's words, told to her.
    ("He said close Qwen Code.", "", None), ("Mom said, close Qwen Code.", "", None),
    ("Rick told me to open Qwen Code.", "", None), ("My wife wants me to stop Qwen Code.", "", None),
    ("Allie asked me to start a new session in Qwen Code.", "", None), ("Mom said close it.", "Qwen Code is open.", None),
    ("I said close Qwen Code.", "", "close_qwen_code"), ("I just said, open Qwen Code.", "", "open_qwen_code"),
    ("I told you to stop Qwen Code.", "", "stop_qwen_code"), ("That's what Mom said. Close Qwen Code.", "", "close_qwen_code"),
    ("Mom said hi and close Qwen Code.", "", "close_qwen_code"),
])
def test_plain_orders_about_qwen_code_are_not_left_to_the_model(words, last, tool):
    from app.server import work_intent
    assert work_intent(words, last) == tool


def test_how_is_it_going_means_the_work_while_there_is_some():
    from app.server import forced_tool, work_intent
    assert work_intent("Hey Friday, how's it going?", working=True) == "qwen_code_status"
    assert work_intent("Hey Friday, how's it going?") is None
    assert work_intent("How are you?", working=True) is None
    assert forced_tool("Open Qwen Code.", None) is None  # one who may not use it
    assert forced_tool("Open Qwen Code.", None, work=True) == "open_qwen_code"


def _pane(ran, name):
    return Tool(name, "The pane.", {"type": "object", "properties": {}}, lambda args, ctx: ran.append(name) or "Done.",
                changes_state=True, typed_ok=True)


def test_she_is_held_to_what_she_says_she_is_doing():
    from app.truth import PROMISE_NOTE
    ran = []
    llm = ScriptedToolLlm(["Closing Qwen Code now."], [[ToolCall("c", "close_qwen_code", "{}")]], ["It's closed."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_pane(ran, "close_qwen_code")])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "I'm finished with Qwen Code")
        messages = _read_turn(ws)
    assert ran == ["close_qwen_code"] and _texts_of(messages) == ["Closing Qwen Code now.", "It's closed."]
    assert llm.choices[1] == {"type": "function", "function": {"name": "close_qwen_code"}}
    assert llm.calls[1][0] == {"role": "system", "content": PROMISE_NOTE}


def test_a_promise_kept_or_never_kept():
    from app.truth import NOT_DONE_TEXT
    ran = []
    kept = ScriptedToolLlm(["Closing it now.", [ToolCall("c", "close_qwen_code", "{}")]], ["Done."])
    broken = ScriptedToolLlm(["Handing that to Qwen Code now."], ["Handing that to Qwen Code now."])
    for llm, words, last in ((kept, "I'm finished with Qwen Code", "Done."), (broken, "Qwen Code should add a test", NOT_DONE_TEXT)):
        client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_pane(ran, "close_qwen_code"), _pane(ran, "ask_qwen_code")])))
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _type(ws, words)
            assert _texts_of(_read_turn(ws))[-1] == last
    assert ran == ["close_qwen_code"]


def test_talk_of_the_work_stays_with_those_who_may_see_it():
    from app.server import _Said, history_for
    history = [_Said({"role": "user", "content": "a"}, speaker_id=1, work=True), _Said({"role": "user", "content": "b"}, speaker_id=1)]
    assert [m["content"] for m in history_for(history, 2)] == ["b"]
    assert [m["content"] for m in history_for(history, None)] == ["b"]
    assert [m["content"] for m in history_for(history, 1)] == ["b"]  # everyone is "1" without voice ID
    assert len(history_for(history, 1, work=True)) == len(history_for(history, None, work=True)) == 2


def test_a_spoken_turn_without_voice_id_sees_no_talk_of_the_work():
    llm = ScriptedToolLlm([[ToolCall("c1", "open_qwen_code", "{}")]], ["It's open."], ["The secret job is about cats."], ["Hello."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_qwen_tool([])])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "open Qwen Code")
        _read_turn(ws)
        _type(ws, "and what was it about")  # names nothing, calls nothing, but follows from it
        _read_turn(ws)
        _one_turn(ws)
    typed, spoken = llm.calls[2], llm.calls[3]
    assert any("It's open." in str(m["content"]) for m in typed)
    assert not any("cats" in str(m["content"]) or "It's open." in str(m["content"]) for m in spoken)


def test_no_other_web_page_may_talk_to_her():
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."])))
    for origin in ("http://evil.example", "null"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/session", headers={"Origin": origin}):
                pass
    with client.websocket_connect("/ws/session", headers={"Origin": "http://testserver"}) as ws:
        _type(ws, "hi")
        assert _texts_of(_read_turn(ws)) == ["Hi."]


def test_every_clients_turn_ends_the_judging_of_the_last_answer():
    judge = _Judge()
    client = TestClient(create_app(FakeStt(), FakeTts(), FakeLlm(["Hi."]), conscience=judge))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "hi")
        _read_turn(ws)
    assert judge.turns == 1 and judge.judged == []


def test_later_turns_see_that_a_tool_did_it():
    llm = ScriptedToolLlm([[ToolCall("c1", "close_qwen_code", "{}")]], ["It's closed."], ["Sure."])
    client = TestClient(create_app(FakeStt(), FakeTts(), llm, tools=ToolBox([_pane([], "close_qwen_code")])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _type(ws, "Close Qwen Code")
        _read_turn(ws)
        _type(ws, "thanks")
        _read_turn(ws)
    past = [m for m in llm.calls[2] if m["role"] != "system"]
    assert [m["role"] for m in past] == ["user", "assistant", "tool", "assistant", "user"]
    call = past[1]["tool_calls"][0]
    assert call["function"] == {"name": "close_qwen_code", "arguments": "{}"} and past[2]["tool_call_id"] == call["id"]
    assert past[3]["content"] == "It's closed." and "Done then" in past[2]["content"]


def test_past_calls_keep_no_result_and_only_valid_arguments():
    from app.server import _past_arguments, _Said, with_calls
    history = [_Said({"role": "user", "content": "a"}), _Said({"role": "assistant", "content": "b"}, calls=[("weather", "{}", "error"), ("weather", "{}", "ok")]),
               {"role": "user", "content": "plain"}]
    shown = with_calls(history)
    assert len({c["id"] for c in shown[1]["tool_calls"]}) == 2 and "didn't work" in shown[2]["content"]
    assert len(history) == 3 and shown[-1] == {"role": "user", "content": "plain"}
    assert _past_arguments('{"a": 1}') == '{"a": 1}'
    assert _past_arguments("not json") == _past_arguments("[1]") == _past_arguments('{"a": "' + "x" * 600 + '"}') == "{}"


def test_old_orders_about_the_pane_are_not_recalled():
    from app.memory.recall import RecallResult
    from app.memory.store import Exchange
    from app.server import RecallGate
    from datetime import datetime, timezone
    at = datetime(2026, 12, 28, tzinfo=timezone.utc)
    said = ["Hey Friday, close Qwen Code", "Open Qwen Code", "Can you please close it?", "What did Qwen Code find in the clock test?"]

    class Recall:
        def recall(self, vis, utterance, exclude):
            return RecallResult(core=[], facts=[], snippets=[Exchange(1, at, text, "Closing it now.", 0.9) for text in said])

    block = asyncio.run(RecallGate(Recall()).memory_block(None, "close it", None))
    assert "clock test" in block.text and block.text.count("the user said") == 1


def test_voice_pieces_are_logged_once_a_turn_and_only_when_asked(monkeypatch, caplog):
    import app.server as server
    monkeypatch.setattr(server, "PIECES_WAIT_SECONDS", 0.0)

    class Pieces(FakeVoiceId):
        def pieces(self, pcm, mic):
            return [(0.0, 0.61, 2300)]

    for on in (False, True):
        monkeypatch.setattr(server, "LOG_VOICE_PIECES", on)
        caplog.clear()
        with caplog.at_level("INFO"):
            asyncio.run(_identify_once(Pieces()))
        assert ("voice pieces turn 7" in caplog.text) is on


async def _identify_once(voiceid):
    from types import SimpleNamespace
    import app.server as server
    cls = next(c for c in vars(server).values() if isinstance(c, type) and hasattr(c, "_log_voice_pieces"))

    async def send_text(data):
        pass
    me = SimpleNamespace(_voiceid=voiceid, socket=SimpleNamespace(send_text=send_text), _pieces_of=None, _pieces_task=None, _track=lambda t: t, _limit=300.0, _short_voices=None)
    me._log_voice_pieces = lambda mic: cls._log_voice_pieces(me, mic)
    await cls._identify(me, b"\0\0" * 100, "mic", 7)
    if me._pieces_task is not None:
        await me._pieces_task


@pytest.mark.parametrize("slow", [False, True])
def test_a_strangers_refused_introduction_ends_the_household_carry(slow, monkeypatch):
    import app.server as server
    from app.enrolment import Enrolment
    from app.identity import IdentityCarry, STRONG, TurnIdentity
    monkeypatch.setattr(server, "ENROL_WAIT_SECONDS", 0.02)
    sent = []

    class Socket:
        async def send_text(self, text): sent.append(json.loads(text))
        async def send_bytes(self, data): pass

    async def go():
        carry = IdentityCarry()
        carry.note(TurnIdentity(1, STRONG, "Rick", True, "scored"))

        async def identify():
            await asyncio.sleep(0.5 if slow else 0)
            return VoiceMatch("scored", 3.0, "mic-a", best_person_id=1, best_score=0.05, scores={1: 0.05},
                              embedding=[0.5] * 4)
        task = asyncio.create_task(identify())
        task.add_done_callback(lambda t: None if t.cancelled() else carry.heard(t.result()))
        llm = FakeLlm(["no"])
        await server._handle_utterance(
            Socket(), _pcm(1000, 1.0), ScriptedStt("Friday, learn my voice."), FakeTts(), llm, asyncio.Lock(), [],
            identify=task, enrolment=Enrolment(EnrolPrints(), EnrolStore()), identity_carry=carry)
        task.cancel()
        assert carry.stranger and llm.calls == []
        assert any(m["type"] == "response_text" for m in sent)
    asyncio.run(go())


# ---- Short phrases: whose voice, though it is too short to score

class ShortVoiceId(SequenceVoiceId):
    """Too short to score whenever the next match is ("short", person, score):
    then `compare` says that, also for phrases added up. `gap` seconds pass
    before each turn on `clock`."""

    def __init__(self, *matches, clock=None, gap=0.0, block=None):
        super().__init__(*matches)
        self.clock, self.gap, self.hold = clock, gap, block
        self.now = None

    def identify(self, pcm, mic):
        if self.clock is not None:
            self.clock[0] += self.gap
        found = super().identify(pcm, mic)
        self.now = found if isinstance(found, tuple) else None
        if self.now is not None:
            return VoiceMatch("too_short", 0.96, mic)
        return found

    def compare(self, audio, seconds, mic):
        if self.hold is not None:
            self.hold.wait(5)
        if self.now is None:
            return VoiceMatch("unavailable", seconds, mic)
        _, person, score = self.now
        return VoiceMatch("scored", seconds, mic, best_person_id=person, best_name={1: "Rick", 2: "Carrie"}[person],
                          best_score=score, scores={person: score}, strong_level=0.50, between_level=0.35)


HIS_SHORT, HER_SHORT, UNCLEAR_SHORT = ("short", 1, 0.72), ("short", 2, 0.60), ("short", 1, 0.40)


def _asked_for(recall):
    return [(c[0].person_ids, c[0].household) for c in recall.calls]


class SystemLlm(FakeLlm):
    """Keeps the instructions too, which FakeLlm's calls may leave out."""

    def __init__(self, reply=("Hi there.",)):
        super().__init__(list(reply))
        self.systems = []

    def generate(self, history, *args, **kwargs):
        self.systems.append("\n".join(m["content"] for m in history if m["role"] == "system"))
        yield from super().generate(history, *args, **kwargs)


def test_a_short_phrase_in_his_voice_gets_his_private_memories(caplog):
    caplog.set_level(logging.INFO, logger="app.server")
    recall, llm = PrivateRecall(), SystemLlm()
    _, archive = _carry_turns(ScriptedStt("tell me a story", "tell me more"), ShortVoiceId(RICK, HIS_SHORT), recall=recall, llm=llm)
    assert _asked_for(recall) == [((1,), True), ((1,), True)]
    assert "Rick's secret." in llm.systems[1]
    assert "Voice ID this turn: short, but it sounds like Rick." in llm.systems[1]
    # Filed as heard, not confirmed: the archive learns nothing from such a turn.
    assert _filed(archive) == [(1, STRONG), (1, BETWEEN)] and archive.identities[1].source == "short"
    assert any(re.match(r"short voice turn \S+: match Rick 0\.72, 1\.0 s, \d+ ms", r.getMessage()) for r in caplog.records)


def test_someone_elses_short_phrase_gets_none():
    recall, llm = PrivateRecall(), SystemLlm()
    stt = ScriptedStt("tell me a story", "tell me more", "and then?")
    _, archive = _carry_turns(stt, ShortVoiceId(RICK, HER_SHORT, SHORT), recall=recall, llm=llm)
    assert _asked_for(recall)[1:] == [((), False), ((), False)]
    assert "Rick's secret." not in llm.systems[1] + llm.systems[2]
    assert _filed(archive)[1:] == [(None, UNKNOWN), (None, UNKNOWN)]


def test_phrases_added_up_keep_him_the_speaker_but_open_nothing_private():
    recall = PrivateRecall()

    class Together(ShortVoiceId):
        def compare(self, audio, seconds, mic):
            self.now = ("short", 1, 0.66 if seconds >= 1.5 else 0.40)
            return super().compare(audio, seconds, mic)

    _carry_turns(ScriptedStt("tell me a story", "tell me more", "and then?"),
                 Together(RICK, UNCLEAR_SHORT, UNCLEAR_SHORT), recall=recall)
    assert _asked_for(recall) == [((1,), True), ((), True), ((), True)]


def test_someone_a_little_like_him_never_reads_through_his_own_phrase():
    # His unclear phrase and theirs, both most like him, make one clear match together.
    recall, llm = PrivateRecall(), SystemLlm()

    class Blend(ShortVoiceId):
        def compare(self, audio, seconds, mic):
            self.now = ("short", 1, 0.61 if seconds >= 1.5 else 0.40)
            return super().compare(audio, seconds, mic)

    _carry_turns(ScriptedStt("tell me a story", "go on", "what's the secret?"),
                 Blend(RICK, UNCLEAR_SHORT, UNCLEAR_SHORT), recall=recall, llm=llm)
    assert "Rick's secret." not in llm.systems[2] and "may use Rick's private memories" not in llm.systems[2]


def test_remember_that_in_a_short_phrase_changes_nothing():
    corrector = FakeCorrector()
    _carry_turns(ScriptedStt("my secret is blue", "Remember that."), ShortVoiceId(RICK, HIS_SHORT), corrector=corrector)
    assert corrector.calls == []


def test_short_replies_keep_him_past_two_minutes(monkeypatch):
    import app.server as server
    from app.identity import IdentityCarry as Carry

    now = [0.0]
    monkeypatch.setattr(server, "IdentityCarry", lambda: Carry(clock=lambda: now[0]))
    for phrase, last in ((HIS_SHORT, (1, BETWEEN)), (UNCLEAR_SHORT, (None, UNKNOWN))):
        voice = ShortVoiceId(RICK, phrase, phrase, SHORT, clock=now, gap=100.0)
        if phrase is UNCLEAR_SHORT:
            voice.compare = lambda audio, seconds, mic: VoiceMatch(
                "scored", seconds, mic, best_person_id=1, best_score=0.4, strong_level=0.5, between_level=0.35)
        _, archive = _carry_turns(ScriptedStt("tell me a story", "go on", "and then?", "why?"), voice)
        assert _filed(archive)[-1] == last


def test_an_early_draft_that_sounds_wrong_ends_nothing():
    archive, llm = FormArchive(), HeldLlm()
    llm.release.set()
    voice = ShortVoiceId(RICK, HER_SHORT, HIS_SHORT, SHORT)
    client = TestClient(create_app(
        TextStt("Tell me a story.", "What time is it?", "What time is it in Tokyo?", "What time is it now?"), FakeTts(), llm, archive,
        partial_stt=FixedPartialStt(), voiceid=voice))

    def reply(ws):
        while _next_message_of(ws)["type"] != "response_complete":
            pass

    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            _stream_start(ws, 1)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, FALLBACK_CHUNKS)
            reply(ws)
            llm.release.clear()
            _stream_start(ws, 2)
            ws.send_bytes(_pcm(1000, VOICED))
            assert _silence_until(ws, lambda: len(llm.calls) == 2)  # the draft: her voice, it seems
            _send_chunks(ws, 1000, 3)
            assert _silence_until(ws, lambda: len(llm.calls) == 3)
            llm.release.set()
            reply(ws)
            _stream_start(ws, 3)
            ws.send_bytes(_pcm(1000, VOICED))
            _send_chunks(ws, 0, FALLBACK_CHUNKS)
            reply(ws)
    finally:
        llm.release.set()
    assert _wait_until(lambda: len(archive.identities) == 3)
    assert [(i.speaker_id, i.own_voice) for i in archive.identities] == [(1, False), (1, True), (1, False)]


def _next_message_of(ws):
    while True:
        message = ws.receive()
        if message.get("text") is not None:
            return json.loads(message["text"])


def test_a_slow_voice_service_doesnt_hold_the_reply():
    hold = threading.Event()
    voice = ShortVoiceId(HIS_SHORT, block=hold)
    client = TestClient(_voice_app(voice))
    try:
        with client.websocket_connect("/ws/session?client=tray") as ws:
            began = time.monotonic()
            _turn_and_voice_id(ws, wait_for_voice_id=False)
            assert time.monotonic() - began < 3.0
            hold.set()
    finally:
        hold.set()


def test_the_window_is_told_whose_short_phrase_it_was():
    with TestClient(_voice_app(ShortVoiceId(RICK, HIS_SHORT, UNCLEAR_SHORT))).websocket_connect("/ws/session?client=tray") as ws:
        told = [_turn_and_voice_id(ws)[1] for _ in range(2)]
    assert [(m["reason"], m["name"], m["score"]) for m in told][1] == ("too_short", "Rick", 0.72)


def test_someone_elses_short_phrase_gets_none_of_his_voice_details():
    from app.server import _voice_details
    from app.voiceid import ShortVoice

    class Prev:
        def previous_voice(self, within):
            return RICK

    box = ToolBox(voice_tools(_NamedPrints(), _NamedLevels(), {1: "Rick"}.get))
    theirs = VoiceMatch("too_short", 0.8, "yeti", short=ShortVoice("other", 2, "Carrie", 0.6, 0.8, False))
    assert asyncio.run(_voice_details(box, theirs, Prev())) is None


@pytest.mark.parametrize("client_name,line", [
    ("tray", "Speaker this turn: probably you, the primary user (not confirmed)"), ("browser", "Speaker this turn: unknown")])
def test_who_types_first_is_probably_the_admin_only_in_the_tray(client_name, line):
    recall, llm = PrivateRecall(), SystemLlm()
    client = TestClient(create_app(SttThatMustNotRun(), FakeTts(), llm, voiceid=ShortVoiceId(RICK), recall=recall))
    with client.websocket_connect(f"/ws/session?client={client_name}") as ws:
        _type(ws, "What day is Christmas?")
        _drain_utterance(ws)
    assert line in llm.systems[0] and _asked_for(recall) == [((), False)]


def test_after_someone_elses_short_phrase_the_next_yes_has_no_earlier_voice(monkeypatch):
    import app.server as server

    sessions, before = [], []

    class Kept(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sessions.append(self)

    class Llm(FakeLlm):
        def generate(self, *args, **kwargs):
            before.append(sessions[-1].previous_voice(120))
            yield from super().generate(*args, **kwargs)

    monkeypatch.setattr(server, "VoiceSession", Kept)
    _carry_turns(ScriptedStt("tell me a story", "tell me more", "yes"),
                 ShortVoiceId(RICK, HER_SHORT, SHORT), llm=Llm(["Hi there."]))
    assert before[1] is not None and before[2] is None
    before.clear()
    _carry_turns(ScriptedStt("tell me a story", "tell me more", "yes"),
                 ShortVoiceId(RICK, HIS_SHORT, SHORT), llm=Llm(["Hi there."]))
    assert before[2] is not None


class SlowShortVoiceId(ShortVoiceId):
    """Its first comparison takes longer than a turn waits; the turn after it starts once that is done."""

    def __init__(self, *matches, **kw):
        super().__init__(*matches, **kw)
        self.compared, self.turns = threading.Event(), 0

    def identify(self, pcm, mic):
        self.turns += 1
        if self.turns == 3:
            assert self.compared.wait(5)
            time.sleep(0.1)  # for the session to hear of it
        return super().identify(pcm, mic)

    def compare(self, audio, seconds, mic):
        if self.compared.is_set():
            return super().compare(audio, seconds, mic)
        found = super().compare(audio, seconds, mic)
        time.sleep(1.3)
        self.compared.set()
        return found


def test_a_voice_heard_late_as_someone_else_still_ends_the_earlier_one(monkeypatch):
    import app.server as server

    sessions, before = [], []

    class Kept(server.VoiceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sessions.append(self)

    class Llm(FakeLlm):
        def generate(self, *args, **kwargs):
            before.append(sessions[-1].previous_voice(120))
            yield from super().generate(*args, **kwargs)

    monkeypatch.setattr(server, "VoiceSession", Kept)
    _, archive = _carry_turns(ScriptedStt("tell me a story", "tell me more", "yes"),
                              SlowShortVoiceId(RICK, HER_SHORT, SHORT), llm=Llm(["Hi there."]))
    assert _filed(archive) == [(1, STRONG), (1, BETWEEN), (None, UNKNOWN)]
    assert before[2] is None


def test_a_slow_comparison_is_like_none_at_all(monkeypatch):
    import app.server as server
    from app.identity import IdentityCarry as Carry

    recall = PrivateRecall()
    _carry_turns(ScriptedStt("tell me a story", "tell me more"), SlowShortVoiceId(RICK, HIS_SHORT), recall=recall)
    assert _asked_for(recall) == [((1,), True), ((), True)]  # household facts too, as before
    now = [0.0]
    monkeypatch.setattr(server, "IdentityCarry", lambda: Carry(clock=lambda: now[0]))
    _, archive = _carry_turns(ScriptedStt("tell me a story", "tell me more"),
                              SlowShortVoiceId(RICK, HER_SHORT, clock=now, gap=150.0))
    assert _filed(archive)[1] == (None, UNKNOWN)  # two minutes, never the ten of a voice still being scored


class LateVoiceId(ShortVoiceId):
    """The second turn's check takes `late` seconds, and its comparison `compare` more; the
    turn `waits` starts once both are done. None for late: not before `let_go` is set."""

    def __init__(self, *matches, late, compare=0.0, waits=3, **kw):
        super().__init__(*matches, **kw)
        self.late, self.takes, self.waits, self.turns = late, compare, waits, 0
        self.let_go, self.over, self.told = threading.Event(), threading.Event(), []

    def identify(self, pcm, mic):
        self.turns += 1
        turn = self.turns
        if turn == self.waits:
            self.let_go.set()
            assert self.over.wait(5)
            time.sleep(0.1)  # for the session to hear of it
        found = super().identify(pcm, mic)
        if turn == 2:
            own = self.now
            if self.late is None:
                assert self.let_go.wait(5)
            else:
                time.sleep(self.late)
            self.now = own  # a later turn has put its own there
            self.told.append(own or found)
            if found.reason != "too_short":
                self.over.set()
        return found

    def compare(self, audio, seconds, mic):
        found = super().compare(audio, seconds, mic)
        if not self.over.is_set():
            time.sleep(self.takes)
            self.over.set()
        return found


def test_a_phrase_known_to_be_short_never_gets_the_long_carry(monkeypatch):
    import app.server as server
    from app.identity import IdentityCarry as Carry

    monkeypatch.setattr(server, "VOICE_ID_WAIT_SECONDS", 0.5)
    now = [0.0]
    monkeypatch.setattr(server, "IdentityCarry", lambda: Carry(clock=lambda: now[0]))
    # Told to be short within the wait, but still being compared when that ends.
    _, archive = _carry_turns(ScriptedStt("tell me a story", "tell me more"),
                              LateVoiceId(RICK, HER_SHORT, late=0.3, compare=1.0, clock=now, gap=150.0))
    assert _filed(archive)[1] == (None, UNKNOWN)


@pytest.mark.parametrize("second,compare,third", [
    (HER_SHORT, 0.0, (None, UNKNOWN)),
    (HER_SHORT, 0.6, (None, UNKNOWN)),  # the comparison is later still
    (CARRIE, 0.0, (None, UNKNOWN)),
    (HIS_SHORT, 0.0, (1, BETWEEN)),
    (RICK, 0.0, (1, BETWEEN)),
])
def test_a_check_that_ends_after_her_reply_still_counts(monkeypatch, second, compare, third):
    import app.server as server

    monkeypatch.setattr(server, "VOICE_ID_WAIT_SECONDS", 0.6)
    _, archive = _carry_turns(ScriptedStt("tell me a story", "tell me more", "yes"),
                              LateVoiceId(RICK, second, SHORT, late=1.0, compare=compare))
    assert _filed(archive)[2] == third


@pytest.mark.parametrize("late", [HER_SHORT, CARRIE])
def test_a_late_check_doesnt_end_a_voice_heard_since(monkeypatch, late):
    import app.server as server

    monkeypatch.setattr(server, "VOICE_ID_WAIT_SECONDS", 0.6)
    archive, voiceid = FormArchive(), LateVoiceId(RICK, late, RICK, SHORT, late=None, waits=4)
    client = TestClient(create_app(ScriptedStt("tell me a story", "tell me more", "and now the end", "yes"), FakeTts(),
                                   FakeLlm(["Hi there."]), archive, voiceid=voiceid))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        for _ in range(4):
            _turn_and_voice_id(ws, wait_for_voice_id=False)
    assert voiceid.told == [late] and _filed(archive)[2:] == [(1, STRONG), (1, BETWEEN)]


# ---- What the live turn passes on


def test_an_answer_from_an_exchange_nobody_may_learn_from_is_marked_too():
    from app.memory.store import Exchange

    class Marked(FakeRecall):
        mark = True

        def recall(self, vis, utterance, exclude_conversation_id):
            result = super().recall(vis, utterance, exclude_conversation_id)
            result.snippets = [Exchange(1, _datetime(2026, 12, 1, tzinfo=_timezone.utc), "q", "a", 0.9, self.mark)]
            return result

    recall = Marked()
    assert _direct_turn(_match(person_id=1, score=0.8), recall=recall)[0].no_extract is True
    recall.mark = False
    assert _direct_turn(_match(person_id=1, score=0.8), recall=recall)[0].no_extract is False


@pytest.mark.parametrize("words, agrees", [("What would be deleted?", False), ("Yes, do it.", True)])
def test_a_tool_is_told_whether_they_said_yes(words, agrees):
    told = []
    tool = Tool("look", "Look.", {"type": "object", "properties": {}}, lambda args, ctx: told.append(ctx.agrees) or "ok")
    llm = ScriptedToolLlm([[ToolCall("c1", "look", "{}")]], ["Done."])
    client = TestClient(create_app(TextStt(words), FakeTts(), llm, tools=ToolBox([tool])))
    with client.websocket_connect("/ws/session?client=tray") as ws:
        _one_turn(ws)
    assert told == [agrees]


def test_a_guests_forget_leaves_the_others_exchanges_in_the_talk():
    corrector = FakeCorrector(_outcome(forgot_exchanges=1, forget_requested=True, terms=("Apollo",)))
    history = [*_said_pair("Apollo is my secret", "Noted.", 1, True), *_said_pair("I like Apollo", "Nice.", 3, False)]

    class Recorder:
        conversation_id = 1

        async def run(self, job):
            return job()

    async def go():
        identify = asyncio.get_running_loop().create_future()
        identify.set_result(_match(person_id=3, score=0.8))
        await _handle_utterance(
            RecordingWebSocket(), b"\x00\x00" * 100, FakeStt(), FakeTts(), FakeLlm(["Ok."]), asyncio.Lock(), history,
            transcript="Forget about Apollo.", identify=identify, identity_carry=IdentityCarry(), corrector=corrector, recorder=Recorder(),
            people=PeopleCache(type("S", (), {"person_info": lambda self, pid: PersonInfo(pid, "P", "friend", True, True)})()))

    asyncio.run(go())
    assert [m["content"] for m in history] == ["Apollo is my secret", "Noted."]
