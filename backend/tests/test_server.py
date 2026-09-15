# backend/tests/test_server.py
import json
import threading
import time

from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from app.server import MAX_UTTERANCE_BYTES, create_app


class FakeStt:
    def transcribe(self, audio):
        return "hello world"


class FakeTts:
    def synthesize_chunks(self, text):
        return [b"\x00\x01", b"\x02\x03"]


class FakeTtsThatFails:
    def synthesize_chunks(self, text):
        raise RuntimeError("synth failed")


class FakeLlm:
    def __init__(self, deltas):
        self._deltas = deltas
        self.calls = []

    def generate(self, history):
        self.calls.append(list(history))
        yield from self._deltas


class FakeLlmThatFails:
    def generate(self, history):
        raise RuntimeError("model failed")
        yield  # pragma: no cover - unreachable; makes this a generator function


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

    def generate(self, history):
        self.call_count += 1
        call_number = self.call_count
        yield "First. "
        if call_number == 1:
            self.mid_stream_reached.set()
            assert self.release_mid_stream.wait(timeout=5), "release event never set"
        yield "Second."


class _RaisesOnIteration:
    """An audio-chunks stand-in that raises when the caller iterates it,
    simulating a websocket send failure (e.g. a mid-response disconnect)
    without needing a real socket teardown."""

    def __iter__(self):
        raise RuntimeError("send failed")


class TtsThatFailsToSendOnce:
    """First call to synthesize_chunks() returns chunks that blow up when
    the caller tries to send them; every later call returns normal chunks."""

    def __init__(self):
        self._failed_once = False

    def synthesize_chunks(self, text):
        if not self._failed_once:
            self._failed_once = True
            return _RaisesOnIteration()
        return [b"\x00\x01", b"\x02\x03"]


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
    llm = FakeLlm(["First sentence. ", "Second sentence."])
    app = create_app(FakeStt(), FakeTts(), llm)
    client = TestClient(app)

    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"\x00\x00" * 100)
        ws.send_text(json.dumps({"type": "end_utterance"}))

        _, response_texts = _drain_utterance(ws)

    assert response_texts == ["First sentence.", "Second sentence."]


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


def test_second_session_waits_for_first_worker_to_be_joined():
    """Proves llm_lock actually serializes sessions end-to-end: even when
    the first session's coroutine exits early via a send failure (its
    background worker still mid-generation at that point), the second
    session must not be able to call llm.generate() until that worker has
    been joined -- i.e. the lock isn't released early out from under still-
    running GPU work."""
    llm = LlmThatBlocksMidStreamOnFirstCall()
    tts = TtsThatFailsToSendOnce()
    app = create_app(FakeStt(), tts, llm)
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
        # (TtsThatFailsToSendOnce) almost immediately, but its worker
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
