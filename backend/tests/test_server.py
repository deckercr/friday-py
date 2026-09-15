# backend/tests/test_server.py
import json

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
