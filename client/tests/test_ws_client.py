# client/tests/test_ws_client.py
import json

import pytest

from ws_client import FridayClient


class FakeConnection:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = []

    def send(self, data):
        self.sent.append(data)

    def recv(self, timeout=None):
        return self._responses.pop(0)


def test_send_utterance_yields_events_in_order():
    connection = FakeConnection(
        [
            json.dumps({"type": "transcript", "text": "hello"}),
            json.dumps({"type": "response_text", "text": "You said: hello"}),
            b"\x01\x02",
            b"\x03\x04",
            json.dumps({"type": "response_complete"}),
        ]
    )
    client = FridayClient(connection)

    events = list(client.send_utterance(b"\x00\x00"))

    assert events == [
        ("transcript", "hello"),
        ("response_text", "You said: hello"),
        ("audio", b"\x01\x02"),
        ("audio", b"\x03\x04"),
    ]
    assert connection.sent[0] == b"\x00\x00"
    assert json.loads(connection.sent[1]) == {"type": "end_utterance"}


def test_send_utterance_yields_multiple_response_text_events():
    connection = FakeConnection(
        [
            json.dumps({"type": "transcript", "text": "hello"}),
            json.dumps({"type": "response_text", "text": "First."}),
            b"\x01",
            json.dumps({"type": "response_text", "text": "Second."}),
            b"\x02",
            json.dumps({"type": "response_complete"}),
        ]
    )
    client = FridayClient(connection)

    events = list(client.send_utterance(b"\x00\x00"))

    assert events == [
        ("transcript", "hello"),
        ("response_text", "First."),
        ("audio", b"\x01"),
        ("response_text", "Second."),
        ("audio", b"\x02"),
    ]


def test_send_utterance_yields_error_and_stops():
    connection = FakeConnection(
        [
            json.dumps({"type": "transcript", "text": "hello"}),
            json.dumps({"type": "error", "message": "boom"}),
        ]
    )
    client = FridayClient(connection)

    events = list(client.send_utterance(b"\x00\x00"))

    assert events == [("transcript", "hello"), ("error", "boom")]


class TimingOutConnection:
    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(data)

    def recv(self, timeout=None):
        raise TimeoutError("timed out waiting for message")


def test_send_utterance_propagates_recv_timeout():
    connection = TimingOutConnection()
    client = FridayClient(connection)

    with pytest.raises(TimeoutError):
        list(client.send_utterance(b"\x00\x00"))


def test_default_server_url_is_mindforge():
    from ws_client import SERVER_URL

    assert SERVER_URL == "ws://mindForge.local:8000/ws/session"
