# client/tests/test_ws_client.py
import json
import time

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
        ("sample_rate", 16000),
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
        ("sample_rate", 16000),
        ("audio", b"\x01"),
        ("response_text", "Second."),
        ("sample_rate", 16000),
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


# mindForge.local: systemd-resolved answers a general (AF_UNSPEC) mDNS lookup
# with IPv6 addresses only, while the backend listens on IPv4. The client
# therefore opens an IPv4 socket itself when the name has an IPv4 address.

def test_connect_uses_an_ipv4_socket_when_the_name_has_one():
    import ws_client

    seen = {}
    sentinel = object()

    def open_ipv4(host, port, timeout):
        seen["target"] = (host, port)
        return sentinel

    def connector(url, **kwargs):
        seen["url"], seen["kwargs"] = url, kwargs
        return FakeConnection([])

    ws_client.connect_to_server("ws://mindForge.local:8000/ws/session", open_ipv4=open_ipv4, connector=connector)

    assert seen["target"] == ("mindforge.local", 8000)  # host names are case-insensitive
    assert seen["url"] == "ws://mindForge.local:8000/ws/session?client=tray&played=1"
    assert seen["kwargs"] == {"sock": sentinel, "max_queue": None}


def test_connect_falls_back_to_plain_connect_without_ipv4():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["kwargs"] = kwargs
        return FakeConnection([])

    ws_client.connect_to_server("ws://[::1]:8000/ws/session", open_ipv4=lambda h, p, t: None, connector=connector)

    assert seen["kwargs"] == {"max_queue": None}


def test_ipv4_socket_is_none_when_the_name_has_no_ipv4_address(monkeypatch):
    import socket

    import ws_client

    def no_ipv4(*args, **kwargs):
        raise socket.gaierror("no IPv4 address")

    monkeypatch.setattr(ws_client.socket, "getaddrinfo", no_ipv4)
    assert ws_client._ipv4_socket("v6only.local", 8000, 1.0) is None


def test_ipv4_socket_has_no_timeout_once_connected():
    # The connect timeout must not stay on the socket: websockets' reader
    # would hit it after 10 quiet seconds and drop the connection.
    import socket

    import ws_client

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        sock = ws_client._ipv4_socket("127.0.0.1", server.getsockname()[1], 5.0)
        try:
            assert sock.gettimeout() is None
        finally:
            sock.close()
    finally:
        server.close()


def test_send_utterance_sends_follow_up_flag():
    connection = FakeConnection([json.dumps({"type": "response_complete"})])
    list(FridayClient(connection).send_utterance(b"\x00\x00", follow_up=True))
    assert json.loads(connection.sent[1]) == {"type": "end_utterance", "follow_up": True}



@pytest.mark.parametrize(
    "url, port",
    [("wss://example.org/ws/session", 443), ("ws://example.org/ws/session", 80), ("wss://example.org:9443/ws", 9443)],
)
def test_connect_uses_the_scheme_default_port(url, port):
    import ws_client

    opened = []
    ws_client.connect_to_server(
        url, open_ipv4=lambda h, p, t: opened.append(p), connector=lambda *a, **k: object()
    )
    assert opened == [port]


def test_tray_waits_longer_than_the_backend_waits_for_the_model():
    # The backend gives Strata 60 s; the tray must still be listening when
    # a slow answer, or the backend's "can't reach my model", arrives.
    import ws_client

    assert ws_client.RECV_TIMEOUT_SECONDS > 60


def test_close_closes_the_connection():
    closed = []

    class Closable(FakeConnection):
        def close(self):
            closed.append(True)

    FridayClient(Closable([])).close()
    assert closed == [True]


def test_response_text_yields_sample_rate():
    connection = FakeConnection(
        [
            json.dumps({"type": "response_text", "text": "Hi", "sample_rate": 32000}),
            json.dumps({"type": "response_complete"}),
        ]
    )
    events = list(FridayClient(connection).send_utterance(b"\x00\x00"))
    assert events == [("response_text", "Hi"), ("sample_rate", 32000)]


def test_missing_sample_rate_means_16k():
    connection = FakeConnection(
        [
            json.dumps({"type": "response_text", "text": "Hi"}),
            json.dumps({"type": "response_complete"}),
        ]
    )
    events = list(FridayClient(connection).send_utterance(b"\x00\x00"))
    assert events == [("response_text", "Hi"), ("sample_rate", 16000)]


def test_connect_adds_client_tray():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server("ws://h:8000/ws/session", open_ipv4=lambda h, p, t: None, connector=connector)

    assert seen["url"] == "ws://h:8000/ws/session?client=tray&played=1"


def test_connect_keeps_existing_client_param():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server(
        "ws://h:8000/ws/session?client=x", open_ipv4=lambda h, p, t: None, connector=connector
    )

    assert seen["url"] == "ws://h:8000/ws/session?client=x&played=1"


def test_keepalive_still_answered_while_a_long_reply_waits_unread():
    # The server sends a reply far faster than it plays. While the app is busy
    # playing audio it stops reading; the connection must still see the
    # server's pong, or the keepalive check hangs up in the middle of the reply.
    import threading

    from websockets.sync.server import serve

    import ws_client

    def flood(connection):
        for _ in range(64):
            connection.send(b"\x00" * 4096)
        connection.recv()  # stay open until the client closes

    with serve(flood, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        client = ws_client.connect_to_server(f"ws://127.0.0.1:{port}/ws/session")
        try:
            time.sleep(0.5)  # every audio frame has arrived; none has been read
            pong = client._connection.ping()
            assert pong.wait(2), "pong never read: the unread reply blocked the connection"
        finally:
            client.close()
            server.shutdown()


def test_send_message_is_json():
    connection = FakeConnection([])
    client = FridayClient(connection)

    client.send_message({"type": "played", "sentences": 2, "complete": False})

    assert json.loads(connection.sent[0]) == {"type": "played", "sentences": 2, "complete": False}


def test_interrupt_events_are_yielded():
    connection = FakeConnection(
        [
            json.dumps({"type": "response_text", "text": "Hi."}),
            json.dumps({"type": "resume"}),
            b"\x01",
            json.dumps({"type": "interrupt_confirmed"}),
            json.dumps({"type": "response_complete"}),
        ]
    )

    events = list(FridayClient(connection).send_utterance(b"\x00\x00"))

    assert events == [
        ("response_text", "Hi."),
        ("sample_rate", 16000),
        ("resume", None),
        ("audio", b"\x01"),
        ("interrupt_confirmed", None),
    ]


def test_receive_control_returns_probe_answers_after_the_reply():
    connection = FakeConnection([json.dumps({"type": "interrupt_confirmed"}), json.dumps({"type": "resume"})])
    client = FridayClient(connection)

    assert client.receive_control(0.1) == "interrupt_confirmed"
    assert client.receive_control(0.1) == "resume"


def test_receive_control_returns_none_when_nothing_arrives():
    client = FridayClient(TimingOutConnection())

    assert client.receive_control(0.01) is None


def test_sends_from_two_threads_never_interleave():
    import threading

    class SlowConnection(FakeConnection):
        def __init__(self):
            super().__init__([json.dumps({"type": "response_complete"})])
            self.active = 0
            self.overlapped = False

        def send(self, data):
            self.active += 1
            if self.active > 1:
                self.overlapped = True
            time.sleep(0.01)
            self.sent.append(data)
            self.active -= 1

    connection = SlowConnection()
    client = FridayClient(connection)
    errors = []

    def probes():
        try:
            for _ in range(5):
                client.send_message({"type": "maybe_interrupt", "audio": ""})
        except Exception as exc:  # noqa: BLE001 - reported by the assert below
            errors.append(exc)

    probe = threading.Thread(target=probes)
    probe.start()
    list(client.send_utterance(b"\x00\x00"))
    probe.join()

    assert errors == []
    assert len(connection.sent) == 7
    assert not connection.overlapped


def test_connect_adds_played_opt_in_to_an_existing_query():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server(
        "ws://h:8000/ws/session?client=x&played=1", open_ipv4=lambda h, p, t: None, connector=connector
    )

    assert seen["url"] == "ws://h:8000/ws/session?client=x&played=1"
