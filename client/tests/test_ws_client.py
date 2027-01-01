# client/tests/test_ws_client.py
import json
import threading
import time

import pytest

from turn_outbox import TurnOutbox
from ws_client import FridayClient, connect_to_server


class FakeConnection:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = []

    def send(self, data):
        self.sent.append(data)

    def recv(self, timeout=None):
        return self._responses.pop(0)


class TimingOutConnection:
    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(data)

    def recv(self, timeout=None):
        raise TimeoutError("timed out waiting for message")


def test_default_server_url_is_mindforge():
    from ws_client import SERVER_URL

    assert SERVER_URL == "wss://mindForge.local:8000/ws/session"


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
    assert seen["url"] == "ws://mindForge.local:8000/ws/session?client=tray&played=1&mind=1&mutes=1&files=1&readings=1&screens=1"
    assert seen["kwargs"] == {"sock": sentinel, "max_queue": None, "close_timeout": 2.0}


def test_connect_falls_back_to_plain_connect_without_ipv4():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["kwargs"] = kwargs
        return FakeConnection([])

    ws_client.connect_to_server("ws://[::1]:8000/ws/session", open_ipv4=lambda h, p, t: None, connector=connector)

    assert seen["kwargs"] == {"max_queue": None, "close_timeout": 2.0}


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


@pytest.mark.parametrize(
    "url, port",
    [("wss://example.org/ws/session", 443), ("ws://example.org/ws/session", 80), ("wss://example.org:9443/ws", 9443)],
)
def test_connect_uses_the_scheme_default_port(url, port):
    import ws_client

    opened = []

    def open_ipv4(host, port, timeout):
        opened.append(port)
        raise OSError("far enough")

    with pytest.raises(OSError, match="far enough"):
        ws_client.connect_to_server(url, open_ipv4=open_ipv4)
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


def test_connect_adds_client_tray():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server("ws://h:8000/ws/session", open_ipv4=lambda h, p, t: None, connector=connector)

    assert seen["url"] == "ws://h:8000/ws/session?client=tray&played=1&mind=1&mutes=1&files=1&readings=1&screens=1"


def test_connect_keeps_existing_client_param():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server(
        "ws://h:8000/ws/session?client=x", open_ipv4=lambda h, p, t: None, connector=connector
    )

    assert seen["url"] == "ws://h:8000/ws/session?client=x&played=1&mind=1&mutes=1&files=1&readings=1&screens=1"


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


def test_receive_control_returns_probe_answers_after_the_reply():
    connection = FakeConnection([json.dumps({"type": "interrupt_confirmed"}), json.dumps({"type": "resume"})])
    client = FridayClient(connection)

    assert client.receive_control(0.1) == "interrupt_confirmed"
    assert client.receive_control(0.1) == "resume"


def test_receive_control_returns_none_when_nothing_arrives():
    client = FridayClient(TimingOutConnection())

    assert client.receive_control(0.01) is None


def test_connect_adds_played_opt_in_to_an_existing_query():
    import ws_client

    seen = {}

    def connector(url, **kwargs):
        seen["url"] = url
        return FakeConnection([])

    ws_client.connect_to_server(
        "ws://h:8000/ws/session?client=x&played=1", open_ipv4=lambda h, p, t: None, connector=connector
    )

    assert seen["url"] == "ws://h:8000/ws/session?client=x&played=1&mind=1&mutes=1&files=1&readings=1&screens=1"


# --- streaming a turn ---------------------------------------------------------


class ScriptedConnection:
    """Each response is (sends_before, message): recv waits until at least
    `sends_before` frames were sent, so a reply never outruns the audio it
    answers."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = []
        self._cond = threading.Condition()

    def send(self, data):
        with self._cond:
            self.sent.append(data)
            self._cond.notify_all()

    def recv(self, timeout=None):
        sends_before, message = self._responses.pop(0)
        with self._cond:
            assert self._cond.wait_for(lambda: len(self.sent) >= sends_before, 2.0), self.sent
        return message

    def sent_after(self, seconds):
        time.sleep(seconds)
        with self._cond:
            return list(self.sent)


def _outbox(turn_id=1, chunks=(), end=None, follow_up=False, pre_roll_bytes=0, voiced=0.0):
    outbox = TurnOutbox(turn_id, follow_up, pre_roll_bytes, voiced)
    for chunk in chunks:
        outbox.put_audio(chunk)
    if end is not None:
        outbox.end(send=end)
    return outbox


def _reply(*messages, sends_before=0):
    return [(sends_before, m if isinstance(m, bytes) else json.dumps(m)) for m in messages]


def test_stream_turn_sends_turn_start_audio_then_end_utterance():
    outbox = _outbox(turn_id=4, chunks=[b"\x01\x01", b"\x02\x02"], end=True, follow_up=True,
                     pre_roll_bytes=2, voiced=0.32)
    connection = ScriptedConnection(
        _reply({"type": "turn_end", "turn_id": 4, "dropped": False}, sends_before=4)
        + _reply({"type": "response_complete"})
    )

    events = list(FridayClient(connection).stream_turn(outbox))

    assert events == [("turn_end", False)]
    assert json.loads(connection.sent[0]) == {
        "type": "turn_start", "turn_id": 4, "follow_up": True, "pre_roll_bytes": 2, "pre_roll_voiced_seconds": 0.32,
        "mic": "unknown", "limit": 300,
    }
    assert connection.sent[1:3] == [b"\x01\x01", b"\x02\x02"]
    assert json.loads(connection.sent[3]) == {"type": "end_utterance", "turn_id": 4}
    assert outbox.closed


def test_stream_turn_sends_turn_cancel_on_cancel():
    outbox = _outbox(turn_id=2, chunks=[b"\x01\x01"], end=False)
    connection = ScriptedConnection(
        _reply({"type": "turn_end", "turn_id": 2, "dropped": True}, sends_before=3)
        + _reply({"type": "response_complete"})
    )

    events = list(FridayClient(connection).stream_turn(outbox))

    assert events == [("turn_end", True)]
    assert json.loads(connection.sent[2]) == {"type": "turn_cancel", "turn_id": 2}


def test_stream_turn_yields_partials_and_reply_for_its_own_turn():
    outbox = _outbox(turn_id=5, chunks=[b"\x01\x01"])
    connection = ScriptedConnection(
        _reply(
            {"type": "partial_transcript", "turn_id": 5, "text": "hel"},
            {"type": "partial_transcript", "turn_id": 4, "text": "old"},
            {"type": "turn_end", "turn_id": 4, "dropped": True},
            {"type": "turn_end", "turn_id": 5, "dropped": False},
            {"type": "transcript", "text": "hello"},
            {"type": "response_text", "text": "First."},
            b"\x01",
            {"type": "resume"},
            {"type": "response_text", "text": "Second.", "sample_rate": 32000},
            b"\x02",
            {"type": "interrupt_confirmed"},
            {"type": "response_complete"},
            sends_before=2,
        )
    )

    events = list(FridayClient(connection).stream_turn(outbox))

    assert events == [
        ("partial", "hel"),
        ("turn_end", False),
        ("transcript", "hello"),
        ("response_text", "First."),
        ("sample_rate", 16000),
        ("audio", b"\x01"),
        ("resume", None),
        ("response_text", "Second."),
        ("sample_rate", 32000),
        ("audio", b"\x02"),
        ("interrupt_confirmed", None),
    ]


def test_stream_turn_sends_nothing_after_turn_end():
    outbox = _outbox(turn_id=1, chunks=[b"\x01\x01"])
    connection = ScriptedConnection(
        _reply({"type": "turn_end", "turn_id": 1, "dropped": False}, sends_before=2)
        + _reply({"type": "response_complete"})
    )

    list(FridayClient(connection).stream_turn(outbox))
    outbox.put_audio(b"\x02\x02")        # a late chunk from the mic
    outbox.end(send=True)                   # and the local fallback, too late

    assert connection.sent_after(0.2)[1:] == [b"\x01\x01"]


def test_stream_turn_yields_error_and_stops():
    connection = ScriptedConnection(_reply({"type": "error", "message": "boom"}, sends_before=1))
    outbox = _outbox()

    events = list(FridayClient(connection).stream_turn(outbox))

    assert events == [("error", "boom")]
    assert outbox.closed


def test_stream_turn_propagates_recv_timeout_and_stops_the_sender():
    outbox = _outbox()

    with pytest.raises(TimeoutError):
        list(FridayClient(TimingOutConnection()).stream_turn(outbox))
    assert outbox.closed


def test_stream_turn_sends_never_interleave_with_probes():
    class SlowConnection(ScriptedConnection):
        def __init__(self, responses):
            super().__init__(responses)
            self.active = 0
            self.overlapped = False

        def send(self, data):
            self.active += 1
            if self.active > 1:
                self.overlapped = True
            time.sleep(0.01)
            self.active -= 1
            super().send(data)

    outbox = _outbox(turn_id=1, chunks=[b"\x01\x01"] * 5, end=True)
    connection = SlowConnection(
        _reply({"type": "turn_end", "turn_id": 1, "dropped": False}, sends_before=12)
        + _reply({"type": "response_complete"})
    )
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
    list(client.stream_turn(outbox))
    probe.join()

    assert errors == []
    assert len(connection.sent) == 12  # turn_start, 5 chunks, end_utterance, 5 probes
    assert not connection.overlapped


def test_send_utterance_is_gone():
    assert not hasattr(FridayClient, "send_utterance")


def test_read_reply_yields_written_before_returning():
    text = "Hi.\n```py\nx\n```"
    connection = FakeConnection([
        json.dumps({"type": "response_text", "text": "Hi."}),
        json.dumps({"type": "response_complete", "written": text}),
    ])
    events = list(FridayClient(connection)._read_reply())
    assert events[-1] == ("written", text)


def test_read_reply_yields_tools_before_returning():
    connection = FakeConnection([
        json.dumps({"type": "response_text", "text": "Hi."}),
        json.dumps({"type": "response_complete", "written": "Hi.", "tools": ["checked the weather"]}),
    ])
    events = list(FridayClient(connection)._read_reply())
    assert ("tools", ["checked the weather"]) in events
    assert events.index(("tools", ["checked the weather"])) < len(events)


def test_read_reply_without_tools_yields_no_tools_event():
    connection = FakeConnection([json.dumps({"type": "response_complete", "written": "Hi.", "tools": []})])
    assert [e for e in FridayClient(connection)._read_reply() if e[0] == "tools"] == []


def test_read_reply_without_written_yields_nothing_extra():
    connection = FakeConnection([json.dumps({"type": "response_complete"})])
    assert list(FridayClient(connection)._read_reply()) == []


def test_text_turn_sends_message_and_yields_reply():
    connection = FakeConnection(
        [
            json.dumps({"type": "transcript", "text": "hello"}),
            json.dumps({"type": "response_text", "text": "Hi.", "sample_rate": 32000}),
            b"pcm",
            json.dumps({"type": "response_complete"}),
            json.dumps({"type": "transcript", "text": "never read"}),
        ]
    )
    events = list(FridayClient(connection).text_turn("hello"))
    assert json.loads(connection.sent[0]) == {"type": "text_turn", "text": "hello"}
    assert events == [
        ("transcript", "hello"),
        ("response_text", "Hi."),
        ("sample_rate", 32000),
        ("audio", b"pcm"),
    ]


def test_turn_start_includes_the_mic():
    outbox = _outbox(turn_id=6, chunks=[], end=True)
    connection = ScriptedConnection(_reply({"type": "turn_end", "turn_id": 6, "dropped": True}) + _reply({"type": "response_complete"}))

    list(FridayClient(connection).stream_turn(outbox, mic="Blue Yeti"))

    assert json.loads(connection.sent[0])["mic"] == "Blue Yeti"


def test_voice_id_message_is_yielded():
    outbox = _outbox(turn_id=7, chunks=[b"\x01\x01"])
    voice_id = {"type": "voice_id", "turn_id": 7, "reason": "scored", "name": "Rick", "score": 0.71,
                "second_name": None, "second_score": None, "mic": "Blue Yeti"}
    connection = ScriptedConnection(
        _reply(
            {"type": "turn_end", "turn_id": 7, "dropped": False},
            {"type": "response_text", "text": "Hi."},
            voice_id,
            {"type": "response_complete"},
            sends_before=2,
        )
    )

    events = list(FridayClient(connection).stream_turn(outbox))

    assert ("voice_id", voice_id) in events
    assert events.index(("voice_id", voice_id)) > events.index(("response_text", "Hi."))


def test_read_reply_passes_on_what_the_window_should_show():
    connection = FakeConnection([json.dumps({"type": "window", "qwen": "open"}),
                                 json.dumps({"type": "response_complete", "written": "Hi."})])
    assert list(FridayClient(connection)._read_reply()) == [("window", "open"), ("written", "Hi.")]


def test_read_reply_passes_on_a_mute():
    connection = FakeConnection([json.dumps({"type": "mute", "what": "mic", "muted": True}),
                                 json.dumps({"type": "response_complete"})])
    assert list(FridayClient(connection)._read_reply()) == [("mute", ("mic", True))]


def test_read_reply_passes_on_her_lights():
    told = {"type": "mind", "turn": 3, "mode": "thinking", "facts": 2}
    connection = FakeConnection([json.dumps(told), json.dumps({"type": "response_complete"})])
    assert list(FridayClient(connection)._read_reply()) == [("mind", told)]


def test_a_client_knows_its_connection_was_closed_by_the_backend():
    import time
    from websockets.sync.client import connect
    from websockets.sync.server import serve
    with serve(lambda ws: ws.recv(), "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = FridayClient(connect(f"ws://127.0.0.1:{server.socket.getsockname()[1]}"))
        assert not client.closed
        client.send_message({})  # the handler returns, and the server closes
        for _ in range(100):
            if client.closed:
                break
            time.sleep(0.02)
        assert client.closed
        server.shutdown()


def test_a_typed_turn_names_its_pictures():
    connection = FakeConnection([json.dumps({"type": "transcript", "text": "hello"}),
                                 json.dumps({"type": "files", "ids": ["a", "b", 3]}),
                                 json.dumps({"type": "files", "ids": "x"}),
                                 json.dumps({"type": "response_complete"})])
    events = list(FridayClient(connection).text_turn("hello", ["a", "b"]))
    assert json.loads(connection.sent[0]) == {"type": "text_turn", "text": "hello", "files": ["a", "b"]}
    assert events == [("transcript", "hello"), ("files", ["a", "b"])]


def test_a_sentence_to_read_is_passed_on_whole():
    import json

    import ws_client

    told = {"type": "reading", "note": "First:", "sentence": "One.", "done": 0, "of": 3}
    client = ws_client.FridayClient(FakeConnection([json.dumps(told), json.dumps({"type": "response_complete"})]))
    assert ("reading", told) in list(client._read_reply())


def test_read_reply_passes_on_a_wish_for_the_screen():
    connection = FakeConnection([json.dumps({"type": "screen", "ticket": "abcdefghijklmnop_-1234"}),
                                 json.dumps({"type": "screen"}),
                                 json.dumps({"type": "response_complete"})])
    assert list(FridayClient(connection)._read_reply()) == [("screen", "abcdefghijklmnop_-1234"), ("screen", None)]


@pytest.mark.parametrize("screens, said", [(True, "&screens=1"), (False, "")])
def test_only_a_tray_with_a_way_to_send_it_offers_the_screen(screens, said):
    seen = []
    connect_to_server("ws://h:8000/ws/session", open_ipv4=lambda *a: None, connector=lambda url, **kw: seen.append(url), screens=screens)
    assert seen[0].endswith("readings=1" + said)
