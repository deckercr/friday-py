# client/tests/test_feed.py
import json
import socket
import time

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from feed import LocalFeed, origin_of

ORIGIN = "http://mindforge.local:8000"


def make_feed(**kwargs):
    commands = []
    feed = LocalFeed(port=0, allowed_origin=ORIGIN, on_command=commands.append, **kwargs)
    assert feed.start()
    return feed, commands


def open_client(feed, origin=None):
    headers = {"Origin": origin} if origin else None
    return connect(f"ws://127.0.0.1:{feed.port}", additional_headers=headers, open_timeout=3)


def recv_json(client, timeout=3):
    return json.loads(client.recv(timeout=timeout))


@pytest.fixture
def feed():
    feed, commands = make_feed()
    feed.commands = commands
    yield feed
    feed.stop()


def wait_for(predicate, timeout=2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_new_client_gets_history_then_live_events(feed):
    feed.publish({"type": "user", "text": "hi"})
    feed.publish({"type": "reply", "text": "hello"})
    time.sleep(0.2)
    with open_client(feed) as client:
        history = recv_json(client)
        assert history["type"] == "history"
        assert [e["type"] for e in history["events"]] == ["user", "reply"]
        assert recv_json(client)["type"] == "state"
        assert recv_json(client)["type"] == "mic"
        feed.publish({"type": "reply", "text": "again"})
        assert recv_json(client) == {"type": "reply", "text": "again"}
    with open_client(feed) as second:
        events = recv_json(second)["events"]
        assert [e["type"] for e in events] == ["user", "reply", "reply"]


def test_state_is_not_history(feed):
    feed.set_state("thinking")
    feed.set_state("thinking")
    time.sleep(0.2)
    with open_client(feed) as client:
        assert recv_json(client) == {"type": "history", "events": []}
        assert recv_json(client) == {"type": "state", "state": "thinking"}


def test_history_is_capped():
    feed, _ = make_feed(history_limit=3)
    try:
        for i in range(5):
            feed.publish({"type": "reply", "text": str(i)})
        time.sleep(0.2)
        with open_client(feed) as client:
            assert [e["text"] for e in recv_json(client)["events"]] == ["2", "3", "4"]
    finally:
        feed.stop()


def test_feed_rejects_foreign_origin(feed):
    with open_client(feed, "http://evil.example") as client:
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=3)
        assert client.protocol.close_code == 1008
    for origin in ("http://MindForge.Local:8000", None):
        with open_client(feed, origin) as client:
            assert recv_json(client)["type"] == "history"


def test_say_reaches_on_command(feed):
    with open_client(feed) as client:
        recv_json(client)
        recv_json(client)
        recv_json(client)
        client.send(json.dumps({"type": "nonsense"}))
        client.send("not json")
        client.send(json.dumps({"type": "say", "text": "hi"}))
        assert wait_for(lambda: feed.commands)
        assert feed.commands == [{"type": "say", "text": "hi"}]
        client.send(json.dumps({"type": "end_conversation"}))
        assert wait_for(lambda: len(feed.commands) == 2)
        feed.publish({"type": "reply", "text": "still open"})
        assert recv_json(client)["text"] == "still open"


def test_broadcast_never_blocks_on_dead_client(feed):
    dead = open_client(feed)
    recv_json(dead)
    recv_json(dead)
    recv_json(dead)
    dead.socket.close()
    live = open_client(feed)
    recv_json(live)
    recv_json(live)
    recv_json(live)
    start = time.time()
    for i in range(100):
        feed.publish({"type": "reply", "text": str(i)})
    assert time.time() - start < 0.5
    texts = []
    while len(texts) < 100:
        texts.append(recv_json(live)["text"])
    assert texts[-1] == "99"
    live.close()


def test_feed_start_survives_port_in_use():
    with socket.socket() as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        feed = LocalFeed(port=blocker.getsockname()[1], allowed_origin=ORIGIN, on_command=lambda m: None)
        assert feed.start() is False


@pytest.mark.parametrize(
    "url, origin",
    [
        ("ws://mindForge.local:8000/ws/session", "http://mindforge.local:8000"),
        ("wss://Friday.Example:9443/x", "https://friday.example:9443"),
    ],
)
def test_origin_of(url, origin):
    assert origin_of(url) == origin


def test_has_clients_follows_connections(feed):
    assert feed.has_clients is False
    client = open_client(feed)
    assert wait_for(lambda: feed.has_clients)
    client.close()
    assert wait_for(lambda: not feed.has_clients)


def test_level_events_are_not_history(feed):
    feed.publish({"type": "level", "value": 0.4})
    feed.publish({"type": "user", "text": "hi"})
    client = open_client(feed)
    history = recv_json(client)
    assert history["type"] == "history"
    assert [e["type"] for e in history["events"]] == ["user"]
    client.close()


def test_new_window_gets_the_mic_state(feed):
    feed.set_state("muted")
    feed.set_mic(True)
    time.sleep(0.2)
    with open_client(feed) as client:
        assert recv_json(client)["type"] == "history"
        assert recv_json(client) == {"type": "state", "state": "muted"}
        assert recv_json(client) == {"type": "mic", "muted": True}
        feed.set_mic(False)
        assert recv_json(client) == {"type": "mic", "muted": False}


def test_mic_and_audio_events_are_not_history(feed):
    feed.set_mic(True)
    feed.publish({"type": "audio", "state": "done", "detail": ""})
    time.sleep(0.2)
    with open_client(feed) as client:
        assert recv_json(client) == {"type": "history", "events": []}


def test_mute_and_restart_commands_reach_the_app(feed):
    with open_client(feed) as client:
        client.send(json.dumps({"type": "mute", "on": True}))
        client.send(json.dumps({"type": "restart_audio"}))
        assert wait_for(lambda: len(feed.commands) == 2)
    assert feed.commands == [{"type": "mute", "on": True}, {"type": "restart_audio"}]


def test_set_speakers_volume_command_reaches_the_app(feed):
    with open_client(feed) as client:
        client.send(json.dumps({"type": "set_speakers_volume", "value": 40}))
        assert wait_for(lambda: len(feed.commands) == 1)
    assert feed.commands == [{"type": "set_speakers_volume", "value": 40}]


def test_set_mic_volume_command_reaches_the_app(feed):
    with open_client(feed) as client:
        client.send(json.dumps({"type": "set_mic_volume", "value": 40}))
        assert wait_for(lambda: len(feed.commands) == 1)
    assert feed.commands == [{"type": "set_mic_volume", "value": 40}]


def test_new_window_gets_mic_status(feed):
    feed.set_mic_status({"status": "unplugged", "device": "yeti"})
    time.sleep(0.2)
    with open_client(feed) as client:
        assert recv_json(client) == {"type": "history", "events": []}  # not history
        assert recv_json(client)["type"] == "state"
        assert recv_json(client)["type"] == "mic"
        assert recv_json(client) == {"type": "mic_status", "status": "unplugged", "device": "yeti"}
        feed.set_mic_status({"status": "working", "device": "yeti"})
        assert recv_json(client) == {"type": "mic_status", "status": "working", "device": "yeti"}


def test_set_mic_and_set_speakers_commands_reach_the_app(feed):
    with open_client(feed) as client:
        client.send(json.dumps({"type": "set_mic", "name": "a"}))
        client.send(json.dumps({"type": "set_speakers", "name": "b"}))
        assert wait_for(lambda: len(feed.commands) == 2)
    assert feed.commands == [{"type": "set_mic", "name": "a"}, {"type": "set_speakers", "name": "b"}]


def test_settings_open_follows_each_window(feed):
    first, second = open_client(feed), open_client(feed)
    assert feed.settings_open is False
    first.send(json.dumps({"type": "settings_open", "on": True}))
    assert wait_for(lambda: feed.settings_open)
    second.send(json.dumps({"type": "settings_open", "on": True}))
    first.send(json.dumps({"type": "settings_open", "on": False}))
    time.sleep(0.2)
    assert feed.settings_open is True  # the second window still has it open
    second.close()  # a window that goes away counts as closed
    assert wait_for(lambda: not feed.settings_open)
    first.send(json.dumps({"type": "settings_open", "on": "yes"}))  # only true opens it
    time.sleep(0.2)
    assert feed.settings_open is False
    first.close()
    assert feed.commands == []  # handled by the feed, not passed on


def test_feed_replays_last_speaker_on_connect(feed):
    first = {"type": "speaker", "name": "Rick", "score": 0.71, "reason": "scored"}
    feed.publish(first)
    feed.publish({"type": "speaker", "name": None, "score": None, "reason": "too_short"})
    time.sleep(0.2)
    with open_client(feed) as client:
        assert recv_json(client) == {"type": "history", "events": []}
        assert recv_json(client)["type"] == "state"
        assert recv_json(client)["type"] == "mic"
        assert recv_json(client) == first


def test_the_allowed_origin_can_move(feed):
    feed.set_allowed_origin("http://100.64.0.9:8000")
    with open_client(feed, "http://100.64.0.9:8000") as client:
        assert recv_json(client)["type"] == "history"
    with open_client(feed, ORIGIN) as client:
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=3)


def test_a_new_window_gets_the_latest_connection(feed):
    feed.publish({"type": "server", "via": "local"})
    feed.publish({"type": "server", "via": "remote"})
    time.sleep(0.2)
    with open_client(feed) as client:
        seen = [recv_json(client) for _ in range(4)]
    assert seen[0]["events"] == []
    assert seen[3] == {"type": "server", "via": "remote"}


def test_connection_commands_reach_on_command(feed):
    commands = [{"type": "server_mode", "mode": "auto"}, {"type": "server_save", "local": "a", "remote": "b"},
                {"type": "server_find", "which": "local"}]
    with open_client(feed) as client:
        for command in commands:
            client.send(json.dumps(command))
        assert wait_for(lambda: len(feed.commands) == 3)
    assert feed.commands == commands


def test_moving_the_origin_drops_pages_from_the_old_one(feed):
    with open_client(feed, ORIGIN) as page, open_client(feed, None) as local:
        for client in (page, local):
            for _ in range(3):
                recv_json(client)
        feed.set_allowed_origin("http://100.64.0.9:8000")
        with pytest.raises(ConnectionClosed):
            page.recv(timeout=3)
        feed.publish({"type": "reply", "text": "hi"})
        assert recv_json(local)["text"] == "hi"
