import threading

import numpy as np

from app import FridayApp, _create_icon_image, _ICON_COLORS


def _player_from(write):
    """A stand-in for audio.Player that hands each written piece to `write`."""

    class _Player:
        def start_sentence(self, index, sample_rate):
            pass

        def write(self, pcm):
            write(pcm)

        def wait_done(self, timeout):
            return True

        def close(self):
            pass

    return _Player


class FakeClient:
    def __init__(self, events):
        self._events = events
        self.sent_audio = None

    def send_utterance(self, audio_bytes, follow_up=False):
        self.sent_audio = audio_bytes
        self.follow_up = follow_up
        return iter(self._events)


class FailingClient:
    def send_utterance(self, audio_bytes, follow_up=False):
        raise OSError("connection refused")
        yield  # pragma: no cover - unreachable; makes this a generator function


class MalformedProtocolClient:
    def send_utterance(self, audio_bytes, follow_up=False):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")
        yield  # pragma: no cover - unreachable; makes this a generator function


class MissingKeyProtocolClient:
    def send_utterance(self, audio_bytes, follow_up=False):
        raise KeyError("type")
        yield  # pragma: no cover - unreachable; makes this a generator function


def _record_outcomes(monkeypatch, app):
    outcomes = []
    monkeypatch.setattr(
        app._listener, "mark_sending_finished",
        lambda answered=True: outcomes.append("answered" if answered else "unanswered"),
    )
    monkeypatch.setattr(app._listener, "mark_sending_failed", lambda: outcomes.append("failed"))
    return outcomes


def test_on_state_change_updates_icon_color():
    app = FridayApp(server_url="ws://test", wake_models=[])

    app._on_state_change("recording")

    expected = np.array(_create_icon_image(_ICON_COLORS["recording"]))
    actual = np.array(app._icon.icon)
    np.testing.assert_array_equal(actual, expected)


def test_send_and_report_plays_audio_and_resumes_listening(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient(
        [
            ("transcript", "hi"),
            ("response_text", "You said: hi"),
            ("audio", b"\x01"),
            ("audio", b"\x02"),
        ]
    )
    resumed = []
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: resumed.append(True))

    app._send_and_report(b"\x00\x00")

    assert played == [b"\x01", b"\x02"]
    assert app._client.sent_audio == b"\x00\x00"
    assert resumed == [True]


def test_send_and_report_does_not_play_audio_on_error(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("error", "boom")])
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    app._send_and_report(b"\x00\x00")

    assert played == []


def test_send_and_report_recovers_from_connection_error(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FailingClient()
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00")

    assert played == []
    assert app._client is None
    assert outcomes == ["failed"]


def test_send_and_report_recovers_from_malformed_protocol_response(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = MalformedProtocolClient()
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    app._send_and_report(b"\x00\x00")

    assert played == []
    assert app._client is None


def test_send_and_report_resumes_listening_when_playback_raises(monkeypatch):
    def _raising_play(chunk):
        raise RuntimeError("PortAudio error")

    monkeypatch.setattr("app.Player", _player_from(_raising_play))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient(
        [("transcript", "hi"), ("response_text", "You said: hi"), ("audio", b"\x01")]
    )
    resumed = []
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: resumed.append(True))

    try:
        app._send_and_report(b"\x00\x00")
    except RuntimeError:
        pass

    assert resumed == [True]


def test_send_and_report_recovers_from_missing_protocol_key(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = MissingKeyProtocolClient()
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    app._send_and_report(b"\x00\x00")

    assert played == []
    assert app._client is None


def test_listen_forever_retries_with_backoff_when_capture_fails(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    monkeypatch.setattr(app._listener, "process_chunk", lambda chunk: None)

    call_count = 0

    def _failing_listen_chunks(chunk_samples, sample_rate):
        nonlocal call_count
        call_count += 1
        raise OSError("no such device")
        yield  # pragma: no cover - unreachable; makes this a generator function

    monkeypatch.setattr("app.listen_chunks", _failing_listen_chunks)

    class _StopTest(Exception):
        pass

    sleeps = []

    def _fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 3:
            raise _StopTest()

    monkeypatch.setattr("app.time.sleep", _fake_sleep)

    try:
        app._listen_forever()
    except _StopTest:
        pass

    # Every attempt fails before yielding a single chunk (e.g. no device at
    # all), so backoff keeps doubling rather than resetting.
    assert sleeps == [1.0, 2.0, 4.0]
    assert call_count == 3


def test_on_utterance_ready_dispatches_to_background_thread(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    calls = []
    monkeypatch.setattr(app, "_send_and_report", lambda audio, follow_up: calls.append(audio))

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self._target = target
            self._args = args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(threading, "Thread", ImmediateThread)

    app._on_utterance_ready(b"\x00\x00", False)

    assert calls == [b"\x00\x00"]


def test_tray_menu_has_quit_that_stops_the_icon():
    app = FridayApp(server_url="ws://test", wake_models=[])
    stopped = []
    app._icon.stop = lambda: stopped.append(True)

    quit_items = [item for item in app._icon.menu.items if item.text == "Quit Friday"]
    assert len(quit_items) == 1
    quit_items[0](app._icon)

    assert stopped == [True]


def test_conversation_state_shows_green_icon():
    app = FridayApp(server_url="ws://test", wake_models=[])

    app._on_state_change("conversation")

    expected = np.array(_create_icon_image("green"))
    np.testing.assert_array_equal(np.array(app._icon.icon), expected)


def test_tray_menu_has_end_conversation():
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._listener.mark_sending_finished()
    assert app._listener.state == "conversation"

    items = [item for item in app._icon.menu.items if item.text == "End conversation"]
    assert len(items) == 1
    items[0](app._icon)

    assert app._listener.state == "listening"


def test_send_and_report_passes_follow_up_flag(monkeypatch):
    monkeypatch.setattr("app.Player", _player_from(lambda audio: None))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi")])

    app._send_and_report(b"\x00\x00", True)

    assert app._client.follow_up is True



class StreamClient:
    """Yields events until told otherwise; records whether it was closed."""

    def __init__(self, events):
        self._events = events
        self.closed = False

    def send_utterance(self, audio_bytes, follow_up=False):
        return iter(self._events)

    def close(self):
        self.closed = True


def test_playback_failure_discards_the_connection(monkeypatch):
    # sounddevice.PortAudioError is a plain Exception, not OSError. Unread
    # frames stay on the socket, so the connection must not be reused.
    def broken_play(chunk):
        raise RuntimeError("PortAudio: device unavailable")

    monkeypatch.setattr("app.Player", _player_from(broken_play))
    app = FridayApp(server_url="ws://test", wake_models=[])
    client = StreamClient([("transcript", "hi"), ("audio", b"\x00\x00"), ("audio", b"\x01\x01")])
    app._client = client

    app._send_and_report(b"\x00\x00")

    assert app._client is None
    assert client.closed
    assert app._listener.state in ("conversation", "listening")


class RecordingPlayer:
    instances = []

    def __init__(self):
        self.writes = []
        self.closed = False
        RecordingPlayer.instances.append(self)

    def start_sentence(self, index, sample_rate):
        self.rate = sample_rate

    def write(self, pcm):
        self.writes.append((pcm, self.rate))

    def wait_done(self, timeout):
        return True

    def close(self):
        self.closed = True


def test_app_plays_at_announced_rate(monkeypatch):
    RecordingPlayer.instances = []
    monkeypatch.setattr("app.Player", RecordingPlayer)
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient(
        [
            ("transcript", "hi"),
            ("response_text", "Hello."),
            ("sample_rate", 32000),
            ("audio", b"\x01\x00"),
            ("audio", b"\x02\x00"),
            ("response_text", "Again."),
            ("sample_rate", 16000),
            ("audio", b"\x03\x00"),
        ]
    )
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    app._send_and_report(b"\x00\x00")

    assert len(RecordingPlayer.instances) == 1
    player = RecordingPlayer.instances[0]
    assert player.writes == [(b"\x01\x00", 32000), (b"\x02\x00", 32000), (b"\x03\x00", 16000)]
    assert player.closed


def test_send_and_report_answer_opens_the_window(monkeypatch):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("response_text", "Hey."), ("audio", b"\x01")])
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00", follow_up=True)

    assert outcomes == ["answered"]


def test_send_and_report_blank_follow_up_is_unanswered(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "")])
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00", follow_up=True)

    assert outcomes == ["unanswered"]


def test_send_and_report_error_before_an_answer_is_a_failure(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("error", "boom")])
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00")

    assert outcomes == ["failed"]


def test_send_and_report_cut_off_before_an_answer_is_a_failure(monkeypatch):
    class CutOffClient:
        def send_utterance(self, audio_bytes, follow_up=False):
            yield ("transcript", "hi")
            raise OSError("connection reset")

        def close(self):
            pass

    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = CutOffClient()
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00")

    assert outcomes == ["failed"]


def test_send_and_report_survives_wait_done_raising(monkeypatch):
    class _StuckPlayer(RecordingPlayer):
        def wait_done(self, timeout):
            raise RuntimeError("audio output stalled")

    RecordingPlayer.instances = []
    monkeypatch.setattr("app.Player", _StuckPlayer)
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("response_text", "Hey."), ("sample_rate", 16000), ("audio", b"\x01\x00")])
    outcomes = _record_outcomes(monkeypatch, app)

    app._send_and_report(b"\x00\x00")

    assert outcomes == ["answered"]
    assert RecordingPlayer.instances[0].closed
