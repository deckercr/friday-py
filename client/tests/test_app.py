import threading
import types
import time
from types import SimpleNamespace

import numpy as np
import pystray
import pytest

from audio import MicStalled

from app import FridayApp, _create_icon_image, _ICON_COLORS
from screenshot import NoScreenshot
from turn_outbox import CANCEL, END, TurnOutbox


def _outbox_audio(outbox):
    """The audio a turn's outbox holds, up to its END or CANCEL."""
    audio = b""
    while True:
        item = outbox.get(timeout=0)
        if item is None or item is END or item is CANCEL:
            return audio
        audio += item


def _send(app, audio=b"\x00\x00", follow_up=False, turn_id=1):
    """A whole recording handed over at once, as a turn the listener has ended."""
    outbox = TurnOutbox(turn_id, follow_up, len(audio), 0.0)
    outbox.put_audio(audio)
    outbox.end(send=True)
    app._stream_and_report(outbox)
    return outbox


def _with_turn_end(events):
    """The backend ends the turn (kept) before its reply, unless the script says otherwise."""
    events = list(events)
    if any(isinstance(e, tuple) and e[0] == "turn_end" for e in events):
        return events
    return [("turn_end", False)] + events


def _player_from(write):
    """A stand-in for audio.Player that hands each written piece to `write`."""

    class _Player:
        def start_sentence(self, index, sample_rate):
            pass

        def write(self, pcm):
            write(pcm)

        def wait_done(self, timeout):
            return True

        def sentences_started(self):
            return 0

        def close(self):
            pass

    return _Player


class FakeClient:
    def __init__(self, events):
        self._events = events
        self.sent_audio = None

    def stream_turn(self, outbox, mic="unknown"):
        self.outbox = outbox
        self.sent_audio = _outbox_audio(outbox)
        self.follow_up = outbox.follow_up
        return iter(_with_turn_end(self._events))

    def send_message(self, message):
        pass


class FailingClient:
    def stream_turn(self, outbox, mic="unknown"):
        raise OSError("connection refused")
        yield  # pragma: no cover - unreachable; makes this a generator function


class MalformedProtocolClient:
    def stream_turn(self, outbox, mic="unknown"):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")
        yield  # pragma: no cover - unreachable; makes this a generator function


class MissingKeyProtocolClient:
    def stream_turn(self, outbox, mic="unknown"):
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


def test_stream_and_report_plays_audio_and_resumes_listening(monkeypatch):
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

    _send(app)

    assert played == [b"\x01", b"\x02"]
    assert app._client.sent_audio == b"\x00\x00"
    assert resumed == [True]


def test_stream_and_report_does_not_play_audio_on_error(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("error", "boom")])
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    _send(app)

    assert played == []


def test_stream_and_report_recovers_from_connection_error(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FailingClient()
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app)

    assert played == []
    assert app._client is None
    assert outcomes == ["failed"]


def test_stream_and_report_recovers_from_malformed_protocol_response(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = MalformedProtocolClient()
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    _send(app)

    assert played == []
    assert app._client is None


def test_stream_and_report_resumes_listening_when_playback_raises(monkeypatch):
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
        _send(app)
    except RuntimeError:
        pass

    assert resumed == [True]


def test_stream_and_report_recovers_from_missing_protocol_key(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: played.append(chunk)))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = MissingKeyProtocolClient()
    monkeypatch.setattr(app._listener, "mark_sending_finished", lambda: None)

    _send(app)

    assert played == []
    assert app._client is None


def _run_listen_forever(app, monkeypatch, listen_chunks, stop_after_sleeps=None, stop_after_calls=None):
    class _StopTest(BaseException):
        pass

    sleeps = []
    calls = []

    def _listen(chunk_samples, sample_rate):
        calls.append(1)
        if stop_after_calls is not None and len(calls) > stop_after_calls:
            raise _StopTest()
        return listen_chunks()

    def _fake_sleep(seconds):
        sleeps.append(seconds)
        if stop_after_sleeps is not None and len(sleeps) >= stop_after_sleeps:
            raise _StopTest()

    monkeypatch.setattr("app.listen_chunks", _listen)
    monkeypatch.setattr("app.time.sleep", _fake_sleep)
    try:
        app._listen_forever()
    except _StopTest:
        pass
    return sleeps, len(calls)


def test_helper_that_fails_to_start_is_retried_with_backoff(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])

    def _failing():
        raise OSError("no such device")
        yield  # pragma: no cover

    sleeps, _ = _run_listen_forever(app, monkeypatch, _failing, stop_after_sleeps=4)

    assert sleeps == [0.5, 1.0, 2.0, 2.0]


def test_listen_forever_reopens_at_once_after_a_stall(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    events = []
    app.on_mic_event = events.append
    monkeypatch.setattr(app._listener, "process_chunk", lambda chunk: None)

    def _one_chunk_then_stall():
        yield b"\x00\x00"
        yield b"\x00\x00"
        raise MicStalled("no audio")

    sleeps, calls = _run_listen_forever(app, monkeypatch, _one_chunk_then_stall, stop_after_calls=2)

    assert sleeps == []
    assert calls == 3  # two opens ran, the third was the stop
    # reported once per change, never per chunk
    assert events == ["chunk", "stalled", "chunk", "stalled"]


def test_turn_start_dispatches_to_background_thread(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    calls = []
    monkeypatch.setattr(app, "_stream_and_report", lambda outbox: calls.append(outbox))

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self._target = target
            self._args = args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(threading, "Thread", ImmediateThread)

    app._on_turn_start(1, False, b"\x00\x00", 0.0)

    assert [outbox.turn_id for outbox in calls] == [1]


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


def test_stream_and_report_passes_follow_up_flag(monkeypatch):
    monkeypatch.setattr("app.Player", _player_from(lambda audio: None))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi")])

    _send(app, follow_up=True)

    assert app._client.follow_up is True



class StreamClient:
    """Yields events until told otherwise; records whether it was closed."""

    def __init__(self, events):
        self._events = events
        self.closed = False

    def stream_turn(self, outbox, mic="unknown"):
        return iter(_with_turn_end(self._events))

    def send_message(self, message):
        pass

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

    _send(app)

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

    def sentences_started(self):
        return 0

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

    _send(app)

    assert len(RecordingPlayer.instances) == 1
    player = RecordingPlayer.instances[0]
    assert player.writes == [(b"\x01\x00", 32000), (b"\x02\x00", 32000), (b"\x03\x00", 16000)]
    assert player.closed


def test_stream_and_report_answer_opens_the_window(monkeypatch):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("response_text", "Hey."), ("audio", b"\x01")])
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app, follow_up=True)

    assert outcomes == ["answered"]


def test_stream_and_report_blank_follow_up_is_unanswered(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "")])
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app, follow_up=True)

    assert outcomes == ["unanswered"]


def test_stream_and_report_error_before_an_answer_is_a_failure(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("transcript", "hi"), ("error", "boom")])
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app)

    assert outcomes == ["failed"]


def test_stream_and_report_cut_off_before_an_answer_is_a_failure(monkeypatch):
    class CutOffClient:
        def stream_turn(self, outbox, mic="unknown"):
            yield ("turn_end", False)
            yield ("transcript", "hi")
            raise OSError("connection reset")

        def close(self):
            pass

    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = CutOffClient()
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app)

    assert outcomes == ["failed"]


def test_stream_and_report_survives_wait_done_raising(monkeypatch):
    class _StuckPlayer(RecordingPlayer):
        def wait_done(self, timeout):
            raise RuntimeError("audio output stalled")

    RecordingPlayer.instances = []
    monkeypatch.setattr("app.Player", _StuckPlayer)
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FakeClient([("response_text", "Hey."), ("sample_rate", 16000), ("audio", b"\x01\x00")])
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app)

    assert outcomes == ["answered"]
    assert RecordingPlayer.instances[0].closed


# --- barge-in while she speaks ------------------------------------------------

import base64
import json as _json
import queue as _queue


class FakeListener:
    turn_limit = 300.0
    barge_in_called = False
    barge_in_waits = False
    room = types.SimpleNamespace(level=None)

    def __init__(self, cancel_result=True):
        self.calls = []
        self.cancel_result = cancel_result

    def set_playing(self, playing):
        self.calls.append(("set_playing", playing))

    def set_draining(self, draining):
        self.calls.append(("set_draining", draining))

    def cancel_barge_in(self, barge_in_id=None):
        self.calls.append("cancel")
        return self.cancel_result

    def confirm_barge_in(self):
        self.calls.append("confirm")

    def mark_sending_finished(self, answered=True):
        self.calls.append(("finished", answered))

    def mark_sending_failed(self):
        self.calls.append("failed")

    def turn_ended(self, turn_id, dropped):
        self.calls.append(("turn_ended", turn_id, dropped))


class BargePlayer:
    """Counts a sentence as started once any of its audio is written; stays
    'playing' until `finished` is set (immediately, by default)."""

    def __init__(self, finished=True):
        self.writes = []
        self.history = []
        self.paused = False
        self.started = 0
        self._current_started = True
        self.finished = threading.Event()
        if finished:
            self.finished.set()
        self.closed = False

    def start_sentence(self, index, sample_rate):
        self._current_started = False

    def write(self, pcm):
        self.writes.append(pcm)
        if not self._current_started:
            self._current_started = True
            self.started += 1

    def pause(self):
        self.paused = True
        self.history.append("pause")

    def resume(self):
        if self.paused:  # resuming a player that isn't paused changes nothing
            self.history.append("resume")
        self.paused = False

    def drop(self):
        self.history.append("drop")
        started, self.started = self.started, 0
        return started

    def wait_done(self, timeout):
        if timeout is None:
            assert not self.paused, "waiting on a paused player would hang"
            return True
        return self.finished.is_set() and not self.paused

    def sentences_started(self):
        return self.started

    def close(self):
        self.closed = True


class ScriptedClient:
    """Each stream_turn plays one script: tuples are yielded as events,
    callables are run in place (to act mid-reply), and an Event blocks."""

    def __init__(self, *scripts, fail_probe=False):
        self._scripts = list(scripts)
        self.utterances = []
        self.sent = []
        self.control = _queue.Queue()
        self.fail_probe = fail_probe
        self.closed = False

    def stream_turn(self, outbox, mic="unknown"):
        self.utterances.append(_outbox_audio(outbox))
        self.sent.append({"type": "turn_start", "turn_id": outbox.turn_id})
        script = _with_turn_end(self._scripts.pop(0))

        def events():
            for step in script:
                if isinstance(step, threading.Event):
                    step.wait(5)
                elif callable(step):
                    step()
                else:
                    yield step

        return events()

    def send_message(self, message):
        if self.fail_probe and message["type"] == "maybe_interrupt":
            raise OSError("connection reset")
        self.sent.append(message)

    def receive_control(self, timeout):
        try:
            return self.control.get(timeout=timeout)
        except _queue.Empty:
            return None

    def close(self):
        self.closed = True

    def played(self):
        return [m for m in self.sent if m["type"] == "played"]


def _barge_app(monkeypatch, client, player=None, listener=None):
    player = player or BargePlayer()
    monkeypatch.setattr("app.Player", lambda: player)
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._listener = listener or FakeListener()
    app._client = client
    return app, player, app._listener


def _barge_in(app, probe=b"\x05\x00"):
    def step():
        app._on_barge_in()
        app._on_probe_ready(probe)
    return step


def _run_in_thread(target, *args):
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def _wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        time.sleep(0.005)


def test_resume_continues_playback(monkeypatch):
    client = ScriptedClient([])
    app, player, listener = _barge_app(monkeypatch, client)
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
    ]]
    client._scripts[0].append(_barge_in(app, b"\x05\x00"))
    client._scripts[0] += [("resume", None), ("audio", b"\x02")]

    _send(app)

    assert player.history == ["pause", "resume"]
    assert player.writes == [b"\x01", b"\x02"]
    assert "cancel" in listener.calls
    probe = [m for m in client.sent if m["type"] == "maybe_interrupt"]
    assert probe == [{"type": "maybe_interrupt", "audio": base64.b64encode(b"\x05\x00").decode(),
                      "limit": 300, "called": False}]
    assert client.played() == [{"type": "played", "sentences": 1, "complete": True}]
    assert listener.calls[-1] == ("finished", True)


def test_confirmed_drops_audio_reports_played_and_drains(monkeypatch):
    client = ScriptedClient([])
    app, player, listener = _barge_app(monkeypatch, client)
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app),
        ("interrupt_confirmed", None),
        # Anything still in flight before response_complete is not played.
        ("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02"),
    ]]

    _send(app)

    assert player.writes == [b"\x01"]
    assert "drop" in player.history
    assert client.played() == [{"type": "played", "sentences": 1, "complete": False}]
    assert "confirm" in listener.calls
    assert ("set_playing", False) in listener.calls
    assert player.closed


def test_old_turn_does_not_reset_listener_after_confirmed_interrupt(monkeypatch):
    client = ScriptedClient([])
    app, _, listener = _barge_app(monkeypatch, client)
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), ("interrupt_confirmed", None),
    ]]

    _send(app)

    assert not any(call == "failed" or (isinstance(call, tuple) and call[0] == "finished") for call in listener.calls)


def test_normal_reply_reports_complete_played(monkeypatch):
    client = ScriptedClient([
        ("transcript", "hi"),
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        ("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02"),
    ])
    app, _, listener = _barge_app(monkeypatch, client)

    _send(app)

    assert client.played() == [{"type": "played", "sentences": 2, "complete": True}]
    playing = [call for call in listener.calls if isinstance(call, tuple) and call[0] == "set_playing"]
    assert playing[0] == ("set_playing", True) and playing[-1] == ("set_playing", False)
    assert listener.calls[-1] == ("finished", True)


def test_new_utterance_waits_for_drain(monkeypatch):
    release = threading.Event()
    client = ScriptedClient(
        [("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"), release],
        [("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02")],
    )
    app, _, _ = _barge_app(monkeypatch, client)

    first = _run_in_thread(_send, app, b"first")
    _wait_for(lambda: client.utterances == [b"first"])
    second = _run_in_thread(_send, app, b"second", False, 2)
    time.sleep(0.1)
    assert client.utterances == [b"first"]   # still draining the first reply

    release.set()
    first.join(2)
    second.join(2)
    assert client.utterances == [b"first", b"second"]
    # The first reply's report went out before the second utterance.
    assert client.played()[0]["sentences"] == 1


def test_barge_in_after_response_complete_is_still_handled(monkeypatch):
    # The reply's audio arrives far faster than it plays, so the user usually
    # talks over her after response_complete.
    client = ScriptedClient([("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    player = BargePlayer(finished=False)
    app, _, listener = _barge_app(monkeypatch, client, player=player)

    reply = _run_in_thread(_send, app)
    _wait_for(lambda: ("set_playing", True) in listener.calls)
    app._on_barge_in()
    app._on_probe_ready(b"\x05\x00")
    client.control.put("interrupt_confirmed")
    reply.join(2)

    assert not reply.is_alive()
    assert client.played() == [{"type": "played", "sentences": 1, "complete": False}]
    assert not any(isinstance(call, tuple) and call[0] == "finished" for call in listener.calls)


def test_reply_waits_for_playback_after_response_complete(monkeypatch):
    client = ScriptedClient([("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    player = BargePlayer(finished=False)
    app, _, listener = _barge_app(monkeypatch, client, player=player)

    reply = _run_in_thread(_send, app)
    time.sleep(0.2)
    assert reply.is_alive() and client.played() == []

    player.finished.set()
    reply.join(2)
    assert client.played() == [{"type": "played", "sentences": 1, "complete": True}]
    assert listener.calls[-1] == ("finished", True)


def test_unanswered_probe_resumes_after_timeout(monkeypatch):
    import app as app_module

    assert app_module.PROBE_ANSWER_TIMEOUT_SECONDS == 3.0
    client = ScriptedClient([("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    player = BargePlayer(finished=False)
    app, _, listener = _barge_app(monkeypatch, client, player=player)
    app._probe_timeout = 0.05

    reply = _run_in_thread(_send, app)
    _wait_for(lambda: ("set_playing", True) in listener.calls)
    app._on_barge_in()
    app._on_probe_ready(b"\x05\x00")
    _wait_for(lambda: player.history == ["pause", "resume"])
    assert "cancel" in listener.calls

    player.finished.set()
    reply.join(2)
    assert client.played() == [{"type": "played", "sentences": 1, "complete": True}]


def test_probe_that_cannot_be_sent_resumes_at_once(monkeypatch):
    client = ScriptedClient([], fail_probe=True)
    app, player, listener = _barge_app(monkeypatch, client)
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), ("audio", b"\x02"),
    ]]

    _send(app)

    assert player.history == ["pause", "resume"]
    assert player.writes == [b"\x01", b"\x02"]


def test_resume_after_the_barge_in_recording_was_sent_stops_her(monkeypatch):
    # The user's words already went out as the next turn before the backend
    # answered the probe: she stops, and the next turn answers them.
    client = ScriptedClient([])
    listener = FakeListener(cancel_result=False)
    app, player, listener = _barge_app(monkeypatch, client, listener=listener)
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), ("resume", None), ("audio", b"\x02"),
    ]]

    _send(app)

    assert player.writes == [b"\x01"]
    assert "drop" in player.history
    assert client.played() == [{"type": "played", "sentences": 1, "complete": False}]
    assert not any(isinstance(call, tuple) and call[0] == "finished" for call in listener.calls)


def test_disconnect_while_paused_for_a_probe_does_not_hang(monkeypatch):
    class DroppingClient(ScriptedClient):
        def stream_turn(self, outbox, mic="unknown"):
            yield from super().stream_turn(outbox)
            raise OSError("connection reset")

    client = DroppingClient([])
    app, player, listener = _barge_app(monkeypatch, client)
    client._scripts = [[("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"), _barge_in(app)]]

    _send(app)

    assert player.history == ["pause", "resume"]
    assert app._client is None
    assert listener.calls[-1] == ("finished", True)  # she had answered before the drop


def test_speaker_stall_after_the_stream_keeps_the_connection(monkeypatch):
    class StallingPlayer(BargePlayer):
        def wait_done(self, timeout):
            raise RuntimeError("audio output stalled")

    client = ScriptedClient([("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    app, _, listener = _barge_app(monkeypatch, client, player=StallingPlayer())

    _send(app)

    assert app._client is client
    # The speaker failed, so nobody can say she was heard to the end.
    assert client.played() == [{"type": "played", "sentences": 1, "complete": False}]
    assert listener.calls[-1] == ("finished", True)


def test_barge_in_end_to_end_with_the_real_listener(monkeypatch):
    client = ScriptedClient([("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    player = BargePlayer(finished=False)
    monkeypatch.setattr("app.Player", lambda: player)
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = client
    listener = app._listener
    delivered = []
    starts = {}
    listener._on_turn_start = lambda turn_id, follow_up, pre_roll, voiced: starts.update({turn_id: follow_up})
    listener._on_turn_audio = lambda turn_id, chunk: None
    listener._on_turn_end_local = lambda turn_id, send: send and delivered.append(starts[turn_id])
    listener.mark_sending_finished()            # conversation mode
    loud = np.full(1280, 1000, dtype=np.int16).tobytes()
    quiet = bytes(2560)
    for _ in range(12):                         # a follow-up turn goes out
        listener.process_chunk(loud)
    for _ in range(51):                         # the tray's own 4.0 s fallback ends it
        listener.process_chunk(quiet)
    assert listener.state == "sending" and delivered == [True]

    reply = _run_in_thread(_send, app)
    _wait_for(lambda: listener._playing)
    for _ in range(13):                         # talk over her: 4-chunk onset, then 1.0 s for the probe
        listener.process_chunk(loud)
    assert not player.paused and listener.state == "recording"  # she talks on until the answer
    assert [m["type"] for m in client.sent] == ["turn_start", "maybe_interrupt"]
    client.control.put("interrupt_confirmed")
    reply.join(2)
    assert not reply.is_alive()
    assert client.played() == [{"type": "played", "sentences": 1, "complete": False}]

    for _ in range(51):                         # her interrupter's words end like a follow-up
        listener.process_chunk(quiet)
    assert delivered == [True, True]
    assert listener.state == "sending"


def test_with_other_sound_in_the_room_she_talks_on_until_the_voice_is_known(monkeypatch):
    listener = FakeListener()
    listener.barge_in_waits = True
    app, client, player, listener = _idle_app(monkeypatch, listener=listener)
    app._on_barge_in()
    app._settle_barge_in("resume")
    assert "pause" not in player.history and "drop" not in player.history
    app._on_barge_in()
    app._settle_barge_in("interrupt_confirmed")
    assert "pause" not in player.history and "drop" in player.history
    assert "confirm" in listener.calls


# --- fix round 1 ---------------------------------------------------------------


def _idle_app(monkeypatch, listener=None, timeout=3.0):
    """An app with a reply 'playing' and no turn thread, for driving the
    barge-in handlers directly."""
    client = ScriptedClient()
    app, player, listener = _barge_app(monkeypatch, client, listener=listener)
    app._player = player
    app._probe_timeout = timeout
    return app, client, player, listener


def test_stale_probe_timer_does_not_cancel_a_newer_barge_in(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch, timeout=0.15)
    app._on_barge_in()                     # a noise
    app._on_probe_ready(b"\x05\x00")
    app._settle_barge_in("resume")         # answered: she carries on
    assert player.history == ["pause", "resume"]
    app._on_barge_in()                     # the user really talks; probe not out yet
    time.sleep(0.3)                        # the first probe's timer would have fired
    assert app._barge == "pending"
    assert player.paused
    assert listener.calls.count("cancel") == 1


def test_late_confirm_after_timeout_stops_her(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch, timeout=0.05)
    player.started = 2
    app._on_barge_in()
    app._on_probe_ready(b"\x05\x00")
    _wait_for(lambda: player.history == ["pause", "resume"])
    app._settle_barge_in("interrupt_confirmed")  # the slow answer finally lands
    assert player.history[-1] == "drop"
    assert client.played() == [{"type": "played", "sentences": 2, "complete": False}]
    assert "confirm" in listener.calls
    assert ("set_playing", False) in listener.calls


def test_late_resume_after_timeout_does_not_settle_a_newer_barge_in(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch, timeout=0.05)
    app._on_barge_in()
    app._on_probe_ready(b"\x05\x00")
    _wait_for(lambda: player.history == ["pause", "resume"])
    app._on_barge_in()                     # a new barge-in, still waiting for its probe
    app._settle_barge_in("resume")         # the first probe's late answer
    assert app._barge == "pending" and player.paused
    assert listener.calls.count("cancel") == 1


def test_exit_while_a_timeout_settle_is_in_progress_does_not_hang(monkeypatch):
    # The timer thread is inside cancel_barge_in (blocked on the listener)
    # when the reply thread exits on a disconnect: the player must not be left
    # paused, or wait_done(None) would never return.
    blocked = threading.Event()
    release = threading.Event()

    class BlockingListener(FakeListener):
        def cancel_barge_in(self, barge_in_id=None):
            blocked.set()
            release.wait(5)
            return super().cancel_barge_in(barge_in_id)

    class DroppingClient(ScriptedClient):
        def stream_turn(self, outbox, mic="unknown"):
            yield from super().stream_turn(outbox)
            raise OSError("connection reset")

    client = DroppingClient([])
    app, player, listener = _barge_app(monkeypatch, client, listener=BlockingListener())
    app._probe_timeout = 60

    def timer_fires():
        _run_in_thread(app._settle_barge_in, "resume", app._barge_seq)
        blocked.wait(2)

    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), timer_fires,
    ]]
    reply = _run_in_thread(_send, app)
    reply.join(2)
    release.set()
    assert not reply.is_alive(), "reply thread hung on a paused player"
    assert not player.paused


def test_settle_and_a_new_onset_cannot_cancel_the_new_barge_in(monkeypatch):
    # Race: the "resume" for barge-in 1 is being applied when the mic thread
    # starts barge-in 2. Barge-in 2 must survive.
    from wake_listener import WakeWordListener

    loud = np.full(1280, 1000, dtype=np.int16).tobytes()
    quiet = bytes(2560)
    client = ScriptedClient()
    app, player, _ = _barge_app(monkeypatch, client)
    listener = WakeWordListener(
        wake_models=[],
        on_turn_start=lambda turn_id, follow_up, pre_roll, voiced: None,
        on_turn_audio=lambda turn_id, chunk: None,
        on_turn_end_local=lambda turn_id, send: None,
        on_barge_in=app._on_barge_in,
        on_probe_ready=app._on_probe_ready,
        min_utterance_seconds=5.0,
        silence_hangover_seconds=0.24,
    )
    app._listener = listener
    app._player = player
    listener.mark_sending_finished()
    listener._set_state("sending")
    listener.set_playing(True)
    for _ in range(13):                    # barge-in 1 and its probe
        listener.process_chunk(loud)
    for _ in range(3):                     # too short: dropped, still unsettled
        listener.process_chunk(quiet)
    assert listener.state == "sending" and app._barge == "pending"

    real_cancel = listener.cancel_barge_in

    def cancel_after_a_new_onset(barge_in_id=None):
        for _ in range(4):                 # the mic thread wins the race
            listener.process_chunk(loud)
        return real_cancel(barge_in_id)

    listener.cancel_barge_in = cancel_after_a_new_onset
    app._settle_barge_in("resume")

    assert listener.state == "recording"
    assert app._barge == "pending"


def test_normal_end_reports_sentences_that_started_playing(monkeypatch):
    client = ScriptedClient([
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        ("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02"),
    ])

    class ShortPlayer(BargePlayer):
        def sentences_started(self):
            return 1

    app, _, _ = _barge_app(monkeypatch, client, player=ShortPlayer())

    _send(app)

    assert client.played() == [{"type": "played", "sentences": 1, "complete": True}]


def test_resume_after_sent_with_the_real_listener_keeps_it_sending(monkeypatch):
    from wake_listener import WakeWordListener

    loud = np.full(1280, 1000, dtype=np.int16).tobytes()
    quiet = bytes(2560)
    app, client, player, _ = _idle_app(monkeypatch)
    listener = WakeWordListener(
        wake_models=[],
        on_turn_start=lambda turn_id, follow_up, pre_roll, voiced: None,
        on_turn_audio=lambda turn_id, chunk: None,
        on_turn_end_local=lambda turn_id, send: None,
        on_barge_in=app._on_barge_in,
        on_probe_ready=app._on_probe_ready,
        silence_hangover_seconds=0.24,
    )
    app._listener = listener
    listener._set_state("sending")
    listener.set_playing(True)
    for _ in range(15):                    # barge-in, probe, real speech
        listener.process_chunk(loud)
    for _ in range(3):                     # finished: sent as the next turn
        listener.process_chunk(quiet)
    app._settle_barge_in("resume")         # the probe's answer arrives late

    assert "drop" in player.history
    assert listener.state == "sending"


def test_backend_confirm_still_stops_her_if_a_new_onset_lands_meanwhile(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch)
    app._on_barge_in()
    app._on_probe_ready(b"\x05\x00")

    class OnsetDuringSettle:
        def cancel(self):
            app._on_barge_in()             # the mic thread starts a new barge-in here

    app._probe_timer.cancel()
    app._probe_timer = OnsetDuringSettle()
    app._settle_barge_in("interrupt_confirmed")

    assert app._barge == "confirmed"
    assert player.history[-1] == "drop"
    assert client.played() == [{"type": "played", "sentences": 0, "complete": False}]
    assert "confirm" in listener.calls


def test_late_confirm_for_the_previous_reply_does_not_stop_the_next(monkeypatch):
    # Reply A's probe times out and A finishes before the backend's answer
    # arrives; the answer is then the first thing on the socket for reply B.
    players = []

    def make_player():
        player = BargePlayer()
        players.append(player)
        return player

    monkeypatch.setattr("app.Player", make_player)
    client = ScriptedClient(
        [("response_text", "A one."), ("sample_rate", 16000), ("audio", b"\x01")],
        [("interrupt_confirmed", None), ("turn_end", False), ("transcript", "next"),
         ("response_text", "B one."), ("sample_rate", 16000), ("audio", b"\x02")],
    )
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._listener = FakeListener()
    app._client = client
    app._probe_timeout = 0.05

    def probe_times_out():
        app._on_barge_in()
        app._on_probe_ready(b"\x05\x00")
        _wait_for(lambda: app._barge is None)

    client._scripts[0].append(probe_times_out)
    _send(app)
    assert app._late_answers == 1
    _send(app)

    assert "drop" not in players[1].history
    assert players[1].writes == [b"\x02"]
    assert client.played() == [
        {"type": "played", "sentences": 1, "complete": True},
        {"type": "played", "sentences": 1, "complete": True},
    ]
    assert app._listener.calls[-1] == ("finished", True)


def test_reply_with_nothing_spoken_still_reports_played(monkeypatch):
    # A code-only reply has no spoken sentences; the report lets the backend
    # file it now rather than at the next utterance.
    client = ScriptedClient([("transcript", "show me the code")])
    app, _, _ = _barge_app(monkeypatch, client)

    _send(app)

    assert client.played() == [{"type": "played", "sentences": 0, "complete": True}]


# --- streamed turns ------------------------------------------------------------


def _wait_for_turn_threads(app):
    _wait_for(lambda: not app._outboxes)


def test_streamed_turn_plays_the_reply(monkeypatch):
    client = ScriptedClient([
        ("turn_end", False), ("transcript", "hi"),
        ("response_text", "Hey."), ("sample_rate", 16000), ("audio", b"\x01"),
    ])
    app, player, listener = _barge_app(monkeypatch, client)

    with app._reply_lock:                  # the whole recording is in before it goes out
        app._on_turn_start(1, False, b"\x00\x00", 0.0)
        app._on_turn_audio(1, b"\x03\x00")
        app._on_turn_end_local(1, True)
    _wait_for_turn_threads(app)

    assert client.utterances == [b"\x00\x00\x03\x00"]
    assert player.writes == [b"\x01"]
    assert client.played() == [{"type": "played", "sentences": 1, "complete": True}]
    assert listener.calls[0] == ("turn_ended", 1, False)
    assert listener.calls[-1] == ("finished", True)


def test_dropped_turn_while_recording_skips_mark_sending(monkeypatch):
    client = ScriptedClient([("turn_end", True)])
    app, _, listener = _barge_app(monkeypatch, client)

    outbox = TurnOutbox(1, False, 2, 0.0)   # the listener is still recording it
    outbox.put_audio(b"\x00\x00")
    app._run_turn(outbox)

    assert listener.calls == [("turn_ended", 1, True)]
    assert client.played() == []
    assert app._client is client


def test_dropped_turn_the_listener_already_sent_goes_back_to_listening(monkeypatch):
    client = ScriptedClient([("turn_end", True)])
    app, _, listener = _barge_app(monkeypatch, client)

    _send(app)                              # listener ended it locally with send=True

    assert listener.calls == [("turn_ended", 1, True), ("finished", False)]
    assert app._client is client


def test_partial_is_printed(monkeypatch, capsys):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._listener = FakeListener()
    app._client = FakeClient([("partial", "hel"), ("turn_end", True)])

    _send(app)

    assert "Hearing: hel" in capsys.readouterr().out


def test_cancelled_before_start_sends_nothing(monkeypatch):
    client = ScriptedClient([("turn_end", True)])
    app, _, listener = _barge_app(monkeypatch, client)

    with app._reply_lock:                  # a reply is still playing
        app._on_turn_start(1, True, b"\x00\x00", 0.0)
        app._on_turn_end_local(1, False)
    _wait_for_turn_threads(app)

    assert client.utterances == []
    assert listener.calls == []


def test_next_turn_audio_waits_for_the_reply(monkeypatch):
    release = threading.Event()
    client = ScriptedClient(
        [("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"), release],
        [("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02")],
    )
    app, _, _ = _barge_app(monkeypatch, client)

    app._on_turn_start(1, False, b"first", 0.0)
    app._on_turn_end_local(1, True)
    _wait_for(lambda: len(client.utterances) == 1)
    app._on_turn_start(2, True, b"pre", 0.24)   # talks again while the reply holds the lock
    app._on_turn_audio(2, b"live")
    app._on_turn_end_local(2, True)
    time.sleep(0.1)
    assert len(client.utterances) == 1

    release.set()
    _wait_for_turn_threads(app)
    assert client.utterances == [b"first", b"prelive"]
    kinds = [m["type"] for m in client.sent]
    assert kinds == ["turn_start", "played", "turn_start", "played"]


def test_connection_failure_before_turn_end_discards_outboxes(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FailingClient()
    outcomes = _record_outcomes(monkeypatch, app)
    current = TurnOutbox(1, False, 0, 0.0)
    orphan = TurnOutbox(2, True, 0, 0.0)       # a recording the failure abandons
    app._outboxes = {1: current, 2: orphan}

    app._stream_and_report(current)

    assert outcomes == ["failed"]
    assert app._client is None
    assert current.closed
    assert orphan.cancelled_before_start()
    assert 1 not in app._outboxes


def test_failure_on_a_cancelled_turn_leaves_the_next_turn_alone(monkeypatch):
    # The tray cancelled turn 1 mid-stream and is recording turn 2 when turn
    # 1's connection fails: turn 2 must still go out.
    app = FridayApp(server_url="ws://test", wake_models=[])
    app._client = FailingClient()
    outcomes = _record_outcomes(monkeypatch, app)
    cancelled = TurnOutbox(1, False, 0, 0.0)
    cancelled.end(send=False)
    cancelled.get(timeout=0)                   # it was already on its way
    following = TurnOutbox(2, True, 0, 0.0)
    following.put_audio(b"\x01\x00")
    app._outboxes = {1: cancelled, 2: following}

    app._stream_and_report(cancelled)

    assert outcomes == []
    assert app._client is None
    assert not following.closed and not following.cancelled
    assert following.get(timeout=0) == b"\x01\x00"
    assert app._outboxes == {2: following}


def test_error_before_turn_end_is_a_failure(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    client = StreamClient([])
    client.stream_turn = lambda outbox, mic="unknown": iter([("error", "boom")])
    app._client = client
    outcomes = _record_outcomes(monkeypatch, app)

    _send(app)

    assert outcomes == ["failed"]
    # The backend's stream for that turn is still open: don't reuse it.
    assert app._client is None and client.closed


def test_error_before_turn_end_on_a_cancelled_turn_leaves_the_listener(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])
    client = StreamClient([])
    client.stream_turn = lambda outbox, mic="unknown": iter([("error", "boom")])
    app._client = client
    outcomes = _record_outcomes(monkeypatch, app)
    outbox = TurnOutbox(1, False, 0, 0.0)
    outbox.end(send=False)
    outbox.get(timeout=0)

    app._stream_and_report(outbox)

    assert outcomes == []
    assert app._client is None


def test_audio_for_an_unknown_turn_is_ignored():
    app = FridayApp(server_url="ws://test", wake_models=[])

    app._on_turn_audio(7, b"\x00\x00")
    app._on_turn_end_local(7, True)


class _FakeLauncher:
    def __init__(self, events=None):
        self.events = events if events is not None else []

    def open(self):
        self.events.append("open")

    def close(self):
        self.events.append("close")


def test_quit_closes_the_window():
    events = []
    app = FridayApp(server_url="ws://test", wake_models=[], window_launcher=_FakeLauncher(events))
    app._icon.stop = lambda: events.append("stop")
    app._quit()
    assert events == ["close", "stop"]


def test_tray_menu_has_open_friday_first():
    launcher = _FakeLauncher()
    app = FridayApp(server_url="ws://test", wake_models=[], window_launcher=launcher)
    items = list(app._icon.menu.items)
    assert [item.text for item in items] == ["Open Friday", "Mute mic", "Mute voice", "End conversation", "Quit Friday"]
    assert items[0].default
    items[0](app._icon)
    assert launcher.events == ["open"]


# -- the window's feed and typed messages --


class FakeFeed:
    def __init__(self, start_ok=True, publish_raises=False):
        self.events = []
        self.states = []
        self.mics = []
        self.mic_statuses = []
        self.settings_open = False
        self.start_ok = start_ok
        self.publish_raises = publish_raises
        self.has_clients = False

    def start(self):
        return self.start_ok

    def publish(self, event):
        if self.publish_raises:
            raise RuntimeError("feed is broken")
        self.events.append(event)

    def set_state(self, state):
        if self.publish_raises:
            raise RuntimeError("feed is broken")
        self.states.append(state)

    def set_mic(self, muted):
        if self.publish_raises:
            raise RuntimeError("feed is broken")
        self.mics.append(muted)

    def set_mic_status(self, status):
        if self.publish_raises:
            raise RuntimeError("feed is broken")
        self.mic_statuses.append(status)

    def types(self):
        return [e["type"] for e in self.events]


class TextClient:
    """Plays one script per text_turn and records the typed texts."""

    def __init__(self, *scripts):
        self._scripts = list(scripts)
        self.texts = []
        self.files = []
        self.sent = []
        self.release = {}  # text -> Event the reply waits on

    def text_turn(self, text, files=()):
        self.texts.append(text)
        self.files.append(list(files))
        script = self._scripts.pop(0)
        gate = self.release.get(text)

        def events():
            if gate is not None:
                gate.wait(5)
            yield from script

        return events()

    def send_message(self, message):
        self.sent.append(message)

    def receive_control(self, timeout):
        return None

    def close(self):
        pass


def _feed_app(monkeypatch, client=None, feed=None):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    feed = feed or FakeFeed()
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._client = client
    return app, feed


def test_voice_turn_publishes_user_reply_and_end(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([
        ("transcript", "hi"), ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        ("response_text", "Two."), ("sample_rate", 16000), ("audio", b"\x02"),
    ])
    _send(app)
    assert feed.events == [
        {"type": "user", "text": "hi", "typed": False},
        {"type": "reply", "text": "One."},
        {"type": "reply", "text": "Two."},
        {"type": "reply_end", "cut_off": False, "written": "", "tools": []},
    ]


def test_reply_end_carries_written(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([
        ("transcript", "hi"), ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        ("written", "W"),
    ])
    _send(app)
    assert feed.events[-1] == {"type": "reply_end", "cut_off": False, "written": "W", "tools": []}


def test_reply_end_carries_tool_notes(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([
        ("transcript", "hi"), ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        ("tools", ["checked the weather"]),
    ])
    _send(app)
    assert feed.events[-1] == {"type": "reply_end", "cut_off": False, "written": "", "tools": ["checked the weather"]}


def test_code_only_reply_still_publishes_reply_end(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([("transcript", "hi"), ("written", "```py\nx\n```")])
    _send(app)
    assert feed.events[-1] == {"type": "reply_end", "cut_off": False, "written": "```py\nx\n```", "tools": []}


def test_dropped_turn_publishes_dropped(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([("turn_end", True)])
    _send(app)
    assert feed.events == [{"type": "dropped"}]


def test_partials_are_published(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([("partial", "hel"), ("partial", "hello"), ("turn_end", False)])
    _send(app)
    assert feed.events == [{"type": "partial", "text": "hel"}, {"type": "partial", "text": "hello"}]


def test_cut_off_reply_marks_reply_end(monkeypatch):
    client = ScriptedClient([])
    app, player, _ = _barge_app(monkeypatch, client)
    feed = app._feed = FakeFeed()
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), ("interrupt_confirmed", None),
    ]]
    _send(app)
    assert feed.events[-1] == {"type": "reply_end", "cut_off": True, "written": "", "tools": []}


def test_cut_off_reply_keeps_a_written_that_arrives_after_the_confirmation(monkeypatch):
    client = ScriptedClient([])
    app, player, _ = _barge_app(monkeypatch, client)
    feed = app._feed = FakeFeed()
    client._scripts = [[
        ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01"),
        _barge_in(app), ("interrupt_confirmed", None), ("written", "W"),
    ]]
    _send(app)
    assert feed.events[-1] == {"type": "reply_end", "cut_off": True, "written": "W", "tools": []}


def _typed_app(monkeypatch, client, state="sending"):
    app, feed = _feed_app(monkeypatch, client)
    app._listener._set_state(state)
    return app, feed


_ANSWER = [("transcript", "hello there"), ("response_text", "Hi."), ("sample_rate", 16000), ("audio", b"\x01")]


def test_typed_message_waits_until_idle(monkeypatch):
    client = TextClient(_ANSWER)
    app, feed = _typed_app(monkeypatch, client)
    app._on_feed_command({"type": "say", "text": " hello there "})
    assert feed.events == [{"type": "pending", "id": 1, "text": "hello there"}]
    assert client.texts == []

    app._listener._set_state("conversation")  # she became idle
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert client.texts == ["hello there"]
    assert feed.events == [
        {"type": "pending", "id": 1, "text": "hello there"},
        {"type": "sent", "id": 1},
        {"type": "user", "text": "hello there", "typed": True},
        {"type": "reply", "text": "Hi."},
        {"type": "reply_end", "cut_off": False, "written": "", "tools": []},
    ]


def test_typed_messages_send_in_order(monkeypatch):
    client = TextClient(_ANSWER, _ANSWER)
    client.release["one"] = gate = threading.Event()
    app, feed = _typed_app(monkeypatch, client)
    app._on_feed_command({"type": "say", "text": "one"})
    app._on_feed_command({"type": "say", "text": "two"})
    app._listener._set_state("listening")
    _wait_for(lambda: client.texts == ["one"])
    time.sleep(0.05)
    assert client.texts == ["one"]  # the second waits for the first's turn
    assert [e["id"] for e in feed.events if e["type"] == "sent"] == [1]
    gate.set()
    _wait_for(lambda: client.texts == ["one", "two"])
    _wait_for(lambda: feed.types().count("reply_end") == 2)
    assert [e["id"] for e in feed.events if e["type"] == "sent"] == [1, 2]


def test_blank_typed_message_ignored(monkeypatch):
    client = TextClient()
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._on_feed_command({"type": "say", "text": "   "})
    app._on_feed_command({"type": "say"})
    assert feed.events == [] and client.texts == []
    assert app._listener.state == "listening"


def test_typed_turn_opens_conversation_mode(monkeypatch):
    client = TextClient(_ANSWER)
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._on_feed_command({"type": "say", "text": "hello there"})
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    _wait_for(lambda: app._listener.state == "conversation")


def test_end_conversation_command(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._listener._set_state("conversation")
    app._on_feed_command({"type": "end_conversation"})
    assert app._listener.state == "listening"


def test_light_follows_listener_and_playback(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._on_state_change("listening")
    app._on_state_change("recording")
    app._on_state_change("sending")
    app._set_playing(True)
    app._set_playing(False)
    app._on_state_change("conversation")
    app._on_state_change("listening")
    assert feed.states == ["idle", "listening", "thinking", "speaking", "thinking", "listening", "idle"]


def test_conversation_end_published_on_timeout_or_end(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._on_state_change("conversation")
    assert "conversation_end" not in feed.types()
    app._on_state_change("listening")
    assert feed.types() == ["conversation_end"]


def test_feed_failure_does_not_stop_the_tray(monkeypatch):
    played = []
    monkeypatch.setattr("app.Player", _player_from(played.append))
    feed = FakeFeed(start_ok=False, publish_raises=True)
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._client = FakeClient(
        [("partial", "x"), ("transcript", "hi"), ("response_text", "Hi."), ("sample_rate", 16000), ("audio", b"\x01")]
    )
    app._listener._set_state("sending")
    _send(app)
    assert played == [b"\x01"]
    assert app._listener.state == "conversation"


def test_bad_server_url_does_not_stop_the_tray():
    app = FridayApp(server_url="not a url:xx", wake_models=[])
    assert app._feed is not None


def test_typed_send_is_not_started_inside_the_listeners_callback(monkeypatch):
    client = TextClient(_ANSWER)
    app, feed = _feed_app(monkeypatch, client)
    listener = app._listener
    listener._set_state("conversation")
    listener._conversation_deadline = 0.0  # already timed out
    listener._clock = lambda: 1.0
    owned = []
    real_begin = listener.begin_typed_turn

    def begin():
        owned.append(listener._lock._is_owned())
        return real_begin()

    listener.begin_typed_turn = begin
    with app._typed_lock:
        app._typed_queue.append((1, "hello there", []))

    listener.process_chunk(b"\x00\x00" * 1280)  # the timeout sets LISTENING

    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert owned and not any(owned)  # never from inside the listener's own call
    assert client.texts == ["hello there"]


class _BrokenTextClient(TextClient):
    def text_turn(self, text, files=()):
        self.texts.append(text)
        if len(self.texts) == 1:
            raise OSError("connection refused")
        return iter(self._scripts.pop(0))


def test_failed_typed_turn_is_marked_failed_and_the_next_still_goes(monkeypatch):
    client = _BrokenTextClient(_ANSWER)
    monkeypatch.setattr("app.connect_to_server", lambda url, **how: client)  # the reconnect
    app, feed = _typed_app(monkeypatch, client)
    app._on_feed_command({"type": "say", "text": "one"})
    app._on_feed_command({"type": "say", "text": "two"})
    app._listener._set_state("listening")
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert client.texts == ["one", "two"]
    assert {"type": "failed", "id": 1} in feed.events
    assert {"type": "failed", "id": 2} not in feed.events
    assert feed.types().index("failed") < feed.events.index({"type": "sent", "id": 2})


def test_oversized_typed_message_is_shown_as_failed_and_not_queued(monkeypatch):
    client = TextClient()
    app, feed = _typed_app(monkeypatch, client, state="listening")
    text = "x" * 4001
    app._on_feed_command({"type": "say", "text": text})
    assert feed.events == [{"type": "pending", "id": 1, "text": text}, {"type": "failed", "id": 1}]
    assert client.texts == [] and not app._typed_queue
    assert app._listener.state == "listening"


def test_blank_voice_transcript_publishes_dropped_not_a_user_bubble(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([("transcript", "  ")])
    _send(app)
    assert feed.events == [{"type": "dropped"}]


def test_kept_turn_whose_stream_ends_before_turn_end_publishes_dropped(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    client = FakeClient([])
    client.stream_turn = lambda outbox, mic="unknown": iter([("error", "boom")])
    app._client = client
    _send(app)
    assert feed.events == [{"type": "dropped"}]


def test_typed_queue_emptied_after_begin_releases_the_listener(monkeypatch):
    client = TextClient()
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._typed_queue.append((1, "hi", []))
    real_begin = app._listener.begin_typed_turn

    def begin():
        ok = real_begin()
        app._typed_queue.clear()  # another thread sent it meanwhile
        return ok

    app._listener.begin_typed_turn = begin
    app._send_next_typed()
    assert app._listener.state == "listening"
    assert client.texts == [] and feed.events == []


class LoudPlayer(BargePlayer):
    level = 0.5


def _level_events(feed):
    return [e for e in feed.events if e["type"] == "level"]


def test_levels_published_while_playing(monkeypatch):
    player = LoudPlayer(finished=False)
    monkeypatch.setattr("app.Player", lambda: player)
    monkeypatch.setattr("app.LEVEL_INTERVAL", 0.005)
    feed = FakeFeed()
    feed.has_clients = True
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._client = ScriptedClient([("response_text", "Hi."), ("sample_rate", 16000), ("audio", b"\x01\x00")])
    threading.Timer(0.1, player.finished.set).start()
    _send(app)
    levels = _level_events(feed)
    assert {"type": "level", "value": 0.5} in levels
    assert levels[-1] == {"type": "level", "value": 0}
    count = len(levels)
    time.sleep(0.05)
    assert len(_level_events(feed)) == count  # the thread has stopped


def test_levels_keep_flowing_while_leftover_audio_drains_after_a_disconnect(monkeypatch):
    feed = FakeFeed()
    feed.has_clients = True
    seen = {}

    class DrainingPlayer(LoudPlayer):
        def wait_done(self, timeout):
            if timeout is None:
                seen["before"] = len(_level_events(feed))
                time.sleep(0.1)  # the leftover audio plays
                seen["after"] = len(_level_events(feed))
                return True
            return super().wait_done(timeout)

    class DroppingClient(ScriptedClient):
        def stream_turn(self, outbox, mic="unknown"):
            yield from super().stream_turn(outbox)
            raise OSError("connection lost")

    player = DrainingPlayer(finished=False)
    monkeypatch.setattr("app.Player", lambda: player)
    monkeypatch.setattr("app.LEVEL_INTERVAL", 0.005)
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._client = DroppingClient([("response_text", "Hi."), ("sample_rate", 16000), ("audio", b"\x01\x00")])
    _send(app)
    assert seen["after"] > seen["before"]  # her mouth moved while it drained
    assert _level_events(feed)[-1] == {"type": "level", "value": 0}


def test_levels_not_published_without_a_window(monkeypatch):
    player = LoudPlayer(finished=False)
    monkeypatch.setattr("app.Player", lambda: player)
    monkeypatch.setattr("app.LEVEL_INTERVAL", 0.005)
    feed = FakeFeed()
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._client = ScriptedClient([("response_text", "Hi."), ("sample_rate", 16000), ("audio", b"\x01\x00")])
    threading.Timer(0.1, player.finished.set).start()
    _send(app)
    assert _level_events(feed) == []


# --- mute mic and restart audio -------------------------------------------------


def _menu_item(app, text):
    return next(item for item in app._icon.menu.items if item.text == text)


def test_mute_from_the_window_updates_the_menu_and_light(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._on_feed_command({"type": "mute", "on": True})
    assert app._muted and app._listener.muted
    assert feed.mics == [True]
    assert feed.states[-1] == "muted"
    assert _menu_item(app, "Mute mic").checked is True
    app._on_feed_command({"type": "mute", "on": False})
    assert not app._muted and not app._listener.muted
    assert feed.mics == [True, False]
    assert feed.states[-1] == "idle"
    assert _menu_item(app, "Mute mic").checked is False


def test_mute_from_the_menu_tells_the_window(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    item = _menu_item(app, "Mute mic")
    assert item.checked is False
    item(app._icon)
    assert app._muted and feed.mics == [True] and feed.states[-1] == "muted"
    assert item.checked is True
    item(app._icon)
    assert not app._muted and feed.mics == [True, False]


def test_typed_message_still_goes_while_muted(monkeypatch):
    client = TextClient(_ANSWER)
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._on_feed_command({"type": "mute", "on": True})
    app._on_feed_command({"type": "say", "text": "hello there"})
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert client.texts == ["hello there"]
    assert app._listener.state == "listening"  # muted: no conversation window opens


class AudioRunner:
    def __init__(self, returncode=0, stderr="", raises=None):
        self.calls = []
        self.returncode = returncode
        self.stderr = stderr
        self.raises = raises

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.raises:
            raise self.raises

        class Result:
            pass

        result = Result()
        result.returncode, result.stderr = self.returncode, self.stderr
        return result


def _audio_events(feed):
    return [(e["state"], e["detail"]) for e in feed.events if e["type"] == "audio"]


def _audio_app(monkeypatch, runner, state="listening"):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    feed = FakeFeed()
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed, audio_runner=runner)
    app._listener._set_state(state)
    return app, feed


def test_restart_audio_runs_the_command_when_idle(monkeypatch):
    runner = AudioRunner()
    app, feed = _audio_app(monkeypatch, runner)
    app._on_feed_command({"type": "restart_audio"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "")])
    assert _audio_events(feed) == [("restarting", ""), ("done", "")]
    command, kwargs = runner.calls[0]
    assert command == ["systemctl", "--user", "restart", "pipewire", "pipewire-pulse", "wireplumber"]
    assert kwargs["timeout"] == 30
    assert app._listener.state == "listening"


def test_restart_audio_waits_until_idle(monkeypatch):
    runner = AudioRunner()
    app, feed = _audio_app(monkeypatch, runner, state="sending")
    app._on_feed_command({"type": "restart_audio"})
    app._on_feed_command({"type": "restart_audio"})  # only the latest is kept
    assert _audio_events(feed) == [("waiting", ""), ("waiting", "")]
    assert runner.calls == []
    app._listener._set_state("conversation")  # she became idle
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "")])
    assert len(runner.calls) == 1
    assert [state for state, _ in _audio_events(feed)][-2:] == ["restarting", "done"]


def test_restart_audio_failure_reports_the_error(monkeypatch):
    app, feed = _audio_app(monkeypatch, AudioRunner(returncode=1, stderr="Failed to restart\n"))
    app._on_feed_command({"type": "restart_audio"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("error", "Failed to restart")])
    app2, feed2 = _audio_app(monkeypatch, AudioRunner(raises=OSError("no systemctl")))
    app2._on_feed_command({"type": "restart_audio"})
    _wait_for(lambda: _audio_events(feed2)[-1:] == [("error", "no systemctl")])
    assert app2._listener.state == "listening"  # she is released either way


# --- mic status, mic picker and speakers picker ---------------------------------


class FakeMicStatus:
    def __init__(self, status="working"):
        self.result = {
            "status": status,
            "device": "Yeti",
            "current": "yeti",
            "mics": [{"name": "yeti", "label": "Yeti"}, {"name": "headset", "label": "Headset"}],
            "speakers": [{"name": "arctis", "label": "Arctis"}, {"name": "hdmi", "label": "HDMI"}],
            "current_speakers": "arctis",
        }
        self.chunks = []
        self.events = []
        self.checks = []

    def check(self, devices=True):
        self.checks.append(devices)
        return dict(self.result)

    def feed_chunk(self, chunk):
        self.chunks.append(chunk)

    def on_event(self, kind):
        self.events.append(kind)

    def level(self):
        return 0.25

    current = "yeti"
    current_out = "arctis"

    def current_mic(self):
        return self.current

    def current_speakers(self):
        return self.current_out


def _mic_app(monkeypatch, status="working", runner=None, state="listening", settings_open=True):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    feed = FakeFeed()
    feed.settings_open = settings_open
    mic = FakeMicStatus(status)
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed,
                    audio_runner=runner or AudioRunner(), mic_status=mic)
    app._listener._set_state(state)
    return app, feed, mic


def test_status_published_only_on_change(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch)
    app._check_mic_once()
    app._check_mic_once()
    assert [s["status"] for s in feed.mic_statuses] == ["working"]
    mic.result["status"] = "unplugged"
    app._check_mic_once()
    app._check_mic_once()
    assert [s["status"] for s in feed.mic_statuses] == ["working", "unplugged"]
    mic.result["mics"] = mic.result["mics"] + [{"name": "usb", "label": "USB"}]  # a new device
    app._check_mic_once()
    assert len(feed.mic_statuses) == 3


def test_mic_events_and_chunks_reach_mic_status(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch)
    monkeypatch.setattr(app._listener, "process_chunk", lambda chunk: None)

    def _one_chunk_then_stall():
        yield b"\x01\x00"
        raise MicStalled("no audio")

    _run_listen_forever(app, monkeypatch, _one_chunk_then_stall, stop_after_calls=1)
    assert mic.chunks == [b"\x01\x00"]
    assert mic.events == ["chunk", "stalled"]


def test_light_is_nomic_when_the_mic_fails_and_not_when_muted(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch, status="silent")
    app._check_mic_once()
    assert feed.states[-1] == "nomic"
    app._on_feed_command({"type": "mute", "on": True})
    assert feed.states[-1] == "muted"
    app._on_feed_command({"type": "mute", "on": False})
    assert feed.states[-1] == "nomic"
    mic.result["status"] = "working"
    app._check_mic_once()
    assert feed.states[-1] == "idle"


def test_mic_level_published_only_with_settings_open(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch, settings_open=False)
    feed.has_clients = True
    app._publish_mic_level()
    assert [e for e in feed.events if e["type"] == "mic_level"] == []
    feed.settings_open = True
    app._publish_mic_level()
    assert [e for e in feed.events if e["type"] == "mic_level"] == [{"type": "mic_level", "value": 0.25}]


def _set_commands(runner):
    return [command for command, _ in runner.calls]


def test_set_mic_rejects_an_unknown_name(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    app._check_mic_once()
    for name in ("nope", "arctis", "", None, 5):
        app._on_feed_command({"type": "set_mic", "name": name})
    time.sleep(0.05)
    assert runner.calls == []
    assert [state for state, _ in _audio_events(feed)] == ["error"] * 5


def test_set_mic_before_any_device_check_is_rejected(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner, settings_open=False)
    app._check_mic_once()  # sound only: no device list yet
    app._on_feed_command({"type": "set_mic", "name": "headset"})
    time.sleep(0.05)
    assert runner.calls == []
    assert _audio_events(feed) == [("error", "That device isn't connected")]


def test_set_mic_waits_until_idle_and_runs_the_script(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner, state="sending")
    app._check_mic_once()
    app._on_feed_command({"type": "set_mic", "name": "yeti"})
    app._on_feed_command({"type": "set_mic", "name": "headset"})  # only the latest is kept
    assert _audio_events(feed) == [("waiting", ""), ("waiting", "")]
    assert runner.calls == []
    app._listener._set_state("listening")
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "")])
    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command[-2:] == ["set-mic", "headset"]
    assert command[-3].endswith("deploy/laptop/echo-cancel.sh")
    assert kwargs["timeout"] == 30
    _wait_for(lambda: app._listener.state == "listening")


def test_set_speakers_rejects_an_unknown_name_and_runs_the_script(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    app._check_mic_once()
    app._on_feed_command({"type": "set_speakers", "name": "yeti"})  # a mic, not an output
    time.sleep(0.05)
    assert runner.calls == []
    app._on_feed_command({"type": "set_speakers", "name": "hdmi"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "")])
    assert _set_commands(runner)[0][-2:] == ["set-speakers", "hdmi"]


def test_a_picker_change_during_another_runs_after_it(monkeypatch):
    gate = threading.Event()

    class SlowRunner(AudioRunner):
        def __call__(self, command, **kwargs):
            if len(self.calls) == 0:
                gate.wait(5)
            return super().__call__(command, **kwargs)

    runner = SlowRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    app._check_mic_once()
    app._on_feed_command({"type": "set_mic", "name": "headset"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("restarting", "")])
    app._on_feed_command({"type": "set_speakers", "name": "hdmi"})
    gate.set()
    _wait_for(lambda: len(runner.calls) == 2)
    assert [c[-1] for c in _set_commands(runner)] == ["headset", "hdmi"]


def test_devices_are_checked_only_while_settings_is_open(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch, settings_open=False)
    app._check_mic_once()
    assert mic.checks == [False]
    feed.settings_open = True
    app._check_mic_once()
    assert mic.checks == [False, True]


def test_mic_check_loop_checks_every_second(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch)
    checks, sleeps = [], []
    monkeypatch.setattr(app, "_check_mic_once", lambda: checks.append(1))

    class _Stop(BaseException):
        pass

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 3:
            raise _Stop()

    monkeypatch.setattr("app.time.sleep", fake_sleep)
    try:
        app._mic_check_loop()
    except _Stop:
        pass
    assert sleeps == [1.0] * 4 and len(checks) == 3


def test_listen_forever_backs_off_when_a_stalled_helper_never_delivered(monkeypatch):
    app = FridayApp(server_url="ws://test", wake_models=[])

    def _stall_at_once():
        raise MicStalled("no audio")
        yield  # pragma: no cover

    sleeps, _ = _run_listen_forever(app, monkeypatch, _stall_at_once, stop_after_sleeps=4)

    assert sleeps == [0.5, 1.0, 2.0, 2.0]


def test_a_queued_audio_job_reports_after_the_first_one_is_done(monkeypatch):
    gate = threading.Event()

    class SlowRunner(AudioRunner):
        def __call__(self, command, **kwargs):
            if not self.calls:
                gate.wait(5)
            return super().__call__(command, **kwargs)

    runner = SlowRunner()
    app, feed = _audio_app(monkeypatch, runner)
    app._device_lists = {"mics": [{"name": "mic1", "label": "Mic"}], "speakers": []}
    app._on_feed_command({"type": "restart_audio"})
    app._on_feed_command({"type": "set_mic", "name": "mic1"})  # queued behind the first
    gate.set()
    _wait_for(lambda: len(runner.calls) == 2 and _audio_events(feed)[-1:] == [("done", "")])
    assert _audio_events(feed) == [
        ("restarting", ""), ("waiting", ""), ("done", ""), ("restarting", ""), ("done", ""),
    ]


class FakeTuner:
    def __init__(self, text="Mic set to 10%, room noise 12", raises=None):
        self.names = []
        self.text = text
        self.raises = raises
        self.stop = threading.Event()

    def tune(self, name):
        self.names.append(name)
        if self.raises:
            raise self.raises
        return self.text


def _tuned_app(monkeypatch, runner, tuner):
    monkeypatch.setattr("app.Player", _player_from(lambda chunk: None))
    feed = FakeFeed()
    feed.settings_open = True
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed, audio_runner=runner,
                    mic_status=FakeMicStatus("working"), mic_tuner=tuner)
    app._listener._set_state("listening")
    app._check_mic_once()
    return app, feed


def test_set_mic_tunes_after_the_switch_and_reports(monkeypatch):
    tuner = FakeTuner()
    app, feed = _tuned_app(monkeypatch, AudioRunner(), tuner)
    app._on_feed_command({"type": "set_mic", "name": "headset"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "Mic set to 10%, room noise 12")])
    assert tuner.names == ["headset"]
    assert [s for s, _ in _audio_events(feed)] == ["restarting", "tuning", "done"]
    _wait_for(lambda: app._listener.state == "listening")


def test_failed_switch_and_speaker_switch_do_not_tune(monkeypatch):
    tuner = FakeTuner()
    app, feed = _tuned_app(monkeypatch, AudioRunner(returncode=1, stderr="boom"), tuner)
    app._on_feed_command({"type": "set_mic", "name": "headset"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("error", "boom")])
    app2, feed2 = _tuned_app(monkeypatch, AudioRunner(), tuner)
    app2._on_feed_command({"type": "set_speakers", "name": "hdmi"})
    _wait_for(lambda: _audio_events(feed2)[-1:] == [("done", "")])
    assert tuner.names == []


def test_a_tuning_crash_still_finishes_the_switch(monkeypatch):
    app, feed = _tuned_app(monkeypatch, AudioRunner(), FakeTuner(raises=RuntimeError("x")))
    app._on_feed_command({"type": "set_mic", "name": "headset"})
    _wait_for(lambda: _audio_events(feed)[-1:] == [("done", "")])
    _wait_for(lambda: app._listener.state == "listening")


def test_quit_stops_a_running_tune(monkeypatch):
    tuner = FakeTuner()
    app, feed = _tuned_app(monkeypatch, AudioRunner(), tuner)
    app._quit()
    assert tuner.stop.is_set()


def test_mic_chunks_reach_the_tuner_tap(monkeypatch):
    app, feed, mic = _mic_app(monkeypatch)
    monkeypatch.setattr(app._listener, "process_chunk", lambda chunk: None)
    seen = []
    monkeypatch.setattr(app._mic_tap, "feed", seen.append)

    def _one_chunk_then_stall():
        yield b"\x01\x00"
        raise MicStalled("no audio")

    _run_listen_forever(app, monkeypatch, _one_chunk_then_stall, stop_after_calls=1)
    assert seen == [b"\x01\x00"]


def test_set_mic_volume_clamps_and_uses_the_current_mic(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner, state="sending")  # busy: it still goes
    app._check_mic_once()
    for value, expected in ((55, 55), (250, 100), (-5, 0), (33.6, 34)):
        runner.calls.clear()
        app._on_feed_command({"type": "set_mic_volume", "value": value})
        _wait_for(lambda: len(runner.calls) == 1)
        assert runner.calls[0][0] == ["pactl", "set-source-volume", "yeti", f"{expected}%"]


def test_set_mic_volume_refused_without_a_current_mic_or_a_number(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    mic.current = ""
    app._on_feed_command({"type": "set_mic_volume", "value": 50})
    for bad in ("50", None, True, float("nan")):
        app._on_feed_command({"type": "set_mic_volume", "value": bad})
    time.sleep(0.05)
    assert runner.calls == []
    assert [s for s, _ in _audio_events(feed)] == ["error"] * 5


def test_set_mic_volume_refuses_infinity_a_busy_audio_job_and_an_unplugged_mic(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    app._check_mic_once()
    app._on_feed_command({"type": "set_mic_volume", "value": float("inf")})
    assert _audio_events(feed)[-1] == ("error", "That isn't a volume")
    app._restart_running = True
    app._on_feed_command({"type": "set_mic_volume", "value": 40})
    assert _audio_events(feed)[-1] == ("error", "The mic is being changed; try again in a moment")
    app._restart_running = False
    mic.current = "gone"
    app._on_feed_command({"type": "set_mic_volume", "value": 40})
    assert _audio_events(feed)[-1] == ("error", "The microphone isn't connected")
    time.sleep(0.05)
    assert runner.calls == []


def test_set_speakers_volume_clamps_and_uses_the_current_speakers(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner, state="sending")
    app._check_mic_once()
    for value, expected in ((55, 55), (250, 100), (-5, 0), (33.6, 34)):
        runner.calls.clear()
        app._on_feed_command({"type": "set_speakers_volume", "value": value})
        _wait_for(lambda: len(runner.calls) == 1)
        assert runner.calls[0][0] == ["pactl", "set-sink-volume", "arctis", f"{expected}%"]


def test_set_speakers_volume_refuses_bad_values_a_busy_audio_job_and_missing_speakers(monkeypatch):
    runner = AudioRunner()
    app, feed, mic = _mic_app(monkeypatch, runner=runner)
    app._check_mic_once()
    app._on_feed_command({"type": "set_speakers_volume", "value": float("inf")})
    assert _audio_events(feed)[-1] == ("error", "That isn't a volume")
    app._restart_running = True
    app._on_feed_command({"type": "set_speakers_volume", "value": 40})
    assert _audio_events(feed)[-1] == ("error", "The speakers are being changed; try again in a moment")
    app._restart_running = False
    mic.current_out = "gone"
    app._on_feed_command({"type": "set_speakers_volume", "value": 40})
    assert _audio_events(feed)[-1] == ("error", "The speakers aren't connected")
    mic.current_out = ""
    app._on_feed_command({"type": "set_speakers_volume", "value": 40})
    assert _audio_events(feed)[-1] == ("error", "No speakers are selected")
    time.sleep(0.05)
    assert runner.calls == []


def test_app_publishes_speaker_to_the_feed(monkeypatch, capsys):
    app, feed = _feed_app(monkeypatch)
    app._mic_status.current_mic = lambda: "Blue Yeti"
    voice_id = {"type": "voice_id", "turn_id": 1, "reason": "scored", "name": "Rick", "score": 0.712,
                "second_name": None, "second_score": None, "mic": "Blue Yeti"}
    app._client = FakeClient([("turn_end", False), ("transcript", "hi"), ("response_text", "One."), ("voice_id", voice_id)])
    _send(app)
    assert {"type": "speaker", "name": "Rick", "score": 0.712, "reason": "scored"} in feed.events
    assert "Voice ID: Rick 0.71 (mic Blue Yeti)" in capsys.readouterr().out


# -- which address the backend is at


REMOTE_URL = "wss://100.64.0.9:8000/ws/session"


def _connected_app(tmp_path):
    path = tmp_path / "connection.json"
    path.write_text('{"mode": "local", "local": "10.0.0.4", "remote": "100.64.0.9"}')
    page = SimpleNamespace(origin="http://127.0.0.1:8766", target=None)
    app = FridayApp(server_url="ws://unused", wake_models=[], window_launcher=_FakeLauncher(), feed=FakeFeed(),
                    connection_path=path, page_proxy=page)
    app._icon.notify = lambda *args: None
    return app


def test_the_saved_address_is_used_everywhere(tmp_path):
    app = _connected_app(tmp_path)
    assert app._server_url == "wss://10.0.0.4:8000/ws/session"
    assert app._page.target() == "10.0.0.4"
    assert app._window.url == "http://127.0.0.1:8766"
    assert app._make_feed(app._page.origin)._allowed_origin == "http://127.0.0.1:8766"


def test_moving_drops_the_connection_and_keeps_the_window(tmp_path):
    app = _connected_app(tmp_path)
    closed = []
    app._client = type("Client", (), {"close": lambda self: closed.append(True)})()
    assert app._move_server(REMOTE_URL, quiet=True) is True
    assert closed and app._client is None
    assert app._server_url == REMOTE_URL
    assert app._page.target() == "100.64.0.9"
    assert app._window.events == []
    assert app._listener.begin_typed_turn()  # idle again


def test_moving_waits_while_she_is_busy(tmp_path):
    app = _connected_app(tmp_path)
    assert app._listener.begin_typed_turn()
    assert app._move_server(REMOTE_URL, quiet=False) is False
    assert app._server_url != REMOTE_URL


def test_only_a_chosen_move_ends_an_open_conversation(tmp_path):
    app = _connected_app(tmp_path)
    app._listener.begin_typed_turn()
    app._listener.mark_sending_finished()
    assert app._listener_state == "conversation"
    assert app._move_server(REMOTE_URL, quiet=True) is False
    assert app._move_server(REMOTE_URL, quiet=False) is True
    assert app._listener_state == "listening"


def test_window_commands_and_failed_turns_reach_the_connection(tmp_path):
    app = _connected_app(tmp_path)
    calls = []

    class Manager:
        mode = "local"

        def __getattr__(self, name):
            return lambda *args: calls.append((name, *args))

    app._connection = Manager()
    app._on_feed_command({"type": "server_mode", "mode": "auto"})
    app._on_feed_command({"type": "server_save", "local": "a", "remote": "b", "request": "r1"})
    app._on_feed_command({"type": "server_find", "which": "local"})
    app._discard_client()
    assert calls == [("set_mode", "auto"), ("save_addresses", "a", "b", "r1"), ("find", "local"), ("recheck",)]


def test_tray_menu_offers_the_connection(tmp_path):
    app = _connected_app(tmp_path)
    item = next(i for i in app._icon.menu.items if i.text == "Connection")
    assert [(i.text, i.checked) for i in item.submenu.items] == [
        ("Automatic", False), ("Local", True), ("Remote (Tailscale)", False), (pystray.Menu.SEPARATOR.text, None), ("Approve SSH", None)]


def test_the_menu_asks_for_ssh_approval_at_mindforges_tailscale_address(tmp_path, monkeypatch):
    import app as app_module

    app = _connected_app(tmp_path)
    asked = []
    monkeypatch.setattr(app._ssh, "request", lambda: asked.append(app._tailscale_address()))
    item = next(i for i in app._icon.menu.items if i.text == "Connection")
    approve = next(i for i in item.submenu.items if i.text == "Approve SSH")
    monkeypatch.setattr(app._connection, "address", lambda side: "100.64.0.7")
    monkeypatch.setattr(app_module, "find_remote", lambda: ["100.64.0.9"])
    approve(app._icon)

    def missing():
        raise ValueError("Tailscale isn't running")
    monkeypatch.setattr(app_module, "find_remote", missing)
    approve(app._icon)
    assert asked == ["100.64.0.9", "100.64.0.7"]


def test_quit_ends_ssh_approval(tmp_path, monkeypatch):
    app = _connected_app(tmp_path)
    stopped = []
    monkeypatch.setattr(app._ssh, "stop", lambda: stopped.append(True))
    app._icon.stop = lambda: None
    app._quit()
    assert stopped == [True]


def test_a_given_address_leaves_nothing_to_choose():
    app = FridayApp(server_url="ws://test", wake_models=[], window_launcher=_FakeLauncher(), feed=FakeFeed())
    assert "Connection" not in [i.text for i in app._icon.menu.items]
    app._on_feed_command({"type": "server_mode", "mode": "auto"})
    assert app._server_url == "ws://test"


@pytest.mark.parametrize("problem, states", [(None, ["working", "done"]), (ValueError("no answer"), ["working", "error"])])
def test_the_window_asks_for_a_new_key_and_never_sees_it(tmp_path, monkeypatch, problem, states):
    import app as app_module

    app = _connected_app(tmp_path)
    hosts = []

    def renew(host):
        hosts.append(host)
        if problem:
            raise problem

    monkeypatch.setattr(app_module, "renew_key", renew)
    app._renew_key()
    events = [e for e in app._feed.events if e["type"] == "device_key"]
    assert hosts == ["10.0.0.4"]
    assert [e["state"] for e in events] == states
    assert events[-1]["detail"] == ("no answer" if problem else "")


def test_she_opens_the_window_for_the_pane_but_not_to_close_it(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    opened = []
    app._window = type("W", (), {"open": lambda self: opened.append(1)})()
    app._client = FakeClient([("transcript", "open it"), ("window", "open"), ("response_text", "Open."),
                              ("sample_rate", 16000), ("audio", b"\x01")])
    _send(app)
    assert opened == [1] and {"type": "qwen", "show": "open"} in feed.events
    for what in ("close", "refresh", "format-disk", None):
        app._show_qwen(what)
    assert opened == [1] and [e["show"] for e in feed.events if e["type"] == "qwen"] == ["open", "close", "refresh"]


def test_her_lights_reach_the_window(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    told = {"type": "mind", "turn": 1, "mode": "thinking", "facts": 1, "chats": 0, "changed": False, "caught": 0}
    app._client = FakeClient([("transcript", "hi"), ("mind", told), ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    _send(app)
    assert told in feed.events


def test_a_sentence_to_read_reaches_the_window(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    told = {"type": "reading", "note": "First:", "sentence": "One.", "done": 0, "of": 3}
    app._client = FakeClient([("transcript", "hi"), ("reading", told), ("response_text", "First: One."), ("sample_rate", 16000), ("audio", b"\x01")])
    _send(app)
    assert told in feed.events


def test_a_connection_that_closed_meanwhile_is_replaced_before_the_turn(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch)
    old, new = FakeClient([]), FakeClient([])
    old.closed, old.close, new.closed = True, lambda: None, False
    app._client = old
    monkeypatch.setattr("app.connect_to_server", lambda url, **how: new)
    assert app._connected_client() is new and app._client is new
    assert app._connected_client() is new


def test_her_name_after_other_words_stops_her_at_once(monkeypatch):
    listener = FakeListener()
    listener.barge_in_waits = True
    app, client, player, listener = _idle_app(monkeypatch, listener=listener)
    app._on_called(1)
    assert "pause" not in player.history  # nobody is talking over her
    app._on_barge_in()
    assert "pause" not in player.history
    app._on_called(1)
    assert "pause" in player.history


def test_the_words_over_her_go_out_with_the_ordinary_limit_once_she_stopped(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch)
    waiting = app._outboxes[2] = TurnOutbox(2, True, 0, 0.0, limit=1000.0)
    app._on_barge_in()
    app._settle_barge_in("interrupt_confirmed")
    assert waiting.limit == 300.0


def test_mute_voice_reaches_the_reply_she_is_in_and_the_next(monkeypatch):
    app, client, player, listener = _idle_app(monkeypatch)
    feed = app._feed = FakeFeed()
    app._on_feed_command({"type": "mute_voice", "on": True})
    assert player.silent is True and _menu_item(app, "Mute voice").checked is True
    assert {"type": "voice", "muted": True} in feed.events
    _menu_item(app, "Mute voice")(app._icon)
    assert player.silent is False and feed.events[-1] == {"type": "voice", "muted": False}


def test_a_typed_message_is_answered_with_her_voice_muted(monkeypatch):
    client = TextClient(_ANSWER)
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._on_feed_command({"type": "mute_voice", "on": True})
    app._on_feed_command({"type": "say", "text": "hello there"})
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert "reply" in feed.types()


ID_A, ID_B = "a" * 22, "B-_9" + "b" * 18


def test_pictures_go_with_their_own_message(monkeypatch):
    client = TextClient(_ANSWER, _ANSWER, _ANSWER)
    app, feed = _typed_app(monkeypatch, client)
    app._on_feed_command({"type": "say", "text": "one", "files": [ID_A]})
    app._on_feed_command({"type": "say", "text": "two"})
    app._on_feed_command({"type": "say", "text": "three", "files": [ID_B, ID_A]})
    assert feed.events == [{"type": "pending", "id": 1, "text": "one", "files": [ID_A]},
                           {"type": "pending", "id": 2, "text": "two"},
                           {"type": "pending", "id": 3, "text": "three", "files": [ID_B, ID_A]}]
    app._listener._set_state("listening")
    _wait_for(lambda: feed.types().count("reply_end") == 3)
    assert client.texts == ["one", "two", "three"] and client.files == [[ID_A], [], [ID_B, ID_A]]


@pytest.mark.parametrize("files, kept", [
    ([ID_A, "../settings", "a" * 21, "a" * 23, "ü" * 22, ID_A + "\n", 7, None, [ID_B], ID_B], [ID_A, ID_B]),
    (["%022d" % n for n in range(6)], ["%022d" % n for n in range(4)]),
    ([ID_A, ID_A], [ID_A]),
    (ID_A, []), ({"a": 1}, []), (None, []),
])
def test_only_real_picture_ids_are_passed_on(monkeypatch, files, kept):
    client = TextClient(_ANSWER)
    app, feed = _typed_app(monkeypatch, client, state="listening")
    app._on_feed_command({"type": "say", "text": "look", "files": files})
    _wait_for(lambda: feed.types()[-1:] == ["reply_end"])
    assert client.files == [kept]


def test_the_pictures_of_a_turn_are_shown_in_the_chat(monkeypatch):
    app, feed = _feed_app(monkeypatch)
    app._client = FakeClient([("transcript", "what is this"), ("files", [ID_A]), ("response_text", "A cat."),
                              ("sample_rate", 16000), ("audio", b"\x01")])
    _send(app)
    assert feed.events[:3] == [{"type": "user", "text": "what is this", "typed": False},
                               {"type": "files", "ids": [ID_A]}, {"type": "reply", "text": "A cat."}]


class FakePage:
    """Stands in for the page proxy, which has the way to Mindforge."""

    def __init__(self, fails=None):
        self.sent, self.fails = [], fails

    def send(self, method, path, body=None):
        self.sent.append((method, path, body))
        if self.fails:
            raise self.fails
        return 204


TICKET = "abcdefghijklmnop_-1234"


def _screen_app(monkeypatch, *events, page=None, take=lambda: b"png"):
    client = ScriptedClient([*events, ("response_text", "One."), ("sample_rate", 16000), ("audio", b"\x01")])
    app, player, _ = _barge_app(monkeypatch, client)
    app._page = page or FakePage()
    monkeypatch.setattr("app.screenshot.take", take)
    return app


def test_the_screen_goes_to_mindforge_under_its_ticket(monkeypatch):
    app = _screen_app(monkeypatch, ("screen", TICKET))
    _send(app)
    _wait_for(lambda: app._page.sent)
    assert app._page.sent == [("POST", f"/api/screen/{TICKET}", b"png")]


def test_mindforge_hears_that_there_is_no_picture(monkeypatch):
    def take():
        raise NoScreenshot("the laptop is locked")
    app = _screen_app(monkeypatch, ("screen", TICKET), take=take)
    _send(app)
    _wait_for(lambda: app._page.sent)
    assert app._page.sent == [("DELETE", f"/api/screen/{TICKET}", None)]


@pytest.mark.parametrize("ticket", [None, 7, "", "short", "../../api/devices/new-key", "a" * 65, TICKET + "\n"])
def test_what_is_no_ticket_takes_no_picture(monkeypatch, ticket):
    taken = []
    app = _screen_app(monkeypatch, take=lambda: taken.append(1) or b"png")
    app._send_screen(ticket)
    assert taken == [] and app._page.sent == []


def test_she_can_be_stopped_while_the_picture_is_taken(monkeypatch):
    held, taken = threading.Event(), threading.Event()

    def take():
        taken.set()
        held.wait(5)
        return b"png"
    app = _screen_app(monkeypatch, ("screen", TICKET), take=take)
    turn = _run_in_thread(_send, app)
    assert taken.wait(2)
    turn.join(2)  # the reply is read on while the picture is still being taken
    assert not turn.is_alive()
    held.set()
    _wait_for(lambda: app._page.sent)


def test_mindforge_out_of_reach_does_no_harm(monkeypatch):
    app = _screen_app(monkeypatch, page=FakePage(OSError("gone")))
    app._send_screen(TICKET)
    assert len(app._page.sent) == 1
