import threading
import time

import numpy as np

from audio import Player

RATE = 1000  # small rate keeps the test buffers tiny


class FakeStream:
    def __init__(self, rate, callback):
        self.rate = rate
        self.callback = callback
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def pull(self, frames):
        out = np.zeros((frames, 1), dtype="int16")
        self.callback(out, frames, None, None)
        return out[:, 0]


def make_player():
    streams = []

    def open_stream(rate, channels, callback):
        stream = FakeStream(rate, callback)
        streams.append(stream)
        return stream

    return Player(open_stream=open_stream), streams


def pcm(values):
    return np.array(values, dtype="int16").tobytes()


def ramp(n, start=1):
    return np.arange(start, start + n, dtype="int16")


def test_pause_keeps_samples():
    player, streams = make_player()
    data = ramp(RATE)
    player.start_sentence(0, RATE)
    player.write(data.tobytes())
    stream = streams[0]
    first = stream.pull(RATE // 4)
    player.pause()
    silence = stream.pull(RATE // 2)
    player.resume()
    rest = stream.pull(RATE * 3 // 4)
    assert (first == data[: RATE // 4]).all()
    assert not silence.any()
    assert (rest == data[RATE // 4 :]).all()


def test_drop_counts_started_sentences():
    player, streams = make_player()
    for i in range(3):
        player.start_sentence(i, RATE)
        player.write(ramp(100).tobytes())
    stream = streams[0]
    stream.pull(150)  # into sentence 1
    assert player.sentences_started() == 2
    assert player.drop() == 2
    assert not stream.pull(100).any()


def test_wait_done_ignores_paused_time():
    player, streams = make_player()
    player.start_sentence(0, RATE)
    player.write(ramp(100).tobytes())
    player.pause()
    # paused: the clock does not advance, so a short timeout never expires
    # before we resume and drain from another thread.
    def later():
        time.sleep(0.2)
        player.resume()
        streams[0].pull(100)

    threading.Thread(target=later).start()
    assert player.wait_done(0.05) is True


def test_rate_change_reopens_after_drain():
    player, streams = make_player()
    player.start_sentence(0, 16000)
    player.write(ramp(100).tobytes())
    player.start_sentence(1, 32000)
    player.write(ramp(100, 500).tobytes())
    assert len(streams) == 1
    out = streams[0].pull(150)  # drains the 16k audio, hits the 32k one
    assert (out[:100] == ramp(100)).all()
    assert not out[100:].any()
    deadline = time.time() + 2
    while len(streams) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert len(streams) == 2 and streams[1].rate == 32000
    assert streams[0].closed
    assert (streams[1].pull(100) == ramp(100, 500)).all()


def test_wait_done_raises_when_initial_open_fails():
    def broken(rate, channels, callback):
        raise OSError("no device")

    player = Player(open_stream=broken)
    import pytest

    with pytest.raises(OSError):
        player.start_sentence(0, RATE)
    with pytest.raises(OSError):
        player.write(ramp(10).tobytes())
    with pytest.raises(RuntimeError):
        player.wait_done(None)


def test_wait_done_raises_when_reopen_fails():
    import pytest

    streams = []

    def open_stream(rate, channels, callback):
        if streams:
            raise OSError("device gone")
        streams.append(FakeStream(rate, callback))
        return streams[0]

    player = Player(open_stream=open_stream)
    player.start_sentence(0, 16000)
    player.write(ramp(10).tobytes())
    player.start_sentence(1, 32000)
    player.write(ramp(10).tobytes())
    streams[0].pull(50)  # drains old rate, triggers the failing reopen
    with pytest.raises(RuntimeError):
        player.wait_done(5)


def test_wait_done_raises_when_device_stops_calling_back():
    import pytest

    player = Player(open_stream=lambda r, c, cb: FakeStream(r, cb), stall_timeout=0.05)
    player.start_sentence(0, RATE)
    player.write(ramp(10).tobytes())
    with pytest.raises(RuntimeError):
        player.wait_done(None)  # nobody ever pulls


def test_audio_callback_during_first_open_does_not_open_a_second_stream():
    # The device's first callback can land as soon as the stream starts,
    # before _reopen has finished; it must not see a half-open player.
    player, streams = make_player()
    lock = threading.Lock()
    fired = []

    class CallbackOnRelease:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()
            half_open = streams and not player._reopening and player._stream is None
            if half_open and not fired and threading.current_thread() is threading.main_thread():
                fired.append(True)
                streams[0].pull(10)

    player._lock = CallbackOnRelease()
    player.start_sentence(0, RATE)
    time.sleep(0.1)  # a background reopen, if one started, opens its stream
    assert len(streams) == 1


def test_level_starts_at_zero():
    player, _ = make_player()
    assert player.level == 0.0


def test_level_follows_the_block_written():
    player, streams = make_player()
    amplitude = 10000
    sine = (amplitude * np.sin(2 * np.pi * np.arange(RATE) * 50 / RATE)).astype("int16")
    player.start_sentence(0, RATE)
    player.write(sine.tobytes())
    stream = streams[0]
    stream.pull(RATE // 2)
    expected = amplitude / np.sqrt(2) / 32768
    assert abs(player.level - expected) < expected * 0.05
    stream.pull(RATE // 2)
    stream.pull(RATE // 2)  # buffer dry: silence
    assert player.level == 0.0


def test_level_is_zero_while_paused():
    player, streams = make_player()
    player.start_sentence(0, RATE)
    player.write(pcm([20000] * RATE))
    stream = streams[0]
    stream.pull(100)
    assert player.level > 0
    player.pause()
    stream.pull(100)
    assert player.level == 0.0


def _clocked_player():
    now = [0.0]
    streams = []

    def open_stream(rate, channels, callback):
        stream = FakeStream(rate, callback)
        streams.append(stream)
        return stream

    return Player(open_stream=open_stream, clock=lambda: now[0]), streams, now


def test_dry_spell_mid_sentence_is_logged_once_audio_resumes(capsys):
    player, streams, now = _clocked_player()
    player.start_sentence(1, RATE)
    player.write(ramp(RATE // 10).tobytes())
    stream = streams[0]
    stream.pull(RATE // 10)  # plays everything queued
    for _ in range(4):  # runs dry
        now[0] += 0.05
        stream.pull(RATE // 20)
    now[0] += 0.05
    player.write(ramp(RATE // 2).tobytes())  # logs nothing yet: not resumed
    assert "ran dry" not in capsys.readouterr().out
    stream.pull(RATE // 20)  # resumes
    player.write(ramp(10).tobytes())
    assert capsys.readouterr().out.strip() == "audio ran dry 200 ms mid-sentence (sentence 1)"


def test_short_dry_spell_is_not_logged(capsys):
    player, streams, now = _clocked_player()
    player.start_sentence(0, RATE)
    player.write(ramp(RATE // 10).tobytes())
    stream = streams[0]
    stream.pull(RATE // 10)
    now[0] += 0.05
    stream.pull(RATE // 20)
    now[0] += 0.05
    player.write(ramp(RATE // 2).tobytes())
    stream.pull(RATE // 20)
    player.write(ramp(10).tobytes())
    assert "ran dry" not in capsys.readouterr().out


def test_a_muted_voice_is_silent_done_at_once_and_counts_as_said():
    player, streams = make_player()
    player.silent = True
    for index, rate in enumerate((RATE, 2 * RATE, 2 * RATE)):
        player.start_sentence(index, rate)
        player.write(ramp(rate).tobytes())
    assert player.wait_done(1) and player.sentences_started() == 3 and player.level == 0.0
    assert not streams  # nothing to hear needs no output device
    player.silent = False
    player.start_sentence(3, RATE)
    player.write(ramp(RATE).tobytes())
    assert streams[0].pull(10).any() and len(streams) == 1


def test_a_muted_reply_needs_no_working_output_device_even_after_a_pause():
    def no_device(*args, **kwargs):
        raise OSError("no output device")
    player = Player(open_stream=no_device)
    player.silent = True
    player.pause()
    player.start_sentence(0, RATE)
    player.write(ramp(RATE).tobytes())
    player.resume()
    assert player.wait_done(1) and player.sentences_started() == 1


def test_muting_mid_sentence_stops_the_rest_of_it():
    player, streams = make_player()
    player.start_sentence(0, RATE)
    player.write(ramp(RATE).tobytes())
    assert streams[0].pull(10).any()
    player.silent = True
    player.write(ramp(RATE).tobytes())
    assert not streams[0].pull(10).any()
    assert player.wait_done(1) and player.sentences_started() == 1
