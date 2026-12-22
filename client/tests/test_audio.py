import queue
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from audio import QUEUE_MAXSIZE, MicStalled, Player, _read_chunks, listen_chunks


class _FakeStdout:
    """Hands out the given pieces one read at a time, then blocks (or ends)."""

    def __init__(self, pieces, then_eof=False):
        self._pieces = list(pieces)
        self._then_eof = then_eof

    def read(self, n):
        if self._pieces:
            piece = self._pieces.pop(0)
            if len(piece) > n:
                self._pieces.insert(0, piece[n:])
            return piece[:n]
        if self._then_eof:
            return b""
        threading.Event().wait()  # a stalled helper: never answers


class _FakeProcess:
    def __init__(self, stdout):
        self.stdout = stdout
        self.killed = False
        self.waited = False

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True


def test_listen_chunks_reads_whole_chunks_from_the_helper():
    # chunk = 2 samples = 4 bytes; pieces split at odd byte boundaries
    process = _FakeProcess(_FakeStdout([b"\x01", b"\x02\x03", b"\x04\x05\x06", b"\x07\x08"]))
    generator = listen_chunks(chunk_samples=2, sample_rate=16000, channels=1, start_helper=lambda *_: process)

    assert next(generator) == b"\x01\x02\x03\x04"
    assert next(generator) == b"\x05\x06\x07\x08"
    generator.close()


def test_reader_drops_oldest_when_queue_is_full():
    chunks = [bytes([i, i]) for i in range(QUEUE_MAXSIZE + 1)]
    chunk_queue = queue.Queue(maxsize=QUEUE_MAXSIZE)

    _read_chunks(_FakeStdout(chunks, then_eof=True), 2, chunk_queue)

    received = []
    while not chunk_queue.empty():
        received.append(chunk_queue.get_nowait())
    # the oldest chunks made room for the newest and for the end marker
    assert received == chunks[2:] + [None]


def test_stalled_helper_is_killed_and_replaced():
    process = _FakeProcess(_FakeStdout([b"\x01\x02"]))
    generator = listen_chunks(
        chunk_samples=1, sample_rate=16000, channels=1, stall_seconds=0.1, start_helper=lambda *_: process
    )

    assert next(generator) == b"\x01\x02"
    with pytest.raises(MicStalled):
        next(generator)
    assert process.killed and process.waited


def test_helper_that_ends_is_an_error_and_is_reaped():
    process = _FakeProcess(_FakeStdout([], then_eof=True))
    generator = listen_chunks(chunk_samples=1, sample_rate=16000, channels=1, start_helper=lambda *_: process)

    with pytest.raises(RuntimeError):
        next(generator)
    assert process.killed and process.waited


def test_helper_is_killed_when_the_generator_closes():
    process = _FakeProcess(_FakeStdout([b"\x01\x02"]))
    generator = listen_chunks(chunk_samples=1, sample_rate=16000, channels=1, start_helper=lambda *_: process)
    next(generator)

    generator.close()

    assert process.killed and process.waited


@patch("audio.sd")
def test_player_opens_an_int16_callback_stream_and_closes_once(mock_sd):
    player = Player()
    player.start_sentence(0, 32000)
    player.write(b"\x01\x00")

    mock_sd.OutputStream.assert_called_once()
    kwargs = mock_sd.OutputStream.call_args.kwargs
    assert kwargs["samplerate"] == 32000
    assert kwargs["dtype"] == "int16"
    assert callable(kwargs["callback"])
    stream = mock_sd.OutputStream.return_value
    stream.start.assert_called_once()
    player.close()
    stream.stop.assert_called_once()
    stream.close.assert_called_once()
    player.close()  # closing twice is harmless
    stream.close.assert_called_once()


def test_a_helper_that_ends_logs_its_exit_code(capsys):
    process = _FakeProcess(_FakeStdout([], then_eof=True))
    process.wait = lambda timeout=None: 3
    generator = listen_chunks(chunk_samples=1, sample_rate=16000, channels=1, start_helper=lambda *_: process)
    with pytest.raises(RuntimeError):
        next(generator)
    assert "exit code 3" in capsys.readouterr().out


def test_the_helper_runs_with_one_blas_thread():
    import audio

    with patch("audio.subprocess.Popen") as popen:
        audio._start_mic_helper(1280, 16000)
    assert popen.call_args.kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
