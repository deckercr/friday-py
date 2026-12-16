import time
from unittest.mock import MagicMock, patch

import numpy as np

from audio import QUEUE_MAXSIZE, Player, listen_chunks


class _FakeInputStream:
    def __init__(self, chunks_to_deliver, **kwargs):
        self._chunks = chunks_to_deliver
        self._callback = kwargs["callback"]

    def __enter__(self):
        for chunk in self._chunks:
            self._callback(chunk, len(chunk), None, None)
        return self

    def __exit__(self, *exc_info):
        return False


@patch("audio.sd.InputStream")
def test_listen_chunks_yields_callback_data_as_bytes(mock_input_stream_cls):
    chunks = [b"\x01\x02", b"\x03\x04"]
    mock_input_stream_cls.side_effect = lambda **kwargs: _FakeInputStream(chunks, **kwargs)

    generator = listen_chunks(chunk_samples=1, sample_rate=16000, channels=1)
    received = [next(generator), next(generator)]

    assert received == chunks


@patch("audio.sd.InputStream")
def test_listen_chunks_drops_oldest_when_queue_is_full(mock_input_stream_cls):
    # One more chunk than the queue can hold; each is distinguishable by
    # its own bytes so we can tell which ones survived.
    chunks = [bytes([i]) for i in range(QUEUE_MAXSIZE + 1)]
    mock_input_stream_cls.side_effect = lambda **kwargs: _FakeInputStream(chunks, **kwargs)

    generator = listen_chunks(chunk_samples=1, sample_rate=16000, channels=1)
    received = [next(generator) for _ in range(QUEUE_MAXSIZE)]

    # The oldest chunk (index 0) was dropped to make room for the last one;
    # everything from index 1 onward survived, in order.
    assert received == chunks[1:]


@patch("audio.sd")
def test_player_reuses_one_stream(mock_sd):
    player = Player()
    for value in (1, 2, 3):
        player.write(np.array([value], dtype="int16").tobytes(), 32000)

    mock_sd.OutputStream.assert_called_once()
    assert mock_sd.OutputStream.call_args.kwargs["samplerate"] == 32000
    stream = mock_sd.OutputStream.return_value
    assert stream.write.call_count == 3
    np.testing.assert_array_equal(stream.write.call_args_list[2][0][0], np.array([[3]], dtype="int16"))


@patch("audio.sd")
def test_player_reopens_on_rate_change(mock_sd):
    first, second = MagicMock(), MagicMock()
    mock_sd.OutputStream.side_effect = [first, second]
    player = Player()
    player.write(b"\x01\x00", 32000)
    player.write(b"\x02\x00", 16000)

    assert [c.kwargs["samplerate"] for c in mock_sd.OutputStream.call_args_list] == [32000, 16000]
    first.stop.assert_called_once()
    first.close.assert_called_once()
    second.write.assert_called_once()


@patch("audio.sd")
def test_player_close_drains_and_closes(mock_sd):
    player = Player()
    player.write(b"\x01\x00", 32000)
    player.close()
    stream = mock_sd.OutputStream.return_value
    stream.stop.assert_called_once()
    stream.close.assert_called_once()
    player.close()  # closing twice is harmless
    stream.close.assert_called_once()
