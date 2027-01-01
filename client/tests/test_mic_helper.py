import io

import numpy as np

import mic_helper


class _FakeStream:
    def __init__(self, blocks):
        self._blocks = list(blocks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        if not self._blocks:
            raise BrokenPipeError()
        return self._blocks.pop(0), False


def test_helper_writes_blocks_to_stdout():
    blocks = [np.full((1280, 1), 1, dtype="int16"), np.full((1280, 1), 2, dtype="int16")]
    out = io.BytesIO()
    opened = []

    def _open(rate, block):
        opened.append((rate, block))
        return _FakeStream(blocks)

    assert mic_helper.main(["--rate", "16000", "--block", "1280"], open_stream=_open, out=out) == 0

    assert opened == [(16000, 1280)]
    data = out.getvalue()
    assert len(data) == 2 * 2560
    assert data[:2560] == blocks[0].tobytes() and data[2560:] == blocks[1].tobytes()
