import numpy as np

from voice_server.pcm import to_pcm16


def test_gain_and_clip():
    out = np.frombuffer(to_pcm16(np.array([0.1, 0.9, -0.9], np.float32), 8.5), "<i2")
    assert out[0] == round(0.1 * 10 ** (8.5 / 20) * 32767)
    assert out[1] == 32767
    assert out[2] == -32768


def test_int16_input_gain():
    out = np.frombuffer(to_pcm16(np.array([1000], np.int16), 0.0), "<i2")
    assert out[0] == 1000
