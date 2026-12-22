import numpy as np

from voiceid_server.features import fbank


def test_fbank_shape_and_mean_removed():
    pcm = (np.sin(np.arange(16000) / 5) * 8000).astype("<i2").tobytes()  # 1 s
    f = fbank(pcm)
    assert f.shape[1] == 80 and 95 <= f.shape[0] <= 100
    assert np.allclose(f.mean(axis=0), 0, atol=1e-4)
