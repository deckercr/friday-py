import kaldi_native_fbank as knf
import numpy as np

SAMPLE_RATE = 16000


def fbank(pcm: bytes) -> np.ndarray:
    """Kaldi fbank (80 bins, 25 ms / 10 ms) of 16 kHz int16 PCM, mean-subtracted over time."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.mel_opts.num_bins = 80
    extractor = knf.OnlineFbank(opts)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    extractor.accept_waveform(SAMPLE_RATE, samples.tolist())
    extractor.input_finished()
    frames = np.stack([extractor.get_frame(i) for i in range(extractor.num_frames_ready)])
    return frames - frames.mean(axis=0, keepdims=True)
