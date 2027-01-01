"""Turn engine samples into the wire format: 16-bit little-endian mono PCM."""
import numpy as np


def to_pcm16(samples: np.ndarray, gain_db: float) -> bytes:
    """Apply a fixed gain and clip. Float input is in [-1, 1]; int16 input is taken as is.
    The gain is fixed because a streamed sentence can't be measured before it is sent."""
    if samples.dtype == np.int16:
        scaled = samples.astype(np.float64)
    else:
        scaled = samples.astype(np.float64) * 32767
    scaled *= 10 ** (gain_db / 20)
    return np.clip(np.round(scaled), -32768, 32767).astype("<i2").tobytes()
