"""GPT-SoVITS (gsv-tts-lite) behind the voice server's engine contract.

gsv-tts-lite yields `gsv_tts.Player.AudioClip` objects; the samples are
`clip.audio_data` (float32 mono in [-1, 1]) at `clip.samplerate` (32000 for the
default V2ProPlus models). Checked against gsv-tts-lite 0.4.8."""
from collections.abc import Iterator

import numpy as np

from voice_server import g2p

# Settings chosen in the listening test (variant "C"); see the design doc.
STREAM_SETTINGS = dict(
    text_language="en",
    prompt_language="en",
    stream_mode="token",
    stream_chunk=25,
    overlap_len=5,
    boost_first_chunk=True,
    debug=False,
)


class GsvEngine:
    def __init__(self, reference_wav: str, reference_text: str, speed: float = 0.9):
        from gsv_tts import TTS  # GPU-only dependency, installed with the "engine" extra

        self._tts = TTS(use_bert=True)
        self._tts.load_gpt_model()
        self._tts.load_sovits_model()
        self._tts.init_language_module("en")
        g2p.install()  # keep apostrophes, add our pronunciations
        self._tts.cache_spk_audio(reference_wav)
        self._tts.cache_prompt_audio(
            prompt_audio_paths=reference_wav, prompt_audio_texts=reference_text,
        )
        self._reference = dict(
            spk_audio_path=reference_wav,
            prompt_audio_path=reference_wav,
            prompt_audio_text=reference_text,
        )
        self._speed = speed
        # Warm-up: the first synthesis builds CUDA graphs; it also tells us the rate.
        warm = self._tts.infer(
            text="Warm up.", text_language="en", prompt_language="en",
            speed=speed, **self._reference,
        )
        self.sample_rate: int = int(warm.samplerate)

    def stream(self, text: str, speed: float | None = None) -> Iterator[np.ndarray]:
        for clip in self._tts.infer_stream(
            text=text, speed=speed if speed is not None else self._speed,
            **self._reference, **STREAM_SETTINGS,
        ):
            yield np.asarray(clip.audio_data, dtype=np.float32).reshape(-1)
