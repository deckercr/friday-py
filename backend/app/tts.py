import wave
from collections.abc import Iterator

from piper import PiperVoice, SynthesisConfig


class TextToSpeech:
    def __init__(self, model_path: str):
        self._voice = PiperVoice.load(model_path)

    def synthesize_chunks(self, text: str) -> list[bytes]:
        return [chunk.audio_int16_bytes for chunk in self._voice.synthesize(text)]

    def speak(self, text: str, speed: float = 0.9) -> Iterator[tuple[int, bytes]]:
        """(sample_rate, pcm16) pieces, the same shape the voice server gives.

        Speed 0.9 is Piper's normal pace (length_scale 1.0); higher is faster."""
        config = SynthesisConfig(length_scale=0.9 / speed)
        for chunk in self._voice.synthesize(text, config):
            yield (chunk.sample_rate, chunk.audio_int16_bytes)

    def synthesize_wav(self, text: str, output_path: str) -> None:
        with wave.open(output_path, "wb") as wav_file:
            self._voice.synthesize_wav(text, wav_file)
