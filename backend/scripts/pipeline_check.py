"""Manual checkpoint: feed a WAV file through STT -> LLM -> TTS, write a response WAV.

Usage: uv run python scripts/pipeline_check.py --input test.wav --output response.wav
"""
import argparse
import os
import wave

import numpy as np

from app.llm import DEFAULT_MODEL, DEFAULT_URL, StrataChat
from app.server import pcm16_bytes_to_float32
from app.stt import SpeechToText
from app.tts import TextToSpeech


def load_wav_as_float32(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wav_file:
        assert wav_file.getframerate() == 16000, "expected 16kHz input WAV"
        assert wav_file.getnchannels() == 1, "expected mono input WAV"
        if wav_file.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM input WAV")
        raw = wav_file.readframes(wav_file.getnframes())
    return pcm16_bytes_to_float32(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--voice-model", default="models/en_GB-southern_english_female-low.onnx")
    parser.add_argument("--llm-url", default=os.environ.get("FRIDAY_LLM_URL", DEFAULT_URL))
    parser.add_argument("--llm-model", default=os.environ.get("FRIDAY_LLM_MODEL", DEFAULT_MODEL))
    args = parser.parse_args()

    stt = SpeechToText()
    tts = TextToSpeech(model_path=args.voice_model)

    llm = StrataChat(base_url=args.llm_url, model=args.llm_model)

    audio = load_wav_as_float32(args.input)
    transcript = stt.transcribe(audio)
    print(f"Transcript: {transcript}")

    response_text = "".join(llm.generate([{"role": "user", "content": transcript}]))
    print(f"Response: {response_text}")

    tts.synthesize_wav(response_text, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
