"""Manual checkpoint: feed a WAV file through STT -> LLM -> TTS, write a response WAV.

Usage: uv run python scripts/pipeline_check.py --input test.wav --output response.wav
"""
import argparse
import os
import wave
from pathlib import Path

import numpy as np

from app.llm import QwenCoderLLM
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
    parser.add_argument("--llm-model", default=None)
    args = parser.parse_args()

    stt = SpeechToText()
    tts = TextToSpeech(model_path=args.voice_model)

    # Use provided LLM model path or default
    llm_model_path = args.llm_model or os.environ.get(
        "FRIDAY_LLM_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "qwen3-coder-30b-a3b-q4_k_m.gguf"),
    )
    llm = QwenCoderLLM(model_path=llm_model_path)

    audio = load_wav_as_float32(args.input)
    transcript = stt.transcribe(audio)
    print(f"Transcript: {transcript}")

    response_text = "".join(llm.generate([{"role": "user", "content": transcript}]))
    print(f"Response: {response_text}")

    tts.synthesize_wav(response_text, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
