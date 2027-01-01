"""Run the voice server: load and warm up GPT-SoVITS, then listen on localhost.

The port only opens once the engine is ready, so a client that can't connect
treats the voice as down (the backend then speaks with Piper)."""
import os
from pathlib import Path

import uvicorn

from voice_server.app import create_app
from voice_server.engine import GsvEngine

VOICE_DIR = Path.home() / ".config" / "friday" / "voice"


def main() -> None:
    ref_wav = os.environ.get("FRIDAY_VOICE_REF_WAV", str(VOICE_DIR / "reference.wav"))
    ref_text_path = os.environ.get("FRIDAY_VOICE_REF_TEXT", str(VOICE_DIR / "reference.txt"))
    ref_text = Path(ref_text_path).read_text().strip()
    engine = GsvEngine(ref_wav, ref_text, speed=float(os.environ.get("FRIDAY_VOICE_SPEED", "0.9")))
    app = create_app(engine, gain_db=float(os.environ.get("FRIDAY_VOICE_GAIN_DB", "8.5")))
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FRIDAY_VOICE_PORT", "8090")))


if __name__ == "__main__":
    main()
