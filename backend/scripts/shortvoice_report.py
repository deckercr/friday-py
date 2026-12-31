"""How well do short phrases match the user's voice, and other voices not?

Usage, from the laptop (the recordings are read into memory, nothing is written):
  tar -c user-*.wav other-*.wav | ssh mindforge \
      'cd Projects/friday/backend && uv run python scripts/shortvoice_report.py --mic NAME'

16 kHz mono 16-bit WAVs named user-*.wav or other-*.wav; anything else is skipped.
"""
import argparse
import io
import sys
import tarfile
import time
import wave
from pathlib import Path

LENGTHS = ((0.5, 1.0), (1.0, 1.5))


def read_phrases(stream):
    """(group, file name, samples) of each recording in a tar."""
    with tarfile.open(fileobj=stream, mode="r|*") as tar:
        for member in tar:
            name = Path(member.name).name
            group = name.split("-", 1)[0]
            if not member.isfile() or group not in ("user", "other") or not name.endswith(".wav"):
                continue
            with wave.open(io.BytesIO(tar.extractfile(member).read())) as sound:
                if (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) != (16000, 1, 2):
                    raise SystemExit(f"{name}: not 16 kHz mono 16-bit")
                yield group, name, sound.readframes(sound.getnframes())


def summarize(rows: list[tuple[str, float, float]]) -> str:
    """rows: (group, seconds of speech, score against the user)."""
    lines = []
    for low, high in LENGTHS:
        scores = {g: [s for group, sec, s in rows if group == g and low <= sec < high] for g in ("user", "other")}
        lowest, highest = min(scores["user"], default=None), max(scores["other"], default=None)
        shown = [f"{x:.2f}" if x is not None else "-" for x in (lowest, highest)]
        overlap = lowest is not None and highest is not None and highest >= lowest
        lines.append(f"{low}-{high} s: user lowest {shown[0]}, others highest {shown[1]} "
                     f"({len(scores['user'])} and {len(scores['other'])} phrases)" + ("  OVERLAP" if overlap else ""))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mic", required=True, help="the microphone's name as the tray sends it")
    parser.add_argument("--database-url", default="postgresql:///friday")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pgvector.psycopg import register_vector
    from psycopg_pool import ConnectionPool

    from app.memory.archive import PRIMARY_PERSON_ID
    from app.memory.voiceprints import VoicePrints
    from app.voiceid import VoiceId, VoiceIdClient, voiced_audio

    with ConnectionPool(args.database_url, configure=register_vector, min_size=1) as pool:
        voice = VoiceId(VoiceIdClient(), VoicePrints(pool))
        print(summarize(score(voice, args.mic, PRIMARY_PERSON_ID, voiced_audio)))


def score(voice, mic: str, person_id: int, voiced_audio) -> list[tuple[str, float, float]]:
    rows = []
    for group, name, sound in read_phrases(sys.stdin.buffer):
        audio, seconds = voiced_audio(sound)
        if seconds < LENGTHS[0][0]:
            print(f"{name}: {seconds:.2f} s, too short to compare")
            continue
        began = time.perf_counter()
        match = voice.compare(audio, seconds, mic)
        if match.reason != "scored":
            raise SystemExit(f"{name}: {match.reason}")
        fit = match.scores.get(person_id)
        if fit is None:
            raise SystemExit("the user has no voice samples")
        print(f"{name}: {seconds:.2f} s, {fit:.2f}, {(time.perf_counter() - began) * 1000:.0f} ms")
        rows.append((group, seconds, fit))
    return rows


if __name__ == "__main__":
    main()
