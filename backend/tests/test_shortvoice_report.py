import io
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shortvoice_report import read_phrases, summarize  # noqa: E402


def test_summary_shows_each_length_and_the_safe_limit():
    text = summarize([("user", 0.7, 0.62), ("user", 1.2, 0.70), ("other", 0.7, 0.21), ("other", 1.3, 0.30)])
    assert "0.5-1.0 s: user lowest 0.62, others highest 0.21" in text
    assert "1.0-1.5 s: user lowest 0.70, others highest 0.30" in text
    assert "OVERLAP" not in text


def test_summary_says_when_the_groups_overlap():
    assert "OVERLAP" in summarize([("user", 0.7, 0.30), ("other", 0.7, 0.41)])


def test_summary_without_other_voices_claims_nothing():
    text = summarize([("user", 0.7, 0.62)])
    assert "0.5-1.0 s: user lowest 0.62, others highest -" in text and "OVERLAP" not in text


def test_phrases_come_from_a_tar_with_their_group():
    sound = np.full(16000, 1000, dtype="<i2").tobytes()
    wav, tar = io.BytesIO(), io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(sound)
    with tarfile.open(fileobj=tar, mode="w") as t:
        for name in ("user-01.wav", "other-kate-01.wav", "notes.txt"):
            info = tarfile.TarInfo("phrases/" + name); info.size = len(wav.getvalue())
            t.addfile(info, io.BytesIO(wav.getvalue()))
    tar.seek(0)
    assert list(read_phrases(tar)) == [("user", "user-01.wav", sound), ("other", "other-kate-01.wav", sound)]
