import logging

import numpy as np

from app.memory.voiceprints import StoredPrint
from app.memory.voicelevels import Levels
from app.voiceid import (
    VoiceMatch,
    PROVISIONAL_MATCH_SCORE,
    VoiceId,
    VoiceIdClient,
    score_people,
    voiced_audio,
)

CHUNK = 1280


def pcm(level: int, chunks: int) -> bytes:
    return np.full(CHUNK * chunks, level, dtype="<i2").tobytes()


def unit(*values: float) -> list[float]:
    vec = np.zeros(256)
    vec[: len(values)] = values
    return (vec / np.linalg.norm(vec)).tolist()


def sim(s: float) -> list[float]:
    """A unit vector whose cosine similarity with unit(1) is s."""
    return unit(s, (1 - s * s) ** 0.5)


def print_(person, emb, mic="yeti", name="Carlton"):
    return StoredPrint(person_id=person, name=name, mic=mic, kind="anchor", embedding=emb)


def test_voiced_audio_keeps_speech_and_one_chunk_padding():
    audio, seconds = voiced_audio(pcm(0, 5) + pcm(2000, 10) + pcm(0, 5))
    assert len(audio) == 12 * CHUNK * 2
    assert abs(seconds - 0.8) < 1e-6


def test_score_uses_mean_of_top_three_on_the_turns_mic():
    prints = [print_(1, sim(s)) for s in (0.9, 0.8, 0.7, 0.1)]
    scores = score_people(unit(1), prints, "yeti")
    assert abs(scores[1] - 0.8) < 1e-6


def test_score_falls_back_to_all_mics_when_none_on_this_one():
    prints = [print_(1, sim(s), mic="laptop") for s in (0.9, 0.7)]
    assert abs(score_people(unit(1), prints, "yeti")[1] - 0.8) < 1e-6
    prints.append(print_(1, sim(0.0), mic="yeti"))
    assert abs(score_people(unit(1), prints, "yeti")[1]) < 1e-6


class FakeClient:
    def __init__(self, embedding=None, fail=False):
        self.embedding = embedding
        self.fail = fail
        self.calls = 0
        self.model = "wespeaker-resnet34-LM"

    def embed(self, pcm_bytes):
        self.calls += 1
        if self.fail:
            raise RuntimeError("down")
        return self.embedding


class FakePrints:
    def __init__(self, prints):
        self.prints = prints

    def all_prints(self):
        return self.prints


def test_identify_too_short_is_not_scored():
    client = FakeClient(unit(1))
    match = VoiceId(client, FakePrints([])).identify(pcm(2000, 17), "yeti")  # 1.36 s
    assert match.reason == "too_short"
    assert client.calls == 0
    assert not match.known


def test_identify_service_down_is_unavailable():
    match = VoiceId(FakeClient(fail=True), FakePrints([])).identify(pcm(2000, 25), "yeti")
    assert match.reason == "unavailable"
    assert not match.known


def test_identify_with_no_prints():
    match = VoiceId(FakeClient(unit(1)), FakePrints([])).identify(pcm(2000, 25), "yeti")
    assert match.reason == "no_prints"
    assert match.embedding is not None
    assert not match.known


def test_identify_orders_best_and_second():
    prints = [
        print_(1, sim(0.9), name="Carlton"),
        print_(2, sim(0.3), name="Carrie"),
    ]
    match = VoiceId(FakeClient(unit(1)), FakePrints(prints)).identify(pcm(2000, 25), "yeti")
    assert match.reason == "scored"
    assert (match.best_person_id, match.best_name) == (1, "Carlton")
    assert (match.second_person_id, match.second_name) == (2, "Carrie")
    assert match.best_score >= PROVISIONAL_MATCH_SCORE
    assert match.known
    assert set(match.scores) == {1, 2}


def test_client_embed_posts_raw_pcm():
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embedding": [0.5] * 256, "model": "m", "seconds": 1.0}

    def post(url, content=None, headers=None, timeout=None):
        seen.update(url=url, content=content, headers=headers)
        return Resp()

    client = VoiceIdClient("http://x:1", post=post)
    assert client.embed(b"abc") == [0.5] * 256
    assert seen["url"] == "http://x:1/embed" and seen["content"] == b"abc"
    assert client.model == "m"


def test_known_uses_the_best_persons_own_strong_level():
    m = VoiceMatch("scored", 2.0, "yeti", best_person_id=2, best_score=0.47, strong_level=0.45)
    assert m.known
    assert not VoiceMatch(
        "scored", 2.0, "yeti", best_person_id=2, best_score=0.47, strong_level=0.50).known
    assert not VoiceMatch("scored", 2.0, "yeti", best_person_id=2, best_score=0.47).known


def test_identify_stamps_levels():
    asked = []

    def levels(person_id):
        asked.append(person_id)
        return Levels(0.45, 0.30, True)

    prints = [print_(1, sim(0.3)), print_(2, sim(0.9), name="Allie")]
    match = VoiceId(FakeClient(unit(1)), FakePrints(prints), levels).identify(pcm(2000, 25), "yeti")
    assert asked == [2]
    assert (match.strong_level, match.between_level) == (0.45, 0.30)


def test_identify_levels_failure_uses_defaults(caplog):
    def levels(person_id):
        raise RuntimeError("db down")

    prints = [print_(1, sim(0.9))]
    with caplog.at_level(logging.WARNING):
        match = VoiceId(FakeClient(unit(1)), FakePrints(prints), levels).identify(
            pcm(2000, 25), "yeti")
    assert (match.strong_level, match.between_level) == (0.50, 0.35)
    assert "match levels" in caplog.text


def test_compare_scores_audio_of_any_length():
    voice = VoiceId(FakeClient(unit(1)), FakePrints([print_(1, unit(1))]))
    match = voice.compare(pcm(1000, 8), 0.64, "yeti")
    assert (match.reason, match.best_person_id, match.speech_seconds) == ("scored", 1, 0.64)
    assert VoiceId(FakeClient(fail=True), FakePrints([])).compare(b"", 0.6, "yeti").reason == "unavailable"


def test_pieces_score_each_second_and_skip_silence():
    client = FakeClient(unit(1.0))
    voice = VoiceId(client, FakePrints([print_(1, unit(1.0))]))
    found = voice.pieces(pcm(1000, 25) + pcm(0, 25), "yeti")
    assert [round(at, 1) for at, _, _ in found] == [0.0, 0.5, 1.0, 1.5]
    assert all(score > 0.99 for _, score, _ in found) and found[0][2] == 1000 > found[-1][2]
    assert VoiceId(client, FakePrints([])).pieces(pcm(1000, 25), "yeti") == []


def test_pieces_send_nothing_shorter_than_the_service_takes():
    sent = []
    client = FakeClient(unit(1.0))
    client.embed = lambda audio: sent.append(len(audio)) or unit(1.0)
    voice = VoiceId(client, FakePrints([print_(1, unit(1.0))]))
    voice.pieces(pcm(0, 10) + pcm(1000, 4) + pcm(0, 20), "yeti")  # a "yes": 0.32 s in a quiet second
    voice.pieces(pcm(1000, 5), "yeti")  # 0.4 s in all
    assert sent and min(sent) >= 16000
