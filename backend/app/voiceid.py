"""Who is speaking: voiced-audio selection, voiceprint scoring, and the voiceid service client."""
import logging
import os
from dataclasses import dataclass
from typing import Callable

import httpx
import numpy as np

from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.voicelevels import DEFAULT_BETWEEN, DEFAULT_STRONG, Levels
from app.memory.voiceprints import StoredPrint, VoicePrints
from app.turn_stream import CHUNK_BYTES, CHUNK_SAMPLES, TURN_SILENCE_RMS

logger = logging.getLogger(__name__)

DEFAULT_URL = os.environ.get("FRIDAY_VOICEID_URL", "http://127.0.0.1:8082")
SAMPLE_RATE = 16000
MIN_SCORE_SPEECH_SECONDS = 1.5
ANCHOR_MIN_SPEECH_SECONDS = 2.0
PROVISIONAL_MATCH_SCORE = 0.5
SCORE_RETENTION_DAYS = 14
TOP_PRINTS = 3


def voiced_audio(pcm: bytes, limit: float = TURN_SILENCE_RMS) -> tuple[bytes, float]:
    """The voiced chunks (RMS >= the turn threshold) plus one chunk either side, and the
    seconds of voiced chunks themselves."""
    usable = len(pcm) - len(pcm) % CHUNK_BYTES
    if usable == 0:
        return b"", 0.0
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float64).reshape(-1, CHUNK_SAMPLES)
    voiced = np.sqrt((samples**2).mean(axis=1)) >= limit
    keep = voiced.copy()
    keep[1:] |= voiced[:-1]
    keep[:-1] |= voiced[1:]
    chunks = [pcm[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES] for i in np.flatnonzero(keep)]
    return b"".join(chunks), float(voiced.sum()) * CHUNK_SAMPLES / SAMPLE_RATE


class VoiceIdClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 3.0, post=httpx.post):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._post = post
        self.model: str | None = None

    def embed(self, pcm: bytes) -> list[float]:
        response = self._post(
            f"{self._base_url}/embed",
            content=pcm,
            headers={"Content-Type": "application/octet-stream"},
            timeout=self._timeout,
        )
        response.raise_for_status()
        body = response.json()
        self.model = body.get("model")
        return [float(x) for x in body["embedding"]]

    def health_model(self) -> str | None:
        try:
            response = httpx.get(f"{self._base_url}/health", timeout=self._timeout)
            response.raise_for_status()
            return response.json().get("model")
        except Exception:
            return None


@dataclass(frozen=True)
class ShortVoice:
    """What a phrase too short to score sounded like (see shortvoice.py)."""
    # "match": their voice. "probably": like theirs, but nobody was known before.
    # "other": someone else's. "unclear": can't be told.
    verdict: str
    person_id: int | None
    name: str | None
    score: float
    seconds: float
    added_up: bool  # told from several phrases together


@dataclass(frozen=True)
class VoiceMatch:
    reason: str  # "scored" | "too_short" | "unavailable" | "no_prints"
    speech_seconds: float
    mic: str
    best_person_id: int | None = None
    best_name: str | None = None
    best_score: float | None = None
    second_person_id: int | None = None
    second_name: str | None = None
    second_score: float | None = None
    scores: dict[int, float] | None = None
    embedding: list[float] | None = None
    strong_level: float | None = None
    between_level: float | None = None
    # Only for reason "too_short", which everything else treats as not scored.
    short: ShortVoice | None = None

    def __post_init__(self):
        if self.scores is None:
            object.__setattr__(self, "scores", {})

    @property
    def someone_elses(self) -> bool:
        """A short phrase in another voice than the last one: an earlier voice
        must not vouch for it."""
        return self.short is not None and self.short.verdict == "other"

    @property
    def known(self) -> bool:
        return (
            self.reason == "scored"
            and self.best_score is not None
            and self.best_score >= (
                self.strong_level if self.strong_level is not None else PROVISIONAL_MATCH_SCORE)
        )


def spoken_name(match: VoiceMatch) -> str | None:
    """What to call the person a known match found: their name, "you" for the
    unnamed user, None when the match is unknown or the person has no name."""
    if not match.known:
        return None
    return match.best_name or ("you" if match.best_person_id == PRIMARY_PERSON_ID else None)


def score_people(embedding: list[float], prints: list[StoredPrint], mic: str) -> dict[int, float]:
    """Per person, the mean of their top 3 cosine similarities, from this mic's prints
    when they have any there, otherwise from all of theirs."""
    query = np.asarray(embedding, dtype=np.float64)
    query = query / (np.linalg.norm(query) or 1.0)
    by_person: dict[int, list[StoredPrint]] = {}
    for stored in prints:
        by_person.setdefault(stored.person_id, []).append(stored)
    scores: dict[int, float] = {}
    for person_id, owned in by_person.items():
        usable = [p for p in owned if p.mic == mic] or owned
        sims = []
        for stored in usable:
            vec = np.asarray(stored.embedding, dtype=np.float64)
            sims.append(float(query @ vec / (np.linalg.norm(vec) or 1.0)))
        sims.sort(reverse=True)
        top = sims[:TOP_PRINTS]
        scores[person_id] = sum(top) / len(top)
    return scores


class VoiceId:
    def __init__(self, client: VoiceIdClient, store: VoicePrints,
                 levels: Callable[[int], Levels] | None = None):
        self._client = client
        self._store = store
        self._levels = levels

    def _levels_for(self, person_id: int) -> Levels:
        if self._levels is not None:
            try:
                return self._levels(person_id)
            except Exception as error:
                logger.warning("voice id could not read match levels: %s", error)
        return Levels(DEFAULT_STRONG, DEFAULT_BETWEEN, False)

    @property
    def model(self) -> str | None:
        return getattr(self._client, "model", None)

    def record(self, match: VoiceMatch, conversation_id: int | None) -> None:
        """Keep a turn's score for the measurement (blocking; runs on the archive thread)."""
        self._store.record_score(match, conversation_id, self.model or "")

    def pieces(self, pcm: bytes, mic: str, seconds: float = 1.0, most: int = 100) -> list[tuple[float, float, int]]:
        """The best match of each voiced piece, every half second: (starts at,
        score, loudness). Blocking; a measurement."""
        prints = self._store.all_prints()
        size = int(seconds * SAMPLE_RATE) * 2
        found = []
        for start in range(0, max(len(pcm) - size, 0) + 1, size // 2):
            # The whole second, quiet parts too: the service refuses very short audio.
            audio = pcm[start:start + size]
            voiced = voiced_audio(audio)[1]
            if voiced < 0.3 or len(audio) < SAMPLE_RATE or not prints or len(found) == most:
                continue
            samples = np.frombuffer(audio, dtype="<i2").astype(np.float64)
            found.append((start / 2 / SAMPLE_RATE, max(score_people(self._client.embed(audio), prints, mic).values()),
                          int(np.sqrt((samples**2).mean()))))
        return found

    def embed(self, pcm: bytes) -> list[float]:
        return self._client.embed(pcm)

    def scores(self, embedding, mic: str) -> dict[int, float]:
        return score_people(embedding, self._store.all_prints(), mic)

    def identify(self, pcm: bytes, mic: str, limit: float = TURN_SILENCE_RMS) -> VoiceMatch:
        """Blocking; never raises."""
        audio, seconds = voiced_audio(pcm, limit)
        if seconds < MIN_SCORE_SPEECH_SECONDS:
            return VoiceMatch("too_short", seconds, mic)
        return self.compare(audio, seconds, mic)

    def compare(self, audio: bytes, seconds: float, mic: str) -> VoiceMatch:
        """How well voiced audio of any length (the service takes 0.5 s and up) fits
        the voices she knows. Blocking; never raises."""
        try:
            embedding = self._client.embed(audio)
        except Exception as error:
            logger.warning("voice id service unavailable: %s", error)
            return VoiceMatch("unavailable", seconds, mic)
        try:
            prints = self._store.all_prints()
        except Exception as error:
            logger.warning("voice id could not read voiceprints: %s", error)
            return VoiceMatch("unavailable", seconds, mic)
        if not prints:
            return VoiceMatch("no_prints", seconds, mic, embedding=embedding)
        scores = score_people(embedding, prints, mic)
        names = {p.person_id: p.name for p in prints}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else (None, None)
        levels = self._levels_for(best[0])
        return VoiceMatch(
            "scored", seconds, mic,
            best_person_id=best[0], best_name=names[best[0]], best_score=best[1],
            second_person_id=second[0],
            second_name=names.get(second[0]) if second[0] is not None else None,
            second_score=second[1],
            scores=scores, embedding=embedding,
            strong_level=levels.strong, between_level=levels.between,
        )
