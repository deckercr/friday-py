"""Turns an unknown voice that keeps talking into a guest."""
import math
from datetime import datetime

GUEST_MIN_TURNS = 2
GUEST_MIN_SECONDS = 5.0
GUEST_SAME_VOICE = 0.5  # cosine; every member of a cluster must be this close

Turn = tuple[datetime, list[float], float]


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class GuestTracker:
    """Groups one session's unknown-voice turns by voice, per conversation."""

    def __init__(self) -> None:
        self._conversation_id: int | None = None
        self._clusters: list[list[tuple[Turn, str]]] = []

    def add(
        self, conversation_id: int, at: datetime, mic: str, embedding: list[float], seconds: float
    ) -> list[Turn] | None:
        """Returns a cluster's turns once it has enough of them, then forgets it."""
        if conversation_id != self._conversation_id:
            self._conversation_id, self._clusters = conversation_id, []
        turn = (at, embedding, seconds)
        for cluster in self._clusters:
            if cluster[0][1] == mic and all(
                _cosine(embedding, member[0][1]) >= GUEST_SAME_VOICE for member in cluster
            ):
                cluster.append((turn, mic))
                break
        else:
            cluster = [(turn, mic)]
            self._clusters.append(cluster)
        if len(cluster) >= GUEST_MIN_TURNS and sum(m[0][2] for m in cluster) >= GUEST_MIN_SECONDS:
            self._clusters.remove(cluster)
            return [m[0] for m in cluster]
        return None
