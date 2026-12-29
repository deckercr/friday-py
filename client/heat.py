"""When the graphics card has been hot long enough for Friday to say so."""
WARN_C = 87        # the card holds itself near 83 under a long load; it slows itself at 95
COOL_C = 80
WARN_AFTER_SECONDS = 30.0
REMIND_SECONDS = 600.0
CHECK_SECONDS = 10.0
GAP_SECONDS = 60.0  # after this long without a reading (the laptop slept), start over


def warning_text(temp_c: int) -> str:
    """As the backend says it (backend/app/heat.py)."""
    return (f"My graphics card is at {temp_c} degrees and has been hot for a while. "
            "You may want to check on me.")


class HeatWatch:
    def __init__(self):
        self._hot_since: "float | None" = None
        self._warned_at: "float | None" = None
        self._read_at: "float | None" = None

    def reading(self, temp_c: "int | None", now: float) -> bool:
        """True when it is time to warn. None (no answer, no sensor) changes nothing."""
        if temp_c is None:
            return False
        if self._read_at is not None and now - self._read_at > GAP_SECONDS:
            self._hot_since = None
        self._read_at = now
        if temp_c < COOL_C:
            self._warned_at = None
        if temp_c < WARN_C:
            self._hot_since = None
            return False
        if self._hot_since is None:
            self._hot_since = now
        if now - self._hot_since < WARN_AFTER_SECONDS:
            return False
        if self._warned_at is not None and now - self._warned_at < REMIND_SECONDS:
            return False
        self._warned_at = now
        return True
