"""When the graphics card has been hot long enough for Friday to say so, and cool again long enough."""
WARN_C = 87        # the card holds itself near 83 under a long load; it slows itself at 95
COOL_C = 80
WARN_AFTER_SECONDS = 30.0
COOL_AFTER_SECONDS = 30.0
REMIND_SECONDS = 600.0
CHECK_SECONDS = 10.0
GAP_SECONDS = 60.0  # after this long without a reading (the laptop slept), start over


def warning_text(temp_c: int) -> str:
    """As the backend says it (backend/app/heat.py)."""
    return (f"My graphics card is at {temp_c} degrees and has been hot for a while. "
            "You may want to check on me.")


def all_clear_text(temp_c: int) -> str:
    return f"My graphics card has cooled down to {temp_c} degrees. All is well again."


class HeatWatch:
    def __init__(self):
        self._hot_since: "float | None" = None
        self._cool_since: "float | None" = None
        self._warned_at: "float | None" = None  # None again once the all clear came
        self._read_at: "float | None" = None

    def reading(self, temp_c: "int | None", now: float) -> "str | None":
        """"hot" when it is time to warn, "cool" when it is time for the all clear.
        A temperature of None (no answer, no sensor) changes nothing."""
        if temp_c is None:
            return None
        if self._read_at is not None and now - self._read_at > GAP_SECONDS:
            self._hot_since = self._cool_since = None
        self._read_at = now
        self._hot_since = None if temp_c < WARN_C else now if self._hot_since is None else self._hot_since
        self._cool_since = None if temp_c >= COOL_C else now if self._cool_since is None else self._cool_since
        if self._cool_since is not None and self._warned_at is not None and now - self._cool_since >= COOL_AFTER_SECONDS:
            self._warned_at = None
            return "cool"
        if self._hot_since is None or now - self._hot_since < WARN_AFTER_SECONDS:
            return None
        if self._warned_at is not None and now - self._warned_at < REMIND_SECONDS:
            return None
        self._warned_at = now
        return "hot"
