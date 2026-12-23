"""The truth check: a live figure (weather or voice match) in a sentence she
is about to speak must come from something she was given this turn or in the
last ten minutes (the user's words, the notes, a tool result). Ordinary numbers
never count."""
import math
import re

TRUTH_NOTE = (
    "You stated live information that no tool gave you this turn. "
    "Call the right tool now and answer from its result."
)
UNCHECKED_TEXT = "I couldn't check that just now."

_NUMBER = r"\d+(?:\.\d+)?"
_NUMBER_RE = re.compile(_NUMBER)
_WEATHER_RE = re.compile(
    rf"({_NUMBER})\s*(?:°\s*[FC]?|degrees?\b|mph\b|km/h|(?:%|percent)\s+chance\b)"
    rf"|({_NUMBER})[FC]\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(rf"({_NUMBER})\s*(?:%|percent\b)", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<![\d.])(0\.\d+)(?!\.?\d)")
_VOICE_WORD_RE = re.compile(r"\b(?:match|voice|score|level)", re.IGNORECASE)


def _round(x: float) -> int:
    return math.floor(x + 0.5)


class TruthCheck:
    def __init__(self, sources: list[str]):
        self._ints: set[int] = set()
        self._decimals: set[str] = set()
        for text in sources:
            self.add(text)

    def add(self, text: str) -> None:
        for found in _NUMBER_RE.findall(text):
            x = float(found)
            self._ints.add(_round(x))
            if 0 <= x <= 1:
                self._ints.add(_round(x * 100))
                self._decimals.add(f"{x:.2f}")

    def _backed_int(self, found: str) -> bool:
        return _round(float(found)) in self._ints

    def check(self, sentence: str) -> str | None:
        """"weather" or "voice" when the sentence holds a live figure that no
        source backs, else None."""
        weather = _WEATHER_RE.findall(sentence)
        if any(not self._backed_int(a or b) for a, b in weather):
            return "weather"
        if not _VOICE_WORD_RE.search(sentence):
            return None
        # A "% chance" is weather (already checked), not a voice percentage.
        without_weather = _WEATHER_RE.sub(" ", sentence)
        if any(not self._backed_int(p) for p in _PERCENT_RE.findall(without_weather)):
            return "voice"
        for d in _DECIMAL_RE.findall(without_weather):
            if f"{float(d):.2f}" not in self._decimals and not self._backed_int(str(float(d) * 100)):
                return "voice"
        return None
