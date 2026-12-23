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
# Always weather: a degree sign, mph, km/h, "% chance", and a bare uppercase F/C.
_WEATHER_RE = re.compile(
    rf"({_NUMBER})\s*(?i:°\s*[FC]?|mph\b|km/h|(?:%|percent)\s+chance\b)"
    rf"|({_NUMBER})[FC]\b"
)
# "degrees" is also an angle: weather only with a temperature cue and no angle word.
_DEGREES_RE = re.compile(rf"({_NUMBER})\s*degrees?\b", re.IGNORECASE)
_TEMP_CUE_RE = re.compile(
    r"°|\b[FC]\b|\b(?:Fahrenheit|Celsius|temperature|outside|weather|high|low|feels"
    r"|warm|cold|hot|forecast)\b", re.IGNORECASE)
_ANGLE_RE = re.compile(r"\b(?:rotat|angle|turn|tilt|spin)\w*", re.IGNORECASE)
_PERCENT_RE = re.compile(rf"({_NUMBER})\s*(?:%|percent\b)", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<![\d.])(0\.\d+)(?!\.?\d)")
_VOICE_WORD_RE = re.compile(r"\b(?:match(?:es|ed)?|voices?|scores?|levels?)\b", re.IGNORECASE)


def _round(x: float) -> int:
    return math.floor(x + 0.5)


class TruthCheck:
    """sources back both kinds of figure (the user's words, tool results);
    voice_sources (the Now and Voice ID line) back voice figures only, so a
    date or a match level never vouches for a temperature."""

    def __init__(self, sources: list[str], voice_sources: list[str] = ()):
        self._weather: set[int] = set()
        self._ints: set[int] = set()
        self._decimals: set[str] = set()
        for text in sources:
            self.add(text)
        for text in voice_sources:
            self._add_voice(text)

    def add(self, text: str) -> None:
        for found in _NUMBER_RE.findall(text):
            self._weather.add(_round(float(found)))
        self._add_voice(text)

    def _add_voice(self, text: str) -> None:
        for found in _NUMBER_RE.findall(text):
            x = float(found)
            self._ints.add(_round(x))
            if 0 <= x <= 1:
                self._ints.add(_round(x * 100))
                self._decimals.add(f"{x:.2f}")

    def check(self, sentence: str) -> str | None:
        """"weather" or "voice" when the sentence holds a live figure that no
        source backs, else None."""
        figures = [a or b for a, b in _WEATHER_RE.findall(sentence)]
        if _TEMP_CUE_RE.search(sentence) and not _ANGLE_RE.search(sentence):
            figures += _DEGREES_RE.findall(sentence)
        if any(_round(float(f)) not in self._weather for f in figures):
            return "weather"
        if not _VOICE_WORD_RE.search(sentence):
            return None
        # A "% chance" is weather (already checked), not a voice percentage.
        rest = _WEATHER_RE.sub(" ", sentence)
        if any(_round(float(p)) not in self._ints for p in _PERCENT_RE.findall(rest)):
            return "voice"
        for d in _DECIMAL_RE.findall(rest):
            if f"{float(d):.2f}" not in self._decimals and _round(float(d) * 100) not in self._ints:
                return "voice"
        return None
