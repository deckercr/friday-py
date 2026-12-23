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
# Always weather: a degree sign, mph, km/h, miles per hour, "% chance", "% humidity",
# a high/low figure, and a bare uppercase F/C (not glued to a word or a dot, and
# not a seat/row label).
_WEATHER_RE = re.compile(
    rf"({_NUMBER})\s*(?i:°\s*[FC]?|mph\b|km/h|miles?\s+per\s+hour\b"
    rf"|(?:%|percent)\s+(?:chance|humidity)\b)"
    rf"|(?i:\b(?:high|low)s?\s+(?:of\s+|around\s+|near\s+|is\s+|will\s+be\s+)?)({_NUMBER})"
    rf"|(?<![\w.])({_NUMBER})\s?[FC]\b(?!['-])"
)
_LABEL_BEFORE_RE = re.compile(r"\b(?:seat|row|gate|room|apt|unit|terminal|car|bay)\s+$", re.IGNORECASE)
# "degrees" is also an angle: weather unless the sentence has an angle word.
_DEGREES_RE = re.compile(rf"({_NUMBER})\s*degrees?\b", re.IGNORECASE)
_ANGLE_RE = re.compile(
    r"\b(?:rotat|angle|tilt|spin|radian|axis|axes|clockwise|counterclockwise)\w*"
    r"|\bturn(?:s|ed|ing)?\s+(?:it\s+|the\s+\w+\s+)?(?:\d|by\b|left\b|right\b|around\b)"
    r"|\bdegrees?\s+turn\b",
    re.IGNORECASE)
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
        figures = []
        for m in _WEATHER_RE.finditer(sentence):
            if m.group(3) and _LABEL_BEFORE_RE.search(sentence[:m.start(3)]):
                continue
            figures.append(m.group(1) or m.group(2) or m.group(3))
        if not _ANGLE_RE.search(sentence):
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
