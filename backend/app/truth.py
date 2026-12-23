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
CLAIM_NOTE = (
    "You said a change happened (to voice ID or a name), but no tool made it. "
    "Call the tool that makes the change now, or say plainly that it hasn't happened."
)
NOT_MADE_TEXT = "I haven't made that change."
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
_VOICE_WORD_RE = re.compile(r"\b(?:match(?:es|ed)?|voices?|scores?|levels?|this\s+turn)\b", re.IGNORECASE)


_UNITS = {
    w: n for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())
}
_TENS = {w: 20 + 10 * n for n, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_UNIT_ALT = "|".join(sorted(_UNITS, key=len, reverse=True))
_TENS_ALT = "|".join(_TENS)
_DIGIT_ALT = "zero|one|two|three|four|five|six|seven|eight|nine"
_INT_WORDS = (
    rf"(?:(?:one|a)\s+hundred|(?:{_TENS_ALT})(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
    rf"|(?:{_UNIT_ALT}))"
)
_NUMBER_WORDS_RE = re.compile(
    rf"\b(?:(?P<int>{_INT_WORDS})(?P<dec>\s+point(?:\s+(?:{_DIGIT_ALT})\b)+)?"
    rf"|(?P<only>point(?:\s+(?:{_DIGIT_ALT})\b)+))(?![\w-]*\w)",
    re.IGNORECASE)
_DIGIT_WORD = {w: str(n) for n, w in enumerate(_DIGIT_ALT.split("|"))}


def _int_value(words: str) -> int:
    parts = re.split(r"[-\s]+", words.lower())
    if parts[-1] == "hundred":
        return 100
    return sum(_TENS.get(p, _UNITS.get(p, 0)) for p in parts)


def _decimal_digits(words: str) -> str:
    return "".join(_DIGIT_WORD[w] for w in words.lower().split()[1:])


def words_to_digits(text: str) -> str:
    """Spelled-out numbers (zero to ninety-nine, a hundred, "point" decimals)
    as digits, so the figure checks see "forty-seven percent" as 47 percent.
    Other words are left alone."""
    def convert(m: re.Match) -> str:
        if m.group("only"):
            return "0." + _decimal_digits(m.group("only"))
        value = str(_int_value(m.group("int")))
        if m.group("dec"):
            return value + "." + _decimal_digits(m.group("dec").strip())
        return value
    return _NUMBER_WORDS_RE.sub(convert, text)


# A claim that a voice change happened (past or perfect tense), and the tool
# that must have succeeded this turn for the claim to be true.
# Voice-ID phrases only: "voice", "match", "sample" or "level" alone are just as
# often about code, audio or detail ("the sample rate", "the match is now complete").
_CONTEXT_RE = re.compile(
    r"\b(?:(?:strong|in-between|between)\s+(?:match\s+)?levels?|match\s+levels?|voice\s+id)\b",
    re.IGNORECASE)
_SAMPLE_RE = re.compile(r"\b(?:voice|learned)\s+samples?\b", re.IGNORECASE)
_NAME_RE = re.compile(r"\bname\b", re.IGNORECASE)
_PAST = r"(?:I'?ve|I have|I just|I|has been|have been|was|were|is now|are now|now)"
_CLAIMS = (
    ("propose_match_level", re.compile(
        rf"\b(?:I'?ve|I have|I just|I|has been|have been|was)\s+proposed\b"
        r"|(?:^|[.!:]\s+)(?:Done[.,!]?\s+)?Proposed\b", re.IGNORECASE), _CONTEXT_RE),
    # "I tried to raise it, but..." is honest after any attempt, even a refused one.
    ("tried:", re.compile(r"\bI\s+(?:tried|attempted)\s+to\b", re.IGNORECASE), _CONTEXT_RE),
    ("tried:", re.compile(r"\b(?:couldn'?t|could not|can'?t|wasn'?t able to)\s+(?:verify|confirm|recogni[sz]e)\s+"
                          r"(?:your|his|her|their)\s+voice\b", re.IGNORECASE), re.compile(r".")),
    ("confirm_match_level", re.compile(
        rf"\b(?:is|are)\s+now\b|\b{_PAST}\s+(?:set|changed|lowered|raised|applied|updated)\b",
        re.IGNORECASE), _CONTEXT_RE),
    ("undo_match_level", re.compile(
        r"\b(?:undone|undid|reverted)\b|\b(?:is|are|was|now|it'?s|been|put\s+\w+)\s+back\s+to\b",
        re.IGNORECASE), _CONTEXT_RE),
    ("learn_voice_from_conversation", re.compile(
        rf"\b(?:I'?ve|I have|I|has been|have been|was)\s+(?:added|learned)\b", re.IGNORECASE), _SAMPLE_RE),
    # "Your name is set", "I've changed your name": only set_my_name makes that
    # true. "I'll call you Rick from now on" is a promise, not a claim.
    ("set_my_name", re.compile(
        r"\b(?:I'?ve|I have|I just|I)\s+(?:set|changed|updated|saved|stored)\s+your\s+name\b"
        r"|\byour\s+name\s*(?:is|'s|has\s+been|have\s+been|was|'?s\s+been|is\s+now|'?s\s+now)\s+(?:now\s+)?"
        r"(?:set|changed|updated|saved|stored)\b"
        r"|\byour\s+name(?:\s+is|'s)\s+now\b", re.IGNORECASE), _NAME_RE),
    ("forget_learned_voice", re.compile(
        rf"\b(?:I'?ve|I have|I|has been|have been|was)\s+(?:forgot(?:ten)?|removed|deleted)\b", re.IGNORECASE), _SAMPLE_RE),
)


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
        self._ran: set[str] = set()
        self._tried: set[str] = set()
        for text in sources:
            self.add(text)
        for text in voice_sources:
            self._add_voice(text)

    def ran(self, tool_name: str) -> None:
        """A tool finished with status ok this turn."""
        self._ran.add(tool_name)

    def tried(self, tool_name: str) -> None:
        """A tool was called this turn, whatever came of it."""
        self._tried.add(tool_name)

    def add(self, text: str) -> None:
        text = words_to_digits(text)
        for found in _NUMBER_RE.findall(text):
            self._weather.add(_round(float(found)))
        self._add_voice(text)

    def _add_voice(self, text: str) -> None:
        text = words_to_digits(text)
        for found in _NUMBER_RE.findall(text):
            x = float(found)
            self._ints.add(_round(x))
            if 0 <= x <= 1:
                self._ints.add(_round(x * 100))
                self._decimals.add(f"{x:.2f}")

    def check(self, sentence: str) -> str | None:
        """"weather" or "voice" when the sentence holds a live figure that no
        source backs, "claim" when it says a voice change happened that no tool
        did this turn, else None."""
        sentence = words_to_digits(sentence)
        kind = self._figure_kind(sentence)
        if kind is not None:
            return kind
        if sentence.rstrip().endswith("?"):
            return None
        for tool, pattern, context in _CLAIMS:
            done = bool(self._tried) if tool == "tried:" else tool in self._ran
            if not done and pattern.search(sentence) and context.search(sentence):
                return "claim"
        return None

    def _figure_kind(self, sentence: str) -> str | None:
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
