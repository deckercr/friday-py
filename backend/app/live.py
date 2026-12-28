"""What changes by the hour: weather, the time and date, and how well a voice
matches. She has tools and a Now line for these, so what was once said about
them never comes back from her memory (it used to be repeated as current)."""
import re
from dataclasses import replace

from app.memory.recall import RecallResult

_I = re.IGNORECASE
WEATHER = re.compile(
    r"\b(?:weather|forecast|temperatures?|humidity|wind\s?chill|heat\s+index|uv\s+index)\b"
    r"|\b(?:is|will|gonna|going\s+to|does|did)\b[^.?!]{0,30}\b(?:rain|snow|storm|hail|drizzle|sunny|cloudy|windy|foggy|humid|freeze|freezing)(?:ing|y)?\b"
    r"|\bhow\s+(?:hot|cold|warm|chilly|windy|humid)\s+(?:is|will|does|was)\s+(?:it|the)\b"
    r"|\b(?:is|will|does)\s+it\s+(?:be\s+|get\s+|feel\s+)?(?:hot|cold|warm|chilly|nice|muddy|icy)\b[^.?!]{0,20}\b(?:out|outside|today|tonight|tomorrow)\b"
    r"|\bhow(?:'s|\s+is)\s+it\s+(?:look(?:ing)?\s+)?(?:out(?:side)?)\b"
    r"|\b(?:need|bring|take|wear)\s+(?:an?\s+|my\s+)?(?:umbrella|coat|jacket|raincoat)\b", _I)
CLOCK = re.compile(
    r"\bwhat(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?(?:time|date)\b(?!\s+(?:of|for|does|do|did|should|was|will|is\s+(?:my|the|our)|to)\b)"
    r"|\bwhat\s+(?:day|month|year)\s+(?:is\s+(?:it|today)|are\s+we)\b|\btoday'?s\s+date\b|\b(?:have|got)\s+the\s+time\b"
    r"|\b(?:tell|give)\s+me\s+the\s+(?:time|date)\b", _I)
VOICE = re.compile(
    r"\b(?:match|voice)\s+(?:score|percentage|level|match)s?\b|\bhow\s+(?:well|good|close)\b[^.?!]{0,30}\b(?:match|voice)\b"
    r"|\b(?:strong|in-between)\s+(?:match\s+)?level\b", _I)
_FIGURE = re.compile(r"\d\s*(?:°|degrees?\b|mph\b|%|percent\b)", _I)


def asks_live(text: str) -> bool:
    return any(p.search(text or "") for p in (WEATHER, CLOCK, VOICE))


def _live_fact(text: str) -> bool:
    return bool(_FIGURE.search(text) and (WEATHER.search(text) or VOICE.search(text)))


def without_live(result: RecallResult) -> RecallResult:
    """What was recalled, less earlier weather, times and voice matches."""
    return replace(result, facts=[f for f in result.facts if not _live_fact(f.text)],
                   snippets=[s for s in result.snippets if not asks_live(s.user_text)])
