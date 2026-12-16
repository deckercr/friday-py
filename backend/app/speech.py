"""Make streamed model text fit for text-to-speech.

FenceFilter works on the raw delta stream, before sentence chunking, because a
fenced code block can span many sentences and many deltas; to_speech cleans
inline markdown from one finished sentence."""
import re

FENCE = "```"


class FenceFilter:
    def __init__(self):
        self._in_fence = False
        self._pending = ""  # trailing backticks that may be the start of a fence

    def feed(self, delta: str) -> str:
        text = self._pending + delta
        self._pending = ""
        out = []
        i = 0
        while i < len(text):
            if text.startswith(FENCE, i):
                self._in_fence = not self._in_fence
                i += len(FENCE)
                continue
            rest = text[i:]
            if rest and set(rest) == {"`"}:  # 1-2 trailing backticks: wait for more
                self._pending = rest
                break
            if not self._in_fence:
                out.append(text[i])
            i += 1
        return "".join(out)

    def flush(self) -> str:
        pending, self._pending = self._pending, ""
        in_fence, self._in_fence = self._in_fence, False
        return "" if in_fence else pending


_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LINE_MARKERS = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1")


def to_speech(text: str) -> str:
    text = _LINK.sub(r"\1", text)
    text = _LINE_MARKERS.sub("", text)
    text = _EMPHASIS.sub(r"\2", text)
    text = text.replace("`", "")
    return " ".join(text.split())
