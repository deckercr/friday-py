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
# Underscore emphasis only around a single word with no inner underscore and
# a single marker (_two_), so identifiers like my_var_name and __init__ are
# never touched; models use ** for emphasis far more than _.
_UNDERSCORE_EMPHASIS = re.compile(r"(?<![\w_])_([^\W_]+)_(?![\w_])")


def to_speech(text: str) -> str:
    text = _LINK.sub(r"\1", text)
    text = _LINE_MARKERS.sub("", text)
    text = _UNDERSCORE_EMPHASIS.sub(r"\1", text)
    # Asterisks are never worth speaking, paired (**bold**) or left unpaired
    # when the sentence splitter cuts a bold phrase in two.
    text = text.replace("`", "").replace("*", "")
    return " ".join(text.split())
