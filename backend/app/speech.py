"""Make streamed model text fit for text-to-speech.

FenceFilter works on the raw delta stream, before sentence chunking, because a
fenced code block can span many sentences and many deltas; to_speech cleans
inline markdown from one finished sentence."""
import re

_FENCE_CHARS = "`~"
_MIN_FENCE = 3


class FenceFilter:
    """Drops fenced code blocks (``` or ~~~, three or more) from the stream.

    A fence closes only at the start of a line, with the opening character
    repeated at least as many times, so a ```` block can show a ``` example.
    Text after a closing marker on the same line is spoken."""

    def __init__(self):
        self._fence = None  # (char, length) of the open fence's marker
        # Undecided tail: a marker run that may grow, or the current line
        # inside a fence (which may turn out to be the closing marker).
        self._pending = ""

    def feed(self, delta: str) -> str:
        text, self._pending = self._pending + delta, ""
        return self._scan(text, final=False)

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        out = self._scan(text, final=True)
        self._fence = None
        return out

    def _scan(self, text: str, final: bool) -> str:
        out = []
        i = 0
        while i < len(text):
            if self._fence:
                newline = text.find("\n", i)
                if newline == -1 and not final:
                    self._pending = text[i:]
                    break
                line_end = len(text) if newline == -1 else newline + 1
                char, length = self._fence
                start = i + len(text[i:line_end]) - len(text[i:line_end].lstrip(" \t"))
                run_end = _run_end(text, start, char)
                if run_end - start >= length:
                    self._fence = None
                    i = run_end
                else:
                    i = line_end
                continue
            ch = text[i]
            if ch in _FENCE_CHARS:
                run_end = _run_end(text, i, ch)
                if run_end == len(text) and not final:
                    self._pending = text[i:]  # the run may continue in the next delta
                    break
                if run_end - i >= _MIN_FENCE:
                    self._fence = (ch, run_end - i)
                else:
                    out.append(text[i:run_end])
                i = run_end
                continue
            out.append(ch)
            i += 1
        return "".join(out)


def _run_end(text: str, start: int, char: str) -> int:
    end = start
    while end < len(text) and text[end] == char:
        end += 1
    return end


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
