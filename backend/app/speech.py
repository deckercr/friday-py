"""Make streamed model text fit for text-to-speech.

FenceFilter works on the raw delta stream, before sentence chunking, because a
fenced code block can span many sentences and many deltas; to_speech cleans
inline markdown from one finished sentence."""
import re

_FENCE_CHARS = "`~"
_MIN_FENCE = 3


_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


class ToolCallFilter:
    """Drops <tool_call>...</tool_call> blocks from the stream. Friday has no
    tools, but Qwen4 sometimes writes a call to one (memory_search) instead of
    answering; that markup must never be spoken or shown. `dropped` says
    whether anything was removed. An unclosed block is dropped at flush."""

    def __init__(self):
        self._inside = False
        self._pending = ""  # a tail that may be the start of a tag
        self.dropped = False

    def feed(self, delta: str) -> str:
        text, self._pending = self._pending + delta, ""
        out = []
        while text:
            tag = _TOOL_CLOSE if self._inside else _TOOL_OPEN
            at = text.find(tag)
            if at != -1:
                if not self._inside:
                    out.append(text[:at])
                self._inside = not self._inside
                self.dropped = True
                text = text[at + len(tag):]
                continue
            keep = _partial_tag_len(text, tag)
            if not self._inside:
                out.append(text[: len(text) - keep])
            self._pending = text[len(text) - keep:] if keep else ""
            break
        return "".join(out)

    def flush(self) -> str:
        out = "" if self._inside else self._pending
        self._inside, self._pending = False, ""
        return out


def _partial_tag_len(text: str, tag: str) -> int:
    """Length of the longest end of text that could be the start of tag."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if tag.startswith(text[-n:]):
            return n
    return 0


def strip_tool_calls(text: str) -> str:
    f = ToolCallFilter()
    return f.feed(text) + f.flush()


# A note to herself, like those in her history: "[After looking at their file]".
# A field to fill in, "[name of the file you read]", is none.
_NOTE = re.compile(r"\s*(?:your\s+answer\s+about\b.*\bnot\s+shown\b"
                   r"|(?:(?:after|while|now|still|just|again|I['’]m|I\s+am)\s+)*(?:looking|checking|reading|viewing|examining|seeing)\b"
                   r".*\b(?:files?|documents?|pictures?|photos?|images?|screens?|screenshots?)\b"
                   r"|I(?:['’]ve|\s+have)?\s+(?:(?:just|now|already)\s+)*(?:looked|checked|read|viewed|examined|saw|seen)\b"
                   r".*\b(?:files?|documents?|pictures?|photos?|images?|screens?|screenshots?)\b)", re.IGNORECASE)
_LONGEST_NOTE = 200


class NoteFilter:
    """Drops notes in brackets about looking at a file from the stream; other
    brackets, links and `code` stay. `found` keeps what was dropped."""

    def __init__(self):
        self._pending = ""  # from a "[" on, until it is clear what it is
        self.found: list[str] = []
        self._code = False  # between backticks, on one line
        self._last = ""

    def feed(self, delta: str) -> str:
        text, self._pending = self._pending + delta, ""
        return self._scan(text, final=False)

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        return self._scan(text, final=True)

    def _scan(self, text: str, final: bool) -> str:
        out, at = [], 0
        while (start := text.find("[", at)) != -1:
            out.append(self._pass(text[at:start]))
            if self._code:
                out.append(self._pass("["))
                at = start + 1
                continue
            inside = re.compile(r"[^\[\]\n]*").match(text, start + 1)
            end, at = inside.end(), start
            if end == len(text) and not final and end - start <= _LONGEST_NOTE:
                break
            closed = text[end:end + 1] == "]"
            if closed and end + 1 == len(text) and not final:
                break  # a link's address may follow
            if closed and end - start <= _LONGEST_NOTE and text[end + 1:end + 2] != "(" and _NOTE.match(inside[0]):
                self.found.append(inside[0])
                at = end + 1
                continue
            out.append(self._pass("["))
            at = start + 1
        else:
            return "".join([*out, self._pass(text[at:])])
        self._pending = text[at:]
        return "".join(out)


    def _pass(self, text: str) -> str:
        """Text that stays, watched for where `code` starts and ends."""
        for char in text:
            if char == "\n":
                self._code = False
            elif char == "`" and self._last != "`":  # a run of them counts once
                self._code = not self._code
            self._last = char
        return text


def strip_notes(text: str) -> str:
    """The same for a whole reply; code stays as it is."""
    def without(part: str) -> str:
        notes = NoteFilter()
        return notes.feed(part) + notes.flush()
    parts = re.split(r"(^[ \t]*(`{3,}|~{3,}).*?(?:^[ \t]*\2|\Z))", text, flags=re.DOTALL | re.MULTILINE)
    # Each fenced block comes as itself and its marker.
    return "".join(without(part) if n % 3 == 0 else part if n % 3 == 1 else "" for n, part in enumerate(parts))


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
