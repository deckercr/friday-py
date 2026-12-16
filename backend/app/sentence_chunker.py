_SENTENCE_ENDINGS = (".", "!", "?", "\n")
_CLOSERS = "*_)]\"'`"


class SentenceChunker:
    def __init__(self):
        self._buffer = ""

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        sentences = []
        while True:
            cut = self._find_boundary(self._buffer)
            if cut is None:
                break
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self) -> str | None:
        remainder = self._buffer.strip()
        self._buffer = ""
        return remainder or None

    @staticmethod
    def _find_boundary(text: str) -> int | None:
        # ".", "!" and "?" end a sentence only when whitespace follows, so
        # "3.14" and "example.com" stay whole; one at the very end of the
        # buffer waits for the next delta (flush() takes the final one).
        for i, ch in enumerate(text):
            if ch == "\n":
                return i + 1
            if ch in _SENTENCE_ENDINGS:
                end = i + 1
                while end < len(text) and text[end] in _CLOSERS:
                    end += 1  # **Yes.** / "Yes." / (yes.) close the sentence too
                if end < len(text) and text[end].isspace():
                    return end
        return None
