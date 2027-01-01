_SENTENCE_ENDINGS = (".", "!", "?", "\n")
_CLOSERS = "*_)]\"'`"


class SentenceChunker:
    """Cuts streamed text into sentences. A sentence of fewer than min_words
    words is held and joined to the next one: the voice garbles a name at the
    end of a very short sentence ("Sure, Rick." heard right 11/18 times alone,
    16/18 joined to the next)."""

    def __init__(self, min_words: int = 1):
        self._buffer = ""
        self._held = ""
        self._min_words = min_words

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        sentences = []
        while True:
            cut = self._find_boundary(self._buffer)
            if cut is None:
                break
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:]
            if not sentence:
                continue
            if self._held:
                sentence = f"{self._held} {sentence}"
            if len(sentence.split()) < self._min_words:
                self._held = sentence
            else:
                self._held = ""
                sentences.append(sentence)
        return sentences

    def flush(self) -> str | None:
        remainder = " ".join(part for part in (self._held, self._buffer.strip()) if part)
        self._buffer = self._held = ""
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
