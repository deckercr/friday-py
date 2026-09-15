_SENTENCE_ENDINGS = (".", "!", "?", "\n")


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
        for i, ch in enumerate(text):
            if ch in _SENTENCE_ENDINGS:
                return i + 1
        return None
