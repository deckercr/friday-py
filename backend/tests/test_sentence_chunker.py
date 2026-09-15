from app.sentence_chunker import SentenceChunker


def test_feed_returns_nothing_until_a_boundary_is_seen():
    chunker = SentenceChunker()
    assert chunker.feed("Hello wor") == []
    assert chunker.feed("ld, how") == []


def test_feed_returns_completed_sentence_once_boundary_seen():
    chunker = SentenceChunker()
    assert chunker.feed("Hello world") == []
    assert chunker.feed(". How are you") == ["Hello world."]


def test_feed_returns_multiple_sentences_from_one_delta():
    chunker = SentenceChunker()
    assert chunker.feed("First. Second. Third") == ["First.", "Second."]


def test_flush_returns_trailing_buffered_text():
    chunker = SentenceChunker()
    chunker.feed("trailing text")
    assert chunker.flush() == "trailing text"


def test_flush_returns_none_when_buffer_is_empty():
    chunker = SentenceChunker()
    chunker.feed("Complete.")
    assert chunker.flush() is None


def test_flush_clears_the_buffer():
    chunker = SentenceChunker()
    chunker.feed("leftover")
    chunker.flush()
    assert chunker.flush() is None
