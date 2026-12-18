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
    chunker.feed("Complete. ")
    assert chunker.flush() is None


def test_flush_clears_the_buffer():
    chunker = SentenceChunker()
    chunker.feed("leftover")
    chunker.flush()
    assert chunker.flush() is None


def test_decimal_point_is_not_a_sentence_end():
    chunker = SentenceChunker()
    assert chunker.feed("The value is 3.14. Next") == ["The value is 3.14."]


def test_dots_inside_a_link_target_are_not_sentence_ends():
    chunker = SentenceChunker()
    assert chunker.feed("See [the docs](https://example.com/a.b) now. ") == [
        "See [the docs](https://example.com/a.b) now."
    ]


def test_punctuation_at_end_of_buffer_waits_for_the_next_delta():
    chunker = SentenceChunker()
    assert chunker.feed("Pi is 3.") == []
    assert chunker.feed("14. Yes") == ["Pi is 3.14."]
    assert chunker.flush() == "Yes"


def test_closing_marks_after_punctuation_end_the_sentence():
    chunker = SentenceChunker()
    assert chunker.feed('**Yes.** She said "ok." Then (fine.) go') == [
        "**Yes.**",
        'She said "ok."',
        "Then (fine.)",
    ]


def test_short_sentence_is_joined_to_the_next():
    # The voice garbles a name at the end of a very short sentence ("Sure, Rick.").
    chunker = SentenceChunker(min_words=4)
    assert chunker.feed("Sure, Rick. ") == []
    assert chunker.feed("Jaden is your son. ") == ["Sure, Rick. Jaden is your son."]


def test_short_sentences_keep_joining_until_long_enough():
    chunker = SentenceChunker(min_words=4)
    assert chunker.feed("Okay. Sure. Let me check that. Done") == ["Okay. Sure. Let me check that."]


def test_long_sentences_are_not_joined():
    chunker = SentenceChunker(min_words=4)
    assert chunker.feed("This one is long enough. So is this one. ") == [
        "This one is long enough.",
        "So is this one.",
    ]


def test_flush_returns_a_held_short_sentence():
    chunker = SentenceChunker(min_words=4)
    chunker.feed("Got it, Rick. ")
    assert chunker.flush() == "Got it, Rick."
    assert chunker.flush() is None


def test_flush_joins_a_held_sentence_to_the_trailing_text():
    chunker = SentenceChunker(min_words=4)
    chunker.feed("Hi. there friend")
    assert chunker.flush() == "Hi. there friend"
