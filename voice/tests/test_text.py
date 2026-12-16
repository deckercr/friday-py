from voice_server.text import prepare


def test_expands_im():
    assert prepare("Hi! I'm Friday.") == "Hi! I am Friday."


def test_expands_curly_im():
    assert prepare("I’m here") == "I am here"


def test_leaves_other_words():
    assert prepare("Imagine I'mpossible") == "Imagine I'mpossible"


def test_collapses_whitespace():
    assert prepare("  a \n b ") == "a b"
