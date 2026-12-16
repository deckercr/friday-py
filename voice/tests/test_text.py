from voice_server.text import prepare


def test_expands_im():
    assert prepare("Hi! I'm Friday.") == "Hi! I am Friday."


def test_expands_curly_im():
    assert prepare("I’m here") == "I am here"


def test_leaves_other_words():
    assert prepare("Imagine I'mpossible") == "Imagine I'mpossible"


def test_collapses_whitespace():
    assert prepare("  a \n b ") == "a b"


def test_aww_is_not_spelled_out():
    # "aww" is not in the CMU dictionary, so GPT-SoVITS reads it "A, W, W".
    assert prepare("Aww, thanks!") == "Aw, thanks!"


def test_unstretches_drawn_out_words():
    assert prepare("Awww, sooo cute. Ahhh, nooo!") == "Aw, so cute. Ah, no!"


def test_stretched_hum_keeps_its_sound():
    assert prepare("Mmm, coffee. mmmm") == "Mm, coffee. mm"


def test_leaves_normal_double_letters():
    assert prepare("Look at all the cool trees") == "Look at all the cool trees"


def test_leaves_uppercase_runs():
    assert prepare("Henry III visited WWW.") == "Henry III visited WWW."
