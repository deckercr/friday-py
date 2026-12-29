import pytest

from voice_server.text import prepare


def test_keeps_contractions():
    # The pronunciation step now keeps apostrophes, so "I'm" is said as "I'm".
    assert prepare("Hi! I'm Friday, and you're Rick.") == "Hi! I'm Friday, and you're Rick."


def test_keeps_curly_apostrophes():
    assert prepare("I’m here") == "I’m here"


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


def test_separates_a_number_after_letters():
    # "Qwen4" otherwise becomes one unknown word, "Qwenfour".
    assert prepare("I run on Qwen4 and pg18.") == "I run on Qwen 4 and pg 18."


def test_leaves_ordinals_and_decades():
    assert prepare("The 1st try in the 90s, 3090 card") == "The 1st try in the 90s, 3090 card"


def test_capitalised_ally_is_read_as_the_name_allie():
    assert prepare("Ally is your daughter. I hope Ally's feeling better.") == \
        "Allie is your daughter. I hope Allie's feeling better."


def test_lowercase_ally_stays_the_word():
    assert prepare("She is a strong ally, an ALLY.") == "She is a strong ally, an ALLY."


@pytest.mark.parametrize("written, said", [
    ("It's 10:26 PM.", "It's ten twenty six P M."),
    ("Monday, December 28th, 10:32 pm", "Monday, December 28th, ten thirty two P M"),
    ("At 9:05 a.m. we go.", "At nine oh five A M we go."),
    ("It's 9:00 a.m.", "It's nine A M."),
    ("It's 12:00 PM, or 9:00.", "It's twelve P M, or nine o'clock."),
    ("The 15:40 train", "The fifteen forty train"),
    ("It took 1:20:35, ratio 4:3", "It took 1:20:35, ratio 4:3"),
])
def test_times_are_written_out(written, said):
    assert prepare(written) == said
