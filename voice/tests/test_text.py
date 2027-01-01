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
    assert prepare("It has pg18.") == "It has pg 18."


@pytest.mark.parametrize("written, said", [
    ("I run on Qwen4-35B-A3B, served by Strata.", "I run on Qwen... 4, served by Strata."),
    ("My model is Qwen4.", "My model is Qwen... 4."),
    ("Qwen 4 and Qwen3.5 are models.", "Qwen... 4 and Qwen... 3.5 are models."),
    ("Qwen Code is open.", "Qwen Code is open."),
    ("Pages 4-35, a 24-hour RTX-3090 test", "Pages 4 35, a 24 hour RTX 3090 test"),
])
def test_her_model_and_numbers_do_not_run_together(written, said):
    assert prepare(written) == said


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
    ("It's 9:00 a.m. Let's go.", "It's nine A M. Let's go."),
    ("It's 12:00 PM, or 9:00.", "It's twelve P M, or nine o'clock."),
    ("The 15:40 train", "The fifteen forty train"),
    ("It took 1:20:35, ratio 4:3", "It took 1:20:35, ratio 4:3"),
])
def test_times_are_written_out(written, said):
    assert prepare(written) == said


@pytest.mark.parametrize("written, said", [
    ("You can bring it back with /resume if you need to.", "You can bring it back with rezoom if you need to."),
    ("Type `/Resume` there.", "Type `rezoom` there."),
    ("Type /resume.", "Type rezoom."),
    ("It's in /resume.pdf and /resume-old.pdf.", "It's in /resume.pdf and /resume-old.pdf."),
    # The voice tells these two apart by itself.
    ("Want to resume it? Your resume looks good.", "Want to resume it? Your resume looks good."),
    ("It's in documents/resume, not /resumes.", "It's in documents/resume, not /resumes."),
])
def test_the_resume_command_is_never_said_like_the_job_paper(written, said):
    assert prepare(written) == said
