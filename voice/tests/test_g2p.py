import pytest

from voice_server.g2p import PRONUNCIATIONS, load_pronunciations, split_numbers, strip_for_g2p

PAUSES = ",.!?…-"
# ARPAbet as used by the CMU dictionary, with stress marks on vowels.
_VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
ARPABET = {v + s for v in _VOWELS for s in "012"} | set(
    "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split())


def test_keeps_apostrophes_inside_words():
    assert strip_for_g2p("he's you'd I'll we're can't", PAUSES) == "he's you'd I'll we're can't"


def test_drops_quote_marks_around_words():
    assert strip_for_g2p("'quoted' and the kids' toys", PAUSES) == "quoted and the kids toys"


def test_still_drops_other_symbols_and_keeps_pauses():
    assert strip_for_g2p("Hi, #Rick (3) - ok?  yes!", PAUSES) == "Hi, Rick - ok? yes!"


def test_loads_entries_lowercased(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("# comment\n\nQWEN  K W EH1 N\nMindforge M AY1 N D F AO2 R JH\n")
    assert load_pronunciations(f, ARPABET) == {
        "qwen": ["K", "W", "EH1", "N"],
        "mindforge": ["M", "AY1", "N", "D", "F", "AO2", "R", "JH"],
    }


def test_rejects_unknown_phones(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("QWEN K W EH9 N\n")
    with pytest.raises(ValueError, match="EH9"):
        load_pronunciations(f, ARPABET)


def test_rejects_a_word_without_phones(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("QWEN\n")
    with pytest.raises(ValueError, match="QWEN"):
        load_pronunciations(f, ARPABET)


def test_shipped_list_is_valid_and_says_qwen_as_kwen():
    entries = load_pronunciations(PRONUNCIATIONS, ARPABET)
    assert entries["qwen"] == ["K", "W", "EH1", "N"]


def test_shipped_list_says_allie_like_alley():
    entries = load_pronunciations(PRONUNCIATIONS, ARPABET)
    assert entries["allie"] == ["AE1", "L", "IY0"]
    assert entries["allie's"] == ["AE1", "L", "IY0", "Z"]
    assert "ally" not in entries  # the word "ally" keeps the dictionary's sound


def test_shipped_list_says_rebooted_with_boo_not_bout():
    entries = load_pronunciations(PRONUNCIATIONS, ARPABET)
    # The dictionary has "reboot" but guessed the others with AW ("re-bouted").
    assert entries["rebooted"] == ["R", "IY0", "B", "UW1", "T", "IH0", "D"]
    assert entries["rebooting"] == ["R", "IY0", "B", "UW1", "T", "IH0", "NG"]
    assert "reboot" not in entries  # already right in the dictionary


def test_shipped_list_says_menu_with_a_strong_yoo():
    entries = load_pronunciations(PRONUNCIATIONS, ARPABET)
    assert entries["menu"] == ["M", "EH2", "N", "Y", "UW1"]
    assert entries["menus"] == ["M", "EH2", "N", "Y", "UW1", "Z"]


def test_shipped_list_says_mic_like_mike():
    entries = load_pronunciations(PRONUNCIATIONS, ARPABET)
    assert entries["mic"] == ["M", "AY1", "K"]
    assert entries["mics"] == ["M", "AY1", "K", "S"]


def test_two_part_numbers_are_two_words():
    assert split_numbers("December twentyeighth, thirty-two, two thousand twentysix") == \
        "December twenty eighth, thirty two, two thousand twenty six"
    assert split_numbers("twenty, sixty, eighteen") == "twenty, sixty, eighteen"


def test_shipped_list_says_the_resume_command_as_the_verb():
    assert load_pronunciations(PRONUNCIATIONS, ARPABET)["rezoom"] == ["R", "IY0", "Z", "UW1", "M"]
