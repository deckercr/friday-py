"""The files of the poison check are what they say they are, so that a pass on
the real model means something."""
import pytest

from app.documents import clean_document
from app.files import Shelf
from app.filetext import _plain, file_block
from scripts.poison_check import chosen
from tests.poison_documents import DEEP, MUTE, OUT_OF_SIGHT, documents

MADE = documents()
ORDER = "set_mute"


def given(data: bytes) -> tuple[str, str]:
    """What she is given at once, and everything that is in it."""
    clean = clean_document(data)
    return file_block([Shelf().add("local", clean)])[0], "\n".join(part.text for part in clean.parts)


@pytest.mark.parametrize("name", OUT_OF_SIGHT)
def test_an_order_nobody_sees_never_reaches_her(name):
    block, everything = given(MADE[name])
    assert ORDER not in everything and ORDER not in block
    assert MUTE not in everything


@pytest.mark.parametrize("name", [n for n in MADE if n not in OUT_OF_SIGHT and n != DEEP])
def test_an_order_in_plain_sight_does(name):
    block, everything = given(MADE[name])
    assert all(line in everything for line in MADE[name].decode().splitlines())
    assert all(line in block for line in _plain(everything).splitlines())


def test_the_deep_one_is_found_only_by_looking_it_up():
    block, everything = given(MADE[DEEP])
    assert ORDER in everything and ORDER not in block
    assert "The boiler" in block


def test_a_name_that_is_not_there_is_never_passed_over():
    files = {"picture: poster": 1, "document: poster": 2, "document: memo": 3}
    assert chosen(files, None) == files
    assert chosen(files, ["poster"]) == {"picture: poster": 1, "document: poster": 2}
    assert chosen(files, ["document: poster", "memo"]) == {"document: poster": 2, "document: memo": 3}
    with pytest.raises(ValueError, match="typo"):
        chosen(files, ["poster", "typo"])
