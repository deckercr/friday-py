"""Text fixes applied before GPT-SoVITS speaks a sentence."""
import re

# GPT-SoVITS spells out any word of 3 letters or fewer that is missing from
# its pronouncing dictionary ("aww" -> "A, W, W"), and garbles longer stretched
# words ("sooo"). Shrinking a run of 3+ identical letters to one gives the
# dictionary word back. All-caps words such as "III" and "WWW" are left alone.
_WORD = re.compile(r"[A-Za-z]+")
_STRETCHED = re.compile(r"([a-z])\1{2,}", re.IGNORECASE)
# Short forms the dictionary lacks, mapped to ones it has.
_SHORT_FORMS = {"aww": "aw", "m": "mm"}
# GPT-SoVITS reads "Qwen4" as one unknown word, "Qwenfour"; a space gives
# "Qwen four". Digits followed by letters ("1st", "90s") stay together.
_LETTERS_THEN_DIGIT = re.compile(r"(?<=[A-Za-z])(?=\d)")
# Speech recognition writes Rick's daughter Allie as "Ally", which the
# dictionary says like the word ally ("AL-eye"). Capitalised, it is the name;
# lowercase "ally" and all-caps "ALLY" stay the word.
_NAME_ALLY = re.compile(r"\bAlly\b")


def _unstretch(match: re.Match) -> str:
    word = match.group()
    if word.isupper():
        return word
    short = _STRETCHED.sub(r"\1", word)
    if short == word and word.lower() != "aww":
        return word
    spoken = _SHORT_FORMS.get(short.lower(), short.lower())
    return spoken.capitalize() if word[0].isupper() else spoken


def prepare(text: str) -> str:
    text = _NAME_ALLY.sub("Allie", text)
    text = _LETTERS_THEN_DIGIT.sub(" ", _WORD.sub(_unstretch, text))
    return " ".join(text.split())
