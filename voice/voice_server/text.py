"""Text fixes applied before GPT-SoVITS speaks a sentence."""
import re

# GPT-SoVITS often blurs "I'm" into "M"; "I am" is always clear.
_IM = re.compile(r"\bI['’]m\b")

# GPT-SoVITS spells out any word of 3 letters or fewer that is missing from
# its pronouncing dictionary ("aww" -> "A, W, W"), and garbles longer stretched
# words ("sooo"). Shrinking a run of 3+ identical letters to one gives the
# dictionary word back. All-caps words such as "III" and "WWW" are left alone.
_WORD = re.compile(r"[A-Za-z]+")
_STRETCHED = re.compile(r"([a-z])\1{2,}", re.IGNORECASE)
# Short forms the dictionary lacks, mapped to ones it has.
_SHORT_FORMS = {"aww": "aw", "m": "mm"}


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
    text = _WORD.sub(_unstretch, _IM.sub("I am", text))
    return " ".join(text.split())
