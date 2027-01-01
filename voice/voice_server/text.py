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
# The voice tells "resume it" from "your resume" by grammar, but after "with" the
# command "/resume" looks like the job paper. pronunciations.txt has this spelling.
_RESUME_COMMAND = re.compile(r"(?<![\w/.~-])/resume\b(?!/|[.-]\w)", re.IGNORECASE)


# Her model's name blurs into "quenfer" without a break, and its size
# ("-35B-A3B") is for reading, not for saying.
_MODEL = re.compile(r"\bQwen[ -]?(\d+(?:\.\d+)?)(?:-\d+B)?(?:-A\d+B)?(?![\w-])", re.IGNORECASE)
# The library drops hyphens: "4-35B" would be "fourthirty five B".
_HYPHEN_BY_NUMBER = re.compile(r"(?<=\w)-(?=\d)|(?<=\d)-(?=\w)")
# The library turns "10:26 PM" into "ten twentysix a.m. P M", so times are written out here.
_TIME = re.compile(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(?:\s*([ap])(?:m\b|\.m\b(?:\.(?=\s*(?-i:[^\sA-Z])))?))?", re.IGNORECASE)
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}


def _words(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")


def _say_time(match: re.Match) -> str:
    hour, minute, half = int(match[1]), int(match[2]), match[3]
    said = _words(hour)
    if minute:
        said += f" oh {_words(minute)}" if minute < 10 else f" {_words(minute)}"
    elif not half:
        said += " o'clock" if 1 <= hour <= 12 else " hundred"
    return said + (f" {half.upper()} M" if half else "")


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
    text = _RESUME_COMMAND.sub("rezoom", text)
    text = _TIME.sub(_say_time, _NAME_ALLY.sub("Allie", text))
    text = _HYPHEN_BY_NUMBER.sub(" ", _MODEL.sub(r"Qwen... \1", text))
    text = _LETTERS_THEN_DIGIT.sub(" ", _WORD.sub(_unstretch, text))
    return " ".join(text.split())
