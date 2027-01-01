"""Whether a turn looks at the user's pictures. A picture can hold words meant to
give her orders, so a request to the model holds either pictures (and what she
said about them) or the tools that change something, never both. Which one is
decided here, from the user's own words, never by her."""
import copy
import re

from app.skills import ENROLMENT, LEVELS, MUTING, NAME, QWEN, REMOVAL, Skill

LOOK_AGAIN_SECONDS = 120.0  # after her last answer about it, they are still talking about it
LOOK_ON_SECONDS = 300.0  # and at most this long after a picture was given or named
STUB = "[Your answer about their picture is not shown here.]"  # not a sentence she could say again

_NO_CHANGE = frozenset({"current_time", "qwen_code_status"})  # may be forced, only look things up
_CHANGING_SKILLS = (NAME, LEVELS, REMOVAL, ENROLMENT, MUTING, QWEN)
_I = re.IGNORECASE
_POINTS_BACK = re.compile(r"\b(?:this|that|these|those|it|them)\b", _I)
# An order: at the start of a sentence or a part of it, or asked politely.
_ORDER = (r"(?:(?:^|[.?!,;:]|\b(?:and|then|please|friday|yes|ok|okay|now)\b)\s*(?:please\s+|just\s+)*"
          r"|\b(?:can|could|will|would)\s+you\s+(?:please\s+|just\s+)*|\b(?:want|like|need)\s+you\s+to\s+)")
# For the changing tools that no skill's words cover (test_looking.py has an example of each).
_CHANGE_WORDS = re.compile(
    rf"{_ORDER}(?:(?:re)?open|close|hide|stop|cancel|start)\s+(?:it|that)\b"
    rf"|{_ORDER}(?:ask|tell|have|get|let)\s+it\b"
    rf"|{_ORDER}(?:undo|revert)\b|\bput\s+it\s+back\b"
    rf"|{_ORDER}propose\b"
    r"|\blearn\s+from\s+(?:this|our|the)\b"
    r"|\b(?:delete|remove|forget|erase)\b[^.?!]*\b(?:voice|learned|samples?)\b"
    r"|\b(?:see|read|look\s+at)\s+(?:my|his|her|their)\s+(?:private\s+)?memories\b"
    r"|\bguest\b[^.?!]*\b(?:is|called|named)\b|\bname\s+(?:the|our|that|this)\s+guest\b|\bmerge\b",
    _I)
_REMOVE_SOMEONE = re.compile(r"\b(?i:remove|delete)\s+[A-Z][a-z]+")
# "What website is this?" is a question about the picture, not a job for Qwen Code.
_SITE = re.compile(r"\b(?:web\s?site|web\s?page|url|https?)\b", _I)

_IDIOMS = re.compile(r"\b(?:get|got|see|getting)\s+the\s+picture\b|\b(?:big|bigger|whole)\s+picture\b|\bpicture\s+this\b", _I)
_PICTURE = re.compile(
    r"\b(?:the|that|this|those|these|my|your|which|what|first|second|third|fourth|last|other|both|two|three|four)\s+"
    r"(?:\w+\s+){0,2}?(?:pictures?|photos?|images?|screenshots?|pics?|snapshots?)\b", _I)


def changes_something(skill: Skill) -> bool:
    """It tells her how to use a tool that changes something."""
    return skill in _CHANGING_SKILLS


def asks_for_change(text: str, *, correcting: bool, forced: str | None, skills: list[Skill], waiting: bool) -> bool:
    """The user's words ask her to change, start or remember something.
    correcting: they ask to change her memory; forced: the tool they plainly
    ask for; skills: those their words load; waiting: they answer a proposal
    that waits for a yes."""
    if correcting or waiting or (forced is not None and forced not in _NO_CHANGE):
        return True
    for skill in skills:
        if skill is QWEN and QWEN.heard.search(text) and not QWEN.heard.search(_SITE.sub(" ", text)):
            continue
        if changes_something(skill):
            return True
    return bool(_CHANGE_WORDS.search(text) or _REMOVE_SOMEONE.search(text))


# In a talk about a picture: words that say what she should do, whatever else is asked.
_EXPLICIT = re.compile(
    rf"(?:{_ORDER}|\bwhy\s+don'?t\s+you\s+|\b(?:would|do)\s+you\s+mind\s+)"
    r"(?:remember|forget|save|store|note|(?:un)?mut(?:e|ing)|delete|remove|erase|undo|revert|merge|propose|learn|call\s+me"
    r"|(?:re)?open|close|hide|start|stop|cancel|change|set|raise|lower|correct|update|put"
    r"|(?:ask|tell|have|get|let)\s+(?:it|qwen))\b", _I)
_QUESTION = re.compile(
    r"^\W*(?:(?:and|so|but|okay|ok|hey|friday|no|well)\W+)*(?:what|which|who|whose|where|when|why|how|is|are|was|were|do|does|did|has|have|can|could)\b", _I)
_WRONG = re.compile(
    r"\b(?:that|this|it|you)(?:['’]?s|['’]?re|\s+is|\s+are|\s+was)?\s+(?:wrong|incorrect|not\s+(?:right|true|correct))\b", _I)
_FORGET_ONE = re.compile(r"\bforget\s+(?:about\s+)?the\s+(?:first|second|third|fourth|last|other)\s+(?:one|pictures?|photos?|images?)\b", _I)


def asks_on(text: str) -> bool:
    """Plainly still about the picture: "who wrote that", "and then?"."""
    return points_back(text) or (text.rstrip().endswith("?") and len(text.split()) <= 5)


def apart_from_questions(text: str, answered: bool) -> str:
    """What is left of the words when they may be about a picture: a question
    ("does it say remember?") asks for no change. Looking is the safe side of a
    doubt, since nothing can be changed then. answered: her last reply was about
    one, so "that's wrong" is too, and not about her memory."""
    text = _FORGET_ONE.sub(" ", text.replace("’", "'"))
    if answered or names_a_picture(text):
        text = _WRONG.sub(" ", text)
    parts = re.findall(r"[^.?!]+[.?!]*", text)
    return " ".join(p.strip() for p in parts
                    if _EXPLICIT.search(p) or not (p.rstrip().endswith("?") or _QUESTION.search(p)))


def names_a_picture(text: str) -> bool:
    return bool(_PICTURE.search(_IDIOMS.sub(" ", text)))


def points_back(text: str) -> bool:
    """"Remember that": right after a picture that is what the picture says."""
    return bool(_POINTS_BACK.search(text))


def looks(*, new: bool, kept: bool, named: bool, since_last: float | None, change: bool) -> bool:
    """new: a picture came with this turn; kept: an earlier one is still there;
    named: the words name it; since_last: seconds since her last answer about one."""
    if change:
        return False
    return new or (kept and (named or (since_last is not None and since_last <= LOOK_AGAIN_SECONDS)))


def without_pictures(history: list, speaker_id: int | None, keep_own: bool) -> list:
    """The history with her replies about pictures replaced by STUB, and the
    calls she made for them left out; with keep_own those to speaker_id stay."""
    shown = []
    for message in history:
        if getattr(message, "pictures", False) and message.get("role") == "assistant" \
                and not (keep_own and speaker_id is not None and message.speaker_id == speaker_id):
            message = copy.copy(message)
            message["content"], message.calls = STUB, []
        shown.append(message)
    return shown
