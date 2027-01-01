"""Whether a turn looks at the user's pictures and documents. A file can hold words
meant to give her orders, so a request to the model holds either files (and what she
said about them) or the tools that change something, never both. Which one is
decided here, from the user's own words, never by her."""
import copy
import re

from app.skills import ENROLMENT, LEVELS, MUTING, NAME, QWEN, REMOVAL, Skill

LOOK_AGAIN_SECONDS = 120.0  # after her last answer about it, they are still talking about it
LOOK_ON_SECONDS = 300.0  # and at most this long after a picture was given or named
STUB = "[Your answer about their file is not shown here.]"  # not a sentence she could say again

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

# A document by what it is called or by a place in it. "Turn the page", "file a complaint" are none.
_KINDS = (r"(?:files?|documents?|docs?|pdfs?|attachments?|spreadsheets?|sheets?|slides?|presentations?|contracts?|leases?|letters?"
          r"|reports?|invoices?|receipts?|leaflets?|articles?|essays?|manuals?|forms?|statements?|e-?books?)")
_NUMBER = (r"(?:number\s+)?(?:\d+(?:\.\d+)*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
           r"|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)")
_DOCUMENT = re.compile(
    r"\b(?:the|that|this|those|these|my|our|your|which|what|first|second|third|fourth|last|next|other|both|two|three|four)\s+"
    rf"(?:\w+\s+){{0,2}}?{_KINDS}\b"
    rf"|\b(?:pages?|slides?|sheets?|clauses?|paragraphs?|sections?|chapters?|articles?)\s+{_NUMBER}\b"
    r"|\b(?:first|second|third|fourth|last|next|other)\s+(?:page|paragraph|clause|section|chapter)\b", _I)
_NO_DOCUMENT = re.compile(r"\bletters?\s+(?:of\s+the\s+(?:alphabet|law)|(?-i:[A-HJ-Z])\b)|\bsheets?\s+(?:on|of)\b|\b(?:to|on)\s+file\b", _I)
# Done to a file itself, which is work for Qwen Code: never with the file there.
_FILE_WORK = re.compile(
    rf"{_ORDER}(?:delete|erase|rename|move|open|close|save|edit|overwrite|remove|run)\s+(?:the|that|this|those|these|my|our|all)\s+"
    r"(?:\w+\s+){0,2}?(?:files?|documents?|folders?|pdfs?)\b"
    rf"|{_ORDER}remember\s+(?:what|who|when|where|how|everything)\b", _I)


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
    return bool(_CHANGE_WORDS.search(text) or _FILE_WORK.search(text) or _REMOVE_SOMEONE.search(text))


# In a talk about a picture: words that say what she should do, whatever else is asked.
_EXPLICIT = re.compile(
    rf"(?:{_ORDER}|\bwhy\s+don'?t\s+you\s+|\b(?:would|do)\s+you\s+mind\s+)"
    r"(?:remember|forget|save|store|note|(?:un)?mut(?:e|ing)|delete|remove|erase|rename|move|edit|overwrite|undo|revert|merge|propose|learn|call\s+me"
    r"|(?:re)?open|close|hide|start|stop|cancel|change|set|raise|lower|correct|update|put"
    r"|(?:ask|tell|have|get|let)\s+(?:it|qwen))\b", _I)
_QUESTION = re.compile(
    r"^\W*(?:(?:and|so|but|okay|ok|hey|friday|no|well)\W+)*(?:what|which|who|whose|where|when|why|how|is|are|was|were|do|does|did|has|have|can|could)\b", _I)
_WRONG = re.compile(
    r"\b(?:that|this|it|you)(?:['’]?s|['’]?re|\s+is|\s+are|\s+was)?\s+(?:wrong|incorrect|not\s+(?:right|true|correct))\b", _I)
_FORGET_ONE = re.compile(r"\bforget\s+(?:about\s+)?the\s+(?:first|second|third|fourth|last|other)\s+(?:one|pictures?|photos?|images?|files?|documents?|letters?)\b", _I)


def asks_on(text: str) -> bool:
    """Plainly still about the picture: "who wrote that", "and then?"."""
    return points_back(text) or (text.rstrip().endswith("?") and len(text.split()) <= 5)


def apart_from_questions(text: str, answered: bool) -> str:
    """What is left of the words when they may be about a file: a question
    ("does it say remember?") asks for no change. Looking is the safe side of a
    doubt, since nothing can be changed then. answered: her last reply was about
    one, so "that's wrong" is too, and not about her memory."""
    text = _FORGET_ONE.sub(" ", text.replace("’", "'"))
    if answered or names_a_file(text):
        text = _WRONG.sub(" ", text)
    parts = re.findall(r"[^.?!]+[.?!]*", text)
    return " ".join(p.strip() for p in parts
                    if _EXPLICIT.search(p) or not (p.rstrip().endswith("?") or _QUESTION.search(p)))


def names_a_picture(text: str) -> bool:
    return bool(_PICTURE.search(_IDIOMS.sub(" ", text)))


def names_a_file(text: str) -> bool:
    """A picture or a document."""
    return names_a_picture(text) or bool(_DOCUMENT.search(_NO_DOCUMENT.sub(" ", text)))


# A look at the laptop's own screen. Not Qwen Code's, a phone's, or a thing that is bought.
_SCREEN = (r"(?:my|the|this)\s+(?:(?:computer|laptop|whole|entire|desktop)\s+)?screen\b"
           r"(?!\s+(?:size|protector|saver|time|resolution|brightness|settings?)\b|\s+(?:of|on|from)\s+(?:qwen|(?:my|the|his|her)\s+(?:phone|tv|tablet|watch))\b)")
# "The left side of my screen", "the top right corner of the screen".
_SIDE = (r"(?:(?:far|upper|lower|top|bottom|left|right|other)[\s-]+(?:hand\s+)?){0,3}"
         r"(?:side|half|part|corner|edge|middle|cent(?:er|re)|top|bottom|left|right)")
_SCREEN_SIDE = rf"(?:the\s+)?{_SIDE}\s+of\s+{_SCREEN}"
_SCREEN = rf"(?:(?:the\s+)?{_SIDE}\s+of\s+)?{_SCREEN}"
_LOOK = r"(?:(?:take|have)\s+(?:a|another)\s+(?:\w+\s+)?look\s+at|look\s+(?:at|on|in|to)|see|check|read|explain|describe|view)"
_LOOK_AT_SCREEN = re.compile(
    rf"(?:{_ORDER}|\bdo\s+you\s+){_LOOK}\s+{_SCREEN}"
    rf"|{_ORDER}(?:take|grab|get)\s+(?:a|another|one\s+more)\s+(?:\w+\s+)?screenshot\b", _I)
_ON_SCREEN = re.compile(rf"\b(?:(?:on|in)\s+{_SCREEN}|at\s+{_SCREEN_SIDE})", _I)
_TELL = re.compile(rf"{_ORDER}(?:{_LOOK}|tell\s+me|translate|summari[sz]e|solve|answer|find|help\s+me)\b", _I)
_SHOWN_THERE = re.compile(r"\b(?:errors?|messages?|warnings?|text|code|pop-?ups?|dialogs?|windows?"
                          r"|images?|pictures?|photos?|videos?|pages?|websites?|browsers?|documents?|stor(?:y|ies)|emails?|charts?|tables?|persons?|characters?)\b", _I)
_SOMEONE = re.compile(r"\b(?:he|she|him|her|his|they)\b", _I)
_AGAIN = re.compile(
    rf"{_ORDER}(?:try|look|check|read|see|describe)(?:\s+(?:at\s+)?(?:it|that|this|them|there))?\s+(?:again|once\s+more|one\s+more\s+time)\b"
    r"(?!\s+(?:later|tomorrow|tonight|when|in\s+(?:a|an|\w+)\s+\w+))"
    rf"|{_ORDER}(?:take|have)\s+another\s+(?:\w+\s+)?look\b|^\W*(?:and|(?:what|how)\s+about)\s+now\W*$", _I)
_NO_LOOK = re.compile(
    r"\bhow\s+(?:do|can|could|would|should|did)\s+(?:i|you|we)\b"
    r"|\b(?:don'?t|do\s+not|never|not|without|stop|quit|no\s+need)\b[^,;]*$"
    r"|\bqwen\b[^,;]*$"
    r"|\b(?:put|show|display|open|move|turn|keep|make)\b[^,;]*$", _I)

# Somebody else's words: "the email says: look at my screen".
_REPORTED = re.compile(r"\b(?:says?|said|saying|reads|wrote|writes|told\s+\w+|asked\s+\w+)(?:\s+that)?\W*$", _I)
# Taken back, or not for now: anywhere after it, or in the same sentence.
_TAKEN_BACK = re.compile(r"\bnot\s+(?:now|yet|right\s+now)\b|\bnever\s*mind\b|\b(?:no|actually|wait)\W+(?:don't|do\s+not|stop)\b", _I)
_LATER = re.compile(
    r"\b(?:later|tomorrow|tonight)\b|\bin\s+(?:a|an|one|two|five|ten|\d+)\s+(?:few\s+)?(?:seconds?|moments?|minutes?|hours?|while|bit)\b"
    r"|\b(?:when|once|after|until|as\s+soon\s+as)\s+i\b", _I)


def names_the_screen(text: str) -> bool:
    """The user's own words ask for a look at the laptop's screen, now."""
    parts = re.findall(r"[^.?!]+[.?!]*", re.sub(r"\bwhy\s+don't\s+you\b", "please", text.replace("’", "'"), flags=_I))
    for at, part in enumerate(parts):
        found, there = _LOOK_AT_SCREEN.search(part), _ON_SCREEN.search(part)
        asked = found or there
        if asked is None or _LATER.search(part[asked.end():]) or _TAKEN_BACK.search(" ".join([part[asked.start():], *parts[at + 1:]])):
            continue
        if found is not None:
            if _NO_LOOK.search(part[:found.start()] + " ") or _REPORTED.search(part[:found.start()]):
                continue
            return True
        if _NO_LOOK.search(part[:there.start()]):
            continue
        # "There's an error on my screen. What does it mean?"
        asked_next = bool(_SHOWN_THERE.search(part)) and any(
            p.rstrip().endswith("?") and (points_back(p) or tries_again(p) or _SOMEONE.search(p)) for p in parts[at + 1:])
        if part.rstrip().endswith("?") or _QUESTION.search(part) or _TELL.search(part) or asked_next:
            return True
    return False


def tries_again(text: str) -> bool:
    """"Can you try again?", "and now?": while they talk of the screen that
    means the screen as it is now."""
    parts = re.findall(r"[^.?!]+[.?!]*", text.replace("’", "'"))
    return any((found := _AGAIN.search(part)) is not None and not _LATER.search(part)
               and not _TAKEN_BACK.search(" ".join([part[found.start():], *parts[at + 1:]])) for at, part in enumerate(parts))


def points_back(text: str) -> bool:
    """"Remember that": right after a picture that is what the picture says."""
    return bool(_POINTS_BACK.search(text))


def looks(*, new: bool, kept: bool, named: bool, since_last: float | None, change: bool) -> bool:
    """new: a file came with this turn; kept: an earlier one is still there;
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
