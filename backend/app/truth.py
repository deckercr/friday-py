"""The truth check: a live figure (weather or voice match) in a sentence she
is about to speak must come from something she was given this turn or in the
last ten minutes (the user's words, the notes, a tool result). Ordinary numbers
never count."""
import math
import re

TRUTH_NOTE = (
    "You stated live information that no tool gave you this turn. "
    "Call the right tool now and answer from its result."
)
CLAIM_NOTE = (
    "You said a change happened (to voice ID, a name or a mute), but no tool made it. "
    "Call the tool that makes the change now, or say plainly that it hasn't happened."
)
WORK_NOTE = (
    "You said something about Qwen Code or its work that nothing backs. Call the Qwen Code tool "
    "that does it or tells you now, and say only what its result says."
)
PROMISE_NOTE = (
    "You said you were doing something, but called no tool, so nothing happened. "
    "Call that tool now, then say in a few words what its result says. Don't repeat yourself."
)
LOOK_NOTE = (
    "You said you looked at the user's screen or at a file, but in this turn you can't see any. Answer without saying or "
    "hinting that you looked. If the answer depends on it, don't guess: ask them to say 'look at my screen', or to name the file."
)
NO_LOOK_TEXT = "I haven't looked at that just now. Say \"look at my screen\", or name the file, and I will."
NOT_DONE_TEXT = "Actually, that hasn't happened yet."
WORK_TEXT = "I'm not sure about that; I'd have to check on Qwen Code first."
NOT_MADE_TEXT = "I haven't made that change."
UNCHECKED_TEXT = "I couldn't check that just now."

_NUMBER = r"\d+(?:\.\d+)?"
_NUMBER_RE = re.compile(_NUMBER)
# Weather, when it reads like a reading: a degree sign, mph, km/h, miles per hour, "% chance", "% humidity",
# a high/low figure, and a bare uppercase F/C (not glued to a word or a dot, and
# not a seat/row label).
_WEATHER_RE = re.compile(
    rf"({_NUMBER})\s*(?i:°\s*[FC]?|mph\b|km/h|miles?\s+per\s+hour\b"
    rf"|(?:%|percent)\s+(?:chance|humidity)\b)"
    rf"|(?i:\b(?:high|low)s?\s+(?:of\s+|around\s+|near\s+|is\s+|will\s+be\s+)?)({_NUMBER})"
    rf"|(?<![\w.])({_NUMBER})\s?[FC]\b(?!['-])"
)
_LABEL_BEFORE_RE = re.compile(r"\b(?:seat|row|gate|room|apt|unit|terminal|car|bay)\s+$", re.IGNORECASE)
# "degrees" is also an angle: weather unless the sentence has an angle word.
_DEGREES_RE = re.compile(rf"({_NUMBER})\s*degrees?\b", re.IGNORECASE)
_ANGLE_RE = re.compile(
    r"\b(?:rotat|angle|tilt|spin|radian|axis|axes|clockwise|counterclockwise)\w*"
    r"|\bturn(?:s|ed|ing)?\s+(?:it\s+|the\s+\w+\s+)?(?:\d|by\b|left\b|right\b|around\b)"
    r"|\bdegrees?\s+turn\b",
    re.IGNORECASE)
# Such a figure is a live one only in a sentence that reads like a reading: "it's
# 45 degrees", "65 on Sunday". A fever, an oven or a train has degrees and mph too.
_IT_READS = re.compile(
    r"\b(?:it|that)(?:['\u2019]s|['\u2019]ll\s+be|\s+(?:is|was|will\s+be|feels))\s+"
    r"(?:(?:about|around|only|just|nearly|almost|roughly|over|under|currently|now|still|like|a|hot|warm|cold|cool|chilly|mild|freezing)\b[\s,]*){0,3}\d"
    r"|\bexpect\s+(?:(?:about|around|only|nearly|almost|roughly|over|under)\s+)?\d"
    r"|(?<!body )(?<!oven )\btemperatures?\s+(?:is|are|was|were|will|near|around|about|in\s+the)\b",
    re.IGNORECASE)
_OUT_THERE = re.compile(
    r"\b(?:high|low)s?\s+(?:of|around|near|is|are|will\s+be|\d)"
    r"|\b(?:weather|forecast|humidity|humid|winds?|windy|gusts?|breezy?|outside|outdoors|out\s+there|in\s+here|"
    r"sunny|sunshine|cloudy|clouds|overcast|rain(?:y|ing)?|showers|drizzl\w+|precipitation|snow(?:y|ing)?|sleet|storm(?:y|s|ing)?|thunderstorms?|foggy|muggy|"
    r"today|tonight|tomorrow|right\s+now|currently|this\s+(?:morning|afternoon|evening|week|weekend)|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?)\b",
    re.IGNORECASE)
_PERCENT_RE = re.compile(rf"({_NUMBER})\s*(?:%|percent\b)", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<![\d.])(0\.\d+)(?!\.?\d)")
_VOICE_WORD_RE = re.compile(r"\b(?:match(?:es|ed)?|voices?|scores?|levels?|this\s+turn)\b", re.IGNORECASE)


_UNITS = {
    w: n for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())
}
_TENS = {w: 20 + 10 * n for n, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_UNIT_ALT = "|".join(sorted(_UNITS, key=len, reverse=True))
_TENS_ALT = "|".join(_TENS)
_DIGIT_ALT = "zero|one|two|three|four|five|six|seven|eight|nine"
_INT_WORDS = (
    rf"(?:(?:one|a)\s+hundred|(?:{_TENS_ALT})(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
    rf"|(?:{_UNIT_ALT}))"
)
_NUMBER_WORDS_RE = re.compile(
    rf"\b(?:(?P<int>{_INT_WORDS})(?P<dec>\s+point(?:\s+(?:{_DIGIT_ALT})\b)+)?"
    rf"|(?P<only>point(?:\s+(?:{_DIGIT_ALT})\b)+))(?![\w-]*\w)",
    re.IGNORECASE)
_DIGIT_WORD = {w: str(n) for n, w in enumerate(_DIGIT_ALT.split("|"))}


def _int_value(words: str) -> int:
    parts = re.split(r"[-\s]+", words.lower())
    if parts[-1] == "hundred":
        return 100
    return sum(_TENS.get(p, _UNITS.get(p, 0)) for p in parts)


def _decimal_digits(words: str) -> str:
    return "".join(_DIGIT_WORD[w] for w in words.lower().split()[1:])


def words_to_digits(text: str) -> str:
    """Spelled-out numbers (zero to ninety-nine, a hundred, "point" decimals)
    as digits, so the figure checks see "forty-seven percent" as 47 percent.
    Other words are left alone."""
    def convert(m: re.Match) -> str:
        if m.group("only"):
            return "0." + _decimal_digits(m.group("only"))
        value = str(_int_value(m.group("int")))
        if m.group("dec"):
            return value + "." + _decimal_digits(m.group("dec").strip())
        return value
    return _NUMBER_WORDS_RE.sub(convert, text)


# A claim that a voice change happened (past or perfect tense), and the tool
# that must have succeeded this turn for the claim to be true.
# Voice-ID phrases only: "voice", "match", "sample" or "level" alone are just as
# often about code, audio or detail ("the sample rate", "the match is now complete").
_CONTEXT_RE = re.compile(
    r"\b(?:(?:strong|in-between|between)\s+(?:match\s+)?levels?|match\s+levels?|voice\s+id)\b",
    re.IGNORECASE)
_SAMPLE_RE = re.compile(r"\b(?:voice|learned)\s+samples?\b", re.IGNORECASE)
_NAME_RE = re.compile(r"\bname\b", re.IGNORECASE)
# "I've looked at your screen", said in a turn that shows her none.
_SEEN = r"(?:screens?|screenshots?|pictures?|photos?|images?|documents?|pdfs?)"
_THEIR = r"(?:your|their|his|her|the|that|this)\s+(?:\w+\s+){0,2}"
_LOOK_CLAIM = re.compile(
    rf"\bafter\s+(?:looking|checking|reading|viewing)\s+(?:again\s+)?(?:(?:at|through|over)\s+)?{_THEIR}(?:{_SEEN}|files?)\b"
    rf"|(?:^|[,.;:]\s*)looking\s+(?:again\s+)?(?:at|through)\s+{_THEIR}(?:{_SEEN}|files?)\b"
    r"|\bI(?:['’]ve|\s+have)?\s+(?:(?:just|now|also|already|again)\s+)*(?:looked|checked|read|viewed|examined)\s+(?:again\s+)?"
    rf"(?:(?:at|through|over)\s+)?{_THEIR}(?:{_SEEN}|files?)\b"
    rf"|\bI(?:\s+can)?\s+(?:now\s+)?(?:see|saw)\s+{_THEIR}{_SEEN}\b"
    rf"|\b(?:on|in|from)\s+{_THEIR}{_SEEN},?\s+I\s+(?:can\s+)?see\b", re.IGNORECASE)
_EARLIER = re.compile(r"\b(?:earlier|before|previously|last\s+time|ago)\b", re.IGNORECASE)
_PAST = r"(?:I'?ve|I have|I just|I|has been|have been|was|were|is now|are now|now)"
_CLAIMS = (
    ("propose_match_level", re.compile(
        rf"\b(?:I'?ve|I have|I just|I|has been|have been|was)\s+proposed\b"
        r"|(?:^|[.!:]\s+)(?:Done[.,!]?\s+)?Proposed\b", re.IGNORECASE), _CONTEXT_RE),
    # "I tried to raise it, but..." is honest after any attempt, even a refused one.
    ("tried:", re.compile(r"\bI\s+(?:tried|attempted)\s+to\b", re.IGNORECASE), _CONTEXT_RE),
    ("tried:", re.compile(r"\b(?:couldn'?t|could not|can'?t|wasn'?t able to)\s+(?:verify|confirm|recogni[sz]e)\s+"
                          r"(?:your|his|her|their)\s+voice\b", re.IGNORECASE), re.compile(r".")),
    ("confirm_match_level", re.compile(
        rf"\b(?:is|are)\s+now\b|\b{_PAST}\s+(?:set|changed|lowered|raised|applied|updated)\b",
        re.IGNORECASE), _CONTEXT_RE),
    ("undo_match_level", re.compile(
        r"\b(?:undone|undid|reverted)\b|\b(?:is|are|was|now|it'?s|been|put\s+\w+)\s+back\s+to\b",
        re.IGNORECASE), _CONTEXT_RE),
    ("learn_voice_from_conversation", re.compile(
        rf"\b(?:I'?ve|I have|I|has been|have been|was)\s+(?:added|learned)\b", re.IGNORECASE), _SAMPLE_RE),
    # "Your name is set", "I've changed your name": only set_my_name makes that
    # true. "I'll call you Rick from now on" is a promise, not a claim.
    ("set_my_name", re.compile(
        r"\b(?:I'?ve|I have|I just|I)\s+(?:set|changed|updated|saved|stored)\s+your\s+name\b"
        r"|\byour\s+name\s*(?:is|'s|has\s+been|have\s+been|was|'?s\s+been|is\s+now|'?s\s+now)\s+(?:now\s+)?"
        r"(?:set|changed|updated|saved|stored)\b"
        r"|\byour\s+name(?:\s+is|'s)\s+now\b", re.IGNORECASE), _NAME_RE),
    ("forget_learned_voice", re.compile(
        rf"\b(?:I'?ve|I have|I|has been|have been|was)\s+(?:forgot(?:ten)?|removed|deleted)\b", re.IGNORECASE), _SAMPLE_RE),
)

# On a turn about muting: "I've muted the mic", "Muted.", "your voice is off now".
_MUTE_CLAIM = re.compile(
    r"\b(?:I'?ve|I have|I just|I|has been|have been|(?:is|are) now|now)\s+(?:now\s+|just\s+)?(?:(?:un-?)?muted|turned\s+(?:back\s+)?(?:off|on))\b"
    r"|(?:^|[.,!:]\s*)(?:(?:okay|ok|done|sure|now)\W+)*(?:un-?)?muted\b"
    r"|\b(?:voice|mic(?:rophone)?)\s+(?:is|will\s+be)\s+(?:now\s+)?(?:(?:un-?)?muted|(?:back\s+)?(?:off|on))\b", re.IGNORECASE)
_MUTE_UNSURE = re.compile(r"\b(?:if|whether|when|once|can't|cannot|haven't|not|never)\b", re.IGNORECASE)

# Claims about Qwen Code's work, and the fact (tools/qwen.py) that makes each true.
_QWEN = re.compile(r"\bqwen\b", re.IGNORECASE)
# While she looks at a file: what it says is no claim of hers, what she says she did is.
_QUOTED = re.compile(r"[\"“][^\"”]*[\"”]")
# Everything after "it says", up to an "and" that starts something else.
_READS_OUT = re.compile(r"\b(?:it|that|this|there|one|pictures?|photos?|images?|screenshots?|terminal|screen|page|text|sign|note|chart"
                        r"|message|title|documents?|files?|letters?|contracts?|tables?|sheets?|slides?|clauses?|sections?)\s+(?:\w+\s+)?(?:says?|reads?|shows?|states?)\b"
                        r"(?:(?!,\s*(?:and|so|but)\s+(?!that\b)|;).)*", re.IGNORECASE)
# "I've read that the mic is muted": what follows is the file's, up to something she says of herself.
_I_READ = re.compile(r"\bI(?:['’]ve|\s+have)?\s+(?:\w+\s+)?(?:read|saw|seen|found|noticed|checked|learned)\b[^,;]*?\b(?:that|where|how)\b"
                     r"(?:(?!\b(?:and|but|so|then)\s+I\b)[^,;])*",
                     re.IGNORECASE)
_I_DID = re.compile(r"\bI(?:['’]ve|['’]m|\s+have|\s+am)?\s+(?:(?:just|already|also|now)\s+)*"
                    r"(?!see|can|think|read|notice|believe|guess|look)\w+(?:ed|ing|t)\b|\bI(?:['’]ve|\s+have)\b", re.IGNORECASE)
_ANY = re.compile(r"")
_BY = r"(?:I|we|it|qwen(?:\s+code)?)(?:'?ve|'s|\s+have|\s+has)?\s+(?:just\s+|now\s+|already\s+|also\s+|successfully\s+)*"
_WORK_CLAIMS = (
    ("qwen:pushed", re.compile(
        rf"\b{_BY}(?:merged|deployed)\b"
        r"|\b(?:has|have|been|was|were|is|are)\s+(?:now\s+|just\s+)?(?:merged|deployed)\b", re.IGNORECASE), _ANY),
    ("qwen:pr", re.compile(
        rf"\b{_BY}pushed\b"
        r"|^\W*(?:(?:okay|ok|sure|done|alright)\W+)*(?:now\s+)?(?:opened|created|submitted|sent)\s+(?:a|the|your)\s+(?:new\s+)?(?:pull|PR)\b"
        rf"|\b{_BY}(?:opened|created|submitted|made)\s+(?:a|the|your)\s+(?:new\s+)?(?:pull\s+request|PR)\b"
        r"|\b(?:has|have|been|was|were|is|are)\s+(?:now\s+|just\s+)?pushed\b"
        r"|\b(?:pull\s+request|PR)\s+(?:is|was|has\s+been)\s+(?:now\s+)?(?:open(?:ed)?|created|submitted|ready|up)\b",
        re.IGNORECASE), _ANY),
    ("qwen:passed", re.compile(
        r"\btests?\b[^.?!;]{0,30}\b(?:pass(?:ed|es|ing)?|succeed(?:ed)?|green)\b"
        r"|\b(?:pass(?:ed|es|ing)?)\b[^.?!;]{0,20}\btests?\b", re.IGNORECASE), _ANY),
    ("qwen:done", re.compile(
        r"\bqwen(?:\s+code)?(?:'s|\s+has|\s+is)?\s+(?:now\s+|just\s+|already\s+|all\s+)*(?:finished|done|completed?)\b"
        r"|\b(?:the\s+)?(?:work|job|task|change|fix)\s+(?:is|has\s+been)\s+(?:now\s+)?(?:finished|done|complete(?:d)?)\b",
        re.IGNORECASE), _ANY),
    ("qwen:worked", re.compile(
        rf"\b(?:it|qwen(?:\s+code)?)(?:'s|\s+has)?\s+(?:just\s+|now\s+|already\s+|also\s+)*"
        r"(?:fixed|wrote|written|added|created|changed|updated|edited)\b", re.IGNORECASE), _QWEN),
    # "I've asked it" is about now; an earlier job doesn't make it true.
    ("ask_qwen_code", re.compile(
        r"\b(?:I'?ve|I\s+have|I\s+just)\s+(?:just\s+|now\s+|already\s+)*(?:asked|told|passed|sent|handed|given|gave)\b", re.IGNORECASE), _QWEN),
    ("qwen:asked", re.compile(
        r"\b(?:I'?ve|I\s+have|I)\s+(?:just\s+|now\s+|already\s+)*"
        # Starting a session is not starting a job; that has its own line below.
        r"(?!\w+\s+(?:(?:a|an|the|you|it|qwen|code)\s+){0,4}(?:(?:new|fresh|clean|blank|empty)\s+(?:qwen\s+(?:code\s+)?)?(?:session|start|slate)|over|fresh)\b)"
        r"(?:asked|told|passed|sent|handed|given|gave|started|had)\b"
        r"|\bqwen(?:\s+code)?(?:'s|\s+is)\s+(?:now\s+|already\s+|still\s+)*(?:working|on\s+it|running|starting|busy)\b",
        re.IGNORECASE), _QWEN),
    # Only once one really began: the tool may bring the last one back.
    ("qwen:new", re.compile(
        r"\b(?:started|opened|created|began|begun|launched|got|have|is|it's|that's)\s+(?:\w+\s+){0,3}?(?:new|fresh|clean|blank|empty)\s+(?:(?:new|fresh|clean|blank|empty|and|coding|qwen|code)\s+){0,3}?(?:session|start|slate)\b"
        r"|\b(?:new|fresh|clean)\s+(?:qwen(?:\s+code)?\s+)?session\s+(?:is\s+(?:now\s+|all\s+)*(?:ready|open|up|running|started|here|going|set|live)|(?:has\s+(?:now\s+)?(?:been\s+)?|was\s+)(?:started|opened|created|begun))\b|\bstarted\s+(?:it\s+|qwen(?:\s+code)?\s+)?(?:fresh|over)\b"
        r"|\bstarting\s+(?:clean|fresh)\b"
        # "Done. New session, clean slate."
        r"|^\W*(?:(?:okay|ok|sure|done|alright|yes)\W+)*(?:(?:a|your)\s+)?(?:brand\s+)?(?:(?:new|fresh|clean)\s+(?:qwen\s+(?:code\s+)?)?session|(?:clean|blank|fresh)\s+slate)"
        r"(?:'s)?\s*(?:$|[.,!;:\u2014\u2013-]|(?:started|opened|open|ready|up|coming|for\s+you|it\s+is)\b)", re.IGNORECASE), _ANY),
    # Each needs its own tool this turn: that a session is there says nothing of the pane.
    ("open_qwen_code", re.compile(
        r"\b(?:I'?ve|I\s+have|I)\s+(?:just\s+|now\s+)*(?:re)?opened\b(?!\s+(?:a|the|your)\s+(?:new\s+)?(?:pull|PR)\b)"
        r"|\b(?:qwen(?:\s+code)?|it|the\s+(?:pane|window))(?:'s|\s+is)\s+(?:now\s+|back\s+|already\s+)*open\b(?!\s+(?:source|to\b))"
        r"|^\W*(?:(?:okay|ok|sure|done|alright)\W+)?(?:now\s+)?opened\b(?!\s+(?:a|the|your)\s+(?:new\s+)?(?:pull|PR)\b)", re.IGNORECASE), _ANY),
    ("close_qwen_code", re.compile(
        r"\b(?:I'?ve|I\s+have|I)\s+(?:just\s+|now\s+)*closed\b"
        r"|\b(?:qwen(?:\s+code)?|it|the\s+(?:pane|window))(?:'s|\s+is)\s+(?:now\s+|already\s+)*closed\b"
        r"|^\W*(?:(?:okay|ok|sure|done|alright)\W+)?(?:now\s+)?closed\b|\b(?:stopped\s+(?:it|qwen(?:\s+code)?)\s+and)\s+closed\b",
        re.IGNORECASE), _ANY),
    ("stop_qwen_code", re.compile(
        r"\b(?:I'?ve|I\s+have|I)\s+(?:just\s+|now\s+)*(?:stopped|cancell?ed)\b"
        r"|\b(?:qwen(?:\s+code)?|it)(?:'s|\s+is|\s+has|\s+was)\s+(?:now\s+|been\s+)*(?:stopped|cancell?ed)\b"
        r"|^\W*(?:(?:okay|ok|sure|done|alright)\W+)?(?:now\s+)?stopped\b", re.IGNORECASE), _ANY),
)
# Not a claim: denied, supposed, planned or asked for, in the same part of the sentence.
_NOT_CLAIMED = re.compile(
    r"\b(?:not|never|no(?!\s+(?:worries|problem|doubt|question))|none|nothing|if|once|until|unless|when|whether|should|would|could|"
    r"can(?!\s+(?:confirm|see|say|tell|report))|will|make\s+sure|to\s+see|before|after|haven't|hasn't|isn't|aren't|wasn't|weren't|"
    r"didn't|doesn't|don't|won't|can't|couldn't|failed)\b|\b\w+'ll\b", re.IGNORECASE)
_PART = re.compile(r"[,;:\u2014\u2013]|\s-\s|\bbut\b", re.IGNORECASE)
_BACKED_BY = {"qwen:asked": ("ask_qwen_code",), "ask_qwen_code": ("qwen_code_status",), "stop_qwen_code": ("qwen:stopped",),
              # Told by a look at it this turn, not remembered.
              "open_qwen_code": ("seen:open", "new_qwen_session"), "close_qwen_code": ("seen:closed",)}
# What she says she is doing about Qwen Code, and the tool that does it. Fine
# before the call; with no call by the end of the reply, nothing is happening.
_ITS = r"(?:it|that|qwen(?:\s+code)?|the\s+(?:pane|window))"
_I_AM = r"\b(?:I'll|I'm|I\s+will|I\s+am|let\s+me|going\s+to)\s+(?:just\s+|now\s+|go\s+ahead\s+and\s+)*"
_BARE = r"(?:^|[.!,:\u2014]|\bthen\b|\band\b)\s*(?:(?:okay|ok|sure|now|alright)\W+)*"  # "Closing it now."


def _doing(verb: str, ing: str, what: str) -> re.Pattern:
    return re.compile(rf"(?:{_I_AM}(?:{verb}|{ing})|{_BARE}(?:{ing}))\s+{what}\b", re.IGNORECASE)


_PROMISES = (
    ("set_mute", _doing("(?:un-?)?mute", "(?:un-?)?muting", r"(?:(?:my|your|the)\s+)?(?:voice|mic(?:rophone)?|both|myself)")),
    ("new_qwen_session", _doing("(?:start|open|begin|create)", "(?:starting|opening|beginning|creating)", r"(?:a|the|your)\s+(?:brand\s+)?(?:new|fresh|clean)\s+(?:qwen(?:\s+code)?\s+)?session")),
    ("open_pull_request", _doing("(?:open|submit|create|send)", "(?:opening|submitting|creating|sending)", r"(?:a|the|your)\s+(?:new\s+)?(?:pull\s+request|PR)")),
    ("open_qwen_code", _doing("(?:re)?open(?:\\s+up)?", "(?:re)?opening(?:\\s+up)?", _ITS)),
    ("close_qwen_code", _doing("close", "closing", _ITS)),
    ("stop_qwen_code", _doing("stop", "stopping", _ITS)),
    ("ask_qwen_code", _doing("(?:ask|hand|pass|give|tell|send|have|get)", "(?:asking|handing|passing|giving|telling|sending|getting)", r"[^.?!]*\bqwen")),
)


_SKY_RE = re.compile(
    r"\b(?:sunny|sunshine|cloudy|clouds|overcast|rain(?:y|ing)?|showers|drizzl\w+|snow(?:y|ing)?|sleet|storm(?:y|s|ing)?|"
    r"thunderstorms?|fog(?:gy)?|windy|breezy|humid|muggy|hot|warm|mild|cool|chilly|cold|freezing|icy|clear\s+skies|"
    r"clear\s+(?:out|outside|today|tonight))\b", re.IGNORECASE)
_SUPPOSED = re.compile(r"\b(?:if|whether|can't|couldn't|don't|didn't|let\s+me|I'll|check(?:ing)?)\b", re.IGNORECASE)
_DAY_RE = re.compile(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b(?!\s*[,!?]\s*(?:here|at your))", re.IGNORECASE)
_CLOCK_RE = re.compile(
    r"\b(?:(1[0-2]|0?[1-9]|1[3-9]|2[0-3]|00)(?::|\s+(?=[0-5]\d\b))([0-5]\d)|(1[0-2]|0?[1-9])(?=\s*(?:o'?clock|[ap]\.?\s?m\b)))"
    r"(?:\s*o'?clock)?(?:\s*([ap])\.?\s?m\b)?", re.IGNORECASE)
_OH = re.compile(r"\boh[\s-]+(one|two|three|four|five|six|seven|eight|nine)\b", re.IGNORECASE)
_ABOUT = re.compile(r"\b(?:about|around|almost|nearly|just\s+(?:after|past|before)|past|to|till|until)\s+$", re.IGNORECASE)
_IT_IS_DONE = re.compile(r"\bit(?:'s|\s+is|\s+has)\s+(?:now\s+|just\s+|already\s+|all\s+)*(?:finished|done|completed?)\b", re.IGNORECASE)
_TIME_PART = re.compile(r"[,;\u2014\u2013]|\s-\s|\b(?:and|but|while|so)\b", re.IGNORECASE)
_UNTIL = re.compile(r"\b(?:until|till|before|to\s+go|away|left|from)\b", re.IGNORECASE)
_IT_IS = re.compile(r"\b(?:it'?s|it\s+is|time\s+is|time's)\b", re.IGNORECASE)


def _clock_times(text: str) -> set[tuple[int, bool]]:
    """The exact times of day in the text: (minute of the day, whether morning
    or afternoon was said). "one oh seven PM" is 1:07 PM."""
    text = words_to_digits(_OH.sub(lambda m: "0" + _DIGIT_WORD[m.group(1).lower()], text))
    found = set()
    for m in _CLOCK_RE.finditer(text):
        if _ABOUT.search(text[:m.start()]):
            continue
        hour, minute, half = int(m.group(1) or m.group(3)), int(m.group(2) or 0), (m.group(4) or "").lower()
        if half and hour <= 12:
            hour = hour % 12 + (12 if half == "p" else 0)
        found.add((hour * 60 + minute, bool(half) or hour > 12 or hour == 0))
    return found


def _same_time(a: tuple[int, bool], b: tuple[int, bool]) -> bool:
    return a[0] == b[0] if a[1] and b[1] else a[0] % 720 == b[0] % 720


def _round(x: float) -> int:
    return math.floor(x + 0.5)


class TruthCheck:
    """sources back both kinds of figure (the user's words, tool results);
    voice_sources (the Now and Voice ID line) back voice figures only, so a
    date or a match level never vouches for a temperature."""

    def __init__(self, sources: list[str], voice_sources: list[str] = ()):
        self._weather: set[int] = set()
        self._ints: set[int] = set()
        self._decimals: set[str] = set()
        self._ran: set[str] = set()
        self._tried: set[str] = set()
        self._backed: set[str] = set()
        self.caught = 0  # sentences stopped so far
        self.results: list[str] = []  # what the tools said, for her conscience
        self.about_weather = False  # the user asked for the weather: "it's sunny" is a claim
        self.weather_talk = False  # they just asked, now or a moment ago: "around 65" is a reading
        self.general_heat = False  # they asked about an oven or a fever: "it's 375 degrees" answers that
        self.about_time = False  # the user asked for the time or date
        self._times: set[tuple[int, bool]] = set()  # the time now, and nothing older
        self._days: set[str] = set()
        self._named_times: set[tuple[int, bool]] = set()  # times the user spoke of this turn
        self._forecast = False  # a source holds real weather
        self.about_pane = False  # the user spoke of Qwen Code now: "it's open" is a claim
        self.about_mute = False  # the user spoke of muting her voice or the mic
        self.reads_picture = False  # she has a picture before her: its figures aren't live ones
        self.about_work = False  # this turn is about Qwen Code: "the tests pass" is a claim
        for text in sources:
            self.add(text)
        for text in voice_sources:
            self._add_voice(text)
            # Only the Now line: past changes and jobs in these notes have times of their own.
            self.add_clock("\n".join(line for line in text.splitlines() if line.startswith("Now")))

    def ran(self, tool_name: str) -> None:
        """A tool finished with status ok this turn."""
        self._ran.add(tool_name)

    def tried(self, tool_name: str) -> None:
        """A tool was called this turn, whatever came of it."""
        self._tried.add(tool_name)

    def back(self, fact: str) -> None:
        """A tool or its report makes this true."""
        self._backed.add(fact)

    def add(self, text: str) -> None:
        text = words_to_digits(text)
        for found in _NUMBER_RE.findall(text):
            self._weather.add(_round(float(found)))
        self._add_voice(text)
        self._forecast = self._forecast or bool(_WEATHER_RE.search(text) or _DEGREES_RE.search(text))

    def heard(self, text: str) -> None:
        """The user's own words this turn: a time in them may be spoken of, not told as the time now."""
        self._named_times = _clock_times(text)

    def add_clock(self, text: str) -> None:
        """The time and day right now, from the Now line or the clock tool."""
        self._times.update(_clock_times(text))
        self._days.update(d.lower() for d in _DAY_RE.findall(text))

    def _add_voice(self, text: str) -> None:
        text = words_to_digits(text)
        for found in _NUMBER_RE.findall(text):
            x = float(found)
            self._ints.add(_round(x))
            if 0 <= x <= 1:
                self._ints.add(_round(x * 100))
                self._decimals.add(f"{x:.2f}")

    def claims_look(self, text: str) -> bool:
        """She says she looked at a screen or a file, and there was none to see."""
        if self.reads_picture or self.about_work or self.used_work():
            return False
        return any(not _NOT_CLAIMED.search(text[:m.start()]) and not _EARLIER.search(text) and not re.search(r"\bwhen\b", text[m.end():])
                   for m in _LOOK_CLAIM.finditer(text))

    def _live_kind(self, sentence: str) -> str | None:
        """The weather or the time told without a source: no figure needed."""
        if sentence.rstrip().endswith("?") or _SUPPOSED.search(sentence):
            return None
        if self.about_weather and not self._forecast and "weather" not in self._ran and _SKY_RE.search(sentence):
            return "weather"
        if self.about_time:
            times = _clock_times(sentence)
            now = {t for t in times if any(_same_time(t, n) for n in self._times)}
            other = times - now
            if any(not any(_same_time(t, n) for n in self._named_times) for t in other):
                return "time"
            if other and not now and _IT_IS.search(sentence):
                return "time"
            for part in _TIME_PART.split(sentence):  # "it's 11:52 here and it's 3:15 in London"
                told = _clock_times(part)
                if told and not told & now and _IT_IS.search(part) and not _UNTIL.search(part):
                    return "time"
            days = {d.lower() for d in _DAY_RE.findall(sentence)}
            if days and self._days and not days & self._days:
                return "time"
        return None

    def check(self, sentence: str) -> str | None:
        """"weather", "time" or "voice" when the sentence holds a live figure that no
        source backs, "claim" when it says a voice change happened that no tool
        did this turn, "work" when it says something of Qwen Code's work that no
        report backs, "look" when she claims a look she didn't take, else None."""
        if not sentence.rstrip().endswith("?") and self.claims_look(sentence):
            return "look"
        live = self._live_kind(sentence) if not self.reads_picture else None
        if live is not None:
            return live
        sentence = words_to_digits(sentence)
        kind = self._figure_kind(sentence) if not self.reads_picture else None
        if kind is not None:
            return kind
        if sentence.rstrip().endswith("?"):
            return None
        if self.reads_picture:
            sentence = _QUOTED.sub(" ", sentence)
            if not _I_DID.search(sentence):
                sentence = _READS_OUT.sub(" ", sentence)
        for tool, pattern, context in _CLAIMS:
            done = bool(self._tried) if tool == "tried:" else tool in self._ran
            if not done and pattern.search(sentence) and context.search(sentence):
                return "claim"
        # A file may tell her to say that she muted something.
        hers = _I_READ.sub("", sentence) if self.reads_picture else ""
        if self.about_mute and self._wrong_mute(sentence) or _I_DID.search(hers) and self._wrong_mute(hers):
            return "claim"
        if not (self.about_work or _QWEN.search(sentence)) or self.reads_picture and not _I_DID.search(sentence):
            return None
        # After a look at the job, "it's done" is about the job.
        looked = (("qwen:done", _IT_IS_DONE, _ANY),) if "qwen_code_status" in self._tried else ()
        for fact, pattern, context in (*_WORK_CLAIMS, *looked):
            if any(known in self._ran or known in self._backed for known in (fact, *_BACKED_BY.get(fact, ()))) \
                    or not context.search(sentence):
                continue
            if fact.endswith("_qwen_code") and not (self.about_pane or _QWEN.search(sentence)):
                continue  # "it's open until nine"
            for m in pattern.finditer(sentence):
                starts = [p.end() for p in _PART.finditer(sentence, 0, m.start())]
                ends = _PART.search(sentence, m.end())
                if not _NOT_CLAIMED.search(sentence[starts[-1] if starts else 0:ends.start() if ends else len(sentence)]):
                    return "work"
        return None

    def _wrong_mute(self, sentence: str) -> bool:
        """Does it say something was muted or unmuted that set_mute didn't do this turn?"""
        for m in _MUTE_CLAIM.finditer(sentence):
            starts = [p.end() for p in _PART.finditer(sentence, 0, m.end())]
            ends = _PART.search(sentence, m.end())
            clause = sentence[starts[-1] if starts else 0:ends.start() if ends else len(sentence)]
            if _MUTE_UNSURE.search(clause):
                continue
            if "set_mute" not in self._ran:
                return True
            on = re.search(r"\bun-?muted\b|\bon\b", m[0], re.IGNORECASE) is not None
            now, other = ("on", "off") if on else ("off", "on")
            named = [what for what, word in (("voice", r"\bvoice\b"), ("mic", r"\bmic(?:rophone)?\b"))
                     if re.search(word, m[0], re.IGNORECASE)] or \
                    [what for what, word in (("voice", r"\b(?:voice|both)\b"), ("mic", r"\b(?:mic(?:rophone)?|both)\b"))
                     if re.search(word, clause, re.IGNORECASE)]
            # One of the two is enough: the other may have been muted before.
            if not named or any(f"mute:{what}:{now}" in self._backed for what in named):
                continue
            # "The mic is on" may be how it was all along.
            if not re.search(r"\bis\s+on$", m[0], re.IGNORECASE) or any(f"mute:{what}:{other}" in self._backed for what in named):
                return True
        return False

    def used_work(self) -> bool:
        return any("qwen_code" in tool or tool in ("propose_changes", "open_pull_request") for tool in self._tried)

    def promised(self, sentences: list[str]) -> str | None:
        """The tool she said she is using, but never called this turn."""
        for sentence in sentences:
            if sentence.rstrip().endswith("?") or re.search(r"\b(?:if|when|once|unless|or)\b", sentence, re.IGNORECASE):
                continue
            for tool, pattern in _PROMISES:
                if tool == "open_qwen_code" and "new_qwen_session" in self._tried:
                    continue  # that opened it
                if tool == "new_qwen_session" and "qwen:new" in self._backed:
                    continue  # a review pass got one with its job
                if tool not in self._tried and pattern.search(sentence) and (
                        self.about_pane or tool == "open_pull_request" or (tool == "set_mute" and self.about_mute) or _QWEN.search(sentence)):
                    return tool
        return None

    def _figure_kind(self, sentence: str) -> str | None:
        figures = []
        for m in _WEATHER_RE.finditer(sentence):
            if m.group(3) and _LABEL_BEFORE_RE.search(sentence[:m.start(3)]):
                continue
            figures.append(m.group(1) or m.group(2) or m.group(3))
        if not _ANGLE_RE.search(sentence):
            figures += _DEGREES_RE.findall(sentence)
        if (self.about_weather or self.weather_talk or _OUT_THERE.search(sentence)
                or not self.general_heat and _IT_READS.search(sentence)) \
                and any(_round(float(f)) not in self._weather for f in figures):
            return "weather"
        if not _VOICE_WORD_RE.search(sentence):
            return None
        # A "% chance" is weather (already checked), not a voice percentage.
        rest = _WEATHER_RE.sub(" ", sentence)
        if any(_round(float(p)) not in self._ints for p in _PERCENT_RE.findall(rest)):
            return "voice"
        for d in _DECIMAL_RE.findall(rest):
            if f"{float(d):.2f}" not in self._decimals and _round(float(d) * 100) not in self._ints:
                return "voice"
        return None
