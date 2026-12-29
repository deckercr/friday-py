"""Skills: short how-tos for the multi-step tool tasks she tends to fake
(saying "Done" without calling the tool). A skill whose trigger matches the
user's words, or her last reply, is added to that turn's instructions as a
"Skill: ..." line, and the turn thinks before it acts. Replayed against her
real model, a how-to plus thinking made her call the tool every time; either
alone did not. The levels skill goes only by the user's words: any mention of
a level, a yes while a proposal waits, or an undo; her own level talk loads
nothing (live, it made thanks think and say a filler). Questions load it too:
without it she proposed a change when asked to check a level."""
import re
from dataclasses import dataclass

from app.live import WEATHER


@dataclass(frozen=True)
class Skill:
    name: str
    heard: re.Pattern  # matched against the user's words
    how_to: str
    offered: re.Pattern | None = None  # matched against her last reply (default: heard)
    user_only: bool = False  # never loaded by her last reply

    def matches(self, transcript: str, last_reply: str | None) -> bool:
        if self.heard.search(transcript or ""):
            return True
        if self.user_only:
            return False
        offered = self.offered if self.offered is not None else self.heard
        return bool(last_reply) and bool(offered.search(last_reply))


_I = re.IGNORECASE

NAME = Skill(
    "name",
    re.compile(r"\bcall me\b|\bmy name(?:\s+is|'s)\b|\b(?:set|change|update|fix)\s+my\s+name\b"
               r"|\byour name for me\b", _I),
    "changing the speaker's name. When the speaker asks to be called something, says "
    "their name is something, or says yes after you offered to set their name: call set_my_name "
    "with that name (take it from the conversation). Only after the tool returns ok, say the name "
    "is set. If you did not call it this turn, never say the name is set or changed.",
    offered=re.compile(r"\bset(?:ting)?\s+(?:your|the|my)\s+name\b|\bname\s+change\b"
                       r"|\bchange\s+(?:your|the)\s+name\b", _I),
)

_LEVEL_WORDS = (r"\b(?:match|strong|in-between|between)\s+levels?\b|\bthresholds?\b"
                r"|\bmatch\s+percentage\b|\b(?:percent|%)[^.?!]*\bmatch\b"
                r"|\bmatch\b[^.?!]*(?:\bpercent\b|%)|\bmy\s+levels?\b")
_LEVEL_HEARD = re.compile(_LEVEL_WORDS, _I)
_LEVEL_YES = re.compile(r"\b(?:yes|yeah|yep|yup|sure|ok(?:ay)?|confirm(?:ed)?|do it|go ahead"
                        r"|please do|apply)\b", _I)
_LEVEL_UNDO = re.compile(r"\b(?:undo|put it back|change it back|set it back|revert)\b", _I)
LEVELS = Skill(
    "levels",
    _LEVEL_HEARD,
    "changing a voice match level. To change a level call propose_match_level (value as a "
    "fraction, 0.51 for 51%), then tell them to confirm; on their yes call confirm_match_level; "
    "'undo that' calls undo_match_level. Never say a level changed unless a tool returned ok "
    "this turn. Use the numbers in 'Changes allowed right now'. To check or report a level, "
    "use the numbers in your instructions (or call voice_id_status); never propose a change "
    "unless they asked for one.",
    user_only=True,
)


def wants_level_step(transcript: str, proposal_waits: bool = False,
                     undoable: bool = False) -> bool:
    """The user's words mention a level (asking for a change or about one),
    say yes to a waiting level proposal, or undo a level change (one that is
    still undoable, or a level they name)."""
    text = transcript or ""
    if _LEVEL_HEARD.search(text):
        return True
    if proposal_waits and _LEVEL_YES.search(text):
        return True
    return bool(_LEVEL_UNDO.search(text)) and (undoable or proposal_waits)


REMOVAL = Skill(
    "removal",
    re.compile(r"\b(?:remove|delete)\b[^.?!]*\b(?:person|people|guests?|someone|somebody|name|"
               r"him|her|them)\b|\b(?:person|guest|someone)\b[^.?!]*\b(?:remove|delete)d?\b", _I),
    "removing a person. remove_person only proposes it; ask them to confirm, and call "
    "confirm_remove_person only after a plain yes. Never say someone was removed unless the "
    "tool returned ok.",
)

ENROLMENT = Skill(
    "enrolment",
    re.compile(r"\blearn\s+(?:my|your|his|her|their)\s+voice\b|\benrol+(?:ment|ing|ed)?\b"
               r"|\bvoice\s+samples?\b|\bredo\s+(?:my|the)\s+reading\b|\bintroduc(?:e|ing)\b", _I),
    "teaching a voice. Call start_voice_enrolment (person 'me' or the first name), then follow "
    "what it returns. Never say a voice was learned unless a tool returned ok.",
)

QWEN = Skill(
    "qwen code",
    re.compile(r"\bqwen\b|\b(?:new|fresh)\s+(?:coding\s+)?session\b|\byour\s+(?:own\s+)?(?:box|workshop|code|source)\b|\bpull\s+request\b"
               r"|\b(?:search|look(?:ing)?\s+(?:it\s+|that\s+|this\s+)?up|find)\b[^.?!]*\b(?:web|online|internet)\b"
               r"|\b(?:web\s?site|web\s?page|url|https?)\b", _I),
    "working with Qwen Code, the coding program in your own box. 'Open' or 'close' it: call open_qwen_code or "
    "close_qwen_code; do it every time you are asked, even if you said it was done before, because only the tool does "
    "it. Opening brings back the session as it was left; 'start a new session' or 'a fresh one': call new_qwen_session, and if it says work is still running, ask before stopping it. Closing leaves its work running: never stop the work unless they ask for that. Anything to build, fix, run, test, review or look up on the web: call ask_qwen_code with the whole "
    "job in plain words, then say in one sentence that it's on it; a note appears in the chat when it ends, so never promise to speak up yourself. 'How is it going', 'is it done', 'what did it do': "
    "call qwen_code_status and answer in a sentence or two from the report. 'Stop it': call stop_qwen_code. The user's "
    "words come from speech recognition, so read 'Quinn code' or 'Queen code' as Qwen Code. Never say something was "
    "asked, opened, finished, tested or fixed unless a tool said so this turn. To put a finished change up as a "
    "pull request: call propose_changes, tell the user what it holds, and ask; only after their yes call open_pull_request. "
    "You can never merge one; the user does that on GitHub.",
)
_PROGRESS = re.compile(
    r"\bhow(?:'s|\s+is|\s+are)\s+(?:it|that|things|the\s+\w+)\b|\bis\s+(?:it|that)\s+(?:done|finished|ready|working|still)\b"
    r"|\b(?:progress|status|finished|done\s+yet)\b|\bwhat\s+(?:did|has|is)\s+it\b|\bdid\s+it\b"
    r"|\b(?:stop|cancel|close|open|tell|ask|have)\s+(?:it|that)\b|\b(?:the\s+)?tests?\b", _I)


LIVE = Skill(
    "live facts",
    WEATHER,
    "the weather. Call the weather tool this turn and answer only from what it returns, even if you were asked the same "
    "before: earlier answers are out of date. If it fails, say you couldn't check; never answer from memory.",
    user_only=True,
)

_CHECK = r"\b(?:check|verify|confirm|make\s+sure|double[\s-]check|see\s+if)\b"
IDENTITY = Skill(
    "identity",
    re.compile(r"\bwho\b[^.?!]*\b(?:talking|speaking)\b|\bwho\s+am\s+i\b"
               r"|\bwho\b[^.?!]*\bthink\s+i\s+am\b|\bwhat(?:'s|\s+is)\s+my\s+name\b"
               r"|\bwhat\s+name\b|\bprimary\s+user\b"
               r"|\bdoes\s+it\s+(?:still\s+|actually\s+)?(?:say|show|list)\b"
               rf"|{_CHECK}[^.?!]*(?:\bmy\s+name\b|\b(?:i'?m|i\s+am)\s+(?!not\b|going\b|gonna\b)\w+"
               r"|\bwho\b)", _I),
    "saying who is talking. To say who is talking or what name is stored, call who_is_talking "
    "this turn and use the name it returns exactly. Never answer a name from earlier "
    "conversations or memories — names can change. If it and the voice status disagree, "
    "trust who_is_talking.",
    user_only=True,
)
_IS_CHECK = re.compile(rf"{_CHECK}|\bdoes\s+it\b|\bis\s+it\b", _I)
_ASKS = re.compile(r"\W*(?:(?:hey\s+)?friday\W+)?(?:is|does|did|what|what's|who|who's|which)\b", _I)


def is_check(transcript: str) -> bool:
    """The words check or ask something (check/verify/confirm/make sure/does it/is it,
    or opening with is/does/what/who) rather than ask for a change."""
    text = transcript or ""
    return bool(_IS_CHECK.search(text) or _ASKS.match(text))

SKILLS = (NAME, IDENTITY, LEVELS, REMOVAL, ENROLMENT, LIVE, QWEN)


def skills_for(transcript: str, last_reply: str | None, *, proposal_waits: bool = False,
               undoable: bool = False, work: bool = False) -> list[Skill]:
    """The skills whose triggers match the user's words or her last reply; the
    levels skill by wants_level_step (proposal_waits: a level proposal waits
    for a yes; undoable: a level change can still be undone; work: Qwen Code was
    given something lately)."""
    found = [s for s in SKILLS
             if (wants_level_step(transcript, proposal_waits, undoable) if s is LEVELS
                 else s.matches(transcript, last_reply))]
    # While Qwen Code has work of hers, "how's it going?" is about that.
    if work and QWEN not in found and _PROGRESS.search(transcript or ""):
        found.append(QWEN)
    # "Verify my name is Rick" checks the name; it asks for no change.
    if IDENTITY in found and is_check(transcript):
        found = [s for s in found if s is not NAME]
    return found


def skill_lines(skills: list[Skill]) -> str:
    """The skills as lines for the turn's instructions."""
    return "\n".join(f"Skill: {s.how_to}" for s in skills)
