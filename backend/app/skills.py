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
    "confirm_remove_person only after a plain yes. A bare yes is too short to know the voice by, "
    "so ask for the sentence remove_person gives you. Never say someone was removed unless the "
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
               # A pass of the review plan, which only Qwen Code does.
               r"|\b(?:first|initial|second)\s+(?:review\s+)?pass\b|\b(?:start|run|do|begin)\s+(?:another|the\s+next)\s+(?:review\s+)?pass\b|\breview\s+plan\b|\bsection\b[^.?!]*\breview\b|\b(?:review|dis(?:prove|approve))\b[^.?!]*\bsection\b"
               r"|\b(?:search|look(?:ing)?\s+(?:it\s+|that\s+|this\s+)?up|find)\b[^.?!]*\b(?:web|online|internet)\b"
               r"|\b(?:web\s?site|web\s?page|url|https?)\b", _I),
    "working with Qwen Code, the coding program in your own box. 'Open' or 'close' it: call open_qwen_code or "
    "close_qwen_code; do it every time you are asked, even if you said it was done before, because only the tool does "
    "it. Opening brings back the session as it was left; 'start a new session' or 'a fresh one': call new_qwen_session, and if it says work is still running, ask before stopping it. Closing leaves its work running: never stop the work unless they ask for that. Anything to build, fix, run, test, review or look up on the web: call ask_qwen_code with the "
    "goal, everything the user told you about it, and how to tell it's done. Only if you can't tell what should be different "
    "afterwards, ask one short question instead of calling it; when the job is clear, call it without asking. After calling it, say in one sentence "
    "that it's on it and that a note will appear in the chat; you can't speak up later, so never say you'll let them know. The code in its "
    "folder is a copy of your own, so making you better or quicker at something is such a job too. 'How is it going', 'is it done', 'what did it do': "
    "call qwen_code_status and answer in a sentence or two from the report. 'Stop it': call stop_qwen_code. The user's "
    "words come from speech recognition, so read 'Quinn code' or 'Queen code' as Qwen Code. Never say something was "
    "asked, opened, finished, tested or fixed unless a tool said so this turn. To put a finished change up as a "
    "pull request: call propose_changes, tell the user what it holds, and ask; only after their yes call open_pull_request. "
    "You can never merge one; the user does that on GitHub. In your box are the plan for reviewing your own code and its reports, by section. "
    "You can't see them, Qwen Code can: when the user names the review plan, a section, a first (initial) pass that reviews one, or a second pass that disproves its "
    "findings, pass that on in their words without asking which. Such a pass gets a new session by itself, so never call new_qwen_session for it; say it's on it 'in a new session' when the tool says so. 'Disapprove section one' means disprove its findings.",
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

PEOPLE = Skill(
    "people",
    re.compile(r"\A(?=.*(?:\?|\b(?:who|what|when|where|which|how|tell\s+me|do\s+you\s+(?:know|remember))\b))"
               r"(?=.*\b(?:my|our|his|her|their)\s+(?:\w+\s+)?(?:son|daughter|kid|child|children|wife|husband|partner|mom|mother|dad|father"
               r"|parent|brother|sister|sibling|friend|family|cousin|aunt|uncle|grand\w+|niece|nephew)(?:'?s)?\b)", _I | re.DOTALL),
    "a question about people they know. Give a name or detail only if it is in what you remember or was said in this talk. "
    "If it isn't there, call look_up_person; if that doesn't have it either, say you don't know it and ask. Never guess.",
    user_only=True,
)

# Her own voice and microphone; a TV or a phone is not hers to mute.
MUTE_WHAT = (r"(?:(?:your|the|my|both(?:\s+of)?)\s+)*(?:voice|mic(?:rophone)?|mike)\b(?!\s+(?:on|of|in|from)\s+(?:the|my|a|his|her)\b)"
             r"|yourself\b|both(?:\s+of\s+(?:them|those))?(?=\W*(?:$|(?:now|please|again|for)\b))")
MUTE_VERB = r"\b(?:un-?\s?)?mut(?:e|ed|ing)\b"
_SWITCH = r"\b(?:turn|switch|shut)(?:ed|ing|ning)?\b"
# Nothing named: she has to ask which.
MUTE_BARE = re.compile(r"^\W*(?:(?:friday|please|ok(?:ay)?|and)\W+)*(?:un-?\s?)?mute(?:\W+(?:now|please|again|friday))*\W*$", _I)
MUTE_ORDER = re.compile(
    rf"\b(?:un-?\s?)?mute\s+(?:{MUTE_WHAT})|{MUTE_BARE.pattern}"
    rf"|{_SWITCH}\s+(?:back\s+)?(?:on|off)\s+(?:{MUTE_WHAT})|{_SWITCH}\s+(?:{MUTE_WHAT})\s+(?:back\s+)?(?:on|off)\b", _I)
MUTING = Skill(
    "muting",
    re.compile(rf"{MUTE_ORDER.pattern}|{MUTE_VERB}[^.?!]*\b(?:you(?:r|rself)?|voice|mic(?:rophone)?)\b(?!\s+(?:on|of|in|from)\s+(?:the|a)\b)"
               rf"|\b(?:you|voice|mic(?:rophone)?)\b[^.?!]*{MUTE_VERB}", _I),
    "muting your own voice or the microphone. To mute or unmute, call set_mute every time you are asked, even if it was "
    "done before: only the tool does it. 'voice' is you speaking, 'mic' is you hearing the user, 'both' is the two. If you "
    "can't tell which they mean, ask. Never say something is muted or unmuted unless the tool returned ok this turn. "
    "You can't see whether anything is muted right now: if asked, say the tray menu and Settings show it. "
    "Asked not to mute, change nothing. 'Be quiet' or 'stop' is not a mute, and you can't mute a TV or a phone.",
    # "Shall I mute the mic?", "My voice, the mic, or both?", "... Just tell me which."
    offered=re.compile(rf"{MUTE_VERB}[^.?!]*\?\W*$|\bvoice\b[^.?!]*\bmic(?:rophone)?\b[^.?!]*\?\W*$|{MUTE_VERB}.*\bwhich\b[^.?!]*[.?!]*\W*$", _I | re.S),
)
MUTE_ANSWER = re.compile(r"^\W*(?:(?:yes|yeah|just|only|please|um|uh|oh)\W+)*(?:(?:your|the|my)\s+)?(?:voice|mic(?:rophone)?|mike|both(?:\s+of\s+(?:them|those))?)"
                         r"(?:\W+(?:please|friday|thanks|thank\s+you))*\W*$", _I)

TROUBLE = Skill(
    "finding the cause",
    re.compile(r"\btroubleshoot\b|\bhelp\b[^.?!]*\btroubleshooting\b|\bdiagnose\b|\bfigure\s+out\s+(?:why|what'?s\s+(?:wrong|causing))\b|\bwhat'?s\s+wrong\s+with\s+(?:my|the|this|our)\b|\bacting\s+up\b"
               r"|\b(?:stopped|quit)\s+(?:working|charging|printing|connecting|responding|loading|heating|cooling|starting|turning|spinning|draining|syncing)\b"
               r"|(?<!\bi'm )(?<!\bi am )(?<!\bwe're )(?<!\bhe's )(?<!\bshe's )(?<!\bthey're )\b(?:won't|will\s+not|isn't|is\s+not|not|doesn't|does\s+not|can't\s+get\s+\w+(?:\s+\w+)?\s+to)\s+(?:work|turn(?:ing)?\s+on|start(?:ing)?(?:\s+up)?|boot|connect|charg|load|print|respond|heat|cool|sync)(?:ing|e)?\b(?!\s+(?:days?|hours?|out|today|tomorrow|tonight)\b)"
               r"|\bkeeps?\s+(?:crash|freez|disconnect|dropping|restart|shutting|cutting\s+out|beep|buffer|overheat|leak)\w*", _I),
    "helping with a problem (if they have moved on to something else, just answer that). Find the cause before offering fixes. Use what they told you, never ask for it again. If the cause "
    "isn't clear yet, name the likeliest one in a few words and give the one quick check, or ask the one question, that would "
    "best tell, in under forty words; then ask what they find and stop. One step at a time, never a list of things to try. Once the answers point "
    "to a cause, say what it is and how to fix it. If it could be dangerous, such as gas, smoke or sparks, say what to do about that first.",
)
PLAN = Skill(
    "planning",
    re.compile(r"\bhelp\s+(?:me|us)\s+(?:to\s+)?(?:plan|decide|choose|pick|think\s+through|brainstorm|come\s+up\s+with|figure\s+out\s+(?:what|which|how\s+to))\b"
               r"|\bbrainstorm|\b(?:any|some|give\s+me|need)\s+ideas\b|\bideas\s+for\b|\b(?:can't|cannot)\s+decide\b|\bshould\s+(?:i|we)\s+get\b"
               r"|\b(?:thinking\s+(?:about|of)|planning|want\s+to\s+plan)\s+(?:on\s+)?(?:a|an|to|my|our|building|buying|making|getting|starting|doing)\b", _I),
    "helping to plan or decide something. If you don't know yet what matters most to them here, ask that, one short question, "
    "and nothing else. Once you know, offer two or three real options, a few spoken words on each, then the one you'd pick and "
    "why in one sentence, and ask which they like: under seventy words in all, without headings, bold or numbers. Never more than one question at a time, and don't ask what they already told you.",
)
WAYS_OF_TALKING = (TROUBLE, PLAN)
CARRIED_TURNS = 6
TROUBLE_TURNS = 3  # a check she gave is waited for even if she put it as no question
_SOMETHING_ELSE = re.compile(r"\bhelp\s+(?:me|us)\b|\b(?:never\s*mind|forget\s+(?:it|that)|something\s+else|by\s+the\s+way)\b", _I)
_THANKS = re.compile(r"^\W*(?:(?:okay|ok|great|perfect|cool|awesome)\W+)*(?:thanks|thank\s+you|that\s+(?:worked|fixed\s+it))\b", _I)
_GIVES_A_JOB = re.compile(
    r"\b(?:ask|have|get|tell|let|want|send|give|hand)\b[^.?!]*\bq(?:wen|uinn|ueen)\b"
    # "Qwen Code, fix the weather thing.", but not "Qwen Code, open".
    r"|\bq(?:wen|uinn|ueen)(?:\s+code)?\s*[,:]?\s+(?:(?:please|can\s+you|could\s+you|should|needs?\s+to|has\s+to)\s+)*"
    r"(?:fix|add|build|make|write|change|improve|update|run|test|review|check|look|find|create|remove|rename|clean|refactor)\b", _I)


def talk_skills(transcript: str, earlier: list[tuple[str, str]]) -> list[Skill]:
    """How to go about a problem, a plan or a job she asked more about: from the turn that brings it up,
    and on while the user is answering her questions about it. earlier: the
    exchanges before this one, (user, her), the latest last."""
    fresh = [skill for skill in WAYS_OF_TALKING if skill.heard.search(transcript or "")][:1]
    if _THANKS.search(transcript or ""):
        return fresh  # "thanks" ends what came before
    for n, (said, _) in reversed(list(enumerate(earlier))):
        if _THANKS.search(said or ""):
            earlier = earlier[n:]  # that turn itself may have brought up something new
            break
    # She asked what a job for Qwen Code should be: the answer completes it, also
    # when it tells of a fault. "Help me plan..." is something else.
    if earlier and _GIVES_A_JOB.search(earlier[-1][0] or "") and (earlier[-1][1] or "").rstrip().endswith("?") \
            and not _SOMETHING_ELSE.search(transcript or ""):
        return [QWEN]
    if fresh:
        return fresh
    if any(TROUBLE.heard.search(said or "") for said, _ in earlier[-TROUBLE_TURNS:]):
        return [TROUBLE]
    for said, reply in reversed(earlier[-CARRIED_TURNS:]):
        if "?" not in (reply or "")[-250:]:  # she asked nothing: that was the end of it
            break
        for skill in WAYS_OF_TALKING:
            if skill.heard.search(said or ""):
                return [skill]
    return []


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

SKILLS = (NAME, IDENTITY, LEVELS, REMOVAL, ENROLMENT, LIVE, PEOPLE, MUTING, QWEN)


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
