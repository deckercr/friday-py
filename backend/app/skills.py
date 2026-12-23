"""Skills: short how-tos for the multi-step tool tasks she tends to fake
(saying "Done" without calling the tool). A skill whose trigger matches the
user's words, or her last reply, is added to that turn's instructions as a
"Skill: ..." line, and the turn thinks before it acts. Replayed against her
real model, a how-to plus thinking made her call the tool every time; either
alone did not."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    heard: re.Pattern  # matched against the user's words
    how_to: str
    offered: re.Pattern | None = None  # matched against her last reply (default: heard)

    def matches(self, transcript: str, last_reply: str | None) -> bool:
        if self.heard.search(transcript or ""):
            return True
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
                r"|\bmatch\s+percentage\b")
LEVELS = Skill(
    "levels",
    re.compile(_LEVEL_WORDS + r"|\b(?:percent|%)[^.?!]*\bmatch\b|\bmatch\b[^.?!]*(?:\bpercent\b|%)", _I),
    "changing a voice match level. To change a level call propose_match_level (value as a "
    "fraction, 0.51 for 51%), then tell them to confirm; on their yes call confirm_match_level; "
    "'undo that' calls undo_match_level. Never say a level changed unless a tool returned ok "
    "this turn. Use the numbers in 'Changes allowed right now'.",
    # Her "74 percent match" in a who's-talking answer is no level talk.
    offered=re.compile(_LEVEL_WORDS, _I),
)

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

SKILLS = (NAME, LEVELS, REMOVAL, ENROLMENT)


def skills_for(transcript: str, last_reply: str | None) -> list[Skill]:
    """The skills whose triggers match the user's words or her last reply."""
    return [s for s in SKILLS if s.matches(transcript, last_reply)]


def skill_lines(skills: list[Skill]) -> str:
    """The skills as lines for the turn's instructions."""
    return "\n".join(f"Skill: {s.how_to}" for s in skills)
