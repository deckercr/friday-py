import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime

from app.memory.extraction import (
    AddOp,
    ExtractionOutputInvalid,
    _clean,
    _text_of,
    friday_update_allowed,
    load_operations,
    parse_add,
    reply_names,
    resolve_add,
)
from app.memory.prompt import strip_code
from app.memory.store import Fact, FactUpdate, Move, NewFact, Person, is_short_name, is_usable_term

logger = logging.getLogger(__name__)

CORRECTION_MAX_TOKENS = 600
RECENT_MESSAGE_MAX_CHARS = 600
MAX_OPERATIONS = 10
MAX_TERMS = 10
TERM_MAX_CHARS = 60

_TRIGGERS = re.compile(
    "|".join(
        [
            r"\bforget\b",
            r"\bremember (that|this)\b",
            r"\bdon'?t forget\b",
            r"\bbetween (us|you and me)\b",
            r"\bkeep (that|this|it) (private|to yourself|secret)\b",
            r"\b(everyone|anybody|anyone|the family) can know\b",
            r"\btell (everyone|the family)\b",
            r"\bthat'?s (wrong|not right|not true|incorrect)\b",
            r"\bnot (true|right) anymore\b",
            r"\bupdate that\b",
            r"\bcorrect that\b",
            r"\bchange (that|it|my)\b",
            r"\bupdate my\b",
            r"\bbetween (me and you|you and me)\b",
            r"\bkeep\b.{0,40}\bprivate\b",
            # Plain statements that set or replace a fact about the user.
            r"(^|[.!?,])\s*((actually|so|well|oh|and|also|hey) )?my (new )?favou?rites?\b"
            r".{0,40}\b(is|are|isn'?t|aren'?t)\b",
            r"\bmy\b.{0,40}\b(is|are) now\b",
        ]
    ),
    re.IGNORECASE,
)


def wants_correction(text: str) -> bool:
    """A cheap pre-filter: only a request that matches pays for a model call."""
    return _TRIGGERS.search(text.replace("’", "'")) is not None


_DEICTIC_FORGET = re.compile(r"(?<!don't )(?<!not )(?<!never )\bforget (that|this|it)\b", re.IGNORECASE)


def is_deictic_forget(text: str) -> bool:
    """"Forget that": the user means the last exchange, not a named thing."""
    return _DEICTIC_FORGET.search(text.replace("’", "'")) is not None


_BARE_REMEMBER = re.compile(
    r"\W*((ok(ay)?|so|well|hey|and|yes|friday|please|(can|could|will|would) you)\W+)*"
    r"(remember|don'?t forget) (that|this)(\W+(for me|please|friday|okay))*\W*", re.IGNORECASE)


def is_bare_remember(text: str) -> bool:
    """"Remember that.": what to keep stands in the last answer, not in the words."""
    return _BARE_REMEMBER.fullmatch(text.replace("’", "'")) is not None


CORRECTION_SYSTEM_PROMPT = """\
You change the long-term memory of Friday, a voice assistant, when the user asks her to. You
will see the last exchanges, the facts she remembers and the user's latest request. Reply with
JSON only, no other text: {"operations": [...]}, where each operation is one of
{"op": "forget", "ids": [<ids of remembered facts>], "terms": ["<word or name>", ...]}
{"op": "fix", "id": <id of a remembered fact>, "text": "<the corrected fact>"}
{"op": "move", "id": <id of a remembered fact>, "to": "private" | "household"}
{"op": "remember", "text": "...", "subject": "user" | "friday" | {"name": "...", "relationship": "..."}, "layer": "private" | "household" | "friday", "core": false}
Rules:
- Only act on what the user asked in the request. Do not tidy, merge or change anything else.
- If the request is not about changing memory (a question, "I forgot my keys"), reply
  {"operations": []}.
- "that" and "it" refer to the last exchange.
- forget: ids are the remembered facts to delete; terms are the words and names that identify
  the thing in conversation (include variants, for example "new job" and "job offer"), so past
  conversations that mention it can be deleted too.
- Forgetting something that was only talked about, with no remembered fact, is still a forget: give "ids": [] and the terms.
- fix: use it when a remembered fact is wrong or out of date; give the whole corrected fact.
- A plain statement about the user, such as "my favorite snack is chocolate", is a remember, or a
  fix when it replaces a remembered fact.
- move: "household" shares a private fact with the family; "private" makes a household fact
  private to the user. Never move facts about Friday herself.
- remember: write facts about the user in the third person ("The user ...", "Jenna, the user's
  sister, ..."), as an absolute statement, not a quote. A subject given as {"name",
  "relationship"} must be a person. When unsure whether something is household, keep it private.
- core: true only for identity facts: a person's name, their relationship to the user, who
  someone is. Otherwise false.
"""


class CorrectionOutputInvalid(Exception):
    pass


@dataclass(frozen=True)
class ForgetOp:
    fact_ids: tuple[int, ...]
    terms: tuple[str, ...]


@dataclass(frozen=True)
class FixOp:
    fact_id: int
    text: str


@dataclass(frozen=True)
class MoveOp:
    fact_id: int
    to: str  # "private" | "household"


def _clip(text: str) -> str:
    text = strip_code(text).strip()
    if len(text) <= RECENT_MESSAGE_MAX_CHARS:
        return text
    return text[: RECENT_MESSAGE_MAX_CHARS - 1].rstrip() + "…"


def _fact_line(f: Fact) -> str:
    layer = "private" if f.owner_layer == "person" else f.owner_layer
    return f"[{f.id}] ({layer}) {f.text}"


def build_correction_request(
    request: str, recent: list[dict], facts: list[Fact], people: list[Person]
) -> str:
    lines = ["Recent conversation:"]
    for m in recent:
        speaker = "User" if m.get("role") == "user" else "Friday"
        lines.append(f"{speaker}: {_clip(str(m.get('content', '')))}")
    if not recent:
        lines.append("(none)")
    lines += ["", "Remembered facts:"]
    lines += [_fact_line(f) for f in facts] if facts else ["(none)"]
    lines += ["", "People already known:", "- the user (primary user)"]
    for p in people:
        if p.name:
            lines.append(f"- {p.name} ({p.relationship})")
    lines += ["", f"The user's request: {request.strip()}"]
    return "\n".join(lines)


def _parse_forget(raw: dict, offered: dict[int, Fact]) -> ForgetOp | str:
    ids_raw = raw.get("ids", [])
    terms_raw = raw.get("terms", [])
    if not isinstance(ids_raw, list) or not isinstance(terms_raw, list):
        return "bad ids or terms"
    ids = tuple(
        dict.fromkeys(
            i for i in ids_raw if isinstance(i, int) and not isinstance(i, bool) and i in offered
        )
    )
    terms: list[str] = []
    for t in terms_raw:
        if not isinstance(t, str):
            continue
        t = _clean(t)
        if len(t) <= TERM_MAX_CHARS and is_usable_term(t) and t.lower() not in (
            x.lower() for x in terms
        ):
            terms.append(t)
        if len(terms) >= MAX_TERMS:
            break
    # Words too common to search for leave an empty one: "forget that" still means
    # the last exchange (corrector.py), anything else forgets nothing.
    if not ids and not terms and not any(isinstance(t, str) and t.strip() for t in terms_raw):
        return "nothing to forget"
    return ForgetOp(ids, tuple(terms))


def _parse_correction_op(raw, offered: dict[int, Fact]):
    if not isinstance(raw, dict):
        return "not an object"
    kind = raw.get("op")
    if kind == "forget":
        return _parse_forget(raw, offered)
    if kind == "remember":
        return parse_add(raw)
    if kind not in ("fix", "move"):
        return "unknown op"
    fid = raw.get("id")
    if isinstance(fid, bool) or not isinstance(fid, int) or fid not in offered:
        return "id was not offered"
    if kind == "fix":
        text = _text_of(raw)
        if text.startswith("!"):
            return text[1:]
        return FixOp(fid, text)
    current = {"person": "private", "household": "household"}.get(offered[fid].owner_layer)
    to = raw.get("to")
    if current is None:
        return "fact cannot be moved"
    if to not in ("private", "household") or to == current:
        return "bad destination"
    return MoveOp(fid, to)


def parse_correction(text: str, offered: dict[int, Fact]) -> list[ForgetOp | FixOp | MoveOp | AddOp]:
    try:
        raw_ops = load_operations(text)
    except ExtractionOutputInvalid as e:
        raise CorrectionOutputInvalid(str(e)) from e
    kept = []
    for raw in raw_ops:
        op = _parse_correction_op(raw, offered)
        if isinstance(op, str):
            kind = raw.get("op") if isinstance(raw, dict) else None
            logger.warning(
                "Dropped an invalid correction operation (%s): %s",
                kind if kind in ("forget", "fix", "move", "remember") else "unknown", op,
            )
            continue
        kept.append(op)
    if len(kept) > MAX_OPERATIONS:
        logger.warning(
            "Correction reply had %d valid operations; kept %d, dropped %d",
            len(kept), MAX_OPERATIONS, len(kept) - MAX_OPERATIONS,
        )
        kept = kept[:MAX_OPERATIONS]
    return kept


@dataclass
class CorrectionPlan:
    forget: ForgetOp | None
    adds: list[NewFact]
    fixes: list[FactUpdate]
    moves: list[Move]


def plan_correction(
    ops: list[ForgetOp | FixOp | MoveOp | AddOp],
    speaker_id: int,
    offered: dict[int, Fact],
    people: list[Person],
    subject_ids: dict[str, int],
) -> CorrectionPlan:
    known_names = [p.name for p in people if p.name] + reply_names(ops)
    forget_ids: list[int] = []
    forget_terms: list[str] = []
    any_forget = False
    adds: list[NewFact] = []
    fixes: list[FactUpdate] = []
    moves: list[Move] = []
    for op in ops:
        if isinstance(op, ForgetOp):
            any_forget = True
            forget_ids += [i for i in op.fact_ids if i in offered]
            forget_terms += op.terms
        elif isinstance(op, FixOp):
            fact = offered.get(op.fact_id)
            if fact is None:
                continue
            if fact.owner_layer == "friday" and not friday_update_allowed(
                fact.text, op.text, known_names
            ):
                continue
            fixes.append(FactUpdate(op.fact_id, op.text))
        elif isinstance(op, MoveOp):
            fact = offered.get(op.fact_id)
            if fact is None or fact.owner_layer not in ("person", "household"):
                continue
            to_layer = "person" if op.to == "private" else "household" if op.to == "household" else None
            if to_layer is None or to_layer == fact.owner_layer:
                continue
            moves.append(Move(op.fact_id, to_layer))
        elif isinstance(op, AddOp):
            subject_id = None
            if op.subject.kind == "person":
                subject_id = subject_ids.get((op.subject.name or "").lower())
                if subject_id is None:
                    continue
            adds.append(resolve_add(op, speaker_id, subject_id, known_names))
    forget = None
    if any_forget:
        seen: set[str] = set()
        terms = tuple(t for t in forget_terms if not (t.lower() in seen or seen.add(t.lower())))
        forget = ForgetOp(tuple(dict.fromkeys(forget_ids)), terms)
    if forget is not None and forget.fact_ids:
        gone = set(forget.fact_ids)
        fixes = [f for f in fixes if f.fact_id not in gone]
        moves = [m for m in moves if m.fact_id not in gone]
    return CorrectionPlan(forget, adds, fixes, moves)


@dataclass
class CorrectionOutcome:
    attempted: bool
    failed: bool = False
    forgot_facts: int = 0
    forgot_exchanges: int = 0
    forgot_messages: int = 0
    terms: tuple[str, ...] = ()
    forget_requested: bool = False
    forgot_last_exchange: bool = False
    fixed: list[str] = field(default_factory=list)
    moved: list[tuple[str, str]] = field(default_factory=list)
    remembered: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # asked for, but the fact had just changed
    blanked_turns: list[datetime] = field(default_factory=list)  # when each ended

    @property
    def forgot(self) -> bool:
        return self.forget_requested

    @property
    def changed(self) -> bool:
        return bool(
            self.forgot_facts
            or self.forgot_exchanges
            or self.fixed
            or self.moved
            or self.remembered
        )


_HEADER = "Memory change for the user's last request (confirm it briefly in your reply):"
_FAILED = (
    "Memory change for the user's last request: it could not be made right now "
    "(memory unavailable). Tell the user you couldn't change your memory this time."
)


_UNCHANGED = (
    "No change was made to your memory for this request. "
    "Do not say that anything was saved, changed, moved or forgotten."
)


def describe(outcome: CorrectionOutcome) -> str | None:
    if not outcome.attempted:
        return None
    if outcome.failed:
        return _FAILED
    lines: list[str] = []
    if outcome.forget_requested:
        if outcome.forgot_facts or outcome.forgot_exchanges:
            lines.append(
                f"- Forgotten: {outcome.forgot_facts} saved facts and "
                f"{outcome.forgot_exchanges} past exchanges. "
                "Do not repeat or describe what was forgotten."
            )
        else:
            lines.append("- Nothing matching was found to forget; say so.")
    lines += [f"- Corrected: {t}" for t in outcome.fixed]
    for text, to in outcome.moved:
        where = "shared with the household" if to == "household" else "private to the user"
        lines.append(f"- Now {where}: {text}")
    lines += [f"- Saved: {t}" for t in outcome.remembered]
    skipped = [f"- Not changed, as that memory was changed or removed a moment ago; say so: {t}"
               for t in outcome.skipped]
    if not lines:
        return "\n".join([_UNCHANGED, *skipped])
    lines += skipped
    return "\n".join([_HEADER, *lines])


def _term_regex(term: str) -> re.Pattern | None:
    term = term.strip()
    if not is_usable_term(term):
        return None
    start = r"(?<!\w)" if re.match(r"\w", term[0]) else ""
    end = r"(?!\w)" if re.match(r"\w", term[-1]) else ""
    return re.compile(start + re.escape(term) + end, 0 if is_short_name(term) else re.IGNORECASE)


def drop_exchanges_mentioning(history: list[dict], terms: tuple[str, ...],
                              turns: Iterable[datetime] = (),
                              theirs: Callable[[dict], bool] = lambda message: True) -> None:
    """Remove, in place, each user message with the assistant message right after
    it when either of the two mentions a term, or when its turn is one of `turns`
    (when they ended: those the archive blanked). Only exchanges that are `theirs`."""
    turns = set(turns)
    patterns = [p for t in terms if (p := _term_regex(t))]
    if not patterns and not turns:
        return
    kept: list[dict] = []
    i = 0
    while i < len(history):
        m = history[i]
        if m.get("role") == "user":
            nxt = history[i + 1] if i + 1 < len(history) else None
            reply = nxt if nxt is not None and nxt.get("role") == "assistant" else None
            texts = [str(m.get("content", ""))] + ([str(reply.get("content", ""))] if reply else [])
            if theirs(m) and (getattr(m, "at", None) in turns or any(p.search(t) for p in patterns for t in texts)):
                i += 2 if reply else 1
                continue
        kept.append(m)
        i += 1
    history[:] = kept
