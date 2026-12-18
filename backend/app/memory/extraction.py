import json
import logging
import re
from dataclasses import dataclass
from datetime import date

from app.memory.prompt import strip_code
from app.memory.store import ArchivedMessage, Fact, NewFact, Person

logger = logging.getLogger(__name__)

WINDOW_EXCHANGES = 6  # messages per request = 2 * WINDOW_EXCHANGES
MESSAGE_MAX_CHARS = 1200
RELATED_FACT_LIMIT = 12
RELATED_MIN_SIMILARITY = 0.3
EXTRACT_MAX_TOKENS = 1500  # ~25 operations; live turns still interrupt per token
MAX_OPERATIONS = 20
FACT_MAX_CHARS = 300
NAME_MAX_CHARS = 60
CONVERSATION_FACT_LIMIT = 40  # the conversation's own facts offered back to later windows

# Person names the model may give that are really the user or Friday herself.
_USER_NAMES = {"user", "the user", "me", "myself"}
_FRIDAY_NAMES = {"friday"}
# Friday herself is "she", so only these pronouns point at someone else.
_OTHER_PRONOUNS = ("he", "him", "his")

EXTRACTION_SYSTEM_PROMPT = """\
You maintain the long-term memory of Friday, a voice assistant, about the user (the person
talking to her), his family and other people he mentions, and Friday herself. You will see the
facts already remembered and part of a conversation. Reply with JSON only, no other text:
{"operations": [...]}, where each operation is one of
{"op": "add", "text": "...", "subject": "user" | "friday" | {"name": "...", "relationship": "..."}, "layer": "private" | "household" | "friday", "core": true | false}
{"op": "update", "id": <id of a remembered fact>, "text": "<the corrected or completed fact>"}
Rules:
- Only record things worth remembering for weeks or years: facts about people, preferences,
  plans, projects, events, decisions, promises. Skip small talk, questions, and anything
  Friday said that the user did not confirm.
- One short fact per operation, in the third person ("The user ...", "Jenna, the user's sister,
  ...", "Friday ..."), with absolute dates (the conversation date is given) instead of words
  like "tomorrow" or "next week".
- Use update, not add, when a remembered fact is now wrong, out of date or incomplete. Never add
  something already remembered.
- "relationship" is the person's relationship to the user ("sister", "coworker"); reuse the
  names of people already known. A subject given as {"name", "relationship"} must be a person:
  devices, apps, pets, places and things are never people, so file facts about them with
  subject "user" (or "friday" if they are Friday's).
- layer: "private" (only the user may hear it) is the default. Use "household" only for
  everyday family knowledge everyone at home may know (birthdays, schedules, allergies, who is
  who), or when the user says everyone can know. Use "friday" only for facts about Friday
  herself that mention no person. When unsure, use "private".
- core: true only for identity facts needed in every conversation: the user's name, family
  members' names and relationships, and who Friday is.
- If nothing is worth remembering, reply {"operations": []}.
"""

_LAYERS = ("private", "household", "friday")


class ExtractionOutputInvalid(Exception):
    pass


@dataclass(frozen=True)
class SubjectRef:
    kind: str  # "user" | "friday" | "person"
    name: str | None = None
    relationship: str = ""


@dataclass(frozen=True)
class AddOp:
    text: str
    subject: SubjectRef
    layer: str  # "private" | "household" | "friday"
    core: bool


@dataclass(frozen=True)
class UpdateOp:
    fact_id: int
    text: str


def _clip(text: str) -> str:
    text = strip_code(text).strip()
    if len(text) <= MESSAGE_MAX_CHARS:
        return text
    return text[: MESSAGE_MAX_CHARS - 1].rstrip() + "…"


def _fact_line(f: Fact) -> str:
    layer = "private" if f.owner_layer == "person" else f.owner_layer
    tags = f"{layer}, core" if f.core else layer
    return f"[{f.id}] ({tags}) {f.text}"


def build_request(
    conversation_date: date,
    messages: list[ArchivedMessage],
    core: list[Fact],
    related: list[Fact],
    people: list[Person],
) -> str:
    lines = [f"Conversation date: {conversation_date:%A, %d %B %Y}", ""]
    lines += ["People already known:", "- the user (primary user)"]
    for p in people:
        if p.name:
            lines.append(f"- {p.name} ({p.relationship})")
    lines += ["", "Remembered facts:"]
    facts = [*core, *related]
    lines += [_fact_line(f) for f in facts] if facts else ["(none)"]
    lines += ["", "Conversation:"]
    for m in messages:
        speaker = "User" if m.role == "user" else "Friday"
        lines.append(f"{speaker}: {_clip(m.content)}")
    return "\n".join(lines)


def _clean(text: str) -> str:
    return text.replace("\x00", "").strip()


def _text_of(raw: dict) -> str:
    """The cleaned text of an operation, or a dropped-reason prefixed with "!"."""
    text = raw.get("text")
    if not isinstance(text, str):
        return "!no text"
    text = _clean(text)
    if not text:
        return "!empty text"
    if len(text) > FACT_MAX_CHARS:
        return "!text too long"
    return text


def _parse_one(raw, offered_ids: set[int]) -> AddOp | UpdateOp | str:
    """The operation, or the reason it was dropped."""
    if not isinstance(raw, dict):
        return "not an object"
    kind = raw.get("op")
    if kind not in ("add", "update"):
        return "unknown op"
    if kind == "add":
        return parse_add(raw)
    text = _text_of(raw)
    if text.startswith("!"):
        return text[1:]
    fid = raw.get("id")
    if isinstance(fid, bool) or not isinstance(fid, int) or fid not in offered_ids:
        return "id was not offered"
    return UpdateOp(fid, text)


def parse_add(raw: dict) -> AddOp | str:
    """The add operation in `raw` (its "op" is not looked at), or the reason it
    was dropped."""
    text = _text_of(raw)
    if text.startswith("!"):
        return text[1:]
    subject = raw.get("subject")
    if subject == "user":
        ref = SubjectRef("user")
    elif subject == "friday":
        ref = SubjectRef("friday")
    elif isinstance(subject, dict):
        name = subject.get("name")
        name = _clean(name) if isinstance(name, str) else ""
        if not name or len(name) > NAME_MAX_CHARS:
            return "bad subject name"
        rel = subject.get("relationship")
        rel = _clean(rel)[:NAME_MAX_CHARS] if isinstance(rel, str) else ""
        if name.lower() in _USER_NAMES:
            ref = SubjectRef("user")
        elif name.lower() in _FRIDAY_NAMES:
            ref = SubjectRef("friday")
        else:
            ref = SubjectRef("person", name, rel)
    else:
        return "bad subject"
    layer = raw.get("layer")
    if layer not in _LAYERS:
        layer = "private"
    return AddOp(text, ref, layer, raw.get("core") is True)


_OPERATIONS_ARRAY = re.compile(r'"operations"\s*:\s*\[')


def _salvage(body: str) -> list | None:
    """The complete elements of a cut-off operations array, in order, or None
    when no element completed (or there is no array at all)."""
    found = _OPERATIONS_ARRAY.search(body)
    if found is None:
        return None
    decoder = json.JSONDecoder()
    items, pos = [], found.end()
    while True:
        while pos < len(body) and body[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(body) or body[pos] == "]":
            break
        try:
            item, pos = decoder.raw_decode(body, pos)
        except json.JSONDecodeError:
            break
        items.append(item)
    return items or None


def load_operations(text: str) -> list:
    """The raw operations of a model reply: code fences and surrounding prose are
    tolerated, and a cut-off array keeps its complete elements. Raises
    ExtractionOutputInvalid when there is no operations list."""
    body = text.strip()
    body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
    body = re.sub(r"\s*```$", "", body)
    start, end = body.find("{"), body.rfind("}")
    raw_ops = None
    error = "no JSON object in the reply"
    if start != -1 and end > start:
        try:
            data = json.loads(body[start : end + 1])
        except json.JSONDecodeError as e:
            error = f"reply is not valid JSON: {e}"
        else:
            if not isinstance(data, dict) or not isinstance(data.get("operations"), list):
                raise ExtractionOutputInvalid("reply has no operations list")
            raw_ops = data["operations"]
    if raw_ops is None:
        raw_ops = _salvage(body)
        if raw_ops is None:
            raise ExtractionOutputInvalid(error)
        logger.warning(
            "Model reply was cut off or malformed; keeping its %d complete operations",
            len(raw_ops),
        )
    return raw_ops


def parse_operations(text: str, offered_ids: set[int]) -> list[AddOp | UpdateOp]:
    raw_ops = load_operations(text)
    kept: list[AddOp | UpdateOp] = []
    for raw in raw_ops:
        op = _parse_one(raw, offered_ids)
        if isinstance(op, str):
            kind = raw.get("op") if isinstance(raw, dict) else None
            logger.warning(
                "Dropped an invalid extraction operation (%s): %s",
                kind if kind in ("add", "update") else "unknown", op,
            )
            continue
        kept.append(op)
        if len(kept) >= MAX_OPERATIONS:
            break
    return kept


def mentions(text: str, word: str) -> bool:
    """Whole-word, case-insensitive; works for names that end in punctuation."""
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None


def _names_someone(text: str, known_names: list[str]) -> bool:
    return any(mentions(text, n) for n in known_names if n) or any(
        mentions(text, w) for w in _OTHER_PRONOUNS
    )


def resolve_add(
    op: AddOp, speaker_id: int, subject_person_id: int | None, known_names: list[str]
) -> NewFact:
    """known_names must hold every person named anywhere in the reply, not just
    those seen so far, so the order of operations cannot leak a name."""
    if op.subject.kind == "user":
        subject_id = speaker_id
    elif op.subject.kind == "friday":
        subject_id = None
    else:
        subject_id = subject_person_id
    layer = op.layer
    if layer == "friday" and (
        op.subject.kind != "friday"
        or mentions(op.text, "user")
        or _names_someone(op.text, known_names)
    ):
        layer = "private"
    if layer == "friday":
        return NewFact("friday", None, subject_id, op.text, op.core)
    if layer == "household":
        return NewFact("household", None, subject_id, op.text, op.core)
    return NewFact("person", speaker_id, subject_id, op.text, op.core)


def _user_mentions(text: str) -> int:
    return len(re.findall(r"(?<!\w)user(?!\w)", text, re.IGNORECASE))


def friday_update_allowed(old_text: str, new_text: str, known_names: list[str]) -> bool:
    """An update of a friday-layer fact keeps that layer, so it must not bring in
    a person: no known name, no he/him/his, and no more mentions of "the user"
    than the old text had (some of Friday's own facts say "the user")."""
    if _names_someone(new_text, known_names):
        return False
    return _user_mentions(new_text) <= _user_mentions(old_text)


def reply_names(ops: list[AddOp | UpdateOp]) -> list[str]:
    """Every person-subject name the reply's adds introduce."""
    return [op.subject.name for op in ops if isinstance(op, AddOp) and op.subject.kind == "person"]


def normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".").rstrip()
