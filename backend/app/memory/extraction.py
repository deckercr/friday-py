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
EXTRACT_MAX_TOKENS = 600
MAX_OPERATIONS = 20
FACT_MAX_CHARS = 300
NAME_MAX_CHARS = 60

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
  names of people already known.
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


def _parse_one(raw, offered_ids: set[int]) -> AddOp | UpdateOp | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("op")
    text = raw.get("text")
    if kind not in ("add", "update") or not isinstance(text, str):
        return None
    text = text.strip()
    if not text or len(text) > FACT_MAX_CHARS:
        return None
    if kind == "update":
        fid = raw.get("id")
        if isinstance(fid, bool) or not isinstance(fid, int) or fid not in offered_ids:
            return None
        return UpdateOp(fid, text)
    subject = raw.get("subject")
    if subject == "user":
        ref = SubjectRef("user")
    elif subject == "friday":
        ref = SubjectRef("friday")
    elif isinstance(subject, dict):
        name = subject.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > NAME_MAX_CHARS:
            return None
        rel = subject.get("relationship")
        rel = rel.strip()[:NAME_MAX_CHARS] if isinstance(rel, str) else ""
        ref = SubjectRef("person", name.strip(), rel)
    else:
        return None
    layer = raw.get("layer")
    if layer not in _LAYERS:
        layer = "private"
    return AddOp(text, ref, layer, raw.get("core") is True)


def parse_operations(text: str, offered_ids: set[int]) -> list[AddOp | UpdateOp]:
    body = text.strip()
    body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
    body = re.sub(r"\s*```$", "", body)
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end < start:
        raise ExtractionOutputInvalid("no JSON object in the reply")
    try:
        data = json.loads(body[start : end + 1])
    except json.JSONDecodeError as e:
        raise ExtractionOutputInvalid(f"reply is not valid JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("operations"), list):
        raise ExtractionOutputInvalid("reply has no operations list")
    kept: list[AddOp | UpdateOp] = []
    for raw in data["operations"]:
        op = _parse_one(raw, offered_ids)
        if op is None:
            logger.warning("Dropped an invalid extraction operation: %.200r", raw)
            continue
        kept.append(op)
        if len(kept) >= MAX_OPERATIONS:
            break
    return kept


def _mentions(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


def resolve_add(
    op: AddOp, speaker_id: int, subject_person_id: int | None, known_names: list[str]
) -> NewFact:
    if op.subject.kind == "user":
        subject_id = speaker_id
    elif op.subject.kind == "friday":
        subject_id = None
    else:
        subject_id = subject_person_id
    layer = op.layer
    if layer == "friday" and (
        op.subject.kind != "friday"
        or _mentions(op.text, "user")
        or any(_mentions(op.text, n) for n in known_names if n)
    ):
        layer = "private"
    if layer == "friday":
        return NewFact("friday", None, subject_id, op.text, op.core)
    if layer == "household":
        return NewFact("household", None, subject_id, op.text, op.core)
    return NewFact("person", speaker_id, subject_id, op.text, op.core)


def normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".").rstrip()
