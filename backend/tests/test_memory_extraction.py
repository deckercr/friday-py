import json
from datetime import date, datetime, timezone

import pytest

from app.memory import extraction as ex
from app.memory.extraction import (
    AddOp,
    ExtractionOutputInvalid,
    SubjectRef,
    UpdateOp,
    build_request,
    normalize,
    parse_operations,
    resolve_add,
)
from app.memory.store import ArchivedMessage, Fact, NewFact, Person

AT = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def msg(i, role, content):
    return ArchivedMessage(id=i, role=role, content=content, created_at=AT)


def fact(i, text, layer="person", core=False):
    return Fact(id=i, text=text, owner_layer=layer, core=core, similarity=None)


PEOPLE = [
    Person(id=1, name=None, relationship=""),
    Person(id=2, name="Jenna", relationship="sister"),
    Person(id=3, name=None, relationship="friend"),
]


def ops_json(*ops):
    return json.dumps({"operations": list(ops)})


GOOD = {"op": "add", "text": "The user likes tea.", "subject": "user", "layer": "private", "core": False}


def test_request_lists_people_facts_and_conversation():
    text = build_request(
        date(2026, 12, 16),
        [msg(1, "user", "hello"), msg(2, "assistant", "hi there")],
        core=[fact(3, "Friday is the user's assistant.", "friday", core=True)],
        related=[fact(12, "The user prefers short answers.")],
        people=PEOPLE,
    )
    assert "Conversation date: Wednesday, 16 December 2026" in text
    assert "- the user (primary user)\n- Jenna (sister)\n" in text
    assert text.count("(primary user)") == 1
    assert "friend" not in text
    assert "[12] (private) The user prefers short answers." in text
    assert "[3] (friday, core) Friday is the user's assistant." in text
    assert "User: hello\nFriday: hi there" in text
    empty = build_request(date(2026, 12, 16), [msg(1, "user", "x")], [], [], PEOPLE)
    assert "Remembered facts:\n(none)" in empty


def test_request_replaces_code_and_clips_long_messages():
    text = build_request(
        date(2026, 12, 16),
        [msg(1, "assistant", "Try:\n```py\nprint(1)\n```\ndone"), msg(2, "user", "a" * 5000)],
        [], [], PEOPLE,
    )
    assert "(code shown on screen)" in text
    assert "print(1)" not in text
    long_line = next(l for l in text.splitlines() if l.startswith("User: a"))
    assert len(long_line) == len("User: ") + ex.MESSAGE_MAX_CHARS
    assert long_line.endswith("…")


def test_parse_reads_adds_and_updates():
    out = parse_operations(
        ops_json(
            {"op": "add", "text": "Jenna is the user's sister.",
             "subject": {"name": "Jenna", "relationship": "sister"}, "layer": "household", "core": True},
            {"op": "update", "id": 12, "text": "The user likes coffee."},
        ),
        {12},
    )
    assert out == [
        AddOp("Jenna is the user's sister.", SubjectRef("person", "Jenna", "sister"), "household", True),
        UpdateOp(12, "The user likes coffee."),
    ]


def test_parse_tolerates_fences_and_prose():
    body = ops_json(GOOD)
    assert len(parse_operations(f"```json\n{body}\n```", set())) == 1
    assert len(parse_operations(f"Sure! {body} Hope that helps", set())) == 1


def test_truncated_json_is_invalid():
    for bad in ('{"operations": [{"op": "add", "text": "The us', "[]", '{"ops": []}'):
        with pytest.raises(ExtractionOutputInvalid):
            parse_operations(bad, set())


def test_invalid_operations_are_dropped_and_the_rest_kept():
    out = parse_operations(
        ops_json(
            {"op": "delete", "text": "x"},
            {**GOOD, "text": "  "},
            {**GOOD, "text": "x" * 301},
            {**GOOD, "subject": {"name": ""}},
            {**GOOD, "subject": "someone"},
            GOOD,
        ),
        set(),
    )
    assert out == [AddOp("The user likes tea.", SubjectRef("user"), "private", False)]


def test_update_of_unoffered_id_is_dropped():
    out = parse_operations(
        ops_json({"op": "update", "id": 99, "text": "x"}, {"op": "update", "id": "12", "text": "x"}),
        {12},
    )
    assert out == []


def test_missing_or_unknown_layer_defaults_to_private():
    no_layer = {k: v for k, v in GOOD.items() if k not in ("layer", "core")}
    out = parse_operations(ops_json(no_layer, {**GOOD, "layer": "public"}), set())
    assert [o.layer for o in out] == ["private", "private"]
    assert out[0].core is False


def test_at_most_max_operations_are_kept():
    out = parse_operations(ops_json(*[GOOD] * (ex.MAX_OPERATIONS + 5)), set())
    assert len(out) == ex.MAX_OPERATIONS


def test_resolve_private_household_and_friday_layers():
    user = SubjectRef("user")
    assert resolve_add(AddOp("The user likes tea.", user, "private", False), 1, None, []) == NewFact(
        "person", 1, 1, "The user likes tea.", False
    )
    h = resolve_add(AddOp("Dinner is at six.", user, "household", True), 1, None, [])
    assert (h.owner_layer, h.owner_person_id, h.core) == ("household", None, True)
    f = resolve_add(
        AddOp("Friday's voice was retuned on 16 December 2026.", SubjectRef("friday"), "friday", False),
        1, None, [],
    )
    assert (f.owner_layer, f.owner_person_id, f.subject_person_id) == ("friday", None, None)


def test_friday_layer_fact_naming_a_person_becomes_private():
    fr = SubjectRef("friday")
    a = resolve_add(AddOp("Friday helped the user with his taxes.", fr, "friday", False), 1, None, [])
    assert (a.owner_layer, a.owner_person_id) == ("person", 1)
    b = resolve_add(AddOp("Friday promised Jenna a story.", fr, "friday", False), 1, None, ["Jenna"])
    assert (b.owner_layer, b.owner_person_id) == ("person", 1)
    c = resolve_add(AddOp("Jenna likes owls.", SubjectRef("person", "Jenna"), "friday", False), 1, 2, [])
    assert (c.owner_layer, c.owner_person_id, c.subject_person_id) == ("person", 1, 2)


def test_normalize_ignores_case_spacing_and_final_period():
    assert normalize("  The  User likes\nTea. ") == normalize("the user likes tea")
