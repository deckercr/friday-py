import json

import pytest

from app.memory.corrections import (
    CorrectionOutcome,
    CorrectionOutputInvalid,
    FixOp,
    ForgetOp,
    MoveOp,
    build_correction_request,
    describe,
    drop_exchanges_mentioning,
    parse_correction,
    plan_correction,
    wants_correction,
)
from app.memory.extraction import AddOp, SubjectRef
from app.memory.store import Fact, FactUpdate, Move, Person


def fact(i, text, layer="person"):
    return Fact(id=i, text=text, owner_layer=layer, core=False, similarity=None)


OFFERED = {
    4: fact(4, "Jaden starts piano in January."),
    7: fact(7, "The user likes tea.", "person"),
    8: fact(8, "The family eats at six.", "household"),
    9: fact(9, "Friday likes mornings.", "friday"),
}
PEOPLE = [Person(2, "Jenna", "sister")]


def reply(*ops):
    return json.dumps({"operations": list(ops)})


@pytest.mark.parametrize(
    "text",
    [
        "forget that",
        "Remember that I hate onions",
        "remember this please",
        "don't forget my keys",
        "dont forget it",
        "don’t forget the milk",
        "this is between us",
        "between you and me",
        "keep that private",
        "keep it to yourself",
        "keep this secret",
        "everyone can know",
        "anybody can know",
        "the family can know",
        "tell everyone",
        "tell the family",
        "that's wrong",
        "that’s not right",
        "thats not true",
        "that's incorrect",
        "it's not true anymore",
        "not right anymore",
        "update that",
        "correct that",
    ],
)
def test_wants_correction_matches_each_phrase(text):
    assert wants_correction(text)


@pytest.mark.parametrize(
    "text",
    [
        "My favorite snack is chocolate",
        "my favourite colour is blue now",
        "Actually my favorite drinks are coffee and tea",
        "My favorite movie isn't Star Wars anymore",
        "my car is now a Honda",
        "Hey, my favorite song is Hallelujah",
        "So my favorite food is pizza",
        "I lied earlier. My favorite color is green",
    ],
)
def test_wants_correction_matches_statements_about_the_user(text):
    assert wants_correction(text)


@pytest.mark.parametrize(
    "text",
    [
        "what do you remember about Jaden",
        "I'm thinking about lunch",
        "I forgot my keys",
        "what is my favorite color?",
        "is my favorite snack still chocolate?",
        "do you know my favorite movie",
        "what's my favorite color and what is yours",
        "tell me my favorite song, it is on the tip of my tongue",
    ],
)
def test_wants_correction_ignores_ordinary_speech(text):
    assert not wants_correction(text)


def test_parses_each_op():
    ops = parse_correction(
        reply(
            {"op": "forget", "ids": [4], "terms": ["new job", "job offer"]},
            {"op": "fix", "id": 4, "text": "Jaden starts piano in February."},
            {"op": "move", "id": 7, "to": "household"},
            {"op": "remember", "text": "The user likes jazz.", "subject": "user",
             "layer": "private", "core": False},
        ),
        OFFERED,
    )
    assert ops == [
        ForgetOp((4,), ("new job", "job offer")),
        FixOp(4, "Jaden starts piano in February."),
        MoveOp(7, "household"),
        AddOp("The user likes jazz.", SubjectRef("user"), "private", False),
    ]


def test_accepts_fences_and_prose():
    text = "Sure:\n```json\n" + reply({"op": "move", "id": 8, "to": "private"}) + "\n```"
    assert parse_correction(text, OFFERED) == [MoveOp(8, "private")]


def test_no_operations_is_valid():
    assert parse_correction(reply(), OFFERED) == []


def test_drops_ids_not_offered():
    ops = parse_correction(
        reply(
            {"op": "fix", "id": 99, "text": "x"},
            {"op": "move", "id": 99, "to": "household"},
            {"op": "forget", "ids": [99], "terms": []},
            {"op": "forget", "ids": [99, 4], "terms": []},
        ),
        OFFERED,
    )
    assert ops == [ForgetOp((4,), ())]


def test_drops_move_of_friday_fact():
    assert parse_correction(reply({"op": "move", "id": 9, "to": "household"}), OFFERED) == []


def test_drops_move_to_same_or_unknown_layer():
    ops = parse_correction(
        reply(
            {"op": "move", "id": 7, "to": "private"},
            {"op": "move", "id": 8, "to": "household"},
            {"op": "move", "id": 7, "to": "friday"},
        ),
        OFFERED,
    )
    assert ops == []


def test_drops_forget_without_ids_or_terms():
    assert parse_correction(reply({"op": "forget", "ids": [], "terms": []}), OFFERED) == []


def test_drops_short_and_long_terms():
    terms = ["ab", "x" * 61, "ok name"] + [f"term{i}" for i in range(20)]
    (op,) = parse_correction(reply({"op": "forget", "ids": [], "terms": terms}), OFFERED)
    assert len(op.terms) == 10
    assert op.terms[0] == "ok name"
    assert "ab" not in op.terms and "x" * 61 not in op.terms


@pytest.mark.parametrize("text", ["not json", '{"nothing": 1}', ""])
def test_invalid_json_raises(text):
    with pytest.raises(CorrectionOutputInvalid):
        parse_correction(text, OFFERED)


def test_remember_about_another_person_never_lands_in_friday_layer():
    op = AddOp("Jenna likes pie.", SubjectRef("person", "Jenna", "sister"), "friday", False)
    plan = plan_correction([op], 1, OFFERED, PEOPLE, {"jenna": 2})
    assert plan.adds[0].owner_layer == "person"
    assert plan.adds[0].subject_person_id == 2


def test_remember_named_subject_without_resolved_id_is_dropped():
    op = AddOp("Bo likes pie.", SubjectRef("person", "Bo", "friend"), "private", False)
    assert plan_correction([op], 1, OFFERED, PEOPLE, {}).adds == []


def test_fix_of_friday_fact_adding_user_is_dropped():
    plan = plan_correction(
        [FixOp(9, "Friday likes mornings with the user, Jenna."), FixOp(9, "Friday likes evenings.")],
        1, OFFERED, PEOPLE, {},
    )
    assert plan.fixes == [FactUpdate(9, "Friday likes evenings.")]


def test_moves_map_to_store_layers():
    plan = plan_correction([MoveOp(7, "household"), MoveOp(8, "private"), MoveOp(9, "household")],
                           1, OFFERED, PEOPLE, {})
    assert plan.moves == [Move(7, "household"), Move(8, "person")]


def test_forget_ops_are_merged():
    plan = plan_correction(
        [ForgetOp((4,), ("job",)), ForgetOp((7, 4), ("Job", "offer"))], 1, OFFERED, PEOPLE, {}
    )
    assert plan.forget == ForgetOp((4, 7), ("job", "offer"))
    assert plan_correction([], 1, OFFERED, PEOPLE, {}).forget is None


def test_build_request_strips_code_and_lists_facts():
    text = build_correction_request(
        "forget that",
        [{"role": "user", "content": "hi ```x=1``` " + "a" * 700}, {"role": "assistant", "content": "ok"}],
        [OFFERED[7], OFFERED[8]],
        PEOPLE,
    )
    assert "x=1" not in text
    assert "[7] (private) The user likes tea." in text
    assert "[8] (household) The family eats at six." in text
    assert "- Jenna (sister)" in text
    assert text.endswith("The user's request: forget that")
    assert "a" * 601 not in text


HEADER = "Memory change for the user's last request (confirm it briefly in your reply):"


def test_describe_each_kind():
    assert describe(CorrectionOutcome(False)) is None
    assert describe(CorrectionOutcome(True)) == (
        "No change was made to your memory for this request. "
        "Do not say that anything was saved, changed, moved or forgotten."
    )
    assert describe(CorrectionOutcome(True, forget_requested=True, forgot_facts=2, forgot_exchanges=3)) == (
        HEADER + "\n- Forgotten: 2 saved facts and 3 past exchanges. "
        "Do not repeat or describe what was forgotten."
    )
    assert describe(CorrectionOutcome(True, forget_requested=True)) == (
        HEADER + "\n- Nothing matching was found to forget; say so."
    )
    assert describe(CorrectionOutcome(True, fixed=["A."], remembered=["B."],
                                      moved=[("C.", "household"), ("D.", "private")])) == "\n".join(
        [HEADER, "- Corrected: A.", "- Now shared with the household: C.",
         "- Now private to the user: D.", "- Saved: B."]
    )


def test_describe_failure():
    assert describe(CorrectionOutcome(True, failed=True)) == (
        "Memory change for the user's last request: it could not be made right now "
        "(memory unavailable). Tell the user you couldn't change your memory this time."
    )


def test_outcome_properties():
    assert not CorrectionOutcome(True).changed and not CorrectionOutcome(True).forgot
    assert CorrectionOutcome(True, forget_requested=True).forgot
    assert CorrectionOutcome(True, remembered=["x"]).changed


def test_drop_exchanges_mentioning_removes_pairs():
    h = [
        {"role": "user", "content": "I got a job offer!"},
        {"role": "assistant", "content": "Congrats"},
        {"role": "user", "content": "unrelated"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "about the JOB, again"},
        {"role": "user", "content": "jobless is not the word"},
    ]
    drop_exchanges_mentioning(h, ("job", "ab"))
    assert [m["content"] for m in h] == ["unrelated", "ok", "jobless is not the word"]


def test_prompt_limits_core_to_identity_facts():
    from app.memory.corrections import CORRECTION_SYSTEM_PROMPT as p

    assert "core: true only for identity facts" in p
    assert '"core": false' in p


def test_parse_correction_caps_operations_and_warns(caplog):
    import logging

    ops = [{"op": "forget", "ids": [], "terms": [f"term{i:02d}"]} for i in range(11)]
    with caplog.at_level(logging.WARNING):
        kept = parse_correction(reply(*ops), OFFERED)
    assert len(kept) == 10
    assert any("10" in r.getMessage() and "11" in r.getMessage() for r in caplog.records)
    assert not any("term" in r.getMessage() for r in caplog.records)


def test_parse_correction_logs_dropped_op_without_text(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        parse_correction(reply({"op": "fix", "id": 99, "text": "secret words"}), OFFERED)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("fix" in m and "id was not offered" in m for m in msgs)
    assert not any("secret" in m for m in msgs)


def test_forget_wins_over_fix_and_move_of_same_fact():
    plan = plan_correction(
        [FixOp(4, "Jaden starts piano in May."), MoveOp(7, "household"), MoveOp(8, "private"),
         ForgetOp((4, 7), ())],
        1, OFFERED, PEOPLE, {},
    )
    assert plan.fixes == []
    assert plan.moves == [Move(8, "person")]


def test_drop_exchanges_mentioning_drops_pair_when_only_the_reply_matches():
    h = [
        {"role": "user", "content": "what should I do"},
        {"role": "assistant", "content": "Maybe call Jenna."},
        {"role": "user", "content": "unrelated"},
        {"role": "assistant", "content": "ok"},
    ]
    drop_exchanges_mentioning(h, ("Jenna",))
    assert [m["content"] for m in h] == ["unrelated", "ok"]


def test_is_deictic_forget():
    from app.memory.corrections import is_deictic_forget

    assert is_deictic_forget("Forget that.")
    assert is_deictic_forget("please forget this")
    assert is_deictic_forget("forget it")
    assert not is_deictic_forget("forget the new job")
    assert not is_deictic_forget("forget thatcher")


def test_is_deictic_forget_ignores_do_not_forget():
    from app.memory.corrections import is_deictic_forget

    assert not is_deictic_forget("don't forget that I like tea")
    assert not is_deictic_forget("Don’t forget that")
    assert not is_deictic_forget("do not forget that")
    assert not is_deictic_forget("never forget that")
    assert is_deictic_forget("ok, forget that")


@pytest.mark.parametrize(
    "text",
    [
        "Actually, I'm sorry, can you change that? My favorite color is blue.",
        "Actually, can we keep my favorite color between me and you?",
        "update my address",
        "change it please",
        "keep that private",
        "between you and me",
    ],
)
def test_wants_correction_matches_live_phrasings(text):
    assert wants_correction(text)


def test_prompt_covers_forgetting_what_was_only_talked_about():
    from app.memory.corrections import CORRECTION_SYSTEM_PROMPT as p

    assert (
        '- Forgetting something that was only talked about, with no remembered fact, '
        'is still a forget: give "ids": [] and the terms.'
    ) in p


def test_prompt_treats_a_plain_statement_about_the_user_as_memory():
    from app.memory.corrections import CORRECTION_SYSTEM_PROMPT as p

    assert "my favorite snack is chocolate" in p
    assert "replaces a remembered fact" in p


def test_two_letter_names_are_kept_as_terms_but_no_other_short_words():
    terms = ["Jo", "Al", "It", "He", "OK", "Ok", "ab", "jo", "J.", "4U"]
    (op,) = parse_correction(reply({"op": "forget", "ids": [], "terms": terms}), OFFERED)
    assert op.terms == ("Jo", "Al")


def test_drop_exchanges_mentioning_matches_a_two_letter_name_exactly():
    h = [
        {"role": "user", "content": "Jo came to dinner"},
        {"role": "assistant", "content": "lovely"},
        {"role": "user", "content": "jo jo is a toy, and Joseph"},
        {"role": "assistant", "content": "ok"},
    ]
    drop_exchanges_mentioning(h, ("Jo",))
    assert [m["content"] for m in h] == ["jo jo is a toy, and Joseph", "ok"]


def test_describe_says_what_was_not_changed():
    text = describe(CorrectionOutcome(True, fixed=["A."], skipped=["B."]))
    assert "- Corrected: A." in text and "- Not changed" in text and text.endswith("B.")
    only = describe(CorrectionOutcome(True, skipped=["B."]))
    assert only.startswith("No change was made") and only.endswith("B.")
    assert not CorrectionOutcome(True, skipped=["B."]).changed


def test_words_nearly_every_exchange_holds_are_no_terms():
    terms = ["the", "Friday", "you", "The user", "and that", "what I said", "The Hague", "new job", "Theo"]
    (op,) = parse_correction(reply({"op": "forget", "ids": [], "terms": terms}), OFFERED)
    assert op.terms == ("The Hague", "new job", "Theo")
    h = [{"role": "user", "content": "Friday, what's the time"}, {"role": "assistant", "content": "Noon."}]
    drop_exchanges_mentioning(h, ("the", "Friday"))
    assert len(h) == 2


def test_forgetting_drops_only_the_askers_own_exchanges():
    class Said(dict):
        pass

    h = []
    for speaker in (1, 3):
        for role in ("user", "assistant"):
            m = Said(role=role, content=f"about Apollo, {speaker}")
            m.speaker_id = speaker
            h.append(m)
    drop_exchanges_mentioning(h, ("Apollo",), theirs=lambda m: m.speaker_id == 3)
    assert [m.speaker_id for m in h] == [1, 1]


@pytest.mark.parametrize("words, bare", [
    ("Remember that.", True), ("Friday, please remember this!", True), ("Can you remember that for me?", True),
    ("Okay, remember that, please.", True), ("Don't forget that.", True),
    ("Remember that I like tea.", False), ("Remember this: the code is four.", False), ("Forget that.", False),
    ("Don't remember that.", False), ("Do you remember that?", False)])
def test_remember_that_with_nothing_of_its_own(words, bare):
    from app.memory.corrections import is_bare_remember
    assert is_bare_remember(words) is bare
