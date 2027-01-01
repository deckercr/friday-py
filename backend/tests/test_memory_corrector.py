import json
import logging
from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.llm import LlmUnavailable
from app.memory.corrector import Corrector
from app.memory.store import FactUpdate, Store
from app.memory.visibility import visible_layers

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
VECTOR = [0.1] * 1024


class FakeEmbedder:
    def embed_query(self, text, timeout_s=10.0):
        return VECTOR


class FakeLlm:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def complete(self, system, messages, max_tokens, should_stop=None):
        self.calls.append((system, messages, max_tokens))
        self.should_stop = should_stop
        if self.error:
            raise self.error
        return self.reply


def ops(*items):
    return json.dumps({"operations": list(items)})


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def add_fact(pool, text, layer="person", owner=1, core=False):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, core, embedding) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (layer, owner if layer == "person" else None, text, core, VECTOR),
        ).fetchone()[0]


class _OwnerCorrector(Corrector):
    """Older tests act as the admin: sees and writes every layer."""

    def correct(self, speaker_id, conversation_id, request, recent, **kw):
        kw.setdefault("vis", visible_layers(speaker_id))
        kw.setdefault("writable", frozenset({"person", "household", "friday"}))
        return super().correct(speaker_id, conversation_id, request, recent, **kw)


def corrector(store, llm, embedder=None):
    return _OwnerCorrector(store, embedder or FakeEmbedder(), llm, clock=lambda: NOW)


def fact_row(pool, fid):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT owner_layer, text, replaced_by FROM memories WHERE id = %s", (fid,)
        ).fetchone()


def test_forget_request_end_to_end(store, pool):
    fid = add_fact(pool, "The user is thinking about a new job.")
    cid = store.start_conversation(1, "tray", NOW)
    u, a = store.add_turn(cid, 1, "I might take a new job", "Good luck.", NOW)
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": ["new job"]}))
    outcome = corrector(store, llm).correct(1, cid, "forget the new job", [])
    assert outcome.attempted and not outcome.failed
    assert outcome.forget_requested and outcome.forgot
    assert outcome.forgot_facts == 1 and outcome.forgot_exchanges == 1
    assert outcome.terms == ("new job",)
    assert fact_row(pool, fid) is None
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT content, forgotten_at FROM messages ORDER BY id"
        ).fetchall()
    assert [r[0] for r in rows] == [None, None] and all(r[1] is not None for r in rows)


def test_remember_creates_private_fact(store, pool):
    llm = FakeLlm(ops({"op": "remember", "text": "The user likes tea.", "subject": "user",
                       "layer": "private", "core": False}))
    outcome = corrector(store, llm).correct(1, None, "remember that I like tea", [])
    assert outcome.remembered == ["The user likes tea."]
    assert outcome.changed and not outcome.forgot
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT owner_layer, owner_person_id FROM memories WHERE text = 'The user likes tea.'"
        ).fetchone()
    assert row == ("person", 1)


def test_move_to_household(store, pool):
    fid = add_fact(pool, "The family eats at six.")
    llm = FakeLlm(ops({"op": "move", "id": fid, "to": "household"}))
    outcome = corrector(store, llm).correct(1, None, "everyone can know that", [])
    assert outcome.moved == [("The family eats at six.", "household")]
    assert fact_row(pool, fid)[0] == "household"


def test_failed_model_gives_failed_outcome(store, caplog):
    llm = FakeLlm(error=LlmUnavailable("down"))
    with caplog.at_level(logging.INFO):
        outcome = corrector(store, llm).correct(1, None, "forget my secret", [])
    assert outcome.attempted and outcome.failed
    assert "secret" not in caplog.text
    assert "LlmUnavailable" in caplog.text


def test_bad_model_output_gives_failed_outcome(store):
    outcome = corrector(store, FakeLlm("not json")).correct(1, None, "forget that", [])
    assert outcome.failed


def test_no_operations_is_not_a_failure(store):
    outcome = corrector(store, FakeLlm(ops())).correct(1, None, "I forgot my keys", [])
    assert outcome.attempted and not outcome.failed and not outcome.changed


def test_offered_facts_are_only_visible_ones(store, pool):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Jenna', 'sister') RETURNING id"
        ).fetchone()[0]
    add_fact(pool, "Jenna's private secret.", owner=other)
    add_fact(pool, "The user likes tea.")
    add_fact(pool, "Friday's core.", layer="friday", core=True)
    llm = FakeLlm(ops())
    corrector(store, llm).correct(1, None, "forget that", [])
    request = llm.calls[0][1][0]["content"]
    assert "The user likes tea." in request
    assert "Friday's core." in request
    assert "Jenna's private secret." not in request


def test_forget_failure_is_a_failed_outcome(store, pool, monkeypatch):
    fid = add_fact(pool, "The user likes tea.")

    def boom(*a, **k):
        raise RuntimeError("facts kept changing")

    monkeypatch.setattr(store, "forget", boom)
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": []}))
    assert corrector(store, llm).correct(1, None, "forget that", []).failed


def test_named_person_subject_is_created(store, pool):
    llm = FakeLlm(ops({"op": "remember", "text": "Jenna, the user's sister, lives in Ohio.",
                       "subject": {"name": "Jenna", "relationship": "sister"},
                       "layer": "private", "core": False}))
    outcome = corrector(store, llm).correct(1, None, "remember that Jenna lives in Ohio", [])
    assert len(outcome.remembered) == 1
    assert any(p.name == "Jenna" for p in store.list_people())


def test_stop_signal_reaches_the_model_and_nothing_is_applied(store, pool):
    fid = add_fact(pool, "The user likes tea.")
    stop = {"on": False}
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": []}))
    original = llm.complete

    def complete(*a, **k):
        reply = original(*a, **k)
        stop["on"] = True  # the timeout fires while the model answers
        return reply

    llm.complete = complete
    outcome = corrector(store, llm).correct(1, None, "forget that", [], should_stop=lambda: stop["on"])
    assert outcome.failed
    assert llm.should_stop() is True
    assert fact_row(pool, fid) is not None


def test_log_counts_exact_blanked_messages(store, pool, caplog):
    fid = add_fact(pool, "The user likes tea.")
    cid = store.start_conversation(1, "tray", NOW)
    store.add_turn(cid, 1, "I like tea", "Nice.", NOW)
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": ["tea"]}))
    with caplog.at_level(logging.INFO):
        corrector(store, llm).correct(1, cid, "forget tea", [])
    assert "forgot 1 facts, 2 messages" in caplog.text


def test_forget_that_also_forgets_the_last_exchange(store, pool):
    cid = store.start_conversation(1, "tray", NOW)
    u1, a1 = store.add_turn(cid, 1, "hello", "Hi.", NOW)
    u2, a2 = store.add_turn(cid, 1, "my sister has a secret", "Oh.", NOW.replace(minute=1))
    llm = FakeLlm(ops({"op": "forget", "ids": [], "terms": ["sisterxyz"]}))
    outcome = corrector(store, llm).correct(1, cid, "Forget that.", [])
    assert outcome.forgot_last_exchange
    assert outcome.forgot_messages == 2 and outcome.forgot_exchanges == 1
    with pool.connection() as conn:
        rows = dict(conn.execute("SELECT id, content FROM messages").fetchall())
    assert rows[u2] is None and rows[a2] is None and rows[u1] == "hello"


def test_a_specific_forget_does_not_touch_the_last_exchange(store, pool):
    cid = store.start_conversation(1, "tray", NOW)
    u1, _ = store.add_turn(cid, 1, "hello", "Hi.", NOW)
    llm = FakeLlm(ops({"op": "forget", "ids": [], "terms": ["sisterxyz"]}))
    outcome = corrector(store, llm).correct(1, cid, "forget sisterxyz", [])
    assert not outcome.forgot_last_exchange
    with pool.connection() as conn:
        assert conn.execute("SELECT content FROM messages WHERE id = %s", (u1,)).fetchone()[0] == "hello"


def test_stopped_correction_creates_no_person(store, pool):
    calls = {"n": 0}

    def should_stop():
        # False on the check right after the model call, True from then on:
        # the timeout fires while the correction is being resolved.
        calls["n"] += 1
        return calls["n"] > 1

    llm = FakeLlm(ops({"op": "remember", "text": "Jenna lives in Ohio",
                       "subject": {"name": "Jenna", "relationship": "sister"},
                       "layer": "private", "core": False}))
    outcome = corrector(store, llm).correct(
        1, None, "remember that Jenna lives in Ohio", [], should_stop=should_stop
    )
    assert outcome.failed
    assert not any(p.name == "Jenna" for p in store.list_people())


def test_candidates_include_the_current_conversations_unembedded_facts(store, pool):
    cid = store.start_conversation(1, "tray", NOW)
    with pool.connection() as conn:
        fid = conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, source_conversation_id) "
            "VALUES ('person', 1, 'The user just said something', %s) RETURNING id", (cid,)
        ).fetchone()[0]
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": []}))
    outcome = corrector(store, llm).correct(1, cid, "forget that fact", [])
    assert outcome.forgot_facts == 1
    assert f"[{fid}]" in llm.calls[0][1][0]["content"]


def test_forget_that_with_a_stub_as_latest_turn_takes_no_last_exchange(store, pool):
    cid = store.start_conversation(1, "tray", NOW)
    store.add_turn(cid, 1, "hello", "Hi.", NOW)
    store.add_turn(cid, 1, "stub", "stub", NOW.replace(minute=1), forgotten=True)
    llm = FakeLlm(ops({"op": "forget", "ids": [], "terms": ["sisterxyz"]}))
    outcome = corrector(store, llm).correct(1, cid, "forget that", [])
    assert not outcome.forgot_last_exchange


def _remember(layer, text="Jenna likes tea", subject="user"):
    return {"op": "remember", "text": text, "subject": subject, "layer": layer, "core": False}


def _layers(pool, text):
    with pool.connection() as conn:
        return [r[0] for r in conn.execute(
            "SELECT owner_layer FROM memories WHERE text = %s AND replaced_by IS NULL", (text,))]


def test_guest_cannot_move_a_fact_to_household(store, pool, caplog):
    caplog.set_level(logging.INFO, logger="app.memory.corrector")
    with pool.connection() as conn:
        guest = conn.execute(
            "INSERT INTO people (relationship) VALUES ('guest') RETURNING id").fetchone()[0]
    fid = add_fact(pool, "Guest likes tea.", owner=guest)
    llm = FakeLlm(ops({"op": "move", "id": fid, "to": "household"},
                      _remember("private", "Guest has a dog.")))
    vis = visible_layers(guest, "guest", False)
    outcome = corrector(store, llm).correct(
        guest, None, "everyone can know that and remember I have a dog", [],
        vis=vis, writable=frozenset({"person"}))
    assert fact_row(pool, fid)[0] == "person"
    assert outcome.moved == []
    assert outcome.remembered == ["Guest has a dog."]
    assert any("correction dropped: layer not allowed" in r.getMessage() for r in caplog.records)


def test_family_member_cannot_write_friday_layer(store, pool):
    llm = FakeLlm(ops(_remember("friday", "Friday likes jazz.", "friday"),
                      _remember("household", "The house is blue.")))
    outcome = corrector(store, llm).correct(
        1, None, "remember these", [], vis=visible_layers(1),
        writable=frozenset({"person", "household"}))
    assert outcome.remembered == ["The house is blue."]
    assert _layers(pool, "Friday likes jazz.") == []
    assert _layers(pool, "The house is blue.") == ["household"]


def test_fix_of_a_layer_not_writable_is_dropped(store, pool):
    fid = add_fact(pool, "The house is blue.", layer="household")
    llm = FakeLlm(ops({"op": "fix", "id": fid, "text": "The house is red."}))
    outcome = corrector(store, llm).correct(
        1, None, "change that", [], vis=visible_layers(1), writable=frozenset({"person"}))
    assert outcome.fixed == []
    assert fact_row(pool, fid)[1] == "The house is blue."


def test_family_member_cannot_forget_a_friday_layer_fact(store, pool):
    fid = add_fact(pool, "Friday likes jazz.", layer="friday", core=True)
    mine = add_fact(pool, "I like tea.", owner=1)
    llm = FakeLlm(ops({"op": "forget", "ids": [fid, mine], "terms": []}))
    outcome = corrector(store, llm).correct(
        1, None, "forget those", [], vis=visible_layers(1),
        writable=frozenset({"person", "household"}))
    assert outcome.forgot_facts == 1
    assert fact_row(pool, fid)[0] == "friday"
    assert fact_row(pool, mine) is None


def test_only_the_fixes_and_moves_that_were_made_are_reported(store, pool):
    cat, tea = add_fact(pool, "The cat is called Momo."), add_fact(pool, "The user likes tea.")
    dinner, bed = add_fact(pool, "Dinner is at six."), add_fact(pool, "Bedtime is at nine.")

    class Racing(FakeLlm):
        """Another session changes the first fact of each kind while the model thinks."""

        def complete(self, *args, **kw):
            store.apply_correction(1, None, [], [FactUpdate(cat, "The cat is called Mimi."),
                                                 FactUpdate(dinner, "Dinner is at seven.")], [])
            return super().complete(*args, **kw)

    llm = Racing(ops({"op": "fix", "id": cat, "text": "The cat is called Momo Junior."},
                     {"op": "fix", "id": tea, "text": "The user likes green tea."},
                     {"op": "move", "id": dinner, "to": "household"},
                     {"op": "move", "id": bed, "to": "household"}))
    outcome = corrector(store, llm).correct(1, None, "that's wrong, fix them", [])
    assert outcome.fixed == ["The user likes green tea."]
    assert outcome.moved == [("Bedtime is at nine.", "household")]
    assert outcome.skipped == ["The cat is called Momo Junior.", "Dinner is at six."]


def test_a_forget_names_the_turns_it_blanked(store, pool):
    fid = add_fact(pool, "The user's new job is at Acme.")
    cid = store.start_conversation(1, "tray", NOW)
    later = NOW + timedelta(seconds=30)
    alike, _ = store.add_turn(cid, 1, "I start working on Monday", "Good luck!", NOW)
    store.add_turn(cid, 1, "what's for dinner", "Soup.", later)
    store.set_embeddings([(alike, VECTOR)], "m")
    llm = FakeLlm(ops({"op": "forget", "ids": [fid], "terms": []}))
    outcome = corrector(store, llm).correct(1, cid, "forget my new job", [])
    assert outcome.forgot_facts == 1 and outcome.blanked_turns == [NOW]


@pytest.mark.parametrize("request_,blanked", [("forget that", True), ("forget about Friday", False)])
def test_forget_that_works_when_its_only_word_is_too_common(store, pool, request_, blanked):
    cid = store.start_conversation(1, "tray", NOW)
    store.add_turn(cid, 1, "a secret", "noted", NOW)
    llm = FakeLlm(ops({"op": "forget", "ids": [], "terms": ["Friday"]}))
    outcome = corrector(store, llm).correct(1, cid, request_, [])
    assert outcome.forgot_last_exchange is blanked and outcome.forget_requested is blanked
    with pool.connection() as conn:
        left = conn.execute("SELECT count(*) FROM messages WHERE content IN ('a secret', 'noted')").fetchone()[0]
    assert left == (0 if blanked else 2)
