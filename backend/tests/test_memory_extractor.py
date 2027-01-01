import json
from datetime import datetime, timedelta, timezone

import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.activity import TurnActivity
from app.llm import LlmInterrupted, LlmUnavailable
from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.embedder import EmbeddingUnavailable
from app.memory.extraction import EXTRACTION_SYSTEM_PROMPT
from app.memory.extractor import MAX_EXTRACT_ATTEMPTS, ExtractionWorker
from app.memory.store import Store

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
VECTOR = [0.1] * 1024


class FakeEmbedder:
    model = "fake-embed"

    def embed_query(self, text, timeout_s=10.0):
        return VECTOR


class DownEmbedder:
    def embed_query(self, text, timeout_s=10.0):
        raise EmbeddingUnavailable("down")


class FakeLlm:
    def __init__(self, *replies, interrupt_with=None, error=None):
        self.replies = list(replies)
        self.calls = []
        self.interrupt_with = interrupt_with
        self.error = error

    def complete(self, system, messages, max_tokens, should_stop=None):
        self.calls.append((system, messages, max_tokens))
        if self.error:
            raise self.error
        if self.interrupt_with is not None:
            with self.interrupt_with.turn():
                if should_stop():
                    raise LlmInterrupted()
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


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


@pytest.fixture(autouse=True)
def seeds_already_embedded(pool):
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET embedding = %s", (VECTOR,))


def make_worker(store, llm, embedder=None, activity=None, clock=None, **kwargs):
    kwargs.setdefault("quiet_s", 0)
    return ExtractionWorker(
        store, embedder or FakeEmbedder(), llm, activity or TurnActivity(lambda: 0.0),
        clock=clock or (lambda: NOW), **kwargs,
    )


def ended_conversation(store, exchanges):
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    ids = []
    for user, assistant in exchanges:
        ids.append(store.add_message(cid, PRIMARY_PERSON_ID, "user", user, NOW))
        ids.append(store.add_message(cid, PRIMARY_PERSON_ID, "assistant", assistant, NOW))
    store.end_conversation(cid)
    return cid, ids


def row(pool, sql, *params):
    with pool.connection() as conn:
        return conn.execute(sql, params).fetchone()


def add_fact(pool, text, layer="person", owner=PRIMARY_PERSON_ID, core=False):
    owner = owner if layer == "person" else None
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, core, embedding) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (layer, owner, text, core, VECTOR),
        ).fetchone()[0]


def test_family_fact_is_filed_with_a_new_person(pool, store):
    cid, _ = ended_conversation(store, [("my sister Jenna starts piano in January", "Nice!")])
    llm = FakeLlm(ops({
        "op": "add", "text": "Jenna, the user's sister, starts piano in January.",
        "subject": {"name": "Jenna", "relationship": "sister"}, "layer": "household",
    }))
    assert make_worker(store, llm).run_once() is True
    jenna = row(pool, "SELECT id, relationship FROM people WHERE name = 'Jenna'")
    assert jenna[1] == "sister"
    mem = row(pool, "SELECT owner_layer, subject_person_id, source_conversation_id FROM memories "
                    "WHERE text LIKE 'Jenna%%'")
    assert mem == ("household", jenna[0], cid)
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None
    assert llm.calls[0][0] == EXTRACTION_SYSTEM_PROMPT


def test_long_conversation_is_extracted_in_windows(pool, store):
    cid, ids = ended_conversation(store, [(f"u{i}", f"a{i}") for i in range(8)])
    llm = FakeLlm(ops())
    worker = make_worker(store, llm)
    worker.run_once()
    through, at = row(pool, "SELECT extracted_through, extracted_at FROM conversations WHERE id = %s", cid)
    assert through == ids[11] and at is None
    assert llm.calls[0][1][0]["content"].count("\nUser: ") + llm.calls[0][1][0]["content"].count("\nFriday: ") == 12
    worker.run_once()
    through, at = row(pool, "SELECT extracted_through, extracted_at FROM conversations WHERE id = %s", cid)
    assert through == ids[15] and at is not None
    assert llm.calls[1][1][0]["content"].count("\nUser: ") + llm.calls[1][1][0]["content"].count("\nFriday: ") == 4


def test_update_replaces_a_remembered_fact(pool, store):
    old = add_fact(pool, "The user drives a 2015 Civic.")
    ended_conversation(store, [("I got a 2024 Civic", "Congrats")])
    llm = FakeLlm(ops({"op": "update", "id": old, "text": "The user drives a 2024 Civic."}))
    make_worker(store, llm).run_once()
    replaced_by = row(pool, "SELECT replaced_by FROM memories WHERE id = %s", old)[0]
    assert replaced_by is not None
    assert row(pool, "SELECT text FROM memories WHERE id = %s", replaced_by)[0] == "The user drives a 2024 Civic."


def test_duplicate_add_is_skipped(pool, store):
    add_fact(pool, "The user drives a 2015 Civic.")
    ended_conversation(store, [("I drive a 2015 Civic", "ok")])
    before = row(pool, "SELECT count(*) FROM memories")[0]
    llm = FakeLlm(ops({"op": "add", "text": "the user drives a 2015 civic", "subject": "user",
                       "layer": "private"}))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT count(*) FROM memories")[0] == before


def test_request_holds_only_facts_the_speaker_may_see(pool, store):
    with pool.connection() as conn:
        other = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Sam', 'brother') RETURNING id"
        ).fetchone()[0]
    add_fact(pool, "Sam keeps a zebra42 secret.", owner=other)
    ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    make_worker(store, llm).run_once()
    request = llm.calls[0][1][0]["content"]
    assert "zebra42" not in request
    friday_core = row(pool, "SELECT text FROM memories WHERE owner_layer = 'friday' AND core ORDER BY id")[0]
    assert friday_core in request


def test_live_turn_interrupts_extraction_without_applying_or_counting(pool, store):
    cid, _ = ended_conversation(store, [("my name is Carlton", "hi")])
    activity = TurnActivity(lambda: 0.0)
    before = row(pool, "SELECT count(*) FROM memories")[0]
    llm = FakeLlm(ops({"op": "add", "text": "x", "subject": "user"}), interrupt_with=activity)
    assert make_worker(store, llm, activity=activity).run_once() is True
    assert row(pool, "SELECT count(*) FROM memories")[0] == before
    through, attempts, at = row(
        pool, "SELECT extracted_through, extract_attempts, extracted_at FROM conversations WHERE id = %s", cid
    )
    assert through is None and attempts == 0 and at is None
    assert store.next_conversation_to_extract(NOW).conversation_id == cid


def test_waits_for_a_quiet_moment(store):
    ended_conversation(store, [("hello", "hi")])
    now = [0.0]
    activity = TurnActivity(lambda: now[0])
    with activity.turn():
        pass
    llm = FakeLlm(ops())
    worker = make_worker(store, llm, activity=activity, quiet_s=5)
    now[0] = 2.0
    assert worker.run_once() is False
    assert llm.calls == []
    now[0] = 6.0
    assert worker.run_once() is True
    assert len(llm.calls) == 1


def test_strata_outage_defers_without_counting_an_attempt(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(error=LlmUnavailable("down"))
    assert make_worker(store, llm).run_once() is True
    retry, attempts, through = row(
        pool, "SELECT extract_retry_at, extract_attempts, extracted_through FROM conversations WHERE id = %s", cid
    )
    assert abs((retry - NOW).total_seconds() - 60) < 1
    assert attempts == 0 and through is None


def test_embedder_outage_defers_without_counting_an_attempt(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    assert make_worker(store, llm, embedder=DownEmbedder()).run_once() is True
    retry, attempts = row(
        pool, "SELECT extract_retry_at, extract_attempts FROM conversations WHERE id = %s", cid
    )
    assert abs((retry - NOW).total_seconds() - 60) < 1
    assert attempts == 0
    assert llm.calls == []


def test_invalid_output_counts_attempts_and_gives_up_after_five(pool, store):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    clock = Clock(NOW)
    llm = FakeLlm("not json at all")
    worker = make_worker(store, llm, clock=clock)
    for i in range(MAX_EXTRACT_ATTEMPTS):
        assert worker.run_once() is True
        clock.value += timedelta(hours=2)
    assert len(llm.calls) == MAX_EXTRACT_ATTEMPTS
    failed, attempts, through = row(
        pool, "SELECT extract_failed_at, extract_attempts, extracted_through FROM conversations WHERE id = %s", cid
    )
    assert failed is not None and through is None
    assert worker.run_once() is False
    assert row(pool, "SELECT count(*) FROM messages WHERE conversation_id = %s AND forgotten_at IS NULL", cid)[0] == 2


def test_empty_conversation_is_marked_extracted_without_a_model_call(pool, store):
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    store.end_conversation(cid)
    llm = FakeLlm(ops())
    assert make_worker(store, llm).run_once() is True
    assert llm.calls == []
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None


def test_conversation_date_is_the_local_date(pool, store, monkeypatch):
    import time

    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        evening_utc = datetime(2026, 12, 17, 3, 0, tzinfo=timezone.utc)  # 19:00 on the 16th, Pacific
        cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", evening_utc)
        store.add_message(cid, PRIMARY_PERSON_ID, "user", "hello", evening_utc)
        store.end_conversation(cid)
        llm = FakeLlm(ops())
        make_worker(store, llm).run_once()
        assert "Wednesday, 16 December 2026" in llm.calls[0][1][0]["content"]
    finally:
        monkeypatch.undo()
        time.tzset()


def test_rejected_window_goes_on_without_related_facts(pool, store, caplog):
    from app.memory.embedder import EmbeddingRejected

    class Rejecting:
        def embed_query(self, text, timeout_s=10.0):
            raise EmbeddingRejected("HTTP 400")

    cid, _ = ended_conversation(store, [("hello", "hi")])
    llm = FakeLlm(ops())
    with caplog.at_level("WARNING"):
        assert make_worker(store, llm, embedder=Rejecting()).run_once() is True
    attempts, at = row(pool, "SELECT extract_attempts, extracted_at FROM conversations WHERE id = %s", cid)
    assert attempts == 0 and at is not None and len(llm.calls) == 1
    assert "without related facts" in caplog.text


def test_blank_window_skips_the_related_search_but_still_extracts(pool, store):
    class Counting:
        calls = 0

        def embed_query(self, text, timeout_s=10.0):
            Counting.calls += 1
            return VECTOR

    cid, _ = ended_conversation(store, [("  ", "")])
    llm = FakeLlm(ops())
    assert make_worker(store, llm, embedder=Counting()).run_once() is True
    assert Counting.calls == 0 and len(llm.calls) == 1
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None


def test_request_allows_1500_tokens_and_clips_the_query(store):
    seen = []

    class Recording:
        def embed_query(self, text, timeout_s=10.0):
            seen.append(text)
            return VECTOR

    ended_conversation(store, [("x" * 1000, "ok")])
    llm = FakeLlm(ops())
    make_worker(store, llm, embedder=Recording()).run_once()
    assert llm.calls[0][2] == 1500
    assert len(seen[0]) == 500


def test_friday_fact_naming_a_person_added_later_in_the_reply_is_private(pool, store):
    ended_conversation(store, [("tell Lucia a story tomorrow; Lucia is my niece", "Will do")])
    llm = FakeLlm(ops(
        {"op": "add", "text": "Friday promised Lucia a story.", "subject": "friday", "layer": "friday"},
        {"op": "add", "text": "Lucia is the user's niece.",
         "subject": {"name": "Lucia", "relationship": "niece"}, "layer": "household"},
    ))
    make_worker(store, llm).run_once()
    layer, owner = row(pool, "SELECT owner_layer, owner_person_id FROM memories "
                             "WHERE text = 'Friday promised Lucia a story.'")
    assert (layer, owner) == ("person", PRIMARY_PERSON_ID)


def test_reserved_names_never_become_people(pool, store):
    ended_conversation(store, [("I like tea", "ok")])
    before = row(pool, "SELECT count(*) FROM people")[0]
    llm = FakeLlm(ops(
        {"op": "add", "text": "The user likes tea.", "subject": {"name": "Me", "relationship": "self"},
         "layer": "private"},
        {"op": "add", "text": "Friday likes owls.", "subject": {"name": "Friday", "relationship": ""},
         "layer": "friday"},
    ))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT count(*) FROM people")[0] == before
    assert row(pool, "SELECT owner_layer, subject_person_id FROM memories WHERE text = 'The user likes tea.'") \
        == ("person", PRIMARY_PERSON_ID)
    assert row(pool, "SELECT owner_layer, subject_person_id FROM memories WHERE text = 'Friday likes owls.'") \
        == ("friday", None)


@pytest.mark.parametrize("new_text,names", [
    ("Friday's voice was picked by Jenna.", ["Jenna"]),
    ("Friday's voice was picked by JENNA.", ["Jenna"]),
    ("Friday's voice is the one he picked.", []),
    ("Friday's voice was picked by the user.", []),
])
def test_friday_update_bringing_in_a_person_is_dropped(pool, store, caplog, new_text, names):
    for n in names:
        store.find_or_create_person(n, "sister")
    old = add_fact(pool, "Friday's voice runs at speed 0.9.", layer="friday")
    ended_conversation(store, [("x", "y")])
    llm = FakeLlm(ops({"op": "update", "id": old, "text": new_text}))
    with caplog.at_level("WARNING"):
        make_worker(store, llm).run_once()
    assert row(pool, "SELECT replaced_by FROM memories WHERE id = %s", old)[0] is None
    assert row(pool, "SELECT count(*) FROM memories WHERE text = %s", new_text)[0] == 0
    assert "Dropped an extraction operation (update)" in caplog.text
    assert new_text not in caplog.text


def test_friday_update_naming_a_person_from_the_same_reply_is_dropped(pool, store):
    old = add_fact(pool, "Friday's voice runs at speed 0.9.", layer="friday")
    ended_conversation(store, [("x", "y")])
    llm = FakeLlm(ops(
        {"op": "update", "id": old, "text": "Friday's voice was picked by Lucia."},
        {"op": "add", "text": "Lucia is the user's niece.",
         "subject": {"name": "Lucia", "relationship": "niece"}, "layer": "household"},
    ))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT replaced_by FROM memories WHERE id = %s", old)[0] is None


def test_plain_friday_update_is_applied(pool, store):
    old = add_fact(pool, "Friday's voice runs at speed 0.9.", layer="friday")
    ended_conversation(store, [("x", "y")])
    llm = FakeLlm(ops({"op": "update", "id": old, "text": "Friday's voice now runs at speed 0.95."}))
    make_worker(store, llm).run_once()
    new = row(pool, "SELECT replaced_by FROM memories WHERE id = %s", old)[0]
    assert row(pool, "SELECT owner_layer, text FROM memories WHERE id = %s", new) == (
        "friday", "Friday's voice now runs at speed 0.95."
    )


def test_unexpected_error_counts_an_attempt_and_the_queue_moves_on(pool, store):
    import psycopg

    class BrokenApply(Store):
        def apply_extraction(self, cid, *args, **kwargs):
            if cid == self.bad:
                raise psycopg.DataError("PostgreSQL text fields cannot contain NUL (0x00) bytes")
            return super().apply_extraction(cid, *args, **kwargs)

    broken = BrokenApply(pool)
    bad, _ = ended_conversation(broken, [("hello", "hi")])
    good, _ = ended_conversation(broken, [("bye", "bye")])
    broken.bad = bad
    clock = Clock(NOW)
    worker = make_worker(broken, FakeLlm(ops()), clock=clock)
    assert worker.run_once() is True
    assert row(pool, "SELECT extract_attempts FROM conversations WHERE id = %s", bad)[0] == 1
    for _ in range(MAX_EXTRACT_ATTEMPTS - 1):
        clock.value += timedelta(hours=2)
        worker.run_once()
    assert row(pool, "SELECT extract_failed_at FROM conversations WHERE id = %s", bad)[0] is not None
    assert broken.next_conversation_to_extract(clock.value).conversation_id == good
    worker.run_once()
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", good)[0] is not None


def test_database_outage_propagates_without_counting(pool, store):
    import psycopg

    class Down(Store):
        def core_facts(self, *args, **kwargs):
            raise psycopg.OperationalError("connection lost")

    down = Down(pool)
    cid, _ = ended_conversation(down, [("hello", "hi")])
    with pytest.raises(psycopg.OperationalError):
        make_worker(down, FakeLlm(ops())).run_once()
    assert row(pool, "SELECT extract_attempts, extract_retry_at FROM conversations WHERE id = %s", cid) \
        == (0, None)


def test_nul_in_model_text_is_stripped_before_storing(pool, store):
    ended_conversation(store, [("I like tea", "ok")])
    llm = FakeLlm(ops({"op": "add", "text": "The user likes\u0000 green tea.", "subject": "user",
                       "layer": "private"}))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT count(*) FROM memories WHERE text = 'The user likes green tea.'")[0] == 1


def test_second_window_is_offered_the_first_windows_facts(pool, store):
    with pool.connection() as conn:
        conn.execute("UPDATE memories SET embedding = NULL")  # nothing is embedded yet
    ended_conversation(store, [(f"u{i}", f"a{i}") for i in range(8)])
    llm = FakeLlm(
        ops({"op": "add", "text": "The user collects kazoo77 records.", "subject": "user",
             "layer": "private"}),
        ops(),
    )
    worker = make_worker(store, llm)
    worker.run_once()
    fid = row(pool, "SELECT id FROM memories WHERE text LIKE '%%kazoo77%%'")[0]
    worker.run_once()
    assert f"[{fid}] (private) The user collects kazoo77 records." in llm.calls[1][1][0]["content"]


def test_invalid_output_is_logged_by_length_not_text(store, caplog):
    ended_conversation(store, [("hello", "hi")])
    with caplog.at_level("WARNING"):
        make_worker(store, FakeLlm("secret42 is not json")).run_once()
    assert "secret42" not in caplog.text
    assert "output length 20" in caplog.text


def test_cut_off_reply_still_applies_and_advances(pool, store):
    cid, _ = ended_conversation(store, [("I like tea", "ok")])
    good = {"op": "add", "text": "The user likes tea.", "subject": "user", "layer": "private"}
    full = ops(good, {**good, "text": "The user likes cake."})
    llm = FakeLlm(full[: full.rindex('{"op"') + 15])
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT count(*) FROM memories WHERE text = 'The user likes tea.'")[0] == 1
    assert row(pool, "SELECT extract_attempts, extracted_at IS NOT NULL FROM conversations "
                     "WHERE id = %s", cid) == (0, True)


def test_live_turn_log_names_the_conversation(store, caplog):
    cid, _ = ended_conversation(store, [("hello", "hi")])
    activity = TurnActivity(lambda: 0.0)
    llm = FakeLlm(ops(), interrupt_with=activity)
    with caplog.at_level("INFO"):
        make_worker(store, llm, activity=activity).run_once()
    assert f"extraction yielded to a live turn (conversation {cid})" in caplog.text


def make_person(pool, name, family):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO people (name, relationship, family) VALUES (%s, 'friend', %s) RETURNING id",
            (name, family),
        ).fetchone()[0]


def mixed_conversation(store, turns):
    """turns: (speaker, user, assistant, confirmed, no_extract)."""
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    for speaker, user, assistant, confirmed, no_extract in turns:
        store.add_turn(cid, speaker, user, assistant, NOW, confirmed=confirmed, no_extract=no_extract)
    store.end_conversation(cid)
    return cid


def test_unconfirmed_and_no_extract_exchanges_are_skipped(pool, store):
    cid = mixed_conversation(store, [
        (PRIMARY_PERSON_ID, "keepme one", "ok", True, False),
        (PRIMARY_PERSON_ID, "unsure two", "ok", False, False),
        (PRIMARY_PERSON_ID, "private three", "ok", True, True),
    ])
    llm = FakeLlm(ops())
    make_worker(store, llm).run_once()
    request = llm.calls[0][1][0]["content"]
    assert "keepme one" in request and "unsure two" not in request and "private three" not in request
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is not None


def test_window_with_no_eligible_pairs_just_advances(pool, store):
    cid = mixed_conversation(store, [(PRIMARY_PERSON_ID, "unsure", "ok", False, False)])
    llm = FakeLlm(ops())
    make_worker(store, llm).run_once()
    assert llm.calls == []
    through, at = row(pool, "SELECT extracted_through, extracted_at FROM conversations WHERE id = %s", cid)
    assert through is not None and at is not None


def test_each_speaker_is_extracted_with_their_own_exchanges_and_visibility(pool, store):
    sam = make_person(pool, "Sam", True)
    add_fact(pool, "Rick keeps a rickzebra secret.", owner=PRIMARY_PERSON_ID)
    add_fact(pool, "Sam keeps a samzebra secret.", owner=sam)
    mixed_conversation(store, [
        (PRIMARY_PERSON_ID, "rick says hello", "hi", True, False),
        (sam, "sam says hello", "hi", True, False),
    ])
    llm = FakeLlm(ops())
    make_worker(store, llm).run_once()
    assert len(llm.calls) == 2
    first, second = (c[1][0]["content"] for c in llm.calls)
    assert "rick says hello" in first and "sam says hello" not in first
    assert "rickzebra" in first and "samzebra" not in first
    assert "sam says hello" in second and "rick says hello" not in second
    assert "samzebra" in second and "rickzebra" not in second


def test_guest_household_add_is_filed_private(pool, store):
    guest = make_person(pool, "Gus", False)
    mixed_conversation(store, [(guest, "i like gusberries", "ok", True, False)])
    llm = FakeLlm(ops({
        "op": "add", "text": "The user likes gusberries.",
        "subject": {"name": "user"}, "layer": "household",
    }))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT owner_layer, owner_person_id FROM memories WHERE text LIKE '%%gusberries%%'") \
        == ("person", guest)


def test_guest_cannot_update_a_household_fact(pool, store):
    guest = make_person(pool, "Gus", False)
    fid = add_fact(pool, "The household owns a cat named Tom.", layer="household", core=True)
    mixed_conversation(store, [(guest, "the cat is gone", "oh", True, False)])
    llm = FakeLlm(ops({"op": "update", "id": fid, "text": "The household has no cat."}))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT text FROM memories WHERE id = %s", fid)[0] == "The household owns a cat named Tom."


def test_interrupted_second_speaker_writes_nothing_for_the_window(pool, store):
    sam = make_person(pool, "Sam", True)
    cid = mixed_conversation(store, [
        (PRIMARY_PERSON_ID, "rick fact", "ok", True, False),
        (sam, "sam fact", "ok", True, False),
    ])

    class SecondInterrupts(FakeLlm):
        def complete(self, system, messages, max_tokens, should_stop=None):
            self.calls.append(messages)
            if len(self.calls) == 2:
                raise LlmInterrupted()
            return ops({"op": "add", "text": "The user likes tea.", "subject": {"name": "user"}, "layer": "private"})

    llm = SecondInterrupts()
    assert make_worker(store, llm).run_once() is True
    assert row(pool, "SELECT count(*) FROM memories WHERE text LIKE '%%tea%%'")[0] == 0
    assert row(pool, "SELECT extracted_at FROM conversations WHERE id = %s", cid)[0] is None


def test_what_someone_said_as_a_guest_stays_a_guests_after_they_join_the_family(pool, store):
    ana = make_person(pool, "Ana", False)
    add_fact(pool, "The alarm code is zebra.", layer="household")
    cid = store.start_conversation(PRIMARY_PERSON_ID, "tray", NOW)
    store.add_turn(cid, ana, "i like gusberries", "ok", NOW, tier="guest")
    store.end_conversation(cid)
    with pool.connection() as conn:
        conn.execute("UPDATE people SET family = true WHERE id = %s", (ana,))  # before the worker got to it
    llm = FakeLlm(ops({"op": "add", "text": "The user likes gusberries.", "subject": {"name": "user"}, "layer": "household"}))
    make_worker(store, llm).run_once()
    assert "zebra" not in llm.calls[0][1][0]["content"]
    assert row(pool, "SELECT owner_layer, owner_person_id FROM memories WHERE text LIKE '%%gusberries%%'") == ("person", ana)


@pytest.mark.parametrize("last_to_speak", ["rick", "sam"])
def test_two_people_changing_one_shared_fact_leave_the_later_word(pool, store, last_to_speak):
    sam = make_person(pool, "Sam", True)
    fid = add_fact(pool, "Dinner is at 6.", layer="household", core=True)
    turns = [(PRIMARY_PERSON_ID, "dinner is at 7 now", "ok", True, False), (sam, "no, dinner is at 8", "ok", True, False)]
    if last_to_speak == "rick":
        turns.append((PRIMARY_PERSON_ID, "thanks, and good night", "ok", True, False))  # not about dinner
    mixed_conversation(store, turns)
    llm = FakeLlm(ops({"op": "update", "id": fid, "text": "Dinner is at 7."}),
                  ops({"op": "update", "id": fid, "text": "Dinner is at 8."}))
    make_worker(store, llm).run_once()
    assert row(pool, "SELECT n.text FROM memories o JOIN memories n ON n.id = o.replaced_by WHERE o.id = %s", fid)[0] == "Dinner is at 8."
