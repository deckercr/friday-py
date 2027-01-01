import pytest
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.store import Store
from app.memory.visibility import Visibility, visible_layers

DIM = 1024
UNIT = [1.0] + [0.0] * (DIM - 1)


def mixture(similarity: float) -> list[float]:
    """A unit vector whose cosine similarity to UNIT is `similarity`."""
    return [similarity, (1 - similarity**2) ** 0.5] + [0.0] * (DIM - 2)


@pytest.fixture
def pool(db_url):
    pool = ConnectionPool(db_url, configure=register_vector, open=True)
    yield pool
    pool.close()


@pytest.fixture
def store(pool):
    return Store(pool)


def add_fact(pool, text, layer="friday", owner=None, vector=UNIT, core=False, replaced_by=None):
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO memories (owner_layer, owner_person_id, text, core, embedding, replaced_by) "
            "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (layer, owner, text, core, vector, replaced_by),
        ).fetchone()[0]


def test_migration_seeds_friday_core_identity(store):
    core = store.core_facts(visible_layers(None), limit=20)
    texts = " ".join(f.text for f in core)
    assert {f.owner_layer for f in core} == {"friday"}
    assert all(f.core for f in core)
    assert "Qwen4-35B-A3B" in texts and "Strata" in texts and "Mindforge" in texts


def test_visible_layers_for_primary_user_and_unknown():
    assert visible_layers(1) == Visibility(person_ids=(1,), household=True, friday=True)
    assert visible_layers(None) == Visibility(person_ids=(), household=False, friday=True)


def test_visibility_hides_other_people_and_replaced_facts(store, pool):
    with pool.connection() as conn:
        sister = conn.execute(
            "INSERT INTO people (name, relationship) VALUES ('Sam', 'sister') RETURNING id"
        ).fetchone()[0]
    add_fact(pool, "private fact of 2", "person", sister)
    add_fact(pool, "household fact", "household")
    new = add_fact(pool, "new fact of 1", "person", 1)
    add_fact(pool, "old fact of 1", "person", 1, replaced_by=new)

    texts = {f.text for f in store.search_facts(UNIT, visible_layers(1), 8, 0.0)}

    assert "household fact" in texts and "new fact of 1" in texts
    assert "private fact of 2" not in texts and "old fact of 1" not in texts

    unknown = {f.text for f in store.search_facts(UNIT, visible_layers(None), 8, 0.0)}
    assert unknown.isdisjoint({"household fact", "new fact of 1", "private fact of 2"})


def test_search_facts_respects_floor_and_limit(store, pool):
    for i in range(10):
        add_fact(pool, f"fact {i}", vector=mixture(1 - i * 0.08))

    hits = store.search_facts(UNIT, visible_layers(1), limit=8, min_similarity=0.5)

    assert 0 < len(hits) <= 8
    assert all(h.similarity >= 0.5 for h in hits)
    assert [h.similarity for h in hits] == sorted((h.similarity for h in hits), reverse=True)
    assert len(store.search_facts(UNIT, visible_layers(1), limit=3, min_similarity=0.0)) == 3


def test_search_facts_excludes_core_and_unembedded(store, pool):
    add_fact(pool, "core one", core=True)
    add_fact(pool, "not embedded yet", vector=None)
    add_fact(pool, "plain")

    assert [f.text for f in store.search_facts(UNIT, visible_layers(1), 8, 0.0)] == ["plain"]


def test_store_queue_methods_reject_unknown_tables(store):
    with pytest.raises(ValueError):
        store.unembedded_messages(5, table="people")
    with pytest.raises(ValueError):
        store.set_embeddings([], "m", table="people")
    with pytest.raises(ValueError):
        store.mark_embed_failed([1], table="people")


def test_core_facts_hide_other_peoples_and_household_from_unknown(store, pool):
    with pool.connection() as conn:
        conn.execute("INSERT INTO people (name, relationship) VALUES ('Sam', 'sister')")
        other = conn.execute("SELECT id FROM people WHERE name = 'Sam'").fetchone()[0]
    add_fact(pool, "core fact of sam", "person", other, core=True)
    add_fact(pool, "core household fact", "household", core=True)
    known = {f.text for f in store.core_facts(visible_layers(1), limit=50)}
    assert "core household fact" in known and "core fact of sam" not in known
    unknown = store.core_facts(visible_layers(None), limit=50)
    assert {f.owner_layer for f in unknown} == {"friday"}
