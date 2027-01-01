import time

from app.memory import Memory, build_memory
from app.memory.recall import Recall


def test_build_memory_returns_none_without_url():
    assert build_memory("", "http://x") is None
    assert build_memory(None, "http://x") is None


def test_build_memory_returns_none_when_database_unreachable():
    started = time.monotonic()
    assert build_memory("postgresql://nobody@127.0.0.1:1/x", "http://x") is None
    assert time.monotonic() - started < 8


def test_build_memory_migrates_and_returns_memory(db_url):
    memory = build_memory(db_url, "http://127.0.0.1:1")
    try:
        assert isinstance(memory, Memory)
        assert memory.archive is not None
        assert isinstance(memory.recall, Recall)
        assert memory.worker._thread is None  # built, not started
    finally:
        memory.pool.close()


def test_build_memory_pool_fails_fast_and_checks_connections(db_url):
    from psycopg_pool import ConnectionPool

    memory = build_memory(db_url, "http://127.0.0.1:1")
    try:
        assert memory.pool.timeout == 2
        assert memory.pool._check == ConnectionPool.check_connection
    finally:
        memory.pool.close()


def test_build_memory_builds_extractor_only_with_llm_and_activity(db_url):
    from app.activity import TurnActivity
    from app.memory.extractor import ExtractionWorker

    plain = build_memory(db_url, "http://127.0.0.1:1")
    try:
        assert plain.extractor is None
    finally:
        plain.pool.close()
    half = build_memory(db_url, "http://127.0.0.1:1", llm=object())
    try:
        assert half.extractor is None
    finally:
        half.pool.close()
    full = build_memory(db_url, "http://127.0.0.1:1", llm=object(), activity=TurnActivity())
    try:
        assert isinstance(full.extractor, ExtractionWorker)
        assert full.extractor._thread is None  # built, not started
    finally:
        full.pool.close()


def test_build_memory_includes_corrector_when_llm_given(db_url):
    from app.memory.corrector import Corrector

    plain = build_memory(db_url, "http://127.0.0.1:1")
    try:
        assert plain.corrector is None
    finally:
        plain.pool.close()
    with_llm = build_memory(db_url, "http://127.0.0.1:1", llm=object())
    try:
        assert isinstance(with_llm.corrector, Corrector)
    finally:
        with_llm.pool.close()
