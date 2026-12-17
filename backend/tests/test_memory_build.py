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
