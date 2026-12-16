import os

import psycopg
import pytest

from app.memory.migrate import apply_migrations

_RESET = "DROP SCHEMA public CASCADE; CREATE SCHEMA public; CREATE EXTENSION IF NOT EXISTS vector;"


def _test_database_url() -> str:
    url = os.environ.get("FRIDAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("FRIDAY_TEST_DATABASE_URL is not set (run backend/scripts/test-db.sh)")
    return url


@pytest.fixture
def fresh_conn():
    """Autocommit connection to an empty schema: vector extension, no migrations."""
    with psycopg.connect(_test_database_url(), autocommit=True) as conn:
        conn.execute(_RESET)
        yield conn


@pytest.fixture
def db_url():
    """URL of a database with a clean, fully migrated schema."""
    url = _test_database_url()
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(_RESET)
        apply_migrations(conn)
    yield url
