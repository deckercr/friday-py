import os

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from app.memory.migrate import apply_migrations

_RESET = "DROP SCHEMA public CASCADE; CREATE SCHEMA public; CREATE EXTENSION IF NOT EXISTS vector;"


TEST_DB_PORT = "55432"


def _looks_like_a_test_database(url: str) -> bool:
    """The fixtures drop the whole schema, so only touch a database that is plainly
    a throwaway one: on test-db.sh's port, or with "test" in its host or name."""
    try:
        params = conninfo_to_dict(url)
    except psycopg.ProgrammingError:
        return False
    if str(params.get("port", "")) == TEST_DB_PORT:
        return True
    return any("test" in str(params.get(key, "")).lower() for key in ("host", "dbname"))


def _test_database_url() -> str:
    url = os.environ.get("FRIDAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("FRIDAY_TEST_DATABASE_URL is not set (run backend/scripts/test-db.sh)")
    if not _looks_like_a_test_database(url):
        pytest.exit(
            "FRIDAY_TEST_DATABASE_URL does not look like a test database (port "
            f"{TEST_DB_PORT}, or 'test' in the host or database name). The memory tests "
            "drop its whole schema, so they refuse to run against it.",
            returncode=2,
        )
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
