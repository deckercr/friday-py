import logging
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.memory.archive import Archive
from app.memory.corrector import Corrector
from app.memory.embedder import EmbeddingClient
from app.memory.extractor import ExtractionWorker
from app.memory.migrate import apply_migrations
from app.memory.recall import Recall
from app.memory.store import Store
from app.memory.voiceprints import VoicePrints
from app.memory.voicelevels import VoiceLevels
from app.memory.worker import EmbedWorker

logger = logging.getLogger(__name__)

DB_TIMEOUT_SECONDS = 5
# How long an archive write waits for a pooled connection before giving up.
# Writes run off the reply path, but a short wait keeps a database outage from
# piling up a backlog of stuck writes.
POOL_TIMEOUT_SECONDS = 2


@dataclass
class Memory:
    archive: Archive
    worker: EmbedWorker
    recall: Recall
    pool: ConnectionPool
    extractor: ExtractionWorker | None = None
    corrector: Corrector | None = None
    voiceprints: VoicePrints | None = None
    voicelevels: VoiceLevels | None = None
    store: Store | None = None


def build_memory(
    database_url: str | None, embed_url: str, llm=None, activity=None
) -> Memory | None:
    """Connect, migrate and assemble the archive. Returns None (after logging
    why) when memory is not configured or the database is unusable, so the
    assistant still runs without it."""
    if not database_url:
        logger.warning("FRIDAY_DATABASE_URL is not set; conversation memory is off")
        return None
    pool = None
    try:
        with psycopg.connect(
            database_url, autocommit=True, connect_timeout=DB_TIMEOUT_SECONDS
        ) as conn:
            apply_migrations(conn)
        pool = ConnectionPool(
            database_url,
            configure=register_vector,
            open=False,
            timeout=POOL_TIMEOUT_SECONDS,
            # Drop connections a PostgreSQL restart left dead instead of handing them out.
            check=ConnectionPool.check_connection,
        )
        pool.open(wait=True, timeout=DB_TIMEOUT_SECONDS)
        store = Store(pool)
        extractor = None
        if llm is not None and activity is not None:
            extractor = ExtractionWorker(store, EmbeddingClient(embed_url), llm, activity)
        return Memory(
            archive=Archive(store),
            worker=EmbedWorker(store, EmbeddingClient(embed_url)),
            recall=Recall(store, EmbeddingClient(embed_url)),
            pool=pool,
            extractor=extractor,
            corrector=Corrector(store, EmbeddingClient(embed_url), llm) if llm is not None else None,
            voiceprints=VoicePrints(pool),
            voicelevels=VoiceLevels(pool),
            store=store,
        )
    except Exception as exc:
        logger.warning("Conversation memory is off: %s", exc)
        if pool is not None:
            try:
                pool.close()
            except Exception:
                logger.exception("Failed to close the memory pool")
        return None
