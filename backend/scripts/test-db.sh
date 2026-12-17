#!/usr/bin/env bash
# Start (or reuse) the throwaway pgvector database the memory tests run against.
set -euo pipefail

NAME=friday-test-db
if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    docker run -d --rm --name "$NAME" -e POSTGRES_PASSWORD=test \
        -p 127.0.0.1:55432:5432 pgvector/pgvector:pg18 >/dev/null
fi

until docker exec "$NAME" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do
    sleep 1
done

echo "export FRIDAY_TEST_DATABASE_URL=postgresql://postgres:test@localhost:55432/postgres"
