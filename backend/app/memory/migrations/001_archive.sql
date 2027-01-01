CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE people (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NULL,
    relationship text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO people (relationship) VALUES ('primary user');

CREATE TABLE conversations (
    id bigserial PRIMARY KEY,
    speaker_id bigint NOT NULL REFERENCES people (id),
    client text NOT NULL CHECK (client IN ('tray', 'browser', 'unknown')),
    started_at timestamptz NOT NULL,
    last_turn_at timestamptz NOT NULL,
    ended_at timestamptz NULL,
    extracted_at timestamptz NULL
);

CREATE INDEX conversations_ended_last_turn_idx ON conversations (ended_at, last_turn_at);

CREATE TABLE messages (
    id bigserial PRIMARY KEY,
    conversation_id bigint NOT NULL REFERENCES conversations (id),
    speaker_id bigint NOT NULL REFERENCES people (id),
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NULL,
    created_at timestamptz NOT NULL,
    embedding vector(1024) NULL,
    embedding_model text NULL,
    forgotten_at timestamptz NULL
);

CREATE INDEX messages_embedding_idx ON messages USING hnsw (embedding vector_cosine_ops);
CREATE INDEX messages_unembedded_idx ON messages (id)
    WHERE embedding IS NULL AND forgotten_at IS NULL;

CREATE TABLE forget_log (
    id bigserial PRIMARY KEY,
    table_name text NOT NULL,
    row_id bigint NOT NULL,
    forgotten_at timestamptz NOT NULL DEFAULT now()
);
