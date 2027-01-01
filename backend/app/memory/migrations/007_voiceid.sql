CREATE TABLE voice_prints (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    person_id bigint NOT NULL REFERENCES people (id) ON DELETE CASCADE,
    kind text NOT NULL CHECK (kind IN ('anchor', 'recent')),
    mic text NOT NULL,
    embedding vector(256) NOT NULL,
    speech_seconds real NOT NULL,
    model text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX voice_prints_person_idx ON voice_prints (person_id, mic);

CREATE TABLE voice_scores (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at timestamptz NOT NULL DEFAULT now(),
    conversation_id bigint NULL REFERENCES conversations (id) ON DELETE SET NULL,
    mic text NOT NULL,
    reason text NOT NULL,
    speech_seconds real NOT NULL,
    best_person_id bigint NULL REFERENCES people (id) ON DELETE SET NULL,
    best_score real NULL,
    scores jsonb NOT NULL,
    embedding vector(256) NULL,
    model text NULL
);
CREATE INDEX voice_scores_at_idx ON voice_scores (at);
