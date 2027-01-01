-- Facts Friday remembers. owner_layer says who may see a fact: one person, the
-- whole household, or Friday's own identity. A friday fact with no subject is
-- about Friday itself.
CREATE TABLE memories (
    id bigserial PRIMARY KEY,
    owner_layer text NOT NULL CHECK (owner_layer IN ('person', 'household', 'friday')),
    owner_person_id bigint NULL REFERENCES people (id),
    subject_person_id bigint NULL REFERENCES people (id),
    text text NOT NULL,
    core boolean NOT NULL DEFAULT false,
    embedding vector(1024) NULL,
    embedding_model text NULL,
    embed_failed_at timestamptz NULL,
    source_conversation_id bigint NULL REFERENCES conversations (id),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    replaced_by bigint NULL REFERENCES memories (id),
    CHECK ((owner_layer = 'person') = (owner_person_id IS NOT NULL))
);

CREATE INDEX memories_embedding_idx ON memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX memories_unembedded_idx ON memories (id)
    WHERE embedding IS NULL AND embed_failed_at IS NULL;

INSERT INTO memories (owner_layer, text, core) VALUES
    ('friday', 'I am Friday, a voice-based coding assistant.', true),
    ('friday', 'I run locally on the open-weight Qwen4-35B-A3B model, served by Strata on Mindforge, the user''s own computer.', true),
    ('friday', 'My voice is a GPT-SoVITS voice running on Mindforge; Piper is my backup voice when it is unavailable.', true),
    ('friday', 'I have a long-term memory: I keep our conversations in a database on Mindforge and recall the relevant parts when we talk.', true);
