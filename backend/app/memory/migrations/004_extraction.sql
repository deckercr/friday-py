ALTER TABLE conversations
    ADD COLUMN extracted_through bigint NULL,
    ADD COLUMN extract_attempts integer NOT NULL DEFAULT 0,
    ADD COLUMN extract_retry_at timestamptz NULL,
    ADD COLUMN extract_failed_at timestamptz NULL;

CREATE INDEX conversations_extract_queue_idx ON conversations (id)
    WHERE ended_at IS NOT NULL AND extracted_at IS NULL AND extract_failed_at IS NULL;

CREATE INDEX people_lower_name_idx ON people (lower(name));

-- Facts are stored about Friday in the third person. A seed Friday has already
-- changed no longer matches its old text and is left alone.
UPDATE memories SET text = 'Friday is a voice-based coding assistant.',
    embedding = NULL, embedding_model = NULL, updated_at = now()
    WHERE owner_layer = 'friday' AND core AND text = 'I am Friday, a voice-based coding assistant.';
UPDATE memories SET text = 'Friday runs locally on the open-weight Qwen4-35B-A3B model, served by Strata on Mindforge, the user''s own computer.',
    embedding = NULL, embedding_model = NULL, updated_at = now()
    WHERE owner_layer = 'friday' AND core AND text = 'I run locally on the open-weight Qwen4-35B-A3B model, served by Strata on Mindforge, the user''s own computer.';
UPDATE memories SET text = 'Friday''s voice is a GPT-SoVITS voice running on Mindforge; Piper is her backup voice when it is unavailable.',
    embedding = NULL, embedding_model = NULL, updated_at = now()
    WHERE owner_layer = 'friday' AND core AND text = 'My voice is a GPT-SoVITS voice running on Mindforge; Piper is my backup voice when it is unavailable.';
UPDATE memories SET text = 'Friday has a long-term memory: she keeps her conversations with the user in a database on Mindforge and recalls the relevant parts when they talk.',
    embedding = NULL, embedding_model = NULL, updated_at = now()
    WHERE owner_layer = 'friday' AND core AND text = 'I have a long-term memory: I keep our conversations in a database on Mindforge and recall the relevant parts when we talk.';
