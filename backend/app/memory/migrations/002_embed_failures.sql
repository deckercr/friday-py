-- A message the embedding server rejects (or that has no text to embed) is marked
-- here instead of being retried forever, so it cannot block the messages after it.
ALTER TABLE messages ADD COLUMN embed_failed_at timestamptz NULL;

DROP INDEX messages_unembedded_idx;
CREATE INDEX messages_unembedded_idx ON messages (id)
    WHERE embedding IS NULL AND forgotten_at IS NULL AND embed_failed_at IS NULL;
