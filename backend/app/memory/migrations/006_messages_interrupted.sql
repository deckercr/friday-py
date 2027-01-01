-- Marks an assistant message whose reply was cut off by the user talking over it;
-- its content holds only the sentences that started playing.
ALTER TABLE messages ADD COLUMN interrupted boolean NOT NULL DEFAULT false;
