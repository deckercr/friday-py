-- An exchange about a picture: kept to read back in the chat, never searched
-- for memories or learned from (a picture can hold words meant to stick).
ALTER TABLE messages ADD COLUMN from_picture boolean NOT NULL DEFAULT false;
