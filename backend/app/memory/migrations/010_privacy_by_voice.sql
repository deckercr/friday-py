-- Privacy by voice: each message records how sure we were of who spoke.
ALTER TABLE messages ADD COLUMN tier text NOT NULL DEFAULT 'strong'
    CHECK (tier IN ('strong', 'between', 'guest', 'unknown'));
ALTER TABLE messages ADD COLUMN confirmed boolean NOT NULL DEFAULT true;
ALTER TABLE messages ADD COLUMN no_extract boolean NOT NULL DEFAULT false;

ALTER TABLE people ADD COLUMN family boolean NOT NULL DEFAULT false;
-- Family: the admin and everyone with an enrolled voice; people only
-- mentioned in conversation are not.
UPDATE people SET family = true
    WHERE id = 1 OR id IN (SELECT DISTINCT person_id FROM voice_prints);
ALTER TABLE people ADD COLUMN admin_can_see boolean NOT NULL DEFAULT true;

-- One shared "unknown" person for voices that match nobody.
UPDATE people SET relationship = 'acquaintance' WHERE relationship = 'unknown';
INSERT INTO people (relationship, family) VALUES ('unknown', false);
CREATE UNIQUE INDEX people_unknown_key ON people (relationship) WHERE relationship = 'unknown';
