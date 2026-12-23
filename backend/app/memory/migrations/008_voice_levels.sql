CREATE SEQUENCE voice_level_groups;

CREATE TABLE voice_levels (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    change_group bigint NOT NULL,
    scope_person_id bigint NULL REFERENCES people (id) ON DELETE CASCADE,
    level text NOT NULL CHECK (level IN ('strong', 'between')),
    old_value real NOT NULL,
    new_value real NOT NULL,
    changed_by bigint NULL REFERENCES people (id) ON DELETE SET NULL,
    at timestamptz NOT NULL DEFAULT now(),
    undone boolean NOT NULL DEFAULT false
);
CREATE INDEX voice_levels_scope_idx ON voice_levels (scope_person_id, id);

ALTER TABLE voice_prints ADD COLUMN source_score_id bigint NULL;
CREATE UNIQUE INDEX voice_prints_source_score_idx ON voice_prints (source_score_id);
