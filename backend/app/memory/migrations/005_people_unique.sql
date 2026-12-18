-- One person per name, ignoring case, so two requests that meet the same new name
-- cannot both create it. The primary user has no name and is left out.
DROP INDEX people_lower_name_idx;
CREATE UNIQUE INDEX people_lower_name_key ON people (lower(name)) WHERE name IS NOT NULL;
