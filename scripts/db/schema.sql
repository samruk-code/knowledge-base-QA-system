CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path  text NOT NULL UNIQUE,
    title        text NOT NULL,
    url          text NOT NULL,
    doc_type     text NOT NULL,
    last_updated date,
    visibility   text NOT NULL DEFAULT 'public',
    content_hash text NOT NULL,
    ingested_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index int NOT NULL,
    content     text NOT NULL,
    embedding   vector(1024) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- Added in Phase 3. ALTER, so that databases created earlier get them too.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS context text NOT NULL DEFAULT '';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', context || ' ' || content)) STORED;

-- No vector index: exact search is accurate and fast at this size.
