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

-- Added in Phase 5: conversations. One row in `turns` per question and its answer.
CREATE TABLE IF NOT EXISTS sessions (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    summary          text NOT NULL DEFAULT '',
    summarized_up_to bigint NOT NULL DEFAULT 0, -- the last turn id the summary covers
    created_at       timestamptz NOT NULL DEFAULT now()
);

-- Added in Phase 6: only the principal that started a session may continue it.
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS owner text NOT NULL DEFAULT 'anonymous';

CREATE TABLE IF NOT EXISTS turns (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id          uuid NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    question            text NOT NULL,
    standalone_question text NOT NULL,
    answer              text NOT NULL,
    chunk_ids           bigint[] NOT NULL, -- what the model was shown
    created_at          timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS turns_session ON turns (session_id, id);

-- No vector index: exact search is accurate and fast at this size.
