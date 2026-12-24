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

-- Added in Phase 7: one row per question, with its trace. Purged by scripts/purge.py.
CREATE TABLE IF NOT EXISTS requests (
    id                uuid PRIMARY KEY, -- the X-Request-ID header
    created_at        timestamptz NOT NULL DEFAULT now(),
    principal         text NOT NULL,
    session_id        uuid,
    mode              text NOT NULL,
    status            int NOT NULL,
    question          text NOT NULL,
    answer            text,
    degraded          text[] NOT NULL,
    abstained         boolean,
    latency_ms        int NOT NULL,
    input_tokens      int NOT NULL,
    output_tokens     int NOT NULL,
    cache_read_tokens int NOT NULL,
    cost_usd          double precision NOT NULL,
    iterations        int NOT NULL,
    tool_calls        int NOT NULL,
    config            jsonb NOT NULL,
    spans             jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_created ON requests (created_at);

CREATE TABLE IF NOT EXISTS feedback (
    request_id uuid PRIMARY KEY REFERENCES requests (id) ON DELETE CASCADE,
    rating     text NOT NULL CHECK (rating IN ('up', 'down')),
    comment    text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- No vector index: exact search is accurate and fast at this size.
