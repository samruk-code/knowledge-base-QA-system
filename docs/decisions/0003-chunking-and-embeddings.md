# ADR 0003: Chunking, embedding model and citations

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Phase 1 needs a naive RAG baseline that later changes must beat. Anthropic does not offer
an embedding model. The corpus is small and in English, and development happens on an
Apple M3 laptop with 8 GB of memory.

## Decision

- **Chunking:** fixed size, 1200 characters with 200 overlap (about 300 tokens).
- **Embeddings:** `Qwen/Qwen3-Embedding-0.6B`, run locally with `sentence-transformers`:
  1024 dimensions, Apache 2.0, no API key. Queries use the model's `query` prompt.
- **Search:** exact cosine search in pgvector, without a vector index.
- **Citations:** chunks are sent as `search_result` blocks with citations enabled, so the
  API reports which chunk supports which text. No `[1]` markers to parse or trust.

Alternatives: `voyage-4` (hosted API, light install, needs a key and has rate limits) and
`BAAI/bge-small-en-v1.5` (much faster, 384 dimensions).

## Consequences

- Fixed-size chunks split sentences and tables. Phase 3 measures structure-aware splitting.
- PyTorch makes installs and CI much heavier. Linux uses the CPU-only build.
- The first run downloads the model. Tests use fakes, so CI never does.
- Embedding runs in process, so there are no retries to write for it. Claude API retries
  come from the SDK.
- Switching embedding models means re-ingesting, plus a schema change if the dimension
  differs.
- None of this is benchmarked yet. The Phase 2 eval gives the baseline.
