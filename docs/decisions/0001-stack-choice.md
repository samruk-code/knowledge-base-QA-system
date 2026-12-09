# ADR 0001: Stack choice

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

This is a portfolio and learning project: a ReAct agent that answers questions over a
private corpus with citations. The stack should be mainstream and well documented. It
should keep every later change linted, typed, tested and reproducible (Phase 0), and it
should avoid hiding the RAG mechanics I want to learn behind frameworks.

## Decision

| Concern | Choice | Main alternatives | Why |
|---|---|---|---|
| Language | Python 3.14 | TypeScript | Best ecosystem for LLM, eval and data work. 3.14 is a deliberate choice for current features; the cost is that some dependencies may lag, so CI must install it too. |
| API | FastAPI + Pydantic | Flask, Django | Typed request/response models, async support, and automatic OpenAPI docs. Pydantic is also used for settings and tool schemas. |
| Database | Postgres + pgvector | Qdrant, Pinecone, Chroma | One store for documents, chunks, vectors, metadata/ACLs, sessions and feedback. Postgres full-text search covers BM25 in Phase 3, and ACL filtering happens in SQL. Dedicated vector DBs only pay off at a scale this project won't reach. |
| LLM | Anthropic SDK, called directly | LangChain, LlamaIndex | I want to write the ReAct loop and the retrieval pipeline by hand to understand them. Frameworks can be reconsidered after Phase 4. |
| Packaging | `uv` | pip + venv, Poetry | Fast, with a lockfile and Python version management. |
| Lint / format | `ruff` | flake8 + black + isort | One fast tool for both. |
| Types | `pyright` (standard mode) | `mypy` | Fast, with good inference. Stricter modes can be adopted later. |
| Tests | `pytest` | unittest | Fixtures and parametrization, which the eval harness will use. |
| Local infra | Docker Compose | Local Postgres install | Reproducible database setup with the pgvector extension. |
| CI | GitHub Actions | none | The repo is on GitHub, and CI is required to gate quality regressions later. |
| Settings | Pydantic Settings, `.env` | raw `os.environ` | Typed config, and `config.py` is the only module that reads the environment. |

## Consequences

- One database to operate, but vector search performance is bounded by pgvector. This is
  acceptable for a corpus of thousands of chunks, and it is revisited in the
  "what I'd do at scale" write-up.
- Writing the agent loop by hand costs time but keeps behavior transparent and measurable.
- Python 3.14 may break a dependency or a CI action. If it does, pin to 3.13 and record
  that here.
- Embedding model and chunking choices are deferred to a Phase 1 ADR.
