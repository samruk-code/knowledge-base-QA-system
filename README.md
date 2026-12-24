# Knowledge Base Q&A System

A question-answering agent over a private document corpus. It retrieves relevant passages, synthesizes a grounded answer with source citations, and says "I don't know" when the evidence isn't there.

This is a portfolio project and a learning vehicle for modern, AI-assisted software engineering practices: eval-driven development, CI that guards quality, observability, and guardrails.

## Goals

- Answer natural-language questions over a document corpus, including multi-part and follow-up questions
- Cite the sources behind every answer
- Abstain instead of hallucinating when retrieval comes up short
- Never return information the user isn't authorized to see
- Measure everything: retrieval recall, faithfulness, latency, and cost

## Planned approach

1. **Naive RAG baseline**: chunk, embed, retrieve, generate
2. **Evaluation harness**: a golden Q&A set with automated metrics
3. **Better retrieval**: hybrid search (dense + BM25 with RRF), reranking
4. **ReAct agent**: tool use, query rewriting, multi-step retrieval
5. **Guardrails and reliability**: scope checks, injection defenses, fallbacks
6. **Frontend and deployment**: streaming chat UI with citations

Each step is measured against the previous one, and the results will be published here.

## Target metrics

| Metric | Target |
|---|---|
| Retrieval recall@5 | > 90% |
| P95 end-to-end latency | < 3 s |
| Cost per query | < $0.05 |
| Substantive answer rate | > 85% |
| PII leaks in output | 0 |

## Planned stack

Python, FastAPI, Pydantic, Postgres with pgvector, Anthropic SDK, `uv`, `ruff`, `pytest`, Docker Compose, GitHub Actions. This may change; decisions will be recorded in `docs/decisions/`.

## Repository layout

```
.
├── .github/workflows/ci.yml   # lint, format, types, tests
├── data/eval/                 # golden set and eval runs (Phase 2)
├── docs/
│   ├── corpus/                # synthetic "Man's Fashion" documents
│   └── decisions/             # ADRs
├── scripts/                   # ops scripts, db init
├── src/kbqa/                  # application package
├── system-design/             # original design document
├── tests/                     # unit and integration tests
├── CLAUDE.md                  # conventions and commands
├── docker-compose.yml         # Postgres + pgvector
├── pyproject.toml
└── ROADMAP.md
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Docker. Answering questions also needs Claude
API access.

```bash
uv sync
cp .env.example .env
ant auth login                  # or set ANTHROPIC_API_KEY in .env
docker compose up -d            # Postgres + pgvector
uv run python scripts/ingest.py # first run downloads the embedding model (about 1.2 GB)
uv run uvicorn kbqa.api.app:app
```

The `ant` CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How long do I have to return an item?"}'
```

For development: `uv run pre-commit install` and `uv run pytest` (needs the database).

## Documentation

- [ROADMAP.md](ROADMAP.md): phased plan with task checklists
- [docs/decisions/](docs/decisions/): architecture decision records
- [CLAUDE.md](CLAUDE.md): commands and conventions
- [system-design/](system-design/): the system design document this project follows

## License

[MIT](LICENSE)
