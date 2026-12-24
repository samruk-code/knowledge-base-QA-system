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

## Web app

```bash
docker compose --profile app up --build   # database, ingest, API and chat page
```

Open http://localhost:8501. It needs `ANTHROPIC_API_KEY` in `.env`. The first start downloads
the embedding model (about 1.2 GB).

To run it without containers, start the API as above, then in another terminal:

```bash
uv run streamlit run src/kbqa/ui/app.py
```

The chat streams the answer as it is written. That draft has not been checked yet: the final
answer replaces it, and can withdraw it
([ADR 0008](docs/decisions/0008-front-end-and-containers.md)).

To check a running service: `uv run python -m kbqa.evals smoke --url http://localhost:8000`.

## Evaluation

The golden set ([data/eval/golden.jsonl](data/eval/golden.jsonl)) has 69 questions:
single-document, multi-document, follow-up, conflicting-source, out-of-scope and exact-term
lookups. The baseline below was measured on the first 42.

```bash
docker compose up -d
uv run python -m kbqa.evals run                   # full scorecard, calls the Claude API
uv run python -m kbqa.evals run --retrieval-only  # free, no API key
```

Attacks (injected instructions, internal documents, personal data) have their own set:

```bash
uv run python -m kbqa.evals redteam                   # calls the Claude API
uv run python -m kbqa.evals redteam --retrieval-only  # leak checks only, free; runs in CI
```

Each run prints a table and is saved to `data/eval/runs/`. To check the judge, label a sample
of its verdicts and compare:

```bash
uv run python -m kbqa.evals review data/eval/runs/<run>.json
uv run python -m kbqa.evals agreement data/eval/runs/<run>.json data/eval/runs/<run>.review.json
```

CI runs an 11-question retrieval subset and fails if a metric drops more than 0.05 below
[data/eval/ci_baseline.json](data/eval/ci_baseline.json). After an intended change, refresh it
with `--subset ci --retrieval-only --baseline data/eval/ci_baseline.json --update-baseline`.

### Baseline (Phase 1 naive RAG, 2026-12-24)

Dense search, 1200-character chunks with 200 overlap, `Qwen3-Embedding-0.6B`, 42 questions
(36 with evidence to retrieve).

| Metric | Value |
|---|---|
| recall@1 | 56.9% |
| recall@3 | 84.7% |
| recall@5 | 95.8% |
| recall@10 | 100% |
| MRR | 0.780 |
| Retrieval latency P50 / P95 (Apple M3) | 31 ms / 46 ms |

Answer metrics (faithfulness, relevance, correctness, abstention), end-to-end latency and
cost have **not been measured yet**. The corpus is tiny, so recall looks better than it
would at real scale.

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

Without a key, only public documents are searched. Set `API_KEYS` (see `.env.example`) and send
`-H 'X-API-Key: <key>'` to search what that key may see. Documents under an `internal/` folder of
the corpus are hidden from everyone else.

When something fails, the response says so in `degraded`
([ADR 0006](docs/decisions/0006-guardrails-and-reliability.md)).

Every response has a `request_id`, also sent as the `X-Request-ID` header.

```bash
uv run python -m kbqa.trace <request_id>    # why it was answered that way
uv run python -m kbqa.report --since 24h    # latency, cost, guardrail rates, feedback
uv run python scripts/purge.py              # delete traces older than 30 days; run daily
curl -s localhost:8000/feedback -H 'content-type: application/json' \
  -d '{"request_id": "<request_id>", "rating": "up"}'
```

Questions are limited per key or address and capped in cost
([ADR 0007](docs/decisions/0007-observability-and-cost.md)).

The `ant` CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How long do I have to return an item?"}'
```

The response has a `session_id`. Send it back to ask a follow-up:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "And for Gold members?", "session_id": "<session_id>"}'
```

After pulling schema or corpus changes, run `scripts/ingest.py` again.

For development: `uv run pre-commit install` and `uv run pytest` (needs the database).

## Documentation

- [ROADMAP.md](ROADMAP.md): phased plan with task checklists
- [docs/decisions/](docs/decisions/): architecture decision records
- [CLAUDE.md](CLAUDE.md): commands and conventions
- [system-design/](system-design/): the system design document this project follows

## License

[MIT](LICENSE)
