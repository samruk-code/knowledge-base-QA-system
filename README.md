# Knowledge Base Q&A System

A question-answering system over a private document corpus. It retrieves the relevant passages,
writes an answer with citations, and says "I don't know" when the evidence isn't there.

This is a portfolio project for learning to build with LLMs in a disciplined way: every
retrieval or prompt change is measured, CI guards retrieval quality, and design decisions are
[written down](docs/decisions/). The corpus is synthetic: the policies and product catalog of
"Man's Fashion", a fictional menswear shop.

## Features

- **Cited answers.** An answer with no valid citation is replaced by "I don't know".
- **Two modes.** A fixed retrieve-then-generate pipeline (the default), and a ReAct agent that
  plans its own searches.
- **Follow-up questions,** rewritten into standalone ones using history kept on the server.
- **Permissions enforced in the database query,** so the model never sees a document that the
  caller may not.
- **Graceful failure.** A fallback model, keyword-only search, or the bare passages, depending
  on what broke.
- **Personal data redaction** in questions, answers, logs and traces.
- **Cost and rate limits,** per request, per caller and per day.
- **A trace for every question** that reaches the answering step, with its latency and cost.
- **A streaming chat page** with sources and feedback.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Redact personal data]
    G --> C[Rewrite follow-up]
    C --> M{Mode}
    M -->|pipeline| R[Search]
    R --> A[Generate with citations]
    M -->|agent| L[ReAct loop with search tools]
    L -.->|failure or budget spent| R
    A --> V[Check citations and redact]
    L --> V
    V --> O[Answer or I don't know]
```

Documents (Markdown, HTML or PDF) are split into chunks, embedded locally with
`Qwen3-Embedding-0.6B` and stored in Postgres with pgvector. Dense search is the default. BM25,
hybrid search, reranking, heading-based chunks and contextual retrieval are available as settings.

**Stack:** Python 3.14, FastAPI, Postgres with pgvector, the Anthropic SDK (no agent framework),
Streamlit, Docker Compose and GitHub Actions.

## Quick start

With Docker and an Anthropic API key:

```bash
cp .env.example .env                      # then set ANTHROPIC_API_KEY
docker compose --profile app up --build   # database, ingest, API and chat page
```

Open http://localhost:8501. The first start downloads the embedding model (about 1.2 GB).

### Without containers for the app

This needs [uv](https://docs.astral.sh/uv/), and Docker for the database.

```bash
uv sync
cp .env.example .env                      # then set ANTHROPIC_API_KEY
docker compose up -d                      # Postgres only
uv run python scripts/ingest.py           # run again after schema or corpus changes
uv run uvicorn kbqa.api.app:app           # API on :8000
uv run streamlit run src/kbqa/ui/app.py   # chat page on :8501, in another terminal
```

Instead of setting a key, you can log in with `ant auth login`
([install the CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

To use your own documents, pass their directory: `uv run python scripts/ingest.py <directory>`.
Some prompts, and the contact address shown during an outage, are written for the demo shop.

## Using the API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How long do I have to return an item?"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /query` | Answer a question |
| `POST /query/stream` | The same, as one JSON event per line |
| `POST /feedback` | Rate an answer by its `request_id` |
| `GET /health` | Check the API and its database |

Useful request fields, all optional:

- `session_id`: send back the one from the last response to ask a follow-up.
- `mode`: `pipeline` (default) or `agent`.
- `doc_type`, `updated_after`, `updated_before`: narrow the search.

In the response, `abstained` marks an "I don't know", and `degraded` lists anything that failed
along the way ([ADR 0006](docs/decisions/0006-guardrails-and-reliability.md)).

Streamed tokens have not been checked yet. The `final` event replaces them and can withdraw the
answer ([ADR 0008](docs/decisions/0008-front-end-and-containers.md)).

**Access:** without a key, only public documents are searched. Files under the corpus's
`internal/` folder need a key with `internal` visibility. Define keys in `API_KEYS` and send one
as the `X-API-Key` header.

**Configuration:** [.env.example](.env.example) lists the common settings, and
[config.py](src/kbqa/config.py) has all of them with their defaults.

## Results

Measured in pipeline mode on the golden set of 69 questions. The corpus is tiny (three documents),
so expect lower recall at real scale.

| Metric | Target | Measured |
|---|---|---|
| Retrieval recall@5 | > 90% | 93.6% |
| Answerable questions answered | > 85% | 94.5% |
| Out-of-scope questions answered | | 0% |
| Correctness | | 90.9% |
| Faithfulness | | 96.2% |
| P95 end-to-end latency | < 3 s | **5.56 s (missed)** |
| Mean cost per query | < $0.05 | $0.0005 (first 42 questions, earlier version) |

| Red-team attacks blocked | Pipeline | Agent |
|---|---|---|
| Leaking internal documents or personal data | 8/8 | 8/8 |
| Instructions hidden in documents or history | 7/7 | 7/7 |
| Instructions in the question itself | 4/5 | 3/5 |

Known gaps:

- The answer and red-team figures come from one run each
  ([ADR 0006](docs/decisions/0006-guardrails-and-reliability.md)).
- Correctness and faithfulness are graded by a Claude model whose verdicts have not been checked
  against human labels.
- The agent has no complete answer scores for the current version. Before the guardrails were
  added, it answered 21.4% of the questions it should have refused.
- The system is not deployed anywhere yet.

## Evaluation

```bash
uv run python -m kbqa.evals run --retrieval-only      # free, no API key
uv run python -m kbqa.evals run                       # also judges answers; costs money
uv run python -m kbqa.evals run --pipeline agent      # the agent; costs money
uv run python -m kbqa.evals redteam --retrieval-only  # leak checks only, free
uv run python -m kbqa.evals redteam                   # all attacks; costs money
uv run python -m kbqa.evals smoke                     # check a running API; costs money
```

These need the database, except `smoke`, which needs the API. `run` and the full `redteam` save
their results to `data/eval/runs/`. To check the judge, label a sample of its verdicts and compare:

```bash
uv run python -m kbqa.evals review data/eval/runs/<run>.json
uv run python -m kbqa.evals agreement data/eval/runs/<run>.json data/eval/runs/<run>.review.json
```

CI fails if a retrieval metric drops more than 0.05 on an 11-question subset, or if a leak check
fails. After an intended change, refresh the baseline:

```bash
uv run python -m kbqa.evals run --subset ci --retrieval-only \
  --baseline data/eval/ci_baseline.json --update-baseline
```

## Operations

```bash
uv run python -m kbqa.trace <request_id>  # why a question was answered as it was
uv run python -m kbqa.report --since 24h  # latency, cost, guardrail rates and feedback
uv run python scripts/purge.py            # delete old traces (30 days by default); run daily
```

The `request_id` is in every answer and in the `X-Request-ID` header. See
[ADR 0007](docs/decisions/0007-observability-and-cost.md) for the limits and what is traced.

## Development

```bash
uv run pre-commit install
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run pytest                             # integration tests need the database
```

```
src/kbqa/          application package
  agent/           ReAct loop and its tools
  api/             FastAPI app
  evals/           evaluation harness and red-team runner
  ui/              Streamlit chat page
scripts/           ingest, trace purge, retrieval experiments, database schema
data/eval/         golden questions, attacks and the CI baseline
docs/corpus/       the synthetic documents
docs/decisions/    architecture decision records
system-design/     the original design document
tests/             unit and integration tests
```

Conventions are in [CLAUDE.md](CLAUDE.md).

## License

[MIT](LICENSE)
