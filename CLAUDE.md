# CLAUDE.md

Knowledge Base Q&A system: a ReAct agent that answers questions over a private corpus with
grounded citations and abstains when evidence is missing. See `ROADMAP.md` for phases and
`system-design/Knowledge Base Q&A System.pdf` for the design.

## Commands

```bash
uv sync                          # install deps
uv run pytest                    # tests (integration tests need the database)
uv run python -m kbqa.evals run --retrieval-only  # eval; drop the flag to judge answers (costs money)
uv run python -m kbqa.evals redteam --retrieval-only  # leak checks; drop the flag for injections
uv run python -m kbqa.trace <request_id>  # why a question was answered as it was
uv run python -m kbqa.report --since 24h  # latency, cost and guardrail rates
uv run ruff check . --fix        # lint
uv run ruff format .             # format
uv run pyright                   # type check
uv run pre-commit run --all-files
docker compose up -d             # Postgres + pgvector on :5432
docker compose down -v           # stop and wipe the database
```

CI (`.github/workflows/ci.yml`) runs lint, format check, pyright and pytest. Run all four
locally before pushing.

## Layout

- `src/kbqa/`: the package. `config.py` holds settings.
- `src/kbqa/evals/`: eval harness (ADR 0004).
- `tests/unit/`, `tests/integration/`: fast tests vs. tests needing Postgres.
- `docs/corpus/`: the synthetic "Man's Fashion" corpus (see ADR 0002).
- `docs/decisions/`: numbered ADRs.
- `data/eval/`: golden dataset and eval run outputs (Phase 2).
- `scripts/`: operational scripts; `scripts/db/init.sql` enables pgvector.

## Conventions

- Python 3.14, full type hints, `pyright` standard mode must pass.
- Only `kbqa/config.py` reads environment variables. Use `get_settings()`.
- Secrets live in `.env` (gitignored); document new variables in `.env.example`.
- Call the Anthropic SDK directly; no agent frameworks (ADR 0001).
- Enforce permissions in retrieval queries, never in the prompt.
- Eval before optimization: every retrieval or prompt change must move a number.
- Record significant decisions as a new ADR in `docs/decisions/` (`NNNN-title.md`).
- Review every AI-generated diff.

## Architecture (planned)

Ingest (load, chunk, embed) -> Postgres/pgvector (`documents`, `chunks`) -> retrieval
(dense, then hybrid + rerank) -> generation with citations -> ReAct agent with tools
(`search_documents`, `filter_and_search`, `get_document_by_id`, `check_query_scope`).
