# CLAUDE.md

Knowledge Base Q&A system: a ReAct agent that answers questions over a private corpus with
grounded citations and abstains when evidence is missing. See `ROADMAP.md` for phases and
`system-design/Knowledge Base Q&A System.pdf` for the design.

## Commands

```bash
uv run pytest                    # tests (integration tests need the database)
uv run python -m kbqa.evals run --retrieval-only  # eval; drop the flag to judge answers (costs money)
uv run python -m kbqa.evals redteam --retrieval-only  # leak checks; drop the flag for injections
uv run python -m kbqa.trace <request_id>  # why a question was answered as it was
uv run python -m kbqa.report --since 24h  # latency, cost and guardrail rates
docker compose --profile app up --build  # also ingest, API on :8000, chat page on :8501
uv run streamlit run src/kbqa/ui/app.py  # chat page alone; needs the API running
```

CI (`.github/workflows/ci.yml`) runs lint, format check, pyright and pytest. Run all four
locally before pushing.

## Conventions

- Python 3.14, full type hints, `pyright` standard mode must pass.
- Only `kbqa/config.py` reads environment variables. Use `get_settings()`.
- Secrets live in `.env` (gitignored); document new variables in `.env.example`.
- Call the Anthropic SDK directly; no agent frameworks (ADR 0001).
- Enforce permissions in retrieval queries, never in the prompt.
- Eval before optimization: every retrieval or prompt change must move a number.
- Record significant decisions as a new ADR in `docs/decisions/` (`NNNN-title.md`).
- Review every AI-generated diff.
- When you run `cat`, send the output to a file and show only the lines that matter.
