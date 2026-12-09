# Knowledge Base Q&A System

A question-answering agent over a private document corpus. It retrieves relevant passages, synthesizes a grounded answer with source citations, and says "I don't know" when the evidence isn't there.

> **Status:** early planning. Nothing is implemented yet. See [ROADMAP.md](ROADMAP.md) for the plan.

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
├── README.md
├── ROADMAP.md
└── system-design/
    └── Knowledge Base Q&A System.pdf   # original design document
```

More directories (source, tests, eval data, docs) will appear as the roadmap progresses.

## Getting started

Not available yet. Setup instructions will be added in Phase 0.

## Documentation

- [ROADMAP.md](ROADMAP.md): phased plan with task checklists
- [system-design/](system-design/): the system design document this project follows

## License

[MIT](LICENSE)
