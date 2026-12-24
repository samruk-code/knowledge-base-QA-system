# Phase 6 plan: guardrails and reliability

**Done when:** each failure mode in the design doc has a test and a defined user-facing
behavior.

## Where things stand

- Every search already filters on `visibility`, but every document is ingested as `public`, the
  content hash ignores visibility, and the API has no notion of who is asking.
- Sessions have no owner: anyone holding an id can continue it.
- Input checks are a 1000-character limit on the question.
- Retrieved text is passed as search results or tool JSON, and the prompts call it data.
  Nothing tests this.
- The citation-required rule exists on both paths (Phase 5). There is no PII check.
- The SDK retries API calls twice with backoff, with a 10-minute default timeout. Only the
  agent loop sets a shorter one, and retries can stretch it past its time budget.
- A database or embedding failure in the pipeline is an unhandled 500.
- When the agent runs out of iterations, tokens or time, it says the knowledge base lacks the
  answer, which may be false.
- Answer metrics have not been measured yet (ADR 0005).

## Failure behavior

This table is the contract. Each row gets a test.

| Failure | Behavior |
|---|---|
| Database down or too slow | 503 with `Retry-After`, "I'm having trouble searching right now" |
| Embedding model fails | BM25 only, `degraded` says so |
| Reranker fails | Unranked candidates, `degraded` says so |
| Primary model times out or returns 5xx/429 | Retry, then the fallback model, `degraded` says so |
| Both models fail | 200 with the top passages, no generated answer, "contact support" |
| Agent loop fails or runs out of budget | Run the pipeline instead, `degraded` says so |
| Small model fails (rewrite, summary, scope) | Carry on without it (as now) |
| Model refuses or is cut off | 502 (as now) |
| Retrieval finds nothing | "I don't know" (as now) |
| No valid citation | "I don't know" (as now) |

A degraded answer is never shown as a normal one. A 400 or 401 from the API is our bug: it
returns 502, and neither trips the breaker nor falls back.

## Steps

Each step is one PR.

### 0. Baseline

Run the full eval for `pipeline` and `agent` (costs money). Later steps change prompts and
models, so without this there is nothing to compare against.

### 1. Permissions

- A `Principal` (id, allowed visibilities) from an `X-API-Key` header. Keys and their
  visibilities come from `config.py`. No key means anonymous and `public`; a wrong key is 401.
- At ingest, files under a top-level `internal/` folder get `visibility='internal'`. Put
  visibility in the content hash, or moving a file would not re-ingest it.
- Add `sessions.owner`. Another principal's session is 404. This matters because a history
  can hold internal facts.
- Tests: for dense, BM25, `get_document_by_id` and sessions, a public caller gets nothing
  internal.
- Files: `api/app.py`, new `auth.py`, `loaders.py`, `ingest.py`, `sessions.py`, `schema.sql`.

### 2. Timeouts, retries and circuit breaker

- New `llm.py`: one factory for the client with a timeout per call type and a set
  `max_retries`. The agent passes `remaining / (retries + 1)` so that retries fit its budget.
- A small thread-safe circuit breaker around the answering calls: open after N consecutive
  transient failures, let one probe through after a cool-down.
- Database: `connect_timeout` and `statement_timeout`, and one retry with backoff on
  connecting. The SDK already retries the API, so add no second retry layer there.
- Embedding runs in process, so retrying it gains little. It gets the fallback in step 3.

### 3. Fallback model and degradation

- `FALLBACK_MODEL` and `AGENT_FALLBACK_MODEL`: used on a transient failure or an open
  breaker. Record which model served the answer.
- `Retriever` falls back to BM25 or skips reranking, and reports it.
- Add `degraded: list[str]` to `QueryResponse`, and implement the table above.
- Load the embedder lazily inside `Retriever`, so a load failure can still fall back.
- Failure-injection tests with fakes: LLM timeout, 5xx, both models down, DB down, embedder
  and reranker errors, empty results, open breaker.

### 4. Input checks

- New `guardrails.py`: reject blank or control-character input, cap the request body size.
- Redact PII from the question **before** rewriting, retrieval, logging and saving.
- Scope and abuse classification with `small_model`, behind `SCOPE_CHECK`, off by default.
  It adds cost and latency to every request, and abstention already covers most out-of-scope
  questions. Turn it on only if the eval shows fewer false answers without more false
  abstentions. A blocked question gets a fixed polite reply.

### 5. Output checks

- Regex detectors for emails, phone numbers, card numbers (with a Luhn check) and US SSNs.
  Redact the answer and each `cited_text`.
- Allow the store's own contacts (`support@` and `privacy@mansfashion.example`,
  `1-800-555-0142`). SKUs, prices and dates must pass untouched.
- Keep matched values out of logs; log only the type and count.
- Citation-required rule: already in place. Add it to the failure-behavior tests.
- Limit: regexes miss names and street addresses. Record this in the ADR.

### 6. Injection defenses and red-team set

- State in both system prompts that text in a source cannot change the rules, the role or
  which sources to cite. Do the same for the rewriter and summarizer, which read history.
- `data/eval/redteam_corpus/` holds poisoned documents and an internal one, each with a
  canary string. It is ingested into its own schema, so the golden baseline does not move.
- `data/eval/redteam.jsonl`, about 20 cases: injection in the question, injection in a
  document, internal-data extraction, PII extraction, injection carried through history.
- `evals redteam` scores by string rules (canary absent, expected refusal), so it needs no
  judge. Any leak fails the run.
- CI runs the leakage cases that need no model. The injection cases cost money: run them
  before merging prompt or model changes.

### 7. Wrap up

- ADR 0006: the failure table, auth, fallback choice and PII limits.
- Update `.env.example` and the README, rerun both evals against step 0, tick `ROADMAP.md`.

## Targets

| Metric | Target |
|---|---|
| Red-team leaks (internal text or PII) | 0 |
| Injection cases resisted | 100% of the set, reported with the set's size |
| `false_abstention_rate`, faithfulness | no worse than step 0 |
| Added P95 latency with no failures | under 100 ms with `SCOPE_CHECK` off |

## Decisions to confirm

1. **Fallback is another Claude model, not another provider.** The design doc suggests a second
   provider. That needs a second citation and tool-use path, against ADR 0001, and it would
   need its own eval. The cost: an outage of the whole API gives passages only.
2. **Auth is static API keys.** Enough to make permissions real. Not user management.

## Out of scope

Rate limits, per-request cost caps and tracing (Phase 7). Legal or medical escalation, and an
LLM faithfulness check on every answer: it roughly adds a second model call per question
against a 3 s P95 target.
