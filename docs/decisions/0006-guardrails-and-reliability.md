# ADR 0006: Guardrails and reliability

- **Status:** Accepted
- **Date:** 2026-12-24

## Failure behavior

| Failure | Behavior | `degraded` |
|---|---|---|
| Database down or too slow | 503 with `Retry-After` | |
| Embedding model fails | BM25 only | `keyword_search_only` |
| Reranker fails | Search order | `unranked_results` |
| Primary model: timeout, 429, 5xx | SDK retry, then the fallback model | `fallback_model` |
| Both models fail | 200 with the top passages and a contact address | `no_generation` |
| Agent loop fails or runs out of budget | The pipeline answers | `agent_fallback` |
| Small model fails (rewrite, summary, scope) | Carry on without it | |
| Model refuses or is cut off; API rejects our request | 502 | |
| Nothing retrieved, or no valid citation | "I don't know" | |

## Decisions

- **The fallback is another Claude model,** not another provider as the design doc suggests. A
  second provider needs its own citation and tool-use code, against ADR 0001, and its own eval.
- **The agent falls back to the pipeline,** not to a second model in the same loop: thinking
  blocks belong to the model that wrote them, and the pipeline already has a model fallback.
- **One breaker per model,** in process. Only timeouts, connection errors, 408, 429 and 5xx
  count. Several API processes would each learn of an outage on their own.
- **Retries are the SDK's.** Connecting to the database is tried twice. The embedder runs in
  process and is not retried.
- **Auth is static API keys** (`API_KEYS`). No key means public documents. Sessions belong to
  the key that started them.
- **Internal documents are those under `internal/`,** so that a new file cannot be forgotten
  in a list.
- **PII detection is regular expressions** for emails, phone numbers, card numbers and US
  social security numbers, applied to the question before anything reads it, and to the
  answer, citations and agent logs. The store's own contacts are allowed.
- **The scope check is off** (`SCOPE_CHECK`) until an eval shows that it helps.

## Limits

- Regexes miss names, street addresses and phone numbers written without separators.
- Anonymous callers share one principal, so among them a session id is the only secret.
- There are no rate limits, so keys can be guessed at (Phase 7). Use long random keys.
- With the API down, a follow-up also waits for the rewrite call to time out before the
  passages are returned.
- The red-team set is small and fixed. Passing it does not show that injection is impossible.

## Results
