# Phase 7 plan: observability and cost control

**Done when:** you can open a trace for any query and see why it answered the way it did.

Starts after Phase 6 is finished and merged: it builds on `service.respond`, `Principal` and
`degraded`.

## Where things stand

- Logs are plain text with no request ID, so lines from concurrent requests cannot be joined.
- The agent records its steps but only logs them. The pipeline records none.
- The API returns token counts. Latency and cost are computed only by the eval.
- `Usage` counts input and output tokens, not cache reads or writes.
- Only the contextualizer uses prompt caching.
- The agent has iteration, token and time budgets. Nothing caps a whole request (rewrite, scope
  check, agent, fallback), and there are no rate limits.
- Baseline pipeline, 69 cases on a laptop: P50 2.9 s, **P95 5.6 s** against a 3 s target,
  $0.0006 per query against $0.05. Latency is the problem, not cost.

## Steps

Each step is one PR.

### 1. Request IDs and structured logs

- Middleware creates a request ID, keeps it in a `contextvars` variable, returns it as
  `X-Request-ID` and in `QueryResponse`. The server always creates its own.
- JSON log lines carrying the ID, with `redact` applied to messages and tracebacks in one
  place.
- Files: new `observability.py`, `api/app.py`.

### 2. Traces

- A `Trace` collects timed spans: rewrite, scope check, each retrieval (chunk ids and
  scores), each model call (model, tokens, stop reason), citation problems, guardrail events,
  fallbacks and the outcome. `respond` passes it down and replaces the agent's `steps` list.
- Store one row per request in a `requests` table: ID, principal, session, mode, redacted
  question and answer, `degraded`, abstained, latency, tokens, cost, iterations, tool calls,
  config (commit, models, prompt hashes) and the spans as JSON.
- Failed requests (502, 503) are recorded too. A failed trace write is logged and never fails
  the request. With the database down, the log line is the only record.
- `python -m kbqa.trace <request_id>` prints it as a readable timeline.
- Delete rows older than 30 days (`scripts/purge.py`). Traces can describe internal
  documents, so there is no HTTP endpoint for them.
- Tests: one trace for each path, including fallback, abstention, block and failure.

### 3. Cost accounting and per-request cap

- Add cache read and write tokens to `Usage`, and their prices to the price table. Move the
  table out of `evals/metrics.py`, because the API needs it now.
- `MAX_REQUEST_COST_USD`, checked before each model call. When it is reached, skip the
  optional calls and give the passages only, with `degraded: cost_cap`.
- An unknown model has no price: fail at startup rather than count it as free.

### 4. Rate limiting

- In-process token bucket per principal, and per client address for anonymous callers.
  429 with `Retry-After`.
- Count failed API keys by address, which closes the key-guessing gap in ADR 0006.
- Cap concurrent requests: the local models are shared behind a lock, so they queue.
- Limit: each process counts for itself, and behind a proxy the client address needs
  trusted-header handling (Phase 8).

### 5. Metrics view and feedback

- `python -m kbqa.metrics --since 24h`: P50/P95 latency by stage and mode, cost per query,
  abstention, `degraded` and guardrail rates, tool calls and feedback. SQL over `requests`;
  a web view can wait for the Phase 8 UI.
- `POST /feedback` with `request_id`, `up` or `down`, and an optional comment (redacted,
  length-limited). Only the principal that made the request may rate it; otherwise 404.

### 6. Latency and caching

Do this last, so the traces say where the time goes. Make one change at a time and keep it
only if it moves a number.

- Prompt caching on the agent loop. It resends the system prompt, tools and history on every
  iteration, and the minimum for Sonnet 5.6 and Haiku 5.5 is 512 tokens. Measure cost and
  latency with the eval, checking that cache reads are above zero.
- The pipeline's stable prefix is only a short system prompt, so do not expect a gain there.
- Query embedding cache (in-process LRU): only if embedding is a visible share of latency.
- No answer cache for now. It would have to be keyed on visibility, filters, history and
  corpus version, and without real traffic there is no hit rate to justify the leak risk.

### 7. Wrap up

ADR 0007, `.env.example`, README, rerun the evals, tick `ROADMAP.md`.

## Targets

| Metric | Target |
|---|---|
| Requests with a trace (database up) | 100% |
| Added P95 latency from tracing | under 20 ms |
| Cost per query | under $0.05, enforced by the cap |
| Pipeline P95 latency | under 3 s, or a written explanation from the traces |
| Faithfulness and correctness | no worse than after Phase 6 |

## Decisions to confirm

1. **Traces go in Postgres, not Langfuse, Phoenix or OpenTelemetry.** No new service or
   dependency, and it meets the "done when". The cost: no trace UI. Spans are kept in a shape
   that could be exported later. Choose Langfuse or Phoenix instead if showing a standard
   tool matters for the portfolio.
2. **Metrics are a command-line report,** not a dashboard.

## Out of scope

Alerting, a web dashboard, scoring the faithfulness of live traffic, and shared rate limits
across processes (Redis).
