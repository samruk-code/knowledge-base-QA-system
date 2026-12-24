# ADR 0007: Observability and cost control

- **Status:** Accepted

## Decisions

- **Traces live in Postgres** (`requests.spans`), not Langfuse, Phoenix or OpenTelemetry. No
  new service, and `python -m kbqa.trace <request_id>` answers why a question was answered as
  it was. There is no trace UI. The spans are flat records that could be exported later.
- **The current trace is a context variable,** so that retrieval and model calls record
  themselves without passing it down.
- **Everything stored or logged is redacted.** Traces can describe internal documents, so they
  have no HTTP endpoint and are deleted after 30 days (`scripts/purge.py`, run it daily).
- **A trace write never fails a request.** It uses its own connection, so that a failed
  request leaves a trace too. With the database down, the log line is the only record.
- **The cost cap is checked before each model call** (`MAX_REQUEST_COST_USD`), so a request
  can end somewhat above it. At the cap the passages are returned instead of an answer.
- **Rate limits are in process:** per key, or per address without one, plus a cap on wrong
  keys and on concurrent questions. Each process counts for itself, and behind a proxy the
  client address needs trusted-header handling (Phase 8).
- **Prompt caching covers only the agent's tools and system prompt.** Automatic caching of the
  whole conversation wrote each question's search results to the cache at 1.25 times the input
  price, and 63 of 69 questions take two turns, so nothing read them.
- **The metrics view is a command-line report** (`python -m kbqa.report`).

## Dropped

- **A query embedding cache.** After the first request, retrieval takes about 40 ms of a
  multi-second request.
- **An answer cache.** It would have to be keyed on visibility, filters, history and corpus
  version, and without traffic there is no hit rate to justify the risk of a leak.

## Results

- A trace write takes 14 ms at P50 and 23 ms at P95 on a laptop, against a target of 20 ms.
- On a live repeat request, both agent calls read the tools and system prompt from the cache.
  The effect on cost across the eval set is not measured: the API credit ran out.
