# Phase 5 plan: conversation, grounding and "I don't know"

**Done when:** follow-up questions work, and out-of-scope questions are refused instead of
hallucinated.

## Where things stand

- Pipeline and agent are both single-turn. The eval stores `history` but neither sees it.
- The agent checks citations (`check_citations`). The pipeline relies on API citations, and
  accepts an answer that has none.
- Empty retrieval already returns `NO_ANSWER`. Weak retrieval does not, and a `low`
  confidence answer is returned like any other.
- Neither path shows the model `last_updated`, so it cannot prefer the newer source.
- The golden set has 5 follow-up and 6 out-of-scope cases: too few to measure a rate.

## Steps

Each step is one PR. Eval comes first, so that later steps have a number to move.

### 0. Baseline

- Run the full eval for `pipeline` and `agent` and record the answer metrics (costs money).
- Label a judge sample (`evals review`, then `agreement`). Conflict and abstention scores
  depend on the judge.

### 1. Eval cases and metrics

- Grow follow-ups to about 12: pronouns, ellipsis, topic switches, 3+ turns.
- Grow unanswerable cases to about 15, mostly near misses (a real product with a missing
  attribute, a policy topic the corpus never covers).
- Add a `conflict` category (see step 6).
- Report `false_answer_rate` (answered an unanswerable case) next to
  `false_abstention_rate` (refused an answerable one). Gaming one shows up in the other.
- Files: `evals/dataset.py`, `evals/runner.py`, `data/eval/golden.jsonl`.
- Refresh the CI baseline if the CI subset changes.

### 2. Citation verification

- Move `check_citations` to a shared module and apply the citation-required rule to both
  paths.
- Close a gap: an answer that *contains* `NO_ANSWER` skips the rule, even with other claims
  around it. Accept the exemption only for a pure refusal.
- Repair policy: the agent retries (as now); the pipeline abstains. Drop invalid citations,
  and abstain if none remain.
- Tests: no citations, unknown chunk, wrong quote, refusal plus extra claims.

### 3. Abstention

- Add `abstained: bool` to `AgentResult`, `Answer` and `QueryResponse`, so that callers
  stop matching strings.
- Try, one at a time, keeping only what moves the two rates:
  1. A sharper system prompt on partial answers: answer what is supported, name what is not.
  2. Treat agent confidence `low` as abstention.
  3. A minimum retrieval score. Plot scores for answerable and unanswerable cases first;
     the scales differ between dense, RRF and rerank, and they may not separate.

### 4. Follow-up rewriting

- New `condense.py`: `(history, question) -> standalone question`, using `small_model`.
  No history means no call. On failure, use the original question.
- Both paths run it before retrieval. The answer model gets the standalone question, not
  the history, so earlier answers cannot become evidence.
- The eval passes `case.history` to it and records the rewrite. CI stays retrieval-only and
  free, so it does not cover rewriting.
- Measure follow-up `evidence_recall` and correctness, plus added latency and cost.

### 5. Sessions

- Tables `sessions` and `turns` (role, content, standalone question, retrieved chunk ids)
  in `schema.sql`. Postgres, not the design doc's Redis (ADR 0001).
- `QueryRequest` takes an optional `session_id`; the response returns it. The server
  creates ids and owns history, so clients cannot inject turns.
- Unknown id: 404. Save a turn only after a successful answer.
- There is no authentication, so whoever holds an id can use that session. Note it for
  Phase 6.
- Tests: integration test for two turns and session isolation.

### 6. Conflicting sources

- Carry `last_updated` through `SearchHit`, the search SQL, the agent's tool output and the
  pipeline's search results.
- Prompt: if sources disagree, give both, say which is newer, and prefer it. Cite both.
- The corpus has no real conflict: section 19 of `policy.md` only narrates old values. Add
  a short superseded policy dated 2026-01-01, and map it to `doc_type=policy` in
  `loaders.py`.
- That document adds distractors to every query, so re-run retrieval metrics and refresh
  the baseline. Report the drop, if any.

### 7. History trimming

- Keep the last 4 turns verbatim. Summarize older ones with `small_model` only once history
  passes a character budget, and store the summary on the session.
- Only the rewriter reads history, so this stays small.
- Test with a long conversation that refers back to turn 1.

### 8. Wrap up

- ADR 0005: sessions, rewriting, abstention rule, conflict handling, and what was dropped.
- README results table, `.env.example` for new settings, tick `ROADMAP.md`.

## Targets (proposed)

| Metric | Target |
|---|---|
| `false_answer_rate` | at most 10% |
| `false_abstention_rate` | at most 15% (design doc: over 85% substantive answers) |
| Follow-up correctness | within 5 points of single-turn |
| Faithfulness | no lower than the step 0 baseline |

## Out of scope

Input guardrails, injection defenses, PII checks and retries (Phase 6). Long-term user
memory and streaming.
