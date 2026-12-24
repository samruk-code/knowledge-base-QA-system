# ADR 0005: Conversation, grounding and abstention

- **Status:** Accepted (answer metrics not yet measured)
- **Date:** 2026-12-24

## Decision

- **Follow-ups are rewritten** into standalone questions by the small model. Only the rewriter
  (and the summarizer) reads history. The answering model gets the standalone question, so an
  earlier answer cannot stand in for a source.
- **Sessions live in Postgres** (`sessions`, `turns`), not the design doc's Redis (ADR 0001).
  The server creates ids and owns the history, so clients cannot inject turns.
- **History is trimmed** to the last 4 exchanges plus a summary, once it passes 4000 characters.
- **No citation, no answer.** Both paths return the "I don't know" sentence when no citation
  holds up. Only the bare sentence counts as a refusal; added claims need a source.
- **Conflicts are shown to the model** by giving it each source's `last_updated`. The prompt
  asks it to report both and rely on the newer one.
- **A superseded policy is in the corpus** (`policy_2026-01-01.md`) so that there is a real
  conflict to test.

## Dropped

- **A minimum retrieval score.** Top dense scores for out-of-scope questions (0.13 to 0.62)
  overlap those for answerable ones (0.22 to 0.78). Any useful threshold refuses real questions.
- **Treating `low` confidence as abstention** is behind `ABSTAIN_ON_LOW_CONFIDENCE`, off until
  an eval shows it helps.

## Consequences

- The old policy competes with the current one. On the 36 original questions with evidence,
  recall@5 fell from 96.6% to 94.3% (one question, `s01`). On the CI subset it fell from
  1.000 to 0.889, and the baseline was lowered to match.
- A correct answer that the model fails to cite is now withheld.
- Each follow-up costs an extra model call.
- Sessions have no owner and never expire. Anyone holding an id can continue it (Phase 6).
- The CI gate is retrieval-only, so it covers neither rewriting nor abstention.
