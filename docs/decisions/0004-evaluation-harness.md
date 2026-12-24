# ADR 0004: Evaluation harness

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Later phases change retrieval and prompts, and each change has to move a number. The corpus
is two files, so "did it retrieve the right document" would be close to 100% whatever we do.

## Decision

- **Ground truth is a quote, not a document or chunk id.** Each golden case lists verbatim
  evidence quotes (200 characters at most, the chunk overlap). A chunk counts if it contains
  one. This survives re-chunking, so Phase 3 experiments stay comparable.
- **Own metrics, not RAGAS.** recall@k and MRR are a few lines, and RAGAS would add a
  framework (see ADR 0001).
- **LLM judge with three binary verdicts:** faithful, relevant, correct. Binary is easy to
  hand-check. Abstention is checked in code against the exact "I don't know" sentence.
- **Errors are not wrong answers.** API failures are recorded per case, left out of the
  answer metrics, and fail the run.
- **The CI gate covers retrieval only**, on 11 cases, with an allowed drop of 0.05. It is
  deterministic and needs no secret or spend.

## Consequences

- A change that only affects generation (prompt, model) is **not** blocked by CI. Run the
  full eval by hand for those. Gating answers in CI needs an API key secret, costs money on
  each push, and needs a threshold wide enough for judge noise.
- On the CI subset, one question losing one of its two quotes moves recall by about 0.05,
  so the threshold is tight on purpose.
- Follow-up cases carry their history, but the pipeline is single-turn until Phase 5, so
  they are expected to do badly.
- To save cost, answers use `claude-haiku-5-5` and the judge uses `claude-sonnet-5-6`
  (`LLM_MODEL`, `JUDGE_MODEL`). The judge is kept stronger than the model it grades. Its
  verdicts are unvalidated until a person labels a sample.
- A quote split differently by a new chunker can count as a miss even if the answer is
  still reachable from two chunks.
