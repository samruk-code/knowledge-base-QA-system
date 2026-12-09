# ADR 0002: Corpus choice

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

The system needs a document corpus to ingest, query and evaluate. This is a personal
project to master RAG, not a product with real users or data. The options were real
documents (for example the Python docs, or my own writing) or an invented corpus.

## Decision

Use an AI-generated, synthetic corpus for a fictional menswear retailer, "Man's Fashion",
stored in `docs/corpus/`:

- `policy.md`: store policies (shipping, returns, warranty, rewards, privacy and more),
  about 2,900 words in 19 sections.
- `product_descriptions.md`: product catalog descriptions, about 2,700 words across 14
  sections, including a fit comparison and discontinued items.

## Rationale

- **Known ground truth.** I wrote the facts, so the golden Q&A set (Phase 2) has exact
  expected answers and source sections, with no ambiguity about what the "right" answer is.
- **Planted difficulty.** The corpus can contain what the eval needs: exact-term lookups
  (prices, day counts, SKUs), multi-document questions (policy plus product), and
  out-of-scope questions with no answer. `policy.md` is dated 2026-12-09 and states that it
  supersedes the 2026-01-01 policy. Section 19 lists the changes, which supports the
  conflicting and outdated source handling in Phase 5.
- **No risk.** There is no PII, licensing or confidentiality concern, so the repo and the
  demo can be public.
- **Model-neutral.** A fictional company is unlikely to be memorized by an LLM, so correct
  answers must come from retrieval, not parametric knowledge.
- **Realistic shape.** Policies and catalog text resemble a real customer-support knowledge
  base, the use case the system design targets.

## Consequences

- The corpus is small (about 5,600 words), so retrieval will be easier than at real scale,
  and recall numbers will look optimistic. I will document this limit when publishing
  results.
- LLM-written text can be uniform in style, which makes retrieval easier than messy real
  documents. Real data (for example PDF and HTML loaders) can be added later as a stress test.
- If the corpus changes, the golden set must be revalidated against it.
