# Retrieval eval results

Run: 2026-12-09 11:39:25 UTC · 32 queries (26 positive / 6 negative) · real pgvector + BAAI/bge-base-en-v1.5 · no LLM

Params: `rag_strategy=naive rag` · `chunk_strategy=clause-level chunk` · `top_k=5` · `similarity_threshold=0.55` · `embedding_model=BAAI/bge-base-en-v1.5` · `n_chunks=47` · `ranking_depth=10` · `dataset=evals/retrieval.jsonl` · `dataset_hash=bc7a7a813b74` · `git_sha=61af02f`

Relevance is clause-level (gold `2.1` matches `2.1(b)`; never the reverse). `k` counts ranked chunks; relevant clauses are de-duplicated before counting, so one clause split into several chunks cannot inflate precision/recall. Metrics are macro-averaged over positive queries with the similarity gate applied.

## At production setting (top_k=5, threshold=0.55)

| Metric | @1 | @3 | @5 |
|---|---|---|---|
| hit | 0.577 | 0.731 | 0.731 |
| precision | 0.577 | 0.295 | 0.208 |
| recall | 0.500 | 0.692 | 0.712 |

| Gate / ranking | Value |
|---|---|
| MRR | 0.635 |
| false_fallback_rate (positives gated out) | 0.231 |
| false_answer_rate (negatives passing gate) | 0.167 |
| mean top-1 score, positives | 0.652 |
| mean top-1 score, negatives | 0.467 |

## Threshold sweep (top_k=5)

| threshold | hit@5 | precision@5 | recall@5 | MRR | false_fallback | false_answer |
|---|---|---|---|---|---|---|
| 0.450 | 0.923 | 0.246 | 0.904 | 0.808 | 0.038 | 0.500 |
| 0.475 | 0.923 | 0.246 | 0.904 | 0.808 | 0.038 | 0.500 |
| 0.500 | 0.846 | 0.231 | 0.827 | 0.731 | 0.115 | 0.500 |
| 0.525 | 0.769 | 0.215 | 0.750 | 0.673 | 0.154 | 0.500 |
| 0.550 | 0.731 | 0.208 | 0.712 | 0.635 | 0.231 | 0.167 |
| 0.575 | 0.692 | 0.200 | 0.673 | 0.596 | 0.269 | 0.167 |
| 0.600 | 0.692 | 0.200 | 0.673 | 0.596 | 0.269 | 0.000 |
| 0.625 | 0.615 | 0.177 | 0.577 | 0.545 | 0.346 | 0.000 |
| 0.650 | 0.538 | 0.154 | 0.481 | 0.487 | 0.423 | 0.000 |
| 0.675 | 0.385 | 0.115 | 0.346 | 0.359 | 0.577 | 0.000 |
| 0.700 | 0.308 | 0.085 | 0.269 | 0.282 | 0.692 | 0.000 |

Objective: false_answer_rate <= 0.00, then minimise false_fallback_rate (ties -> higher threshold). Recommended threshold at top_k=5: **0.600** (false_fallback=0.269, false_answer=0.000); current setting 0.55. Not applied automatically.

## top_k sweep (threshold=0.55)

| top_k | hit | precision | recall | MRR |
|---|---|---|---|---|
| 1 | 0.577 | 0.577 | 0.500 | 0.577 |
| 3 | 0.731 | 0.295 | 0.692 | 0.635 |
| 5 | 0.731 | 0.208 | 0.712 | 0.635 |
| 10 | 0.769 | 0.112 | 0.750 | 0.638 |

## Misses

- `r-p07` miss — gold ['2.1(c)']; top-3: 2.1(c)(0.50), 7(a)(0.48), 6.1(a)(0.47)
- `r-p08` miss — gold ['2.1(d)']; top-3: 2.1(d)(0.51), 2.1(f)(0.51), 7(a)(0.50)
- `r-p09` miss — gold ['2.1(e)']; top-3: 2.1(e)(0.49), 2.1(f)(0.49), 6.1(0.47)
- `r-p10` miss — gold ['2.1(f)']; top-3: 2.1(f)(0.54), 2.1(0.49), 2.1(g)(0.48)
- `r-p11` miss — gold ['2.1(h)']; top-3: 2.1(g)(0.42), 7(a)(0.42), 4.3(0.40)
- `r-p13` miss — gold ['2.1(k)']; top-3: 6.1(c)(0.53), 2.1(k)(0.52), 6.1(b)(0.51)
- `r-p20` miss — gold ['6.2']; top-3: 7(a)(0.68), 6.1(a)(0.66), 6.1(0.65)
- `r-n06` negative passed the gate — top-3: 4.2(0.58), 2.6(0.58), 2.2(0.57)
