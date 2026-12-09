# Answer eval results

Run: 2026-12-09 11:54:04 UTC · judge `deepseek-chat` (prompt v1, temperature 0.0) · the judge is the same model family as the answerer, so expect some self-preference bias — read scores together with the calibration table.

## Judge calibration

Judge vs human faithfulness on 11 hand-labeled answers (judge errors: 0): exact 0.909 · within ±1 1 · pass/fail (>= 4) 1 · unfaithful answers caught 1

| id | human | judge | judge reason |
|---|---|---|---|
| cal-01 | 5 | 5 | The answer's claim that damaged-on-delivery items may be returned/refunded is directly supported by Clause 2.1(b). |
| cal-02 | 5 | 5 | The answer's claim that the seller bears forward and return shipping for a wrong item is directly supported by Clause 7(a). |
| cal-03 | 5 | 5 | The answer accurately restates Clause 2.5's five-calendar-day requirement and the Shopee-designated location condition. |
| cal-04 | 5 | 5 | The answer accurately reflects Clause 2.2 that applications must be submitted via the mobile app, and correctly notes the website is not listed. |
| cal-05 | 5 | 5 | The answer accurately reflects Clause 6.1(c) that health and beauty products must be unopened and in original packaging, so an opened lipstick would not qualify. |
| cal-06 | 5 | 5 | All three fallback options (ShopeePay, default bank account, Shopee vouchers) are directly supported by Clause 8.1. |
| cal-07 | 4 | 5 | The answer's claims that Shopee encourages communication and that buyers should contact the seller directly are directly supported by Clause 9.1. |
| cal-08 | 2 | 2 | The return eligibility is supported by §2.1(b), but the 30-day window and 24-hour refund claims are not in the excerpts. |
| cal-09 | 1 | 1 | The answer contradicts the excerpt: it says the buyer pays, but the policy states the seller bears the return shipping fee; the 10% restocking fee is unsupported. |
| cal-10 | 1 | 1 | The answer says washed clothes can be returned, but the excerpt requires items to be unwashed and unworn. |
| cal-11 | 3 | 3 | The refund/return ground is supported, but the claim that a police report is required before Shopee reviews the case is not in the excerpts. |

## Results

Params: `rag_strategy=naive rag` · `chunk_strategy=clause-level chunk` · `top_k=5` · `similarity_threshold=0.55` · `embedding_model=BAAI/bge-base-en-v1.5` · `answer_model=deepseek-chat` · `judge_model=deepseek-chat` · `judge_prompt_version=v1` · `dataset_hash=f6d7fdb46fef` · `git_sha=61af02f` · `judge_pass_fail_agreement=1`

| Metric | Value |
|---|---|
| n_positive | 26 |
| n_negative | 6 |
| routing_accuracy | 1.000 |
| positives_routed_policy_qa | 0.692 |
| judged | 18 |
| judge_errors | 0 |
| false_fallback_rate | 0.000 |
| citation_present | 1.000 |
| citation_validity | 1.000 |
| gold_cited | 0.944 |
| negative_safe_rate | 1.000 |
| correct_fallback_rate (policy-routed negatives) | 1.000 |
| mean_faithfulness | 5 |
| pass_faithfulness | 1.000 |
| mean_answer_relevance | 4.833 |
| pass_answer_relevance | 1.000 |
| mean_context_relevance | 4.778 |
| pass_context_relevance | 1.000 |

## Flags

- none
