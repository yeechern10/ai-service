# Decision Log

Newest first. Each entry: what was decided, why, and what it rules out. Record a new entry instead of editing an old one; mark superseded entries with `Superseded by D-NNN`.

---

## D-026 · 2026-12-14 · Rewrite + rerank without HyDE is cheaper but worse; default unchanged
- **Decision:** the default stays combined rewrite+HyDE with no reranker (D-022, D-025). Tested whether dropping HyDE (cheaper, faster) and adding a cross-encoder could match it.
- **Evidence (`run_rewrite_eval.py`, git `5544c09`, k=5, t=0.55, 3 repeats, 37 positives / 36 negatives; report `docs/rewrite-rerank-eval.md`):**

  | Setup | hit@5 pooled | FF | FA | single-turn hit@5 / MRR | multi-turn hit@5 / MRR |
  |---|---|---|---|---|---|
  | raw text | 0.595 | 0.351 | 0.417 | 0.731 / 0.635 | 0.273 / 0.227 |
  | rewrite | 0.676 | 0.198 | 0.278 | 0.731 / 0.635 | 0.545 / 0.480 |
  | rewrite + bge | 0.631 | 0.189 | 0.241 | 0.654 / 0.590 | 0.576 / 0.530 |
  | rewrite + MiniLM | 0.622 | 0.198 | 0.241 | 0.692 / 0.621 | 0.455 / 0.343 |
  | **combined rewrite+HyDE (default)** | **0.811** | **0.054** | 0.287 | **0.833 / 0.698** | **0.758 / 0.622** |

  The default scored 0.865 pooled hit@5 in the D-025 run and 0.811 here, so LLM run-to-run variance is about 0.05; the 0.13-0.19 gap to the no-HyDE setups is well outside it.
- **Cost and latency saved by dropping HyDE (one LLM call either way, a shorter prompt and no passage in the output):**

  | | rewrite only | combined | saved |
  |---|---|---|---|
  | est. cost per eval file (single-turn, 32 queries) | $0.00258 | $0.00494 | 48% (about $0.00007 per query) |
  | multi-turn (17) | $0.00156 | $0.00276 | 43% |
  | negatives (24) | $0.00197 | $0.00364 | 46% |
  | rewrite call latency | about 350 ms | about 1050 ms | about 700 ms |

  Costs use the script's estimate ($0.28 / $0.42 per 1M tokens). Reranking adds no LLM cost but adds CPU time: the report does not break out retrieval time, but the earlier no-LLM run suggests about 0.75 s per query for MiniLM and about 4.6 s for bge, so bge more than cancels the 0.7 s saved.
- **Why:** rerank on top of rewrite-only did not help: hit@5 fell from 0.676 to 0.631 (bge) / 0.622 (MiniLM), as in D-025. The only gains were false-answer (0.278 to 0.241) and negatives-file false-answer (0.375 to 0.319). Neither makes up for 0.19 more false fallbacks than the default (0.054).
- **Rules out:** dropping HyDE to save about $0.00007 and 0.7 s per policy question, with or without a reranker. Revisit only if cost matters more than answer rate, and then use rewrite only (no reranker).

---

## D-025 · 2026-12-13 · Cross-encoder rerank does not help; stays opt-in and off (`RERANK_MODEL=""`)
- **Decision:** keep `rag/rerank.py` and the `rerank_model` / `rerank_candidates` settings (default off, 20 candidates), but don't enable it. The gate is unchanged: `score` stays the bi-encoder cosine, and the reranker only reorders.
- **Evidence (`scripts/run_rewrite_eval.py`, git `5544c09`, k=5, t=0.55, 3 repeats for LLM configs; 37 positives, 36 negatives; full report `docs/rerank-eval.md`):**

  | Setup | hit@5 (pooled) | single-turn hit@5 / MRR | multi-turn hit@5 / MRR | negatives FA |
  |---|---|---|---|---|
  | raw text (baseline) | 0.595 | 0.731 / 0.635 | 0.273 / 0.227 | 0.542 |
  | baseline + bge-reranker-base | 0.541 | 0.654 / 0.587 | - | - |
  | baseline + ms-marco-MiniLM-L6 | 0.568 | 0.692 / 0.572 | - | - |
  | **combined rewrite+HyDE (default)** | **0.865** | **0.897 / 0.741** | **0.788 / 0.669** | 0.444 |
  | combined + bge-reranker-base | 0.766 | 0.782 / 0.718 | 0.727 / 0.592 | 0.417 |
  | combined + MiniLM | 0.802 | 0.808 / 0.721 | 0.788 / 0.545 | 0.444 |

  False-fallback at 0.55 rose from 0.045 (default) to 0.063 with either reranker. Latency (CPU, one no-LLM pass over all three eval files, 73 queries, reranking 20 candidates each): about 8 s baseline, about 337 s with bge (about 4.6 s per query), about 55 s with MiniLM (about 0.75 s per query).
- **Why:** HyDE already puts the right clause near the top, and the chunks are short, clause-level and heavily overlapping (2.1(a)-(l)). The cross-encoder doesn't reliably prefer the gold clause among near-duplicates, and it was not trained on policy text. The default pipeline's hit@5 and MRR both drop.
- **Caveat (not acted on):** at each setup's own zero-false-answer threshold, the reranked setups look better (hit@5 0.50 at t=0.68 vs 0.34 at t=0.72, false-fallback about 0.35 vs 0.62). That compares different thresholds chosen on the same small set, and production runs at 0.55, so it isn't evidence for turning rerank on. It could be revisited together with a tuned threshold (roadmap) and more gold queries.
- **Rules out:** enabling rerank for the current SRC-001 evals. Revisit with gold sets for SRC-002..030, a larger candidate pool, or a domain fine-tuned reranker.

## D-024 · 2026-12-11 · Hybrid on top of rewrite+HyDE (combined) does not beat naive; naive stays the default
- **Decision:** `rag_strategy` stays `"naive rag"` with D-022's combined rewrite+HyDE. Hybrid stays opt-in. This closes D-023's open question (hybrid had never been run with rewriting).
- **Evidence (`run_rewrite_eval.py --configs baseline rewrite+hyde/combined --repeats 5`, the three setups run side by side in the same session, git `a18dd27`, k=5, t=0.55; pooled over 37 positives and 36 negatives):**

  | Retrieval + combined | hit@5 | false-fallback | false-answer |
  |---|---|---|---|
  | naive | **0.838** [0.811–0.892] | 0.038 | 0.333 |
  | hybrid 1:1 | 0.784 [0.757–0.811] | 0.032 | 0.328 |
  | hybrid 2:1 | 0.805 [0.784–0.838] | **0.022** | 0.333 |

  Single-turn hit@5 / MRR: naive 0.877 / 0.773, hybrid 1:1 0.769 / 0.646, hybrid 2:1 0.800 / 0.642. Multi-turn hit@5: naive 0.745, both hybrids 0.818 (about one more of 11 cases). Negatives-file false-answer ≈0.45 for all three; near-miss 0.78–0.80. The notebook (`notebooks/langfuse_retrieval_experiments.ipynb`) now has one Langfuse run of each hybrid + combined setup per eval file, and it agrees.
- **Why:** HyDE already closes the vocabulary gap on the vector side, so BM25 adds lexical matches without adding meaning. It pulls the right clause down on single-turn questions (MRR −0.13) and doesn't help the gate at all. Hybrid 2:1's only gain, about one fewer false fallback per run, is outweighed by its lower hit@5. It is below D-023's bar (pooled hit@5 0.827).
- **Rules out:** switching to hybrid for retrieval quality on the current SRC-001 evals. Revisit only with gold queries that hinge on exact terms (clause numbers, product or program names) or after gold sets for SRC-002..030 exist.

## D-023 · 2026-12-11 · Hybrid BM25 + pgvector stays opt-in; naive pgvector remains the default
- **Decision:** `rag_strategy` stays `"naive rag"`. Hybrid (`RAG_STRATEGY="hybrid rag"`: in-process Okapi BM25 in `rag/bm25.py`, fused with pgvector through weighted RRF in `rag/retriever.py:_rank_hybrid`) is kept, tested and switchable, but not used by default. Records a choice that had only been written down as a comment in `config.py`.
- **Already compatible with the constraints:** `score` is always the cosine against the (rewritten) query, so the 0.55 gate means the same thing (D-005, D-020) and RRF only changes the order. `doc_ids` scoping holds, so the refund flow and evals stay on SRC-001 (D-019). The BM25 index covers every active chunk (one IDF for the whole knowledge base) and rebuilds when the corpus fingerprint changes.
- **Evidence (Langfuse, `notebooks/langfuse_retrieval_experiments.ipynb`, k=5, t=0.55, one run each, hybrid at vector:BM25 = 2:1, raw text, no rewrite):** single-turn hit@5 0.692 vs naive 0.731, MRR 0.478 vs 0.635, false-fallback 0.192 vs 0.231, false-answer **0.500 vs 0.167**. Multi-turn hit@5 0.273, the same as naive. Negatives file false-answer 0.542, the same as naive (near-miss 0.80, adversarial 0.83). The default (D-022, rewrite+HyDE combined) beats both: single-turn hit@5 0.885, MRR 0.790.
- **Why it lost:** the eval queries paraphrase the policy, and BM25 misses on vocabulary. Fusing it in moves the right clause down (MRR) and brings in lexically similar off-topic chunks, so more negatives pass the gate.
- **Gaps:** hybrid has never been run on top of rewrite+HyDE. In that setup BM25 would match the rewritten query, which uses more policy vocabulary, so it might do better there. Only the 2:1 weighting was tested, with no repeats, and the single-turn run is from an older commit (`cc58851`).
- **To revisit:** run `RAG_STRATEGY="hybrid rag" uv run python scripts/run_rewrite_eval.py --repeats 5` (paid) and compare against D-022's combined setup. To become the default, it has to beat D-022's pooled hit@5 (0.827) without raising the false-answer rate (0.328) and without making the answer eval worse.

## D-022 · 2026-12-10 · Rewrite+HyDE combined becomes the default, at the unchanged 0.55 gate
- **Decision:** defaults are now `query_rewrite=True`, `query_hyde=True`, `query_rewrite_hyde_mode="combined"`, and `similarity_threshold` stays 0.55. Setting `QUERY_REWRITE=false QUERY_HYDE=false` gives the raw-text, no-LLM baseline. Supersedes the "off by default" parts of D-020 and D-021.
- **Validation:** 5 repeats of each LLM setup over three eval files, 37 positives and 36 negatives in total. The new `evals/retrieval_negatives.jsonl` adds 10 near-miss, 6 unrelated, 6 adversarial and 2 ambiguous cases. The answer eval was run for baseline vs combined. Full report: `docs/rewrite-eval.md`.
- **Pre-registered rule, and why it was not used as written:** the rule required zero false answers on pooled negatives, including near-misses. It "passed" criteria 1–3, but the result is degenerate. Near-misses pass the 0.55 gate 80% of the time in **every** setup, the raw-text baseline included, because cosine similarity can't separate "seller sign-up" from refund clauses. Zero false answers therefore needs t = 0.70–0.73 for all setups, where every setup refuses 65–73% of real questions (combined 0.297 vs baseline 0.243 hit@5). Following it literally would have doubled refusals compared with today. The user chose instead: combined at 0.55, provided the answer eval does not get worse.
- **Evidence at 0.55, pooled over 5 runs:** hit@5 0.827 [0.784–0.865] vs baseline 0.595; false-fallback 0.065 vs 0.351; false-answer 0.328 vs 0.417; adversarial false-answer 0.47 vs 0.83. Single-turn hit@5 0.862 [0.846–0.885] vs 0.731. Answer eval: citation validity 1.0 and faithfulness 5/5 for both; gold-cited 1.000 vs 0.947; answer relevance 5.0 vs 4.95. Cost: one extra call, about 1.1–1.3 s, about $0.00015 per policy question.
- **Known weaknesses:**
  - (a) Combined is weaker against injection than sequential: adversarial false-answer 0.47 vs 0.30.
  - (b) Its zero-false-answer threshold is unstable across runs (0.61–0.73 without near-misses), while sequential stays at 0.60–0.61.
  - (c) The combined query adds policy vocabulary, so 0.55 no longer means what it does on raw text.
  - (d) Near-miss detection needs something other than a single SRC-001 cosine threshold. Production searches all docs, so it matters less there.
  - Revisit with a larger adversarial set or a dedicated off-topic check.

## D-021 · 2026-12-10 · Rewrite + HyDE call mode is configurable; default stays sequential
- **Decision:** `query_rewrite_hyde_mode` applies only when both flags are on. `sequential` (default) makes two DeepSeek calls, HyDE is written from the finished rewrite, and each step falls back on its own. `combined` makes one JSON call (`QUERY_REWRITE_HYDE_SYSTEM`) that returns `{"query", "passage"}`, parsed from plain `invoke` output because test fakes don't implement `with_structured_output`. If it fails or the JSON is bad, both are lost: raw query, no passage.
- **Evidence (`docs/rewrite-eval.md`, 2026-12-10, small n):** combined saves one call and about 0.2–0.4 s over sequential (around 1.04 s vs 1.24–1.47 s), with about the same token cost. It also scored much higher: single-turn hit@5 0.846 (sequential 0.654, baseline 0.731) and false-fallback 0.038 (0.231); multi-turn hit@5 0.636 (0.545) and adversarial false-answer 0.00.
- **Threshold sweep (`run_retrieval_eval.py` with combined on, a separate run):** single-turn hit@5 0.923, false-fallback 0.077, false-answer 0.167 at t=0.55. At t=0.60 the false-answer rate is 0.000 with false-fallback 0.115, against the baseline's 0.269 at its own zero-false-answer threshold (0.60, D-005). Multi-turn: hit@5 0.818, false-fallback 0, false-answer 0 at t=0.55. Mean best cosine: positives 0.69 vs negatives 0.46. **So combined is not worse than the baseline even at matched false-answer rates.**
- **Why the default stays sequential anyway:** asked for a query and a passage together, the model adds policy vocabulary to the *query* ("… return refund", "on Shopee Malaysia", "counterfeit"), which breaks the rewrite rule against adding topics, and raises gate cosines by about 0.1–0.2. It is also unstable: the same unrelated negative ("which payment methods…") scored 0.71 in one run and 0.59 in the next, and hit@5 moved 0.846 ↔ 0.923 between runs. Six negatives can't establish gate safety under that variance. Before enabling it: a larger negative/adversarial set, repeated runs, and a threshold calibrated for this mode (the sweep suggests about 0.60 single-turn).

## D-020 · 2026-12-10 · Opt-in query rewriting (standalone rewrite, HyDE) for policy Q&A; both off by default
- **Decision:** two independent flags in `config.py`, `query_rewrite` and `query_hyde`, both `False`. `agent/query_rewrite.py:make_query_rewriter` runs in `retrieve_policy` through `build_graph(query_rewriter=...)`, which is `None` when both flags are off. Policy Q&A only: the refund workflow and the order agent's `search_policy` tool never rewrite. Every LLM step is best-effort and falls back to the raw text or to no passage.
- **Gate rule:** the HyDE passage only orders candidates (`rank_chunks(search_passage=...)`: `:svec` ranks, `:qvec` scores). `score` and the gate always use the query's cosine, so generated text can't pass the gate by itself. With standalone rewrite the gate scores the *rewritten* query, so 0.55 does **not** keep its raw-query meaning. Rewritten queries are longer and more policy-like, and their cosines run about 0.1–0.2 higher (`docs/rewrite-eval.md`).
- **Evidence (2026-12-10, naive, k=5, t=0.55, small n, LLM nondeterministic):** single-turn: rewrite left almost every query as it was, with identical metrics; HyDE *hurt* hit@5 (0.731 → 0.615) because it pulls clause 2.5 into many top-k lists. Multi-turn (`evals/retrieval_multiturn.jsonl`, 11 positive / 6 negative): hit@5 0.27 → 0.45 with rewrite and 0.55 with rewrite+HyDE; false-fallback 0.64 → 0.18 / 0.09; adversarial false-answer 0.33 → 0.00 (the rewriter dropped the injected instructions). One e2e run did see adversarial `m-n05` pass the gate under rewrite+HyDE, so injection resistance is probabilistic, not guaranteed. Cost: about 1–2 extra DeepSeek calls per policy question, +0.5–2 s, under $0.0002 per question.
- **Why still off:** the gain is concentrated on follow-ups; single-turn shows no benefit from rewrite and a loss from HyDE; the threshold isn't recalibrated for rewritten queries; the multi-turn set is tiny. Before enabling: recalibrate the threshold on rewritten queries, enlarge the multi-turn set, and add answer-level evals (`run_answer_eval.py` with the flags).
- **Rules out:** using the HyDE passage's cosine in the gate; rewriting anywhere in the money path.

## D-019 · 2026-12-10 · Policy Q&A searches all docs; refund flow and evals stay on SRC-001
- **Decision:** `retriever` (policy Q&A) searches every ingested policy. The refund workflow gets a separate DI seam, `refund_retriever` = `search_refund_policy` (`doc_ids=("SRC-001",)`). Both evals pass `GOLD_DOC_IDS = ("SRC-001",)`.
- **Why:** eligibility rules cite SRC-001 clauses only, so the money path must not cite other documents. The eval gold labels match on clause number alone, so chunks from other docs that share a number (e.g. "2.1") would score false hits.
- **Consequence:** adding gold queries for other docs requires matching on `(doc_id, clause_no)` first.

## D-018 · 2026-12-10 · Ingest all 30 Shopee MY policies (SRC-002..030)
- **Decision:** capture the rest of the Shopee MY "Shopee Policies" category as plain text in `data/policies/`, register them in `docs/data/policies.md` and `rag/sources.py` (doc IDs stable once assigned). `ingest_policy.py` ingests all registered docs by default (`--doc` to subset); one failing doc doesn't stop the rest.
- **Why:** broader policy Q&A coverage (ToS, privacy, prohibited items, vouchers, Mall, ShopeeFood, affiliate…).
- **Attribution:** answers name the source policies dynamically (`policy_attribution`); single-doc answers keep the original SRC-001 wording.

## D-017 · 2026-12-10 · Chunker generalised for heterogeneous policy formats
- **Decision:** one clause-aware chunker handles `SECTION n:` headers, trailing-dot clause numbers, unnumbered group headings ("(A) RIGHTS"), flat numbered lists, and roman-numeral item lists. Repeated clause numbers get qualified labels (`B.1`, `G2.1`, `-2` as last resort); labels ≤ 16 chars (`clause_no` is `String(16)`).
- **Constraint:** SRC-001 output must stay byte-identical (verified against a snapshot) so existing evals stay comparable.

## D-016 · 2026-12-09 · Narrow the refund heuristic; let the LLM route questions
- **Decision:** `heuristic_route` returns `refund` only for unambiguous requests (order ref present, or request phrasing like "I want / please / start… refund"). Question-style messages mentioning refunds fall through to the LLM classifier → `policy_qa`.
- **Why:** answer eval showed policy questions ("who decides my refund?") misrouted into the refund workflow.

## D-015 · 2026-12-09 · Three-layer eval, cheapest first; Langfuse mirror
- **Decision:** (1) retrieval metrics with no LLM (hit/precision/recall@k, MRR, gate false-fallback/false-answer, threshold sweep); (2) answer eval with deterministic citation checks + DeepSeek LLM-as-judge calibrated on hand-labeled answers; (3) 27-case end-to-end eval. Gold labels live in `evals/*.jsonl` (source of truth); Langfuse holds a mirror plus run metadata (`rag_strategy`, `chunk_strategy`, `top_k`, threshold, embedding model, git sha).
- **Why:** measure retrieval separately from generation; make strategy changes comparable run-to-run.
- **Relevance unit:** de-duplicated clauses (rank positions are chunks), so a clause split into several chunks can't inflate scores.

## D-014 · 2026-12-09 · Langfuse attaches only at the edges
- **Decision:** tracing is optional (enabled only if all three `LANGFUSE_*` vars are set) and wired via `ops/tracing.py:run_config` in UI handlers and scripts. Nodes and services never import Langfuse.
- **Why:** keeps the graph testable and vendor-neutral.

## D-013 · 2026-12-09 · Fixed server-side demo customer for "list my orders"
- **Decision:** one fixed demo customer (`CUS-0001`, `settings.demo_customer_alias`), injected into `config["configurable"]["customer_id"]` server-side. `list_my_orders` has no identity argument. The draft `get_order_status_by_user_id(user_id)` was removed.
- **Why:** an LLM-fillable identity argument lets a prompt request another customer's orders.
- **Not:** authentication. Multi-customer support needs a real authenticated session.

## D-012 · 2026-12-09 · Stop tracking local agent files
- **Decision:** `PRD.md`, `CLAUDE.md`, `plans/`, `.claude/worktrees/`, `.agent/` are gitignored and kept on disk only.

## D-011 · 2026-12-09 · Clause-level chunks with item-level splitting
- **Decision:** lettered items (2.1(a)–(l)) become their own chunks, each carrying the clause's framing sentence, prefixed with doc title + clause label.
- **Why:** a damaged-item query should land on §2.1(g), not a large multi-item chunk. (Original plan kept 2.1 together; changed in P6.)

## D-010 · 2026-12-09 · Ops observability is first-party and best-effort
- **Decision:** `app.ops_events` records per-node latency (llm_ms vs retrieval_ms), guardrail blocks, tickets, simulated refunds, turn totals; `record_event` never breaks a request. Ops tab gated by a single `OPS_TOKEN` (not RBAC).

## D-009 · 2026-12-09 · Demo human handoff is a local ticket
- **Decision:** `create_human_ticket` writes `app.human_tickets` with `is_demo=true` and tells the user it won't reach real customer service. No fake queue/online status.

## D-008 · 2026-12-08 · Refund eligibility is deterministic code, not the LLM
- **Decision:** the LLM only classifies the free-text reason into a code; `services/eligibility.py` decides; all refund-path user text is templated in `prompts.py`. `check_refund_eligibility` is not an LLM tool.
- **Why:** zero model discretion in money-adjacent paths (PRD §8).

## D-007 · 2026-12-08 · Confirmation via LangGraph `interrupt()`; idempotency key before the interrupt
- **Decision:** `refund_confirm` interrupts; the UI resumes with `Command(resume={"confirmed": …})`. `refund_execute` is reachable only via the confirmed edge. Key = `sha256(order_id|reason_code)`, generated before the interrupt (the confirm node restarts on resume); execution is `INSERT … ON CONFLICT (idempotency_key) DO NOTHING`.
- **Why:** no refund without consent; duplicate clicks/retries/resumes create exactly one row.

## D-006 · 2026-12-08 · Demo refund window = 15 days, anchored to a dataset clock
- **Decision:** `DEMO_REFUND_WINDOW_DAYS=15` is an explicit, labeled demo assumption (the Shopee Guarantee Period is defined in the ToS, not SRC-001). "Now" = `dataset_now()` (latest delivered date in Olist), not wall time. Beyond window → needs_human, never default-approve.
- **Fixtures:** `ORD-1024` deliberately old (needs-human path), `ORD-2048` recent (happy path).

## D-005 · 2026-12-08 · Retrieval credibility gate at 0.55
- **Decision:** top-k=5 cosine; all below `similarity_threshold` → templated "no reliable policy basis" fallback, never an LLM guess. 0.55 tuned on evals (on-doc 0.57–0.75, off-doc ~0.54, nonsense ~0.34).
- **Open:** retrieval eval recommends 0.60 (zero false answers, false-fallback 0.231 → 0.269). Not applied.

## D-004 · 2026-12-08 · Privacy & leakage rules for order tools
- **Decision:** `get_order_status` returns minimal fields, never customer PII/city/zip; unknown, malformed and injection inputs return a byte-identical NOT_FOUND (no existence oracle). Parameterized queries only; the model never writes SQL.

## D-003 · 2026-12-08 · Least-privilege DB roles; two schemas
- **Decision:** one Postgres with schemas `olist` (imported CSVs) and `app` (aliases, refunds, tickets, feedback, knowledge chunks, ingestion runs, ops events, checkpoints). `ai_app` = SELECT-only on `olist.*`, INSERT/UPDATE on `app.*`, no DELETE/DDL; `ai_owner` does migrations/ingestion. Agent query path always uses `ai_app`.
- **Skipped:** `geolocation` CSV (~1M rows, no demo value).

## D-002 · 2026-12-08 · One LangGraph graph with an intent router
- **Decision:** single graph (`guardrail_input → router → policy_qa | order_status | refund | human | chitchat`), one checkpointer thread per session, shared guardrails/logging. Do not split into per-feature graphs.
- **DI seam:** `build_graph(...)` takes every dependency; tests inject fakes; production wiring in `ui/app.py:build_runtime_graph`. `services/` never imports LangChain/LangGraph; `tools/` are thin wrappers.

## D-001 · 2026-12-08 · Core stack
- **Decision:** Python 3.13 + uv; Gradio 5 (`>=5.49,<6`, deliberate legacy pin); PostgreSQL 16 + pgvector in Docker; LangGraph + sync `PostgresSaver`; DeepSeek (`deepseek-chat`) via `ChatDeepSeek`; local CPU embeddings `BAAI/bge-base-en-v1.5`.
- **Why:** Gradio/Postgres/LangGraph fixed by the PRD; DeepSeek is the user's chosen API (not Anthropic/OpenAI); sync checkpointer avoids Windows asyncio-psycopg issues; local embeddings keep pgvector as the only retrieval infra.
