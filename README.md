# AI Customer Service Agent — Olist Demo Store

An LLM-agent customer-service prototype over the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), built to production engineering standards: **LangGraph** orchestration, **RAG** with clause-level citations, **tool calling** over PostgreSQL, a **human-in-the-loop simulated refund workflow** with idempotent execution, and defense-in-depth safety guardrails — all behind a Gradio demo UI.

> ⚠️ Honest-by-design demo: order data is *historical Olist sample data (2016–2018)*, not a live store. Policy answers cite *Shopee Malaysia's Refunds and Return Policy (SRC-001)* as a demonstration reference — it is **not** Olist seller policy. Refunds are **simulated**: nothing real is charged or refunded, ever.

## Feature tour

| Capability | What happens |
|---|---|
| **Policy Q&A (RAG)** | Clause-aware chunks of SRC-001; pgvector retrieval by default, with opt-in hybrid BM25 + pgvector fused with RRF (`RAG_STRATEGY="hybrid rag"`); answers cite `[SRC-001 §2.1(b)]`; a similarity gate falls back honestly instead of guessing |
| **Order tracking (tool calling)** | `get_order_status()` and `list_my_orders()` run read-only parameterized SQL as a least-privilege role; demo aliases `ORD-1024` / `ORD-2048` map to real Olist orders; fixed demo customer `CUS-0001` is injected server-side via runtime config (the LLM never supplies identity) |
| **Refund workflow (LangGraph interrupt)** | collect → order lookup → policy retrieval → **deterministic** eligibility → user confirmation card → idempotent simulated execution |
| **Human handoff** | demo follow-up tickets, always labeled as local-only records |
| **Ops** | token-gated tab with event stream (per-node latency split), tickets, feedback |

| Policy Q&A with citations | Refund confirmation (interrupt) | Ops tab |
|---|---|---|
| ![Policy Q&A](docs/screenshots/policy-qa.png) | ![Refund confirm](docs/screenshots/refund-confirm.png) | ![Ops](docs/screenshots/ops-tab.png) |

## Architecture

```mermaid
flowchart TD
    U[User message] --> G[guardrail_input<br/>injection screens, pre-LLM]
    G -->|flagged| A[answer: templated deflection]
    G -->|clean| R[router<br/>regex refs + heuristics + LLM classify]
    R -->|policy_qa| RP[retrieve_policy<br/>BM25 + pgvector, RRF + similarity gate]
    RP --> A2[answer with citations] --> E((END))
    R -->|order_status| OA[order_agent] -->|tool_calls| OT[order_tools<br/>read-only tools]
    OT --> OA
    OA -->|final| E
    R -->|refund| RC[refund_collect] --> RO[order lookup] --> RP2[policy retrieve] --> RE[eligibility<br/>deterministic rules]
    RE -->|eligible| CONF[refund_confirm<br/>interrupt — waits for user]
    CONF -->|confirmed| EX[refund_execute<br/>idempotent INSERT] --> RESP[refund_respond] --> E
    CONF -->|declined| RESP
    RE -->|ineligible / needs_human / needs_info| RESP
    R -->|human| HH[human_handoff<br/>demo ticket] --> E
    G -.->|all state| CP[(Postgres checkpointer<br/>survives restarts)]
```

Module boundaries (`src/ai_service/`): `agent/` (graph, nodes, prompts, guardrails, router) · `services/` (framework-free business logic) · `tools/` (thin `@tool` wrappers) · `rag/` (chunking, embeddings, retrieval) · `db/` (engines, models, Olist mappings) · `ops/` (event log) · `ui/` (Gradio handlers). **Every external dependency is injected through `build_graph(...)`** — tests run the full graph with fake LLMs and stub services, no API calls.

## Design decisions (the interesting part)

1. **The LLM never decides refunds.** It classifies free-text reasons into codes; a deterministic rules engine (`services/eligibility.py`) decides, citing SRC-001 clauses; user-facing refund text is 100% templated. Money-adjacent paths carry zero model discretion.
2. **Confirmation is a LangGraph `interrupt()`** persisted in Postgres — the pending confirmation survives process restarts, and execution is only reachable through the confirmed edge.
3. **Idempotency is structural:** key = `sha256(order_id | reason_code)` generated *before* the interrupt; execution is `INSERT ... ON CONFLICT DO NOTHING`. Double-clicks, retries, and duplicate resumes provably create one row (tested at graph and DB level).
4. **Least-privilege DB roles:** the agent path connects as `ai_app` (SELECT-only on `olist.*`, no DELETE/DDL anywhere). A test proves a write attempt raises `InsufficientPrivilege`.
5. **Uniform not-found:** unknown alias, nonexistent id, malformed input, and SQL-injection strings return byte-identical payloads — no order-existence oracle.
6. **Retrieval credibility gate:** below-threshold similarity → templated "no reliable policy basis" — never an LLM guess. Threshold (0.55) tuned on the eval set: on-doc queries score 0.57–0.75, off-doc ~0.54, nonsense ~0.34.
7. **Clause-aware RAG chunking:** lettered policy items (2.1(a)–(l)) are individually citable chunks carrying their clause's framing sentence — a damaged-item query lands on §2.1(g), not a 2000-char mega-chunk.
8. **Demo clock:** Olist ends in 2018, so the refund window anchors to the dataset's latest delivery (`dataset_now()`), not wall time — stated openly in the user-facing reason text. `ORD-1024` is deliberately ancient (demonstrates the needs-human path), `ORD-2048` is recent (happy path).
9. **DeepSeek specifics:** non-streaming tool turns (streaming tool-call index quirk), JSON-mode prompts carry the word "json", parallel tool calls handled by `ToolNode` with read-only tools only.

## Safety & threat model

| Threat | Mitigation | Test |
|---|---|---|
| Prompt injection (user) | pre-LLM regex screens → canned deflection; no secrets in any prompt | parametrized attack suite |
| SQL injection via order ref | parameterized queries, format pre-validation, uniform not-found | byte-identical payload test |
| Data exfiltration via tools | tools return minimal fields; `customers`/PII unreachable | field-set assertion |
| Fabricated policy/orders | facts only from tools/retrieval; credibility gate; templated fallbacks | eval set (pol-6, nonsense) |
| Refund without consent | interrupt-only execution edge | invoke-without-resume test |
| Double refund | idempotency key + ON CONFLICT | duplicate-confirm test |
| Fake "live" claims | hard-coded honesty labels in prompts/templates | eval substring checks |

## Observability

`app.ops_events` records per-node latency (`llm_ms` vs `retrieval_ms`), guardrail blocks, ticket creation, simulated refunds, and turn totals; the Ops tab (token-gated) renders events, tickets, and feedback. Structlog JSON logs redact anything named like a secret.

## Evaluation

Three layers, cheapest first:

1. **Retrieval metrics** (no LLM, ~5 s): 26 positive queries labeled with their gold SRC-001 clauses + 6 off-doc negatives ([evals/retrieval.jsonl](evals/retrieval.jsonl)). Reports hit@k / precision@k / recall@k / MRR at the production `top_k` + threshold, the gate's false-fallback vs false-answer rates, and a `top_k × threshold` sweep with a recommendation against an explicit objective (default: zero false answers, then best coverage). Relevance is clause-level and de-duplicated, so a clause split into several chunks can't inflate scores.
   `uv run python scripts/run_retrieval_eval.py --write-docs` → [docs/retrieval-eval.md](docs/retrieval-eval.md)
2. **Answer quality** (~1 min, ~2 DeepSeek calls/case): the real graph answers each query. Deterministic citation checks (cited clauses must have been retrieved; a gold clause must be cited) plus a DeepSeek **LLM-as-judge** grading faithfulness / answer relevance / context relevance (1–5). The judge is **calibrated** against 11 hand-labeled answers, including deliberately unfaithful ones ([evals/judge_calibration.jsonl](evals/judge_calibration.jsonl)). Scoring is route-aware: answer metrics only apply to queries the router sends to `policy_qa`.
   `uv run python scripts/run_answer_eval.py --calibrate --write-docs` → [docs/answer-eval.md](docs/answer-eval.md)
3. **End-to-end behaviour**: 27 labeled cases across all slices with deterministic substring/state/DB assertions: `uv run python scripts/run_eval.py --write-docs` → [docs/eval-results.md](docs/eval-results.md). Latest: **27/27**.

**Langfuse (optional):** set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` to trace the Gradio app and all three eval scripts (one Langfuse session per chat thread). Layers 1–2 run as Langfuse **experiments** on a dataset mirror of `evals/retrieval.jsonl`, with per-item scores, run-level averages, and run metadata: `rag_strategy` (`naive rag` by default: one dense query → pgvector cosine top-k; or opt-in `hybrid rag`: in-process Okapi BM25 + pgvector cosine, fused with weighted Reciprocal Rank Fusion, `RRF_VECTOR_WEIGHT` / `RRF_BM25_WEIGHT`), `hybrid_gate` (`per_chunk`: every served chunk needs cosine ≥ threshold; `query`: serve the fused top_k if its best cosine clears the threshold), `chunk_strategy` (`clause-level chunk`), `top_k`, `similarity_threshold`, `embedding_model`, dataset hash and git sha. Runs at different settings can then be compared side by side, e.g. `RETRIEVAL_TOP_K=3 uv run python scripts/run_retrieval_eval.py` or `RAG_STRATEGY="naive rag"` / `HYBRID_GATE=query`. In the Langfuse UI each eval has its own dataset: **Datasets → `rag-retrieval-src001`** holds the retrieval runs (scores prefixed `retrieval/`, e.g. `retrieval/hit@5`, `retrieval/avg_mrr`) and **`rag-answer-src001`** the answer runs (`answer/faithfulness`, …).

## Setup

```bash
uv sync                        # Python 3.13 deps (CPU torch for local embeddings)
docker compose up -d           # Postgres 16 + pgvector on :5433
cp .env.example .env           # add DEEPSEEK_API_KEY
uv run python scripts/ingest_olist.py     # needs data/olist-brazilian-ecommerce/ (Kaggle)
uv run python scripts/ingest_policy.py    # chunk + embed SRC-001 (47 chunks)
uv run python scripts/seed_demo.py        # ORD-1024 / ORD-2048 demo aliases
uv run python -m ai_service.ui.app        # http://localhost:7860
uv run pytest                  # 100+ tests: unit + integration (auto-skip without DB)
```

Try: *"Can I return an item that arrived damaged?"* · *"Has ORD-1024 shipped?"* · *"I want a refund for ORD-2048 — it arrived damaged"* (watch the confirmation card; nothing executes until you confirm).

## Limitations & roadmap

Known limits: single demo policy doc (Malaysia-specific clauses applied to a Brazilian dataset are labeled simulation); Shopee Guarantee Period is undefined in SRC-001 so the return window is a demo assumption; geolocation CSV skipped; Gradio 5 pinned (v6 upgrade pending); ops gate is a single token, not RBAC. Roadmap: BGE-M3 embeddings switch (`EMBEDDING_MODEL`), tune hybrid retrieval (RRF weights / BM25 params) until it beats the naive baseline, item-level refunds, Portuguese language support.
