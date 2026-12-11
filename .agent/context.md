# Project Context: Tech Stack & Constraints

AI customer-service demo over the Olist Brazilian e-commerce dataset (portfolio project for LLM-engineer roles). Three vertical slices: RAG policy Q&A with clause citations, order tracking via tool calling, and a human-in-the-loop **simulated** refund workflow. Product requirements: `.agent/PRD.md`. Decisions and their rationale: `.agent/decisions.md`.

## Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language / tooling | Python 3.13, uv, ruff (line length 110), pytest, pre-commit; ipykernel + nbconvert (dev) for `notebooks/` | CPU-only torch via the pytorch-cpu uv index; ruff also lints `.ipynb` |
| UI | Gradio 5 (`>=5.49,<6`) | Deliberate legacy pin; v6 upgrade on the roadmap |
| Orchestration | LangGraph `>=1.2`, `langgraph-checkpoint-postgres` | Sync `PostgresSaver`, checkpoint tables in the `app` schema |
| LLM | DeepSeek `deepseek-chat` via `langchain-deepseek` | temperature 0, 30 s timeout, 3 retries (tenacity) |
| Embeddings | `BAAI/bge-base-en-v1.5` (sentence-transformers, local CPU, 768-dim) | Switching model requires re-ingest |
| Database | PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16`) in Docker | Container `ai-service-db`, host port **5433** |
| DB access | SQLAlchemy 2.1, psycopg 3 (binary, pool) | Parameterized queries only |
| Config | pydantic-settings, `.env` (gitignored) | All env vars live in `config.py` |
| Logging / ops | structlog (secrets redacted), `app.ops_events`, token-gated Ops tab | |
| Tracing / evals | Langfuse (optional, self-hosted at localhost:3000) | Enabled only when all three `LANGFUSE_*` vars are set |

**RAG pipeline (default, D-022):** policy Q&A first sends the latest turn + history through **one combined DeepSeek call** (`agent/query_rewrite.py`) that returns a standalone query and a HyDE passage → clause-aware chunks ranked by the passage's embedding (naive pgvector cosine top-k, k=5) → similarity gate (0.55) on the *rewritten query's* cosine, never the passage's. If the call fails or returns bad JSON, it falls back to the raw message with no passage. Adds one LLM call (about 1.1–1.3 s) per policy question. No reranker. The refund workflow and order tools never rewrite.

**RAG switches (`config.py`):** `QUERY_REWRITE` / `QUERY_HYDE` (default `true`/`true`; set both `false` for the raw-text, no-LLM baseline); `QUERY_REWRITE_HYDE_MODE` = `combined` (default) or `sequential` (two calls, independent fallbacks); `RAG_STRATEGY="hybrid rag"` (opt-in BM25 + pgvector, weighted RRF; did not beat naive, with or without rewriting: D-023, D-024). Compare setups with `scripts/run_rewrite_eval.py --repeats N` (paid).

**Known gate limit:** near-miss platform questions (vouchers, coins, seller sign-up…) pass the 0.55 SRC-001 gate most of the time in *every* setup, including the raw-text baseline (figures in D-022). No cosine threshold separates them from refund questions without refusing most real ones. In production this matters less, because policy Q&A searches all 30 docs.

**Knowledge base:** 30 Shopee Malaysia policies, SRC-001..030 (SRC-001 = Refunds and Return Policy), registered in `docs/data/policies.md` and `rag/sources.py`. Doc IDs are stable once assigned.

**Demo fixtures:** `ORD-1024` (old order, needs-human path), `ORD-2048` (recent order, happy path), `CUS-0001` (fixed demo customer). Re-run `scripts/seed_demo.py` after re-ingesting Olist data.

## Hard constraints (must not regress; test-covered)

1. **No LLM in the money path.** Refund eligibility is decided by `services/eligibility.py`. The LLM never decides eligibility or triggers execution, and all refund-path user text is templated.
2. **Consent before execution.** `refund_execute` is reachable only through the interrupt-confirmed edge.
3. **Idempotent refunds.** The key is `sha256(order_id|reason_code)`, generated before the interrupt, and inserted with `ON CONFLICT DO NOTHING`.
4. **Identity comes from the server.** The customer ID comes only from `config["configurable"]["customer_id"]`, never from a tool argument the LLM can fill. This is a fixed demo identity, not authentication.
5. **No existence leakage.** `get_order_status` returns a byte-identical NOT_FOUND for unknown, malformed or injection inputs and never returns PII.
6. **Least privilege.** The agent path connects as `ai_app`: SELECT-only on `olist.*`, INSERT/UPDATE on `app.*`, no DELETE and no DDL. `ai_owner` runs migrations and ingestion.
7. **Credibility gate.** Below-threshold retrieval produces a templated honest fallback, never an LLM guess.
8. **Retrieval scoping.** Policy Q&A searches all docs. The refund workflow (`search_refund_policy`) and both evals (`GOLD_DOC_IDS`) are limited to SRC-001.
9. **Honesty labels are mandatory.**
   - Olist data is historical (2016–2018) and anonymized.
   - SRC-0xx documents are Shopee Malaysia reference policies, not Olist seller policy.
   - Refunds and human tickets are simulations or demos.
10. **One graph.** There is a single LangGraph graph with an intent router. Do not split it per feature. The DI seam `build_graph(...)` is the contract.
11. **Layering.**
    - `services/` never imports LangChain or LangGraph.
    - `tools/` are thin `@tool` wrappers over services.
    - Nodes and services never import Langfuse.
12. **Raw data is read-only.** Raw Olist tables are never modified, and no real payment or refund interfaces exist.

## Runtime details

- **Demo clock:** Olist data ends in 2018, so "now" for the refund window is `services/orders.py:dataset_now()` (the latest delivered date), not wall time.
- **Checkpointer:** sync `PostgresSaver`, because async psycopg is fragile on Windows. Its tables live in the `app` schema via `?options=-c search_path=app` DSNs (the `*_dsn_app` properties in `config.py`). The owner role runs `setup()` once; the runtime connects as `ai_app`. Pending refund confirmations survive restarts by design.
- **Ops events:** `ops/events.py:record_event` is best-effort and never breaks a request. It powers the token-gated Ops tab (`OPS_TOKEN`). Latencies are split into llm_ms, retrieval_ms and turn latency.
- **Reason classifier:** constructed lazily inside its node, because the test fakes don't implement `with_structured_output`.

## Testing layout

- `tests/unit/`: pure tests, no DB. Covers the chunker, the eligibility matrix (including window boundaries), guardrail params, and graph flows using InMemorySaver with interrupt/resume.
- `tests/integration/`: uses the real dockerized DB and auto-skips if it's down.
- `tests/e2e/`: uses the real LLM, is marked `slow`, and is excluded by default.

## Product scope constraints (from the PRD)

- English only (UI, prompts, policies). The DB field values are not translated.
- Out of scope:
  - real refunds, cancellations, address changes or payments
  - live order backends
  - promotions and discount pricing
  - voice or multichannel support
  - multi-tenant support or RBAC
- Never ask the user for passwords, card numbers or OTPs. Treat user input and knowledge content as untrusted.

## Environment quirks (Windows 11 dev machine)

- Port 5432 is used by another local Postgres (`tellme-postgres`), so this project uses **5433**.
- The Windows console is cp1252. Prefix Python commands with `PYTHONUTF8=1` when output may contain emoji or §.
- Git Bash heredocs collapse backslash escapes. Patch files with editor tools, not heredocs.
- Inside Python code, use `C:/...` paths, not `/c/...`.
- `ty` may show stale "cannot resolve module" errors after new subpackages are added, until `uv sync` runs. CI runs ruff only.
- Integration tests auto-skip when the DB container is down. Run `docker compose up -d` first.

## DeepSeek quirks

- Parallel tool calls are always on server-side. Tools stay read-only and `ToolNode` handles batches.
- Tool-calling turns are non-streaming.
- JSON-mode prompts must contain the literal word "json".
- `GenericFakeChatModel` implements neither `bind_tools` nor `with_structured_output`. Tests use the `ScriptedLLM` wrapper instead.

## Current baselines

- Tests (2026-12-10): 247 unit + integration passing (`uv run pytest`); 55 slow e2e tests in `tests/e2e` (real DeepSeek, opt-in). The end-to-end eval was 27/27 before rewriting became the default; it has not been re-run since.
- Eval results live only in `decisions.md`, in the entry each result supports. The default setup (naive pgvector + combined rewrite+HyDE, k=5, gate 0.55) and its evidence: D-022 and D-024. Full reports: `docs/rewrite-eval.md` and `notebooks/langfuse_retrieval_experiments.ipynb`. Don't copy figures here.

## Known limitations / roadmap

**Limitations:**
- The Shopee Guarantee Period isn't defined in SRC-001, so the 15-day refund window is a demo assumption.
- The geolocation CSV is skipped.
- The Ops gate is a single token.
- Refunds are per order, not per item.
- Gold eval queries cover SRC-001 only.

**Roadmap:**
- BGE-M3 embeddings
- applying a tuned similarity threshold
- gold queries for SRC-002..030, with `(doc_id, clause)` matching
- item-level refunds
- Portuguese support
- Gradio 6
