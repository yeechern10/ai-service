# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

AI customer-service demo over the Olist Brazilian e-commerce dataset (portfolio project for LLM-engineer roles). Stack: LangGraph + DeepSeek (`ChatDeepSeek`) + PostgreSQL/pgvector (Docker) + Gradio 5. Three vertical slices: RAG policy Q&A (SRC-001 Shopee MY policy with clause citations), order tracking via tool calling, and a human-in-the-loop **simulated** refund workflow. Requirements live in `PRD.md`; sources registered in `docs/README.md`.

## Commands

```bash
uv sync                                               # install (CPU torch via pytorch index)
docker compose up -d                                  # Postgres+pgvector on port 5433 (5432 is used by another local project)
uv run python scripts/ingest_olist.py                 # load CSVs from data/olist-brazilian-ecommerce (gitignored)
uv run python scripts/ingest_policy.py                # chunk+embed SRC-001 into pgvector (idempotent)
uv run python scripts/seed_demo.py                    # demo aliases: ORD-1024 (old), ORD-2048 (recent), CUS-0001 (fixed demo customer)
uv run pytest                                         # unit + integration (needs DB; auto-skips without)
uv run pytest -m "not integration"                    # pure unit, no DB
uv run pytest -q tests/unit/test_refund_flow.py       # single file
uv run ruff check . [--fix]                           # lint
uv run python -m ai_service.ui.app                    # Gradio on :7860
uv run python scripts/run_retrieval_eval.py [--write-docs] [--no-langfuse]   # retrieval metrics + threshold sweep, no LLM
uv run python scripts/run_answer_eval.py --calibrate [--write-docs]          # citation checks + DeepSeek judge (paid)
```

Langfuse tracing is optional and env-enabled (`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL`). It attaches at the edges through `ops/tracing.py:run_config` (UI handlers, scripts); nodes and services never import Langfuse. Eval gold labels live in `evals/*.jsonl` (source of truth); Langfuse holds a mirror.

On Windows console, prefix Python one-liners with `PYTHONUTF8=1` (cp1252 chokes on emoji/§ in output).

## Architecture

One LangGraph graph (`agent/graph.py`) with an intent router — do not split into per-feature graphs.

```
guardrail_input → router → policy_qa: retrieve_policy → answer
                         → order_status: order_agent ⇄ order_tools
                         → refund: refund_collect → order_lookup → policy_retrieve
                                   → eligibility → refund_confirm(interrupt) → refund_execute
                         → human: human_handoff (demo ticket)      → respond/END
```

**The DI seam is the contract.** `build_graph(llm=, classifier=, reason_classifier=, retriever=, order_tools=, refund_order_lookup=, refund_executor=, refund_dataset_now=, human_ticket_fn=, checkpointer=)` — tests inject fakes everywhere; production wiring is in `ui/app.py:build_runtime_graph`. Node factories take their dependencies; `services/` never imports LangChain/LangGraph; `tools/` are thin `@tool` wrappers over services.

**Invariants that must not regress (all test-covered):**
- The LLM never decides refund eligibility and never triggers execution. `services/eligibility.py` decides deterministically; `refund_execute` is reachable only via the interrupt-confirmed edge; all refund-path user text is templated in `prompts.py` (no LLM in the money path).
- `execute_simulated_refund` is idempotent via `ON CONFLICT (idempotency_key)` with key `sha256(order_id|reason_code)` generated *before* the interrupt (it must survive the confirm node's restart-on-resume).
- Customer identity (`list_my_orders`) comes only from `config["configurable"]["customer_id"]`, set server-side from `settings.demo_customer_alias` (fixed demo identity, not auth). The tool schema has no identity argument; never add one the LLM can fill.
- `get_order_status` returns byte-identical NOT_FOUND for unknown/malformed/injection inputs (no existence leakage) and never returns customer PII fields.
- DB roles: `ai_app` is SELECT-only on `olist.*`, INSERT/UPDATE (no DELETE, no DDL) on `app.*`; `ai_owner` does migrations/ingestion. Agent query path always uses `ai_app`.
- Retrieval below the similarity threshold → templated honest fallback, never an LLM guess.
- Mandatory labels: Olist data is historical (2016-2018); SRC-001 is Shopee Malaysia demo reference, not Olist policy; refunds are simulated.

**Demo clock:** Olist data ends in 2018, so "now" for the refund window is `services/orders.py:dataset_now()` (max delivered date), not wall time. ORD-1024 is deliberately ancient (needs-human path), ORD-2048 recent (happy path).

**Checkpointer:** sync `PostgresSaver` (async psycopg is fragile on Windows). Tables live in the `app` schema via `?options=-c search_path=app` DSNs (`config.py` `*_dsn_app` properties); owner runs `setup()` once, runtime connects as `ai_app`. Pending refund confirmations survive restarts by design.

**DeepSeek quirks:** parallel tool calls are always on server-side (tools stay read-only; ToolNode handles batches); tool-calling turns are non-streaming; JSON-mode prompts must contain the word "json". `GenericFakeChatModel` in tests implements neither `bind_tools` nor `with_structured_output` — tests use the `ScriptedLLM` wrapper (tests/unit/test_order_agent.py) and the reason classifier is constructed lazily inside its node for the same reason.

**Ops:** `ops/events.py:record_event` is best-effort (never breaks a request) and powers the token-gated Ops tab (`OPS_TOKEN` env); latencies split into llm_ms / retrieval_ms / turn latency.

## Testing layout

`tests/unit/` pure (chunker, eligibility matrix incl. window boundaries, guardrail params, graph flows with InMemorySaver + interrupt/resume) · `tests/integration/` real dockerized DB (auto-skip if down) · `tests/e2e/` real LLM, marked `slow`, excluded by default.
