# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

AI customer-service demo over the Olist Brazilian e-commerce dataset: LangGraph + DeepSeek + PostgreSQL/pgvector + Gradio 5. It has three slices: RAG policy Q&A over 30 Shopee MY policies, order tracking via tool calling, and a simulated human-in-the-loop refund workflow.

## Instructions for Claude Code

@.agent/context.md - tech stack, hard constraints, runtime details, testing layout and current baselines.
@.agent/decisions.md - decision log.
@.agent/PRD.md - product requirements.

- If I ask to save this plan, save it in a new file under `.agent/plans/`.
- When you make a design decision, append an entry to `.agent/decisions.md`.
- Update `.agent/context.md` if you make a change that affects the tech stack, runtime details, or testing layout.
- **hard constraints must not be regressed.** If a change would violate one, stop and ask me before proceeding.

## Commands

```bash
uv sync                                               # install (CPU torch via pytorch index)
docker compose up -d                                  # Postgres+pgvector on port 5433
uv run python scripts/ingest_olist.py                 # load CSVs from data/olist-brazilian-ecommerce (gitignored)
uv run python scripts/ingest_policy.py [--doc SRC-001]  # chunk+embed every registered policy (idempotent, prunes stale chunks)
uv run python scripts/seed_demo.py                    # demo aliases: ORD-1024, ORD-2048, CUS-0001
uv run pytest                                         # unit + integration (needs DB; auto-skips without)
uv run pytest -m "not integration"                    # pure unit, no DB
uv run ruff check . [--fix]                           # lint
uv run python -m ai_service.ui.app                    # Gradio on :7860
uv run python scripts/run_retrieval_eval.py [--write-docs] [--no-langfuse]   # retrieval metrics; default config rewrites (paid)
QUERY_REWRITE=false QUERY_HYDE=false uv run python scripts/run_retrieval_eval.py  # raw-text baseline, no LLM
uv run python scripts/run_answer_eval.py --calibrate [--write-docs]          # citation checks + DeepSeek judge (paid)
uv run python scripts/run_rewrite_eval.py [--repeats 5] [--write-docs]        # 5 rewrite configs, pooled calibration (paid)
uv run pytest -m slow tests/e2e                                               # real-DeepSeek rewrite gate checks (paid)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/langfuse_retrieval_experiments.ipynb  # Langfuse runs -> setup x dataset tables (read-only, free)
```

On the Windows console, prefix Python commands with `PYTHONUTF8=1`.

## Architecture map

```
guardrail_input → router → policy_qa: retrieve_policy → answer
                         → order_status: order_agent ⇄ order_tools
                         → refund: refund_collect → order_lookup → policy_retrieve
                                   → eligibility → refund_confirm(interrupt) → refund_execute
                         → human: human_handoff (demo ticket)      → respond/END
```

- Graph and DI seam: `agent/graph.py:build_graph(...)`. Production wiring is in `ui/app.py:build_runtime_graph`.
- Domain logic lives in `services/` (eligibility, orders, refunds, tickets). Tools are thin wrappers in `tools/`.
- Policy Q&A query rewriting (standalone rewrite + HyDE, one combined DeepSeek call by default) is `agent/query_rewrite.py`, injected as `build_graph(query_rewriter=...)`. The gate always scores the (rewritten) query, never the HyDE passage.
- RAG lives in `rag/`: `sources.py` (registry), `chunking.py`, `retriever.py`. Policy texts are in `data/policies/`.
- Prompts and templates are in `agent/prompts.py`. Config is in `config.py`. Tracing is in `ops/tracing.py`.
- Eval gold labels are in `evals/*.jsonl`. Results are in `docs/*-eval.md`.
