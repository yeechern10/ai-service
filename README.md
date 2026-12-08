# AI Customer Service Agent (Olist Demo)

AI customer-service prototype over the Brazilian E-Commerce (Olist) dataset:
LangGraph-orchestrated agent, RAG policy Q&A with clause citations, read-only
order-tracking tool calls, and a human-in-the-loop simulated refund workflow.

> Status: P0 foundations. Full docs (architecture, design decisions, evals)
> land in P6. See [PRD.md](PRD.md) for requirements and
> [docs/README.md](docs/README.md) for the source register.

## Quick start

```bash
uv sync
docker compose up -d
uv run pytest
```
