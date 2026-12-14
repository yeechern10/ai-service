# Metrics

Eval baselines and results. Read before eval work, model or prompt changes, or any change that could move a metric.
Hard constraints that depend on a metric live in `context.md`; this file holds the evidence.

## Current baselines

- Tests (2026-12-10): 247 unit + integration passing (`uv run pytest`); 55 slow e2e tests in `tests/e2e` (real DeepSeek, opt-in). The end-to-end eval was 27/27 before rewriting became the default; it has not been re-run since.
- Eval results live only in `decisions.md`, in the entry each result supports. The default setup (naive pgvector + combined rewrite+HyDE, k=5, gate 0.55) and its evidence: D-022 and D-024. Full reports: `docs/rewrite-eval.md` and `notebooks/langfuse_retrieval_experiments.ipynb`. Don't copy figures here.
