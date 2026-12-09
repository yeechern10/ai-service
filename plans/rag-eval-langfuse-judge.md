# Retrieval-metrics eval + Langfuse tracing

## Context
The current RAG evaluation only checks end-to-end answers. `scripts/run_eval.py` runs 7 `policy_qa` cases from `evals/dataset.jsonl` and checks for substrings in the answer. `tests/integration/test_retrieval.py` has 3 tests that check the top clause. Nothing measures retrieval quality (hit@k, precision@k, recall@k, MRR) or the false-answer vs. false-fallback tradeoff of the 0.55 similarity threshold. That threshold was hand-tuned and the comment in `config.py` says so. Nothing is traced or recorded either.

Goal: a cheap, deterministic retrieval eval (no LLM) with labeled gold clauses. Each run logs to the user's self-hosted Langfuse with its params: `rag_strategy`, `chunk_strategy`, `top_k`, `similarity_threshold` and `embedding_model`. Runs can then be compared in the Langfuse UI. The live agent graph also gets Langfuse tracing.

**Current strategy (answering the question):** yes, it's naive RAG. Each query is embedded once (bge-base) and searched by pgvector cosine top-k. There is a similarity gate but no hybrid/BM25, no reranker and no query rewriting. Chunks are clause-level, and lettered items become their own chunks (`rag/chunking.py`). Recorded params:
- `rag_strategy = "naive rag"`
- `chunk_strategy = "clause-level chunk"` (item-split noted in the run description)

## Changes

### 0. Save this plan
- Write this plan into the repo as `plans/rag-eval-langfuse-judge.md`. It's a new folder and is committed with the work.

### 1. Config: `src/ai_service/config.py`
- Add `langfuse_public_key: SecretStr = ""`, `langfuse_secret_key: SecretStr = ""` and `langfuse_base_url: str = ""`. These match the existing `.env` names: LANGFUSE_PUBLIC_KEY / SECRET_KEY / BASE_URL.
- Add `rag_strategy: str = "naive rag"` and `chunk_strategy: str = "clause-level chunk"` as labeled run params.
- Add property `langfuse_enabled` (true when both keys and the URL are set).
- Add the new keys, empty, to `.env.example`.

### 2. Dependency
- Run `uv add langfuse` (SDK v3, OTel-based). It provides `langfuse.langchain.CallbackHandler`, datasets and `run_experiment`. Confirm the exact v3 API names against the installed package when implementing.

### 3. Langfuse wiring: new `src/ai_service/ops/tracing.py`
- `get_langfuse(settings) -> Langfuse | None`: builds a client explicitly with `public_key`, `secret_key` and `host=settings.langfuse_base_url`. Returns None when it's not configured, so tracing stays optional and tests/CI need no keys.
- `langfuse_callbacks(settings) -> list`: returns `[CallbackHandler()]` or `[]`.
- Best-effort, like `ops/events.py`: any exception logs and returns None or `[]`, and never breaks a request.

### 4. Runtime graph tracing: `ui/app.py` and `ui/handlers.py`
- `make_submit_handler(graph, callbacks=())` and `make_resume_handler(..., callbacks=())` merge into the existing config `{"configurable": {"thread_id": ...}, "callbacks": [...], "metadata": {"langfuse_session_id": thread_id}}`. A Langfuse session then equals one chat thread.
- `create_app` passes `langfuse_callbacks(settings)`. The `build_graph` DI seam doesn't change, and nodes/services stay free of Langfuse imports.
- `scripts/run_eval.py`: pass the same callbacks plus `langfuse_session_id=eval-<case>`, so e2e eval runs are traced too.
- Call `langfuse.flush()` at exit (atexit in the app, at the end of scripts).

### 5. Retriever seam: `src/ai_service/rag/retriever.py`
- Pull out `rank_chunks(query, *, k, settings, engine) -> list[RetrievedChunk]`: the raw ranked rows, with no threshold.
- `search_policy` becomes `rank_chunks` plus the existing threshold filter, so behaviour is unchanged.
- The eval retrieves once at k=10 and then computes every top_k and threshold combination offline from those scores. The sweep is free: one embed and one query per question.

### 6. Gold dataset: new `evals/retrieval.jsonl`
- About 30 rows: `{"id","query","relevant":["2.1","7"],"kind":"positive"|"negative"}`. Positive rows must list the complete set of relevant policy clauses for that query, not just one expected answer clause. Negative rows use `relevant: []` and mean the policy document does not contain a reliable answer to the query.
- Relevance is evaluated at the clause level, not the chunk level. A gold parent clause such as `2.1` matches its children such as `2.1(b)`; a child gold clause does not match its parent or sibling. Deduplicate retrieved clause IDs before counting hits so multiple chunks from one clause cannot inflate precision or recall.
- `k` counts ranked chunks as returned by the retriever. Metric relevance is counted over unique canonical clauses represented in those top-k chunks. Document this choice because rank positions are chunks while the relevance denominator is clauses.
- About 24 positives cover every SRC-001 section. Paraphrases and colloquial wording come from the real clause list, pulled with `SELECT DISTINCT clause_no, section_title FROM app.knowledge_chunks`. Reuse the 6 positive policy queries from `evals/dataset.jsonl`.
- About 6 negatives: off-doc questions (warranty, laptop specs, store hours) plus nonsense. Expected: below the threshold.

### 7. Eval runner: new `scripts/run_retrieval_eval.py`
- Pure metric functions go in `src/ai_service/rag/metrics.py` (no DB), so they can be unit tested:
  - `hit_at_k`, `precision_at_k`, `recall_at_k`, `reciprocal_rank`, `relevant(clause_no, gold)`
  - `sweep(results, ks, thresholds)`
- CLI: `--dataset evals/retrieval.jsonl --k 10 --thresholds 0.45:0.70:0.025 --run-name ... [--no-langfuse] [--write-docs]`
- Metric definitions (computed per positive query, then macro-averaged):
  - `hit@k`: 1 if at least one relevant clause appears in the first k ranked chunks, otherwise 0.
  - `precision@k`: unique relevant clauses represented in the first k chunks divided by k. Missing slots are non-relevant; duplicate chunks from one clause count once.
  - `recall@k`: unique relevant clauses represented in the first k chunks divided by the number of gold relevant clauses for that query.
  - `MRR`: reciprocal rank of the first relevant chunk; 0 when none is retrieved. Rank uses the original chunk position.
- Metrics at the configured (top_k, threshold):
  - hit@1/3/5, precision@1/3/5, recall@1/3/5, MRR
  - `false_fallback_rate`: fraction of positive queries for which the threshold gate returns no chunks.
  - `false_answer_rate`: fraction of negative queries for which at least one chunk passes the gate. This measures the retrieval gate, not whether a generated answer is false.
  - mean top-1 score for positives and for negatives (score separation)
- Langfuse logging:
  - The checked-in JSONL is the label source of truth. If mirrored to Langfuse dataset `rag-retrieval-src001`, upsert by item id and record the dataset content hash in run metadata for reproducibility.
  - Run it as a Langfuse experiment. Each item gets a `retrieval` span whose input is the query and whose output is the ranked clauses and scores, with item-level scores hit@1, hit@5, rr, recall@5 and correct_gate.
  - Item-level scores include hit@k, precision@k, recall@k, reciprocal rank and gate outcome; run-level scores are the macro aggregates above.
  - Run metadata: `rag_strategy`, `chunk_strategy`, `top_k`, `similarity_threshold`, `embedding_model`, `n_chunks`, `git_sha`.
- Console prints a summary table plus the threshold sweep table. Do not select a threshold by maximizing raw accuracy on a potentially imbalanced positive/negative set. Report false-fallback and false-answer rates separately, and choose/report a threshold against an explicit operating objective (for example, a maximum false-answer rate with the best positive coverage). Never change the production setting automatically.
- `--write-docs` writes `docs/retrieval-eval.md`, using the same style as `write_report` in `run_eval.py`.

### 7b. Answer-quality judging: new `scripts/run_answer_eval.py`
Retrieval metrics alone don't show whether the generated answer is grounded. This adds answer judging for the policy_qa path only (the refund path is templated and stays deterministic).
- For each positive in `evals/retrieval.jsonl`, run the real graph policy path. That's `make_retrieve_policy_node` in `agent/nodes/policy.py`, then the answer node, through `build_runtime_graph`. Capture the `retrieved` chunks and the final answer from state.
- **Deterministic checks (always run, no LLM):**
  - `citation_validity`: every `[SRC-001 §x]` cited in the answer must be among the retrieved chunks' clause_nos.
  - `citation_present`: the answer cites at least one clause.
  - `gold_cited`: at least one cited clause matches the gold prefix.
  - Negatives must give the templated fallback ("reliable policy basis").
- **LLM-as-judge.** Put it in new `src/ai_service/evals/judge.py`, with the judge injected so tests can fake it.
  - Model: DeepSeek in JSON mode. The prompt must contain "json" (a DeepSeek quirk). temperature=0.
  - Rubric scored 1–5, each with a one-line reason:
    - **faithfulness**: every claim is supported by the retrieved context; no outside knowledge.
    - **answer_relevance**: the answer addresses the user's question.
    - **context_relevance**: the retrieved chunks are on-topic for the query.
  - Pydantic schema validation of the judge output. A malformed response scores `null` and is counted as a judge error rather than crashing the run.
  - Prompts are versioned (`JUDGE_PROMPT_VERSION`) and recorded as run metadata.
- **Langfuse.**
  - Each answer trace (already traced via the callback from step 4) gets scores attached with `langfuse.create_score(trace_id=..., name="faithfulness", value=..., comment=reason)`, plus the deterministic checks.
  - Run metadata includes the same RAG params plus `judge_model` and `judge_prompt_version`.
- **Calibration.** Add `evals/judge_calibration.jsonl` with about 10 hand-labeled (query, context, answer, human_faithfulness) rows, including 2–3 deliberately unfaithful answers with injected unsupported claims. `--calibrate` reports judge vs. human agreement, so the judge is trusted only where it matches the human labels.
- Output: console table with mean scores and pass rates (faithfulness ≥4), plus a `--write-docs` section in `docs/retrieval-eval.md`.
- Cost: about 24 answer calls plus 24 judge calls per run, cents with DeepSeek. Not part of pytest.

### 8. Tests
- New `tests/unit/test_retrieval_metrics.py`: hit/recall/RR on hand-built rankings, prefix matching, and the sweep on fixed scores (including threshold boundary equality, `>=`).
- New `tests/unit/test_judge.py`, all with fakes:
  - Citation extraction and validity.
  - The judge parses well-formed JSON, and malformed JSON gives `null` plus a judge error.
  - The prompt contains "json".
- New `tests/unit/test_tracing.py`: `get_langfuse` returns None without keys, and the handler config merge keeps `thread_id`.
- Existing integration retrieval tests stay as they are and must still pass after the `rank_chunks` refactor.

### 9. Docs
- README eval section: how to run the retrieval eval, which metrics it reports, and a pointer to Langfuse.
- CLAUDE.md commands: add `run_retrieval_eval.py`, and note that Langfuse is optional and enabled by env.

## Note
The worktree has no `.env`; it is in the main repo root. Either copy `.env` into the worktree or run the scripts from there. pydantic-settings reads `.env` from the current directory.

## Verification
1. `uv run pytest -m "not integration"` and `uv run ruff check .`
2. `docker compose up -d` and `uv run pytest`: integration retrieval tests still green.
3. `uv run python scripts/run_retrieval_eval.py --write-docs`: metrics table and sweep print, `docs/retrieval-eval.md` is written, and the run with its metadata, item traces and scores appears in Langfuse.
4. Run again with `RETRIEVAL_TOP_K=3`. A second run appears and the two compare side by side.
5. `uv run python -m ai_service.ui.app` and ask a policy question. The trace appears in Langfuse with the thread_id as its session.
6. `uv run python scripts/run_answer_eval.py --calibrate`: judge scores attach to the traces in Langfuse, and judge vs. human agreement is reported.
7. `uv run python scripts/run_eval.py`: still 27/27, now traced.
