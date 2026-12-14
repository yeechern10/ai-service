# Plan: incremental code-structure refactor and an opt-in Ollama provider

## Context
- **Request:** "rebuild and optimize" ai-service.
- **Your choices:**
  - Focus on **code structure only**, done **incrementally**: keep the one-graph architecture, the `build_graph` DI seam and all 12 hard constraints.
  - Add **Ollama `gemma4:e4b` as an opt-in agent LLM**. DeepSeek stays the default.
  - The **LLM judge stays on DeepSeek**.
  - **Paid evals are left to you.**
- **Where the work happens:**
  - Worktree `E:\Project\ai-service\.claude\worktrees\rebuild-optimize`, branch `worktree-rebuild-optimize`, based on local `main` @ 44fa10c.
  - Ollama 0.40.21 is running locally, and `gemma4:e4b` is pulled. It supports tools; thinking is on by default.
- **Why refactor:** the code works, but it has piled up the following problems.
  - `agent/nodes/refund.py` (374 lines) holds about 19 stage strings in an untyped dict, with 5 near-identical route functions. User text is built inline, outside `prompts.py`, and exceptions are swallowed silently.
  - Helpers are copied across nodes: thread_id ×6, timing ×5, LLM-failure handling, the sources panel.
  - `build_runtime_graph` lives in the UI module, so the eval scripts import Gradio.
  - The scripts hold about 650 lines of untested eval/ingest logic.
  - Unit tests write real `ops_events` and `human_tickets` rows whenever the DB is up.
  - Test fakes are duplicated across 4+ files.
- **Bugs found:**
  - `deepseek_base_url` is never passed to ChatDeepSeek.
  - **Refund state isn't reset between requests** (verified, `refund.py:94-130`). A second refund in the same thread reuses the old `reason_code`, `condition_confirmed` and `asked` flags. So eligibility and the idempotency key use the previous reason.
  - `needs_human_no_order` replies with the "unclear reason" text.

## Rules throughout
- **Commits:** one commit per sub-step, with `uv run ruff check . && uv run pytest` green before each.
- **Snapshots:** Phase 0 snapshots must stay unchanged. These cover SRC-001/all-doc chunker hashes, prompt bytes, refund outcome texts, the idempotency-key hex, graph topology and retriever SQL. Any snapshot change outside Phase 4 means **stop and ask**.
- **Checkpoint state:** refund stage values stay **plain strings** in checkpoint state (store `RefundStage.X.value`), so paused Postgres checkpoints still load.
- **Decision log:** `.agent/` is gitignored and lives in the main checkout. Edit `E:\Project\ai-service\.agent\decisions.md`: D-023 for the provider, D-024 for the behaviour fixes. Update `context.md` there as well.
- **Ollama runs:** I never run paid commands. Every local run sets `LLM_PROVIDER=ollama` explicitly.

## Phase 0: safety net (tests only)
- **Shared test helpers:**
  - `pyproject.toml`: pytest `pythonpath = ["tests"]`.
  - New `tests/fakes.py` replaces the duplicated fakes:
    - `FakeLLM`: replays replies or exceptions, records prompts, and supports `bind`/`bound`, `bind_tools`, `with_structured_output` and `usage_metadata`.
    - `FailingLLM`.
    - `make_chunk()` and `retrieval()`.
  - Existing tests switch to these fakes.
- **DB isolation:** new `tests/unit/conftest.py` with an autouse fixture. It patches `record_event` and `create_human_ticket` and yields the recorded events.
- **Move misplaced tests:** the integration-marked tests in `tests/unit/test_order_agent.py` and `test_human_feedback.py` go to `tests/integration/`.
- **Snapshots:** new `tests/unit/test_snapshots.py` covering the items listed under "Rules throughout".

## Phase 1: LLM provider
- **1a (bug fix):** pass `base_url=s.deepseek_base_url` in `agent/llm.py`, and add a test.
- **1b (provider switch):**
  - **`config.py`:** `llm_provider: Literal["deepseek","ollama"]="deepseek"`, `ollama_model="gemma4:e4b"`, `ollama_base_url`, `ollama_num_ctx=16384`, `ollama_keep_alive="30m"`, `ollama_timeout_s=120`. Add the properties `llm_model` and `llm_label`.
  - **`agent/llm.py`:**
    - `make_llm()` returns `BaseChatModel`, either `_make_deepseek` or `_make_ollama`.
    - `_make_ollama` lazily imports `ChatOllama(reasoning=False, num_ctx, keep_alive, client_kwargs={"timeout":…})`.
    - New `make_judge_llm()` always returns DeepSeek.
  - **Dependency:** `uv add "langchain-ollama>=1.0"`.
  - **Structured output:** no call-site change. ChatDeepSeek defaults to function_calling, and ChatOllama defaults to `json_schema` (grammar-constrained, which is the right choice for a 4B model). A guard test pins this.
  - **Scripts and eval metadata log the active model:**
    - Use `s.llm_label`/`s.llm_model` in `evals/dataset.py:80`, `run_retrieval_eval`, `run_rewrite_eval` and `run_eval`.
    - `run_answer_eval` uses `make_judge(make_judge_llm(s))` and logs the answerer and the judge separately.
  - **e2e:**
    - New `tests/e2e/conftest.py` with a per-provider skip gate: DeepSeek needs a key; Ollama needs `/api/tags` to list the model.
    - New free `tests/e2e/test_ollama_smoke.py` (marked slow, no DB). It covers plain invoke with no `<think>`, the router classifier, the reason classifier, a tool call, the combined rewriter, and a full `build_graph` run with fake retriever and tools.
  - **Unit test:** new `tests/unit/test_llm_factory.py`.
  - **Docs:**
    - `.env.example` gets `LLM_PROVIDER`/`OLLAMA_*`, plus a README note.
    - Log D-023.
    - In `context.md`, add the Ollama quirks and correct "tenacity" retries (the retries actually come from the OpenAI client).
- **Ollama baseline:** `LLM_PROVIDER=ollama uv run python scripts/run_eval.py`. Save its per-case results to the scratchpad; later phases are diffed against it.

## Phase 2: runtime module, shared helpers, prompt consolidation (pure moves)
- **New `agent/runtime.py`:**
  - `make_checkpointer` and `build_runtime_graph`, moved from `ui/app.py`.
  - The scripts import from here, so they stop loading Gradio. A test asserts gradio isn't imported.
- **New `agent/turns.py`:** `last_ai_text(...)` (keeping both current behaviours) and `interrupt_payload(...)`. Used by `ui/handlers.py`, `run_eval.py` and `run_answer_eval.py`.
- **New `agent/nodes/_common.py`:** `thread_id_of`, `elapsed_ms`, `MAX_HISTORY_MESSAGES`/`history()`, `sources_panel()` and `llm_failure()`. Nodes call `events.record_event` through the module, so the Phase 0 fixture shrinks to a single patch.
- **Prompts:**
  - Move `ORDER_SYSTEM` and `REASON_SYSTEM` into `agent/prompts.py`.
  - Replace the `rsplit` string surgery with a shared rules block. The prompt-byte snapshot must not change.
  - Delete the unused `SIMULATED_LABEL`.
  - New `ai_service/labels.py` holds `HISTORICAL_DATA_LABEL`, shared by prompts and `services/orders.py`. Services still import no agent code.

## Phase 3: refund workflow structure (no behaviour change, medium risk)
- **3a: types, routing and templates.**
  - **State types in `agent/state.py`:** `RefundStage(StrEnum)` with all 19 stages, a `RefundState` TypedDict, and `refund_of(state)`.
  - **Routing:**
    - `Node(StrEnum)` for node names.
    - The 5 `route_after_*` functions become wrappers over one stage→node table, keeping the names `graph.py` imports.
    - `path_map` on every `add_conditional_edges`.
    - The `build_graph` signature is unchanged.
  - **Idempotency key:** `services/refunds.py:make_idempotency_key()`, still called in `refund_eligibility`, which runs before the interrupt.
  - **Templates:** `_refund_outcome_text` moves to `prompts.render_refund_outcome`, and the stage→text table becomes `prompts.REFUND_STAGE_TEXT`.
  - **New `agent/classifiers.py`:** the router and reason LLM classifiers. `router.py` keeps only the deterministic heuristics.
  - **Test:** every stage is either routed or has reply text.
- **3b: logging.** Record `refund_error` events at the four silent `except` sites. This is ops-only; user text is unchanged.
- **Verify:**
  - The constraint 1–3 tests pass (`test_confirm_executes_exactly_once`, `test_decline_never_executes`, the resume-shape test) and the snapshots are unchanged.
  - **Manual checkpoint check:** pause ORD-2048 at the confirmation step on `main` with Ollama, then resume on the branch.

## Phase 4: behaviour fixes (each commit separate; logged as D-024)
- **4a: missing-order text.** New `REFUND_NO_ORDER` template for `needs_human_no_order`.
- **4b: reset refund state on a new request.** In `refund_collect`, use `refund = dict(refund_of(state)) if state.get("pending_action") else {}`. Write the failing test first: damaged → decline, then wrong_item. The summary and key must reflect wrong_item.
- **4c (optional): clear stale refund state.** The router clears `refund` on a new turn whose intent isn't refund or human, so a later human handoff isn't mislabelled as refund review.
- **4d: UI handlers.**
  - The resume handler records the missing `turn` event.
  - The ops token is compared with `hmac.compare_digest`.
  - A shared `_invoke_turn` serves both submit and resume.

## Phase 5: RAG and config cleanup (no behaviour change)
- **Shared types:** `GateMode` and `RagStrategy` are defined once in `config.py`, plus a `Settings.is_hybrid` property.
- **Retriever:**
  - Share one active-chunks FROM/JOIN fragment.
  - **Keep both doc-filter styles.** The HNSW index makes their query plans differ. The SQL snapshot must match.
  - Delete the dead `clear_bm25_cache`.
- **Embeddings:** `get_model`/`embed_*` honour the settings passed in.
- **Chunker (optional):** the `make()` dedup in `_clause_chunks`, only if the golden hash is unchanged.

## Phase 6: scripts into library code, with unit tests
- **New modules:**
  - `evals/report.py` (`fmt`).
  - `evals/answer.py` (score/aggregate/calibrate).
  - `evals/retrieval.py` (to_result, markdown lines).
  - `evals/e2e.py` (run_case, report).
  - `rag/ingest.py` (`ingest_source`; the engine stays a parameter, so the owner role is still chosen by the script).
- **Extend** `evals/rewrite.py` with `run_once`, `pooled`, `calibrate` and `decision_lines`.
- **Scripts keep only:** argparse and wiring.
- **New unit tests** for the moved pure logic.

## Phase 7: tidy-up
- **Dependency:** drop the unused `tenacity` and run `uv lock`.
- **Docs:** final `context.md` update covering the runtime module, test layout and Ollama quirks.

## Deliberately skipped
Each of these is too risky for the payoff, or touches a contract:
- the eligibility if-chain rewrite (money path; its strings are persisted in `eligibility_snapshot`);
- grouping the `build_graph` kwargs (hard constraint 10);
- splitting `refund.py` into a package;
- mixins for the DB models (DDL drift);
- removing `AgentState.needs_human` (old checkpoints carry it);
- merging retriever filters (HNSW);
- tenacity retries for Ollama.

## Verification
| When | Command | Cost |
|---|---|---|
| Every commit | `uv run ruff check . && uv run pytest` (DB up: `docker compose up -d`) and `uv run pytest -m "not integration"` | free |
| Phase 1+ | `uv run pytest -m slow tests/e2e/test_ollama_smoke.py` | free (local) |
| Phases 1, 3, 4, 6 | `LLM_PROVIDER=ollama PYTHONUTF8=1 uv run python scripts/run_eval.py`, diffed against the Phase 1 baseline (only Phase 4's intended cases may differ) | free; truncates `app.simulated_refunds` as usual |
| Phases 5, 6 | `QUERY_REWRITE=false QUERY_HYDE=false PYTHONUTF8=1 uv run python scripts/run_retrieval_eval.py --no-langfuse`, which must reproduce hit@5 0.731 / recall 0.712 / MRR 0.635 / FF 0.231 / FA 0.167 | free |
| Phase 6 | Corpus fingerprint before and after `ingest_policy.py --doc SRC-001` must be unchanged | free |
| Phase 3 | Manual paused-refund resume across `main` → branch | free |

**Paid evals for you to run (I won't run them):**
- **Before:** on `main`, run `uv run python scripts/run_eval.py` and `uv run pytest -m slow tests/e2e` as the DeepSeek baseline.
- **After 1a:** one `run_eval.py` to confirm the DeepSeek endpoint still works.
- **At the end, on the branch:**
  - `run_eval.py`, which should match the baseline except for the Phase 4 cases;
  - `pytest -m slow tests/e2e` (55 tests);
  - `run_answer_eval.py`, compared with `docs/answer-eval.md`: citation validity 1.0, faithfulness 5/5, gold-cited 1.000.
- **Not needed:** `run_rewrite_eval.py`, because the rewriter prompt bytes are pinned by snapshots.
