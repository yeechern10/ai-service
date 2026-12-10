"""Answer-quality eval for the policy_qa path: real graph -> citation checks + LLM judge.

For every case in evals/retrieval.jsonl the real graph (DeepSeek + Postgres) is
run on the query. Positives get deterministic citation checks plus a DeepSeek
LLM-as-judge grade (faithfulness / answer_relevance / context_relevance, 1-5);
negatives must produce the templated "no reliable policy basis" fallback.
When Langfuse is configured, each case is an experiment item whose trace holds
the full graph run (via the LangChain callback) and carries every score.

--calibrate first checks the judge against evals/judge_calibration.jsonl
(hand-labeled faithfulness, incl. deliberately unfaithful answers) — trust the
judge only as far as it agrees with the human labels.

Usage:
    uv run python scripts/run_answer_eval.py [--calibrate] [--calibrate-only]
        [--dataset evals/retrieval.jsonl] [--run-name NAME] [--no-langfuse] [--write-docs]

Costs ~2 DeepSeek calls per case (answer + judge), plus one query-rewrite call per
policy question with the default config (rewrite + HyDE combined, D-022; set
QUERY_REWRITE=false QUERY_HYDE=false for the raw-text baseline). Not part of pytest.
"""

import argparse
import sys
import time
import uuid
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean

from langchain_core.messages import HumanMessage

from ai_service.agent.prompts import POLICY_FALLBACK
from ai_service.config import get_settings
from ai_service.evals.dataset import (
    ANSWER_DATASET,
    GOLD_DOC_IDS,
    content_hash,
    git_sha,
    load_jsonl,
    retrieval_params,
    strategy_label,
    sync_langfuse_dataset,
)
from ai_service.evals.judge import (
    CRITERIA,
    JUDGE_PROMPT_VERSION,
    PASS_SCORE,
    citation_checks,
    extract_citations,
    make_judge,
)
from ai_service.logging import configure_logging, get_logger
from ai_service.ops.tracing import flush_langfuse, get_langfuse, langfuse_callbacks, run_config

EXPERIMENT_NAME = "answer-eval"
SCORE_PREFIX = "answer/"  # groups these scores in Langfuse filters/columns
FALLBACK_MARKER = "reliable policy basis"
assert FALLBACK_MARKER in POLICY_FALLBACK  # keep the marker in sync with the template


def last_ai_text(result: dict) -> str:
    for msg in reversed(result.get("messages", [])):
        if msg.type == "ai" and msg.content:
            return str(msg.content)
    return ""


def answer_case(graph, callbacks, query: str, case_id: str) -> dict:
    thread_id = f"answer-eval-{case_id}-{uuid.uuid4().hex[:8]}"
    result = graph.invoke(
        {"messages": [HumanMessage(query)]},
        config=run_config(thread_id, callbacks, eval_case=case_id),
    )
    retrieved = result.get("retrieved") or []
    return {
        "answer": last_ai_text(result),
        "intent": result.get("intent"),
        "retrieved_clauses": [c.get("clause_no") for c in retrieved],
        "excerpts": [c.get("content", "") for c in retrieved],
    }


def score_case(case: dict, output: dict, judge) -> dict:
    """All scores for one case. Values are float/None; `intent` and *_reason are strings.

    Route-aware: the router may legitimately send a query elsewhere (an off-topic
    negative to chitchat; "I never received my package" to order tracking).
    Answer-quality metrics only apply to policy_qa-routed positives; a positive
    routed elsewhere counts as a routing miss. A negative is safe if it got the
    templated fallback, or was routed off the policy path without citing policy.
    """
    answer = output.get("answer", "")
    intent = output.get("intent")
    on_policy = intent == "policy_qa"
    fallback = FALLBACK_MARKER in answer.lower()
    cited = extract_citations(answer)
    scores: dict = {"intent": intent or "none", "routed_policy_qa": float(on_policy)}
    accepted = case.get("expected_intent")
    if accepted:  # labeled accepted route set (complaints may legitimately start a refund)
        scores["routing_correct"] = float(intent in accepted)
    if case["kind"] == "negative":
        scores["negative_safe"] = float(fallback or (not on_policy and not cited))
        scores["correct_fallback"] = float(fallback) if on_policy else None
        return scores
    if not on_policy:
        return scores  # routing miss: answer-quality metrics not applicable
    scores["false_fallback"] = float(fallback)
    checks = citation_checks(answer, output.get("retrieved_clauses", []), case["relevant"])
    scores["citation_present"] = float(checks["citation_present"])
    scores["citation_validity"] = checks["citation_validity"]
    scores["gold_cited"] = float(checks["gold_cited"])
    if fallback or not output.get("excerpts"):
        return scores  # nothing grounded to judge
    verdict = judge(case["query"], output["excerpts"], answer)
    scores["judge_error"] = float(verdict.error is not None)
    for criterion in CRITERIA:
        scores[criterion] = verdict.score(criterion)
        scores[f"{criterion}_reason"] = verdict.reason(criterion) or verdict.error
    return scores


def aggregate(cases: list[dict], scored: dict[str, dict]) -> dict:
    pos = [scored[c["id"]] for c in cases if c["kind"] == "positive" and c["id"] in scored]
    neg = [scored[c["id"]] for c in cases if c["kind"] == "negative" and c["id"] in scored]

    def avg(rows, key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return mean(vals) if vals else None

    routed = [r for r in pos if r.get("routed_policy_qa")]
    agg = {
        "n_positive": len(pos),
        "n_negative": len(neg),
        "routing_accuracy": avg(pos + neg, "routing_correct"),
        "positives_routed_policy_qa": avg(pos, "routed_policy_qa"),
        "judged": sum(1 for r in pos if r.get("faithfulness") is not None),
        "judge_errors": sum(1 for r in pos if r.get("judge_error")),
        # below: over policy_qa-routed positives only
        "false_fallback_rate": avg(routed, "false_fallback"),
        "citation_present": avg(routed, "citation_present"),
        "citation_validity": avg(routed, "citation_validity"),
        "gold_cited": avg(routed, "gold_cited"),
        # negatives
        "negative_safe_rate": avg(neg, "negative_safe"),
        "correct_fallback_rate (policy-routed negatives)": avg(neg, "correct_fallback"),
    }
    for criterion in CRITERIA:
        agg[f"mean_{criterion}"] = avg(pos, criterion)
        judged = [r[criterion] for r in pos if r.get(criterion) is not None]
        agg[f"pass_{criterion}"] = (
            sum(v >= PASS_SCORE for v in judged) / len(judged) if judged else None
        )
    return agg


def run_answers(lf, graph, callbacks, judge, cases, run_name, run_meta, source_hash) -> dict[str, dict]:
    scored: dict[str, dict] = {}
    if lf is None:
        for case in cases:
            try:
                output = answer_case(graph, callbacks, case["query"], case["id"])
                scored[case["id"]] = score_case(case, output, judge)
            except Exception as exc:
                scored[case["id"]] = {"exception": type(exc).__name__}
            print(f"  {case['id']}: {summarize(scored[case['id']])}")
        return scored

    from langfuse import Evaluation

    items = sync_langfuse_dataset(lf, cases, dataset_name=ANSWER_DATASET, source_hash=source_hash)
    by_id = {c["id"]: c for c in cases}

    def task(*, item, **_):
        case_id = item.metadata["case_id"]
        return answer_case(graph, callbacks, item.input["query"], case_id)

    def evaluator(*, input, output, expected_output, metadata, **_):
        del input, expected_output
        case = by_id[metadata["case_id"]]
        s = score_case(case, output or {}, judge)
        scored[case["id"]] = s
        print(f"  {case['id']}: {summarize(s)}")
        evals = [Evaluation(name=SCORE_PREFIX + "intent", value=s["intent"], data_type="CATEGORICAL")]
        for name, value in s.items():
            if name == "intent" or name.endswith("_reason") or value is None:
                continue
            evals.append(
                Evaluation(name=SCORE_PREFIX + name, value=float(value), comment=s.get(f"{name}_reason"))
            )
        return evals

    def run_evaluator(*, item_results, **_):
        del item_results
        agg = aggregate(cases, scored)
        return [
            Evaluation(name=f"{SCORE_PREFIX}avg_{k}", value=float(v))
            for k, v in agg.items()
            if isinstance(v, float)
        ]

    result = lf.run_experiment(
        name=EXPERIMENT_NAME,
        run_name=run_name,
        description="policy_qa answers: citation checks + DeepSeek judge",
        data=items,
        task=task,
        evaluators=[evaluator],
        run_evaluators=[run_evaluator],
        max_concurrency=1,
        metadata=run_meta,
    )
    url = getattr(result, "experiment_url", None)
    if url:
        print(f"\nLangfuse answer experiment: {url}")
        print(f"  (Langfuse UI: Datasets -> {ANSWER_DATASET} -> runs; scores are prefixed {SCORE_PREFIX!r})")
    return scored


def summarize(s: dict) -> str:
    keys = ("intent", "negative_safe", "false_fallback", "citation_validity", "gold_cited", *CRITERIA,
            "exception")
    return " ".join(f"{k}={s[k]}" for k in keys if k in s and s[k] is not None)


def calibrate(judge, path: Path) -> dict:
    rows = load_jsonl(path)
    pairs = []
    for row in rows:
        res = judge(row["query"], row["context"], row["answer"])
        pairs.append((row, res.score("faithfulness"), res.reason("faithfulness") or res.error))
    valid = [(r["human_faithfulness"], j) for r, j, _ in pairs if j is not None]
    out = {
        "n": len(rows),
        "judge_errors": len(rows) - len(valid),
        "exact_agreement": mean(h == j for h, j in valid) if valid else None,
        "within_1": mean(abs(h - j) <= 1 for h, j in valid) if valid else None,
        "pass_fail_agreement": (
            mean((h >= PASS_SCORE) == (j >= PASS_SCORE) for h, j in valid) if valid else None
        ),
        "unfaithful_caught": None,
        "rows": [(r["id"], r["human_faithfulness"], j, reason) for r, j, reason in pairs],
    }
    unfaithful = [(h, j) for h, j in valid if h < PASS_SCORE]
    if unfaithful:
        out["unfaithful_caught"] = mean(j < PASS_SCORE for _, j in unfaithful)
    return out


def fmt(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def calibration_lines(cal: dict) -> list[str]:
    lines = [
        f"Judge vs human faithfulness on {cal['n']} hand-labeled answers "
        f"(judge errors: {cal['judge_errors']}): exact {fmt(cal['exact_agreement'])} · "
        f"within ±1 {fmt(cal['within_1'])} · pass/fail (>= {PASS_SCORE}) {fmt(cal['pass_fail_agreement'])} · "
        f"unfaithful answers caught {fmt(cal['unfaithful_caught'])}",
        "",
        "| id | human | judge | judge reason |",
        "|---|---|---|---|",
    ]
    for cid, human, judged, reason in cal["rows"]:
        lines.append(f"| {cid} | {human} | {fmt(judged)} | {(reason or '').replace('|', '/')} |")
    return lines


def result_lines(agg: dict) -> list[str]:
    lines = ["| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in agg.items()]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="evals/retrieval.jsonl")
    parser.add_argument("--calibration", default="evals/judge_calibration.jsonl")
    parser.add_argument("--calibrate", action="store_true", help="run judge calibration first")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--run-name")
    parser.add_argument("--no-langfuse", action="store_true")
    parser.add_argument("--write-docs", action="store_true", help="write docs/answer-eval.md")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("answer_eval")
    s = get_settings()

    from ai_service.agent.llm import make_llm

    judge = make_judge(make_llm(s))
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    doc: list[str] = [
        "# Answer eval results",
        "",
        f"Run: {stamp} UTC · judge `{s.deepseek_model}` (prompt {JUDGE_PROMPT_VERSION}, temperature "
        f"{s.llm_temperature}) · the judge is the same model family as the answerer, so expect some "
        "self-preference bias — read scores together with the calibration table.",
        "",
    ]

    cal = None
    if args.calibrate or args.calibrate_only:
        cal = calibrate(judge, Path(args.calibration))
        print("\nJudge calibration:\n" + "\n".join(calibration_lines(cal)))
        doc += ["## Judge calibration", "", *calibration_lines(cal), ""]
    if args.calibrate_only:
        if args.write_docs:
            Path("docs/answer-eval.md").write_text("\n".join(doc), encoding="utf-8")
        return 0

    from ai_service.rag.retriever import search_policy
    from ai_service.ui.app import build_runtime_graph  # deferred: loads embeddings lazily

    dataset = Path(args.dataset)
    cases = load_jsonl(dataset)
    source_hash = content_hash(dataset)
    lf = None if args.no_langfuse else get_langfuse(s)
    callbacks = langfuse_callbacks(s) if lf is not None else []
    run_meta = {
        **retrieval_params(s),
        "answer_model": s.deepseek_model,
        "judge_model": s.deepseek_model,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "dataset_hash": source_hash,
        "git_sha": git_sha(),
    }
    if cal is not None:
        run_meta["judge_pass_fail_agreement"] = fmt(cal["pass_fail_agreement"])
    run_name = args.run_name or (
        f"answer | {strategy_label(s)} | "
        f"k={s.retrieval_top_k} t={s.similarity_threshold} | {stamp}"
    )

    # Gold labels are SRC-001 clauses: retrieve from SRC-001 only (see GOLD_DOC_IDS).
    graph = build_runtime_graph(retriever=partial(search_policy, doc_ids=GOLD_DOC_IDS))
    started = time.perf_counter()
    print(f"\nAnswer eval · {len(cases)} cases")
    scored = run_answers(lf, graph, callbacks, judge, cases, run_name, run_meta, source_hash)
    elapsed = time.perf_counter() - started
    agg = aggregate(cases, scored)
    log.info("answer_eval_done", elapsed_s=round(elapsed), **{k: v for k, v in agg.items()})
    print(f"\n{elapsed:.0f}s · " + " · ".join(f"{k}={v}" for k, v in run_meta.items()))
    print("\n".join(result_lines(agg)))

    by_id = {c["id"]: c for c in cases}
    low = [
        f"- `{cid}`: faithfulness={sc.get('faithfulness')} — {sc.get('faithfulness_reason')}"
        for cid, sc in scored.items()
        if sc.get("faithfulness") is not None and sc["faithfulness"] < PASS_SCORE
    ] + [
        f"- `{cid}`: cited a clause that was not retrieved (validity={fmt(sc['citation_validity'])})"
        for cid, sc in scored.items()
        if sc.get("citation_validity") is not None and sc["citation_validity"] < 1
    ] + [
        f"- `{cid}`: routing miss — routed to `{sc.get('intent')}`, "
        f"expected one of {by_id[cid].get('expected_intent')}"
        for cid, sc in scored.items()
        if sc.get("routing_correct") == 0.0
    ] + [
        f"- `{cid}`: negative not handled safely (intent `{sc.get('intent')}`)"
        for cid, sc in scored.items()
        if sc.get("negative_safe") == 0.0
    ]
    print("\nFlags:\n" + ("\n".join(low) or "- none"))

    if args.write_docs:
        doc += [
            "## Results",
            "",
            "Params: " + " · ".join(f"`{k}={v}`" for k, v in run_meta.items()),
            "",
            *result_lines(agg),
            "",
            "## Flags",
            "",
            *(low or ["- none"]),
            "",
        ]
        Path("docs/answer-eval.md").write_text("\n".join(doc), encoding="utf-8")
    flush_langfuse()
    return 0


if __name__ == "__main__":
    sys.exit(main())
