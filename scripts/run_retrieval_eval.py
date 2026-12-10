"""Retrieval-metrics eval: gold clause labels -> real pgvector retrieval -> metrics.

Query rewriting follows the settings, and the DEFAULT is now rewrite + HyDE in
combined mode (D-022): every query first goes through the DeepSeek rewriter
(PAID, not deterministic); cases may carry a `history` of earlier turns
(evals/retrieval_multiturn.jsonl). For the deterministic, no-LLM raw-text
baseline set QUERY_REWRITE=false QUERY_HYDE=false (that is the only run that
writes docs/retrieval-eval.md; rewrite runs write a suffixed file). Each query is ranked ONCE at
--k (default 10); every (top_k, threshold) setting in the sweep is computed
offline from those scores. When Langfuse is configured the run is logged as a
Langfuse experiment on the dataset mirror of evals/retrieval.jsonl, with
per-item retriever spans + scores and run-level aggregate scores, tagged with
rag_strategy / hybrid_gate / chunk_strategy / top_k / similarity_threshold / embedding_model.

Usage:
    uv run python scripts/run_retrieval_eval.py [--dataset evals/retrieval.jsonl]
        [--k 10] [--thresholds 0.45:0.70:0.025] [--max-false-answer-rate 0.0]
        [--run-name NAME] [--no-langfuse] [--write-docs]

Override the evaluated production setting via env, e.g. RETRIEVAL_TOP_K=3,
RAG_STRATEGY="naive rag", HYBRID_GATE=query, QUERY_REWRITE=true, QUERY_HYDE=true.
To compare all four rewrite configurations side by side use scripts/run_rewrite_eval.py.
"""

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import text

from ai_service.agent.llm import make_llm
from ai_service.agent.query_rewrite import make_query_rewriter
from ai_service.config import get_settings
from ai_service.db.engine import make_owner_engine
from ai_service.evals.dataset import (
    content_hash,
    git_sha,
    load_jsonl,
    retrieval_dataset_name,
    retrieval_params,
    rewrite_label,
    strategy_label,
    sync_langfuse_dataset,
)
from ai_service.evals.rewrite import rank_case
from ai_service.logging import configure_logging, get_logger
from ai_service.ops.tracing import flush_langfuse, get_langfuse
from ai_service.rag.metrics import (
    REPORT_KS,
    QueryResult,
    evaluate_at,
    gate,
    item_metrics,
    parse_range,
    recommend_threshold,
    sweep,
)

EXPERIMENT_NAME = "retrieval-eval"
SCORE_PREFIX = "retrieval/"  # groups these scores in Langfuse filters/columns
SWEEP_KS = (1, 3, 5, 10)


def as_ranked(seq) -> tuple[tuple[str | None, float], ...]:
    """Normalize [[clause, score], ...] (JSON round-trips lists) into typed tuples."""
    return tuple((clause, float(score)) for clause, score in seq)


def to_result(case: dict, ranked) -> QueryResult:
    return QueryResult(
        id=case["id"], kind=case["kind"], gold=tuple(case["relevant"]), ranked=as_ranked(ranked)
    )


def count_chunks() -> int:
    with make_owner_engine().connect() as conn:
        return conn.execute(
            text("SELECT COUNT(*) FROM app.knowledge_chunks WHERE doc_id = 'SRC-001'")
        ).scalar_one()


def fmt(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def run_local(cases: list[dict], k: int, settings, rewriter) -> dict[str, QueryResult]:
    results = {}
    for case in cases:
        rc = rank_case(case, k=k, settings=settings, rewriter=rewriter)
        results[case["id"]] = to_result(case, rc.ranked)
    return results


def run_langfuse(
    lf, cases, k, settings, run_name: str, run_meta: dict, source_hash: str, rewriter,
    dataset_name: str, source: str,
):
    from langfuse import Evaluation

    items = sync_langfuse_dataset(
        lf, cases, dataset_name=dataset_name, source_hash=source_hash, source=source
    )
    by_case_id = {c["id"]: c for c in cases}
    top_k, thr, mode = settings.retrieval_top_k, settings.similarity_threshold, settings.gate_mode

    def task(*, item, **_):
        case = by_case_id[item.metadata["case_id"]]
        with lf.start_as_current_observation(
            name="retrieve_policy", as_type="retriever", input={"query": case["query"], "k": k}
        ) as span:
            rc = rank_case(case, k=k, settings=settings, rewriter=rewriter)
            ranked = rc.ranked
            served = gate(ranked, top_k, thr, mode)
            rewrite_meta = {}
            if rc.rewrite is not None:
                rewrite_meta = {
                    "rewritten_query": rc.rewrite.query,
                    "hyde": rc.rewrite.hyde_passage is not None,
                    "rewrite_llm_calls": rc.rewrite.llm_calls,
                    "rewrite_ms": rc.rewrite_ms,
                }
            span.update(
                output={"ranked": ranked, "served": served},
                metadata={
                    "top_k": top_k, "similarity_threshold": thr, "gate_mode": mode,
                    "rag_strategy": settings.rag_strategy,
                    "rrf_vector_weight": settings.rrf_vector_weight,
                    "rrf_bm25_weight": settings.rrf_bm25_weight,
                    **rewrite_meta,
                },
            )
        return {"ranked": ranked, "served": served}

    def evaluator(*, input, output, expected_output, metadata, **_):
        del input  # protocol signature
        r = QueryResult(
            id=(metadata or {}).get("case_id", "?"),
            kind=expected_output["kind"],
            gold=tuple(expected_output["relevant"]),
            ranked=as_ranked((output or {}).get("ranked", [])),
        )
        m = item_metrics(r, top_k, thr, gate_mode=mode)
        return [
            Evaluation(name=SCORE_PREFIX + name, value=float(v))
            for name, v in m.items()
            if v is not None and name != "gate_passed"
        ]

    def run_evaluator(*, item_results, **_):
        rs = [
            QueryResult(
                id=ir.item.metadata["case_id"],
                kind=ir.item.expected_output["kind"],
                gold=tuple(ir.item.expected_output["relevant"]),
                ranked=as_ranked((ir.output or {}).get("ranked", [])),
            )
            for ir in item_results
        ]
        agg = evaluate_at(rs, top_k, thr, gate_mode=mode)
        return [
            Evaluation(name=f"{SCORE_PREFIX}avg_{name}", value=float(v))
            for name, v in agg.items()
            if isinstance(v, float) and name not in ("threshold",)
        ]

    result = lf.run_experiment(
        name=EXPERIMENT_NAME,
        run_name=run_name,
        description=f"{strategy_label(settings)} / {settings.chunk_strategy} / top_k={top_k} / t={thr}",
        data=items,
        task=task,
        evaluators=[evaluator],
        run_evaluators=[run_evaluator],
        max_concurrency=1,  # one embedding model, keep it single-threaded and ordered
        metadata=run_meta,
    )
    by_id = {c["id"]: c for c in cases}
    results = {}
    for ir in result.item_results:
        case = by_id[ir.item.metadata["case_id"]]
        results[case["id"]] = to_result(case, (ir.output or {}).get("ranked", []))
    return results, getattr(result, "experiment_url", None)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="evals/retrieval.jsonl")
    parser.add_argument("--k", type=int, default=10, help="ranking depth retrieved once per query")
    parser.add_argument("--thresholds", default="0.45:0.70:0.025")
    parser.add_argument("--max-false-answer-rate", type=float, default=0.0,
                        help="operating objective for the threshold recommendation")
    parser.add_argument("--run-name")
    parser.add_argument("--no-langfuse", action="store_true")
    parser.add_argument("--write-docs", action="store_true", help="write docs/retrieval-eval.md")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("retrieval_eval")
    s = get_settings()
    dataset = Path(args.dataset)
    lf_dataset = retrieval_dataset_name(dataset)
    cases = load_jsonl(dataset)
    k = max(args.k, s.retrieval_top_k, *SWEEP_KS)
    source_hash = content_hash(dataset)
    run_meta = {
        **retrieval_params(s),
        "n_chunks": str(count_chunks()),
        "ranking_depth": str(k),
        "dataset": str(dataset.as_posix()),
        "dataset_hash": source_hash,
        "git_sha": git_sha(),
    }
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    run_name = args.run_name or (
        f"retrieval | {strategy_label(s)} | {s.chunk_strategy} | "
        f"k={s.retrieval_top_k} t={s.similarity_threshold} | {stamp}"
    )

    rewriter = make_query_rewriter(make_llm(s), s) if (s.query_rewrite or s.query_hyde) else None
    if rewriter is not None:
        print(f"NOTE: query rewriting is on ({strategy_label(s)}): this run calls DeepSeek "
              f"({s.deepseek_model}) for every query — paid and not deterministic.")
    started = time.perf_counter()
    lf = None if args.no_langfuse else get_langfuse(s)
    url = None
    if lf is not None:
        results, url = run_langfuse(
            lf, cases, k, s, run_name, run_meta, source_hash, rewriter,
            dataset_name=lf_dataset, source=dataset.as_posix(),
        )
    else:
        log.info("langfuse_disabled_running_locally")
        results = run_local(cases, k, s, rewriter)
    elapsed = time.perf_counter() - started
    ordered = [results[c["id"]] for c in cases if c["id"] in results]

    current = evaluate_at(ordered, s.retrieval_top_k, s.similarity_threshold, gate_mode=s.gate_mode)
    rows = sweep(ordered, SWEEP_KS, parse_range(args.thresholds), gate_mode=s.gate_mode)
    rec = recommend_threshold(rows, s.retrieval_top_k, args.max_false_answer_rate)

    print_report(current, rows, rec, ordered, s, run_meta, args.max_false_answer_rate, elapsed, url)
    if url:
        print(f"  (Langfuse UI: Datasets -> {lf_dataset} -> runs; scores prefixed {SCORE_PREFIX!r})")
    if args.write_docs:
        write_docs(current, rows, rec, ordered, s, run_meta, args.max_false_answer_rate, stamp)
    flush_langfuse()
    return 0


def summary_lines(current: dict) -> list[str]:
    lines = ["| Metric | @1 | @3 | @5 |", "|---|---|---|---|"]
    for name in ("hit", "precision", "recall"):
        lines.append(f"| {name} | " + " | ".join(fmt(current[f"{name}@{k}"]) for k in REPORT_KS) + " |")
    lines += [
        "",
        "| Gate / ranking | Value |",
        "|---|---|",
        f"| MRR | {fmt(current['mrr'])} |",
        f"| false_fallback_rate (positives gated out) | {fmt(current['false_fallback_rate'])} |",
        f"| false_answer_rate (negatives passing gate) | {fmt(current['false_answer_rate'])} |",
        f"| mean best score in top_k, positives | {fmt(current['mean_top1_positive'])} |",
        f"| mean best score in top_k, negatives | {fmt(current['mean_top1_negative'])} |",
    ]
    return lines


def sweep_lines(rows: list[dict], top_k: int) -> list[str]:
    lines = [
        f"| threshold | hit@{top_k} | precision@{top_k} | recall@{top_k} | MRR "
        "| false_fallback | false_answer |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["top_k"] != top_k:
            continue
        lines.append(
            f"| {r['threshold']:.3f} | {fmt(r['hit'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
            f"{fmt(r['mrr'])} | {fmt(r['false_fallback_rate'])} | {fmt(r['false_answer_rate'])} |"
        )
    return lines


def topk_lines(rows: list[dict], threshold: float) -> list[str]:
    lines = ["| top_k | hit | precision | recall | MRR |", "|---|---|---|---|---|"]
    for r in rows:
        if abs(r["threshold"] - threshold) < 1e-9:
            lines.append(
                f"| {r['top_k']} | {fmt(r['hit'])} | {fmt(r['precision'])} | "
                f"{fmt(r['recall'])} | {fmt(r['mrr'])} |"
            )
    return lines


def miss_lines(ordered: list[QueryResult], s) -> list[str]:
    lines = []
    for r in ordered:
        m = item_metrics(r, s.retrieval_top_k, s.similarity_threshold, gate_mode=s.gate_mode)
        top = ", ".join(f"{c}({sc:.2f})" for c, sc in r.ranked[:3])
        if r.kind == "positive" and m["hit@5"] == 0:
            lines.append(f"- `{r.id}` miss — gold {list(r.gold)}; top-3: {top}")
        elif r.kind == "negative" and m["gate_passed"]:
            lines.append(f"- `{r.id}` negative passed the gate — top-3: {top}")
    return lines or ["- none"]


def rec_line(rec, max_far: float, s) -> str:
    if rec is None:
        return (
            f"No threshold in the sweep keeps false_answer_rate <= {max_far:.2f} "
            f"at top_k={s.retrieval_top_k}."
        )
    return (
        f"Objective: false_answer_rate <= {max_far:.2f}, then minimise false_fallback_rate "
        f"(ties -> higher threshold). Recommended threshold at top_k={s.retrieval_top_k}: "
        f"**{rec['threshold']:.3f}** (false_fallback={fmt(rec['false_fallback_rate'])}, "
        f"false_answer={fmt(rec['false_answer_rate'])}); current setting {s.similarity_threshold}. "
        "Not applied automatically."
    )


def print_report(current, rows, rec, ordered, s, meta, max_far, elapsed, url) -> None:
    print(f"\nRetrieval eval · {len(ordered)} queries · {elapsed:.1f}s")
    print("  " + " · ".join(f"{k}={v}" for k, v in meta.items()))
    print(f"\nAt production setting top_k={s.retrieval_top_k}, threshold={s.similarity_threshold}:\n")
    print("\n".join(summary_lines(current)))
    print(f"\nThreshold sweep at top_k={s.retrieval_top_k}:\n")
    print("\n".join(sweep_lines(rows, s.retrieval_top_k)))
    print(f"\ntop_k sweep at threshold={s.similarity_threshold}:\n")
    print("\n".join(topk_lines(rows, s.similarity_threshold)) or "(threshold not on sweep grid)")
    print("\nMisses:\n" + "\n".join(miss_lines(ordered, s)))
    print("\n" + rec_line(rec, max_far, s))
    if url:
        print(f"\nLangfuse retrieval experiment: {url}")


def write_docs(current, rows, rec, ordered, s, meta, max_far, stamp) -> None:
    lines = [
        "# Retrieval eval results",
        "",
        f"Run: {stamp} UTC · {len(ordered)} queries "
        f"({sum(r.kind == 'positive' for r in ordered)} positive / "
        f"{sum(r.kind == 'negative' for r in ordered)} negative) · {strategy_label(s)} · "
        f"real pgvector + {s.embedding_model} · "
        + ("no LLM" if not (s.query_rewrite or s.query_hyde) else f"query rewriting via {s.deepseek_model}"),
        "",
        "Params: " + " · ".join(f"`{k}={v}`" for k, v in meta.items()),
        "",
        "Relevance is clause-level (gold `2.1` matches `2.1(b)`; never the reverse). `k` counts ranked "
        "chunks; relevant clauses are de-duplicated before counting, so one clause split into several "
        "chunks cannot inflate precision/recall. Metrics are macro-averaged over positive queries with "
        f"the similarity gate applied (gate_mode={s.gate_mode}). Scores are cosine similarity; "
        "hybrid RAG orders chunks by RRF, so scores need not descend.",
        "",
        f"## At production setting (top_k={s.retrieval_top_k}, threshold={s.similarity_threshold})",
        "",
        *summary_lines(current),
        "",
        f"## Threshold sweep (top_k={s.retrieval_top_k})",
        "",
        *sweep_lines(rows, s.retrieval_top_k),
        "",
        rec_line(rec, max_far, s),
        "",
        f"## top_k sweep (threshold={s.similarity_threshold})",
        "",
        *topk_lines(rows, s.similarity_threshold),
        "",
        "## Misses",
        "",
        *miss_lines(ordered, s),
        "",
    ]
    # Rewrite runs never overwrite the no-LLM baseline doc.
    suffix = rewrite_label(s).replace("+", "-").replace("/", "-")
    Path(f"docs/retrieval-eval{suffix}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
