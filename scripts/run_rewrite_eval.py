"""Compare query-rewrite configurations on the same cases and retrieval settings.

Configurations (each reported separately, never inferred from the others):
    baseline      no rewriting, no LLM (retrieval sees the latest message only)
    rewrite       standalone rewrite (latest turn + history -> one query)
    hyde          HyDE passage orders candidates; gate on the original query
    rewrite+hyde  rewrite, then HyDE from the rewritten query (two sequential calls)
    rewrite+hyde/combined  both in ONE json call (query_rewrite_hyde_mode=combined)

Datasets (separately labeled):
    evals/retrieval.jsonl            single-turn: no history, so it says nothing
                                     about history-aware rewriting
    evals/retrieval_multiturn.jsonl  follow-ups needing history, subject changes
                                     that must follow the latest turn, and
                                     unrelated / ambiguous / adversarial negatives
    evals/retrieval_negatives.jsonl  negatives only: near-miss platform questions
                                     answered by other docs (not SRC-001),
                                     unrelated, adversarial, ambiguous

LLM configs run --repeats times (rewrites are not deterministic); the baseline
runs once. Per dataset: mean [min-max] across repeats at the production gate.
Pooled calibration: per config and repeat, every case from every dataset is
pooled and the threshold is re-tuned (zero false answers, then fewest false
fallbacks), because rewritten queries score higher than raw text and the 0.55
threshold was tuned on raw text. The decision rule (D-022) is evaluated at the
end. Retrieval-level only; answer-level checks are scripts/run_answer_eval.py.

Every non-baseline configuration calls DeepSeek (PAID). Usage:
    uv run python scripts/run_rewrite_eval.py [--configs ...] [--datasets ...]
        [--repeats 5] [--thresholds 0.45:0.80:0.01] [--k 10]
        [--price-in 0.28] [--price-out 0.42] [--write-docs]
"""

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from ai_service.agent.llm import make_llm
from ai_service.agent.query_rewrite import make_query_rewriter
from ai_service.config import get_settings
from ai_service.evals.dataset import content_hash, git_sha, load_jsonl, retrieval_params, strategy_label
from ai_service.evals.rewrite import rank_case
from ai_service.logging import configure_logging
from ai_service.rag.metrics import (
    QueryResult,
    evaluate_at,
    item_metrics,
    parse_range,
    recommend_threshold,
    sweep,
)

BGE_RERANK = "BAAI/bge-reranker-base"
MINILM_RERANK = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# name -> (query_rewrite, query_hyde, query_rewrite_hyde_mode, rerank_model)
CONFIGS = {
    "baseline": (False, False, "sequential", ""),
    "rewrite": (True, False, "sequential", ""),
    "hyde": (False, True, "sequential", ""),
    "rewrite+hyde": (True, True, "sequential", ""),  # two calls
    "rewrite+hyde/combined": (True, True, "combined", ""),  # one json call
    # cross-encoder rerank experiments: same first stage, reordered by a cross-encoder
    "baseline+rerank-bge": (False, False, "sequential", BGE_RERANK),
    "baseline+rerank-minilm": (False, False, "sequential", MINILM_RERANK),
    "rewrite+rerank-bge": (True, False, "sequential", BGE_RERANK),  # no HyDE
    "rewrite+rerank-minilm": (True, False, "sequential", MINILM_RERANK),
    "combined+rerank-bge": (True, True, "combined", BGE_RERANK),
    "combined+rerank-minilm": (True, True, "combined", MINILM_RERANK),
}
CANDIDATE = "rewrite+hyde/combined"  # the config the decision rule is about
DEFAULT_DATASETS = [
    "evals/retrieval.jsonl", "evals/retrieval_multiturn.jsonl", "evals/retrieval_negatives.jsonl",
]


def fmt(v, digits: int = 3) -> str:
    if v is None:
        return "-"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def spread(values: list, digits: int = 3) -> str:
    """'mean [min-max]' (just the value when there is one, or all are equal)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    lo, hi, avg = min(vals), max(vals), mean(vals)
    if len(vals) == 1 or abs(hi - lo) < 1e-12:
        return f"{avg:.{digits}f}"
    return f"{avg:.{digits}f} [{lo:.{digits}f}-{hi:.{digits}f}]"


def tag_of(case: dict) -> str:
    return case.get("tag", case["kind"])


def settings_for(name: str, base):
    rewrite, hyde, mode, rerank_model = CONFIGS[name]
    return base.model_copy(
        update={"query_rewrite": rewrite, "query_hyde": hyde, "query_rewrite_hyde_mode": mode,
                "rerank_model": rerank_model}
    )


def uses_llm(name: str) -> bool:
    return CONFIGS[name][0] or CONFIGS[name][1]


def run_once(name, cases, k, base, llm, price_in, price_out) -> dict:
    """One pass of one config over one dataset."""
    s = settings_for(name, base)
    rewriter = make_query_rewriter(llm, s) if uses_llm(name) else None
    results, rows = [], []
    calls = tok_in = tok_out = failures = 0
    rewrite_ms, retrieval_ms = [], []
    for case in cases:
        rc = rank_case(case, k=k, settings=s, rewriter=rewriter)
        r = QueryResult(
            id=case["id"], kind=case["kind"], gold=tuple(case["relevant"]), ranked=tuple(rc.ranked)
        )
        results.append(r)
        retrieval_ms.append(rc.retrieval_ms)
        if rc.rewrite is not None:
            calls += rc.rewrite.llm_calls
            tok_in += rc.rewrite.input_tokens
            tok_out += rc.rewrite.output_tokens
            failures += len(rc.rewrite.failures)
            rewrite_ms.append(rc.rewrite_ms)
        rows.append({
            "case": case, "result": r, "ranked": rc.ranked,
            "query_used": rc.rewrite.query if rc.rewrite else case["query"],
        })
    agg = evaluate_at(results, s.retrieval_top_k, s.similarity_threshold, gate_mode=s.gate_mode)
    n = len(cases) or 1
    agg |= {
        "llm_calls_per_query": calls / n,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "est_cost_usd": (tok_in * price_in + tok_out * price_out) / 1_000_000,
        "mean_rewrite_ms": (sum(rewrite_ms) / len(rewrite_ms)) if rewrite_ms else 0.0,
        "mean_retrieval_ms": sum(retrieval_ms) / n,
        "rewrite_failures": failures,
    }
    return {"agg": agg, "rows": rows, "results": results}


# --- per-dataset report ---------------------------------------------------------


def summary_lines(runs_by_config: dict[str, list[dict]], top_k: int, has_pos: bool) -> list[str]:
    at = min(top_k, 5)
    cols = [("false_answer", "false_answer_rate")]
    if has_pos:
        cols = [(f"hit@{at}", f"hit@{at}"), (f"recall@{at}", f"recall@{at}"), ("MRR", "mrr"),
                ("false_fallback", "false_fallback_rate"), *cols]
    extra = ["repeats", "LLM calls/query", "est. cost USD/run", "rewrite ms", "failures (total)"]
    lines = ["| config | " + " | ".join([c for c, _ in cols] + extra) + " |",
             "|---|" + "---|" * (len(cols) + len(extra))]
    for name, runs in runs_by_config.items():
        aggs = [r["agg"] for r in runs]
        cells = [spread([a[key] for a in aggs]) for _, key in cols]
        cells += [
            str(len(runs)),
            spread([a["llm_calls_per_query"] for a in aggs], 1),
            spread([a["est_cost_usd"] for a in aggs], 5),
            spread([a["mean_rewrite_ms"] for a in aggs], 0),
            str(sum(a["rewrite_failures"] for a in aggs)),
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def tag_lines(runs_by_config: dict[str, list[dict]], s) -> list[str]:
    """Per tag, mean across repeats at the production gate: hit@5 (positives) / false-answer (negatives)."""
    first = next(iter(runs_by_config.values()))[0]["rows"]
    tags: dict[str, str] = {}
    for row in first:
        tags.setdefault(tag_of(row["case"]), row["case"]["kind"])
    lines = ["| tag (kind) | metric | " + " | ".join(runs_by_config) + " |",
             "|---|---|" + "---|" * len(runs_by_config)]
    at = min(s.retrieval_top_k, 5)
    for tag, kind in tags.items():
        metric = f"hit@{at}" if kind == "positive" else "false_answer"
        cells = []
        for runs in runs_by_config.values():
            per_run = []
            for run in runs:
                sel = [row["result"] for row in run["rows"] if tag_of(row["case"]) == tag]
                ms = [item_metrics(r, s.retrieval_top_k, s.similarity_threshold, gate_mode=s.gate_mode)
                      for r in sel]
                if kind == "positive":
                    per_run.append(mean(m[metric] for m in ms))
                else:
                    per_run.append(mean(1.0 if m["gate_passed"] else 0.0 for m in ms))
            cells.append(f"{spread(per_run, 2)} (n={len(sel)})")
        lines.append(f"| {tag} ({kind}) | {metric} | " + " | ".join(cells) + " |")
    return lines


def inspect_lines(runs_by_config: dict[str, list[dict]], s) -> list[str]:
    """Repeat 1 only: cases with a wrong gate outcome in some config, with the query each config used."""
    configs = list(runs_by_config)
    first = {c: runs_by_config[c][0]["rows"] for c in configs}
    at = min(s.retrieval_top_k, 5)
    lines = []
    for i, row0 in enumerate(first[configs[0]]):
        case = row0["case"]
        wrong = []
        for c in configs:
            m = item_metrics(first[c][i]["result"], s.retrieval_top_k, s.similarity_threshold,
                             gate_mode=s.gate_mode)
            bad = m["gate_passed"] if case["kind"] == "negative" else m.get(f"hit@{at}", 0) == 0
            if bad:
                wrong.append(c)
        if not wrong:
            continue
        what = "negative passed the gate" if case["kind"] == "negative" else "positive missed"
        lines.append(f"- `{case['id']}` ({tag_of(case)}) {what} under: {', '.join(wrong)}")
        for c in configs:
            row = first[c][i]
            top = ", ".join(f"{cl}({sc:.2f})" for cl, sc in row["ranked"][:3])
            lines.append(f"  - {c}: query=`{row['query_used'][:140]}` · top-3: {top}")
    return lines or ["- none"]


# --- pooled calibration + decision rule -----------------------------------------


def pooled(
    runs_by_dataset: dict[str, dict[str, list[dict]]], name: str, rep: int, drop_tags: frozenset = frozenset()
) -> list[dict]:
    """All rows of one config's repeat `rep`, pooled across datasets (minus `drop_tags`)."""
    rows = []
    for by_config in runs_by_dataset.values():
        runs = by_config[name]
        rows += [r for r in runs[min(rep, len(runs) - 1)]["rows"] if tag_of(r["case"]) not in drop_tags]
    return rows


def at_threshold(rows: list[dict], s, t: float) -> dict:
    results = [r["result"] for r in rows]
    agg = evaluate_at(results, s.retrieval_top_k, t, gate_mode=s.gate_mode)
    near = [r["result"] for r in rows if tag_of(r["case"]) == "near_miss"]
    near_fa = None
    if near:
        near_fa = mean(
            1.0 if item_metrics(r, s.retrieval_top_k, t, gate_mode=s.gate_mode)["gate_passed"] else 0.0
            for r in near
        )
    at = min(s.retrieval_top_k, 5)
    return {"hit": agg[f"hit@{at}"], "ff": agg["false_fallback_rate"], "fa": agg["false_answer_rate"],
            "near_fa": near_fa, "n_pos": agg["n_positive"], "n_neg": agg["n_negative"]}


@dataclass
class Repeat:
    rows: list[dict]
    t: float | None  # this repeat's own zero-false-answer threshold
    at_055: dict
    at_own: dict | None = None
    at_star: dict | None = None


def calibrate(
    runs_by_dataset, configs, n_repeats, base, grid, drop_tags: frozenset = frozenset()
) -> dict[str, dict]:
    """Per config: each repeat's own zero-false-answer threshold, then every repeat at the max of those."""
    out = {}
    for name in configs:
        s = settings_for(name, base)
        reps = n_repeats if uses_llm(name) else 1
        per_rep: list[Repeat] = []
        for rep in range(reps):
            rows = pooled(runs_by_dataset, name, rep, drop_tags)
            rec = recommend_threshold(
                sweep([r["result"] for r in rows], (s.retrieval_top_k,), grid, gate_mode=s.gate_mode),
                s.retrieval_top_k, 0.0,
            )
            per_rep.append(Repeat(rows=rows, t=rec["threshold"] if rec else None,
                                  at_055=at_threshold(rows, s, s.similarity_threshold)))
        ts = [p.t for p in per_rep]
        t_star = max(t for t in ts if t is not None) if all(t is not None for t in ts) else None
        for p in per_rep:
            if t_star is not None:
                p.at_star = at_threshold(p.rows, s, t_star)
            if p.t is not None:
                p.at_own = at_threshold(p.rows, s, p.t)
        out[name] = {"per_rep": per_rep, "t_star": t_star}
    return out


def calibration_lines(cal: dict[str, dict]) -> list[str]:
    lines = [
        "Per repeat, all cases from every dataset are pooled; `t` = that repeat's threshold with zero "
        "false answers and the fewest false fallbacks. `t*` = max over repeats (conservative). Metrics "
        "are reported at 0.55 and at t*.",
        "",
        "| config | n pos/neg | t per repeat | t* | hit@5 @0.55 | FF @0.55 | FA @0.55 | near-miss FA @0.55 "
        "| hit@5 @t* | FF @t* | FA @t* | near-miss FA @t* |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in cal.items():
        reps: list[Repeat] = c["per_rep"]
        a055 = [p.at_055 for p in reps]
        star = [p.at_star for p in reps if p.at_star]
        n = f"{a055[0]['n_pos']}/{a055[0]['n_neg']}"
        ts = ", ".join(fmt(p.t, 3) for p in reps)
        cells = [
            n, ts, fmt(c["t_star"], 3),
            spread([a["hit"] for a in a055]), spread([a["ff"] for a in a055]),
            spread([a["fa"] for a in a055]), spread([a["near_fa"] for a in a055]),
        ]
        if star:
            cells += [spread([a["hit"] for a in star]), spread([a["ff"] for a in star]),
                      spread([a["fa"] for a in star]), spread([a["near_fa"] for a in star])]
        else:
            cells += ["-"] * 4
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def decision_lines(cal: dict[str, dict]) -> list[str]:
    """D-022 rule, criteria 1-3 (criterion 4, answer-level, is run_answer_eval.py)."""
    if CANDIDATE not in cal or "baseline" not in cal:
        return ["Decision rule needs both `baseline` and the candidate config in --configs."]
    cand, base = cal[CANDIDATE], cal["baseline"]
    b0: Repeat = base["per_rep"][0]
    b = b0.at_own
    reps: list[Repeat] = cand["per_rep"]
    c1 = all(p.t is not None for p in reps)
    star = [p.at_star for p in reps if p.at_star is not None] if c1 else []
    worst_hit = min(a["hit"] for a in star) if star else None
    worst_ff = max(a["ff"] for a in star) if star else None
    c2 = (
        worst_hit is not None and worst_ff is not None and b is not None
        and worst_hit > b["hit"] and worst_ff < b["ff"]
    )
    c3 = bool(star) and all((a["near_fa"] or 0.0) == 0.0 and a["fa"] == 0.0 for a in star)
    verdict = "PASS (criteria 1-3; still needs criterion 4)" if (c1 and c2 and c3) else "FAIL"
    b_hit, b_ff = (fmt(b["hit"]), fmt(b["ff"])) if b else ("-", "-")
    return [
        f"Candidate: `{CANDIDATE}` · {len(reps)} repeats · baseline threshold (own, FA=0): {fmt(b0.t)} "
        f"→ hit@5 {b_hit}, FF {b_ff}",
        "",
        f"1. A zero-false-answer threshold exists in every repeat: **{'yes' if c1 else 'no'}** "
        f"(t per repeat: {', '.join(fmt(p.t) for p in reps)})",
        f"2. At t*={fmt(cand['t_star'])}, worst-repeat hit@5 {fmt(worst_hit)} > baseline {b_hit} "
        f"and worst-repeat FF {fmt(worst_ff)} < baseline {b_ff}: **{'yes' if c2 else 'no'}**",
        f"3. At t*, false-answer (incl. near-miss) is 0 in every repeat: **{'yes' if c3 else 'no'}**",
        "4. Answer-level citation/faithfulness not lower than baseline: run `scripts/run_answer_eval.py` "
        f"with the candidate flags and `SIMILARITY_THRESHOLD={fmt(cand['t_star'])}`.",
        "",
        f"**Retrieval verdict: {verdict}**",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--repeats", type=int, default=1, help="runs per LLM config (baseline runs once)")
    parser.add_argument("--thresholds", default="0.45:0.80:0.01", help="calibration grid")
    parser.add_argument("--k", type=int, default=10, help="ranking depth")
    parser.add_argument("--price-in", type=float, default=0.28, help="USD per 1M input tokens (estimate)")
    parser.add_argument("--price-out", type=float, default=0.42, help="USD per 1M output tokens (estimate)")
    parser.add_argument("--write-docs", action="store_true", help="write docs/rewrite-eval.md")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    configure_logging()
    base = get_settings().model_copy(
        update={"query_rewrite": False, "query_hyde": False, "query_rewrite_hyde_mode": "sequential",
                "rerank_model": ""}
    )
    k = max(args.k, base.retrieval_top_k)
    grid = parse_range(args.thresholds)
    llm = make_llm(base) if any(uses_llm(c) for c in args.configs) else None
    if llm is not None:
        print(f"NOTE: non-baseline configs call DeepSeek ({base.deepseek_model}) x{args.repeats} — "
              "paid, not deterministic.", flush=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    meta = {
        **{key: v for key, v in retrieval_params(base).items() if key not in ("query_rewrite", "query_hyde")},
        "rewrite_llm": base.deepseek_model,
        "query_rewrite_history": str(base.query_rewrite_history),
        "ranking_depth": str(k),
        "repeats": str(args.repeats),
        "git_sha": git_sha(),
    }

    started = time.perf_counter()
    datasets = {path: load_jsonl(Path(path)) for path in args.datasets}
    # runs_by_dataset[path][config] = [run per repeat]
    runs_by_dataset: dict[str, dict[str, list[dict]]] = {p: {c: [] for c in args.configs} for p in datasets}
    for rep in range(args.repeats):
        for name in args.configs:
            if not uses_llm(name) and rep > 0:
                continue
            for path, cases in datasets.items():
                runs_by_dataset[path][name].append(
                    run_once(name, cases, k, base, llm, args.price_in, args.price_out)
                )
            print(f"  repeat {rep + 1}/{args.repeats} · {name} done "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)

    out = [
        "# Query-rewrite comparison (retrieval level)",
        "",
        f"Run: {stamp} UTC · SRC-001 only · production gate top_k={base.retrieval_top_k}, "
        f"threshold={base.similarity_threshold}, gate_mode={base.gate_mode} · "
        f"{args.repeats} repeat(s) per LLM config, baseline once (deterministic)",
        "",
        "Params: " + " · ".join(f"`{key}={v}`" for key, v in meta.items()),
        "",
        "Cells are `mean [min-max]` across repeats. Costs are estimates from token counts at "
        f"${args.price_in}/1M input and ${args.price_out}/1M output tokens (override with "
        "--price-in/--price-out).",
        "",
    ]
    cal = calibrate(runs_by_dataset, args.configs, args.repeats, base, grid)
    # Secondary view, NOT the decision rule: production policy Q&A searches every doc, so a
    # near-miss question would normally be answered from its own (non-SRC-001) policy.
    cal_no_near = calibrate(runs_by_dataset, args.configs, args.repeats, base, grid,
                            drop_tags=frozenset({"near_miss"}))
    out += ["## Decision rule (D-022, pre-registered)", "", *decision_lines(cal), "",
            "## Pooled calibration (all negatives incl. near-miss — used by the rule)", "",
            *calibration_lines(cal), "",
            "## Pooled calibration without near-miss negatives (secondary, NOT the rule)", "",
            "Near-miss questions are answered by other Shopee docs in production (policy Q&A searches "
            "all docs); within the SRC-001-only eval scope they can only be false answers. This view "
            "shows the gate without them.", "",
            *decision_lines(cal_no_near), "", *calibration_lines(cal_no_near), ""]
    for path, by_config in runs_by_dataset.items():
        cases = datasets[path]
        n_pos = sum(c["kind"] == "positive" for c in cases)
        out += [
            f"## {path} ({len(cases)} cases: {n_pos} positive / {len(cases) - n_pos} negative · "
            f"hash {content_hash(Path(path))})",
            "",
        ]
        if not any(c.get("history") for c in cases):
            out += ["Single-turn set: no conversation history, so it cannot show "
                    "history-aware rewriting.", ""]
        out += [*summary_lines(by_config, base.retrieval_top_k, n_pos > 0), "",
                "### By tag (production gate)", "", *tag_lines(by_config, base), "",
                "### Wrong gate outcomes / misses (repeat 1)", "", *inspect_lines(by_config, base), ""]
    out.append(f"Elapsed: {time.perf_counter() - started:.1f}s · labels: "
               + ", ".join(f"{c}=`{strategy_label(settings_for(c, base))}`" for c in args.configs))
    text_out = "\n".join(out)
    print(text_out)
    if args.write_docs:
        Path("docs/rewrite-eval.md").write_text(text_out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
