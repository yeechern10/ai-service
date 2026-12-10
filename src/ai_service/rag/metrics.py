"""Retrieval metrics over clause-labeled gold sets. Pure: no DB, no network.

Conventions (see plans/rag-eval-langfuse-judge.md §6-7):
- Relevance is clause-level. A gold parent clause matches itself and its
  lettered children ("2.1" matches "2.1" and "2.1(b)"; "7" matches "7(a)"), but
  never a sibling number ("2.1" does not match "2.10") and a child gold clause
  never matches its parent or siblings ("2.1(b)" does not match "2.1"/"2.1(c)").
- `k` counts ranked CHUNKS as the retriever returns them. Relevance is counted
  over UNIQUE clauses represented in those top-k chunks, so several chunks of one
  clause cannot inflate precision or recall. Rank positions (for MRR) are the
  original chunk positions.
- Scores are cosine similarity; the ranking order is the retriever's (cosine
  order for naive RAG, RRF order for hybrid RAG, so scores need not descend).
  Gate modes mirror the retriever: "per_chunk" keeps top_k chunks with
  score >= threshold; "query" keeps the whole top_k if any score >= threshold.
- Per-query metrics are macro-averaged over positive queries. Gate rates:
  false_fallback_rate = positives with nothing passing the gate;
  false_answer_rate   = negatives with at least one chunk passing the gate
  (a retrieval-gate measure, not a judgement of any generated answer).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Literal

Ranked = Sequence[tuple[str | None, float]]  # (clause_no, score), best first

REPORT_KS = (1, 3, 5)

GateMode = Literal["per_chunk", "query"]


@dataclass(frozen=True)
class QueryResult:
    id: str
    kind: str  # "positive" | "negative"
    gold: tuple[str, ...]
    ranked: tuple[tuple[str | None, float], ...]


def clause_matches(clause_no: str | None, gold_clause: str) -> bool:
    if not clause_no:
        return False
    return clause_no == gold_clause or clause_no.startswith(gold_clause + "(")


def is_relevant(clause_no: str | None, gold: Iterable[str]) -> bool:
    return any(clause_matches(clause_no, g) for g in gold)


def gate(
    ranked: Ranked, top_k: int, threshold: float, mode: GateMode = "per_chunk"
) -> list[tuple[str | None, float]]:
    """What the production retriever returns (see retriever.apply_gate)."""
    top = list(ranked)[:top_k]
    if mode == "query":
        return top if any(s >= threshold for _, s in top) else []
    return [(c, s) for c, s in top if s >= threshold]


def _unique_clauses(ranked: Ranked, k: int) -> list[str | None]:
    seen: list[str | None] = []
    for clause, _ in list(ranked)[:k]:
        if clause not in seen:
            seen.append(clause)
    return seen


def hit_at_k(ranked: Ranked, gold: Sequence[str], k: int) -> float:
    return float(any(is_relevant(c, gold) for c, _ in list(ranked)[:k]))


def precision_at_k(ranked: Ranked, gold: Sequence[str], k: int) -> float:
    """Unique relevant clauses in the first k chunks / k (missing slots count as misses)."""
    if k <= 0:
        return 0.0
    return sum(1 for c in _unique_clauses(ranked, k) if is_relevant(c, gold)) / k


def recall_at_k(ranked: Ranked, gold: Sequence[str], k: int) -> float:
    """Gold clauses covered by the first k chunks / number of gold clauses."""
    if not gold:
        return 0.0
    clauses = _unique_clauses(ranked, k)
    covered = {g for g in gold if any(clause_matches(c, g) for c in clauses)}
    return len(covered) / len(set(gold))


def reciprocal_rank(ranked: Ranked, gold: Sequence[str]) -> float:
    for i, (clause, _) in enumerate(ranked, start=1):
        if is_relevant(clause, gold):
            return 1.0 / i
    return 0.0


def item_metrics(
    r: QueryResult,
    top_k: int,
    threshold: float,
    ks: Sequence[int] = REPORT_KS,
    gate_mode: GateMode = "per_chunk",
) -> dict:
    """Per-query metrics at a production setting (gate applied)."""
    served = gate(r.ranked, top_k, threshold, gate_mode)
    out: dict = {"gate_passed": bool(served), "top1_score": _best(r.ranked, top_k)}
    if r.kind == "negative":
        out["correct_gate"] = not served
        return out
    out["correct_gate"] = bool(served)
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(served, r.gold, k)
        out[f"precision@{k}"] = precision_at_k(served, r.gold, k)
        out[f"recall@{k}"] = recall_at_k(served, r.gold, k)
    out["rr"] = reciprocal_rank(served, r.gold)
    return out


def _best(ranked: Ranked, top_k: int) -> float | None:
    """Best cosine in the top_k (== rank-1 score for naive RAG; the gate's input for hybrid)."""
    return max((s for _, s in list(ranked)[:top_k]), default=None)


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def evaluate_at(
    results: Sequence[QueryResult],
    top_k: int,
    threshold: float,
    ks: Sequence[int] = REPORT_KS,
    gate_mode: GateMode = "per_chunk",
) -> dict:
    """Macro aggregates at one (top_k, threshold) setting."""
    pos = [r for r in results if r.kind == "positive"]
    neg = [r for r in results if r.kind == "negative"]
    pos_m = [item_metrics(r, top_k, threshold, ks, gate_mode) for r in pos]
    neg_m = [item_metrics(r, top_k, threshold, ks, gate_mode) for r in neg]
    agg: dict = {"top_k": top_k, "threshold": threshold, "n_positive": len(pos), "n_negative": len(neg)}
    for k in ks:
        for name in ("hit", "precision", "recall"):
            agg[f"{name}@{k}"] = _mean([m[f"{name}@{k}"] for m in pos_m])
    agg["mrr"] = _mean([m["rr"] for m in pos_m])
    agg["false_fallback_rate"] = _mean([0.0 if m["gate_passed"] else 1.0 for m in pos_m])
    agg["false_answer_rate"] = _mean([1.0 if m["gate_passed"] else 0.0 for m in neg_m])
    agg["mean_top1_positive"] = _mean([_best(r.ranked, top_k) for r in pos if r.ranked])
    agg["mean_top1_negative"] = _mean([_best(r.ranked, top_k) for r in neg if r.ranked])
    return agg


def sweep(
    results: Sequence[QueryResult],
    ks: Sequence[int],
    thresholds: Sequence[float],
    gate_mode: GateMode = "per_chunk",
) -> list[dict]:
    """Grid of (top_k, threshold) settings: hit/precision/recall at that top_k, MRR, gate rates."""
    rows = []
    for k in ks:
        for t in thresholds:
            agg = evaluate_at(results, k, t, ks=(k,), gate_mode=gate_mode)
            rows.append(
                {
                    "top_k": k,
                    "threshold": t,
                    "hit": agg[f"hit@{k}"],
                    "precision": agg[f"precision@{k}"],
                    "recall": agg[f"recall@{k}"],
                    "mrr": agg["mrr"],
                    "false_fallback_rate": agg["false_fallback_rate"],
                    "false_answer_rate": agg["false_answer_rate"],
                }
            )
    return rows


def recommend_threshold(rows: Sequence[dict], top_k: int, max_false_answer_rate: float) -> dict | None:
    """Explicit operating objective (not raw accuracy on an imbalanced set):
    among thresholds whose false_answer_rate <= the cap, pick the one with the
    lowest false_fallback_rate (best positive coverage); ties go to the HIGHER
    threshold (the more conservative gate). None if no threshold meets the cap.
    """
    ok = [
        r for r in rows
        if r["top_k"] == top_k and (r["false_answer_rate"] or 0.0) <= max_false_answer_rate
    ]
    if not ok:
        return None
    return min(ok, key=lambda r: (r["false_fallback_rate"] or 0.0, -r["threshold"]))


def parse_range(spec: str) -> list[float]:
    """'0.45:0.70:0.025' -> [0.45, 0.475, ..., 0.70] (inclusive, rounded to 4dp)."""
    start, stop, step = (float(x) for x in spec.split(":"))
    if step <= 0:
        raise ValueError("step must be > 0")
    n = round((stop - start) / step)
    return [round(start + i * step, 4) for i in range(n + 1)]
