import pytest

from ai_service.rag.metrics import (
    QueryResult,
    clause_matches,
    evaluate_at,
    gate,
    hit_at_k,
    parse_range,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    recommend_threshold,
    sweep,
)


@pytest.mark.parametrize(
    ("clause", "gold", "expected"),
    [
        ("2.1", "2.1", True),
        ("2.1(b)", "2.1", True),  # parent gold matches child
        ("7(a)", "7", True),
        ("2.10", "2.1", False),  # numeric sibling is not a child
        ("2.1", "2.1(b)", False),  # child gold never matches parent
        ("2.1(c)", "2.1(b)", False),  # ...or sibling
        ("2.1(b)", "2.1(b)", True),
        (None, "2.1", False),
    ],
)
def test_clause_matching(clause, gold, expected):
    assert clause_matches(clause, gold) is expected


RANKED = [("6.1(a)", 0.70), ("2.1(b)", 0.65), ("2.1(b)", 0.64), ("2.1(g)", 0.60), ("9.1", 0.40)]


def test_hit_at_k():
    assert hit_at_k(RANKED, ["2.1(b)"], 1) == 0.0
    assert hit_at_k(RANKED, ["2.1(b)"], 2) == 1.0


def test_precision_dedupes_chunks_of_one_clause():
    # top-3 = 6.1(a), 2.1(b), 2.1(b): one unique relevant clause / k=3
    assert precision_at_k(RANKED, ["2.1(b)"], 3) == pytest.approx(1 / 3)


def test_precision_missing_slots_count_as_misses():
    assert precision_at_k([("2.1(b)", 0.9)], ["2.1(b)"], 5) == pytest.approx(1 / 5)


def test_recall_counts_gold_clauses_covered():
    assert recall_at_k(RANKED, ["2.1(b)", "2.1(g)"], 3) == 0.5
    assert recall_at_k(RANKED, ["2.1(b)", "2.1(g)"], 4) == 1.0


def test_recall_parent_gold_covered_by_child_chunk():
    assert recall_at_k(RANKED, ["2.1"], 2) == 1.0


def test_reciprocal_rank_uses_chunk_position():
    assert reciprocal_rank(RANKED, ["2.1(g)"]) == pytest.approx(1 / 4)
    assert reciprocal_rank(RANKED, ["8.1"]) == 0.0


def test_gate_is_inclusive_at_threshold_and_respects_top_k():
    assert gate(RANKED, 5, 0.64) == [("6.1(a)", 0.70), ("2.1(b)", 0.65), ("2.1(b)", 0.64)]
    assert gate(RANKED, 1, 0.0) == [("6.1(a)", 0.70)]


def _results():
    return [
        QueryResult("p1", "positive", ("2.1(b)",), (("2.1(b)", 0.70), ("7(a)", 0.60))),
        QueryResult("p2", "positive", ("8.1",), (("2.2", 0.58), ("8.1", 0.52))),
        QueryResult("n1", "negative", (), (("4.2", 0.56),)),
        QueryResult("n2", "negative", (), (("9.1", 0.34),)),
    ]


def test_evaluate_at_gate_rates_and_ranking():
    agg = evaluate_at(_results(), top_k=5, threshold=0.55)
    # p2's relevant chunk (0.52) is gated out but p2 still gets a chunk -> no fallback
    assert agg["false_fallback_rate"] == 0.0
    assert agg["false_answer_rate"] == 0.5  # n1 passes at 0.56
    assert agg["hit@5"] == 0.5
    assert agg["mrr"] == 0.5
    assert agg["mean_top1_negative"] == pytest.approx((0.56 + 0.34) / 2)


def test_sweep_and_threshold_recommendation():
    rows = sweep(_results(), ks=(5,), thresholds=[0.50, 0.57, 0.65])
    by_t = {r["threshold"]: r for r in rows}
    assert by_t[0.50]["false_answer_rate"] == 0.5
    assert by_t[0.57]["false_answer_rate"] == 0.0
    assert by_t[0.65]["false_fallback_rate"] == 0.5
    rec = recommend_threshold(rows, top_k=5, max_false_answer_rate=0.0)
    assert rec is not None and rec["threshold"] == 0.57
    assert recommend_threshold(rows, top_k=5, max_false_answer_rate=-1) is None


def test_parse_range_inclusive():
    assert parse_range("0.45:0.55:0.05") == [0.45, 0.5, 0.55]
    with pytest.raises(ValueError):
        parse_range("0.5:0.6:0")


def test_query_gate_serves_whole_top_k_when_best_clears():
    ranked = (("7.1", 0.50), ("2.1", 0.62), ("9.9", 0.30))  # hybrid: RRF order, not score order
    assert gate(ranked, 2, 0.55, "query") == [("7.1", 0.50), ("2.1", 0.62)]
    assert gate(ranked, 2, 0.55) == [("2.1", 0.62)]  # per_chunk default
    assert gate(ranked, 1, 0.55, "query") == []  # best within top_k only


def test_query_gate_changes_metrics_and_best_score_uses_top_k():
    r = QueryResult(id="q", kind="positive", gold=("7.1",), ranked=(("7.1", 0.50), ("2.1", 0.62)))
    per_chunk = evaluate_at([r], 2, 0.55)
    query = evaluate_at([r], 2, 0.55, gate_mode="query")
    assert per_chunk["hit@1"] == 0.0 and query["hit@1"] == 1.0
    assert query["mean_top1_positive"] == pytest.approx(0.62)  # best cosine in top_k


def test_sweep_threads_gate_mode():
    neg = QueryResult(id="n", kind="negative", gold=(), ranked=(("2.1", 0.40), ("7.1", 0.60)))
    rows = {r["threshold"]: r for r in sweep([neg], (2,), (0.55,), gate_mode="query")}
    assert rows[0.55]["false_answer_rate"] == 1.0
