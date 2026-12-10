"""Pure parts of hybrid retrieval: RRF fusion, gate modes, strategy config."""

import pytest

from ai_service.config import Settings
from ai_service.evals.dataset import retrieval_params, strategy_label
from ai_service.rag.retriever import RetrievedChunk, apply_gate, rrf_fuse


def _chunk(clause: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        doc_id="SRC-001", doc_title="t", jurisdiction=None, clause_no=clause,
        section_title=None, content="x", score=score, id=clause,
    )


def test_rrf_rewards_agreement_between_lists():
    fused = rrf_fuse([["a", "b", "c"], ["d", "b", "e"]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == "b"  # rank 2 in both lists beats rank 1 in only one
    assert set(ids) == {"a", "b", "c", "d", "e"}
    assert fused[0][1] == pytest.approx(2 / 62)


def test_rrf_disjoint_lists_and_deterministic_ties():
    fused = rrf_fuse([["a", "b"], ["x", "y"]], k=60)
    # a and x tie on score and best rank -> id order
    assert [i for i, _ in fused] == ["a", "x", "b", "y"]


def test_rrf_empty():
    assert rrf_fuse([[], []]) == []


def test_weighted_rrf_vector_weight_flips_disagreement():
    vector, bm25 = ["v", "x"], ["b", "y"]
    plain = [i for i, _ in rrf_fuse([vector, bm25])]
    assert plain == ["b", "v", "x", "y"]  # equal weights: rank ties broken by id
    weighted = rrf_fuse([vector, bm25], weights=[3.0, 1.0])
    assert [i for i, _ in weighted] == ["v", "x", "b", "y"]  # 3/62 > 1/61
    assert weighted[0][1] == pytest.approx(3 / 61)


def test_weighted_rrf_default_equals_unit_weights():
    lists = [["a", "b", "c"], ["c", "d"]]
    assert rrf_fuse(lists) == rrf_fuse(lists, weights=[1.0, 1.0])


def test_zero_bm25_weight_reduces_to_vector_order():
    vector, bm25 = ["a", "b", "c"], ["c", "z", "b"]
    ids = [i for i, _ in rrf_fuse([vector, bm25], weights=[1.0, 0.0])]
    assert ids[:3] == ["a", "b", "c"]
    assert "z" in ids  # still a candidate, just scored 0


HYBRID_KEYS = {"hybrid_candidates", "rrf_k", "rrf_vector_weight", "rrf_bm25_weight", "bm25_k1", "bm25_b"}
BASE_KEYS = {
    "rag_strategy", "hybrid_gate", "gate_mode", "chunk_strategy",
    "top_k", "similarity_threshold", "embedding_model", "query_rewrite", "query_hyde",
}


def test_retrieval_params_hybrid_records_every_knob():
    s = Settings(
        _env_file=None, rag_strategy="hybrid rag", hybrid_gate="query",
        rrf_vector_weight=2.0, rrf_bm25_weight=0.5, query_rewrite=False, query_hyde=False,
    )
    p = retrieval_params(s)
    assert set(p) == BASE_KEYS | HYBRID_KEYS
    assert all(isinstance(v, str) for v in p.values())  # Langfuse metadata values
    assert p["gate_mode"] == "query"
    assert (p["rrf_vector_weight"], p["rrf_bm25_weight"]) == ("2.0", "0.5")
    assert strategy_label(s) == "hybrid rag/query/w=2:0.5"


def test_retrieval_params_naive_omits_hybrid_knobs():
    s = Settings(
        _env_file=None, rag_strategy="naive rag", hybrid_gate="query", query_rewrite=False, query_hyde=False
    )
    p = retrieval_params(s)
    assert set(p) == BASE_KEYS
    assert p["hybrid_gate"] == "-" and p["gate_mode"] == "per_chunk"
    assert strategy_label(s) == "naive rag"


@pytest.mark.parametrize("weights", [[1.0], [1.0, -0.5]])
def test_rrf_rejects_bad_weights(weights):
    with pytest.raises(ValueError):
        rrf_fuse([["a"], ["b"]], weights=weights)


def test_weight_settings_from_env_and_validation(monkeypatch):
    monkeypatch.setenv("RRF_VECTOR_WEIGHT", "2.5")
    monkeypatch.setenv("RRF_BM25_WEIGHT", "0.5")
    s = Settings(_env_file=None)
    assert (s.rrf_vector_weight, s.rrf_bm25_weight) == (2.5, 0.5)
    monkeypatch.setenv("RRF_BM25_WEIGHT", "-1")
    with pytest.raises(ValueError, match="rrf_bm25_weight"):
        Settings(_env_file=None)


def test_per_chunk_gate_drops_low_cosine_chunks_keeps_order():
    chunks = [_chunk("7.1", 0.50), _chunk("2.1", 0.62), _chunk("2.2", 0.58)]
    assert [c.clause_no for c in apply_gate(chunks, 0.55, "per_chunk")] == ["2.1", "2.2"]


def test_query_gate_serves_bm25_only_hit_when_best_clears():
    chunks = [_chunk("7.1", 0.50), _chunk("2.1", 0.62)]
    assert [c.clause_no for c in apply_gate(chunks, 0.55, "query")] == ["7.1", "2.1"]


@pytest.mark.parametrize("mode", ["per_chunk", "query"])
def test_both_gates_fall_back_when_nothing_clears(mode):
    assert apply_gate([_chunk("7.1", 0.40), _chunk("2.1", 0.54)], 0.55, mode) == []
    assert apply_gate([], 0.55, mode) == []


def test_default_strategy_is_naive_per_chunk(monkeypatch):
    monkeypatch.delenv("RAG_STRATEGY", raising=False)
    monkeypatch.delenv("HYBRID_GATE", raising=False)
    s = Settings(_env_file=None)
    assert s.rag_strategy == "naive rag"
    assert s.gate_mode == "per_chunk"


def test_env_opts_into_hybrid(monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "hybrid rag")
    monkeypatch.delenv("HYBRID_GATE", raising=False)
    s = Settings(_env_file=None)
    assert s.rag_strategy == "hybrid rag"
    assert s.hybrid_gate == "per_chunk"


def test_env_switches_back_to_naive_and_naive_ignores_hybrid_gate(monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "naive rag")
    monkeypatch.setenv("HYBRID_GATE", "query")
    s = Settings(_env_file=None)
    assert s.rag_strategy == "naive rag"
    assert s.gate_mode == "per_chunk"


def test_hybrid_query_gate_from_env(monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "hybrid rag")
    monkeypatch.setenv("HYBRID_GATE", "query")
    assert Settings(_env_file=None).gate_mode == "query"


def test_unknown_strategy_rejected(monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "fancy rag")
    with pytest.raises(ValueError, match="rag_strategy"):
        Settings(_env_file=None)
