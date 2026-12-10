import pytest

from ai_service.rag.bm25 import BM25Index, tokenize


def test_tokenize_lowercases_drops_stopwords_keeps_clause_numbers():
    assert tokenize("What does Clause 2.1 say about the Return Shipping fee?") == [
        "clause", "2.1", "say", "about", "return", "shipping", "fee",
    ]


def test_exact_term_document_ranks_first():
    idx = BM25Index([
        "buyer may request a refund for damaged items",
        "return shipping fee is borne by the seller",
        "orders are delivered by logistics partners",
    ])
    top = idx.top("who pays the shipping fee", 3)
    assert top[0][0] == 1
    assert all(score > 0 for _, score in top)


def test_rare_term_outweighs_common_term():
    docs = ["refund refund policy", "refund policy", "refund counterfeit"]
    idx = BM25Index(docs)
    scores = idx.scores("refund counterfeit")
    assert scores[2] > scores[0] and scores[2] > scores[1]


def test_no_match_and_empty_query_return_nothing():
    idx = BM25Index(["refund policy", "shipping fee"])
    assert idx.top("unladen swallow", 5) == []
    assert idx.top("", 5) == []
    assert idx.scores("the of and") == [0.0, 0.0]


def test_length_normalisation_prefers_shorter_doc_at_equal_tf():
    idx = BM25Index(["refund", "refund " + " ".join(f"filler{i}" for i in range(30))])
    s_short, s_long = idx.scores("refund")
    assert s_short > s_long


def test_empty_corpus():
    idx = BM25Index([])
    assert len(idx) == 0
    assert idx.top("refund", 5) == []


def test_top_allowed_filters_results_but_keeps_corpus_idf():
    docs = ["refund policy", "refund counterfeit", "counterfeit items banned"]
    idx = BM25Index(docs)
    full = dict(idx.top("counterfeit refund", 3))
    limited = idx.top("counterfeit refund", 3, allowed={0, 1})
    assert [i for i, _ in limited] == [1, 0]
    assert all(score == pytest.approx(full[i]) for i, score in limited)  # same IDF
    assert idx.top("counterfeit", 3, allowed=set()) == []


def test_top_respects_n_and_is_deterministic():
    idx = BM25Index(["refund xx", "refund yy", "refund zz"])
    top = idx.top("refund", 2)
    assert [i for i, _ in top] == [0, 1]  # equal scores -> lower index first
    assert top[0][1] == pytest.approx(top[1][1])
