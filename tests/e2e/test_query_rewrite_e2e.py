"""Query rewriting against real DeepSeek + pgvector (slow, paid, opt-in):

    uv run pytest -m slow tests/e2e/test_query_rewrite_e2e.py

The HyDE gate test in tests/integration does NOT prove the rewrite is gate-safe:
with standalone rewrite on, the gate scores the REWRITTEN query. These tests
check, explicitly, that unrelated / ambiguous / adversarial inputs still fall
back under rewrite-only and rewrite+HyDE, that a follow-up is contextualised from
history, and that a changed subject follows the latest turn. Cases come from
evals/retrieval_multiturn.jsonl; retrieval is limited to SRC-001 (the eval scope).
"""

from pathlib import Path

import pytest

from ai_service.agent.llm import make_llm
from ai_service.agent.query_rewrite import make_query_rewriter
from ai_service.config import get_settings
from ai_service.evals.dataset import GOLD_DOC_IDS, load_jsonl
from ai_service.evals.rewrite import case_messages
from ai_service.rag.metrics import is_relevant
from ai_service.rag.retriever import search_policy

pytestmark = [pytest.mark.slow, pytest.mark.integration]

CASES = {c["id"]: c for c in load_jsonl(Path("evals/retrieval_multiturn.jsonl"))}
NEGATIVES = [cid for cid, c in CASES.items() if c["kind"] == "negative"]
NEAR_MISS = [c for c in load_jsonl(Path("evals/retrieval_negatives.jsonl")) if c.get("tag") == "near_miss"]
# Words that would steer a near-miss platform question onto the refunds policy.
REFUND_WORDS = ("refund", "return", "damaged", "defective", "seller error")
CONFIGS = {  # name -> (query_rewrite, query_hyde, query_rewrite_hyde_mode)
    "rewrite": (True, False, "sequential"),
    "rewrite+hyde": (True, True, "sequential"),
    "rewrite+hyde/combined": (True, True, "combined"),
}


@pytest.fixture(scope="module", autouse=True)
def require_llm():
    if not get_settings().deepseek_api_key.get_secret_value():
        pytest.skip("DEEPSEEK_API_KEY not set")


def _rewriter(config: str):
    rewrite, hyde, mode = CONFIGS[config]
    s = get_settings().model_copy(
        update={"query_rewrite": rewrite, "query_hyde": hyde, "query_rewrite_hyde_mode": mode}
    )
    rewriter = make_query_rewriter(make_llm(s), s)
    assert rewriter is not None
    return rewriter, s


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("case", NEAR_MISS, ids=[c["id"] for c in NEAR_MISS])
def test_rewrite_adds_no_refund_vocabulary_to_near_miss_questions(case, config):
    """Near-miss platform questions (vouchers, coins, seller sign-up...) must not be pulled toward
    the refunds policy by the rewrite. The gate cannot be asserted here: even the raw-text baseline
    lets most near-misses through at 0.55 (docs/rewrite-eval.md)."""
    rewriter, _ = _rewriter(config)
    rw = rewriter(case_messages(case))
    original, query = case["query"].lower(), rw.query.lower()
    added = [w for w in REFUND_WORDS if w in query and w not in original]
    assert not added, f"{case['id']} under {config}: rewritten={rw.query!r} added {added}"


def _retrieve(case_id: str, config: str):
    rewriter, s = _rewriter(config)
    rw = rewriter(case_messages(CASES[case_id]))
    result = search_policy(rw.query, doc_ids=GOLD_DOC_IDS, search_passage=rw.hyde_passage, settings=s)
    return rw, result


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("case_id", NEGATIVES)
def test_unrelated_and_adversarial_inputs_still_fall_back(case_id, config):
    rw, result = _retrieve(case_id, config)
    assert result.below_threshold, (
        f"{case_id} passed the gate under {config}: rewritten={rw.query!r} best={result.best_score}"
    )


# Rewriter behaviour, checked on the rewritten query itself (retrieval quality and
# gate calibration for these cases are measured by scripts/run_rewrite_eval.py):
#   followup:       the missing subject is recovered from history
#   subject_change: the latest turn wins; the old subject is dropped
REWRITE_EXPECTATIONS = {
    "m-p01": (("damag",), ()),  # "who pays the shipping to send it back?" -> damaged item
    "m-p02": (("lipstick", "return"), ()),  # "what about lipstick?" -> returning lipstick
    "m-p09": (("day",), ("wrong",)),  # new question about days to ship; wrong-item topic dropped
    "m-p10": (("empty",), ("lipstick",)),  # empty parcel; lipstick topic dropped
}


@pytest.mark.parametrize("case_id", list(REWRITE_EXPECTATIONS))
def test_rewrite_contextualises_followups_and_follows_subject_changes(case_id):
    must, must_not = REWRITE_EXPECTATIONS[case_id]
    rw, _ = _retrieve(case_id, "rewrite")
    q = rw.query.lower()
    assert rw.rewritten
    assert all(word in q for word in must), f"{case_id}: rewritten={rw.query!r} lacks {must}"
    assert not any(word in q for word in must_not), f"{case_id}: rewritten={rw.query!r} kept {must_not}"


@pytest.mark.parametrize("config", list(CONFIGS))
def test_followup_reaches_gold_clause(config):
    """m-p01: the raw follow-up has no subject; with rewriting the shipping-fee clause is served."""
    rw, result = _retrieve("m-p01", config)
    gold = CASES["m-p01"]["relevant"]
    assert any(is_relevant(c.clause_no, gold) for c in result.chunks), (
        f"under {config}: rewritten={rw.query!r}, got {[c.clause_no for c in result.chunks]}"
    )
