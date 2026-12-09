import json

from langchain_core.messages import AIMessage

from ai_service.evals.judge import (
    JUDGE_SYSTEM,
    build_judge_messages,
    citation_checks,
    extract_citations,
    make_judge,
    parse_verdict,
)

GOOD = {
    "faithfulness": {"score": 5, "reason": "supported"},
    "answer_relevance": {"score": 4, "reason": "direct"},
    "context_relevance": {"score": 3, "reason": "partial"},
}


class FakeLLM:
    """Minimal chat-model stand-in: records bind kwargs and returns a canned reply."""

    def __init__(self, reply: str | Exception):
        self.reply = reply
        self.bound: dict = {}
        self.calls: list = []

    def bind(self, **kwargs):
        self.bound = kwargs
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(content=self.reply)


def test_extract_citations_single_and_multi():
    answer = "Yes [SRC-001 §2.1(b)]. Shipping: [SRC-001 §7(a), §2.1(b)]. See [SRC-001 §8.1]."
    assert extract_citations(answer) == ["2.1(b)", "7(a)", "8.1"]
    assert extract_citations("no cites here [SRC-001]") == []


def test_citation_checks_validity_and_gold():
    answer = "Yes [SRC-001 §2.1(b)] and [SRC-001 §7(a)]."
    checks = citation_checks(answer, ["2.1(b)", "6.1"], gold=["2.1(b)"])
    assert checks["citation_present"] is True
    assert checks["citation_validity"] == 0.5  # 7(a) cited but never retrieved
    assert checks["gold_cited"] is True


def test_citation_checks_parent_child_grounding():
    # citing the parent clause is grounded when only a child chunk was retrieved
    checks = citation_checks("See [SRC-001 §2.1].", ["2.1(b)"], gold=["2.1(b)"])
    assert checks["citation_validity"] == 1.0
    assert checks["gold_cited"] is True


def test_citation_checks_no_citations():
    checks = citation_checks("Plain answer.", ["2.1(b)"], gold=["2.1(b)"])
    assert checks["citation_present"] is False
    assert checks["citation_validity"] is None
    assert checks["gold_cited"] is False


def test_judge_prompt_mentions_json_for_deepseek_json_mode():
    msgs = build_judge_messages("q", ["ctx"], "a")
    assert "json" in JUDGE_SYSTEM.lower()
    assert "json" in msgs[-1].content.lower()


def test_make_judge_parses_well_formed_output_and_uses_json_mode():
    llm = FakeLLM(json.dumps(GOOD))
    result = make_judge(llm)("q", ["ctx"], "answer")
    assert llm.bound == {"response_format": {"type": "json_object"}}
    assert result.error is None
    assert result.score("faithfulness") == 5
    assert result.score("context_relevance") == 3
    assert result.reason("answer_relevance") == "direct"


def test_malformed_output_scores_none_with_error():
    result = make_judge(FakeLLM("not json at all"))("q", ["ctx"], "a")
    assert result.verdict is None
    assert result.score("faithfulness") is None
    assert result.error and result.error.startswith("malformed_judge_output")


def test_out_of_range_score_is_a_judge_error():
    bad = {**GOOD, "faithfulness": {"score": 9, "reason": "x"}}
    assert parse_verdict(json.dumps(bad)).error is not None


def test_judge_call_failure_does_not_raise():
    result = make_judge(FakeLLM(RuntimeError("boom")))("q", ["ctx"], "a")
    assert result.verdict is None
    assert result.error == "judge_call_failed: RuntimeError"


def test_fenced_json_is_tolerated():
    assert parse_verdict("```json\n" + json.dumps(GOOD) + "\n```").error is None
