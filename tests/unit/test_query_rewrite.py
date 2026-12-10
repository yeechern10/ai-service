"""Query rewriter (standalone rewrite / HyDE) and its graph wiring: fakes only, no LLM/DB."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from ai_service.agent.graph import build_graph
from ai_service.agent.nodes import policy as policy_node
from ai_service.agent.prompts import HYDE_SYSTEM, QUERY_REWRITE_HYDE_SYSTEM, QUERY_REWRITE_SYSTEM
from ai_service.agent.query_rewrite import RewriteResult, format_history, make_query_rewriter
from ai_service.config import Settings
from ai_service.evals.dataset import retrieval_params, strategy_label
from ai_service.rag.retriever import RetrievalResult, RetrievedChunk

CHUNK = RetrievedChunk(
    doc_id="SRC-001", doc_title="Refunds", jurisdiction="Shopee Malaysia", clause_no="7(a)",
    section_title="Shipping fees", content="Seller bears return shipping fees.", score=0.7,
)


class FakeLLM:
    """Replays scripted replies (or raises them if they are exceptions); records prompts."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        return AIMessage(content=reply, usage_metadata=usage)


def settings(**kw) -> Settings:
    """Everything off and sequential unless the test turns it on (independent of the defaults)."""
    off: dict[str, Any] = {
        "query_rewrite": False, "query_hyde": False, "query_rewrite_hyde_mode": "sequential",
    }
    return Settings(_env_file=None, **{**off, **kw})


def rewriter_for(llm, **kw):
    rw = make_query_rewriter(llm, settings(**kw))
    assert rw is not None
    return rw


HISTORY = [
    HumanMessage("Can I return an item that arrived damaged?"),
    AIMessage("Yes, damaged items qualify [SRC-001 §2.1(b)]."),
    HumanMessage("Who pays the shipping to send it back?"),
]


REWRITE_ENV = ("QUERY_REWRITE", "QUERY_HYDE", "QUERY_REWRITE_HISTORY", "QUERY_REWRITE_HYDE_MODE")


def test_defaults_are_combined_rewrite_and_hyde(monkeypatch):
    """D-022: rewrite + HyDE in one combined call is the default, at the unchanged gate."""
    for var in REWRITE_ENV:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert (s.query_rewrite, s.query_hyde, s.query_rewrite_history) == (True, True, 6)
    assert s.query_rewrite_hyde_mode == "combined"
    assert s.similarity_threshold == 0.55
    assert strategy_label(s).endswith("+rewrite+hyde/combined")
    llm = FakeLLM('{"query": "q", "passage": "p"}')
    rw = make_query_rewriter(llm, s)
    assert rw is not None
    assert rw(HISTORY).llm_calls == 1


def test_env_opts_out_to_raw_text_baseline(monkeypatch):
    for var in REWRITE_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("QUERY_REWRITE", "false")
    monkeypatch.setenv("QUERY_HYDE", "false")
    s = Settings(_env_file=None)
    assert make_query_rewriter(FakeLLM(), s) is None
    assert strategy_label(s) == "naive rag"
    p = retrieval_params(s)
    assert (p["query_rewrite"], p["query_hyde"]) == ("false", "false")


def test_env_selects_sequential_mode(monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE", "true")
    monkeypatch.setenv("QUERY_HYDE", "true")
    monkeypatch.setenv("QUERY_REWRITE_HYDE_MODE", "sequential")
    s = Settings(_env_file=None)
    assert strategy_label(s).endswith("+rewrite+hyde")
    assert retrieval_params(s)["query_rewrite_hyde_mode"] == "sequential"


def test_standalone_rewrite_uses_history():
    llm = FakeLLM("who pays return shipping fee for an item that arrived damaged")
    rw = rewriter_for(llm, query_rewrite=True)
    result = rw(HISTORY)
    assert result.query == "who pays return shipping fee for an item that arrived damaged"
    assert result.rewritten and result.hyde_passage is None
    assert result.original == "Who pays the shipping to send it back?"
    assert (result.llm_calls, result.input_tokens, result.output_tokens) == (1, 10, 5)
    system, user = llm.prompts[0]
    assert system.content == QUERY_REWRITE_SYSTEM
    assert "arrived damaged" in user.content  # earlier turn shown
    assert "<latest_message" in user.content and "Who pays the shipping" in user.content


def test_rewrite_output_is_one_trimmed_line():
    rw = rewriter_for(FakeLLM('  "return\n shipping   fee"  '), query_rewrite=True)
    assert rw(HISTORY).query == "return shipping fee"


def test_empty_rewrite_keeps_original():
    rw = rewriter_for(FakeLLM("   "), query_rewrite=True)
    result = rw(HISTORY)
    assert result.query == "Who pays the shipping to send it back?" and not result.rewritten


def test_hyde_only_keeps_original_query_and_adds_passage():
    llm = FakeLLM("The Seller shall bear the return shipping fee where ...")
    rw = rewriter_for(llm, query_hyde=True)
    result = rw(HISTORY)
    assert result.query == "Who pays the shipping to send it back?"  # the gate stays on the raw query
    assert (result.hyde_passage or "").startswith("The Seller shall bear")
    assert llm.prompts[0][0].content == HYDE_SYSTEM


def test_both_chain_rewrite_then_hyde():
    llm = FakeLLM("who pays return shipping for a damaged item", "Seller bears return shipping ...")
    result = rewriter_for(llm, query_rewrite=True, query_hyde=True)(HISTORY)
    assert result.query == "who pays return shipping for a damaged item"
    assert result.hyde_passage == "Seller bears return shipping ..."
    assert result.llm_calls == 2
    assert "who pays return shipping for a damaged item" in llm.prompts[1][1].content  # HyDE sees rewrite


def test_llm_failures_fall_back_to_original_and_no_passage():
    llm = FakeLLM(RuntimeError("429"), RuntimeError("timeout"))
    result = rewriter_for(llm, query_rewrite=True, query_hyde=True)(HISTORY)
    assert result.query == "Who pays the shipping to send it back?"
    assert result.hyde_passage is None and not result.rewritten
    assert result.failures == ["rewrite", "hyde"]


# --- combined mode: one json call ----------------------------------------------

BOTH_COMBINED = {"query_rewrite": True, "query_hyde": True, "query_rewrite_hyde_mode": "combined"}


def test_sequential_mode_makes_two_calls():
    llm = FakeLLM("rewritten query", "passage")
    result = rewriter_for(llm, query_rewrite=True, query_hyde=True)(HISTORY)
    assert result.llm_calls == 2 and len(llm.prompts) == 2


def test_combined_mode_makes_one_call_and_parses_query_and_passage():
    llm = FakeLLM('{"query": "who pays return shipping for a damaged item", "passage": "Seller bears ..."}')
    result = rewriter_for(llm, **BOTH_COMBINED)(HISTORY)
    assert result.llm_calls == 1 and len(llm.prompts) == 1
    assert result.query == "who pays return shipping for a damaged item" and result.rewritten
    assert result.hyde_passage == "Seller bears ..."
    system, user = llm.prompts[0]
    assert system.content == QUERY_REWRITE_HYDE_SYSTEM
    assert "json" in system.content  # DeepSeek json-mode quirk
    assert "arrived damaged" in user.content  # same history prompt as the sequential rewrite


def test_combined_mode_accepts_fenced_json():
    llm = FakeLLM('```json\n{"query": "return shipping fee", "passage": "P"}\n```')
    result = rewriter_for(llm, **BOTH_COMBINED)(HISTORY)
    assert (result.query, result.hyde_passage) == ("return shipping fee", "P")


def test_combined_mode_empty_fields_keep_original_and_no_passage():
    result = rewriter_for(FakeLLM('{"query": "  ", "passage": ""}'), **BOTH_COMBINED)(HISTORY)
    assert result.query == "Who pays the shipping to send it back?" and not result.rewritten
    assert result.hyde_passage is None and result.failures == []


@pytest.mark.parametrize("reply", ["not json at all", '["a list"]', RuntimeError("429")])
def test_combined_mode_failure_loses_both(reply):
    result = rewriter_for(FakeLLM(reply), **BOTH_COMBINED)(HISTORY)
    assert result.query == "Who pays the shipping to send it back?" and not result.rewritten
    assert result.hyde_passage is None
    assert result.failures == ["rewrite", "hyde"]
    assert result.llm_calls == 1


@pytest.mark.parametrize("flag", ["query_rewrite", "query_hyde"])
def test_combined_mode_ignored_with_one_flag(flag):
    llm = FakeLLM("plain text output")
    result = rewriter_for(llm, **{flag: True, "query_rewrite_hyde_mode": "combined"})(HISTORY)
    assert llm.prompts[0][0].content != QUERY_REWRITE_HYDE_SYSTEM
    assert result.llm_calls == 1 and not result.failures


def test_label_and_params_record_combined_mode():
    s = settings(**BOTH_COMBINED)
    assert strategy_label(s).endswith("+rewrite+hyde/combined")
    assert retrieval_params(s)["query_rewrite_hyde_mode"] == "combined"
    assert "query_rewrite_hyde_mode" not in retrieval_params(settings(query_rewrite=True))


def test_no_user_message_makes_no_call():
    llm = FakeLLM()
    result = rewriter_for(llm, query_rewrite=True)([])
    assert result.query == "" and llm.prompts == []


def test_history_skips_tool_turns_and_respects_limit():
    msgs = [
        HumanMessage("first"), AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
        ToolMessage(content="{}", tool_call_id="1"), AIMessage("second"), HumanMessage("third"),
    ]
    assert format_history(msgs, 2) == "[assistant] second\n[customer] third"
    assert format_history(msgs, 0) == ""


# --- node / graph wiring ---------------------------------------------------


class RecordingRetriever:
    def __init__(self):
        self.calls = []

    def __call__(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return RetrievalResult(chunks=[CHUNK], best_score=0.7, below_threshold=False)


@pytest.fixture(autouse=True)
def _no_ops_events(monkeypatch):
    monkeypatch.setattr(policy_node, "record_event", lambda *a, **k: None)


def _graph(retriever, query_rewriter):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    return build_graph(
        llm=GenericFakeChatModel(messages=iter(["answer"])), classifier=lambda _: "policy_qa",
        retriever=retriever, query_rewriter=query_rewriter, checkpointer=InMemorySaver(),
    )


def test_graph_without_rewriter_retrieves_raw_text_positionally():
    retriever = RecordingRetriever()
    _graph(retriever, None).invoke({"messages": [HumanMessage("raw question")]},
                                   config={"configurable": {"thread_id": "q1"}})
    assert retriever.calls == [("raw question", {})]


def test_graph_passes_rewritten_query_and_passage():
    retriever = RecordingRetriever()
    seen = []

    def rewriter(messages):
        seen.append([m.content for m in messages])
        return RewriteResult(query="rewritten", hyde_passage="passage", original="raw", rewritten=True)

    result = _graph(retriever, rewriter).invoke(
        {"messages": [HumanMessage("raw")]}, config={"configurable": {"thread_id": "q2"}}
    )
    assert retriever.calls == [("rewritten", {"search_passage": "passage"})]
    assert seen == [["raw"]]
    assert result["sources_panel"][0]["citation"] == "[SRC-001 §7(a)]"


def test_rewrite_without_passage_calls_retriever_with_query_only():
    retriever = RecordingRetriever()
    _graph(retriever, lambda _m: RewriteResult(query="rewritten", rewritten=True)).invoke(
        {"messages": [HumanMessage("raw")]}, config={"configurable": {"thread_id": "q3"}}
    )
    assert retriever.calls == [("rewritten", {})]


def test_refund_path_never_uses_the_rewriter():
    def boom(_messages):
        raise AssertionError("rewriter must not run outside policy Q&A")

    graph = build_graph(
        llm=lambda _m: None, classifier=lambda _: "human", query_rewriter=boom,
        human_ticket_fn=lambda **_: "HT-1", checkpointer=InMemorySaver(),
    )
    graph.invoke(
        {"messages": [HumanMessage("talk to a human")]}, config={"configurable": {"thread_id": "q4"}}
    )
