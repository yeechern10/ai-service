"""Refund workflow graph tests: full interrupt/resume lifecycle with fakes.

No LLM, no DB — build_graph DI seams carry stubs for the classifier, reason
classifier, retriever, order lookup, dataset clock, and refund executor.
"""

from datetime import datetime

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from ai_service.agent.graph import build_graph
from ai_service.rag.retriever import RetrievalResult, RetrievedChunk

CHUNK = RetrievedChunk(
    doc_id="SRC-001",
    doc_title="Shopee Malaysia Refunds and Return Policy",
    jurisdiction="Shopee Malaysia",
    clause_no="2.1",
    section_title="Application for the Return of an Item",
    content="...",
    score=0.9,
)

RECENT_ORDER = {
    "found": True,
    "order_reference": "ORD-2048",
    "order_id": "7e708aed151d6a8601ce8f2eaa712bf4",
    "order_status": "delivered",
    "delivered_at": "2018-09-01 10:00",
    "payments": [{"type": "credit_card", "sequences": 1, "total": 133.46, "installments": 6}],
    "total_paid": 133.46,
    "item_count": 1,
    "categories": ["furniture_decor"],
}

OLD_ORDER = {**RECENT_ORDER, "order_reference": "ORD-1024", "delivered_at": "2016-10-31 21:25"}

NOW = datetime(2018, 9, 3)


class FakeExecutor:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {"status": "executed", "refund_id": "ref-test-1", "executed_at": "2018-09-03T00:00:00"}


def _qa_retriever_must_not_be_called(_q):
    # The policy Q&A retriever searches every policy; the refund path must use
    # refund_retriever (SRC-001 only) and never this one.
    raise AssertionError("refund workflow used the all-policies Q&A retriever")


def make_refund_graph(*, executor=None, lookup=None, reason="defective_or_damaged", below_threshold=False):
    retriever_result = RetrievalResult(
        chunks=[] if below_threshold else [CHUNK], best_score=0.2 if below_threshold else 0.9,
        below_threshold=below_threshold,
    )
    return build_graph(
        llm=GenericFakeChatModel(messages=iter(["unused"])),
        classifier=lambda _: "refund",  # intent classification stubbed; heuristics may win
        reason_classifier=lambda _: reason,
        retriever=_qa_retriever_must_not_be_called,
        refund_retriever=lambda _q: retriever_result,
        refund_order_lookup=lookup or (lambda _ref: dict(RECENT_ORDER)),
        refund_executor=executor or FakeExecutor(),
        refund_dataset_now=lambda: NOW,
        checkpointer=InMemorySaver(),
    )


def invoke(graph, text, tid):
    return graph.invoke(
        {"messages": [HumanMessage(text)]}, config={"configurable": {"thread_id": tid}}
    )


def last_text(result) -> str:
    return [m for m in result["messages"] if m.type == "ai" and m.content][-1].content


# --- happy path + interrupt lifecycle ---


def test_full_flow_interrupts_before_execution():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor)
    result = invoke(graph, "I want a refund for ORD-2048, it arrived damaged", "flow-1")

    assert "__interrupt__" in result  # paused for confirmation
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "refund_confirmation"
    assert "SIMULATED" in payload["summary"]
    assert "ORD-2048" in payload["summary"]
    assert executor.calls == []  # nothing executed without confirmation


def test_confirm_executes_exactly_once():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor)
    config = {"configurable": {"thread_id": "flow-2"}}
    graph.invoke({"messages": [HumanMessage("refund ORD-2048 please, item was damaged")]}, config=config)

    result = graph.invoke(Command(resume={"confirmed": True}), config=config)
    assert len(executor.calls) == 1
    assert executor.calls[0]["idempotency_key"]
    assert executor.calls[0]["order_id"] == RECENT_ORDER["order_id"]
    assert "ref-test-1" in last_text(result)
    assert "SIMULATED" in last_text(result) or "Simulated" in last_text(result)

    # a duplicate resume on a finished thread must not execute again
    graph.invoke(Command(resume={"confirmed": True}), config=config)
    assert len(executor.calls) == 1


def test_decline_never_executes():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor)
    config = {"configurable": {"thread_id": "flow-3"}}
    graph.invoke({"messages": [HumanMessage("refund ORD-2048, wrong item arrived")]}, config=config)
    result = graph.invoke(Command(resume={"confirmed": False}), config=config)
    assert executor.calls == []
    assert "cancelled" in last_text(result)


def test_unexpected_resume_shape_counts_as_declined():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor)
    config = {"configurable": {"thread_id": "flow-4"}}
    graph.invoke({"messages": [HumanMessage("refund ORD-2048, item damaged")]}, config=config)
    result = graph.invoke(Command(resume="garbage"), config=config)
    assert executor.calls == []
    assert "cancelled" in last_text(result)


# --- safe-outcome paths ---


def test_old_order_outside_window_goes_needs_human():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor, lookup=lambda _r: dict(OLD_ORDER))
    result = invoke(graph, "refund ORD-1024, the item arrived damaged", "flow-5")
    text = last_text(result)
    assert "needs human review" in text
    assert "demo return window" in text
    assert executor.calls == []


def test_ineligible_sealed_opened_item():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor, reason="sealed_unused")
    config = {"configurable": {"thread_id": "flow-6"}}
    r1 = graph.invoke(
        {"messages": [HumanMessage("I want to return ORD-2048, still new")]}, config=config
    )
    assert "unused, in its original unopened packaging" in last_text(r1)  # asks the condition
    assert r1.get("pending_action") == "refund_condition"

    r2 = graph.invoke({"messages": [HumanMessage("no, I already opened and used it")]}, config=config)
    assert "not eligible" in last_text(r2)
    assert "6.1" in last_text(r2)
    assert executor.calls == []


def test_sealed_confirmed_reaches_interrupt():
    graph = make_refund_graph(reason="sealed_unused")
    config = {"configurable": {"thread_id": "flow-7"}}
    graph.invoke({"messages": [HumanMessage("return ORD-2048 please, unused")]}, config=config)
    r2 = graph.invoke({"messages": [HumanMessage("yes, still sealed and unused")]}, config=config)
    assert "__interrupt__" in r2


def test_unknown_order_stops_flow():
    executor = FakeExecutor()
    from ai_service.services.orders import NOT_FOUND

    graph = make_refund_graph(executor=executor, lookup=lambda _r: dict(NOT_FOUND))
    result = invoke(graph, "refund ORD-9999, item broken", "flow-8")
    assert "couldn't find an order" in last_text(result)
    assert executor.calls == []


def test_no_policy_basis_goes_needs_human():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor, below_threshold=True)
    result = invoke(graph, "refund ORD-2048, damaged item", "flow-9")
    assert "reliable policy basis" in last_text(result)
    assert executor.calls == []


def test_reason_unclear_twice_gives_up_safely():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor, reason="unclear")
    config = {"configurable": {"thread_id": "flow-10"}}
    r1 = graph.invoke({"messages": [HumanMessage("refund ORD-2048")]}, config=config)
    assert "reason" in last_text(r1).lower()
    r2 = graph.invoke({"messages": [HumanMessage("because stuff")]}, config=config)
    assert "demo human follow-up" in last_text(r2)
    assert executor.calls == []


def test_cancel_mid_flow():
    executor = FakeExecutor()
    graph = make_refund_graph(executor=executor, reason="unclear")
    config = {"configurable": {"thread_id": "flow-11"}}
    graph.invoke({"messages": [HumanMessage("refund ORD-2048")]}, config=config)
    r2 = graph.invoke({"messages": [HumanMessage("actually, cancel")]}, config=config)
    assert "cancelled" in last_text(r2)
    assert r2.get("pending_action") is None


def test_asks_for_order_reference_when_missing():
    graph = make_refund_graph()
    result = invoke(graph, "I want a refund, item arrived broken", "flow-12")
    assert "which order" in last_text(result)
    assert result.get("pending_action") == "refund_collect"
