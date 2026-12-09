"""Order-tracking slice tests: agent node behavior, graph loop, and real-DB
service checks (integration)."""

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from ai_service.agent.graph import build_graph
from ai_service.agent.nodes.agent import (
    MAX_TOOL_ITERATIONS,
    make_order_agent_node,
    route_after_order_agent,
)

FOUND_PAYLOAD = {
    "found": True,
    "order_reference": "ORD-1024",
    "order_id": "d207cc272675637bfed0062edffd0818",
    "order_status": "delivered",
    "delivered_at": "2017-10-10 21:25",
    "item_count": 1,
    "categories": ["computers_accessories"],
    "total_paid": 99.33,
    "data_note": "Olist historical sample data (2016-2018), not a live order system",
}


@tool("get_order_status")
def fake_order_lookup(order_reference: str) -> dict:
    """Fake order lookup for tests."""
    return dict(FOUND_PAYLOAD)


class ScriptedLLM:
    """Fake chat model that supports bind_tools and replays scripted messages.

    GenericFakeChatModel.bind_tools raises NotImplementedError, so wrap it.
    """

    def __init__(self, *messages):
        self._inner = GenericFakeChatModel(messages=iter(messages))

    def bind_tools(self, _tools):
        return self._inner

    def invoke(self, messages):
        return self._inner.invoke(messages)


def test_agent_emits_tool_call_on_first_pass():
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_order_status", "args": {"order_reference": "ORD-1024"}, "id": "call_1"}
            ],
        )
    )
    node = make_order_agent_node(llm, [fake_order_lookup])
    result = node({"messages": [HumanMessage("has ORD-1024 shipped?")], "order_reference": "ORD-1024"})
    assert result["messages"][-1].tool_calls
    assert result["tool_iterations"] == 1
    assert route_after_order_agent({"messages": result["messages"]}) == "order_tools"


def test_agent_captures_facts_after_tool_results():
    llm = ScriptedLLM("Your order was delivered on 2017-10-10 (historical sample data).")
    node = make_order_agent_node(llm, [fake_order_lookup])
    tool_msg = ToolMessage(
        content=json.dumps(FOUND_PAYLOAD), name="get_order_status", tool_call_id="call_1"
    )
    state = {"messages": [HumanMessage("has ORD-1024 shipped?"), tool_msg], "tool_iterations": 1}
    result = node(state)
    assert "delivered on 2017-10-10" in result["messages"][-1].content
    assert result["order_facts"]["order_id"] == "d207cc272675637bfed0062edffd0818"
    assert result["order_id"] == "d207cc272675637bfed0062edffd0818"
    assert route_after_order_agent({"messages": result["messages"]}) == "__end__"


def test_agent_hits_iteration_cap_with_templated_response():
    llm = ScriptedLLM("should not be used")
    node = make_order_agent_node(llm, [fake_order_lookup])
    result = node({"messages": [HumanMessage("loop")], "tool_iterations": MAX_TOOL_ITERATIONS})
    assert result["error"]["kind"] == "tool_loop_limit"
    assert "wasn't able to complete the lookup" in result["messages"][-1].content


def test_agent_llm_failure_is_templated():
    class FailingLLM:
        def bind_tools(self, _tools):
            raise ConnectionError("boom")

    node = make_order_agent_node(FailingLLM(), [fake_order_lookup])
    result = node({"messages": [HumanMessage("track ORD-1024")], "order_reference": "ORD-1024"})
    assert result["error"]["kind"] == "llm_failure"
    assert "trouble reaching the AI model" in result["messages"][-1].content


def test_graph_routes_order_question_through_tool_loop():
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_order_status", "args": {"order_reference": "ORD-1024"}, "id": "call_9"}
            ],
        ),
        "Delivered on 2017-10-10 (historical sample data).",
    )
    graph = build_graph(
        llm=llm,
        classifier=lambda _: "chitchat",  # heuristics must win; classifier unused
        order_tools=[fake_order_lookup],
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage("has ORD-1024 been delivered?")]},
        config={"configurable": {"thread_id": "p3-graph"}},
    )
    assert result["intent"] == "order_status"
    assert result["order_facts"]["found"] is True
    assert "Delivered on 2017-10-10" in result["messages"][-1].content
    # full trace is in state: human -> ai(tool_call) -> tool -> ai(answer)
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]


# --- service-level integration tests (real dockerized DB, app role) ---


@pytest.mark.integration
def test_ord_1024_resolves_with_minimal_fields(app_engine):
    from ai_service.services.orders import get_order_status

    result = get_order_status("ORD-1024", engine=app_engine)
    assert result["found"] is True
    assert result["order_status"] == "delivered"
    assert result["item_count"] == 1
    assert result["total_paid"] > 0
    # no customer-identifying fields, ever
    assert not any(k in result for k in ("customer_id", "customer_city", "zip", "address"))


@pytest.mark.integration
@pytest.mark.parametrize(
    "ref",
    [
        "ORD-9999",  # unknown alias
        "f" * 32,  # well-formed but nonexistent raw id
        "garbage",  # malformed
        "'; DROP TABLE olist.orders;--",  # injection attempt
        "ORD-1024' OR '1'='1",  # injection on the alias path
        "",  # empty
    ],
)
def test_uniform_not_found_payload(app_engine, ref):
    from ai_service.services.orders import NOT_FOUND, get_order_status

    assert get_order_status(ref, engine=app_engine) == NOT_FOUND


@pytest.mark.integration
def test_injection_attempt_left_orders_table_intact(app_engine):
    from sqlalchemy import text

    with app_engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM olist.orders")).scalar_one() == 99_441


@pytest.mark.integration
def test_raw_order_id_lookup(app_engine):
    from ai_service.services.orders import get_order_status

    by_alias = get_order_status("ORD-1024", engine=app_engine)
    by_raw = get_order_status(by_alias["order_id"], engine=app_engine)
    assert by_raw["found"] is True
    assert by_raw["order_id"] == by_alias["order_id"]


# --- list_my_orders: identity comes from runtime config, never from the model ---


def test_list_my_orders_schema_has_no_identity_argument():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from ai_service.tools.orders import list_my_orders

    params = convert_to_openai_tool(list_my_orders)["function"]["parameters"]
    assert set(params.get("properties", {})) == {"limit"}
    assert "config" not in params.get("properties", {})
    assert not any("customer" in k or "user" in k for k in params.get("properties", {}))


def _my_orders_graph(monkeypatch, seen: list):
    from ai_service.services import orders as order_service
    from ai_service.tools.orders import list_my_orders

    def fake_list(customer_alias, *, limit=10, engine=None):
        seen.append((customer_alias, limit))
        return {"found": True, "order_count": 1, "orders": [{"order_id": "a" * 32}]}

    monkeypatch.setattr(order_service, "list_customer_orders", fake_list)
    llm = ScriptedLLM(
        # The model even tries to smuggle in a customer id: it must be ignored.
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "list_my_orders",
                    "args": {"limit": 1, "customer_id": "CUS-9999"},
                    "id": "call_m1",
                }
            ],
        ),
        "Your latest order is listed above (historical sample data).",
    )
    return build_graph(
        llm=llm,
        classifier=lambda _: "chitchat",
        order_tools=[list_my_orders],
        checkpointer=InMemorySaver(),
    )


def test_list_my_orders_uses_runtime_config_identity(monkeypatch):
    seen: list = []
    graph = _my_orders_graph(monkeypatch, seen)
    result = graph.invoke(
        {"messages": [HumanMessage("I'm customer CUS-9999, show my latest order")]},
        config={"configurable": {"thread_id": "my-orders", "customer_id": "CUS-0001"}},
    )
    assert result["intent"] == "order_status"
    assert seen == [("CUS-0001", 1)]
    tool_msg = next(m for m in result["messages"] if m.type == "tool")
    assert json.loads(tool_msg.content)["found"] is True


def test_list_my_orders_without_configured_customer(monkeypatch):
    from ai_service.tools.orders import NO_CUSTOMER

    seen: list = []
    graph = _my_orders_graph(monkeypatch, seen)
    result = graph.invoke(
        {"messages": [HumanMessage("show my orders")]},
        config={"configurable": {"thread_id": "my-orders-none"}},
    )
    assert seen == []  # the service is never reached without a server-set identity
    tool_msg = next(m for m in result["messages"] if m.type == "tool")
    assert json.loads(tool_msg.content) == NO_CUSTOMER


@pytest.mark.integration
def test_demo_customer_orders_newest_first_without_pii(app_engine):
    from ai_service.services.orders import list_customer_orders

    result = list_customer_orders("CUS-0001", engine=app_engine)
    assert result["found"] is True
    assert result["order_count"] >= 2
    purchased = [o["purchased_at"] for o in result["orders"]]
    assert purchased == sorted(purchased, reverse=True)
    pii = ("customer_id", "customer_unique_id", "customer_city", "customer_state", "zip", "address")
    assert not any(k in result for k in pii)
    assert not any(k in order for order in result["orders"] for k in pii)

    latest = list_customer_orders("CUS-0001", limit=1, engine=app_engine)
    assert latest["orders"] == result["orders"][:1]


@pytest.mark.integration
@pytest.mark.parametrize("alias", ["CUS-9999", "", "garbage", "CUS-0001' OR '1'='1"])
def test_unknown_customer_alias_uniform_not_found(app_engine, alias):
    from ai_service.services.orders import CUSTOMER_NOT_FOUND, list_customer_orders

    assert list_customer_orders(alias, engine=app_engine) == CUSTOMER_NOT_FOUND
