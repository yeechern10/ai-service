"""Human handoff + feedback tests."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from ai_service.agent.graph import build_graph
from ai_service.agent.nodes.human import make_human_node
from ai_service.agent.prompts import HUMAN_TICKET_FAILED
from ai_service.services.feedback import record_feedback


def test_human_handoff_creates_demo_ticket():
    calls = []

    def fake_ticket(**kwargs):
        calls.append(kwargs)
        return {"ticket_id": "ticket-42", "demo": True}

    node = make_human_node(fake_ticket)
    result = node(
        {"messages": [HumanMessage("I want to speak to a human")], "intent": "human"},
        config={"configurable": {"thread_id": "h1"}},
    )
    text = result["messages"][-1].content
    assert "ticket-42" in text
    assert "NOT sent" in text  # demo label is mandatory
    assert result["needs_human"] is True
    assert calls[0]["thread_id"] == "h1"


def test_human_handoff_failure_is_honest():
    def failing_ticket(**_kwargs):
        raise ConnectionError("db down")

    node = make_human_node(failing_ticket)
    result = node({"messages": [HumanMessage("human please")]}, config=None)
    assert result["messages"][-1].content == HUMAN_TICKET_FAILED


def test_graph_routes_human_intent_to_handoff():
    def fake_ticket(**_kwargs):
        return {"ticket_id": "ticket-1", "demo": True}

    graph = build_graph(
        llm=GenericFakeChatModel(messages=iter(["unused"])),
        classifier=lambda _: "chitchat",
        human_ticket_fn=fake_ticket,
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage("can I talk to a human please?")]},
        config={"configurable": {"thread_id": "h2"}},
    )
    assert result["intent"] == "human"
    assert "ticket-1" in result["messages"][-1].content


def test_feedback_rating_validation():
    with pytest.raises(ValueError, match="rating"):
        record_feedback(thread_id="t", rating="bogus", engine=None)


# --- integration: real DB writes via the app role ---


@pytest.mark.integration
def test_ticket_feedback_and_events_roundtrip(app_engine, owner_engine):
    import uuid

    from sqlalchemy import text

    from ai_service.ops.events import fetch_feedback_summary, fetch_open_tickets, record_event
    from ai_service.services.tickets import create_human_ticket

    tag = uuid.uuid4().hex[:12]
    thread = f"ops-test-{tag}"

    ticket = create_human_ticket(
        thread_id=thread, reason="integration_test", summary="roundtrip check", engine=app_engine
    )
    assert ticket["demo"] is True

    record_feedback(thread_id=thread, rating="up", engine=app_engine)
    record_event("turn", thread_id=thread, latency_ms=123, engine=app_engine)

    tickets = fetch_open_tickets(app_engine)
    assert any(t["thread_id"] == thread and t["is_demo"] for t in tickets)
    summary = fetch_feedback_summary(app_engine)
    assert any(row["rating"] == "up" and row["count"] >= 1 for row in summary)

    with owner_engine.connect() as conn:
        events = conn.execute(
            text("SELECT event_type, latency_ms FROM app.ops_events WHERE thread_id = :t"),
            {"t": thread},
        ).all()
    assert any(e.event_type == "turn" and e.latency_ms == 123 for e in events)

    with owner_engine.begin() as conn:  # cleanup as owner (app role has no DELETE)
        conn.execute(text("DELETE FROM app.human_tickets WHERE thread_id = :t"), {"t": thread})
        conn.execute(text("DELETE FROM app.feedback WHERE thread_id = :t"), {"t": thread})
        conn.execute(text("DELETE FROM app.ops_events WHERE thread_id = :t"), {"t": thread})
