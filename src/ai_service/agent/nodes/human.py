"""Human handoff node: creates a demo follow-up ticket (deterministic, not an
LLM tool — the model can't skip the demo label or fabricate a ticket id)."""

from langchain_core.messages import AIMessage

from ai_service.agent.prompts import HUMAN_TICKET_CREATED, HUMAN_TICKET_FAILED
from ai_service.agent.state import AgentState, last_user_text
from ai_service.ops.events import record_event
from ai_service.services import tickets as ticket_service


def make_human_node(ticket_fn=None):
    create_ticket = ticket_fn or ticket_service.create_human_ticket

    def human_handoff(state: AgentState, config=None) -> dict:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        reason = "user_requested_human"
        if (state.get("refund") or {}).get("stage") == "needs_human":
            reason = "refund_needs_human_review"
        summary = f"intent={state.get('intent')}; last_user_message={last_user_text(state)[:300]}"
        try:
            ticket = create_ticket(thread_id=thread_id, reason=reason, summary=summary)
            record_event(
                "ticket_created", thread_id=thread_id, node="human_handoff", meta={"reason": reason}
            )
            text = HUMAN_TICKET_CREATED.format(ticket_id=ticket["ticket_id"])
        except Exception:
            record_event("ticket_failed", thread_id=thread_id, node="human_handoff",
                         error_type="ticket_creation_failed")
            text = HUMAN_TICKET_FAILED
        return {"messages": [AIMessage(content=text)], "needs_human": True, "sources_panel": []}

    return human_handoff
