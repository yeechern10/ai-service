"""Entry nodes: input guardrail screening and intent routing."""

from ai_service.agent.guardrails import screen_input
from ai_service.agent.router import (
    ClassifierFn,
    build_classifier_context,
    extract_order_reference,
    heuristic_route,
)
from ai_service.agent.state import AgentState, last_user_text


def guardrail_input(state: AgentState) -> dict:
    """Screen the latest user message before any LLM sees it."""
    flags = screen_input(last_user_text(state))
    return {"guardrail_flags": flags}


def route_after_guardrail(state: AgentState) -> str:
    return "answer" if state.get("guardrail_flags") else "router"


def make_router_node(classifier: ClassifierFn):
    def router(state: AgentState) -> dict:
        # An in-flight workflow (e.g. a refund awaiting input) owns the turn.
        if state.get("pending_action"):
            return {"intent": "refund"}

        message = last_user_text(state)
        intent = heuristic_route(message)
        if intent is None:
            try:
                intent = classifier(build_classifier_context(list(state.get("messages", []))))
            except Exception:
                # Classification is best-effort; chitchat keeps the reply graceful.
                intent = "chitchat"

        updates: dict = {"intent": intent, "tool_iterations": 0}  # reset the tool-loop guard per turn
        ref = extract_order_reference(message)
        if ref:  # don't clobber an earlier reference when the follow-up omits it
            updates["order_reference"] = ref
        return updates

    return router


def route_after_router(state: AgentState) -> str:
    intent = state.get("intent") or "chitchat"
    return {
        "policy_qa": "retrieve_policy",
        "order_status": "order_agent",
        "refund": "refund_collect",
        "human": "human_handoff",
        "chitchat": "answer",
    }.get(intent, "answer")
