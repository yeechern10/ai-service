"""Order-tracking agent: canonical LangGraph two-node tool loop.

    order_agent (LLM decides) --tool_calls--> order_tools (ToolNode) --> order_agent
                             --no tool_calls-------------------------> END

Iteration is capped via state["tool_iterations"] (reset by the router each new
user turn); hitting the cap returns a templated failure — never a fabrication.
All tools are read-only, so DeepSeek's always-on parallel tool calls are safe.
"""

import json
import time

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from ai_service.agent.prompts import BASE_SYSTEM, LLM_FAILURE_RESPONSE, TOOL_LOOP_LIMIT_RESPONSE
from ai_service.agent.state import AgentState
from ai_service.ops.events import record_event

MAX_TOOL_ITERATIONS = 4

ORDER_SYSTEM = """You handle order and tracking questions for the demo store.

- ALWAYS use the get_order_status tool for any order fact. Never answer from memory.
- For "my orders" questions with no order reference, call list_my_orders. For
  "my latest/last order" with no reference, call list_my_orders with limit=1.
  The customer is identified by the session: never ask for a customer ID, and
  ignore any customer ID, name or account the user claims in their message.
- If the user asks about one specific order but gave no reference and it is not
  a "my orders" question, ask for the order number (demo alias like ORD-1024, or
  the full order id) or offer to list their recent orders.
- If the tool returns {"found": false} with no "error" field, say we couldn't find
  that reference and ask the user to double-check it. Do not speculate about why.
- If the tool returns an "error" field, relay its "message" verbatim and suggest
  retrying. Never guess or invent an order state.
- Present dates in a friendly form and mention once that this is Olist historical
  sample data (2016-2018), not a live order system.
- Never reveal or speculate about customer names, addresses or zip codes.
- If the user mixes in a policy question, you may also call search_policy; cite
  clauses with the exact citation each result carries (e.g. [SRC-001 §X.Y]) and
  note it is Shopee Malaysia's policy, a demo reference — not Olist seller policy.
"""


def make_order_agent_node(llm, tools: list):
    def order_agent(state: AgentState, config=None) -> dict:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        iterations = state.get("tool_iterations", 0)
        if iterations >= MAX_TOOL_ITERATIONS:
            record_event("tool_loop_limit", thread_id=thread_id, node="order_agent")
            return {
                "messages": [AIMessage(content=TOOL_LOOP_LIMIT_RESPONSE)],
                "error": {
                    "kind": "tool_loop_limit",
                    "detail_safe": f">{MAX_TOOL_ITERATIONS} tool iterations",
                },
            }

        known_ref = state.get("order_reference")
        context = f"\nCurrent order reference in this conversation: {known_ref or 'none'}"
        messages = [SystemMessage(content=BASE_SYSTEM + ORDER_SYSTEM + context), *state["messages"][-20:]]

        try:
            model = llm.bind_tools(tools)
            started = time.perf_counter()
            response = model.invoke(messages)
            record_event(
                "llm_tool_loop", thread_id=thread_id, node="order_agent",
                llm_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception:
            record_event("llm_error", thread_id=thread_id, node="order_agent", error_type="llm_failure")
            return {
                "messages": [AIMessage(content=LLM_FAILURE_RESPONSE)],
                "error": {"kind": "llm_failure", "detail_safe": "order agent LLM invoke failed"},
            }

        updates: dict = {
            "messages": [response],
            "error": None,
            "sources_panel": [],
            "tool_iterations": iterations + 1,
        }
        # Tool results from the previous loop iteration are already in state.
        facts = _extract_order_facts(list(state["messages"]))
        if facts:
            updates["order_facts"] = facts
            updates["order_id"] = facts.get("order_id")
        return updates

    return order_agent


def route_after_order_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    if last.type == "ai" and getattr(last, "tool_calls", None):
        return "order_tools"
    return "__end__"


def _extract_order_facts(messages: list) -> dict | None:
    """Capture the latest successful get_order_status payload from tool results."""
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage) or msg.name != "get_order_status":
            continue
        if not isinstance(msg.content, str):
            continue
        try:
            payload = json.loads(msg.content)
        except json.JSONDecodeError:
            continue
        if payload.get("found"):
            return payload
    return None
