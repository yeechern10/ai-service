"""Graph assembly.

One graph, intent-routed. Every external dependency is injected so tests can
substitute fakes (no LLM/DB needed for graph unit tests):

    build_graph(llm=..., classifier=..., retriever=..., order_tools=..., checkpointer=...)

Topology (refund branch arrives in P4):

    guardrail_input ──flagged──> answer
        └─clean─> router ──policy_qa────> retrieve_policy ──> answer ──> END
                    ├────order_status───> order_agent ⇄ order_tools ──> END
                    └─other intents─────────────────────────> answer ──> END
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from ai_service.agent.nodes.agent import make_order_agent_node, route_after_order_agent
from ai_service.agent.nodes.answer import make_answer_node
from ai_service.agent.nodes.policy import make_retrieve_policy_node
from ai_service.agent.nodes.routing import (
    guardrail_input,
    make_router_node,
    route_after_guardrail,
    route_after_router,
)
from ai_service.agent.state import AgentState
from ai_service.rag.retriever import search_policy
from ai_service.tools.orders import get_order_status
from ai_service.tools.policy import search_policy as search_policy_tool

DEFAULT_ORDER_TOOLS = [get_order_status, search_policy_tool]


def build_graph(
    *,
    llm,
    classifier,
    checkpointer: BaseCheckpointSaver | None = None,
    retriever=search_policy,
    order_tools=None,
):
    tools = order_tools or DEFAULT_ORDER_TOOLS
    builder = StateGraph(AgentState)
    builder.add_node("guardrail_input", guardrail_input)
    builder.add_node("router", make_router_node(classifier))
    builder.add_node("retrieve_policy", make_retrieve_policy_node(retriever))
    builder.add_node("order_agent", make_order_agent_node(llm, tools))
    builder.add_node("order_tools", ToolNode(tools))
    builder.add_node("answer", make_answer_node(llm))

    builder.set_entry_point("guardrail_input")
    builder.add_conditional_edges("guardrail_input", route_after_guardrail)
    builder.add_conditional_edges("router", route_after_router)
    builder.add_edge("retrieve_policy", "answer")
    builder.add_conditional_edges("order_agent", route_after_order_agent)
    builder.add_edge("order_tools", "order_agent")
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=checkpointer)
