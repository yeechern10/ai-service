"""Graph assembly.

One graph, intent-routed. Every external dependency is injected so tests can
substitute fakes (no LLM/DB needed for graph unit tests):

    build_graph(llm=..., classifier=..., retriever=..., checkpointer=...)

Topology (P2 scope — order/refund branches are extended in P3/P4):

    guardrail_input ──flagged──> answer
        └─clean─> router ──policy_qa──> retrieve_policy ──> answer ──> END
                    └─other intents────────────────────────> answer ──> END
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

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


def build_graph(*, llm, classifier, checkpointer: BaseCheckpointSaver | None = None, retriever=search_policy):
    builder = StateGraph(AgentState)
    builder.add_node("guardrail_input", guardrail_input)
    builder.add_node("router", make_router_node(classifier))
    builder.add_node("retrieve_policy", make_retrieve_policy_node(retriever))
    builder.add_node("answer", make_answer_node(llm))

    builder.set_entry_point("guardrail_input")
    builder.add_conditional_edges("guardrail_input", route_after_guardrail)
    builder.add_conditional_edges("router", route_after_router)
    builder.add_edge("retrieve_policy", "answer")
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=checkpointer)
