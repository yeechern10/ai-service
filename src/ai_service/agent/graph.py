"""Graph assembly.

One graph, intent-routed. Every external dependency is injected so tests can
substitute fakes (no LLM/DB needed for graph unit tests):

    build_graph(llm=..., classifier=..., reason_classifier=..., retriever=...,
                refund_retriever=..., query_rewriter=..., order_tools=..., checkpointer=...)

`retriever` (policy Q&A) searches every registered policy; `refund_retriever`
is limited to the refunds policy SRC-001, the only basis of the refund workflow.
`query_rewriter` (optional, policy Q&A only) rewrites the query and/or adds a
HyDE passage before retrieval; None (the default) retrieves on the raw message.

Topology:

    guardrail_input ──flagged──> answer
        └─clean─> router ──policy_qa────> retrieve_policy ───────────> answer ──> END
                    ├────order_status──> order_agent ⇄ order_tools ────────────> END
                    ├────human─────────> human_handoff ────────────────────────> END
                    ├────chitchat──────> answer
                    └────refund────────> refund_collect ──ask──> refund_respond
                                              └─> refund_order_lookup ──> refund_policy_retrieve
                                                  ──> refund_eligibility ──> refund_confirm (interrupt)
                                                      ├─confirmed─> refund_execute ─> refund_respond
                                                      └─declined──> refund_respond
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from ai_service.agent.nodes.agent import make_order_agent_node, route_after_order_agent
from ai_service.agent.nodes.answer import make_answer_node
from ai_service.agent.nodes.human import make_human_node
from ai_service.agent.nodes.policy import make_retrieve_policy_node
from ai_service.agent.nodes.refund import (
    make_refund_collect_node,
    make_refund_eligibility_node,
    make_refund_execute_node,
    make_refund_order_lookup_node,
    make_refund_policy_retrieve_node,
    make_refund_respond_node,
    refund_confirm,
    route_after_collect,
    route_after_confirm,
    route_after_eligibility,
    route_after_refund_lookup,
    route_after_refund_policy,
)
from ai_service.agent.nodes.routing import (
    guardrail_input,
    make_router_node,
    route_after_guardrail,
    route_after_router,
)
from ai_service.agent.state import AgentState
from ai_service.rag.retriever import search_policy, search_refund_policy
from ai_service.tools.orders import get_order_status, list_my_orders
from ai_service.tools.policy import search_policy as search_policy_tool

DEFAULT_ORDER_TOOLS = [get_order_status, list_my_orders, search_policy_tool]


def build_graph(
    *,
    llm,
    classifier,
    reason_classifier=None,
    checkpointer: BaseCheckpointSaver | None = None,
    retriever=search_policy,
    refund_retriever=search_refund_policy,
    query_rewriter=None,
    order_tools=None,
    refund_order_lookup=None,
    refund_executor=None,
    refund_dataset_now=None,
    human_ticket_fn=None,
):
    tools = order_tools or DEFAULT_ORDER_TOOLS
    builder = StateGraph(AgentState)
    builder.add_node("guardrail_input", guardrail_input)
    builder.add_node("router", make_router_node(classifier))
    builder.add_node("retrieve_policy", make_retrieve_policy_node(retriever, query_rewriter))
    builder.add_node("order_agent", make_order_agent_node(llm, tools))
    builder.add_node("order_tools", ToolNode(tools))
    builder.add_node("answer", make_answer_node(llm))
    builder.add_node("human_handoff", make_human_node(human_ticket_fn))

    # refund workflow
    builder.add_node("refund_collect", make_refund_collect_node(reason_classifier, llm=llm))
    builder.add_node("refund_order_lookup", make_refund_order_lookup_node(refund_order_lookup))
    builder.add_node("refund_policy_retrieve", make_refund_policy_retrieve_node(refund_retriever))
    builder.add_node("refund_eligibility", make_refund_eligibility_node(dataset_now_fn=refund_dataset_now))
    builder.add_node("refund_confirm", refund_confirm)
    builder.add_node("refund_execute", make_refund_execute_node(refund_executor))
    builder.add_node("refund_respond", make_refund_respond_node())

    builder.set_entry_point("guardrail_input")
    builder.add_conditional_edges("guardrail_input", route_after_guardrail)
    builder.add_conditional_edges("router", route_after_router)
    builder.add_edge("retrieve_policy", "answer")
    builder.add_conditional_edges("order_agent", route_after_order_agent)
    builder.add_edge("order_tools", "order_agent")
    builder.add_edge("answer", END)
    builder.add_edge("human_handoff", END)

    builder.add_conditional_edges("refund_collect", route_after_collect)
    builder.add_conditional_edges("refund_order_lookup", route_after_refund_lookup)
    builder.add_conditional_edges("refund_policy_retrieve", route_after_refund_policy)
    builder.add_conditional_edges("refund_eligibility", route_after_eligibility)
    builder.add_conditional_edges("refund_confirm", route_after_confirm)
    builder.add_edge("refund_execute", "refund_respond")
    builder.add_edge("refund_respond", END)

    return builder.compile(checkpointer=checkpointer)
