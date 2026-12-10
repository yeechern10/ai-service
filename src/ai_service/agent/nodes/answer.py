"""Answer node: turns state into the user-facing message.

Only two paths call the LLM (policy answer with citations, chitchat). Every
fallback is templated so an LLM failure can never mutate the refusal text.
"""

import time

from langchain_core.messages import AIMessage, SystemMessage

from ai_service.agent.prompts import (
    BASE_SYSTEM,
    CHITCHAT_INSTRUCTIONS,
    GUARDRAIL_RESPONSE,
    LLM_FAILURE_RESPONSE,
    POLICY_ANSWER_INSTRUCTIONS,
    POLICY_FALLBACK,
    policy_attribution,
)
from ai_service.agent.state import AgentState
from ai_service.ops.events import record_event

MAX_HISTORY_MESSAGES = 20


def _say(text: str, **extra) -> dict:
    return {"messages": [AIMessage(content=text)], **extra}


def _format_excerpts(retrieved: list[dict]) -> str:
    parts = []
    for chunk in retrieved:
        label = chunk.get("citation") or f"[{chunk.get('doc_id', '?')} §{chunk.get('clause_no', '?')}]"
        parts.append(f"{label}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def make_answer_node(llm):
    def answer(state: AgentState, config=None) -> dict:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        if state.get("guardrail_flags"):
            record_event("guardrail_block", thread_id=thread_id, node="answer",
                         meta={"flags": state["guardrail_flags"]})
            return _say(GUARDRAIL_RESPONSE, sources_panel=[])

        error = state.get("error")
        if error and error.get("kind") == "low_confidence":
            return _say(POLICY_FALLBACK, sources_panel=[])

        intent = state.get("intent") or "chitchat"

        history = list(state.get("messages", []))[-MAX_HISTORY_MESSAGES:]
        if intent == "policy_qa":
            retrieved = state["retrieved"]
            instructions = POLICY_ANSWER_INSTRUCTIONS.format(
                attribution=policy_attribution(retrieved), excerpts=_format_excerpts(retrieved)
            )
        else:
            instructions = CHITCHAT_INSTRUCTIONS

        try:
            started = time.perf_counter()
            response = llm.invoke([SystemMessage(content=BASE_SYSTEM + "\n" + instructions), *history])
            record_event(
                "llm_answer", thread_id=thread_id, node="answer",
                llm_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception:
            record_event("llm_error", thread_id=thread_id, node="answer", error_type="llm_failure")
            return _say(
                LLM_FAILURE_RESPONSE,
                error={"kind": "llm_failure", "detail_safe": "LLM invoke failed"},
                sources_panel=[],
            )
        if intent == "policy_qa":
            return _say(response.content, error=None)
        return _say(response.content, error=None, sources_panel=[])

    return answer
