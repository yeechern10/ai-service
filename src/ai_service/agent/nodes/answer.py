"""Answer node: turns state into the user-facing message.

Only two paths call the LLM (policy answer with citations, chitchat). Every
fallback is templated so an LLM failure can never mutate the refusal text.
"""

from langchain_core.messages import AIMessage, SystemMessage

from ai_service.agent.prompts import (
    BASE_SYSTEM,
    CHITCHAT_INSTRUCTIONS,
    GUARDRAIL_RESPONSE,
    HUMAN_INTERIM_RESPONSE,
    LLM_FAILURE_RESPONSE,
    POLICY_ANSWER_INSTRUCTIONS,
    POLICY_FALLBACK,
)
from ai_service.agent.state import AgentState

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
    def answer(state: AgentState) -> dict:
        if state.get("guardrail_flags"):
            return _say(GUARDRAIL_RESPONSE, sources_panel=[])

        error = state.get("error")
        if error and error.get("kind") == "low_confidence":
            return _say(POLICY_FALLBACK, sources_panel=[])

        intent = state.get("intent") or "chitchat"
        if intent == "human":
            return _say(HUMAN_INTERIM_RESPONSE, sources_panel=[])

        history = list(state.get("messages", []))[-MAX_HISTORY_MESSAGES:]
        if intent == "policy_qa":
            instructions = POLICY_ANSWER_INSTRUCTIONS.format(excerpts=_format_excerpts(state["retrieved"]))
        else:
            instructions = CHITCHAT_INSTRUCTIONS

        try:
            response = llm.invoke([SystemMessage(content=BASE_SYSTEM + "\n" + instructions), *history])
        except Exception:
            return _say(
                LLM_FAILURE_RESPONSE,
                error={"kind": "llm_failure", "detail_safe": "LLM invoke failed"},
                sources_panel=[],
            )
        if intent == "policy_qa":
            return _say(response.content, error=None)
        return _say(response.content, error=None, sources_panel=[])

    return answer
