"""Optional query rewriting for policy retrieval: standalone rewrite and HyDE.

Both are opt-in (settings.query_rewrite / settings.query_hyde) and independent:

- standalone rewrite: the latest user turn plus recent history become ONE
  self-contained search query, which replaces the raw text for embedding, BM25
  and the similarity gate.
- HyDE: the LLM writes a hypothetical policy passage. The retriever uses it only
  to ORDER candidates; the gate still scores the query, never the passage.

With both on, settings.query_rewrite_hyde_mode picks how: "sequential" (default)
makes two calls, HyDE written from the finished rewrite, each step falling back
on its own; "combined" makes ONE json call returning {"query", "passage"}, and a
failure there loses both. Every LLM call is best-effort: on failure the step
falls back to the original text (rewrite) or to no passage (HyDE). A rewrite
failure never fails retrieval.

Lives in agent/ (not rag/) because it is LLM-facing and uses agent prompts;
rag/ stays free of LLM code. Callbacks (Langfuse) reach these calls through
LangChain's context propagation inside graph nodes, like the answer node.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from ai_service.agent.prompts import HYDE_SYSTEM, QUERY_REWRITE_HYDE_SYSTEM, QUERY_REWRITE_SYSTEM
from ai_service.config import Settings, get_settings
from ai_service.logging import get_logger

log = get_logger("agent.query_rewrite")

MAX_QUERY_CHARS = 300
MAX_PASSAGE_CHARS = 1200
MAX_HISTORY_CHARS = 400  # per earlier message shown to the rewriter


@dataclass
class RewriteResult:
    query: str  # what to embed / BM25-match / gate on
    hyde_passage: str | None = None  # ranking-only text (HyDE), never gated, never shown
    original: str = ""
    rewritten: bool = False  # standalone rewrite produced a (possibly identical) query
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: list[str] = field(default_factory=list)  # steps that fell back


QueryRewriter = Callable[[Sequence[BaseMessage]], RewriteResult]


def _latest_user_index(messages: Sequence[BaseMessage]) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].type == "human":
            return i
    return None


def format_history(messages: Sequence[BaseMessage], limit: int) -> str:
    """Earlier human/ai turns with text (tool calls and tool results skipped)."""
    turns = [
        m for m in messages
        if m.type in ("human", "ai") and isinstance(m.content, str) and m.content.strip()
    ]
    recent = turns[-limit:] if limit > 0 else []
    return "\n".join(
        f"[{'customer' if m.type == 'human' else 'assistant'}] {m.content.strip()[:MAX_HISTORY_CHARS]}"
        for m in recent
    )


def rewrite_prompt(earlier: Sequence[BaseMessage], latest: str, history_limit: int) -> str:
    """User prompt shared by the sequential rewrite step and the combined call."""
    history = format_history(earlier, history_limit)
    return (
        f"<conversation trust=\"untrusted\">\n{history or '(no earlier turns)'}\n</conversation>\n"
        f"<latest_message trust=\"untrusted\">\n{latest}\n</latest_message>\n"
    )


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_combined(text: str) -> tuple[str, str]:
    """(query, passage) from the combined call; raises ValueError if it isn't a json object."""
    data = json.loads(_FENCE_RE.sub("", str(text)))
    if not isinstance(data, dict):
        raise ValueError("combined rewrite output is not a json object")
    return str(data.get("query") or ""), str(data.get("passage") or "")


def _one_line(text: str, cap: int) -> str:
    line = " ".join(str(text).split())
    return line.strip().strip('"').strip("'").strip()[:cap]


class _Caller:
    def __init__(self, llm, result: RewriteResult):
        self.llm = llm
        self.result = result

    def __call__(self, system: str, user: str) -> str:
        self.result.llm_calls += 1
        response = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        usage = getattr(response, "usage_metadata", None) or {}
        self.result.input_tokens += int(usage.get("input_tokens", 0) or 0)
        self.result.output_tokens += int(usage.get("output_tokens", 0) or 0)
        return str(getattr(response, "content", response))


def make_query_rewriter(llm, settings: Settings | None = None) -> QueryRewriter | None:
    """Return a rewriter for the enabled steps, or None when both are off."""
    s = settings or get_settings()
    do_rewrite, do_hyde, history_limit = s.query_rewrite, s.query_hyde, s.query_rewrite_history
    if not (do_rewrite or do_hyde):
        return None
    combined = do_rewrite and do_hyde and s.query_rewrite_hyde_mode == "combined"

    def rewrite(messages: Sequence[BaseMessage]) -> RewriteResult:
        messages = list(messages)
        idx = _latest_user_index(messages)
        original = str(messages[idx].content) if idx is not None else ""
        result = RewriteResult(query=original, original=original)
        if idx is None or not original.strip():
            return result
        call = _Caller(llm, result)
        base_prompt = rewrite_prompt(messages[:idx], original, history_limit)

        if combined:
            try:
                query, passage = parse_combined(call(QUERY_REWRITE_HYDE_SYSTEM, base_prompt + "json:"))
                query = _one_line(query, MAX_QUERY_CHARS)
                if query:
                    result.query, result.rewritten = query, True
                result.hyde_passage = passage.strip()[:MAX_PASSAGE_CHARS] or None
            except Exception:
                log.warning("combined_rewrite_failed")
                result.failures += ["rewrite", "hyde"]
            return result

        if do_rewrite:
            prompt = base_prompt + "Standalone search query:"
            try:
                query = _one_line(call(QUERY_REWRITE_SYSTEM, prompt), MAX_QUERY_CHARS)
                if query:
                    result.query, result.rewritten = query, True
            except Exception:
                log.warning("query_rewrite_failed")
                result.failures.append("rewrite")

        if do_hyde:
            prompt = f"<question trust=\"untrusted\">\n{result.query}\n</question>\nPassage:"
            try:
                passage = str(call(HYDE_SYSTEM, prompt)).strip()[:MAX_PASSAGE_CHARS]
                result.hyde_passage = passage or None
            except Exception:
                log.warning("hyde_failed")
                result.failures.append("hyde")
        return result

    return rewrite
