"""DeepSeek LLM factory.

Non-streaming invoke with bounded retries (DeepSeek capacity can return 429s).
Tool-calling turns must stay non-streaming: DeepSeek's streaming tool-call
chunks have known index-collision quirks via some gateways.
"""

from langchain_deepseek import ChatDeepSeek

from ai_service.config import Settings, get_settings


def make_llm(settings: Settings | None = None) -> ChatDeepSeek:
    s = settings or get_settings()
    return ChatDeepSeek(
        model=s.deepseek_model,
        api_key=s.deepseek_api_key.get_secret_value(),
        temperature=s.llm_temperature,
        timeout=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
    )
