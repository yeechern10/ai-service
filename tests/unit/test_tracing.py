from pydantic import SecretStr

from ai_service.config import Settings
from ai_service.ops import tracing


def _settings(pk: str = "", sk: str = "", url: str = "") -> Settings:
    # Explicit values win over any LANGFUSE_* in the environment / .env.
    return Settings(
        langfuse_public_key=SecretStr(pk), langfuse_secret_key=SecretStr(sk), langfuse_base_url=url
    )


def test_disabled_without_keys():
    s = _settings()
    assert s.langfuse_enabled is False
    assert tracing.get_langfuse(s) is None
    assert tracing.langfuse_callbacks(s) == []


def test_enabled_requires_all_three():
    assert _settings("pk", "sk").langfuse_enabled is False
    assert _settings("pk", "sk", "http://x").langfuse_enabled is True


def test_run_config_without_callbacks_is_plain_thread_config():
    assert tracing.run_config("t-1") == {"configurable": {"thread_id": "t-1"}}


def test_run_config_with_callbacks_keeps_thread_id_and_sets_session():
    cb = object()
    config = tracing.run_config("t-1", [cb], eval_case="x")
    assert config["configurable"] == {"thread_id": "t-1"}
    assert config["callbacks"] == [cb]
    assert config["metadata"] == {"langfuse_session_id": "t-1", "eval_case": "x"}


def test_run_config_carries_server_side_customer_identity_with_tracing():
    cb = object()
    config = tracing.run_config("t-1", [cb], customer_id="CUS-0001")
    assert config["configurable"] == {"thread_id": "t-1", "customer_id": "CUS-0001"}
    assert config["callbacks"] == [cb]
    assert "customer_id" not in config["metadata"]  # identity never leaks into trace metadata


def test_strategy_labels_default():
    s = _settings()
    assert s.rag_strategy == "naive rag"
    assert s.chunk_strategy == "clause-level chunk"


def test_submit_handler_passes_tracing_config(monkeypatch):
    from langchain_core.messages import AIMessage

    from ai_service.ui import handlers

    monkeypatch.setattr(handlers.ops_events, "record_event", lambda *a, **k: None)
    seen = {}

    class Graph:
        def invoke(self, payload, config):
            seen["config"] = config
            return {"messages": [AIMessage(content="hi")]}

    cb = object()
    submit = handlers.make_submit_handler(Graph(), [cb])
    submit("hello", [], "thread-9", False)
    assert seen["config"]["configurable"]["thread_id"] == "thread-9"
    assert seen["config"]["callbacks"] == [cb]
    assert seen["config"]["metadata"]["langfuse_session_id"] == "thread-9"
