"""Gradio demo app: chat + sources panel + honesty banners.

Run:  uv run python -m ai_service.ui.app
"""

import atexit

import gradio as gr
from langgraph.checkpoint.postgres import PostgresSaver

from ai_service.agent.graph import build_graph
from ai_service.agent.llm import make_llm
from ai_service.agent.router import make_llm_classifier
from ai_service.config import get_settings
from ai_service.logging import configure_logging
from ai_service.ui.handlers import make_submit_handler, new_thread_id

HEADER_MD = """
# Olist Demo Store — AI Customer Service

**Demo notices:** order data is *Olist historical sample data (2016-2018)*, not a live store ·
policy answers reference *Shopee Malaysia's Refunds and Return Policy (SRC-001)* for
demonstration only — not Olist seller policy · refunds are *simulated*; nothing real is charged
or refunded.
"""


def build_runtime_graph():
    """Wire the real graph: DeepSeek LLM, Postgres checkpointer (app role)."""
    settings = get_settings()
    # One-time checkpointer table setup as owner (tables land in the app schema);
    # the runtime saver then connects as the least-privilege app role.
    with PostgresSaver.from_conn_string(settings.owner_dsn_app) as setup_saver:
        setup_saver.setup()
    saver_cm = PostgresSaver.from_conn_string(settings.app_dsn_app)
    checkpointer = saver_cm.__enter__()
    atexit.register(lambda: saver_cm.__exit__(None, None, None))

    llm = make_llm(settings)
    return build_graph(llm=llm, classifier=make_llm_classifier(llm), checkpointer=checkpointer)


def create_app(graph=None) -> gr.Blocks:
    graph = graph or build_runtime_graph()
    submit = make_submit_handler(graph)

    with gr.Blocks(title="Olist Demo Store — AI Customer Service") as demo:
        gr.Markdown(HEADER_MD)
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(type="messages", height=520, label="Chat")
                message = gr.Textbox(
                    label="Your message",
                    placeholder="e.g. Can I return an item that arrived damaged?",
                )
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    new_chat = gr.Button("New conversation")
            with gr.Column(scale=2):
                gr.Markdown("### Sources")
                sources = gr.Markdown("")

        thread_id = gr.State(new_thread_id())
        inputs = [message, chatbot, thread_id]
        outputs = [chatbot, message, sources]
        message.submit(submit, inputs, outputs)
        send.click(submit, inputs, outputs)
        new_chat.click(lambda: ([], "", new_thread_id()), outputs=[chatbot, sources, thread_id])
    return demo


def main() -> None:
    configure_logging()
    create_app().launch()


if __name__ == "__main__":
    main()
