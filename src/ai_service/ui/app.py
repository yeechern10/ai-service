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
from ai_service.ui.handlers import make_resume_handler, make_submit_handler, new_thread_id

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
                # Refund confirmation: shown only while the graph sits at the interrupt.
                confirm_row = gr.Row(visible=False)
                with confirm_row:
                    confirm_btn = gr.Button("✅ Confirm simulated refund", variant="primary")
                    cancel_btn = gr.Button("❌ Cancel")
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    new_chat = gr.Button("New conversation")
            with gr.Column(scale=2):
                gr.Markdown("### Sources")
                sources = gr.Markdown("")

        thread_id = gr.State(new_thread_id())
        pending = gr.State(False)

        submit_inputs = [message, chatbot, thread_id, pending]
        submit_outputs = [chatbot, message, sources, confirm_row, pending]
        message.submit(submit, submit_inputs, submit_outputs)
        send.click(submit, submit_inputs, submit_outputs)

        resume_inputs = [chatbot, thread_id, pending]
        resume_outputs = [chatbot, sources, confirm_row, pending]
        confirm_btn.click(make_resume_handler(graph, confirmed=True), resume_inputs, resume_outputs)
        cancel_btn.click(make_resume_handler(graph, confirmed=False), resume_inputs, resume_outputs)

        new_chat.click(
            lambda: ([], "", new_thread_id(), False, gr.Row(visible=False)),
            outputs=[chatbot, sources, thread_id, pending, confirm_row],
        )
    return demo


def main() -> None:
    configure_logging()
    create_app().launch()


if __name__ == "__main__":
    main()
