"""Gradio demo app: chat + sources panel + refund confirmation + feedback + ops tab.

Run:  uv run python -m ai_service.ui.app
"""

import atexit

import gradio as gr
from langgraph.checkpoint.postgres import PostgresSaver

from ai_service.agent.graph import build_graph
from ai_service.agent.llm import make_llm
from ai_service.agent.query_rewrite import make_query_rewriter
from ai_service.agent.router import make_llm_classifier
from ai_service.config import get_settings
from ai_service.db.engine import get_app_engine
from ai_service.logging import configure_logging
from ai_service.ops.tracing import flush_langfuse, langfuse_callbacks
from ai_service.ui.handlers import (
    make_feedback_handler,
    make_ops_handler,
    make_resume_handler,
    make_submit_handler,
    new_thread_id,
)

HEADER_MD = """
# Olist Demo Store — AI Customer Service

**Demo notices:** order data is *Olist historical sample data (2016-2018)*, not a live store ·
policy answers reference *Shopee Malaysia platform policies* (Refunds and Return Policy
SRC-001, terms of service, privacy and more) for demonstration only — not Olist seller policy ·
refunds are *simulated*; nothing real is charged or refunded.
"""


def build_runtime_graph(**overrides):
    """Wire the real graph: DeepSeek LLM, Postgres checkpointer (app role).

    `overrides` go to build_graph (e.g. the answer eval's SRC-001-only retriever).
    The policy query rewriter follows settings.query_rewrite / query_hyde (None when both off).
    """
    settings = get_settings()
    # One-time checkpointer table setup as owner (tables land in the app schema);
    # the runtime saver then connects as the least-privilege app role.
    with PostgresSaver.from_conn_string(settings.owner_dsn_app) as setup_saver:
        setup_saver.setup()
    saver_cm = PostgresSaver.from_conn_string(settings.app_dsn_app)
    checkpointer = saver_cm.__enter__()
    atexit.register(lambda: saver_cm.__exit__(None, None, None))

    llm = make_llm(settings)
    overrides.setdefault("query_rewriter", make_query_rewriter(llm, settings))
    return build_graph(llm=llm, classifier=make_llm_classifier(llm), checkpointer=checkpointer, **overrides)


def create_app(graph=None) -> gr.Blocks:
    settings = get_settings()
    graph = graph or build_runtime_graph()
    # Fixed demo identity from server settings — bound into the handlers by closure,
    # so the browser can't change it (not authentication; see the header note).
    customer_id = settings.demo_customer_alias
    callbacks = langfuse_callbacks(settings)  # [] when Langfuse is not configured
    if callbacks:
        atexit.register(flush_langfuse)
    submit = make_submit_handler(graph, callbacks, customer_id=customer_id)

    with gr.Blocks(title="Olist Demo Store — AI Customer Service") as demo:
        gr.Markdown(HEADER_MD)
        gr.Markdown(
            f"**Demo customer: `{customer_id}`** — fixed demo identity; "
            "no sign-in or authentication."
        )
        with gr.Tabs():
            with gr.Tab("Chat"):  # noqa: SIM117 - Gradio layout uses context nesting
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(type="messages", height=520, label="Chat")
                        message = gr.Textbox(
                            label="Your message",
                            placeholder=(
                                "e.g. Where is my latest order? · "
                                "Can I return an item that arrived damaged?"
                            ),
                        )
                        # Shown only while the graph sits at the refund interrupt.
                        confirm_row = gr.Row(visible=False)
                        with confirm_row:
                            confirm_btn = gr.Button("Confirm simulated refund", variant="primary")
                            cancel_btn = gr.Button("Cancel", variant="stop")
                        with gr.Row():
                            send = gr.Button("Send", variant="primary")
                            new_chat = gr.Button("New conversation")
                        with gr.Row():
                            thumbs_up = gr.Button("👍 Helpful", size="sm")
                            thumbs_down = gr.Button("👎 Not helpful", size="sm")
                            feedback_ack = gr.Markdown("")
                    with gr.Column(scale=2):
                        gr.Markdown("### Sources")
                        sources = gr.Markdown("")
            with gr.Tab("Ops"):
                gr.Markdown(
                    "Demo ops view: recent events, open human tickets, feedback. "
                    "Gated by a single env-configured token (not real auth)."
                )
                ops_token = gr.Textbox(label="Ops token", type="password")
                ops_load = gr.Button("Load ops view")
                ops_status = gr.Markdown("")
                ops_events_df = gr.Dataframe(label="Recent events")
                ops_tickets_df = gr.Dataframe(label="Human follow-up tickets (demo)")
                ops_feedback_df = gr.Dataframe(label="Feedback summary")

        thread_id = gr.State(new_thread_id())
        pending = gr.State(False)

        submit_inputs = [message, chatbot, thread_id, pending]
        submit_outputs = [chatbot, message, sources, confirm_row, pending]
        message.submit(submit, submit_inputs, submit_outputs)
        send.click(submit, submit_inputs, submit_outputs)

        resume_inputs = [chatbot, thread_id, pending]
        resume_outputs = [chatbot, sources, confirm_row, pending]
        confirm = make_resume_handler(graph, confirmed=True, callbacks=callbacks, customer_id=customer_id)
        cancel = make_resume_handler(graph, confirmed=False, callbacks=callbacks, customer_id=customer_id)
        confirm_btn.click(confirm, resume_inputs, resume_outputs)
        cancel_btn.click(cancel, resume_inputs, resume_outputs)

        thumbs_up.click(make_feedback_handler("up"), inputs=[thread_id], outputs=[feedback_ack])
        thumbs_down.click(make_feedback_handler("down"), inputs=[thread_id], outputs=[feedback_ack])

        new_chat.click(
            lambda: ([], "", new_thread_id(), False, gr.Row(visible=False), ""),
            outputs=[chatbot, sources, thread_id, pending, confirm_row, feedback_ack],
        )

        ops_load.click(
            make_ops_handler(settings, get_app_engine()),
            inputs=[ops_token],
            outputs=[ops_status, ops_events_df, ops_tickets_df, ops_feedback_df],
        )
    return demo


def main() -> None:
    configure_logging()
    create_app().launch()


if __name__ == "__main__":
    main()
