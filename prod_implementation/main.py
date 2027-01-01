import json
import gradio as gr

from prod_implementation.chat_response import llm_response


def _pretty_json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _source_markdown(rag_response):
    if not rag_response.sources:
        return "_No sources were cited in this response._"
    return "\n".join(
        f"- **[{source.label}]** {source.source}"
        for source in rag_response.sources
    )


def chat(user_prompt: str, history: list | None):
    """Gradio callback: answer the question and refresh the RAG inspector."""
    history = list(history or [])
    if not user_prompt or not user_prompt.strip():
        return (
            history, "", "—", "—", 0.0, 0,
            "_Ask a question to see cited sources._",
            "{}", "[]", "{}", "{}"
        )

    rag_response = llm_response(user_prompt=user_prompt, chat_history=history)

    updated_history = history + [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": rag_response.answer}
    ]

    status_display = f"**{rag_response.status.upper()}**"
    return (
        updated_history,
        "",
        rag_response.retrieval_mode,
        status_display,
        rag_response.retrieval_mode_confidence,
        len(rag_response.retrieved_chunks),
        _source_markdown(rag_response),
        _pretty_json(rag_response.retrieval_metadata),
        _pretty_json([chunk.model_dump(mode="json") for chunk in rag_response.retrieved_chunks]),
        _pretty_json(rag_response.timings),
        _pretty_json(rag_response.model_dump(mode="json"))
    )


with gr.Blocks(title="Insurellm RAG Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Insurellm RAG Assistant\n"
        "Ask a question and inspect how the RAG pipeline routed, retrieved, and answered it."
    )

    with gr.Row():
        with gr.Column(scale=3, min_width=420):
            chatbot = gr.Chatbot(
                label="RAG-powered conversation",
                type="messages",
                height=560,
                show_copy_button=True
            )
            with gr.Row():
                message = gr.Textbox(
                    label="Your question",
                    placeholder="Ask something about Insurellm...",
                    lines=2,
                    scale=5
                )
                submit = gr.Button("Send", variant="primary", scale=1)

        with gr.Column(scale=2, min_width=340):
            gr.Markdown("### RAG response inspector")
            with gr.Row():
                retrieval_mode = gr.Textbox(label="Retrieval strategy", interactive=False)
                response_status = gr.Markdown(label="Response status")
            with gr.Row():
                routing_confidence = gr.Number(label="Routing confidence", precision=3, interactive=False)
                retrieved_count = gr.Number(label="Retrieved documents", precision=0, interactive=False)

            with gr.Accordion("Cited sources", open=True):
                sources = gr.Markdown("_No sources yet._")

            with gr.Accordion("Retrieval metadata", open=False):
                retrieval_metadata = gr.Code(label="Metadata", language="json")

            with gr.Accordion("Retrieved chunks", open=False):
                retrieved_chunks = gr.Code(label="Documents and metadata", language="json")

            with gr.Accordion("Pipeline timings", open=False):
                timings = gr.Code(label="Seconds per stage", language="json")

            with gr.Accordion("Complete RAGResponse", open=False):
                full_response = gr.Code(label="Serialized response", language="json")

    def submit_message(user_prompt, history):
        return chat(user_prompt, history)

    submit.click(
        fn=submit_message,
        inputs=[message, chatbot],
        outputs=[
            chatbot, message, retrieval_mode, response_status,
            routing_confidence, retrieved_count, sources,
            retrieval_metadata, retrieved_chunks, timings, full_response
        ]
    )
    message.submit(
        fn=submit_message,
        inputs=[message, chatbot],
        outputs=[
            chatbot, message, retrieval_mode, response_status,
            routing_confidence, retrieved_count, sources,
            retrieval_metadata, retrieved_chunks, timings, full_response
        ]
    )

if __name__ == "__main__":
    demo.launch()
