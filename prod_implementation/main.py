import gradio as gr
import json
from prod_implementation.chat_response import llm_response

# ============================================================
# Chat Response Handler
# ============================================================
def chat(user_prompt: str, history: list | None=None):
    history = history or []

    if not user_prompt or not user_prompt.strip():
        return (
            history, "No question submitted.", "", None, None,
            [], [], {}, {}
        )
    rag_response = llm_response(user_prompt=user_prompt,chat_history=[])
    sources_text = "\n\n".join(f"- **{source.label}**: {source.source}" for source in rag_response.sources)
    updated_history = history + [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": rag_response.answer}
    ]
    # Convert Pydantic response into a JSON-compatible dictionary
    response_data = rag_response.model_dump(mode="json")

    # Individual observability outputs
    sources_data = response_data["sources"]
    chunks_data = response_data["retrieved_chunks"]
    metadata_data = response_data["retrieval_metadata"]

    return (
        updated_history,
        rag_response.status,
        rag_response.retrieval_mode,
        rag_response.retrieval_mode_confidence,
        rag_response.timings,
        sources_data,
        chunks_data,
        metadata_data,
        response_data
    )

# ============================================================
# Gradio UI
# ============================================================

with gr.Blocks(title="Insurellm RAG Assistant") as demo:

    gr.Markdown(
        """
        # Insurellm RAG Assistant

        Ask questions about Insurellm and inspect how the
        Retrieval-Augmented Generation pipeline processes them.

        **V1: Stateless RAG | Conversation display enabled**
        """
    )

    # ========================================================
    # Conversational Interface
    # ========================================================

    gr.Markdown("## 1. Conversational Interface")

    chatbot = gr.Chatbot(
        label="RAG Conversation",
        height=450
    )

    with gr.Row():

        user_input = gr.Textbox(
            placeholder="Ask a question about Insurellm...",
            label="Your Question",
            scale=8,
            lines=2
        )

        submit_button = gr.Button(
            "Send",
            variant="primary",
            scale=1
        )

    # ========================================================
    # RAG Observability Dashboard
    # ========================================================

    gr.Markdown("---")
    gr.Markdown("## 2. RAG Observability Dashboard")

    with gr.Row():

        response_status = gr.Textbox(
            label="Response Status",
            interactive=False
        )

        retrieval_mode = gr.Textbox(
            label="Retrieval Strategy",
            interactive=False
        )

    with gr.Row():

        routing_confidence = gr.Number(
            label="Retrieval Routing Confidence",
            interactive=False,
            precision=4
        )

        execution_time = gr.Number(
            label="Total Execution Time (seconds)",
            interactive=False,
            precision=2
        )

    # ========================================================
    # Retrieved Sources and Citations
    # ========================================================

    with gr.Accordion(
        "3. Retrieved Sources and Citations",
        open=True
    ):

        gr.Markdown(
            """
            Documents that the generation model identified
            as supporting its answer.
            """
        )

        retrieved_sources = gr.JSON(
            label="Cited Sources"
        )

    # ========================================================
    # Retrieved Documents / Chunks
    # ========================================================

    with gr.Accordion(
        "4. Retrieved Documents / Chunks",
        open=False
    ):

        gr.Markdown(
            """
            Complete retrieved document content and metadata
            passed to the generation model.
            """
        )

        retrieved_chunks = gr.JSON(
            label="Retrieved Chunks"
        )

    # ========================================================
    # Retrieval Metadata
    # ========================================================

    with gr.Accordion(
        "5. Retrieval Metadata",
        open=False
    ):

        retrieval_metadata = gr.JSON(
            label="Dispatcher Metadata"
        )

    # ========================================================
    # Complete RAGResponse
    # ========================================================

    with gr.Accordion(
        "6. Complete RAGResponse Object",
        open=False
    ):

        gr.Markdown(
            """
            Complete structured response returned by
            `llm_response()`, useful for debugging and validation.
            """
        )

        complete_response = gr.JSON(
            label="RAGResponse"
        )

    # ========================================================
    # Event Handling
    # ========================================================

    output_components = [
        chatbot,
        response_status,
        retrieval_mode,
        routing_confidence,
        execution_time,
        retrieved_sources,
        retrieved_chunks,
        retrieval_metadata,
        complete_response
    ]

    # --------------------------------------------------------
    # Send button click
    # --------------------------------------------------------

    submit_button.click(
        fn=chat,
        inputs=[
            user_input,
            chatbot
        ],
        outputs=output_components
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=user_input
    )

    # --------------------------------------------------------
    # Enter key submission
    # --------------------------------------------------------

    user_input.submit(
        fn=chat,
        inputs=[
            user_input,
            chatbot
        ],
        outputs=output_components
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=user_input
    )

    # --------------------------------------------------------
    # Clear conversation and observability dashboard
    # --------------------------------------------------------

    clear_button = gr.ClearButton(
        components=[
            chatbot,
            user_input,
            response_status,
            retrieval_mode,
            routing_confidence,
            execution_time,
            retrieved_sources,
            retrieved_chunks,
            retrieval_metadata,
            complete_response
        ],
        value="Clear Conversation"
    )


# ============================================================
# 3. Launch Application
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )
