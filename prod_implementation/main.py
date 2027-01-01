from prod_implementation.chat_response import llm_response

def chat(user_prompt: str, history: list | None=None):
    rag_response = llm_response(user_prompt=user_prompt,chat_history=[])

    sources_text = "\n\n".join(f"- **{source.label}**: {source.source}" for source in rag_response.sources)

    updated_history = history + [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": rag_response.answer}
    ]

    return updated_history, sources_text