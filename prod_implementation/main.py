from prod_implementation.chat_response import llm_response

def chat(user_prompt: str, history: list):
    # Step 1: Generate structured RAG response
    rag_response = llm_response(
        user_prompt=user_prompt,
        chat_history=history,
    )
    return rag_response

    # updated_history = history + [
    #     {"role": "user", "content": user_message},
    #     {"role": "assistant", "content": answer}
    # ]

    # return updated_history, sources_text