import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Literal

from prod_implementation.query_router import route_query
from prod_implementation.retrieval_dispatcher import dispatch_retrieval

# ===========================================================================
# Configuration
# ===========================================================================
gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()
llm = ChatGoogleGenerativeAI(model=gemini_model_name, temperature=0)

# ===========================================================================
# Response schemas
# ===========================================================================
class Source(BaseModel):
    label: str
    source: str
    cited: bool = False


class RetrievedChunk(BaseModel):
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGGeneration(BaseModel):
    answer: str = Field(description="The final answer grounded in the retrieved context.")
    cited_sources: list[str] = Field(
        default_factory=list,
        description="The source labels used to support the answer, such as S1 or S2."
    )
    status: Literal["ok", "abstained"] = Field(
        description="Use abstained when the supplied context is insufficient."
    )


class RAGResponse(BaseModel):
    answer: str = ""
    sources: list[Source] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str = ""
    retrieval_mode_confidence: float = 0.0
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    status: Literal["ok", "abstained", "error"] = "ok"


structured_llm = llm.with_structured_output(RAGGeneration)

# ===========================================================================
# Prompt
# ===========================================================================
system_prompt = """
You are an assistant answering questions about Insurellm.

Answer using ONLY the retrieved context below.
- Do not use outside knowledge or invent facts.
- If the context is insufficient, say: "The Knowledge Base does not contain enough information to answer this."
- If only part of the question can be answered, answer that part and state what is missing.
- Cite supporting evidence inline using the exact labels, for example [S1].
- Only cite labels listed under Available Source Labels.
- The cited_sources field must contain the labels actually cited in the answer.

Retrieved Context:
{context}

Available Source Labels:
{source_labels}
"""

payload_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_prompt}")
])

generation_chain = payload_prompt | structured_llm


def _to_langchain_history(chat_history: list | None) -> list:
    """Convert Gradio message dictionaries into LangChain messages."""
    messages = []
    for item in (chat_history or []):
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content", "")
        if not isinstance(content, str) or not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def llm_response(user_prompt: str, chat_history: list | None = None) -> RAGResponse:
    """Run routing, retrieval and structured answer generation."""
    timings: dict[str, float] = {}

    start = time.perf_counter()
    route = route_query(user_prompt)
    timings["routing_seconds"] = round(time.perf_counter() - start, 3)

    start = time.perf_counter()
    retrieval_output = dispatch_retrieval(
        user_question=user_prompt,
        route_query_response=route
    )
    retrieved_docs = retrieval_output["retrieved_docs"]
    timings["retrieval_seconds"] = round(time.perf_counter() - start, 3)

    context_parts = []
    source_lookup = {}
    for i, doc in enumerate(retrieved_docs, start=1):
        label = f"S{i}"
        source = str(doc.metadata.get("source") or doc.metadata.get("file_name") or "unknown")
        source_lookup[label] = {"source": source, "metadata": doc.metadata}
        context_parts.append(f"[{label}]\nSource: {source}\n{doc.page_content}")

    start = time.perf_counter()
    response = generation_chain.invoke({
        "context": "\n\n".join(context_parts) or "No relevant context was retrieved.",
        "source_labels": "\n".join(
            f"{label}: {details['source']}"
            for label, details in source_lookup.items()
        ) or "No source labels are available.",
        "chat_history": _to_langchain_history(chat_history),
        "user_prompt": user_prompt
    })
    timings["generation_seconds"] = round(time.perf_counter() - start, 3)

    valid_labels = set(source_lookup)
    cited_labels = list(dict.fromkeys(
        label for label in response.cited_sources if label in valid_labels
    ))

    # Keep source objects grounded in the documents actually retrieved.
    sources = [
        Source(label=label, source=source_lookup[label]["source"], cited=True)
        for label in cited_labels
    ]

    retrieved_chunks = [
        RetrievedChunk(
            content=doc.page_content,
            metadata={
                key: value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
                for key, value in doc.metadata.items()
            }
        )
        for doc in retrieved_docs
    ]

    return RAGResponse(
        answer=response.answer,
        sources=sources,
        retrieved_chunks=retrieved_chunks,
        retrieval_mode=route.retrieval_mode,
        retrieval_mode_confidence=route.confidence,
        retrieval_metadata={
            "routing_reason": route.reason,
            "documents_retrieved": len(retrieved_docs),
            "retrieval_mode": route.retrieval_mode
        },
        timings=timings,
        status=response.status
    )
