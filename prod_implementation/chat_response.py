from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from prod_implementation.query_router import route_query
from prod_implementation.retrieval_dispatcher import dispatch_retrieval
from pydantic import BaseModel, Field
from typing import Literal
import time

# ===========================================================================
# Configuration
# ===========================================================================
gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()
llm = ChatGoogleGenerativeAI(model_name = gemini_model_name, temperature=0)

# ===========================================================================
# LLM Output Scehma
# ===========================================================================
class Source(BaseModel):
    label: str
    source: str
    cited: bool = False


class RetrievedChunk(BaseModel):
    content: str
    metadata: dict = Field(default_factory=dict)


# The fields Gemini is responsible for generating
class RAGGeneration(BaseModel):
    answer: str = Field(description="The final answer grounded in the retrieved context.")
    cited_sources: list[str] = Field(default_factory=list,description="Source labels actually used to support the answer.")
    status: Literal["ok", "abstained"] = Field(description="Whether the question was answered or the system abstained.")


# The complete response returned by your RAG application
class RAGResponse(BaseModel):
    answer: str = ""
    sources: list[Source] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str = ""
    retrieval_mode_confidence: float = 0.0
    retrieval_metadata: dict = Field(default_factory=dict)
    timings: float = 0.0
    status: Literal["ok", "abstained", "error"] = "ok"
    error_message: str | None = None

structired_llm = llm.with_structured_output(RAGGeneration)

# ===========================================================================
# Prompt Engineering
# ===========================================================================
system_prompt = """
You are an assistant answering questions about Insurellm.

Answer the user's question using ONLY the retrieved context.

Rules:
1. Do not use outside knowledge.
2. Do not invent names, dates, numbers or relationships.
3. If the context does not contain sufficient evidence,
   explicitly abstain from answering.
4. If only part of the question can be answered, answer that part
   and explain what information is missing.
5. Cite supporting documents using their exact source labels.
6. Only include source labels that appear in the retrieved context.

Return the answer using the supplied structured output schema.

Retrieved Context:
{context}

Available Source Labels:
{source_labels}
"""

payload_prompt = ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    MessagesPlaceholder(variable_name = "chat_history"),
    ("human","{user_prompt}")
])

generation_llm = payload_prompt | structired_llm

# ===========================================================================
# Helper Function
# ===========================================================================
def llm_response(user_prompt: str, chat_history: list = []):
    start_time = time.perf_counter()
    retrieval_strategy = route_query(user_prompt)
    retrieval_mode=retrieval_strategy.retrieval_mode
    retrieval_mode_confidence = retrieval_strategy.confidence
    retrieval_pipeline_output = dispatch_retrieval(user_prompt,retrieval_strategy)
    retrieved_docs = retrieval_pipeline_output.retrieved_docs

    # Build context and source labels
    context_parts = []
    source_lookup = {}

    for i, doc in enumerate(retrieved_docs, start=1):

        source = doc.metadata.get("source", "unknown")
        label = f"S{i}"
        source_lookup[label] = {
            "source": source,
            "metadata": doc.metadata
        }
        context_parts.append(
            f"[{label}]\n"
            f"Source: {source}\n"
            f"{doc.page_content}"
        )

    text_context = "\n\n".join(context_parts)
    source_labels = "\n".join(
        f"{label}: {details['source']}"
        for label, details in source_lookup.items()
    )

    response = generation_llm.invoke({
        "context": text_context,
        "source_labels": source_labels,
        "chat_history": chat_history,
        "user_prompt": user_prompt
    })

    # ===========================================================================
    # Processing response for RAGResponse
    # ===========================================================================

    # Validate citations against actual retrieved documents
    valid_labels = set(source_lookup.keys())
    cited_labels = list(dict.fromkeys(
        label for label in response.cited_sources
        if label in valid_labels
    ))

    # Build source metadata from actual documents
    sources = [
        Source(
            label=label,
            source=source_lookup[label]["source"],
            cited=True
        )
        for label in cited_labels
    ]

    # Build retrieved chunks from actual documents
    retrieved_chunks = [
        RetrievedChunk(
            content=doc.page_content,
            metadata=doc.metadata
        )
        for doc in retrieved_docs
    ]

    # Determine final status
    status = (
        "abstained"
        if response.status == "abstained"
        else "ok"
    )

    execution_time = round(time.perf_counter()-start_time,2)

    return RAGResponse(
        answer=response.answer,
        sources=sources,
        retrieval_mode=retrieval_mode,
        retrieval_mode_confidence=retrieval_mode_confidence,
        retrieval_metadata={
            "documents_retrieved": len(retrieved_docs)
        },
        retrieved_chunks=retrieved_chunks,
        timings = execution_time,
        status=status
    )