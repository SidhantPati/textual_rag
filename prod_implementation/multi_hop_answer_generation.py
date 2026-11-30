from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatMessagePromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from prod_implementation.answer_generation import parent_child_retriever
from pydantic import BaseModel, Field

gemini_model_name = "gemini-3.5-flash-lite"

class QueryDecomposerOutput(BaseModel):
    sub_queries: list[str] = Field(description="Ordered list of sub-queries identified by user_prompt decomposition")

class QueryReWritterOutput(BaseModel):
    resolved_query: str = Field(description="Re-constructed query enriched with relevant data")

llm = ChatGoogleGenerativeAI(model=gemini_model_name).with_structured_output(QueryDecomposerOutput)
re_writter_llm = ChatGoogleGenerativeAI(model=gemini_model_name).with_structured_output(QueryReWritterOutput)

def query_decomposer(user_prompt: str):
    system_prompt = """
    You are an expert query decomposition engine for a multi-hop Retrieval-Augmented Generation (RAG) system. 
    Your task is to break down complex user questions into atomic, retrieval-optimized sub-queries.

    ## CRITICAL RULES
    * Each sub-query needs to be a short, specific independent question. 
    * If answering the user question requires combining facts across different sections or documents, 
        break the user question into 2 to 4 distinct sub-queries in correct logical order.
    * Each sub-query should be specific and suitable for RAG document retrieval
    * Avoid any un-necessary sub-queries

    ## EXAMPLES:
    * user_prompt: Who signed the contract for the client that pays $18,000/month for Carllm?
    * Response: 
        1. Which client has a Carllm contract costing $18,000 per month?
        2. Who signed the Carllm contract for that client?
    """

    message = [
        SystemMessage(content = system_prompt),
        HumanMessage(content = user_prompt)
    ]
    response = llm.invoke(message)
    return response.sub_queries

def query_re_writter(sub_query: str, findings: list[Document]):
    if not findings:
        return sub_query
    
    findings_till_now = "\n\n".join(doc.page_content for doc in findings)
    system_prompt = """
    You are a question re-writter, which takes a vague question and historical findings to 
    re-write the follow-up question into a concrete, self-contained query for vector retrieval.

    ## FINDINGS
    {findings_till_now}

    ## QUESTION
    {sub_query}
    
    ## CRITICAL RULES
    * Keep the rewritten query concise, focused and enriched with relevant keywords based on the findings.
    * Replace vague references (like "that client", "their CEO", "the contract") with exact names, IDs, or values found in the historical findings.
    """
    message = ChatMessagePromptTemplate.from_messages([
        ("system",system_prompt)
    ])
    formatted_message = message.format_messages(
        findings_till_now = findings_till_now,
        sub_query = sub_query
    )
    response = re_writter_llm.invoke(formatted_message)
    return response.resolved_query


def retrieve_chunks_from_subqueries(sub_queries: list[str]):
    all_findings = []
    scanned_parent_ids = set()
    for sub_query in sub_queries:
        re_written_query = query_re_writter(sub_query, all_findings)
        retrieved_chunks = parent_child_retriever(re_written_query, child_k=25, parent_k=5)
        for chunk in retrieved_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if parent_id not in scanned_parent_ids:
                scanned_parent_ids.add(parent_id)
                all_findings.append(chunk)
    return all_findings

def multi_hop_retriever(user_prompt: str):
    sub_queries = query_decomposer(user_prompt)
    if not sub_queries:
        sub_queries = [user_prompt]
    all_findings = retrieve_chunks_from_subqueries(sub_queries)
    return all_findings