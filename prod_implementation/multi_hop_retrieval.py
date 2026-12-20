from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from prod_implementation.answer_generation import parent_child_retriever, re_rank_chunks
from pydantic import BaseModel, Field

gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()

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
    * Identify the entities and relationships required to answer the original question. 
    * If answering the user question requires combining facts across different sections or documents, 
        break the user question into 2 to 4 distinct sub-queries in correct logical order, where 
        - The current sub-query must identify the entity or fact required to answer the following question.
        - Subsequent following sub-queries must refer to the entity identified in the previous step.
        - When the entity is not yet known, use a placeholder such as "the product identified in the first step".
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
    You are a question re-writter for a multi-hop RAG system. You take take user prompt question 
    and historical findings to re-write the user prompt question into a concrete, self-contained 
    prompt enriched with historical findings for vector retrieval.

    ## HISTORICAL FINDINGS
    {findings_till_now}
    
    ## CRITICAL RULES
    * Resolve references using the historical findings.
    * Identify the exact entity identified in the historical findings.
    * Remove irrelevant details from previous hops, such as pricing, contract terms, customer names, 
        and dates, unless they are essential to the current subquery.
    * Preserve the original intent of the question.
    * NEVER introduce alternative products or entities that were not established by the findings.
    * Keep the rewritten query concise and optimized for semantic and lexical retrieval.
    * Replace vague references (like "that client", "their CEO", "the contract") with exact names, 
        IDs, or values found in the historical findings.
    """
    message = ChatPromptTemplate.from_messages([
        ("system",system_prompt),
        ("human","{sub_query}")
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
    # print(f"\n======================= Sub-Queries: \n{sub_queries}")
    for sub_query in sub_queries:
        re_written_query = query_re_writter(sub_query, all_findings)
        # print(f"\n\n===================Re-wrtitten Query: {re_written_query}==================\n\n")
        retrieved_chunks = parent_child_retriever(re_written_query, child_k=30, parent_k=5)
        # print(f"\n============== {len(retrieved_chunks)} Parent Chunks Retrieved\n")
        for chunk in retrieved_chunks:
            # print(f"\n---------------------------------Chunk: \n{chunk}")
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
    # re_ranked_chunks = re_rank_chunks(user_prompt,all_findings)
    return all_findings

# multi_hop_retriever("Who is the technical lead for the product that costs $10,000/month for Standard Tier?")
# multi_hop_retriever("Who is the technical lead for Homellm product developed by Insurellm?")
# multi_hop_retriever("Who is the technical lead for Homellm or Rellm products developed by Insurellm?")
# print(f"\n============== {len(response)} Parent Chunks Retrieved\n")
# for i in response:
#     print("\n\n=====================================\n\n")
#     print(i)