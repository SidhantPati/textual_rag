from prod_implementation.query_router import route_query, QueryRoute
from prod_implementation.answer_generation import parent_child_retriever
from prod_implementation.multi_hop_retrieval import multi_hop_retriever
from prod_implementation.holistic_table_based_retrieval import lexical_fact_store_retriever

def dispatch_retrieval(
    user_question: str,
    route_query_response: QueryRoute | None = None):
    
    # Step 1: Classify the question if no route was provided
    if route_query_response is None:
        route_query_response = route_query(user_question)
    retrieval_mode = route_query_response.retrieval_mode

    # Step 2: Invoke the appropriate retriever
    if retrieval_mode == "multi_hop":
        retrieved_docs = multi_hop_retriever(user_prompt=user_question)

    elif retrieval_mode == "directory_wide_aggregation":
        retrieved_docs = lexical_fact_store_retriever(user_question=user_question)
    
    else:
        retrieved_docs = parent_child_retriever(user_prompt=user_question,child_k=30,parent_k=5)

    # Step 3: Return a standardized result
    return {
        "question": user_question,
        "retrieval_mode": retrieval_mode,
        "reason": route_query_response.reason,
        "confidence": route_query_response.confidence,
        "retrieved_docs": retrieved_docs,
        "documents_retrieved": len(retrieved_docs)
    }
