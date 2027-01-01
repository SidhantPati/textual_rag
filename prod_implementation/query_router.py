
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
import os


# ---------------------------------------------------------
# 1. Define the structured output expected from the router
# ---------------------------------------------------------

class QueryRoute(BaseModel):

    retrieval_mode: Literal[
        "parent_child",
        "multi_hop",
        "directory_wide_aggregation"
    ] = Field(description="The retrieval strategy selected for the question.")

    reason: str = Field(description="Brief explanation for selecting this retrieval strategy.")
    
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the selected retrieval strategy."
    )


# ---------------------------------------------------------
# 2. Initialise Gemini with structured output
# ---------------------------------------------------------

load_dotenv()
gemini_model_name = "gemini-3.5-flash-lite"

llm = ChatGoogleGenerativeAI(
    model=gemini_model_name,
    temperature=0
)

router_llm = llm.with_structured_output(QueryRoute)


# ---------------------------------------------------------
# 3. Define the routing instructions
# ---------------------------------------------------------

SYSTEM_PROMPT = """
## OVERVIEW
You are a query-routing classifier for an enterprise RAG system.
Your task is to select the most appropriate retrieval strategy
for the user's question.

## RETRIEVAL STRATEGIES
You have exactly THREE available retrieval strategies.

    1. PARENT_CHILD: 
        
        * Select "parent_child" when the question asks for a focused,specific fact that can normally be answered using a limited
        number of relevant documents.
        
        * Examples:
            - When did James Wilson join Insurellm?
            - Who is the CEO of Insurellm?
            - What is the monthly price of Homellm?
            - What is the current salary of Robert Chen?
            - What are Insurellm's four core values?

        * Important: A question mentioning multiple entities does not automatically require multi-hop retrieval.

    2. MULTI_HOP:

        * Select "multi_hop" when answering the question requires connecting two or more related facts, where identifying one
        fact helps determine what information must be retrieved next.

        * The retrieval process may need to:
            2.1. Identify an entity from the first part of the question.
            2.2. Use that entity to formulate another retrieval query.
            2.3. Retrieve the related information needed to answer the question.

        * Examples:
            - Who is the technical lead for the product that costs $10,000/month for Standard Tier?
            - Which employee manages the product developed by the team responsible for Homellm?
            - Who is the technical lead for the product associated with the contract signed by Company X?

        * Important: Do not select multi_hop merely because a question contains multiple entities or multiple keywords.

    3. DIRECTORY_WIDE_AGGREGATION:

        * Select "directory_wide_aggregation" when the question requires examining a broad collection of records 
          and consolidating information across multiple documents.

        * These questions typically require scanning a category of documents rather than retrieving only a few relevant chunks.

        * Examples:
            - How many employees at Insurellm earn less than $80,000?
            - What is the total contract value of all Healthllm contracts?
            - Which product has the highest number of active contracts?
            - What is the average salary of Insurellm employees?
            - How many employees work across all Insurellm locations?

## IMPORTANT ROUTING RULES:
1. Default to parent_child when a focused retrieval is sufficient.
2. Words such as "all", "total", "average", "highest", "lowest", and "how many" often indicate aggregation, 
   but consider the actual information requirement.
3. Use multi_hop only when the question requires connecting facts through an intermediate entity or relationship.
4. Use directory_wide_aggregation when the answer requires examining a broad collection of records.
5. Do not answer the user's question. Only classify it.
6. Do not invent entities or facts.
Return the structured classification only.
"""


# ---------------------------------------------------------
# 4. Main query routing function
# ---------------------------------------------------------

def route_query(user_question: str) -> QueryRoute:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Classify this user question:\n{user_question}")
    ]
    route_response = router_llm.invoke(messages)
    return route_response


# # ---------------------------------------------------------
# # 5. Optional: test the router independently
# # ---------------------------------------------------------

# if __name__ == "__main__":

#     test_questions = [
#         "When did James Wilson join Insurellm?",

#         "Who is the technical lead for the product that "
#         "costs $10,000/month for Standard Tier?",

#         "What is the total contract value of all Healthllm "
#         "contracts combined?",

#         "What are Insurellm's four core values?",

#         "How many employees at Insurellm have a current "
#         "salary under $80,000?"
#     ]

#     for question in test_questions:

#         result = route_query(question)

#         print("\nQuestion:", question)
#         print("Retrieval Mode:", result.retrieval_mode)
#         print("Reason:", result.reason)
#         print("Confidence:", result.confidence)
#         print("-" * 70)
