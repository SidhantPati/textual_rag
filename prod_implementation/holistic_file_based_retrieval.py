import json
import re
import sqlite3
from collections import defaultdict
from langchain_core.messages import HumanMessage
from langchain_core.messages.system import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# ===========================================================================
# Configuration
# ===========================================================================
MAP_BATCH_SIZE = 15
BASE_DIR = Path(__file__).resolve().parent.parent
parent_non_vector_db_path = BASE_DIR / "databases" / "PROD_parent_records.sqlite3"
gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()

llm = ChatGoogleGenerativeAI(model=gemini_model_name)

# ===========================================================================
# LLM Output Scehma
# ===========================================================================
class MappedFact(BaseModel):
    source_id: int = Field(description="ID of source filename from which the fact was extracted")
    fact: str = Field(description="Extract facts from the document")

class DirectoryFacts(BaseModel):
    facts: list[MappedFact] = Field(description="Facts extracted from the supplied documents")

fact_extractor_llm = llm.with_structured_output(DirectoryFacts)

class AggregatedFact(BaseModel):
    fact: str = Field(description="Consolidated factual claim")
    sources: str = Field(description="Source filenames supporting this claim")
    evidence: str = Field(description="Supporting evidence")

class AggregatedEvidence(BaseModel):
    facts: list[AggregatedFact] = Field(description="Deduplicated and consolidated evidence")

reducer_llm = llm.with_structured_output(AggregatedEvidence)
# ===========================================================================
# Helper Functions
# ===========================================================================
def retrieve_all_parent_chunks(source_type: str):
    """
    Retrieve every parent chunk belonging to a directory.

    Examples:
        products
        employees
        contracts
        clients

    Unlike similarity retrieval, this does not apply top_k.
    """
    # Load all parent chunks
    connection = sqlite3.connect(parent_non_vector_db_path)
    rows = connection.execute("""
    SELECT page_content, metadata 
    FROM parent_documents
    """).fetchall()
    connection.close()

    grouped_docs = defaultdict(list)
    for page_content, metadata_json in rows:
        metadata = json.loads(metadata_json)
        if metadata.get("source_type")!= source_type:
            continue
        source = metadata.get("source","unknown")
        start_index = metadata.get("start_index",0)
        grouped_docs[source].append({
            "content":page_content,
            "start_index":start_index,
            "file_name":metadata.get("file_name","unknown")
        })
    
    # Reconstruct documents in same order
    documents = []
    for source, chunks in grouped_docs.items():
        chunks.sort(key=lambda x: x["start_index"]) # sort in ascending order
        documents.append({
            "source": source,
            "file_name": chunks[0]["file_name"],
            "content": "\n\n".join(chunk["content"] for chunk in chunks)
        })
    
    return documents

# MAP: Extract facts from multiple documents in a single LLM invocation.
def map_facts_from_doc_batches(prompt: str, document_batch: list[dict]):
    system_prompt = """
    You are an information extraction engine.

    You will receive multiple source documents.

    Extract ONLY facts from these documents that help
    answer the user's question.

    Rules:
    1. Do not invent facts.
    2. Preserve names, product names, prices and relationships.
    3. Return an empty facts list if no relevant facts exist.
    4. Keep each extracted fact concise and specific.
    5. Every fact MUST contain its correct source_id.
    6. Use only source_ids supplied in the document context.
    7. Never attribute a fact to a different document.
    8. Extract facts independently from each document.
    """

    source_id_mapping = {}
    doc_context = []
    for index, doc in enumerate(document_batch):
        source_id_mapping[index] = doc["file_name"]
        doc_context.append(
            f"""
            SOURCE ID: 
            {index}

            CONTENT:
            {doc["content"]}
            """
        )
    
    human_prompt = f"""
    USER PROMPT:
    {prompt}

    Extract relevant facts from the following documents.

    DOCUMENT CONTEXT:
    {chr(10).join(doc_context)}

    Return the source_id for every extracted fact.
    """

    message = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]

    response = fact_extractor_llm.invoke(message)
    
    return [
        {
            "source":source_id_mapping.get(item.source_id),
            "fact": item.fact
        }
        for item in response.facts
    ]


def normalize_fact(text: str):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

def deduplicate_extracted_facts(facts: dict):
    unique_facts = {}
    for fact in facts:
        fact_text = fact["fact"].strip()
        source = fact["source"]
        if not fact_text:
            continue
        normalized_text = normalize_fact(fact_text)
        if normalized_text not in unique_facts:
            unique_facts[normalized_text] = {
                "sources":set(),
                "fact":fact_text
            }
        unique_facts[normalized_text]["sources"].add(source)
    
    deduplicated_facts = []
    for fact in unique_facts.values():
        deduplicated_facts.append({
            "source": ", ".join(sorted(fact["sources"])),
            "fact": fact["fact"]
        })
    return deduplicated_facts

# REDUCE: Aggregate facts from all documents
def reduce_aggregate_facts_from_documents(prompt: str, facts: list):
    if not facts:
        return "No fact extracted from the directory"
    evidence = "\n".join(f"Source:\n{fact["source"]}\n Content: {fact["fact"]}" for fact in facts)
    
    system_prompt = """
    You are an evidence-grounded answer generation engine.

    Answer the user's question using ONLY the extracted evidence.

    Rules:
    1. Combine information across documents when necessary.
    2. Remove duplicate facts.
    3. Preserve exact names, values and relationships.
    4. Do not infer relationships that are not explicitly supported.
    5. If evidence conflicts, explain the conflict.
    6. If information is missing, explicitly say so.
    7. Mention the source document for each important finding.
    """

    human_prompt = f"""
    Question:
    {prompt}

    Extracted evidence:
    {evidence}

    Generate a comprehensive but concise answer.
    """

    message = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]

    response = reducer_llm.invoke(message)
    return [
        {
            "fact": item.fact,
            "sources": item.sources,
            "evidence": item.evidence
        }
        for item in response.facts
    ]

# =========================================================
# MAIN: Holistic directory-wide aggregation
# =========================================================
def holistic_kb_based_fact_retriever(user_prompt: str, source_type: str):
    documents = retrieve_all_parent_chunks(source_type)
    extracted_facts = []
    # MAP: Process documents in batches of size of MAP_BATCH_SIZE to optimize latency & LLM cost
    for index in range(0, len(documents), MAP_BATCH_SIZE):
        document_batch = documents[index:index+MAP_BATCH_SIZE]
        facts_from_batch = map_facts_from_doc_batches(user_prompt, document_batch)
        extracted_facts.extend(facts_from_batch) # returns flattend list of fact dicts
    # for index, document in enumerate(documents, start=1):
    #     fact = map_facts_from_documents(user_prompt, document)
    #     extracted_facts.extend(fact) # flat dicts are added
    deduplicated_facts = deduplicate_extracted_facts(extracted_facts)
    aggregated_facts = reduce_aggregate_facts_from_documents(user_prompt, deduplicated_facts)
    return aggregated_facts