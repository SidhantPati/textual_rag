import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# ===========================================================================
# Configuration
# ===========================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
database_dir = "databases"
parent_non_vector_db_name = "PROD_parent_records.sqlite3"
parent_non_vector_db_path = BASE_DIR / database_dir / parent_non_vector_db_name
gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()

# ===========================================================================
# LLM Output Scehma
# ===========================================================================
class ExtractedFact(BaseModel):
    subject: str = Field(description="Main entity described by the fact")
    predicate: str = Field(description="Attribute or relationship, using snake_case")
    object_value: str = Field(description="Value of the attribute or related entity")
    object_type: str = Field(description="entity, string, number, date, boolean or unknown")
    qualifiers: dict = Field(default_factory=dict,description="Additional context such as currency, tier or time period")
    evidence: str = Field(description="Exact supporting statement or short excerpt from the source document")

class DocumentExtraction(BaseModel):
    facts: list[ExtractedFact] = Field(description="All relevant factual attributes and relationships in the document")

llm = ChatGoogleGenerativeAI(model=gemini_model_name)
fact_extractor_llm = llm.with_structured_output(DocumentExtraction)

# ===========================================================================
# Define SQLite Tables
# ===========================================================================

connection = sqlite3.connect(parent_non_vector_db_name)

def create_fact_store(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS document_registry (
            document_id TEXT PRIMARY KEY,
            source TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            extracted_at TEXT NOT NULL,
            extraction_version TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS document_facts (
            fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object_value TEXT NOT NULL,
            object_type TEXT,
            qualifiers TEXT,
            evidence TEXT NOT NULL,
            confidence REAL,

            FOREIGN KEY (document_id)
                REFERENCES document_registry(document_id)
                ON DELETE CASCADE
        )
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_facts_subject
        ON document_facts(subject)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_facts_predicate
        ON document_facts(predicate)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_facts_document
        ON document_facts(document_id)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_registry_source_type
        ON document_registry(source_type)
    """)

    connection.commit()
    return None

# ===========================================================================
# Extract Document Facts
# ===========================================================================
def extract_document_facts(document):

    system_prompt = """
    You are a structured knowledge extraction engine.

    Extract factual attributes, entities and relationships
    from the supplied document.

    Rules:

    1. Extract facts independently of any user question.
    2. Do not invent or infer unsupported information.
    3. Preserve exact names, prices, dates and relationships.
    4. Use snake_case for predicates.
    5. Represent relationships explicitly.
    6. Include supporting evidence from the document.
    7. Preserve units, currency, tiers and time periods
       in qualifiers.
    8. Do not create duplicate facts.
    9. If a fact is not present, do not create it.
    """

    human_prompt = f"""
    SOURCE DOCUMENT:
    {document.metadata.get("source", "unknown")}

    SOURCE TYPE:
    {document.metadata.get("source_type", "unknown")}

    DOCUMENT CONTENT:
    {document.page_content}

    Extract all useful factual attributes and relationships.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]

    response = fact_extractor_llm.invoke(messages)

    return response.facts