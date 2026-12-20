import json
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# ===========================================================================
# Configuration
# ===========================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "knowledge-base"
database_dir = "databases"
parent_non_vector_db_name = "PROD_parent_records.sqlite3"
parent_non_vector_db_path = BASE_DIR / database_dir / parent_non_vector_db_name
gemini_model_name = "gemini-3.5-flash-lite"
load_dotenv()

# ===========================================================================
# Load Knowledge Base
# ===========================================================================
loader = DirectoryLoader(
    path=file_path,
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'})

knowledge_base = loader.load()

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
def create_fact_store(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS document_registry (
            document_id TEXT PRIMARY KEY,
            source TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL,
            source_type TEXT NOT NULL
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

def register_document_to_db(connection, document):
    source = str(Path(document.metadata["source"]).resolve())
    file_name = Path(source).stem
    source_type = Path(source).parent.name

    connection.execute(
        """
        INSERT INTO document_registry (
            document_id,
            source,
            file_name,
            source_type
        )
        VALUES (?, ?, ?, ?)
        ON CONFLICT(source) DO UPDATE SET
            file_name = excluded.file_name,
            source_type = excluded.source_type
        """,
        (
            source,
            source,
            file_name,
            source_type
        )
    )
    return source

def ingest_extracted_facts_to_db(connection, document_id, facts):
    for fact in facts:
        connection.execute(
                    """
                    INSERT INTO document_facts (
                        document_id,
                        subject,
                        predicate,
                        object_value,
                        object_type,
                        qualifiers,
                        evidence,
                        confidence
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        fact.subject,
                        fact.predicate,
                        fact.object_value,
                        fact.object_type,
                        json.dumps(fact.qualifiers),
                        fact.evidence,
                        None
                    )
        )
    return None

def precomputed_fact_store_creation_via_llm():
    parent_non_vector_db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    connection = sqlite3.connect(parent_non_vector_db_name)
    create_fact_store(connection)
    for counter, document in enumerate(knowledge_base, start=1):
        progress = 100*counter/len(knowledge_base)
        print(f"{progress:.2f} --> Extracting document facts for {document.metadata["source"]}")
        document_id = register_document_to_db(connection,document)
        facts = extract_document_facts( document)
        ingest_extracted_facts_to_db(connection,document_id,facts)
    connection.close()
    print("✅ Success!! Precomputed Document level facts stored in SQLite")
    return None

def precomputed_fact_store_creation_via_flatfiles():
    assets_dir = BASE_DIR / "assets"
    document_registry_flatfile = assets_dir / "document_registry.jsonl"
    document_facts_flatfile = assets_dir / "document_facts.jsonl"
    
    registry_records = []
    with open(document_registry_flatfile, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            registry_records.append(record)

    fact_records = []
    with open(document_facts_flatfile, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            fact_records.append(record)
    
    parent_non_vector_db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(parent_non_vector_db_path)
    connection.execute("PRAGMA foreign_keys = ON")

    create_fact_store(connection)

        # # ---------------------------------------------------
        # # Step 6: Replace existing data with flat-file data
        # # ---------------------------------------------------
        # # Delete facts first because they reference the registry.
        # connection.execute("DELETE FROM document_facts")
        # connection.execute("DELETE FROM document_registry")

        # # ---------------------------------------------------
        # # Step 7: Insert registry records
        # # ---------------------------------------------------
    connection.executemany(
        """
        INSERT INTO document_registry (
            document_id,
            source,
            file_name,
            source_type
        )
        VALUES (?, ?, ?, ?)
        """,
        [
            (
                record["document_id"],
                record["source"],
                record["file_name"],
                record["source_type"]
            )
            for record in registry_records
        ]
    )

    connection.executemany(
        """
        INSERT INTO document_facts (
            document_id,
            subject,
            predicate,
            object_value,
            object_type,
            qualifiers,
            evidence,
            confidence
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                record["document_id"],
                record["subject"],
                record["predicate"],
                record["object_value"],
                record.get("object_type"),
                json.dumps(record.get("qualifiers", {})),
                record["evidence"],
                record.get("confidence")
            )
            for record in fact_records
        ]
    )

        # ---------------------------------------------------
        # Step 9: Commit everything
        # ---------------------------------------------------
    connection.commit()
    connection.close()
    print("✅ Success!! Precomputed Document level facts stored in SQLite")
    return None