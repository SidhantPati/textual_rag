import json
import re
import sqlite3
from pathlib import Path
from langchain_core.documents import Document

# ===========================================================================
# Configuration
# ===========================================================================

BASE_DIR = Path(__file__).resolve().parent.parent
database_dir = "databases"
parent_non_vector_db_name = "PROD_parent_records.sqlite3"
parent_non_vector_db_path = BASE_DIR / database_dir / parent_non_vector_db_name

# ===========================================================================
# Helper Functions
# ===========================================================================

STOP_WORDS = {
    "how", "many", "much", "what", "which", "who",
    "is", "are", "the", "a", "an", "of", "for",
    "in", "on", "at", "to", "from", "with",
    "all", "across", "according", "their", "does",
    "do", "have", "has", "and", "or", "by",
    "total", "different"
}

# Convert text into lowercase searchable tokens.
def tokenize_text(text: str) -> set[str]:
    tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return {
        token
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    }

def calculate_fact_relevance(
    question_tokens: set[str],
    fact: dict
) -> int:
    """
    Calculate a simple lexical relevance score.

    Subject and predicate receive higher weights because
    they describe what the fact is about.
    """

    subject_tokens = tokenize_text(fact["subject"])
    predicate_tokens = tokenize_text(fact["predicate"].replace("_", " "))
    object_tokens = tokenize_text(fact["object_value"])
    evidence_tokens = tokenize_text(fact["evidence"])

    score = 0

    score += 3 * len(question_tokens & subject_tokens)
    score += 3 * len(question_tokens & predicate_tokens)
    score += 2 * len(question_tokens & object_tokens)
    score += 1 * len(question_tokens & evidence_tokens)

    return score

# ===========================================================================
# Lexical Fact Store Retriever
# ===========================================================================

def lexical_fact_store_retriever(
    user_question: str,
    source_type: str | None = None,
    predicates: list[str] | None = None,
    min_score: int = 1,
    limit: int | None = None
) -> list[Document]:

    """
    Retrieve relevant structured facts from SQLite.

    Parameters
    ----------
    user_question:
        Question asked by the user.

    source_type:
        Optional document category filter:
        employees, contracts, products or company.

    predicates:
        Optional list of predicates to retrieve.
        Example: ["current_salary"]

    min_score:
        Minimum lexical relevance score.

    limit:
        Maximum number of facts returned.
        Keep None for holistic aggregation questions.

    Returns
    -------
    list[Document]:
        Ranked LangChain Documents containing structured facts.
    """

    question_tokens = tokenize_text(user_question)
    connection = sqlite3.connect(parent_non_vector_db_path)
    connection.row_factory = sqlite3.Row

    try:

        # ---------------------------------------------------------------
        # 1. Retrieve facts and their document metadata
        # ---------------------------------------------------------------

        sql_query = """
            SELECT
                f.fact_id,
                f.document_id,
                f.subject,
                f.predicate,
                f.object_value,
                f.object_type,
                f.qualifiers,
                f.evidence,
                f.confidence,

                r.source,
                r.file_name,
                r.source_type

            FROM document_facts f

            JOIN document_registry r
                ON f.document_id = r.document_id

            WHERE 1 = 1
        """

        parameters = []

        # Optional document category filter
        if source_type:
            sql_query += """
                AND LOWER(r.source_type) = LOWER(?)
            """
            parameters.append(source_type)

        # Optional predicate filter
        if predicates:
            placeholders = ",".join("?" for _ in predicates)

            sql_query += f"""
                AND f.predicate IN ({placeholders})
            """

            parameters.extend(predicates)

        fact_rows = connection.execute(
            sql_query,
            parameters
        ).fetchall()

    finally:
        connection.close()

    # ---------------------------------------------------------------
    # 2. Calculate relevance scores of question vs fact
    # ---------------------------------------------------------------

    scored_facts = []
    for row in fact_rows:
        fact = dict(row)
        relevance_score = calculate_fact_relevance(question_tokens,fact)

        if relevance_score >= min_score:
            scored_facts.append((fact, relevance_score))

    # ---------------------------------------------------------------
    # 3. Rank facts
    # ---------------------------------------------------------------

    scored_facts.sort(key=lambda item: item[1],reverse=True)
    if limit is not None:
        scored_facts = scored_facts[:limit]

    # ---------------------------------------------------------------
    # 4. Convert facts into LangChain Documents
    # ---------------------------------------------------------------

    fact_documents = []

    for fact, relevance_score in scored_facts:

        qualifiers = fact["qualifiers"]

        if qualifiers:
            try:
                qualifiers = json.loads(qualifiers)
            except (json.JSONDecodeError, TypeError):
                qualifiers = {}

        page_content = f"""
    
        Subject: {fact['subject']}

        Predicate: {fact['predicate']}

        Object: {fact['object_value']}

        Object Type: {fact['object_type']}

        Qualifiers: {json.dumps(qualifiers)}

        Evidence: {fact['evidence']}
        """

        metadata = {
            "fact_id": fact["fact_id"],
            "document_id": fact["document_id"],
            "source": fact["source"],
            "file_name": fact["file_name"],
            "source_type": fact["source_type"],
            "subject": fact["subject"],
            "predicate": fact["predicate"],
            "relevance_score": relevance_score
        }

        fact_documents.append(
            Document(
                page_content=page_content.strip(),
                metadata=metadata
            )
        )

    return fact_documents

# response = lexical_fact_store_retriever("What is the total contract value of all Healthllm contracts combined?")
# with open(BASE_DIR / "assets" / "response.txt", "w", encoding="utf-8") as f:
#     for i in range(len(response)):
#         print(f"\n\n\n------- {i+1} / {len(response)} -------\n", file=f)
#         print(response[i], file=f)