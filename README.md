# 🚀 Advanced RAG Chat Application

This project implements a Retrieval-Augmented Generation (RAG) system for a fictional insurance company, InsureLLM (inspired from Ed Donner's "AI Engineer Core Track: LLM Engineering, RAG, QLoRA, Agents" course on Udemy). The system uses following tech stack (LangChain, ChromaDB, and Google Gemini API) to drive end-to-end RAG implementation.

## ✅ Architecture

<img src="assets/advanced_rag_architecture_compressed.jpg">

The production RAG implementation uses a query-aware, multi-strategy retrieval architecture. An LLM-based query router classifies incoming questions and dispatches them to one of three retrieval strategies.

1. **Hierarchical Hybrid Retrieval:** Combines semantic search and BM25 lexical search, applies Reciprocal Rank Fusion (RRF) and cross-encoder reranking, then retrieves relevant parent-document context.

2. **Multi-Hop Retrieval:** Decomposes complex questions into subqueries, performs contextual query rewriting, and sequentially retrieves evidence to answer questions requiring multiple facts or documents.

3. **Directory-Wide Fact Aggregation:** Uses a precomputed SQLite fact store and registry to retrieve and aggregate structured facts across the knowledge base, supporting holistic questions and large-scale information aggregation.

All three strategies feed into a shared answer-generation pipeline, where the LLM synthesizes retrieved evidence, validates citations, and applies grounding and abstention checks before returning the final response.

## ✅ Key Features

- **Query-Aware Retrieval Routing** — Classifies queries and selects suitable retrieval strategy using an LLM.
- **Advanced RAG Strategies** — Supports hierarchical hybrid, multi-hop, and directory-wide fact retrieval.
- **Hierarchical Retrieval** — Improves retrieval precision while preserving broader document context.
- **Hybrid Retrieval** — Combines dense semantic search with sparse BM25 lexical search.
- **Reciprocal Rank Fusion (RRF)** — Combines semantic and lexical rankings into a unified candidate list.
- **Cross-Encoder Reranking** — Refines retrieved candidates using query-document relevance scoring.
- **Multi-Hop Query Decomposition** — Breaks complex questions into sequential, retrieval-focused subqueries.
- **Contextual Query Rewriting** — Uses previously retrieved evidence to refine subsequent retrieval queries.
- **Directory-Wide Fact Aggregation** — Consolidates facts across documents to answer holistic questions.
- **Precomputed Knowledge Fact Store** — Ingests structured document facts in SQLite for efficient retrieval.
- **Grounded Answer Generation** — Generates answers strictly from retrieved evidence.
- **Citation Validation** — Validates source references against retrieved documents before presenting citations.
- **Evidence-Based Abstention** — Abstains when retrieved evidence is insufficient to answer reliably.
- **Structured RAG Response** — Returns structured answers, citations, retrieval metadata, and execution details.

## ✅ Key Techniques

| Skill Area | Techniques & Concepts |
| :--- | :--- |
| **AI/ML Engineering** | Advanced RAG Architecture, Semantic Search, Hybrid Retrieval, BM25, Parent–Child Retrieval, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, Multi-Hop Retrieval, Fact Aggregation |
| **Information Retrieval** | Dense Vector Search, Sparse Lexical Search, Query Decomposition, Contextual Query Rewriting, Candidate Ranking, Document-Level Fact Retrieval |
| **LLM / Generative AI** | Google Gemini API Integration, Structured LLM Output, Prompt Engineering, Query Classification, Grounded Generation, Citation Validation, Evidence-Based Abstention |
| **Knowledge Engineering** | Document Processing, Semantic Chunking, Metadata Management, Precomputed Fact Extraction, SQLite Fact Storage, Knowledge Base Indexing |
| **Python Development** | Python, LangChain, Pydantic, ChromaDB, SQLite, BM25Okapi, Modular Pipeline Design, Environment Configuration |
| **Evaluation & Observability** | Retrieval Evaluation, MRR@K, NDCG@K, Keyword Coverage, LLM-as-a-Judge, Retrieval Diagnostics, Execution-Time Tracking |
| **Full-Stack Development** | Gradio UI Development, Interactive RAG Application, Retrieved-Context Visualization, Source Attribution, Response Metadata Display |
| **Software Engineering** | Modular Architecture, Separation of Concerns, Structured Response Schemas, Citation Verification, Error Handling, Reproducible Evaluation |

## ✅ Usage

The main entry point is `main.py`, which includes gradio based UI which helps to drive conversationa and also check the retrieved_context docs for reference. You can run it directly:

```bash
python main.py
```

To drive 1:1 LLM call, use `answer_generation.py`. You can run it directly:

```bash
python answer_generation.py
```

To re-factor embedding ingestion pipeline into chroma vector db, use use `vector_ingestion.py`. You can run it directly:

```bash
python vector_ingestion.py
```

## ✅ Evaluation Metrics

Evaluation script is `evalaution/test1_eval.py`. You can run it directly:

```bash
python -m evaluation.test1_eval
```

### Answer Module (LLM-as-a-Judge):

Based on 150 test questions, the base Answer model registered the following metrics, as evaluated via LLM-as-a-Judge framework.

| Metric | Score |
|---|---:|
| Overall Accuracy | 4.57 / 5.00 |
| Overall Completeness | 4.38 / 5.00 |
| Overall Relevance | 4.25 / 5.00 |


### Retrieval Module:

Based on 150 test questions, the base retrieval model registered the following metrics.

| Retrieval configuration | MRR@3 | NDCG@3 | Keyword Coverage |
| :--- | :---: | :---: | :---: |
| Baseline System | 0.8669 | 0.8739 | 91.41% |
| Production System | 0.9651 | 0.9608 | 96.34% |

## ✅ Project Structure

```
textual_rag/
├── .env                    # Environment variables (not in git)
├── .venv/                  # Python virtual environment
├── baseline_implementation/
│   ├── answer_generation.py
│   ├── main.py
│   └── vector_ingestion.py
├── prod_implementation/
│   ├── main.py
│   ├── chat_response.py
│   ├── query_router.py
│   ├── retrieval_dispatcher.py
│   ├── answer_generation.py
│   ├── multi_hop_retrieval.py
│   ├── holistic_table_based_retrieval.py
│   ├── holistic_file_based_retrieval.py
│   ├── vector_ingestion.py
│   ├── lexical_index_ingestion.py
│   └── precomputed_kb_fact_ingestion.py
├── evaluation/             # Conduct evaluation
│   ├── test1.jsonl
│   ├── test1_obj.py
│   └── test1_eval.py
├── knowledge-base/         # Document source files
│   ├── company
│   ├── contracts
│   ├── employees
│   └── products
└── README.md               # Project documentation
```

## ✅ Getting Started

### Prerequisites

- Python 3.9+
- ChromaDB
- Google Gemini API Key

### Installation & Execution
1. Clone the repository and install requirements.
2. Create a `.env` file in the root directory and add your API keys.
3. **Build the Vector DB:**
   Run `python vector_ingestion.py` to trigger the LLM-driven semantic chunking and store embedding into the local ChromaDB.
4. **Run Evaluations:**
   Run `python evaluation/test1_eval.py` to launch the cli based evaluation and run the comprehensive test suite.

### Troubleshooting

- **API Key Issues**: Ensure `GOOGLE_API_KEY` is set in your `.env` file and that you have access to the specified Gemini model.
- **ChromaDB Not Found**: Run `vector_ingestion.py` first to populate the vector database.
- **Module Not Found**: Ensure you've activated the virtual environment: `source .venv/bin/activate`.
