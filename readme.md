# MAIM Knowledge Assistant — By A35

**An Academic AI Research Assistant powered by Retrieval-Augmented Generation (RAG).**

MAIM Knowledge Assistant is a bilingual academic assistant designed to help students and researchers interact with scientific and educational PDF documents. It combines hybrid information retrieval, semantic search, reranking, and Large Language Models to generate context-aware answers supported by document sources.

## Key Features

- **PDF Document Ingestion:** Upload and process academic PDF documents.
- **Hybrid Retrieval:** Combine dense vector search and BM25 keyword search.
- **Reciprocal Rank Fusion (RRF):** Merge retrieval results from different search strategies.
- **Cross-Encoder Reranking:** Improve retrieved document relevance using BGE reranker.
- **Query Expansion:** Enhance queries to improve retrieval coverage.
- **Source-Based Answers:** Generate answers with document references and citation validation.
- **Bilingual Interaction:** Support French and English queries.
- **Evaluation Framework:** Measure retrieval performance using Precision, Recall, MRR, and NDCG.

## Architecture

```text
                  User Question
                        |
                        v
                 Query Processing
                        |
                 Query Expansion
                        |
              +---------+---------+
              |                   |
              v                   v
         Dense Search          BM25 Search
           (FAISS)              (Sparse)
              |                   |
              +---------+---------+
                        |
                        v
              Reciprocal Rank Fusion
                        |
                        v
                 BGE Reranker
                        |
                        v
                 Context Builder
                        |
                        v
                  LLM Generation
                        |
                        v
              Answer + Citations
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Embeddings | multilingual-e5-base |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Reranking | BAAI/bge-reranker-v2-m3 |
| LLM Integration | APInex API |
| Testing | Pytest |

## Project Structure

```text
MAIM-KNOWLEDGE-ASSISTANT/
│
├── app/
│   ├── api/             # FastAPI endpoints
│   ├── core/            # Configuration
│   ├── embeddings/      # Embedding generation
│   ├── evaluation/      # Evaluation components
│   ├── generation/     # LLM answer generation
│   ├── ingestion/      # PDF loading and chunking
│   ├── rag/             # RAG pipeline
│   └── retrieval/       # Search, fusion and reranking
│
├── frontend/            # Streamlit interface
├── evaluation/          # Evaluation datasets and reports
├── scripts/             # Development and evaluation scripts
├── tests/               # Automated tests
├── requirements.txt
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AbdelwakilKHARBOUCHE/MAIM-KNOWLEDGE-ASSISTANT.git

cd MAIM-KNOWLEDGE-ASSISTANT
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
APINEX_API_KEY=your_api_key
APINEX_BASE_URL=https://api.apinex.bond/v1
APINEX_MODEL=your_model_name
```

Replace the placeholders with your own API credentials and configured model. Never commit your `.env` file.

### 5. Run the backend

```bash
uvicorn app.api.main:app --reload
```

### 6. Run the frontend

Open another terminal:

```bash
streamlit run frontend/main.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/chat` | Submit a question |
| POST | `/api/v1/documents/upload` | Upload a PDF |
| GET | `/api/v1/documents/` | List documents |
| DELETE | `/api/v1/documents/{filename}` | Delete a document |

## Evaluation

The project includes an evaluation framework for assessing retrieval quality.

Metrics include:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

The current experimental evaluation achieved:

| Metric | Result |
|---|---:|
| Precision@3 | 0.344 |
| Recall@3 | 0.983 |
| MRR@3 | 0.933 |
| NDCG@3 | 0.935 |

*Results correspond to the evaluated retrieval configuration and test dataset. They measure retrieval performance, not end-to-end answer accuracy.*

## Running Tests

```bash
python -m pytest tests -q
```

## Project Goals

The project explores practical applications of:

- Retrieval-Augmented Generation (RAG)
- Hybrid Information Retrieval
- Semantic Search
- Query Expansion
- Neural Reranking
- LLM-based Question Answering
- Retrieval Evaluation

## System Architecture

The MAIM Knowledge Assistant follows a Retrieval-Augmented Generation (RAG) architecture combining dense retrieval, sparse retrieval, rank fusion, neural reranking, and LLM-based answer generation.

```mermaid
flowchart TD
    A["User Question"] --> B["Query Processing"]
    B --> C["Query Expansion"]

    C --> D["Dense Retrieval"]
    C --> E["Sparse Retrieval"]

    D --> F["FAISS Vector Search"]
    E --> G["BM25 Keyword Search"]

    F --> H["Reciprocal Rank Fusion (RRF)"]
    G --> H

    H --> I["BGE Cross-Encoder Reranker"]
    I --> J["Context Builder"]
    J --> K["LLM Answer Generation"]
    K --> L["Citation Validation"]
    L --> M["Answer + Sources"]

    N["Academic PDF Documents"] --> O["PDF Ingestion"]
    O --> P["Text Extraction & Chunking"]
    P --> Q["Multilingual Embeddings"]
    Q --> F
    P --> G
```


## Application Screenshots

### 1. Main Interface — Light Mode
![MAIM Copilot Main Light Page](docs/screenshots/MAIM%20Copilot%20%E2%80%94%20By%20A35%20-%20Main%20Light%20Page.png)

### 2. Dark Mode
![MAIM Copilot Dark Mode](docs/screenshots/MAIM%20Copilot%20%E2%80%94%20By%20A35%20-%20Dark%20mode.png)

### 3. PDF Upload
![MAIM Copilot Upload File](docs/screenshots/MAIM%20Copilot%20%E2%80%94%20By%20A35%20-%20Upload%20file.png)

### 4. BM25 vs FAISS Comparison
![BM25 and FAISS Comparison](docs/screenshots/MAIM%20Copilot%20%E2%80%94%20By%20A35%20-%20Comparaison%20entre%20BM25%20et%20FAISS.png)


## Author

**A35 — By Abdelwakil Kharbouche**

Master's Student in Applied Mathematics for Machine Intelligence (MAIM).

- GitHub: [AbdelwakilKHARBOUCHE](https://github.com/AbdelwakilKHARBOUCHE)
- LinkedIn: [Abdelwakil Kharbouche](https://www.linkedin.com/in/abdelwakil-kharbouche-14b21b234/)
- Portfolio: [A35 Portfolio](https://abdelwakil-kharbouche.vercel.app/)
## Reviewers & Acknowledgements

Special thanks to the following reviewers for their feedback, review, and support during the development of MAIM Knowledge Assistant:

- Noeman HAJJI
- Taha EL-ANSARY
- Yassin EZAOUIBI
- Youssef BELAI

**Project Author:** A35 — Abdelwakil Kharbouche
---

*Built as an academic AI engineering project — By A35.*
