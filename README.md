# 📄 RAG-Based Document Q&A System

A full-stack Retrieval-Augmented Generation (RAG) application. Upload documents, ask questions in plain English, and get answers grounded in your source material — each with citations to the exact document and page, plus measured response latency.

**Tech stack:** Python · LangChain · FAISS · OpenAI API · FastAPI · HTML/CSS/JS

---

## Demo

![Application screenshot](docs/screenshot.png)

*The web interface: upload documents, ask a question, and receive a cited answer with response latency and expandable source passages.*

---

## Why this matters

Large language models hallucinate when asked about information they weren't trained on. RAG solves this by retrieving relevant passages from *your* documents first, then instructing the model to answer using only that retrieved context. Every answer is traceable back to its source — no unverifiable claims.

---

## How it works

**Ingestion pipeline (runs once per document set):** `Load → Chunk → Embed → Store`

1. **Load** — PDFs and text files are parsed into raw text (PyPDF).
2. **Chunk** — text is split into ~800-character overlapping segments so passages stay coherent and searchable.
3. **Embed** — each chunk is converted to a vector with OpenAI `text-embedding-3-small`.
4. **Store** — vectors are indexed in a local FAISS store, each linked to its source file and page.

**Query pipeline (runs per question):** `Embed question → Retrieve top-k → Augment → Generate → Cite`

1. The question is embedded into the same vector space.
2. FAISS returns the 4 most semantically similar chunks (semantic search, not keyword matching).
3. Those chunks are injected into the prompt as context.
4. `gpt-4o-mini` answers using only that context, or states when the answer isn't present.
5. The response includes source citations and end-to-end latency.

---

## Architecture

```
Browser (frontend.html)
      │  fetch() → REST calls
      ▼
FastAPI backend (server.py)
      │  function calls
      ▼
RAG engine (rag_engine.py) ──► FAISS index + OpenAI API
```

The browser never contacts OpenAI directly — it calls the REST API, which runs the retrieval pipeline server-side.

---

## Three ways to run it

| Interface | Command | Best for |
|-----------|---------|----------|
| Web app (REST API) | `python -m uvicorn server:app --reload` | The full experience |
| Streamlit app | `streamlit run app.py` | Quick Python-native UI |
| Terminal CLI | `python rag_engine.py file.pdf` | Fast testing |

---

## Setup

> Requires **Python 3.12** (newer versions may lack prebuilt wheels for FAISS).

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/Scripts/activate      # Windows Git Bash
# venv\Scripts\activate           # Windows CMD
# source venv/bin/activate        # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI key — create a file named .env containing:
#    OPENAI_API_KEY=sk-your-key-here

# 4. Run the web app
python -m uvicorn server:app --reload
```

Then open **http://localhost:8000**, upload a document, and ask a question.

Get an API key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys) (a few dollars of credit is enough — this project costs cents to run).

---

## Project structure

```
rag-doc-qa/
├── frontend.html     # Web UI — upload, chat, citations
├── server.py         # FastAPI backend — REST API (/api/upload, /api/ask)
├── app.py            # Alternative Streamlit UI
├── rag_engine.py     # Core pipeline — load, chunk, embed, store, retrieve, generate
├── requirements.txt  # Pinned dependencies
├── .env.example      # Template for the API key
├── docs/
│   └── screenshot.png
└── README.md
```

---

## What I learned building this

- How chunk size and overlap trade off against retrieval quality
- Why embeddings enable *semantic* search where keyword matching fails
- How to ground an LLM in retrieved context to prevent hallucination
- Structuring a project as a REST API so any front end can consume it
- Pinning a Python environment (3.12) when newer versions lacked prebuilt wheels

---

## Possible extensions

- Swap OpenAI embeddings for a local model (sentence-transformers) to run fully offline
- Add conversational memory for multi-turn follow-up questions
- Support larger corpora with a hosted vector DB (Chroma, Pinecone)
- Add a re-ranking step to improve retrieval precision
