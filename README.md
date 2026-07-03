# 📄 RAG-Based Document Q&A System

Upload documents, ask questions in plain English, and get answers grounded in your documents — with citations to the exact source passage and measured response latency.

**Stack:** Python · LangChain · FAISS · OpenAI API · Streamlit

## How it works

**Ingestion (once per document):** files are loaded (PyPDF), split into ~800-character overlapping chunks, embedded with OpenAI `text-embedding-3-small`, and stored in a local FAISS vector index.

**Query (every question):** the question is embedded, FAISS retrieves the 4 most semantically similar chunks, and `gpt-4o-mini` answers using *only* that retrieved context. The app returns the answer, source citations (file + page), and end-to-end latency.

## Run it locally (Windows)

**Step 1 — Install Python 3.11 or 3.12** from [python.org/downloads](https://www.python.org/downloads/). During install, check ✅ **"Add Python to PATH"**.

**Step 2 — Get an OpenAI API key** at [platform.openai.com/api-keys](https://platform.openai.com/api-keys) (requires adding a small amount of credit, ~$5 is plenty).

**Step 3 — Open a terminal in the project folder** (in File Explorer, open the folder, type `cmd` in the address bar, press Enter).

**Step 4 — Create and activate a virtual environment:**
```
python -m venv venv
venv\Scripts\activate
```
You should see `(venv)` at the start of the prompt.

**Step 5 — Install dependencies:**
```
pip install -r requirements.txt
```

**Step 6 — Add your API key:** copy `.env.example` to a new file named exactly `.env`, open it in Notepad, and paste your real key:
```
OPENAI_API_KEY=sk-...your key...
```

**Step 7 — Launch the app:**
```
streamlit run app.py
```
Your browser opens at `http://localhost:8501`.

**Step 8 — Use it:** upload a PDF in the sidebar → click **Build index** → ask a question in the chat box. Each answer shows its latency and expandable source citations.

### Mac/Linux differences
Step 4 activation is `source venv/bin/activate`; everything else is identical.

### CLI mode (no browser)
```
python rag_engine.py yourfile.pdf
```
Indexes the file and starts an interactive Q&A loop in the terminal.

## Project structure
```
rag-doc-qa/
├── app.py            # Streamlit UI (upload, chat, citations)
├── rag_engine.py     # Core pipeline: load → chunk → embed → store → retrieve → generate
├── requirements.txt  # Pinned dependencies
├── .env.example      # Template for your API key
└── faiss_index/      # Created automatically after first Build index
```

## Troubleshooting

- **`streamlit` is not recognized** → the venv isn't active; run `venv\Scripts\activate` first.
- **AuthenticationError / 401** → the `.env` file is missing, misnamed (must be exactly `.env`, not `.env.txt`), or the key is wrong.
- **RateLimitError / 429** → your OpenAI account has no credit; add billing at platform.openai.com.
- **No text extracted from PDF** → the PDF is a scanned image; this app reads text-based PDFs only.
