"""
server.py — FastAPI backend for the RAG Document Q&A System.

Exposes a small REST API and serves the web front end:
  GET  /            -> the web UI (frontend.html)
  POST /api/upload  -> accept files, build the FAISS index
  POST /api/ask     -> answer a question, return answer + sources + latency
  GET  /api/status  -> whether an index is currently loaded

Run with:  python -m uvicorn server:app --reload
Then open: http://localhost:8000
"""

import os
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from rag_engine import INDEX_DIR, answer_question, build_index, load_index

app = FastAPI(title="RAG Document Q&A")

HERE = os.path.dirname(os.path.abspath(__file__))


class Question(BaseModel):
    query: str


@app.get("/")
def home():
    """Serve the single-page front end."""
    return FileResponse(os.path.join(HERE, "frontend.html"))


@app.get("/api/status")
def status():
    """Report whether an index has been built yet."""
    return {"index_ready": os.path.isdir(INDEX_DIR)}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    """Save uploaded files, build the FAISS index, return how many chunks."""
    tmp_paths = []
    for f in files:
        tmp_dir = tempfile.mkdtemp()
        path = os.path.join(tmp_dir, f.filename)  # keep original name for citations
        with open(path, "wb") as out:
            out.write(await f.read())
        tmp_paths.append(path)

    try:
        n_chunks = build_index(tmp_paths)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    return {"chunks": n_chunks, "files": len(files)}


@app.post("/api/ask")
def ask(payload: Question):
    """Answer a question against the built index."""
    if not os.path.isdir(INDEX_DIR):
        return JSONResponse(
            status_code=400,
            content={"error": "No documents indexed yet. Upload files first."},
        )
    try:
        result = answer_question(payload.query, load_index())
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    return {
        "answer": result.answer,
        "latency": round(result.latency_seconds, 2),
        "sources": result.sources,
    }
