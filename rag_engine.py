"""
rag_engine.py — Core RAG pipeline: load -> chunk -> embed -> store -> retrieve -> generate.

Two phases:
  1. Ingestion:  build_index(files)      -> FAISS vector store on disk
  2. Query:      answer_question(query)  -> (answer, sources, latency)
"""

import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # reads OPENAI_API_KEY from a .env file if present

INDEX_DIR = "faiss_index"
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 150       # overlap so sentences aren't cut off mid-thought
TOP_K = 4                 # how many chunks to retrieve per question

SYSTEM_PROMPT = (
    "You are a document Q&A assistant. Answer the user's question using ONLY "
    "the provided context. If the answer is not in the context, say "
    "\"I couldn't find that in the uploaded documents.\" Be concise and factual."
)


@dataclass
class QAResult:
    answer: str
    sources: list = field(default_factory=list)   # [{source, page, snippet}]
    latency_seconds: float = 0.0


def _load_documents(file_paths: list[str]):
    """Load PDFs and text files into LangChain Document objects."""
    docs = []
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            docs.extend(PyPDFLoader(path).load())
        elif ext in (".txt", ".md"):
            docs.extend(TextLoader(path, autodetect_encoding=True).load())
        else:
            raise ValueError(f"Unsupported file type: {ext} ({path})")
    return docs


def _chunk_documents(docs):
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_index(file_paths: list[str], embeddings=None) -> int:
    """
    Phase 1 — Ingestion.
    Loads files, chunks them, embeds each chunk, and saves a FAISS index to disk.
    Returns the number of chunks indexed.
    """
    docs = _load_documents(file_paths)
    chunks = _chunk_documents(docs)
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded files.")

    embeddings = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(INDEX_DIR)
    return len(chunks)


def load_index(embeddings=None) -> FAISS:
    """Load an existing FAISS index from disk."""
    embeddings = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(
        INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )


def answer_question(query: str, vector_store: FAISS | None = None, llm=None) -> QAResult:
    """
    Phase 2 — Query.
    Embeds the question, retrieves the most similar chunks from FAISS,
    and asks the LLM to answer using only that context. Returns the answer,
    the source citations, and end-to-end latency.
    """
    start = time.perf_counter()

    vector_store = vector_store or load_index()
    retrieved = vector_store.similarity_search(query, k=TOP_K)

    context_blocks, sources = [], []
    for i, doc in enumerate(retrieved, 1):
        src = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        label = f"{src}" + (f", page {page + 1}" if page is not None else "")
        context_blocks.append(f"[Source {i}: {label}]\n{doc.page_content}")
        sources.append(
            {"source": src, "page": page, "snippet": doc.page_content[:300]}
        )

    context = "\n\n---\n\n".join(context_blocks)
    llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = llm.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("user", f"Context:\n{context}\n\nQuestion: {query}"),
        ]
    )

    latency = time.perf_counter() - start
    return QAResult(answer=response.content, sources=sources, latency_seconds=latency)


if __name__ == "__main__":
    # Minimal CLI: python rag_engine.py mydoc.pdf  ->  interactive Q&A loop
    import sys

    if len(sys.argv) > 1:
        n = build_index(sys.argv[1:])
        print(f"Indexed {n} chunks from {len(sys.argv) - 1} file(s).")

    store = load_index()
    print("Ask questions about your documents (Ctrl+C to quit):")
    while True:
        q = input("\nQ: ").strip()
        if not q:
            continue
        result = answer_question(q, store)
        print(f"\nA ({result.latency_seconds:.2f}s): {result.answer}")
        for s in result.sources:
            page = f" p.{s['page'] + 1}" if s["page"] is not None else ""
            print(f"   ↳ {s['source']}{page}")
