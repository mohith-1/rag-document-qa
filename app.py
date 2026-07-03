"""
app.py — Streamlit UI for the RAG Document Q&A System.

Run with:  streamlit run app.py
"""

import os
import tempfile

import streamlit as st

from rag_engine import INDEX_DIR, answer_question, build_index, load_index

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")

st.title("📄 RAG-Based Document Q&A System")
st.caption("Upload documents → ask questions → get source-cited answers.")

# ---------- Sidebar: upload & index ----------
with st.sidebar:
    st.header("1. Upload documents")
    uploads = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Build index", type="primary", disabled=not uploads):
        with st.spinner("Chunking and embedding documents..."):
            tmp_paths = []
            for f in uploads:
                # Preserve the original filename so citations look right
                tmp_dir = tempfile.mkdtemp()
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                tmp_paths.append(path)
            n_chunks = build_index(tmp_paths)
            st.session_state["index_ready"] = True
        st.success(f"Indexed {n_chunks} chunks from {len(uploads)} file(s).")

    if os.path.isdir(INDEX_DIR):
        st.session_state["index_ready"] = True
        st.info("An index is loaded and ready.")

# ---------- Main: chat ----------
st.header("2. Ask questions")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for s in msg.get("sources", []):
            page = f", page {s['page'] + 1}" if s["page"] is not None else ""
            with st.expander(f"📎 {s['source']}{page}"):
                st.write(s["snippet"] + "…")

question = st.chat_input("Ask something about your documents...")

if question:
    if not st.session_state.get("index_ready"):
        st.warning("Upload documents and click **Build index** first.")
    else:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating..."):
                result = answer_question(question, load_index())
            st.markdown(result.answer)
            st.caption(f"⏱ Answered in {result.latency_seconds:.2f}s")
            for s in result.sources:
                page = f", page {s['page'] + 1}" if s["page"] is not None else ""
                with st.expander(f"📎 {s['source']}{page}"):
                    st.write(s["snippet"] + "…")

        st.session_state["messages"].append(
            {"role": "assistant", "content": result.answer, "sources": result.sources}
        )
