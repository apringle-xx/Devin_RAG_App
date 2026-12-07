"""Streamlit UI: upload PDF/HTML documents or add URLs, then ask questions with citations."""

from __future__ import annotations

import streamlit as st

from rag_app.loaders import SUPPORTED_EXTENSIONS
from rag_app.pipeline import RAGApp

st.set_page_config(page_title="Devin RAG App", page_icon="📄", layout="wide")


@st.cache_resource
def get_app() -> RAGApp:
    return RAGApp.from_settings()


app = get_app()
st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Documents")
    st.caption(
        "Mode: **OpenAI**" if app.mode == "openai" else "Mode: **offline** (set OPENAI_API_KEY)"
    )
    uploads = st.file_uploader(
        "Upload PDF or HTML",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    if uploads and st.button("Index uploaded files", type="primary"):
        for upload in uploads:
            try:
                result = app.ingest_bytes(upload.getvalue(), upload.name)
                note = "already indexed" if result.skipped else f"{result.chunks} chunks"
                st.success(f"{upload.name}: {note}")
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")

    url = st.text_input("Or add a web page / PDF URL")
    if url and st.button("Index URL"):
        try:
            result = app.ingest_url(url.strip())
            st.success(f"{url}: {result.chunks} chunks")
        except Exception as exc:
            st.error(f"{url}: {exc}")

    docs = app.documents()
    st.subheader(f"Indexed ({len(docs)})")
    for doc_id, info in docs.items():
        col1, col2 = st.columns([4, 1])
        col1.write(f"{info['source']}  \n`{info['chunks']} chunks`")
        if col2.button("✕", key=f"rm-{doc_id}", help="Remove"):
            app.remove(doc_id)
            st.rerun()
    if docs and st.button("Clear all"):
        app.clear()
        st.session_state.history = []
        st.rerun()

st.title("Ask your documents")

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry.question)
    with st.chat_message("assistant"):
        st.write(entry.text)
        if entry.citations:
            with st.expander(f"Sources ({len(entry.citations)})"):
                for c in entry.citations:
                    st.markdown(f"**[{c.number}] {c.source}** — {c.location} (score {c.score:.2f})")
                    st.caption(c.text)
        st.caption(f"{entry.latency_ms:.0f} ms")

question = st.chat_input("Ask a question about the indexed documents")
if question:
    if not app.documents():
        st.warning("Upload and index at least one document first.")
    else:
        with st.spinner("Searching documents..."):
            try:
                st.session_state.history.append(app.ask(question))
            except Exception as exc:
                st.error(f"Failed to answer: {exc}")
        st.rerun()
