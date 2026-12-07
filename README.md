# Devin RAG App

A Python retrieval-augmented generation (RAG) app that indexes **PDF** and **HTML** documents
(local files or URLs) and answers questions about them with numbered citations to the source
page or section.

## How it works

1. **Load**: PDFs are split per page (`pypdf`); HTML is cleaned of scripts/nav/styles and split
   by headings (`beautifulsoup4`).
2. **Chunk**: overlapping word windows that never cross a page/section boundary.
3. **Embed & store**: vectors are kept in a local NumPy index (`.rag-data/`) with JSON metadata.
   Re-uploading the same document is detected and skipped.
4. **Retrieve**: cosine similarity, top-k passages.
5. **Answer**: an LLM answers only from the retrieved passages and cites them as `[n]`; if the
   answer isn't present it says so. Document text is treated as untrusted data.

Two modes, chosen automatically:

| Mode | When | Embeddings | Answers |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` is set | `text-embedding-3-small` | `gpt-4o-mini` |
| Offline | no key | hashed unigram/bigram vectors | extractive sentences from passages |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # optionally add OPENAI_API_KEY
```

## Web UI

```bash
streamlit run app.py
```

Upload PDFs/HTML files (or paste a URL) in the sidebar, click **Index**, then ask questions in the
chat. Each answer shows its sources and latency.

The web UI is a single-user local tool: everyone who can open it shares one document library
(`RAG_DATA_DIR`). Don't expose it to untrusted users; run separate instances with different
`RAG_DATA_DIR` values if people need private libraries.

## CLI

```bash
rag ingest docs/manual.pdf page.html https://example.com/article
rag ask "What is the warranty period?"
rag ask                 # interactive mode
rag list
rag remove <doc_id>
rag clear
```

## Configuration

| Variable | Default |
| --- | --- |
| `OPENAI_API_KEY` | unset (offline mode) |
| `RAG_CHAT_MODEL` | `gpt-4o-mini` |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` |
| `RAG_DATA_DIR` | `.rag-data` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `200` / `40` words |
| `RAG_TOP_K` | `5` |

## Development

```bash
ruff check . && ruff format --check .
pytest -q            # offline, no network or API key needed
```

## Layout

- `rag_app/loaders.py`: PDF/HTML/URL parsing
- `rag_app/chunking.py`: section-aware chunking
- `rag_app/embeddings.py`: OpenAI and offline embedders
- `rag_app/store.py`: persistent vector store
- `rag_app/llm.py`: grounded prompt, OpenAI and extractive generators
- `rag_app/pipeline.py`: `RAGApp` orchestration (ingest, retrieve, ask)
- `rag_app/cli.py`, `app.py`: CLI and Streamlit UI
