from pathlib import Path

import numpy as np
import pytest

from rag_app.embeddings import HashingEmbedder
from rag_app.llm import NO_ANSWER, ExtractiveGenerator, format_context
from rag_app.pipeline import RAGApp
from rag_app.store import EmbedderMismatchError, VectorStore


def test_answers_from_pdf_with_page_citation(rag, pdf_bytes):
    rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    answer = rag.ask("When did the Golden Gate Bridge open?")
    assert "1937" in answer.text
    assert answer.citations[0].source == "landmarks.pdf"
    assert answer.citations[0].location == "page 2"


def test_answers_from_html_with_section_citation(rag, html_bytes, pdf_bytes):
    rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    rag.ingest_bytes(html_bytes, "solar.html")
    answer = rag.ask("How often should solar panels be cleaned?")
    assert "twice a year" in answer.text
    assert {c.source for c in answer.citations} == {"solar.html"}


def test_unanswerable_question_returns_no_answer(rag, pdf_bytes):
    rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    assert rag.ask("What is the boiling point of mercury?").text == NO_ANSWER


def test_empty_index_and_empty_question(rag):
    assert rag.ask("Anything?").text == NO_ANSWER
    with pytest.raises(ValueError):
        rag.ask("   ")


def test_duplicate_ingest_is_skipped_and_index_persists(rag, pdf_bytes, tmp_path):
    first = rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    second = rag.ingest_bytes(pdf_bytes, "copy.pdf")
    assert second.skipped and second.doc_id == first.doc_id
    reloaded = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path / "index")
    assert list(reloaded.documents()) == [first.doc_id]
    assert "1889" in reloaded.ask("When was the Eiffel Tower completed?").text


def test_remove_and_clear(rag, pdf_bytes, html_bytes):
    pdf = rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    rag.ingest_bytes(html_bytes, "solar.html")
    assert rag.remove(pdf.doc_id)
    assert not rag.remove(pdf.doc_id)
    assert all(c.source == "solar.html" for c in rag.store.chunks)
    rag.clear()
    assert rag.documents() == {}


def test_store_rejects_index_from_different_embedder(tmp_path):
    store = VectorStore(tmp_path, "hashing-1024")
    store.documents["d"] = {"source": "x", "chunks": 0}
    store.save()
    with pytest.raises(EmbedderMismatchError):
        VectorStore(tmp_path, "openai-text-embedding-3-small")


def test_hashing_embedder_is_normalized_and_deterministic():
    embedder = HashingEmbedder(dim=64)
    a, b = embedder.embed(["solar panels", "solar panels"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_context_marks_source_and_location(rag, pdf_bytes):
    rag.ingest_bytes(pdf_bytes, "landmarks.pdf")
    context = format_context(rag.retrieve("Eiffel Tower"))
    assert context.startswith("[1] (source: landmarks.pdf, page 1)")


class FakeGenerator:
    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen = None

    def generate(self, question, hits):
        self.seen = hits
        return self.reply


def test_only_cited_passages_are_returned(tmp_path, pdf_bytes):
    generator = FakeGenerator("It opened in 1937 [2].")
    app = RAGApp(HashingEmbedder(), generator, tmp_path, chunk_size=50, chunk_overlap=10)
    app.ingest_bytes(pdf_bytes, "landmarks.pdf")
    answer = app.ask("Golden Gate Bridge Eiffel Tower")
    assert len(generator.seen) == 2
    assert [c.number for c in answer.citations] == [2]


def test_reindexing_changed_url_replaces_old_version(rag, monkeypatch):
    from rag_app import pipeline
    from rag_app.types import Section

    page = {"text": "The office opens at 9am."}
    monkeypatch.setattr(pipeline, "load_url", lambda url: [Section(page["text"], url, "document")])
    first = rag.ingest_url("https://example.com/hours")
    page["text"] = "The office opens at 10am."
    second = rag.ingest_url("https://example.com/hours")
    assert first.doc_id != second.doc_id
    assert list(rag.documents()) == [second.doc_id]
    assert "10am" in rag.ask("When does the office open?").text


def test_extractive_answer_drops_document_reference_markers(tmp_path):
    from rag_app.types import Section

    app = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    app._ingest_sections(
        [Section("The bridge was painted orange in 1937 [2].", "a.html", "document")], "a.html", "d"
    )
    answer = app.ask("What color was the bridge painted?")
    assert answer.text == "The bridge was painted orange in 1937. [1]"
    assert [c.number for c in answer.citations] == [1]


def test_extractive_answer_keeps_bracketed_values(tmp_path):
    from rag_app.types import Section

    app = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    app._ingest_sections(
        [Section("The pool size is set by workers[4].[3]", "a.html", "document")], "a.html", "d"
    )
    answer = app.ask("What sets the pool size?")
    assert answer.text == "The pool size is set by workers[4]. [1]"


def test_long_lived_app_sees_changes_made_by_another_process(tmp_path, pdf_bytes, html_bytes):
    web = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    cli = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    pdf = cli.ingest_bytes(pdf_bytes, "landmarks.pdf")
    assert list(web.documents()) == [pdf.doc_id]
    html = web.ingest_bytes(html_bytes, "solar.html")
    cli.remove(pdf.doc_id)
    assert list(web.documents()) == [html.doc_id]
    assert list(cli.documents()) == [html.doc_id]


def test_concurrent_writers_keep_every_document(tmp_path):
    import threading

    from rag_app.types import Section

    apps = [RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path) for _ in range(4)]

    def ingest(index: int) -> None:
        for n in range(5):
            text = f"Document {index}-{n} mentions topic{index}x{n}."
            apps[index]._ingest_sections([Section(text, "f.html", "document")], "f", f"{index}-{n}")

    threads = [threading.Thread(target=ingest, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    fresh = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    assert len(fresh.documents()) == 20
    assert len(fresh.store.chunks) == len(fresh.store.vectors) == 20


def test_threads_sharing_one_app_take_turns_on_the_index_lock(tmp_path):
    import threading
    import time

    app = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    inside = []

    def hold() -> None:
        with app.store.lock():
            inside.append(1)
            time.sleep(0.05)
            assert len(inside) == 1
            inside.pop()

    threads = [threading.Thread(target=hold) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert inside == []


def test_interrupted_save_is_still_seen_by_other_processes(
    tmp_path, pdf_bytes, html_bytes, monkeypatch
):
    from rag_app.store import VectorStore

    web = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    cli = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    pdf = web.ingest_bytes(pdf_bytes, "landmarks.pdf")

    def crash(self, keep):
        raise KeyboardInterrupt

    monkeypatch.setattr(VectorStore, "_remove_stale_vectors", crash)
    with pytest.raises(KeyboardInterrupt):
        cli.ingest_bytes(html_bytes, "solar.html")
    monkeypatch.undo()
    assert len(web.documents()) == 2
    web.remove(pdf.doc_id)
    fresh = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    assert [info["source"] for info in fresh.documents().values()] == ["solar.html"]
    assert len(fresh.store.chunks) == len(fresh.store.vectors)
    assert len(list(tmp_path.glob("vectors*.npy"))) == 1


def test_saves_keep_unrelated_vector_files(tmp_path, pdf_bytes):
    backup = tmp_path / "vectors-backup.npy"
    backup.write_bytes(b"keep me")
    app = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    doc = app.ingest_bytes(pdf_bytes, "landmarks.pdf")
    app.remove(doc.doc_id)
    assert backup.read_bytes() == b"keep me"


def test_bracketed_values_in_answers_are_not_citations(tmp_path):
    from rag_app.types import Section

    generator = FakeGenerator("The pool uses workers[2]. [1]")
    app = RAGApp(HashingEmbedder(), generator, tmp_path)
    app._ingest_sections([Section("The pool uses workers[2].", "a", "doc")], "a", "a")
    app._ingest_sections([Section("Pool sizes are tuned per host.", "b", "doc")], "b", "b")
    answer = app.ask("What does the pool use?")
    assert len(generator.seen) == 2
    assert [c.number for c in answer.citations] == [1]


def test_citation_attached_to_a_word_is_kept(tmp_path, pdf_bytes):
    generator = FakeGenerator("It opened in 1937[2].")
    app = RAGApp(HashingEmbedder(), generator, tmp_path, chunk_size=50, chunk_overlap=10)
    app.ingest_bytes(pdf_bytes, "landmarks.pdf")
    answer = app.ask("Golden Gate Bridge Eiffel Tower")
    assert [c.number for c in answer.citations] == [2]


def test_failed_vector_save_removes_partial_file(tmp_path, pdf_bytes, monkeypatch):
    from rag_app import store

    def disk_full(path, array):
        Path(path).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    app = RAGApp(HashingEmbedder(), ExtractiveGenerator(), tmp_path)
    monkeypatch.setattr(store.np, "save", disk_full)
    with pytest.raises(OSError):
        app.ingest_bytes(pdf_bytes, "landmarks.pdf")
    assert list(tmp_path.glob("vectors*.npy")) == []


def test_citation_parsing_is_fast_on_long_tokens():
    import time

    from rag_app.pipeline import _cited_numbers

    text = "a" * 50_000 + " [1]"
    started = time.perf_counter()
    assert _cited_numbers(text, []) == {1}
    assert time.perf_counter() - started < 0.5
