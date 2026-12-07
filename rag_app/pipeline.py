from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from rag_app.chunking import chunk_sections
from rag_app.config import Settings
from rag_app.embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from rag_app.llm import ExtractiveGenerator, Generator, OpenAIGenerator
from rag_app.loaders import load_bytes, load_url
from rag_app.store import VectorStore
from rag_app.types import Hit, Section


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    location: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    source: str
    chunks: int
    skipped: bool = False


class RAGApp:
    def __init__(
        self,
        embedder: Embedder,
        generator: Generator,
        data_dir: Path,
        chunk_size: int = 200,
        chunk_overlap: int = 40,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.generator = generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.store = VectorStore(Path(data_dir), embedder.name)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGApp:
        settings = settings or Settings.from_env()
        if settings.online:
            embedder: Embedder = OpenAIEmbedder(settings.embedding_model, settings.openai_api_key)
            generator: Generator = OpenAIGenerator(settings.chat_model, settings.openai_api_key)
            data_dir = settings.data_dir / "openai"
        else:
            embedder, generator = HashingEmbedder(), ExtractiveGenerator()
            data_dir = settings.data_dir / "offline"
        return cls(
            embedder,
            generator,
            data_dir,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            top_k=settings.top_k,
        )

    @property
    def mode(self) -> str:
        return "offline" if isinstance(self.generator, ExtractiveGenerator) else "openai"

    def documents(self) -> dict[str, dict[str, object]]:
        with self.store.lock():
            self.store.refresh()
            return dict(self.store.documents)

    def _ingest_sections(
        self, sections: list[Section], source: str, doc_id: str, replace_source: bool = False
    ) -> IngestResult:
        existing = self.documents().get(doc_id)
        if existing:
            return IngestResult(doc_id, source, int(existing["chunks"]), True)
        chunks = chunk_sections(sections, doc_id, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError(f"No extractable text found in {source!r}")
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        with self.store.lock():
            self.store.refresh()
            if self.store.has_document(doc_id):
                return IngestResult(doc_id, source, len(chunks), True)
            self.store.add(doc_id, {"source": source}, chunks, vectors)
            if replace_source:
                for old_id, info in list(self.store.documents.items()):
                    if info["source"] == source and old_id != doc_id:
                        self.store.remove(old_id)
            self.store.save()
        return IngestResult(doc_id, source, len(chunks))

    def ingest_bytes(self, data: bytes, name: str) -> IngestResult:
        doc_id = hashlib.sha256(data).hexdigest()[:16]
        return self._ingest_sections(load_bytes(data, name), name, doc_id)

    def ingest_file(self, path: str | Path) -> IngestResult:
        path = Path(path)
        return self.ingest_bytes(path.read_bytes(), path.name)

    def ingest_url(self, url: str) -> IngestResult:
        sections = load_url(url)
        content = "\n".join(section.text for section in sections).encode()
        doc_id = hashlib.sha256(url.encode() + content).hexdigest()[:16]
        return self._ingest_sections(sections, url, doc_id, replace_source=True)

    def remove(self, doc_id: str) -> bool:
        with self.store.lock():
            self.store.refresh()
            removed = self.store.remove(doc_id)
            if removed:
                self.store.save()
        return removed

    def clear(self) -> None:
        with self.store.lock():
            self.store.clear()
            self.store.save()

    def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        query = self.embedder.embed([question])[0]
        with self.store.lock():
            self.store.refresh()
            return self.store.search(query, top_k or self.top_k)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        started = time.perf_counter()
        hits = self.retrieve(question, top_k)
        text = self.generator.generate(question, hits)
        cited = _cited_numbers(text, hits)
        citations = [
            Citation(n, hit.chunk.source, hit.chunk.location, hit.chunk.text, hit.score)
            for n, hit in enumerate(hits, start=1)
            if n in cited
        ]
        latency = (time.perf_counter() - started) * 1000
        return Answer(question=question, text=text, citations=citations, latency_ms=latency)


def _cited_numbers(text: str, hits: list[Hit]) -> set[int]:
    """Numbers of `[n]` markers, skipping values such as `workers[2]` copied from a passage."""
    cited = set()
    for match in re.finditer(r"(?<!\w)(\w*)\[(\d+)\]", text):
        if match.group(1) and any(match.group(0) in hit.chunk.text for hit in hits):
            continue
        cited.add(int(match.group(2)))
    return cited
