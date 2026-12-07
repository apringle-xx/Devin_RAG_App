from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag_app.types import Chunk, Hit

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

_VECTORS_FILE = re.compile(r"vectors(-[0-9a-f]{32})?\.npy")


def _lock_file(handle) -> None:
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return
    handle.seek(0)  # pragma: no cover - Windows
    while True:  # pragma: no cover - Windows
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            time.sleep(0.05)


def _unlock_file(handle) -> None:
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_UN)
        return
    handle.seek(0)  # pragma: no cover - Windows
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # pragma: no cover - Windows


class EmbedderMismatchError(RuntimeError):
    pass


class VectorStore:
    """In-memory cosine-similarity index persisted as JSON metadata plus a NumPy matrix."""

    def __init__(self, directory: Path, embedder_name: str) -> None:
        self.directory = Path(directory)
        self.embedder_name = embedder_name
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.documents: dict[str, dict[str, object]] = {}
        self._revision: str | None = None
        self._lock_depth = 0
        self._thread_lock = threading.RLock()
        with self.lock():
            self._load()

    @property
    def _meta_path(self) -> Path:
        return self.directory / "index.json"

    @property
    def _revision_path(self) -> Path:
        return self.directory / "revision"

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Re-entrant lock shared by threads (web sessions) and processes (web app and CLI)."""
        with self._thread_lock:
            if self._lock_depth:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            with open(self.directory / ".lock", "a+") as handle:
                _lock_file(handle)
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                    _unlock_file(handle)

    def _disk_revision(self) -> str | None:
        try:
            return self._revision_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def refresh(self) -> None:
        """Reload if another process (e.g. the CLI) saved the index since we last read it."""
        with self.lock():
            if self._disk_revision() != self._revision:
                self.clear()
                self._load()

    def _load(self) -> None:
        self._revision = self._disk_revision()
        if not self._meta_path.is_file():
            return
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        if meta.get("embedder") != self.embedder_name:
            raise EmbedderMismatchError(
                f"Index in {self.directory} was built with {meta.get('embedder')!r} but the "
                f"current embedder is {self.embedder_name!r}. Use a different RAG_DATA_DIR "
                "or clear the index."
            )
        self.chunks = [Chunk(**item) for item in meta["chunks"]]
        self.documents = meta.get("documents", {})
        vectors_file = meta.get("vectors", "vectors.npy")
        if self.chunks and vectors_file and (self.directory / vectors_file).is_file():
            self.vectors = np.load(self.directory / vectors_file)

    def _write_atomic(self, path: Path, text: str) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def save(self) -> None:
        with self.lock():
            self._save()

    def _save(self) -> None:
        # Publish the new revision first and give each revision its own vectors file, so a save
        # interrupted at any point leaves a consistent index that other processes reload.
        revision = uuid.uuid4().hex
        self._write_atomic(self._revision_path, revision)
        vectors_file = None
        if self.vectors is not None and len(self.chunks):
            vectors_file = f"vectors-{revision}.npy"
            try:
                np.save(self.directory / vectors_file, self.vectors)
            except BaseException:
                (self.directory / vectors_file).unlink(missing_ok=True)
                raise
        meta = {
            "embedder": self.embedder_name,
            "documents": self.documents,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "vectors": vectors_file,
        }
        self._write_atomic(self._meta_path, json.dumps(meta))
        self._revision = revision
        self._remove_stale_vectors(vectors_file)

    def _remove_stale_vectors(self, keep: str | None) -> None:
        for path in self.directory.glob("vectors*.npy"):
            if path.name != keep and _VECTORS_FILE.fullmatch(path.name):
                path.unlink(missing_ok=True)

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self.documents

    def add(self, doc_id: str, info: dict[str, object], chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.remove(doc_id)
        self.documents[doc_id] = {**info, "chunks": len(chunks)}
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        keep = [i for i, chunk in enumerate(self.chunks) if chunk.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if self.vectors is not None and keep else None
        return True

    def clear(self) -> None:
        self.chunks, self.vectors, self.documents = [], None, {}

    def search(self, query_vector: np.ndarray, top_k: int) -> list[Hit]:
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ query_vector.reshape(-1)
        order = np.argsort(-scores)[:top_k]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in order]
