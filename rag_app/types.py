from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """A contiguous piece of a source document, e.g. a PDF page or an HTML heading block."""

    text: str
    source: str
    location: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    source: str
    location: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
