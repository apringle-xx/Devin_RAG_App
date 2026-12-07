from __future__ import annotations

import hashlib

from rag_app.types import Chunk, Section


def chunk_sections(
    sections: list[Section], doc_id: str, chunk_size: int = 200, overlap: int = 40
) -> list[Chunk]:
    """Split sections into overlapping word windows, never crossing section boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for section in sections:
        words = section.text.split()
        for start in range(0, max(len(words), 1), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            text = " ".join(window)
            key = f"{doc_id}:{section.location}:{start}:{text}".encode()
            chunks.append(
                Chunk(
                    id=hashlib.sha1(key).hexdigest()[:16],
                    doc_id=doc_id,
                    source=section.source,
                    location=section.location,
                    text=text,
                )
            )
            if start + chunk_size >= len(words):
                break
    return chunks
