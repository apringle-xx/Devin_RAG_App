import pytest

from rag_app.chunking import chunk_sections
from rag_app.types import Section


def test_chunks_overlap_and_keep_provenance():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_sections([Section(words, "a.pdf", "page 3")], "doc", chunk_size=10, overlap=2)
    assert [c.text.split()[0] for c in chunks] == ["w0", "w8", "w16"]
    assert chunks[-1].text.split()[-1] == "w24"
    assert all(c.location == "page 3" and c.source == "a.pdf" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_short_section_yields_single_chunk():
    chunks = chunk_sections([Section("one two", "a.html", "document")], "doc", 10, 2)
    assert len(chunks) == 1


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_sections([], "doc", size, overlap)
