from __future__ import annotations

from pathlib import Path

import pytest

from rag_app.embeddings import HashingEmbedder
from rag_app.llm import ExtractiveGenerator
from rag_app.pipeline import RAGApp


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    n_pages = len(pages)
    page_ids = [4 + 2 * i for i in range(n_pages)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objects.append(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(n_pages).encode() + b" >>"
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents "
            + str(page_ids[i] + 1).encode()
            + b" 0 R >>"
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


HTML_DOC = """<html><head><title>Solar Guide</title><style>.x{}</style></head>
<body><nav>Home | About</nav>
<h1>Solar Panels</h1><p>Solar panels convert sunlight into electricity.</p>
<h2>Maintenance</h2><p>Panels should be cleaned twice a year to keep efficiency high.</p>
<script>alert('ignore me')</script>
<div class="mw-references-wrap"><ol><li>Citation noise about cleaning.</li></ol></div>
<div id="cookie-banner"><p>We use cookies.</p></div>
</body></html>"""


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_pdf(
        [
            "The Eiffel Tower is located in Paris and was completed in 1889.",
            "The Golden Gate Bridge opened in 1937 in San Francisco.",
        ]
    )


@pytest.fixture
def html_bytes() -> bytes:
    return HTML_DOC.encode()


@pytest.fixture
def rag(tmp_path: Path) -> RAGApp:
    return RAGApp(
        HashingEmbedder(),
        ExtractiveGenerator(),
        tmp_path / "index",
        chunk_size=50,
        chunk_overlap=10,
        top_k=3,
    )
