from __future__ import annotations

import io
import re
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag_app.types import Section

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm"}
_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
_BLOCKS = _HEADINGS + ["p", "li", "pre", "blockquote", "td", "th", "dt", "dd"]
_NOISE_TAGS = ["script", "style", "noscript", "template", "svg", "nav", "footer", "aside", "form"]
_NOISE_ATTR = re.compile(
    r"(^|[-_])(reflist|references|navbox|sidebar|footer|cookie|banner|editsection|toc|menu)"
    r"([-_]|$)",
    re.I,
)
_STRUCTURAL = {"html", "body", "main", "article"}


class UnsupportedDocumentError(ValueError):
    pass


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_pdf(data: bytes, source: str) -> list[Section]:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise UnsupportedDocumentError(f"Could not read PDF {source!r}: {exc}") from exc
    return [
        Section(text=_normalize(text), source=source, location=f"page {number}")
        for number, text in enumerate(pages, start=1)
        if _normalize(text)
    ]


def load_html(data: bytes | str, source: str) -> list[Section]:
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.decomposed or tag.attrs is None or tag.name in _STRUCTURAL:
            continue
        markers = [*tag.get("class", []), tag.get("id", ""), tag.get("role", "")]
        if any(_NOISE_ATTR.search(marker) for marker in markers if marker):
            tag.decompose()
    for tag in soup.find_all("sup", class_="reference"):
        tag.decompose()
    title = _normalize(soup.title.get_text()) if soup.title else ""
    root = soup.find("main") or soup.find("article") or soup.body or soup

    sections: list[Section] = []
    heading = title or "document"
    buffer: list[str] = []

    def flush() -> None:
        text = _normalize(" ".join(buffer))
        if text:
            sections.append(Section(text=text, source=source, location=f"section '{heading}'"))
        buffer.clear()

    blocks = root.find_all(_BLOCKS)
    for block in blocks:
        if block.find_parent(_BLOCKS):
            continue
        text = _normalize(block.get_text(" "))
        if not text:
            continue
        if block.name in _HEADINGS:
            flush()
            heading = text
            buffer.append(text if text[-1] in ".!?:" else f"{text}.")
        else:
            buffer.append(text)
    flush()

    if not sections:
        text = _normalize(root.get_text(" "))
        if text:
            sections.append(Section(text=text, source=source, location="document"))
    return sections


def load_bytes(data: bytes, name: str) -> list[Section]:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf" or data[:5] == b"%PDF-":
        return load_pdf(data, name)
    if suffix in {".html", ".htm"}:
        return load_html(data, name)
    raise UnsupportedDocumentError(
        f"Unsupported file type for {name!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
    )


def load_path(path: str | Path) -> list[Section]:
    path = Path(path)
    return load_bytes(path.read_bytes(), path.name)


def load_url(url: str, timeout: float = 20.0) -> list[Section]:
    if not url.startswith(("http://", "https://")):
        raise UnsupportedDocumentError(f"Only http(s) URLs are supported: {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": "Devin-RAG-App/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        content_type = response.headers.get("Content-Type", "")
        data = response.read()
    if "pdf" in content_type or data[:5] == b"%PDF-":
        return load_pdf(data, url)
    return load_html(data, url)
