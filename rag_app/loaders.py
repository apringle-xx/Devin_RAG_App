from __future__ import annotations

import io
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader

from rag_app.types import Section

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm"}
_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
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

    for node in root.descendants:
        if isinstance(node, Tag) and node.name in _HEADINGS:
            text = _normalize(node.get_text(" "))
            if text:
                flush()
                heading = text
                buffer.append(text if text[-1] in ".!?:" else f"{text}.")
        elif type(node) is NavigableString and not node.find_parent(_HEADINGS):
            buffer.append(str(node))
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


MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


def _ensure_public_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsupportedDocumentError(f"Only http(s) URLs are supported: {url!r}")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 0, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsupportedDocumentError(f"Could not resolve host in {url!r}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if not address.is_global:
            raise UnsupportedDocumentError(f"Refusing to fetch non-public address in {url!r}")


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool) -> None:
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self.allow_private:
            _ensure_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def load_url(
    url: str,
    timeout: float = 20.0,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    allow_private: bool = False,
) -> list[Section]:
    """Fetch and parse a PDF or HTML URL. Non-public hosts are refused unless allow_private."""
    if allow_private:
        if not url.startswith(("http://", "https://")):
            raise UnsupportedDocumentError(f"Only http(s) URLs are supported: {url!r}")
    else:
        _ensure_public_url(url)
    opener = urllib.request.build_opener(_PublicRedirectHandler(allow_private))
    request = urllib.request.Request(url, headers={"User-Agent": "Devin-RAG-App/0.1"})
    with opener.open(request, timeout=timeout) as response:
        content_type = response.headers.get("Content-Type", "")
        declared = response.headers.get("Content-Length")
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UnsupportedDocumentError(f"{url!r} is larger than {max_bytes} bytes")
    if declared and declared.isdigit() and len(data) < int(declared):
        raise UnsupportedDocumentError(f"Incomplete download from {url!r}")
    if "pdf" in content_type or data[:5] == b"%PDF-":
        return load_pdf(data, url)
    return load_html(data, url)
