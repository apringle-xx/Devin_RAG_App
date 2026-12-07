import http.server
import threading

import pytest

from rag_app.loaders import (
    UnsupportedDocumentError,
    _PublicRedirectHandler,
    load_bytes,
    load_html,
    load_pdf,
    load_url,
)


def test_load_pdf_returns_one_section_per_page(pdf_bytes):
    sections = load_pdf(pdf_bytes, "landmarks.pdf")
    assert [s.location for s in sections] == ["page 1", "page 2"]
    assert "Eiffel Tower" in sections[0].text
    assert sections[1].source == "landmarks.pdf"


def test_load_html_splits_by_heading_and_strips_noise(html_bytes):
    sections = load_html(html_bytes, "solar.html")
    locations = [s.location for s in sections]
    assert locations == ["section 'Solar Panels'", "section 'Maintenance'"]
    text = " ".join(s.text for s in sections)
    assert "twice a year" in text
    for noise in ["alert", "Home | About", "Citation noise", "cookies"]:
        assert noise not in text


def test_load_html_without_blocks_falls_back_to_body_text():
    sections = load_html(b"<html><body>Just some text</body></html>", "plain.html")
    assert sections[0].text == "Just some text"


def test_load_bytes_rejects_unsupported_type():
    with pytest.raises(UnsupportedDocumentError):
        load_bytes(b"hello", "notes.txt")


def test_load_pdf_rejects_corrupt_file():
    with pytest.raises(UnsupportedDocumentError):
        load_pdf(b"%PDF-1.4 garbage", "broken.pdf")


def test_load_html_keeps_div_text_and_nested_headings():
    html = b"""<body><h1>Intro</h1><div>Facts live in a div.</div>
    <section><div><h2>Nested</h2><span>Nested detail.</span></div></section></body>"""
    sections = load_html(html, "page.html")
    assert [(s.location, s.text) for s in sections] == [
        ("section 'Intro'", "Intro. Facts live in a div."),
        ("section 'Nested'", "Nested. Nested detail."),
    ]


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost:8501/",
        "http://169.254.169.254/latest",
        "file:///etc/x",
    ],
)
def test_load_url_refuses_non_public_targets(url):
    with pytest.raises(UnsupportedDocumentError):
        load_url(url)


@pytest.fixture
def local_server():
    body = b"<html><body><h1>Big</h1><p>" + b"word " * 1000 + b"</p></body></html>"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            if self.path == "/truncated":
                self.send_header("Content-Length", str(len(body) + 500))
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_load_url_enforces_size_limit(local_server):
    assert load_url(f"{local_server}/", allow_private=True)[0].location == "section 'Big'"
    with pytest.raises(UnsupportedDocumentError, match="larger than"):
        load_url(f"{local_server}/", allow_private=True, max_bytes=100)


def test_redirects_to_non_public_targets_are_refused():
    handler = _PublicRedirectHandler(allow_private=False)
    with pytest.raises(UnsupportedDocumentError):
        handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/secret")


def test_load_url_rejects_truncated_response(local_server):
    with pytest.raises(UnsupportedDocumentError, match="Incomplete"):
        load_url(f"{local_server}/truncated", allow_private=True)
