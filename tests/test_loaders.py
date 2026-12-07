import pytest

from rag_app.loaders import UnsupportedDocumentError, load_bytes, load_html, load_pdf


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
