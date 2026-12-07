from rag_app.cli import main


def test_cli_ingest_ask_list(tmp_path, monkeypatch, capsys, html_bytes):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "solar.html"
    doc.write_bytes(html_bytes)

    assert main(["ingest", str(doc), str(tmp_path / "missing.pdf")]) == 1
    assert main(["ask", "How often should panels be cleaned?"]) == 0
    assert main(["list"]) == 0
    out = capsys.readouterr()
    assert "twice a year" in out.out
    assert "solar.html" in out.out
    assert "missing.pdf" in out.err
