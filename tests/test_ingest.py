import docx
import pytest

from assistant import config, llm
from assistant.ingest import extract, ingest, split
from assistant.search import search


def test_split_short_text_is_one_chunk():
    assert split("  hello  ") == ["hello"]
    assert split("   ") == []


def test_split_respects_size_and_keeps_every_word():
    words = [f"word{i}" for i in range(2000)]
    pieces = split(" ".join(words), size=500, overlap=100)
    assert all(len(p) <= 500 for p in pieces)
    assert list(dict.fromkeys(w for p in pieces for w in p.split())) == words
    for before, after in zip(pieces, pieces[1:]):
        assert after.split()[0] in before.split()  # overlaps


def test_split_prefers_paragraph_breaks():
    text = "a" * 70 + "\n\n" + "b" * 60
    assert split(text, size=100, overlap=0) == ["a" * 70, "b" * 60]


def test_split_handles_text_without_breaks():
    pieces = split("x" * 1000, size=100, overlap=20)
    assert all(len(p) <= 100 for p in pieces)


def test_split_rejects_overlap_that_would_not_advance():
    with pytest.raises(ValueError):
        split("text", size=100, overlap=50)


def test_reimport_skips_unchanged_and_replaces_edited(conn, tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.txt"
    a.write_text("The boiler was serviced in March.")
    b.write_text("The car is blue.")
    assert len(ingest(conn, tmp_path).added) == 2
    assert len(ingest(conn, tmp_path).unchanged) == 2

    a.write_text("The boiler was serviced in October.")
    report = ingest(conn, tmp_path)
    assert (report.updated, report.unchanged) == ([a], [b])
    texts = [r["text"] for r in search(conn, "boiler serviced")]
    assert "The boiler was serviced in October." in texts
    assert not any("March" in t for t in texts)
    # The keyword index must not keep the old version either.
    match = "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?"
    assert conn.execute(match, ("march",)).fetchone()[0] == 0
    assert conn.execute(match, ("october",)).fetchone()[0] == 1


def test_changed_chunk_settings_reindex(conn, tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("word " * 500)
    ingest(conn, tmp_path)
    monkeypatch.setattr(config, "CHUNK_CHARS", 1000)
    assert len(ingest(conn, tmp_path).updated) == 1


def test_deleted_files_are_only_removed_with_prune(conn, tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("hello")
    ingest(conn, tmp_path)
    a.unlink()
    assert ingest(conn, tmp_path).missing == [a]
    assert search(conn, "hello")
    ingest(conn, tmp_path, prune=True)
    assert not search(conn, "hello")


def test_bad_file_does_not_stop_the_rest(conn, tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"not a pdf")
    (tmp_path / "b.txt").write_text("fine")
    (tmp_path / "c.txt").write_text("   ")
    report = ingest(conn, tmp_path)
    assert (len(report.failed), len(report.added), len(report.empty)) == (1, 1, 1)


def test_ollama_failure_stops_and_keeps_old_version(conn, tmp_path, monkeypatch):
    a = tmp_path / "a.txt"
    a.write_text("original")
    ingest(conn, tmp_path)
    a.write_text("edited")

    def down(texts):
        raise ConnectionError("down")

    monkeypatch.setattr(llm, "embed_documents", down)
    with pytest.raises(ConnectionError):
        ingest(conn, tmp_path)
    assert search(conn, "original")[0]["text"] == "original"


def test_word_tables_are_read(tmp_path):
    path = tmp_path / "a.docx"
    document = docx.Document()
    document.add_paragraph("Before")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Rent", "1200"
    document.save(str(path))
    assert [s.text for s in extract(path)] == ["Before\n\nRent | 1200"]
