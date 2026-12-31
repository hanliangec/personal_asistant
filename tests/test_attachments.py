import io
from email.message import EmailMessage

import docx
import openpyxl
import pytest
from PIL import Image, ImageDraw

from pypdf.errors import DependencyError

from assistant import config, evaluate, images, llm, pdf
from assistant.ingest import ingest, summarize
from assistant.search import label, search

TITLE = '"Papers" from Ann, 2024-03-04'


def saved(save):
    buffer = io.BytesIO()
    save(buffer)
    return buffer.getvalue()


def word(text):
    document = docx.Document()
    document.add_paragraph(text)
    return saved(document.save)


def excel(sheet, *rows):
    book = openpyxl.Workbook()
    book.active.title = sheet
    for row in rows:
        book.active.append(row)
    return saved(book.save)


def picture(format="PNG", shade="black"):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).rectangle((50, 50, 200, 80), fill=shade)
    return saved(lambda buffer: image.save(buffer, format))


def write(path, *mails):
    """Each mail is (subject, {file name: content})."""
    data = b""
    for subject, files in mails:
        message = EmailMessage()
        message["From"], message["Subject"] = "Ann <ann@x.example>", subject
        message["Date"] = "Mon, 04 Mar 2024 09:30:00 +0000"
        message.set_content("See attached.")
        for name, content in files.items():
            message.add_attachment(
                content, maintype="application", subtype="octet-stream", filename=name
            )
        data += b"From 1@xxx Mon Mar 04 09:30:00 +0000 2024\n" + message.as_bytes() + b"\n"
    path.write_bytes(data)
    return path


@pytest.fixture
def vision(monkeypatch):
    calls = []

    def ask(prompt, png, max_tokens):
        calls.append(prompt)
        return "TEXT\nA bill." if prompt == images.LOOK else "Total due zebra"

    monkeypatch.setattr(llm, "ask_image", ask)
    return calls


def names(conn):
    rows = conn.execute("SELECT attachment FROM documents WHERE attachment IS NOT NULL")
    return sorted(r["attachment"] for r in rows)


def test_every_kind_of_file_is_read_and_labelled(conn, tmp_path, vision):
    files = {
        "lease.docx": word("The giraffe lease ends in May."),
        "stock.xlsx": excel("Tools", ["hammer", "drill"]),
        "note.txt": "The caf\u00e9 walrus".encode("cp1252"),
        "scan.pdf": picture("PDF"),
        "bill.PNG": picture(),
        "photos.zip": b"zip",
    }
    path = write(tmp_path / "a.mbox", ("Papers", files))
    report = ingest(conn, path, read_images=True)
    assert not report.partial
    lines = summarize(report)
    assert "a.mbox: 5 attachments added, 0 already imported" in lines
    assert "a.mbox: attachments in other formats not read: 1 .zip" in lines
    for question, name in (
        ("giraffe", "lease.docx"),
        ("hammer drill", "stock.xlsx, sheet Tools"),
        ("caf\u00e9 walrus", "note.txt"),
    ):
        assert label(search(conn, question)[0]) == f"{name}, attached to email {TITLE}"
    found = {label(r).split(", attached")[0] for r in search(conn, "zebra")}
    assert {"scan.pdf, page 1", "bill.PNG"} <= found
    assert evaluate.rank_of(search(conn, "giraffe"), "Lease.docx") == 1
    assert ingest(conn, path, read_images=True).unchanged == [path]


def test_images_are_opt_in_and_kept_once_read(conn, tmp_path, vision, monkeypatch):
    path = write(tmp_path / "a.mbox", ("Papers", {"bill.png": picture()}))
    report = ingest(conn, path)
    assert (names(conn), vision) == ([], [])
    assert any("1 images in emails not read" in line for line in summarize(report))
    assert ingest(conn, path).unchanged == [path]

    ingest(conn, path, read_images=True)
    assert names(conn) == ["bill.png"]
    calls = len(vision)
    assert ingest(conn, path).unchanged == [path]
    # A newer export or other settings, without asking for images, keeps it.
    more = {"bill.png": picture(), "new.png": picture(shade="navy")}
    write(path, ("Papers", more))
    ingest(conn, path)
    monkeypatch.setattr(config, "CHUNK_CHARS", 1000)
    ingest(conn, path)
    assert (names(conn), len(vision)) == (["bill.png"], calls)


def test_attachment_shared_by_emails_and_mailboxes_is_stored_once(conn, tmp_path):
    files = {"a.txt": b"walrus"}
    a = write(tmp_path / "a.mbox", ("One", files), ("Two", files))
    write(tmp_path / "b.mbox", ("Three", files))
    ingest(conn, tmp_path)
    assert names(conn) == ["a.txt"]
    a.unlink()
    ingest(conn, tmp_path, prune=True)
    assert names(conn) == ["a.txt"]
    assert "Three" in label(search(conn, "walrus")[0])


def test_mailbox_imported_before_attachments_only_adds_them(conn, tmp_path):
    path = write(tmp_path / "a.mbox", ("Papers", {"a.txt": b"walrus"}))
    ingest(conn, path)
    with conn:
        conn.execute("DELETE FROM documents WHERE attachment IS NOT NULL")
        conn.execute("UPDATE mailboxes SET chunk_settings = '2000/300'")
    before = conn.execute("SELECT id FROM documents").fetchone()["id"]
    assert ingest(conn, path).emails == [(path, 0, 1, 0)]
    assert names(conn) == ["a.txt"]
    assert conn.execute("SELECT id FROM documents ORDER BY id").fetchone()["id"] == before


def test_unreadable_attachment_does_not_stop_the_rest(conn, tmp_path):
    files = {f"bad.{kind}": b"no" for kind in ("pdf", "docx", "xlsx")}
    files |= {"empty.txt": b" ", "ok.txt": b"hi"}
    report = ingest(conn, write(tmp_path / "a.mbox", ("Papers", files)))
    assert (names(conn), len(report.partial)) == (["ok.txt"], 3)
    assert "bad.pdf, attached to" in report.partial[0][1]


def test_ollama_down_while_reading_stops_and_continues_later(conn, tmp_path, vision, monkeypatch):
    path = write(tmp_path / "a.mbox", ("Papers", {"bill.png": picture()}))
    working = llm.ask_image

    def down(*args, **kwargs):
        raise ConnectionError("down")

    monkeypatch.setattr(llm, "ask_image", down)
    with pytest.raises(ConnectionError):
        ingest(conn, path, read_images=True)
    monkeypatch.setattr(llm, "ask_image", working)
    ingest(conn, path, read_images=True)
    assert names(conn) == ["bill.png"]


def test_inline_and_unnamed_files(conn, tmp_path, vision):
    message = EmailMessage()
    message["Subject"] = "Papers"
    message.set_content("Look")
    message.add_attachment(picture("PDF"), maintype="application", subtype="pdf")
    message.add_attachment(
        picture(), maintype="image", subtype="png", disposition="inline", cid="<x>"
    )
    path = tmp_path / "a.mbox"
    path.write_bytes(b"From 1@xxx Mon Mar 04 09:30:00 +0000 2024\n" + message.as_bytes())
    ingest(conn, path, read_images=True)
    assert names(conn) == ["unnamed.pdf", "unnamed.png"]


def test_encrypted_pdf_falls_back_to_pdfium(conn, tmp_path, vision, monkeypatch):
    def needs_package(source):
        raise DependencyError("cryptography is required")

    monkeypatch.setattr(pdf, "PdfReader", needs_package)
    path = write(tmp_path / "a.mbox", ("Papers", {"statement.pdf": picture("PDF")}))
    assert not ingest(conn, path).partial
    assert names(conn) == ["statement.pdf"]
