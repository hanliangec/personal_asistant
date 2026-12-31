import sqlite3

import pytest

from assistant import config, db, llm, mailbox
from assistant.ingest import EMAIL_BATCH, ingest, split, summarize
from assistant.search import label, search

SEPARATOR = "From 1790@xxx Mon Mar 04 09:30:00 +0000 2024\n"


def mail(subject, body, extra=""):
    return (
        f"From: Acme Heating <info@acme.example>\nTo: me@home.example\nSubject: {subject}\n"
        f"Date: Mon, 04 Mar 2024 09:30:00 +0000\n{extra}\n{body}\n\n"
    )


def write(path, *mails):
    path.write_bytes("".join(SEPARATOR + m for m in mails).encode())
    return path


def parse(text):
    return mailbox.parse(text.encode())


def count(conn, table="documents"):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_emails_are_separate_and_labelled(conn, tmp_path):
    body = "Your boiler is booked.\n\nFrom now on, call us.\nFrom 2023 to 2024 it was fine."
    path = write(tmp_path / "Mail.mbox", mail("Boiler", body), mail("Lamp", "It has shipped."))
    report = ingest(conn, path)
    assert report.added == [path]
    assert "Mail.mbox: 2 emails added, 0 already imported" in summarize(report)
    result = search(conn, "boiler booked")[0]
    assert label(result) == 'Email "Boiler" from Acme Heating, 2024-03-04'
    assert result["path"] == str(path)
    assert result["text"].startswith("Email: Boiler\nFrom: Acme Heating <info@acme.example>\n")
    assert result["text"].endswith("From 2023 to 2024 it was fine.")
    assert ingest(conn, path).unchanged == [path]


def test_plain_text_is_preferred_and_attachments_are_listed():
    email = parse(
        "Subject: =?utf-8?q?Caf=C3=A9?=\nContent-Type: multipart/mixed; boundary=A\n\n"
        "--A\nContent-Type: multipart/alternative; boundary=B\n\n"
        "--B\nContent-Type: text/plain; charset=utf-8\nContent-Transfer-Encoding: base64\n\n"
        "UGxhaW4gwqM1\n"
        "--B\nContent-Type: text/html\n\n<p>Rich</p>\n--B--\n"
        "--A\nContent-Type: text/plain\nContent-Disposition: attachment; filename=bill.txt\n\n"
        "secret\n--A--\n"
    )
    assert (email.subject, email.body) == ("Café", "Plain £5\n\nAttachments: bill.txt")


def test_html_only_email():
    link = "https://track.example/" + "x" * 200
    email = parse(
        "Content-Type: text/html\n\n<html><head><title>T</title><style>p{}</style></head>"
        f"<p>Total:\n <b>&pound;5</b></p><table><tr><td>A</td><td>B</td></tr></table>{link}"
    )
    assert email.body == "Total: £5\n\nA B\n\n[link]"


def test_malformed_emails_are_still_read():
    email = parse(
        "Subject: Hi\nDate: soon\nFrom: <<@\nContent-Type: text/plain; charset=nonsense\n\nHello"
    )
    assert (email.subject, email.date, email.body) == ("Hi", "", "Hello")


def test_long_email_repeats_header_and_respects_size():
    email = parse(mail("Long", "word " * 2000))
    chunks = mailbox.chunks(email, split)
    assert len(chunks) > 1
    assert all(c.startswith("Email: Long\n") and len(c) <= config.CHUNK_CHARS for c in chunks)


def test_spam_and_trash_are_left_out(conn, tmp_path):
    path = write(
        tmp_path / "a.mbox",
        mail("Prize", "You won", "X-Gmail-Labels: Spam,Unread\n"),
        mail("Old", "Bye", "X-Gmail-Labels: =?UTF-8?Q?Trash,Caf=C3=A9?=\n"),
        mail("Real", "Hello", "X-Gmail-Labels: Inbox,Important\n"),
    )
    assert ingest(conn, path).emails == [(path, 1, 0, 2)]


def test_same_email_in_two_mailboxes_is_stored_once_and_survives_prune(conn, tmp_path):
    shared = mail("Shared", "Same text")
    a = write(tmp_path / "a.mbox", shared)
    b = write(tmp_path / "b.mbox", shared, mail("Other", "Different"))
    assert ingest(conn, tmp_path).emails == [(a, 1, 0, 0), (b, 1, 1, 0)]
    a.unlink()
    assert ingest(conn, tmp_path).missing == [a]
    assert count(conn) == 2
    ingest(conn, tmp_path, prune=True)
    assert count(conn) == 2
    assert {r["path"] for r in search(conn, "same text")} == {str(b)}
    b.unlink()
    ingest(conn, tmp_path, prune=True)
    assert (count(conn), count(conn, "chunks"), count(conn, "mailboxes")) == (0, 0, 0)


def test_newer_export_adds_and_removes_only_what_changed(conn, tmp_path):
    path = write(tmp_path / "a.mbox", mail("One", "1"), mail("Two", "2"))
    ingest(conn, path)
    write(path, mail("Two", "2"), mail("Three", "3"))
    report = ingest(conn, path)
    assert (report.updated, report.emails) == ([path], [(path, 1, 1, 0)])
    titles = [r["title"].split('"')[1] for r in conn.execute("SELECT title FROM documents")]
    assert sorted(titles) == ["Three", "Two"]


def test_changed_chunk_settings_reindex_every_email(conn, tmp_path, monkeypatch):
    path = write(tmp_path / "a.mbox", mail("One", "1"), mail("Two", "2"))
    ingest(conn, path)
    monkeypatch.setattr(config, "CHUNK_CHARS", 1000)
    assert ingest(conn, path).emails == [(path, 2, 0, 0)]
    assert count(conn) == 2


def test_interrupted_import_continues(conn, tmp_path, monkeypatch):
    total = EMAIL_BATCH * 2
    path = write(tmp_path / "a.mbox", *(mail(f"Mail {i}", f"text {i}") for i in range(total)))
    embed, calls = llm.embed_documents, []

    def stop_second_time(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise ConnectionError("down")
        return embed(texts)

    monkeypatch.setattr(llm, "embed_documents", stop_second_time)
    with pytest.raises(ConnectionError):
        ingest(conn, path)
    assert count(conn) == EMAIL_BATCH
    assert ingest(conn, path).emails == [(path, EMAIL_BATCH, EMAIL_BATCH, 0)]
    assert count(conn) == total


def test_file_that_is_not_a_mailbox(conn, tmp_path):
    path = tmp_path / "a.mbox"
    path.write_text("hello")
    assert len(ingest(conn, path).failed) == 1
    path.write_text("")
    assert ingest(conn, path).empty == [path]


def test_database_from_before_email_support_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    before = db.SCHEMA.replace(
        ",\n    mailbox TEXT REFERENCES mailboxes(path) ON DELETE CASCADE,\n    title TEXT,\n"
        "    attachment TEXT\n",
        "\n",
    )
    assert before != db.SCHEMA
    old.executescript(before)
    old.close()
    box = write(tmp_path / "a.mbox", mail("One", "1"))
    for _ in range(2):
        conn = db.connect(path)
        ingest(conn, box)
        assert count(conn) == 1
        conn.close()
