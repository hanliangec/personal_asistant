import sqlite3
from email.message import EmailMessage

from assistant import config, db
from assistant.ingest import ingest
from assistant.search import label, merge, search


def test_merge_rewards_agreement():
    assert merge([1, 2, 3], [4, 2, 5])[0] == 2


def test_relevant_document_ranks_first(conn, tmp_path):
    (tmp_path / "lease.txt").write_text("The apartment lease ends on 30 June.")
    (tmp_path / "recipe.txt").write_text("Bake the bread for forty minutes.")
    (tmp_path / "car.txt").write_text("Invoice AB-1234 for the car repair.")
    ingest(conn, tmp_path)
    assert label(search(conn, "When does my lease end?")[0]) == "lease.txt"
    assert label(search(conn, "AB-1234")[0]) == "car.txt"


def test_punctuation_and_operators_are_safe(conn, tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    ingest(conn, tmp_path)
    for question in ['"', "a AND (", "NEAR* -x:", "???", "it's"]:
        search(conn, question)


def test_empty_database(conn):
    assert search(conn, "anything") == []


def mailbox(path, *mails):
    """Each mail is (subject, body, {file name: text})."""
    data = b""
    for subject, body, files in mails:
        message = EmailMessage()
        message["From"], message["Subject"] = "Ann <ann@x.example>", subject
        message["Date"] = "Mon, 04 Mar 2024 09:30:00 +0000"
        message.set_content(body)
        for name, content in files.items():
            message.add_attachment(content, filename=name)
        data += b"From 1@xxx Mon Mar 04 09:30:00 +0000 2024\n" + message.as_bytes() + b"\n"
    path.write_bytes(data)
    return path


def attached(results):
    return [r["attachment"] for r in results if r["attachment"]]


def test_files_are_found_by_name(conn, tmp_path):
    (tmp_path / "Lease_2026.txt").write_text("giraffe")
    (tmp_path / "other.txt").write_text("walrus")
    ingest(conn, tmp_path)
    ingest(conn, mailbox(tmp_path / "a.mbox", ("Hi", "See this.", {"Bill_Jul.txt": "zebra"})))
    rows = conn.execute("SELECT name FROM chunks WHERE chunks.id IN"
                        " (SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"bill_jul\"')")
    assert "Bill_Jul.txt" in [r["name"] for r in rows]
    assert label(search(conn, "Lease_2026.txt")[0]) == "Lease_2026.txt"


def test_emails_bring_their_attachments_despite_repeats(conn, tmp_path):
    bills = [
        ("Re: Procedure", f"Payment procedure reminder {n}. " * 8, {f"Bill_{n}.txt": f"zebra {n}"})
        for n in range(9)
    ]
    noise = [(f"Trip {n}", f"walrus {n}", {f"trip{n}.txt": f"ferry {n}"}) for n in range(9)]
    ingest(conn, mailbox(tmp_path / "a.mbox", *bills, *noise))
    results = search(conn, "payment procedure reminder")
    assert {f"Bill_{n}.txt" for n in range(9)} <= set(attached(results))
    assert sum(r["title"].startswith('"Re: Procedure"') for r in results if not r["attachment"]) == 4


def test_excerpts_fit_the_budget_and_emails_leave_room_for_files(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EXCERPT_CHARS", 1000)
    mails = [(f"Boiler {n}", f"boiler repair {n} " * 15, {}) for n in range(9)]
    ingest(conn, mailbox(tmp_path / "a.mbox", *mails))
    only_emails = search(conn, "boiler repair")
    assert 500 < sum(len(r["text"]) for r in only_emails) <= 1000
    (tmp_path / "manual.txt").write_text("The boiler manual. " + "Unrelated words here. " * 15)
    ingest(conn, tmp_path / "manual.txt")
    results = search(conn, "boiler repair")
    assert "manual.txt" in [label(r) for r in results]
    assert sum(len(r["text"]) for r in results) <= 1000


def test_older_database_gets_searchable_file_names(tmp_path):
    path = tmp_path / "old.db"
    old = db.connect(path)
    ingest(old, mailbox(tmp_path / "a.mbox", ("Hi", "See this.", {"Bill_Jul.txt": "zebra"})))
    (tmp_path / "lease.txt").write_text("giraffe")
    ingest(old, tmp_path / "lease.txt")
    old.close()
    raw = sqlite3.connect(path)
    raw.executescript("""
        DROP TRIGGER chunks_insert; DROP TRIGGER chunks_delete; DROP TABLE chunks_fts;
        ALTER TABLE chunks DROP COLUMN name;
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            text, content='chunks', content_rowid='id', tokenize='porter unicode61');
        CREATE TRIGGER chunks_insert AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
        CREATE TRIGGER chunks_delete AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
        END;
        INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild');
    """)
    raw.close()
    for _ in range(2):  # The second time there is nothing left to upgrade.
        conn = db.connect(path)
        names = [r["name"] for r in conn.execute("SELECT name FROM chunks ORDER BY name")]
        assert names == [None, "Bill_Jul.txt", "lease.txt"]
        assert conn.execute(
            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'name:\"bill_jul\"'"
        ).fetchone()[0] == 1
        conn.close()
    conn = db.connect(path)
    with conn:
        conn.execute("DELETE FROM documents")
    conn.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('integrity-check', 1)")
    assert search(conn, "zebra") == []
    conn.close()


def test_a_series_is_completed_for_the_year_asked(conn, tmp_path):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Only two of the files share a word with the question.
    files = {
        f"Bill_{month}_{year}.txt": f"zebra {month} {year}" + " charge" * (month in ("Feb", "Sep"))
        for year in (2025, 2026)
        for month in months
    }
    ingest(conn, mailbox(tmp_path / "a.mbox", ("Papers", "Hello.", files)))
    for n in range(60):
        (tmp_path / f"note{'abcdefgh'[n % 8]}{'xyzuvwrs'[n // 8]}.txt").write_text(f"charge {n}")
    ingest(conn, tmp_path)
    found = attached(search(conn, "what did I charge in 2026"))
    assert {f"Bill_{month}_2026.txt" for month in months} <= set(found)
    assert "Bill_Jan_2025.txt" not in found


def test_same_file_is_given_once(conn, tmp_path):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("The giraffe lease.")
    ingest(conn, tmp_path)
    assert len(search(conn, "giraffe")) == 1
