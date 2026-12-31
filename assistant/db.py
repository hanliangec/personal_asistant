"""SQLite storage for documents, their searchable chunks, and chat history."""

import json
import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
-- Imported .mbox files. The hash is empty until every email has been imported.
CREATE TABLE IF NOT EXISTS mailboxes (
    path TEXT PRIMARY KEY,
    hash TEXT NOT NULL DEFAULT '',
    embed_model TEXT NOT NULL DEFAULT '',
    chunk_settings TEXT NOT NULL DEFAULT ''
);
-- One row per file, or per email or attachment in a mailbox. Only the last two have a
-- mailbox and title (the email's), and only attachments have an attachment name.
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,
    text TEXT NOT NULL,
    embed_model TEXT NOT NULL,
    chunk_settings TEXT NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    mailbox TEXT REFERENCES mailboxes(path) ON DELETE CASCADE,
    title TEXT,
    attachment TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER,
    sheet TEXT,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    name TEXT  -- The file's name, so it can be searched for. Empty for emails.
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    name, text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, name, text) VALUES (new.id, new.name, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, name, text)
    VALUES ('delete', old.id, old.name, old.text);
END;
-- What the vision model read. Page is 0 for image files.
CREATE TABLE IF NOT EXISTS image_readings (
    hash TEXT NOT NULL,
    page INTEGER NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (hash, page, model)
);
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id);
"""


def _add_missing_columns(conn):
    """Upgrade databases made before Excel or email support."""
    for table, column, definition in (
        ("chunks", "sheet", "TEXT"),
        ("documents", "mailbox", "TEXT REFERENCES mailboxes(path) ON DELETE CASCADE"),
        ("documents", "title", "TEXT"),
        ("documents", "attachment", "TEXT"),
    ):
        if column not in [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _add_file_names(conn):
    """Upgrade databases made before file names were searchable."""
    with conn:
        conn.execute("BEGIN IMMEDIATE")  # The web page and a terminal may both start this.
        columns = [r["name"] for r in conn.execute("PRAGMA table_info(chunks)")]
        if not columns or "name" in columns:
            return
        conn.execute("ALTER TABLE chunks ADD COLUMN name TEXT")
        conn.create_function("file_name", 1, lambda path: Path(path).name)
        conn.execute(
            "UPDATE chunks SET name = (SELECT CASE WHEN mailbox IS NULL THEN file_name(path)"
            " ELSE attachment END FROM documents WHERE id = document_id)"
        )
        # SCHEMA creates these again.
        conn.execute("DROP TRIGGER IF EXISTS chunks_insert")
        conn.execute("DROP TRIGGER IF EXISTS chunks_delete")
        conn.execute("DROP TABLE IF EXISTS chunks_fts")


def _fill_index(conn):
    """Index the chunks if the index was just created for an older database."""
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        indexed = conn.execute("SELECT EXISTS (SELECT 1 FROM chunks_fts_docsize)").fetchone()[0]
        if not indexed and conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0]:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")


def connect(path=None):
    path = path or config.DB_PATH
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'documents'").fetchone():
        _add_missing_columns(conn)
        _add_file_names(conn)
    conn.executescript(SCHEMA)
    _fill_index(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS documents_mailbox ON documents(mailbox)")
    return conn


def count_documents(conn):
    return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


def list_conversations(conn):
    return conn.execute("SELECT id, title FROM conversations ORDER BY id DESC").fetchall()


def get_messages(conn, conversation_id):
    rows = conn.execute(
        "SELECT role, content, sources FROM messages WHERE conversation_id = ? ORDER BY id",
        (conversation_id,),
    )
    return [
        {"role": r["role"], "content": r["content"], "sources": json.loads(r["sources"])}
        for r in rows
    ]


def save_exchange(conn, conversation_id, question, answer, sources):
    """Save a question with its answer, starting a conversation if id is None."""
    with conn:
        if conversation_id is None:
            title = " ".join(question.split())[:60]
            conversation_id = conn.execute(
                "INSERT INTO conversations(title) VALUES (?)", (title,)
            ).lastrowid
        conn.executemany(
            "INSERT INTO messages(conversation_id, role, content, sources) VALUES (?, ?, ?, ?)",
            [
                (conversation_id, "user", question, "[]"),
                (conversation_id, "assistant", answer, json.dumps(sources)),
            ],
        )
    return conversation_id
