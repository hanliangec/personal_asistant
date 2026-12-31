"""Find relevant chunks by keyword and by meaning, merged by rank."""

import re
from pathlib import Path

import numpy as np

from . import config, llm

CANDIDATES = 30
RRF_K = 60  # Standard reciprocal rank fusion constant.


def _keyword_ids(conn, question):
    terms = dict.fromkeys(re.findall(r"\w+", question.lower()))
    if not terms:
        return []
    query = " OR ".join(f'"{t}"' for t in terms)
    rows = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
        (query, CANDIDATES),
    )
    return [r[0] for r in rows]


def _vector_ids(conn, question):
    # Vectors from different embedding models can't be compared.
    rows = conn.execute(
        "SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE d.embed_model = ?",
        (config.EMBED_MODEL,),
    ).fetchall()
    if not rows:
        return []
    matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    scores = matrix @ llm.embed_query(question)
    return [rows[i][0] for i in np.argsort(-scores)[:CANDIDATES]]


def merge(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def search(conn, question, limit=None):
    """Return the best chunks as dicts with path, page and text."""
    ids = merge(_keyword_ids(conn, question), _vector_ids(conn, question))
    results = []
    for chunk_id in ids[: limit or config.TOP_K]:
        row = conn.execute(
            "SELECT COALESCE(d.mailbox, d.path) AS path, d.title, d.attachment,"
            " c.page, c.sheet, c.text FROM chunks c"
            " JOIN documents d ON d.id = c.document_id WHERE c.id = ?",
            (chunk_id,),
        ).fetchone()
        results.append(dict(row))
    return results


def label(source):
    # Chats saved by older versions lack some of these fields.
    title, attachment = source.get("title"), source.get("attachment")
    if title and not attachment:
        return f"Email {title}"
    name = attachment or Path(source["path"]).name
    if source.get("sheet"):
        name += f", sheet {source['sheet']}"
    elif source["page"]:
        name += f", page {source['page']}"
    return f"{name}, attached to email {title}" if attachment else name
