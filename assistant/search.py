"""Find relevant chunks by keyword and by meaning, merged by rank."""

import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import config, images, llm

CANDIDATES = 100
LINKED = 30  # Attachments to consider because an email they came with was found.
THREAD_LIMIT = 4  # Emails in a thread quote each other, so more would mostly be repeats.
RRF_K = 60  # Standard reciprocal rank fusion constant.

_SUBJECT = re.compile(r'"(?:(?:re|fwd?)\s*:\s*)*(.*)" from ', re.IGNORECASE)
# What differs between the names of files in a series, like Invoice_Jan_2026.pdf.
_VARYING = re.compile(
    r"(?<![a-z])(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?![a-z])|\d+"
)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")


def _keyword_ids(conn, question, among=None):
    """The best matches, or with among, all matches that are in that list of chunk ids."""
    terms = dict.fromkeys(re.findall(r"\w+", question.lower()))
    if not terms:
        return []
    query = " OR ".join(f'"{t}"' for t in terms)
    rows = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
        (query, CANDIDATES if among is None else -1),
    )
    allowed = among and set(among)
    return [r[0] for r in rows if among is None or r[0] in allowed]


def _vector_scores(conn, question):
    """Similarity of every chunk to the question, by chunk id."""
    # Vectors from different embedding models can't be compared.
    rows = conn.execute(
        "SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE d.embed_model = ?",
        (config.EMBED_MODEL,),
    ).fetchall()
    if not rows:
        return {}
    matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    scores = matrix @ llm.embed_query(question)
    return dict(zip((r[0] for r in rows), scores.tolist()))


def _thread(title):
    """The email's subject without "Re:" and the like, or None if it has none."""
    subject = _SUBJECT.match(title or "")
    subject = subject and subject[1].strip().lower()
    return None if subject in (None, "", "(no subject)") else subject


def _linked_ids(conn, question, chunk_ids, scores):
    """The best chunks of files attached to the emails among these chunks.

    A file is stored only under the first email it came with, so it's found by its name
    within the same thread.
    """
    marks = ", ".join("?" * len(chunk_ids))
    listed = {}
    for title, text in conn.execute(
        "SELECT DISTINCT d.title, d.text FROM chunks c JOIN documents d ON d.id = c.document_id"
        f" WHERE c.id IN ({marks}) AND d.mailbox IS NOT NULL AND d.attachment IS NULL",
        chunk_ids,
    ):
        _, found, names = text.rpartition("\n\nAttachments: ")
        if found and _thread(title):
            listed.setdefault(_thread(title), []).append(f", {names}, ")
    if not listed:
        return []
    ids = [
        chunk_id
        for chunk_id, title, name in conn.execute(
            "SELECT c.id, d.title, d.attachment FROM documents d JOIN chunks c"
            " ON c.document_id = d.id WHERE d.attachment IS NOT NULL"
        )
        if chunk_id in scores and any(f", {name}, " in n for n in listed.get(_thread(title), ()))
    ]
    similar = sorted(ids, key=scores.get, reverse=True)
    return merge(_keyword_ids(conn, question, among=ids), similar)[:LINKED]


def _fused(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (RRF_K + rank)
    return scores


def merge(*rankings):
    scores = _fused(*rankings)
    return sorted(scores, key=scores.get, reverse=True)


def search(conn, question, limit=None):
    """Return the best chunks as dicts with path, page and text."""
    scores = _vector_scores(conn, question)
    similar = sorted(scores, key=scores.get, reverse=True)[:CANDIDATES]
    keywords = _keyword_ids(conn, question)
    ranked = _fused(keywords, similar)
    if not ranked:
        return []
    # A link can raise a file, but isn't added up with matches of the file itself, or
    # attachments would beat better matches.
    for chunk_id, score in _fused(_linked_ids(conn, question, list(ranked), scores)).items():
        ranked[chunk_id] = max(score, ranked.get(chunk_id, 0))
    order = sorted(ranked, key=ranked.get, reverse=True)
    limit = limit or config.TOP_K
    rows = [_row(conn, chunk_id) for chunk_id in order]
    chosen = [result["id"] for result in _select(rows, limit)]
    # Also look at the best matches that didn't fit.
    series = _series_ids(conn, question, list({*chosen, *order[:limit]}), scores)
    first = set(series)
    rows = [_row(conn, chunk_id) for chunk_id in series] + [r for r in rows if r["id"] not in first]
    position = {chunk_id: n for n, chunk_id in enumerate(order)}
    results = _select(rows, limit)
    # The series went first only to be sure of a place.
    results.sort(key=lambda result: position.get(result["id"], len(order)))
    for result in results:
        del result["id"], result["hash"]
    return results


def _row(conn, chunk_id):
    return conn.execute(
        "SELECT c.id, d.hash, COALESCE(d.mailbox, d.path) AS path, d.title, d.attachment,"
        " c.page, c.sheet, c.text FROM chunks c"
        " JOIN documents d ON d.id = c.document_id WHERE c.id = ?",
        (chunk_id,),
    ).fetchone()


def _series(path, title, attachment):
    """What files in a series share, or None if the name has no date or number."""
    if title and not attachment:
        return None
    name = (attachment or Path(path).name).lower()
    pattern = _VARYING.sub("#", name)
    # Images in emails are mostly logos with names like image001.png.
    if pattern == name or Path(name).suffix in images.SUFFIXES:
        return None
    if not re.search(r"[^\W\d_]{3}", Path(pattern).stem):
        return None
    return (_thread(title) or title if attachment else str(Path(path).parent)), pattern


def _series_ids(conn, question, chosen, scores):
    """If several files of a series were found, the best chunk of every file in it.

    Questions like "how much did I charge in 2026" need all the invoices, but which of
    them match best is mostly chance. Only years named in the question are included.
    """
    years = _YEAR.findall(question)
    members = {}
    for document_id, path, title, attachment in conn.execute(
        "SELECT id, path, title, attachment FROM documents"
        " WHERE mailbox IS NULL OR attachment IS NOT NULL"
    ):
        key = _series(path, title, attachment)
        name = (attachment or Path(path).name).lower()
        if key and (not years or any(year in name for year in years)):
            members.setdefault(key, {})[document_id] = name
    series_of = {document_id: key for key, files in members.items() for document_id in files}

    marks = ", ".join("?" * len(chosen))
    found = {}
    for (document_id,) in conn.execute(
        f"SELECT DISTINCT document_id FROM chunks WHERE id IN ({marks})", chosen
    ):
        if key := series_of.get(document_id):
            found.setdefault(key, set()).add(members[key][document_id])
    complete = [key for key, names in found.items() if len(names) > 1]
    complete.sort(key=lambda key: len(found[key]), reverse=True)

    ids, size = [], 0
    for key in complete:
        best = {}
        marks = ", ".join("?" * len(members[key]))
        for chunk_id, document_id, length in conn.execute(
            f"SELECT id, document_id, length(text) FROM chunks WHERE document_id IN ({marks})",
            list(members[key]),
        ):
            score = scores.get(chunk_id, -1)
            if document_id not in best or score > best[document_id][0]:
                best[document_id] = (score, chunk_id, length)
        for _, chunk_id, length in sorted(best.values(), reverse=True):
            if size + length <= config.EXCERPT_CHARS // 2:
                size += length
                ids.append(chunk_id)
    return ids


def _select(rows, limit):
    """Take the best rows that fit, without letting emails crowd out files."""
    results, size, per_thread, waiting = [], 0, Counter(), []

    def take(row, budget):
        nonlocal size
        if len(results) >= limit or results and size + len(row["text"]) > budget:
            return False
        size += len(row["text"])
        results.append(dict(row))
        return True

    emails, seen = 0, set()
    for row in rows:
        # The same file can be in a folder and attached to an email, whose hash is longer.
        part = (row["hash"][:64], row["page"], row["sheet"], row["text"])
        if part in seen:
            continue
        seen.add(part)
        if row["title"] and not row["attachment"]:
            thread = _thread(row["title"])
            if thread and per_thread[thread] == THREAD_LIMIT:
                continue
            per_thread[thread] += 1
            if emails and emails + len(row["text"]) > config.EXCERPT_CHARS // 2:
                waiting.append(row)
            elif take(row, config.EXCERPT_CHARS):
                emails += len(row["text"])
        else:
            take(row, config.EXCERPT_CHARS)
    for row in waiting:  # Use what the files left over.
        take(row, config.EXCERPT_CHARS)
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
