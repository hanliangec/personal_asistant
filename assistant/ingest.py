"""Import files: extract text, split into chunks, embed, and store."""

import hashlib
import io
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import docx
from docx.table import Table

from . import config, images, llm, mailbox, pdf, spreadsheet

DOCUMENT_SUFFIXES = {".pdf", ".docx", ".xlsx", ".xlsm", ".md", ".markdown", ".txt"}
SUFFIXES = DOCUMENT_SUFFIXES | mailbox.SUFFIXES | images.SUFFIXES
EMAIL_BATCH = 32  # Chunks to embed and save at a time.


@dataclass
class Report:
    added: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    unchanged: list = field(default_factory=list)
    empty: list = field(default_factory=list)
    failed: list = field(default_factory=list)  # (path, reason)
    partial: list = field(default_factory=list)  # (path, reason)
    emails: list = field(default_factory=list)  # (path, new, already imported, left out)
    attachments: list = field(default_factory=list)  # (path, counts, other formats)
    no_text: list = field(default_factory=list)
    not_english: list = field(default_factory=list)
    images_off: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    pruned: bool = False

    def extend(self, other):
        for name, value in vars(other).items():
            if isinstance(value, list):
                getattr(self, name).extend(value)


def _read_text(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _read_docx(source):
    parts = []
    for block in docx.Document(source).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(cell.text for cell in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return "\n\n".join(p for p in parts if p.strip())


@dataclass
class Section:
    text: str
    page: int | None = None
    sheet: str | None = None

    def chunks(self):
        if self.sheet:
            return spreadsheet.split_rows(self.sheet, self.text, config.CHUNK_CHARS)
        return split(self.text)


def extract(path, content=None):
    """Return the file's text as sections: Excel sheets, or the whole file.

    An attachment has no file on disk, so its content is passed as a BytesIO.
    """
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        sections = [Section(text, sheet=name) for name, text in spreadsheet.read(content or path)]
    elif suffix == ".docx":
        sections = [Section(_read_docx(content or str(path)))]
    else:
        sections = [Section(_read_text(content.read() if content else path.read_bytes()))]
    return sections


def split(text, size=None, overlap=None):
    """Split into overlapping pieces, ending each at a natural break if possible."""
    size = size or config.CHUNK_CHARS
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    if not 0 <= overlap < size // 2:
        raise ValueError("chunk overlap must be less than half the chunk size")
    text = text.strip()
    pieces, start = [], 0
    while len(text) - start > size:
        end = start + size
        for mark in ("\n\n", "\n", ". ", " "):
            found = text.rfind(mark, start + size // 2, end)
            if found != -1:
                end = found + len(mark)
                break
        pieces.append(text[start:end].strip())
        start = end - overlap
        # Begin the overlap at a word boundary.
        space = text.find(" ", start, end)
        if space != -1:
            start = space + 1
    pieces.append(text[start:].strip())
    return [p for p in pieces if p]


def find_files(target):
    if target.is_file():
        return [target] if target.suffix.lower() in SUFFIXES else []
    files = []
    for folder, dirs, names in os.walk(target):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        files += [
            Path(folder, n)
            for n in names
            if Path(n).suffix.lower() in SUFFIXES and not n.startswith((".", "~$"))
        ]
    return sorted(files)


def _delete(conn, path):
    conn.execute("DELETE FROM documents WHERE path = ?", (str(path),))


def _delete_mailbox(conn, path):
    if conn.execute("DELETE FROM mailboxes WHERE path = ?", (str(path),)).rowcount:
        _recheck_mailboxes(conn)


def _recheck_mailboxes(conn):
    """After removing emails: other mailboxes may have copies that were skipped."""
    conn.execute("UPDATE mailboxes SET hash = ''")


def _store(conn, path, key, text, chunks, vectors, mailbox=None, title=None, attachment=None):
    """Replace a document. Chunks are (page, sheet, text)."""
    _delete(conn, path)
    document_id = conn.execute(
        "INSERT INTO documents(path, hash, embed_model, chunk_settings, text, mailbox, title,"
        " attachment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (str(path), *key, text, mailbox, title, attachment),
    ).lastrowid
    name = attachment if mailbox else Path(path).name
    conn.executemany(
        "INSERT INTO chunks(document_id, page, sheet, text, embedding, name)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [
            (document_id, *chunk, vector.tobytes(), name)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )


def _read_sections(path, digest, reader, report, status, content=None):
    """Return the file's sections, or None if it's an image that should be left out.

    For attachments, path is only a name and content is a BytesIO.
    """
    suffix = path.suffix.lower()
    if suffix in images.SUFFIXES:
        kind, text = reader.read(digest, 0, lambda: images.load(content or path))
        if kind != images.TEXT:
            (report.no_text if kind == images.NO_TEXT else report.not_english).append(path)
            return None
        sections = [Section(text)]
    elif suffix == ".pdf":
        pages, problems = pdf.read(content or path, digest, reader, status)
        sections = [Section(text, page=number) for number, text in pages]
        if problems:
            report.partial.append((path, "; ".join(problems)))
    else:
        sections = extract(path, content)
    # Lone surrogates from broken PDFs can't be stored as UTF-8.
    for section in sections:
        section.text = section.text.encode("utf-8", "replace").decode("utf-8")
    return [s for s in sections if s.text.strip()]


def _import_file(conn, path, report, reader, status):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = f"{config.CHUNK_CHARS}/{config.CHUNK_OVERLAP}"
    if path.suffix.lower() == ".pdf":
        settings += "/scans"  # Re-imports PDFs from before scanned pages were read.
    key = (digest, config.EMBED_MODEL, settings)
    old = conn.execute(
        "SELECT hash, embed_model, chunk_settings FROM documents WHERE path = ?", (str(path),)
    ).fetchone()
    if old and tuple(old) == key:
        report.unchanged.append(path)
        return

    sections = _read_sections(path, digest, reader, report, status)
    if sections is None:
        with conn:
            _delete(conn, path)
        return
    chunks = [(section, piece) for section in sections for piece in section.chunks()]
    if not chunks:
        with conn:
            _delete(conn, path)
        report.empty.append(path)
        return

    # Embed before touching the database, so a failure keeps the old version.
    vectors = llm.embed_documents([f"{path.stem}\n\n{piece}" for _, piece in chunks])
    rows = [(section.page, section.sheet, piece) for section, piece in chunks]
    with conn:
        _store(conn, path, key, "\n\n".join(s.text for s in sections), rows, vectors)
    (report.updated if old else report.added).append(path)


@dataclass
class _Pending:
    """An email or attachment waiting to be embedded and stored."""

    hash: str
    text: str
    title: str
    rows: list  # (page, sheet, text)
    attachment: str | None = None


def _save_pending(conn, path, version, pending):
    if not pending:
        return
    texts = []
    for item in pending:
        # Emails already start with their subject; files need their name for context.
        prefix = f"{item.attachment}, attached to {item.title}\n\n" if item.attachment else ""
        texts += [prefix + text for _, _, text in item.rows]
    vectors = llm.embed_documents(texts)
    with conn:
        start = 0
        for item in pending:
            _store(
                conn,
                f"{path}#{item.hash}",
                (item.hash, *version),
                item.text,
                item.rows,
                vectors[start : start + len(item.rows)],
                mailbox=str(path),
                title=item.title,
                attachment=item.attachment,
            )
            start += len(item.rows)


def _read_attachment(name, data, digest, reader, status):
    """Return (rows, text, problems). There are no rows if it has no English text."""
    result = Report()
    path = Path(name)
    sections = _read_sections(path, digest, reader, result, status, io.BytesIO(data)) or []
    rows = [(s.page, s.sheet, piece) for s in sections for piece in s.chunks()]
    return rows, "\n\n".join(s.text for s in sections), [why for _, why in result.partial]


def _import_mailbox(conn, path, report, reader, status, read_images):
    """Import each email and attachment as a document of its own, saving as it goes.

    Those already imported are skipped, also when they came from another mailbox:
    Gmail exports an email once for every label it has. The same goes for a file
    attached to several emails.
    """
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    version = (config.EMBED_MODEL, f"{config.CHUNK_CHARS}/{config.CHUNK_OVERLAP}")
    # Differs from before attachments were read, so those mailboxes are read again.
    without_images = (digest, version[0], f"{version[1]}/attachments")
    with_images = (digest, version[0], f"{version[1]}/attachments+images")
    old = conn.execute(
        "SELECT hash, embed_model, chunk_settings FROM mailboxes WHERE path = ?", (str(path),)
    ).fetchone()
    if old and (tuple(old) == with_images or tuple(old) == without_images and not read_images):
        report.unchanged.append(path)
        return

    rows = conn.execute(
        "SELECT hash, embed_model, chunk_settings FROM documents WHERE mailbox IS NOT NULL"
    ).fetchall()
    ever_stored = {r["hash"] for r in rows}
    stored = {r["hash"] for r in rows if (r["embed_model"], r["chunk_settings"]) == version}
    size = path.stat().st_size
    registered = old is not None
    seen, pending = set(), []
    counts, files, other_formats, problems = Counter(), Counter(), Counter(), []
    percent = 0

    def add(item):
        pending.append(item)
        if sum(len(p.rows) for p in pending) >= EMAIL_BATCH:
            _save_pending(conn, path, version, pending)
            pending.clear()

    def add_attachment(name, data, title):
        suffix = Path(name).suffix.lower()
        file_digest = hashlib.sha256(data).hexdigest()
        file_hash = file_digest + suffix
        if not data or file_hash in seen:
            return
        seen.add(file_hash)
        if suffix not in DOCUMENT_SUFFIXES | images.SUFFIXES:
            other_formats[suffix or "no extension"] += 1
        elif file_hash in stored:
            files["known"] += 1
        # Images read earlier are kept up to date; their text is remembered.
        elif suffix in images.SUFFIXES and not read_images and file_hash not in ever_stored:
            files["images_off"] += 1
        else:
            if suffix in images.SUFFIXES:
                status(f"{percent}%, reading {name}")
            try:
                rows, text, partial = _read_attachment(
                    name, data, file_digest, reader, lambda note: status(f"{name}: {note}")
                )
            except llm.ERRORS:
                raise
            except Exception as error:  # One unreadable file must not stop the rest.
                problems.append(f"{name}, attached to {title}: {type(error).__name__}: {error}")
                return
            problems.extend(f"{name}, attached to {title}: {why}" for why in partial)
            if not rows:
                files["no_text"] += 1
                return
            files["new"] += 1
            add(_Pending(file_hash, text, title, rows, name))

    for raw, position in mailbox.read(path):
        if not registered:  # Only now is it known to be a mailbox.
            with conn:
                conn.execute("INSERT INTO mailboxes(path) VALUES (?)", (str(path),))
            registered = True
        if position * 100 // size > percent:
            percent = position * 100 // size
            status(f"{percent}%, {counts['new']} new emails, {files['new']} new attachments")
        try:
            email = mailbox.parse(raw)
            pieces = mailbox.chunks(email, split)
            attachments = [] if email.left_out else list(email.attachments())
        except Exception:  # One malformed email must not stop the rest.
            counts["unreadable"] += 1
            continue
        if email.left_out:
            counts["left_out"] += 1
            continue
        email_hash = hashlib.sha256(email.text.encode()).hexdigest()
        if email_hash not in seen:
            seen.add(email_hash)
            if email_hash in stored:
                counts["known"] += 1
            else:
                counts["new"] += 1
                rows = [(None, None, piece) for piece in pieces]
                add(_Pending(email_hash, email.text, email.title, rows))
        for name, data in attachments:
            add_attachment(name, data, email.title)
    _save_pending(conn, path, version, pending)

    with conn:
        gone = [
            r["path"]
            for r in conn.execute(
                "SELECT path, hash, embed_model, chunk_settings FROM documents WHERE mailbox = ?",
                (str(path),),
            )
            if r["hash"] not in seen or (r["embed_model"], r["chunk_settings"]) != version
        ]
        for document_path in gone:
            _delete(conn, document_path)
        if gone:
            _recheck_mailboxes(conn)
        conn.execute(
            "UPDATE mailboxes SET hash = ?, embed_model = ?, chunk_settings = ? WHERE path = ?",
            (*(without_images if files["images_off"] else with_images), str(path)),
        )
    if counts["unreadable"]:
        reason = f"{counts['unreadable']} malformed emails could not be read"
        report.partial.append((path, reason))
    report.partial += [(path, problem) for problem in problems]
    if not seen:
        report.empty.append(path)
        return
    report.emails.append((path, counts["new"], counts["known"], counts["left_out"]))
    if files or other_formats:
        report.attachments.append((path, files, other_formats))
    (report.updated if old else report.added).append(path)


def _is_image(path):
    return path.suffix.lower() in images.SUFFIXES


def ingest(conn, target, prune=False, progress=None, read_images=False):
    """Import a file or folder. With prune, forget documents deleted from the folder.

    Images in a folder or mailbox are only read with read_images, because it takes
    several seconds each. progress is called with (number, total, path, note).
    """
    target = Path(target).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"No such file or folder: {target}")
    report = Report(pruned=prune)
    known = {
        Path(r["path"])
        for r in conn.execute(
            "SELECT path FROM documents WHERE mailbox IS NULL UNION SELECT path FROM mailboxes"
        )
    }
    if target.is_dir():
        report.missing = [p for p in sorted(known) if p.is_relative_to(target) and not p.exists()]
        if prune:  # Before importing, so emails also found in another mailbox are kept.
            with conn:
                for path in report.missing:
                    _delete(conn, path)
                    _delete_mailbox(conn, path)
    files = sorted(find_files(target), key=_is_image)  # Quick files first.
    if target.is_dir() and not read_images:
        report.images_off = [p for p in files if _is_image(p) and p not in known]
        files = [p for p in files if not _is_image(p)]
    reader = images.Reader(conn)
    for number, path in enumerate(files, start=1):

        def status(note, number=number, path=path):
            if progress:
                progress(number, len(files), path, note)

        # Images come last, so every file from here on is an image too.
        status(reader.time_left(len(files) - number + 1) if _is_image(path) else "")
        try:
            if path.suffix.lower() in mailbox.SUFFIXES:
                _import_mailbox(conn, path, report, reader, status, read_images)
            else:
                _import_file(conn, path, report, reader, status)
        except llm.ERRORS:
            raise  # Ollama is unavailable, so every other file would fail too.
        except Exception as error:  # One unreadable file must not stop the rest.
            report.failed.append((path, f"{type(error).__name__}: {error}"))
    return report


def _names(paths, limit=20):
    names = ", ".join(p.name for p in paths[:limit])
    return names if len(paths) <= limit else f"{names} and {len(paths) - limit} more"


def summarize(report):
    lines = [
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged"
    ]
    for path, new, known, left_out in report.emails:
        line = f"{path.name}: {new} emails added, {known} already imported"
        lines.append(line + (f", {left_out} in Spam or Trash left out" if left_out else ""))
    for path, files, other_formats in report.attachments:
        line = f"{path.name}: {files['new']} attachments added, {files['known']} already imported"
        if files["no_text"]:
            line += f", {files['no_text']} without English text left out"
        lines.append(line)
        if files["images_off"]:
            lines.append(
                f"{path.name}: {files['images_off']} images in emails not read; "
                "turn on reading images to include them"
            )
        if other_formats:
            kinds = ", ".join(f"{count} {kind}" for kind, count in other_formats.most_common(10))
            lines.append(f"{path.name}: attachments in other formats not read: {kinds}")
    lines += [f"No English text found: {p}" for p in report.empty]
    lines += [f"Could not read: {p} ({reason})" for p, reason in report.failed]
    lines += [f"Partly imported: {p} ({reason})" for p, reason in report.partial]
    if report.no_text:
        lines.append(
            f"{len(report.no_text)} photos without text left out: {_names(report.no_text)}"
        )
    if report.not_english:
        lines.append(
            f"{len(report.not_english)} images not in English left out: "
            f"{_names(report.not_english)}"
        )
    if report.images_off:
        lines.append(
            f"{len(report.images_off)} images not read; turn on reading images to include them"
        )
    if report.missing and report.pruned:
        lines.append(f"{len(report.missing)} deleted files removed from the database")
    elif report.missing:
        lines.append(
            f"{len(report.missing)} imported files no longer exist but are still searchable; "
            "import again with pruning to remove them"
        )
    return lines
