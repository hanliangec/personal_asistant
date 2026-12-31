"""Import files: extract text, split into chunks, embed, and store."""

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import docx
from docx.table import Table

from . import config, images, llm, pdf, spreadsheet

DOCUMENT_SUFFIXES = {".pdf", ".docx", ".xlsx", ".md", ".markdown", ".txt"}
SUFFIXES = DOCUMENT_SUFFIXES | images.SUFFIXES


@dataclass
class Report:
    added: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    unchanged: list = field(default_factory=list)
    empty: list = field(default_factory=list)
    failed: list = field(default_factory=list)  # (path, reason)
    partial: list = field(default_factory=list)  # (path, reason)
    no_text: list = field(default_factory=list)
    not_english: list = field(default_factory=list)
    images_off: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    pruned: bool = False

    def extend(self, other):
        for name, value in vars(other).items():
            if isinstance(value, list):
                getattr(self, name).extend(value)


def _read_text(path):
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _read_docx(path):
    parts = []
    for block in docx.Document(str(path)).iter_inner_content():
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


def extract(path):
    """Return the file's text as sections: Excel sheets, or the whole file."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        sections = [Section(text, sheet=name) for name, text in spreadsheet.read(path)]
    elif suffix == ".docx":
        sections = [Section(_read_docx(path))]
    else:
        sections = [Section(_read_text(path))]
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


def _read_sections(path, digest, reader, report, status):
    """Return the file's sections, or None if it's an image that should be left out."""
    suffix = path.suffix.lower()
    if suffix in images.SUFFIXES:
        kind, text = reader.read(digest, 0, lambda: images.load(path))
        if kind != images.TEXT:
            (report.no_text if kind == images.NO_TEXT else report.not_english).append(path)
            return None
        sections = [Section(text)]
    elif suffix == ".pdf":
        pages, problems = pdf.read(path, digest, reader, status)
        sections = [Section(text, page=number) for number, text in pages]
        if problems:
            report.partial.append((path, "; ".join(problems)))
    else:
        sections = extract(path)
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
    with conn:
        _delete(conn, path)
        document_id = conn.execute(
            "INSERT INTO documents(path, hash, text, embed_model, chunk_settings)"
            " VALUES (?, ?, ?, ?, ?)",
            (str(path), digest, "\n\n".join(s.text for s in sections), key[1], settings),
        ).lastrowid
        conn.executemany(
            "INSERT INTO chunks(document_id, page, sheet, text, embedding)"
            " VALUES (?, ?, ?, ?, ?)",
            [
                (document_id, section.page, section.sheet, piece, vector.tobytes())
                for (section, piece), vector in zip(chunks, vectors, strict=True)
            ],
        )
    (report.updated if old else report.added).append(path)


def _is_image(path):
    return path.suffix.lower() in images.SUFFIXES


def ingest(conn, target, prune=False, progress=None, read_images=False):
    """Import a file or folder. With prune, forget documents deleted from the folder.

    Images in a folder are only read with read_images, because it takes several
    seconds each. progress is called with (number, total, path, note).
    """
    target = Path(target).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"No such file or folder: {target}")
    report = Report(pruned=prune)
    known = {Path(r["path"]) for r in conn.execute("SELECT path FROM documents")}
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
            _import_file(conn, path, report, reader, status)
        except llm.ERRORS:
            raise  # Ollama is unavailable, so every other file would fail too.
        except Exception as error:  # One unreadable file must not stop the rest.
            report.failed.append((path, f"{type(error).__name__}: {error}"))

    if target.is_dir():
        report.missing = [p for p in sorted(known) if p.is_relative_to(target) and not p.exists()]
        if prune:
            with conn:
                for path in report.missing:
                    _delete(conn, path)
    return report


def _names(paths, limit=20):
    names = ", ".join(p.name for p in paths[:limit])
    return names if len(paths) <= limit else f"{names} and {len(paths) - limit} more"


def summarize(report):
    lines = [
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged"
    ]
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
