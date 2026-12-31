"""Extract text from PDFs, reading scanned pages with the vision model."""

import logging
from contextlib import closing

import pypdfium2
from pypdf import PdfReader
from pypdf.errors import DependencyError

from . import images, llm

# Its warnings about unusual fonts would bury the import's progress.
logging.getLogger("pypdf").setLevel(logging.ERROR)

# A page with less text than this is treated as a scan. Scans often carry a
# page number or a scanner's stamp as real text.
MIN_PAGE_CHARS = 20


def _render(path, number):
    with closing(pypdfium2.PdfDocument(path)) as document:
        page = document[number - 1]
        width, height = page.get_size()
        scale = (images.MAX_PIXELS / (width * height)) ** 0.5
        return page.render(scale=scale).to_pil().convert("RGB")


def _page_texts(path):
    try:
        return [page.extract_text() for page in PdfReader(path).pages]
    except DependencyError:
        # pypdf needs another package for encrypted files. Many open without a password,
        # such as bank statements that only restrict editing, and PDFium reads those.
        with closing(pypdfium2.PdfDocument(path)) as document:
            return [page.get_textpage().get_text_bounded() for page in document]


def read(path, file_hash, reader, status=None):
    """Return ([(page number, text)], [problem with a page])."""
    pages = list(enumerate(_page_texts(path), start=1))
    found, problems = [], []
    for number, text in pages:
        if len(text.strip()) < MIN_PAGE_CHARS:
            if status:
                status(f"checking page {number} of {len(pages)}")
            try:
                kind, scanned = reader.read(file_hash, number, lambda n=number: _render(path, n))
                if kind == images.TEXT:
                    text = scanned
            except llm.ERRORS:
                raise
            except Exception as error:  # Keep the other pages.
                problems.append(f"page {number}: {error}")
        found.append((number, text))
    return found, problems
