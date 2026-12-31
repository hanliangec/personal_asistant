"""Turn Excel sheets into text where every row makes sense on its own."""

import datetime
from contextlib import closing

import openpyxl

HEADER_SEARCH_ROWS = 20


def _format(cell):
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, datetime.datetime) and value.time() == datetime.time():
        return value.date().isoformat()
    if isinstance(value, (int, float)):
        if "%" in (cell.number_format or ""):
            return f"{value * 100:.10g}%"
        return f"{value:.15g}" if isinstance(value, float) else str(value)
    return " ".join(str(value).split())


def _is_header(row, width):
    """A header is mostly filled in, and only with text."""
    filled = [cell for cell in row if cell.value is not None]
    return len(filled) >= max(3, width / 2) and all(isinstance(c.value, str) for c in filled)


def _sheet_text(sheet):
    # Some programs save a wrong sheet size, which would hide rows.
    sheet.reset_dimensions()
    rows = [row for row in sheet.iter_rows() if any(c.value is not None for c in row)]
    top = rows[:HEADER_SEARCH_ROWS]
    width = max((sum(c.value is not None for c in row) for row in top), default=0)
    # Sheets with one or two columns are usually lists or name-value pairs, which
    # read well as they are and often have no header.
    header_at = next((i for i, row in enumerate(top) if _is_header(row, width)), None)

    lines, names = [], []
    for i, row in enumerate(rows):
        values = [_format(cell) for cell in row]
        if i == header_at:
            names = values
        elif header_at is not None and i > header_at:
            pairs = zip(values, names + [""] * (len(values) - len(names)))
            lines.append(" | ".join(f"{n}: {v}" if n else v for v, n in pairs if v))
            continue
        lines.append(" | ".join(v for v in values if v))
    return "\n".join(line for line in lines if line)


def read(path):
    """Return [(sheet name, text)] with one line per row."""
    # data_only gives formula results instead of the formulas themselves.
    with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as book:
        return [(sheet.title, _sheet_text(sheet)) for sheet in book.worksheets]


def split_rows(sheet, text, size):
    """Group whole rows into chunks, each starting with the sheet name."""
    title = f"Sheet: {sheet}"
    room = size - len(title) - 1
    chunks, current, used = [], [], 0
    for line in text.split("\n"):
        # Only a row too long for a chunk of its own is ever cut.
        for piece in (line[i : i + room] for i in range(0, len(line), room)):
            if current and used + len(piece) + 1 > room:
                chunks.append("\n".join([title, *current]))
                current, used = [], 0
            current.append(piece)
            used += len(piece) + 1
    if current:
        chunks.append("\n".join([title, *current]))
    return chunks
