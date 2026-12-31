"""Read emails from .mbox files, such as a Gmail export from Google Takeout."""

import mimetypes
import re
from dataclasses import dataclass, field
from email import message_from_bytes, policy
from email.utils import parseaddr
from html.parser import HTMLParser

from . import config

SUFFIXES = {".mbox"}
LEFT_OUT_LABELS = {"spam", "trash"}

# The line before each email, like "From 123@xxx Mon Jan 01 09:30:00 +0000 2024".
# Requiring the time and year keeps sentences starting with "From" out.
_SEPARATOR = re.compile(rb"From .*\d\d:\d\d.*\d{4}\s*$")
# Newsletters pad their preview text with these.
_INVISIBLE = dict.fromkeys(map(ord, "\x00\u00ad\u034f\u200b\u200c\u200d\u2060\ufeff"))
_LONG_URL = re.compile(r"https?://\S{100,}")

_HIDDEN_TAGS = {"script", "style", "title"}
_BLOCK_TAGS = {
    "address", "article", "blockquote", "br", "dd", "div", "dl", "dt", "footer", "form",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "ol", "p", "pre", "section",
    "table", "tr", "ul",
}  # fmt: skip


@dataclass
class Email:
    subject: str
    sender: str
    to: str
    date: str
    body: str
    left_out: bool  # In Spam or Trash.
    parts: list = field(default_factory=list, repr=False)  # Attached files, still encoded.

    @property
    def header(self):
        fields = [("Email", self.subject), ("From", self.sender), ("To", self.to)]
        fields.append(("Date", self.date))
        # Mass emails can list hundreds of recipients.
        return "\n".join(f"{name}: {value[:200]}" for name, value in fields if value)

    @property
    def text(self):
        return f"{self.header}\n\n{self.body}".strip()

    @property
    def title(self):
        name, address = parseaddr(self.sender)
        parts = [f'"{self.subject[:100]}"', f"from {name or address or 'unknown sender'}"]
        return " ".join(parts) + (f", {self.date[:10]}" if self.date else "")


    def attachments(self):
        """Yield (file name, content), including images placed inside the text."""
        for part in self.parts:
            yield _file_name(part), part.get_payload(decode=True) or b""


def read(path):
    """Yield (raw email, bytes read so far) one at a time: exports can be many GB."""
    with open(path, "rb") as file:
        lines, position = None, 0
        for line in file:
            if line.startswith(b"From ") and _SEPARATOR.match(line):
                if lines:
                    yield b"".join(lines), position
                lines = []
            elif lines is not None:
                lines.append(line)
            elif line.strip():
                raise ValueError("this is not an mbox file")
            position += len(line)
        if lines:
            yield b"".join(lines), position


class _TextFromHtml(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], None

    def handle_starttag(self, tag, attrs):
        if tag in _HIDDEN_TAGS:
            self.hidden = tag
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def _html_to_text(html):
    parser = _TextFromHtml()
    parser.feed(html)
    parser.close()
    return "".join(parser.parts)


def _clean(text):
    text = _LONG_URL.sub("[link]", text.translate(_INVISIBLE))
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    # Wrongly encoded emails leave characters that can't be stored as UTF-8.
    return text.encode("utf-8", "replace").decode("utf-8")


def _header(message, name):
    try:
        return " ".join(_clean(str(message[name] or "")).split())
    except Exception:  # The standard library fails in many ways on malformed headers.
        return ""


def _date(message):
    try:
        return message["Date"].datetime.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""


def _content(part):
    try:
        return part.get_content()
    except (LookupError, UnicodeError):  # Unknown or wrong character set.
        return (part.get_payload(decode=True) or b"").decode("utf-8", "replace")


def _body(part):
    if part.is_multipart():
        texts = [text for p in part.iter_parts() if (text := _body(p))]
        # Alternatives are the same text in several formats, plain text first.
        if part.get_content_type() == "multipart/alternative":
            return texts[0] if texts else ""
        return "\n\n".join(texts)
    if part.get_content_disposition() == "attachment" or part.get_filename():
        return ""
    if part.get_content_type() == "text/plain":
        return _clean(_content(part))
    if part.get_content_type() == "text/html":
        return _clean(_html_to_text(_content(part)))
    return ""


def _is_file(part):
    if part.is_multipart():
        return False
    if part.get_content_disposition() == "attachment" or part.get_filename():
        return True
    return part.get_content_maintype() in ("image", "application")


def _file_name(part):
    name = _clean(part.get_filename() or "") or "unnamed"
    # Some programs leave out the extension, which decides how a file is read.
    if not re.search(r"\.\w{1,8}$", name):
        name += mimetypes.guess_extension(part.get_content_type()) or ""
    return name


def parse(raw):
    message = message_from_bytes(raw, policy=policy.default)
    body = _body(message)
    names = [
        _clean(part.get_filename() or "")
        for part in message.walk()
        if part.get_content_disposition() == "attachment"
    ]
    if any(names):
        body += "\n\nAttachments: " + ", ".join(name for name in names if name)
    labels = {label.strip().lower() for label in _header(message, "X-Gmail-Labels").split(",")}
    return Email(
        subject=_header(message, "Subject") or "(no subject)",
        sender=_header(message, "From"),
        to=_header(message, "To"),
        date=_date(message),
        body=body.strip(),
        left_out=bool(labels & LEFT_OUT_LABELS),
        parts=[part for part in message.walk() if _is_file(part)],
    )


def chunks(email, split):
    """Split the body, starting each chunk with who wrote it, when and about what."""
    header = email.header
    size = max(config.CHUNK_CHARS - len(header) - 2, config.CHUNK_CHARS // 2)
    overlap = min(config.CHUNK_OVERLAP, size // 4)
    return [f"{header}\n\n{piece}" for piece in split(email.body, size, overlap)] or [header]
