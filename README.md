# Personal assistant

Ask questions about your own documents. Files are stored and searched in SQLite,
and answers come from a Qwen model in Ollama. Everything runs on this PC.

## Setup

Needs Python 3.11+ and [Ollama](https://ollama.com) running.

```powershell
ollama pull qwen3.8:27b
ollama pull qwen3-embedding:0.6b
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Use

```powershell
assistant ingest C:\path\to\documents   # PDF, Word, Excel, email, Markdown, text
assistant ingest C:\path\to\pictures --images   # also read screenshots
assistant search "insurance renewal"    # matching passages only, no chat model
assistant chat                          # chat in the terminal
assistant web                           # chat in the browser
```

Run `ingest` again whenever files change: unchanged files are skipped and edited
ones replaced. Add `--prune` to forget files you have deleted.

Screenshots (.png, .jpg, .webp, .bmp) and scanned PDF pages are read by the same
local Qwen model that answers questions. Scanned pages are always read; images in
a folder only with `--images`. Photos without text and text that isn't in English
are left out. Every result is remembered, so you can stop with Ctrl+C and run the
same command later to continue. Use the terminal for long imports, because
clicking around the web page interrupts them. The model can misread small text,
so check the original when an exact number matters.

Excel (.xlsx, .xlsm) sheets are imported row by row, using the last formula results Excel
saved. They suit lookups. Don't rely on the chat for totals or counts across a
sheet, because it only sees the best-matching rows.

Gmail exports (.mbox) from [Google Takeout](https://takeout.google.com) are imported
email by email; unzip the download first. Emails in Spam or Trash are left out, and an
email found in several exports is stored once. Attached PDF, Word,
Excel, Markdown and text files are read too, and images with `--images`. A file attached
to several emails is stored once, under the first of them. A large mailbox can take a while: stop
with Ctrl+C and run the same command later to continue. Keep the .mbox file, or don't
use `--prune` on its folder, because pruning forgets the emails and attachments
of a deleted file.

## Tune it on your own questions

Copy `eval.example.json` to `data/eval.json` and write about 15 real questions,
each with the name of the file that answers it, or `null` if none does.

```powershell
assistant eval             # was the right document found, and at what rank?
assistant eval --answers   # also print each answer, to check by eye
```

Then adjust `CHUNK_CHARS`, `CHUNK_OVERLAP`, `TOP_K` or `EXCERPT_CHARS` in `assistant/config.py` and
compare. After changing the chunk settings or embedding model, run `ingest` again.

## Good to know

- `data/` holds the database, including the full text of your documents and your
  chats, unencrypted. Git ignores it.
- The web page is only reachable from this PC.

## Tests

`pytest` runs without Ollama.
