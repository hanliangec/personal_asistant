"""Settings. Override any of them with an environment variable of the same name
prefixed with ASSISTANT_, e.g. ASSISTANT_CHAT_MODEL."""

import os
from pathlib import Path


def _get(name, default):
    value = os.environ.get(f"ASSISTANT_{name}")
    return default if value is None else type(default)(value)


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = _get("DB_PATH", ROOT / "data" / "assistant.db")
EVAL_PATH = _get("EVAL_PATH", ROOT / "data" / "eval.json")

CHAT_MODEL = _get("CHAT_MODEL", "qwen3.8:27b")
EMBED_MODEL = _get("EMBED_MODEL", "qwen3-embedding:0.6b")

# English averages about 4 characters per token, so this is about 500 tokens.
# Changing either value makes the next import re-index every file.
CHUNK_CHARS = _get("CHUNK_CHARS", 2000)
CHUNK_OVERLAP = _get("CHUNK_OVERLAP", 300)

# Most excerpts to give the chat model, and their total length. Together with
# HISTORY_CHARS this must leave room for the answer in NUM_CTX.
TOP_K = _get("TOP_K", 30)
EXCERPT_CHARS = _get("EXCERPT_CHARS", 24000)
# Passed to Ollama explicitly: a prompt over its default context is cut silently.
NUM_CTX = _get("NUM_CTX", 16384)
HISTORY_CHARS = _get("HISTORY_CHARS", 12000)
# Longest transcription of one screenshot, scanned page, or strip of a large image.
IMAGE_MAX_TOKENS = _get("IMAGE_MAX_TOKENS", 6000)
TEMPERATURE = _get("TEMPERATURE", 0.3)
