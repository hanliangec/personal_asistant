"""Calls to the local Ollama server."""

import time

import numpy as np
import ollama

from . import config

# What Ollama calls raise when the server is down or a model is missing.
ERRORS = (ConnectionError, ollama.ResponseError)

# Qwen3 embedding models expect an instruction on queries, but not on documents.
QUERY_PREFIX = (
    "Instruct: Given a question, retrieve passages from personal documents "
    "that answer it\nQuery: "
)


# Ollama opens local connections for every text it embeds. During long imports Windows
# can run out of them for a while: it frees closed ones after up to two minutes.
RETRY_WAITS = (2, 10, 30, 60, 60)


def _request_embeddings(texts):
    for wait in RETRY_WAITS:
        try:
            return ollama.embed(model=config.EMBED_MODEL, input=texts)
        except ollama.ResponseError as error:
            if "dial tcp" not in str(error):
                raise
        time.sleep(wait)
    return ollama.embed(model=config.EMBED_MODEL, input=texts)


def _embed(texts):
    response = _request_embeddings(texts)
    vectors = np.asarray(response.embeddings, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_documents(texts, batch=32):
    return np.vstack([_embed(texts[i : i + batch]) for i in range(0, len(texts), batch)])


def embed_query(question):
    return _embed([QUERY_PREFIX + question])[0]


def _options(**extra):
    return {"num_ctx": config.NUM_CTX, "temperature": config.TEMPERATURE, **extra}


def complete(messages):
    response = ollama.chat(
        model=config.CHAT_MODEL, messages=messages, think=False, options=_options(temperature=0)
    )
    return response.message.content.strip()


def ask_image(prompt, png, max_tokens):
    """Ask about one image. Raises ValueError if only this image is the problem."""
    try:
        response = ollama.chat(
            model=config.CHAT_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [png]}],
            think=False,
            options=_options(temperature=0, num_predict=max_tokens),
        )
    except ollama.ResponseError as error:
        if error.status_code == 404:  # The model isn't installed.
            raise
        raise ValueError(f"the model could not read this image: {error}") from error
    if response.done_reason == "length":
        raise ValueError("too much text, so the transcription was cut off")
    return response.message.content


def stream(messages):
    for part in ollama.chat(
        model=config.CHAT_MODEL, messages=messages, think=False, stream=True, options=_options()
    ):
        if part.message.content:
            yield part.message.content
