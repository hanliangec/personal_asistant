import re
import zlib

import numpy as np
import pytest

from assistant import db, llm


def fake_embed(texts):
    """Bag-of-words vectors: texts sharing words are similar."""
    vectors = np.full((len(texts), 256), 1e-3, dtype=np.float32)
    for vector, text in zip(vectors, texts):
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(llm, "embed_documents", fake_embed)
    monkeypatch.setattr(llm, "embed_query", lambda q: fake_embed([q])[0])


@pytest.fixture
def conn():
    connection = db.connect(":memory:")
    yield connection
    connection.close()
