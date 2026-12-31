from types import SimpleNamespace

import ollama
import pytest

from assistant import llm


def failing(monkeypatch, message, times):
    calls, waits = [], []

    def embed(model, input):
        calls.append(input)
        if len(calls) <= times:
            raise ollama.ResponseError(message, 400)
        return SimpleNamespace(embeddings=[[3.0, 4.0]])

    monkeypatch.setattr(ollama, "embed", embed)
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    return calls, waits


def test_embedding_waits_when_connections_run_out(monkeypatch):
    calls, waits = failing(monkeypatch, "dial tcp 127.0.0.1:1: bind: lacked buffer space", 2)
    assert llm._embed(["a"]).tolist() == [pytest.approx([0.6, 0.8])]
    assert (len(calls), waits) == (3, [2, 10])


def test_other_embedding_errors_are_not_retried(monkeypatch):
    calls, waits = failing(monkeypatch, "invalid input", 1)
    with pytest.raises(ollama.ResponseError):
        llm._embed(["a"])
    assert (len(calls), waits) == (1, [])
