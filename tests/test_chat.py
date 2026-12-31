import pytest

from assistant import chat, config, db, evaluate, llm
from assistant.ingest import ingest


@pytest.fixture
def sent(conn, tmp_path, monkeypatch):
    """Import one document and record what is sent to the chat model."""
    (tmp_path / "lease.txt").write_text("The lease ends on 30 June.")
    ingest(conn, tmp_path)
    calls = []

    def stream(messages):
        calls.append(messages)
        yield from ["It ends on ", "30 June [1]."]

    monkeypatch.setattr(llm, "stream", stream)
    monkeypatch.setattr(llm, "complete", lambda messages: "When does the lease end?")
    return calls


def test_reply_includes_excerpts_and_is_saved(conn, sent):
    reply = chat.Reply(conn, None, "When does the lease end?")
    assert "".join(reply) == "It ends on 30 June [1]."
    assert "[1] lease.txt\nThe lease ends on 30 June." in sent[0][-1]["content"]
    saved = db.get_messages(conn, reply.conversation_id)
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert saved[1]["sources"] == reply.sources


def test_follow_up_sends_history_without_old_citations(conn, sent):
    first = chat.Reply(conn, None, "When does the lease end?")
    list(first)
    second = chat.Reply(conn, first.conversation_id, "And after that?")
    list(second)
    assert second.conversation_id == first.conversation_id
    assert [m["content"] for m in sent[1][1:3]] == [
        "When does the lease end?",
        "It ends on 30 June.",
    ]


def test_interrupted_reply_is_not_saved(conn, sent):
    parts = iter(chat.Reply(conn, None, "When?"))
    next(parts)
    parts.close()
    assert db.list_conversations(conn) == []


def test_history_keeps_newest_exchanges_within_budget(monkeypatch):
    monkeypatch.setattr(config, "HISTORY_CHARS", 25)
    messages = [
        {"role": role, "content": f"{role[0]}{n}".ljust(10)}
        for n in (1, 2)
        for role in ("user", "assistant")
    ]
    assert [m["content"].strip() for m in chat._history(messages)] == ["u2", "a2"]


def test_cited_handles_grouped_numbers():
    sources = [{"path": str(n)} for n in range(1, 5)]
    assert [n for n, _ in chat.cited("a [1, 3] b [4] c [9]", sources)] == [1, 3, 4]


def test_eval_counts_hits_and_saves_nothing(conn, sent):
    cases = [
        {"question": "When does the lease end?", "source": "lease.txt"},
        {"question": "Lease?", "source": "other.txt"},
        {"question": "Blood type?", "source": None},
    ]
    assert evaluate.run(conn, cases, answers=True) == (1, 2)
    assert db.list_conversations(conn) == []
