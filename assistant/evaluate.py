"""Measure search quality against questions whose source document is known."""

import json
from pathlib import Path

from .chat import Reply
from .search import search


def load(path):
    """Read [{"question": ..., "source": file name, or null if unanswerable}]."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    for case in cases:
        if "question" not in case or "source" not in case:
            raise ValueError(f"Each entry needs a question and a source: {case}")
    return cases


def rank_of(results, source):
    """Position of the first result from the source document, or None."""
    for rank, result in enumerate(results, start=1):
        name = result.get("attachment") or Path(result["path"]).name
        if name.lower() == source.lower():
            return rank
    return None


def run(conn, cases, answers=False):
    found = total = 0
    for case in cases:
        question, source = case["question"], case["source"]
        if source:
            total += 1
            rank = rank_of(search(conn, question), source)
            found += rank is not None
            print(f"{f'rank {rank}' if rank else 'MISSED':8} {question}  ({source})")
        else:
            print(f"{'no source':8} {question}")
        if answers:
            print(f"    {''.join(Reply(conn, None, question).stream())}\n")
    if total:
        print(f"\nCorrect document found for {found} of {total} questions")
    return found, total
