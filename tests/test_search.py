from assistant.ingest import ingest
from assistant.search import label, merge, search


def test_merge_rewards_agreement():
    assert merge([1, 2, 3], [4, 2, 5])[0] == 2


def test_relevant_document_ranks_first(conn, tmp_path):
    (tmp_path / "lease.txt").write_text("The apartment lease ends on 30 June.")
    (tmp_path / "recipe.txt").write_text("Bake the bread for forty minutes.")
    (tmp_path / "car.txt").write_text("Invoice AB-1234 for the car repair.")
    ingest(conn, tmp_path)
    assert label(search(conn, "When does my lease end?")[0]) == "lease.txt"
    assert label(search(conn, "AB-1234")[0]) == "car.txt"


def test_punctuation_and_operators_are_safe(conn, tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    ingest(conn, tmp_path)
    for question in ['"', "a AND (", "NEAR* -x:", "???", "it's"]:
        search(conn, question)


def test_empty_database(conn):
    assert search(conn, "anything") == []
