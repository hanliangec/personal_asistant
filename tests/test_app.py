from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import assistant
from assistant import config, picker

APP = Path(assistant.__file__).with_name("app.py")


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    return AppTest.from_file(str(APP), default_timeout=30).run()


@pytest.fixture
def files(tmp_path):
    folder = tmp_path / "my documents"
    folder.mkdir()
    paths = [folder / name for name in ("a.txt", "b.txt", "c.txt")]
    for path in paths:
        path.write_text(f"hello from {path.name}")
    return paths


def test_chosen_folder_is_imported(app, files, monkeypatch):
    monkeypatch.setattr(picker, "choose_folder", lambda: [str(files[0].parent)])
    click(app, "Choose folder...")
    click(app, "Import")
    assert any("3 added" in t.value for t in app.text)


def test_only_chosen_files_are_imported(app, files, monkeypatch):
    chosen = [str(p) for p in files[:2]]
    monkeypatch.setattr(picker, "choose_files", lambda: chosen)
    click(app, "Choose files...")
    assert app.text_area[0].value.splitlines() == chosen

    # Cancelling keeps the earlier choice.
    monkeypatch.setattr(picker, "choose_files", lambda: [])
    click(app, "Choose files...")
    assert app.text_area[0].value.splitlines() == chosen

    click(app, "Import")
    assert any("2 added" in t.value for t in app.text)


def test_missing_path_does_not_stop_the_others(app, files):
    app.text_area[0].set_value(f'C:/no/such/file.txt\n"{files[0]}"')
    click(app, "Import")
    assert len(app.error) == 1
    assert any("1 added" in t.value for t in app.text)
