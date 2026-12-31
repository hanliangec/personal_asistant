import pytest
from PIL import Image, ImageDraw

from assistant import config, images, llm
from assistant.ingest import ingest, summarize
from assistant.search import label, search


def picture(size=(400, 300), rows=(100,)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for y in rows:
        for x in range(10, size[0] - 10, 20):
            draw.rectangle((x, y, x + 10, y + 20), fill="black")
    return image


@pytest.fixture
def model(monkeypatch):
    """Stand-in vision model. Set .look and .text; .calls counts the images sent."""

    class Model:
        look, text, calls = "TEXT\nA phone bill.", "Total due $42 zebra", 0

    def ask(prompt, png, max_tokens):
        Model.calls += 1
        reply = Model.look if prompt == images.LOOK else Model.text
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm, "ask_image", ask)
    return Model


def test_images_in_a_folder_are_opt_in(conn, tmp_path, model):
    picture().save(tmp_path / "bill.png")
    report = ingest(conn, tmp_path)
    assert (len(report.images_off), model.calls) == (1, 0)
    assert any("1 images not read" in line for line in summarize(report))

    assert len(ingest(conn, tmp_path, read_images=True).added) == 1
    result = search(conn, "zebra")[0]
    assert label(result) == "bill.png"
    assert "A phone bill." in result["text"]
    # Once imported it is no longer reported as left out.
    assert ingest(conn, tmp_path).images_off == []


def test_directly_chosen_image_is_read(conn, tmp_path, model):
    picture().save(tmp_path / "bill.jpg")
    assert len(ingest(conn, tmp_path / "bill.jpg").added) == 1


@pytest.mark.parametrize("kind", ["NO_TEXT", "NOT_ENGLISH"])
def test_photos_and_other_languages_are_left_out_and_remembered(conn, tmp_path, model, kind):
    model.look = f"{kind}\nA beach."
    picture().save(tmp_path / "a.png")
    for _ in range(2):
        report = ingest(conn, tmp_path, read_images=True)
        assert len(getattr(report, kind.lower())) == 1
    assert model.calls == 1
    assert search(conn, "beach") == []


def test_text_is_reused_when_moved_or_reindexed(conn, tmp_path, model, monkeypatch):
    path = tmp_path / "a.png"
    picture().save(path)
    ingest(conn, path)
    calls = model.calls
    path = path.rename(tmp_path / "b.png")
    assert len(ingest(conn, path).added) == 1
    monkeypatch.setattr(config, "CHUNK_CHARS", 1000)
    assert len(ingest(conn, path).updated) == 1
    assert model.calls == calls


def test_bad_images_do_not_stop_the_import(conn, tmp_path, model):
    (tmp_path / "a.png").write_bytes(b"not an image")
    picture().save(tmp_path / "b.png")
    report = ingest(conn, tmp_path, read_images=True)
    assert (len(report.failed), len(report.added)) == (1, 1)


def test_cut_off_text_is_a_failure_and_tried_again(conn, tmp_path, model):
    picture().save(tmp_path / "a.png")
    model.text = ValueError("cut off")
    assert len(ingest(conn, tmp_path, read_images=True).failed) == 1
    model.text = "fine now"
    assert len(ingest(conn, tmp_path, read_images=True).added) == 1


def test_ollama_down_stops_the_import(conn, tmp_path, model):
    picture().save(tmp_path / "a.png")
    model.look = ConnectionError("down")
    with pytest.raises(ConnectionError):
        ingest(conn, tmp_path, read_images=True)


def test_blank_and_tiny_images_skip_the_model(model):
    assert images.transcribe(Image.new("RGB", (500, 500), "navy"))[0] == images.NO_TEXT
    assert images.transcribe(picture((30, 30), [5]))[0] == images.NO_TEXT
    assert model.calls == 0


def test_large_images_are_cut_between_lines():
    lines = range(20, 5950, 50)
    pieces = images.strips(picture((1000, 6000), lines))
    assert len(pieces) > 1
    assert sum(p.height for p in pieces) == 6000
    assert all(p.width * p.height <= images.MAX_PIXELS for p in pieces)
    tops = [sum(p.height for p in pieces[:i]) for i in range(1, len(pieces))]
    assert not any(y < top <= y + 20 for top in tops for y in lines)


def test_transparent_images_get_a_white_background(tmp_path):
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(tmp_path / "a.png")
    assert images.load(tmp_path / "a.png").getpixel((5, 5)) == (255, 255, 255)


def test_scanned_pdf_pages_are_read(conn, tmp_path, model):
    path = tmp_path / "scan.pdf"
    blank = Image.new("RGB", (400, 300), "white")
    picture().save(path, save_all=True, append_images=[blank, picture()])
    notes = []
    report = ingest(conn, path, progress=lambda n, total, p, note: notes.append(note))
    assert len(report.added) == 1
    assert {label(r) for r in search(conn, "zebra")} == {"scan.pdf, page 1", "scan.pdf, page 3"}
    assert "checking page 3 of 3" in notes
    path.unlink()  # fails on Windows if left open


def test_one_bad_page_keeps_the_others(conn, tmp_path, model, monkeypatch):
    path = tmp_path / "scan.pdf"
    picture().save(path, save_all=True, append_images=[picture(rows=[50])])
    replies = iter(["TEXT\nx", "page one zebra", "gibberish"])
    monkeypatch.setattr(llm, "ask_image", lambda *a, **k: next(replies))
    report = ingest(conn, path)
    assert len(report.added) == 1
    assert "page 2" in report.partial[0][1]
