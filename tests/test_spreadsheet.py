import datetime
import sqlite3

import openpyxl
import pytest

from assistant import db, spreadsheet
from assistant.ingest import ingest
from assistant.search import label, search


@pytest.fixture
def make(tmp_path):
    def build(**sheets):
        book = openpyxl.Workbook()
        book.remove(book.active)
        for name, rows in sheets.items():
            sheet = book.create_sheet(name)
            for row in rows:
                sheet.append(row)
        path = tmp_path / "book.xlsx"
        book.save(path)
        return path

    return build


def test_rows_carry_column_names_and_skip_blanks(make):
    path = make(
        Purchases=[
            ["My purchases"],
            [],
            ["Item", "Price", "Bought", "Note"],
            ["Dishwasher", 649.5, datetime.datetime(2025, 3, 2), None],
            ["Lamp", 0.1 + 0.2, None, "two\nlines"],
        ]
    )
    assert spreadsheet.read(path) == [
        (
            "Purchases",
            "My purchases\nItem | Price | Bought | Note\n"
            "Item: Dishwasher | Price: 649.5 | Bought: 2025-03-02\n"
            "Item: Lamp | Price: 0.3 | Note: two lines",
        )
    ]


def test_name_value_sheet_is_not_given_a_header(make):
    path = make(Info=[["Name", "Sam"], ["Phone", "555-0142"]])
    assert spreadsheet.read(path) == [("Info", "Name | Sam\nPhone | 555-0142")]


def test_percentages(make):
    path = make(A=[["Rate", 0.045]])
    book = openpyxl.load_workbook(path)
    book["A"]["B1"].number_format = "0.0%"
    book.save(path)
    assert spreadsheet.read(path) == [("A", "Rate | 4.5%")]


def test_split_rows_keeps_rows_whole_and_within_size():
    lines = [f"Item: thing{i} | Price: {i}" for i in range(200)]
    chunks = spreadsheet.split_rows("Stock", "\n".join(lines), 300)
    assert all(len(c) <= 300 and c.startswith("Sheet: Stock\n") for c in chunks)
    assert [line for c in chunks for line in c.split("\n")[1:]] == lines
    assert all(len(c) <= 300 for c in spreadsheet.split_rows("S", "x" * 1000, 300))


def test_import_all_sheets_and_label_source(conn, make):
    path = make(
        **{"2024": [["Boiler", "serviced"]], "Empty": [], "Cars": [["Tyres", "replaced"]]}
    )
    assert ingest(conn, path).added == [path]
    assert label(search(conn, "boiler")[0]) == "book.xlsx, sheet 2024"
    assert label(search(conn, "tyres")[0]) == "book.xlsx, sheet Cars"
    path.rename(path.with_name("moved.xlsx"))  # fails on Windows if left open


def test_database_from_before_excel_support_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA.replace("    sheet TEXT,\n", ""))
    old.close()
    for _ in range(2):
        conn = db.connect(path)
        assert "sheet" in [r["name"] for r in conn.execute("PRAGMA table_info(chunks)")]
        conn.close()


def test_sources_saved_before_excel_support_still_have_labels():
    assert label({"path": "a.pdf", "page": 2, "text": ""}) == "a.pdf, page 2"
