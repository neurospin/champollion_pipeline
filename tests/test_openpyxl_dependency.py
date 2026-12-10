"""The default pixi env ships openpyxl, enough to read a small xlsx."""

import openpyxl


def test_openpyxl_round_trips_a_tiny_xlsx(tmp_path):
    path = tmp_path / "selection.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["ID", "age"])
    sheet.append(["sub-01", 42])
    workbook.save(path)

    reread = openpyxl.load_workbook(path, read_only=True)
    rows = list(reread.active.iter_rows(values_only=True))
    reread.close()

    assert rows == [("ID", "age"), ("sub-01", 42)]
