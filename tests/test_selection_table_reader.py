"""--from-db listing file dispatch by extension: a file of another format is refused.

TASK-FROMDB-BDRABCZUK-1E30B7C22D66 (epic TASK-FROMDB-BDRABCZUK-7A0147DC1F53). User decision 2026-11-23 (1): the
accepted formats are TSV, CSV, SQLite (.db, .sqlite) and Excel (.xlsx), no other.

- REQ-FROMDB-BDRABCZUK-0CB27494FA0D (head REQ-FROMDB-BDRABCZUK-075911AD1A47): a listing file whose name ends, ignoring
  letter case, in none of .tsv, .csv, .db, .sqlite and .xlsx is refused with a message naming the file path and those
  five extensions (user answer 2026-12-09, Q-B: .TSV, .Csv and .XLSX are accepted).

Synthetic listings only, made-up ids.
"""

import pytest

from champollion_pipeline.selection import ListingFileError, read_listing

ACCEPTED_EXTENSIONS = (".tsv", ".csv", ".db", ".sqlite", ".xlsx")


@pytest.mark.parametrize(
    "name", ["listing.txt", "listing.TXT", "listing.json", "listing.tsv.bak", "listing.Tsvx", "listing"]
)
def test_other_extension_is_refused_naming_file_and_accepted_extensions(tmp_path, name):
    path = tmp_path / name
    path.write_text("participant_id\tses\n900001\t1\n", encoding="utf-8")

    with pytest.raises(ListingFileError) as refusal:
        read_listing(str(path))

    message = str(refusal.value)
    assert str(path) in message
    for extension in ACCEPTED_EXTENSIONS:
        assert extension in message


@pytest.mark.parametrize(
    ("name", "content"),
    [("listing.TSV", "participant_id\tses\n900001\t1\n"), ("listing.Csv", "participant_id,ses\n900001,1\n")],
)
def test_accepted_extension_in_other_letter_case_is_not_refused(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    table = read_listing(str(path))

    assert tuple(table.header) == ("participant_id", "ses")
    assert [tuple(row) for row in table.rows] == [("900001", "1")]
