"""--from-db listing files in TSV and CSV: header, string rows in file order, empty cells, blank lines, header only.

Also the extension letter case and the space-aligned .tsv listing (user answers 2026-12-09, Q-A and Q-B).

TASK-FROMDB-BDRABCZUK-1E30B7C22D66 (epic TASK-FROMDB-BDRABCZUK-7A0147DC1F53, stakeholder
REQ-FROMDB-BDRABCZUK-45AB70D03E37). User decision 2026-11-24 11:58, Q3: empty cells are empty strings, blank lines
are skipped, a header-only file is refused with "no rows".

- REQ-FROMDB-BDRABCZUK-C274BDE6577C (head REQ-FROMDB-BDRABCZUK-4E451C833534): a .tsv file, extension in any letter
  case, whose first line holds a tab gives the first line's tab-separated fields as the header and each later line's
  as one row of strings, in file order.
- REQ-FROMDB-BDRABCZUK-5F4662A282AD (head REQ-FROMDB-BDRABCZUK-FD9273F38837): the same for a .csv file, extension in
  any letter case, with comma-separated fields.
- REQ-FROMDB-BDRABCZUK-0D74E6E61F3E: a .tsv file whose first line holds no tab is split on runs of at least two spaces,
  the first line into the header and each later line into one row, in file order.
- REQ-FROMDB-BDRABCZUK-435C3A82D97F: in such a space-aligned file, the spaces before the first field or after the last
  field of a line give no cell.
- REQ-FROMDB-BDRABCZUK-54672A9F3C6F: a double-quoted CSV field is one cell, commas included.
- REQ-FROMDB-BDRABCZUK-A6A209649AE5: an empty field is an empty string.
- REQ-FROMDB-BDRABCZUK-FBE2901A240F: a line of whitespace alone gives no row.
- REQ-FROMDB-BDRABCZUK-28D179B2D0FC: a header line followed by no row is refused, naming the file and "no rows".

Synthetic listings only: the header shape of a study listing (participant_id, study_id, study, ses, run), made-up ids.
"""

import pytest

from champollion_pipeline.selection import ListingFileError, read_listing

HEADER = ("participant_id", "study_id", "study", "ses", "run")
ROWS = (
    ("900003", "ds900", "made_up_b", "2", "1"),
    ("900001", "ds900", "made_up_b", "1", "007"),
    ("900002", "ds901", "made_up_a", "1", "1"),
)
DELIMITERS = {".tsv": "\t", ".csv": ","}


def _write_listing(folder, suffix, lines):
    path = folder / f"listing{suffix}"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _lines(suffix, header, rows):
    delimiter = DELIMITERS[suffix]
    return [delimiter.join(header)] + [delimiter.join(row) for row in rows]


def test_tsv_listing_returns_header_and_string_rows_in_file_order(tmp_path):
    path = _write_listing(tmp_path, ".tsv", _lines(".tsv", HEADER, ROWS))

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == list(ROWS)
    assert all(isinstance(cell, str) for row in table.rows for cell in row)


def test_csv_listing_returns_header_and_string_rows_in_file_order(tmp_path):
    path = _write_listing(tmp_path, ".csv", _lines(".csv", HEADER, ROWS))

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == list(ROWS)
    assert all(isinstance(cell, str) for row in table.rows for cell in row)


def test_csv_double_quoted_field_is_one_cell(tmp_path):
    path = _write_listing(tmp_path, ".csv", [",".join(HEADER), '900001,ds900,"made_up, with comma",1,1'])

    table = read_listing(str(path))

    assert [tuple(row) for row in table.rows] == [("900001", "ds900", "made_up, with comma", "1", "1")]


@pytest.mark.parametrize("suffix", sorted(DELIMITERS))
def test_empty_field_is_an_empty_string(tmp_path, suffix):
    rows = (("900001", "ds900", "made_up_a", "", "1"), ("900002", "", "made_up_a", "1", ""))
    path = _write_listing(tmp_path, suffix, _lines(suffix, HEADER, rows))

    table = read_listing(str(path))

    assert [tuple(row) for row in table.rows] == list(rows)


@pytest.mark.parametrize("suffix", sorted(DELIMITERS))
def test_blank_line_gives_no_row(tmp_path, suffix):
    header_line, first, second = _lines(suffix, HEADER, ROWS[:2])
    path = _write_listing(tmp_path, suffix, [header_line, first, "", "   ", second, " \t ", ""])

    table = read_listing(str(path))

    assert [tuple(row) for row in table.rows] == list(ROWS[:2])


@pytest.mark.parametrize("suffix", sorted(DELIMITERS))
@pytest.mark.parametrize("trailing", [[], [""], ["  "]], ids=["no_blank_line", "empty_line", "spaces_line"])
def test_header_only_file_is_refused_with_no_rows(tmp_path, suffix, trailing):
    path = _write_listing(tmp_path, suffix, [DELIMITERS[suffix].join(HEADER), *trailing])

    with pytest.raises(ListingFileError) as refusal:
        read_listing(str(path))

    assert str(path) in str(refusal.value)
    assert "no rows" in str(refusal.value)


@pytest.mark.parametrize("suffix", [".TSV", ".Tsv"])
def test_tsv_extension_in_any_letter_case_is_read(tmp_path, suffix):
    path = _write_listing(tmp_path, suffix, _lines(".tsv", HEADER, ROWS))

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == list(ROWS)


@pytest.mark.parametrize("suffix", [".CSV", ".Csv"])
def test_csv_extension_in_any_letter_case_is_read(tmp_path, suffix):
    path = _write_listing(tmp_path, suffix, _lines(".csv", HEADER, ROWS))

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == list(ROWS)


def test_tab_header_keeps_runs_of_spaces_inside_a_cell(tmp_path):
    path = _write_listing(tmp_path, ".tsv", ["\t".join(HEADER), "900001\tds900\tmade_up  b\t1\t1"])

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == [("900001", "ds900", "made_up  b", "1", "1")]


# Shaped like a space-aligned study listing: columns padded with spaces, no tab, a blank line at the end of the file.
SPACE_ALIGNED_LISTING = (
    "participant_id  study_id  study      ses  run\n"
    "900012          ds902     made_up_c  1    1\n"
    "900010          ds902     made_up_c  2    001\n"
    "900011          ds903     made_up_d  1    2\n"
    "\n"
)


def test_space_aligned_tsv_splits_on_runs_of_at_least_two_spaces(tmp_path):
    path = tmp_path / "listing.tsv"
    path.write_text(SPACE_ALIGNED_LISTING, encoding="utf-8")

    table = read_listing(str(path))

    assert tuple(table.header) == HEADER
    assert [tuple(row) for row in table.rows] == [
        ("900012", "ds902", "made_up_c", "1", "1"),
        ("900010", "ds902", "made_up_c", "2", "001"),
        ("900011", "ds903", "made_up_d", "1", "2"),
    ]


def test_space_aligned_single_space_stays_inside_a_cell(tmp_path):
    path = _write_listing(tmp_path, ".tsv", ["participant_id  study    ses", "900001          made up  1"])

    table = read_listing(str(path))

    assert tuple(table.header) == ("participant_id", "study", "ses")
    assert [tuple(row) for row in table.rows] == [("900001", "made up", "1")]


def test_space_aligned_line_end_spaces_give_no_cell(tmp_path):
    path = _write_listing(tmp_path, ".tsv", ["  participant_id  ses   ", "  900001          1     "])

    table = read_listing(str(path))

    assert tuple(table.header) == ("participant_id", "ses")
    assert [tuple(row) for row in table.rows] == [("900001", "1")]
