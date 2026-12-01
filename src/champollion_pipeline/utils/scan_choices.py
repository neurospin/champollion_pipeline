"""The exact-name-first name rule and the --scan-choices table (participant_id, acquisition).

match_names is the one rule the --session, --run and --analysis filters follow everywhere (select_graphs, the
pre-check, stage 2 and main.py's scan choice): a name equal to the filter text is selected alone, else the names the
text matches at their start (Python re.match). read_scan_choices and write_scan_choices read and write the
tab-separated file that names, per subject folder, the one t1mri acquisition folder stage 2 keeps.
Standard library only.
"""

import csv
import re
from collections.abc import Iterable, Mapping

SCAN_CHOICES_COLUMNS = ("participant_id", "acquisition")
_DELIMITER = "\t"


class ScanChoicesFileError(ValueError):
    """A --scan-choices file that cannot be read as a choices table; str(error) names the file and the fault."""


def match_names(text: str, names: Iterable[str]) -> frozenset[str]:
    """{text} when text is one of names; else the names re.match(text, name) accepts (anchored at the start).

    Raises ValueError when text is no valid regular expression. No I/O.
    """
    pool = frozenset(names)
    if text in pool:
        result = frozenset((text,))
    else:
        try:
            pattern = re.compile(text)
        except re.error as error:
            raise ValueError(f"{text!r} is not a valid regular expression: {error}") from error
        result = frozenset(name for name in pool if pattern.match(name))
    assert result <= pool, "scan-choices-table.match_names post: result <= set(names)"
    assert text not in pool or result == {text}, "scan-choices-table.match_names post: an equal name alone"
    return result


def read_scan_choices(path: str) -> dict[str, str]:
    """Subject folder name -> acquisition folder name, in file line order.

    The columns are found by name in the header line (other columns ignored); values are read without their
    surrounding spaces; a repeated identical line counts once. Raises ScanChoicesFileError naming path for an
    unreadable file, a missing header or column, an empty value, or two lines of one participant_id with different
    acquisitions.
    """
    try:
        with open(path, encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=_DELIMITER)
            header = [name.strip() for name in reader.fieldnames or ()]
            reader.fieldnames = header
            rows = list(reader)
    except (OSError, UnicodeDecodeError) as error:
        raise ScanChoicesFileError(f"{path}: cannot be read: {error}") from error
    if not header:
        raise ScanChoicesFileError(f"{path}: no header line (columns {', '.join(SCAN_CHOICES_COLUMNS)})")
    for column in SCAN_CHOICES_COLUMNS:
        if column not in header:
            raise ScanChoicesFileError(f"{path}: the header line has no {column} column")
    choices: dict[str, str] = {}
    for line_number, row in enumerate(rows, start=2):
        subject, acquisition = ((row.get(column) or "").strip() for column in SCAN_CHOICES_COLUMNS)
        if not subject or not acquisition:
            raise ScanChoicesFileError(f"{path}, line {line_number}: empty participant_id or acquisition")
        if choices.get(subject, acquisition) != acquisition:
            raise ScanChoicesFileError(
                f"{path}, line {line_number}: {subject} has two acquisitions, {choices[subject]} and {acquisition}"
            )
        choices[subject] = acquisition
    assert all(choices.values()) and all(choices), "scan-choices-table.read_scan_choices post: non-empty values"
    return choices


def write_scan_choices(path: str, choices: Mapping[str, str]) -> None:
    """Write the header line participant_id<TAB>acquisition, then one line per item of choices, in mapping order.

    utf-8, newline "\\n"; an OSError reaches the caller.
    """
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=_DELIMITER, lineterminator="\n")
        writer.writerow(SCAN_CHOICES_COLUMNS)
        writer.writerows(choices.items())
