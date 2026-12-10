"""TSV and CSV readers of --from-db listing files, registered for .tsv and .csv at import.

Both readers open the file as UTF-8 (a byte-order mark is dropped), end a physical line at \\n, \\r\\n or \\r,
skip every line of whitespace alone, take the first non-blank line as the header and keep the other rows in file
order. Cells are returned verbatim; an empty field is the empty string.
"""

import csv
import re
from collections.abc import Iterator

from champollion_pipeline.selection.table_reader import ListingFileError, ListingTable, register_reader

_LINE_END = re.compile(r"\r\n|\r|\n")
_SPACE_RUN = re.compile(r" {2,}")


def _physical_lines(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield (line number from 1, content, terminator) for every physical line of text."""
    start = 0
    number = 0
    for match in _LINE_END.finditer(text):
        number += 1
        yield number, text[start : match.start()], match.group()
        start = match.end()
    if start < len(text):
        yield number + 1, text[start:], ""


def _non_blank_lines(name: str) -> list[tuple[int, str, str]]:
    """Return (line number, content, terminator) for each line of the file holding a non-whitespace character."""
    try:
        with open(name, encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as error:
        raise ListingFileError(f"{name}: cannot be read: {error}") from error
    return [line for line in _physical_lines(text) if line[1].strip()]


def read_tsv(path: str) -> ListingTable:
    """Read a .tsv listing file: tab-separated when its header holds a tab, else split on runs of two spaces."""
    lines = _non_blank_lines(path)
    if not lines:
        return ListingTable((), ())
    if "\t" in lines[0][1]:
        cells = [tuple(content.split("\t")) for _, content, _ in lines]
    else:
        cells = [tuple(_SPACE_RUN.split(content.strip(" "))) for _, content, _ in lines]
    return ListingTable(cells[0], tuple(cells[1:]))


def read_csv(path: str) -> ListingTable:
    """Read a .csv listing file with the csv module's excel dialect; a double-quoted field is one cell."""
    lines = _non_blank_lines(path)
    numbers = [number for number, _, _ in lines]
    reader = csv.reader(content + terminator for _, content, terminator in lines)
    try:
        cells = [tuple(row) for row in reader]
    except csv.Error as error:
        number = numbers[max(1, min(reader.line_num, len(numbers))) - 1]
        raise ListingFileError(f"{path}, line {number}: {error}") from error
    if not cells:
        return ListingTable((), ())
    return ListingTable(cells[0], tuple(cells[1:]))


register_reader(".tsv", read_tsv)
register_reader(".csv", read_csv)
