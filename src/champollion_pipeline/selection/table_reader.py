"""Selection table port: read a --from-db listing file into a header and rows of strings.

Registry pattern: one TableReader per listing-file extension, registered by its module at import
(``champollion_pipeline.selection.delimited`` for .tsv and .csv). The package uses the standard library only,
writes nothing and does not log: it raises ListingFileError, and its callers log.
"""

import os
from typing import NamedTuple, Protocol

ACCEPTED_EXTENSIONS: tuple[str, ...] = (".tsv", ".csv", ".db", ".sqlite", ".xlsx")


class ListingFileError(ValueError):
    """A listing file that cannot be read as a selection table; the message starts with the file path."""


class ListingTable(NamedTuple):
    """The header and the rows of a listing file, every cell a string, rows in file order."""

    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


class TableReader(Protocol):
    """Read the listing file at path into its header and every non-blank row; raise ListingFileError."""

    def __call__(self, path: str) -> ListingTable: ...


_READERS: dict[str, TableReader] = {}


def register_reader(extension: str, reader: TableReader) -> None:
    """Register reader for extension, a member of ACCEPTED_EXTENSIONS that has no reader yet.

    Raises ValueError (a programming error) for any other extension or a second reader of one extension.
    """
    if extension not in ACCEPTED_EXTENSIONS:
        raise ValueError(f"{extension!r} is not an accepted listing extension: {', '.join(ACCEPTED_EXTENSIONS)}")
    if extension in _READERS:
        raise ValueError(f"a reader is already registered for {extension} listing files")
    _READERS[extension] = reader


def read_listing(path: str | os.PathLike[str]) -> ListingTable:
    """Return the header and the rows of the listing file at path, read by the reader of its extension.

    The extension is matched ignoring letter case. Raises ListingFileError, its message starting with the path,
    for a file of another format, a format with no reader yet, an unreadable file or a file with no rows.
    """
    name = os.fspath(path)
    lowered = name.lower()
    extension = next((member for member in ACCEPTED_EXTENSIONS if lowered.endswith(member)), None)
    if extension is None:
        raise ListingFileError(f"{name}: not a listing file; accepted extensions: {', '.join(ACCEPTED_EXTENSIONS)}")
    reader = _READERS.get(extension)
    if reader is None:
        raise ListingFileError(f"{name}: no reader for {extension} listing files in this version")
    table = reader(name)
    if not table.rows:
        raise ListingFileError(f"{name}: no rows")
    return table
