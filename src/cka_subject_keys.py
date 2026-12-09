"""Subject keys for run_cka: map each subject ID to the capture group of a regular expression.

Pure core of the CKA subject-key pairing (COMP-CKAKEY-BDRABCZUK-15C392671C32): pattern checks,
per-side keys, pairing of two sides, and the CSV edge functions (read the subject column, write
key-renamed copies and pairing.tsv). No logging, no exit: run_cka.py decides what a problem means.
"""

import csv
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

PAIRING_FILE = "pairing.tsv"
PAIRING_HEADER = ("key", "id_a", "id_b")
COPY_NAMES = ("subject_keys_a.csv", "subject_keys_b.csv")


class KeyPatternError(ValueError):
    """A subject-key regular expression that is invalid or does not hold exactly one capture group."""


class SubjectFileError(ValueError):
    """An embeddings CSV file whose subject column cannot be read; the message is the reason."""


def compile_key_pattern(text: str) -> re.Pattern[str]:
    """Compile ``text``; refuse an invalid expression or one without exactly one capture group."""
    try:
        pattern = re.compile(text)
    except re.error as err:
        raise KeyPatternError(f"invalid regular expression {text!r}: {err}") from err
    if pattern.groups != 1:
        raise KeyPatternError(f"{text!r} holds {pattern.groups} capture groups, not exactly one")
    return pattern


def find_subject_key(pattern: re.Pattern[str] | None, subject_id: str) -> str | None:
    """Key of ``subject_id``: the group text of the first match anywhere, the ID itself without a pattern."""
    if pattern is None:
        return subject_id
    match = pattern.search(subject_id)
    if match is None:
        return None
    return match.group(1)


@dataclass(frozen=True)
class SideKeys:
    """Subject keys of one side: valid ID -> key in file order, and every problem found."""

    keys: dict[str, str]
    blank_rows: tuple[int, ...] = ()
    unmatched: tuple[str, ...] = ()
    empty_key_ids: tuple[str, ...] = ()
    duplicates: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not (self.blank_rows or self.unmatched or self.empty_key_ids or self.duplicates)


def compute_side_keys(ids: Sequence[str], pattern: re.Pattern[str] | None) -> SideKeys:
    """Keys of the subject IDs of one side, with blank cells, unmatched IDs, empty keys and duplicates."""
    blank_rows: list[int] = []
    unmatched: list[str] = []
    empty_key_ids: list[str] = []
    ids_by_key: dict[str, list[str]] = {}
    for row, subject_id in enumerate(ids, start=1):
        if subject_id == "":
            blank_rows.append(row)
            continue
        key = find_subject_key(pattern, subject_id)
        if key is None:
            unmatched.append(subject_id)
        elif key == "":
            empty_key_ids.append(subject_id)
        else:
            ids_by_key.setdefault(key, []).append(subject_id)
    duplicates = {key: tuple(found) for key, found in sorted(ids_by_key.items()) if len(found) > 1}
    keys = {found[0]: key for key, found in ids_by_key.items() if len(found) == 1}
    return SideKeys(
        keys=keys,
        blank_rows=tuple(blank_rows),
        unmatched=tuple(unmatched),
        empty_key_ids=tuple(empty_key_ids),
        duplicates=duplicates,
    )


def describe_side_problems(side: SideKeys) -> list[str]:
    """One text per problem kind of ``side``, naming every row number, ID or key in it."""
    problems = []
    if side.blank_rows:
        problems.append(f"empty subject ID in data row(s) {', '.join(str(row) for row in side.blank_rows)}")
    if side.unmatched:
        problems.append(f"subject ID(s) not matched by the regular expression: {', '.join(side.unmatched)}")
    if side.empty_key_ids:
        problems.append(f"subject ID(s) with an empty subject key: {', '.join(side.empty_key_ids)}")
    for key, found in side.duplicates.items():
        problems.append(f"subject key {key} yielded by several rows: {', '.join(found)}")
    return problems


@dataclass(frozen=True)
class KeyPairing:
    """Shared keys as (key, id_a, id_b) rows in ascending key order, and the one-side counts."""

    rows: tuple[tuple[str, str, str], ...]
    only_a: int
    only_b: int

    @property
    def shared(self) -> int:
        return len(self.rows)


def compute_key_pairing(a: SideKeys, b: SideKeys) -> KeyPairing:
    """Pair two valid sides by subject key."""
    id_by_key_a = {key: subject_id for subject_id, key in a.keys.items()}
    id_by_key_b = {key: subject_id for subject_id, key in b.keys.items()}
    shared = sorted(set(id_by_key_a) & set(id_by_key_b))
    rows = tuple((key, id_by_key_a[key], id_by_key_b[key]) for key in shared)
    return KeyPairing(rows=rows, only_a=len(id_by_key_a) - len(rows), only_b=len(id_by_key_b) - len(rows))


def fetch_subject_ids(path: str, column: str) -> list[str]:
    """The ``column`` cells of the CSV file at ``path``, as text."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise SubjectFileError("empty file")
            if column not in header:
                raise SubjectFileError(f"no '{column}' column in the header")
            index = header.index(column)
            return [row[index] if index < len(row) else "" for row in reader]
    except (UnicodeDecodeError, csv.Error) as err:
        raise SubjectFileError(f"not UTF-8 CSV text: {err}") from err


def save_keyed_copy(src: str, dst: str, column: str, keys: Mapping[str, str]) -> None:
    """Copy the CSV file ``src`` to ``dst`` with each ``column`` cell replaced by its key."""
    with open(src, encoding="utf-8-sig", newline="") as source, open(dst, "w", encoding="utf-8", newline="") as target:
        reader = csv.reader(source)
        writer = csv.writer(target, lineterminator="\n")
        header = next(reader)
        index = header.index(column)
        writer.writerow(header)
        for row in reader:
            if index < len(row):
                row[index] = keys[row[index]]
            writer.writerow(row)


def save_pairing_tsv(path: str, pairing: KeyPairing) -> None:
    """Write ``pairing`` as a key / id_a / id_b TSV file."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for line in (PAIRING_HEADER, *pairing.rows):
            handle.write("\t".join(line) + "\n")
