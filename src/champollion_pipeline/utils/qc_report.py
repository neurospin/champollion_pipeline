#!/usr/bin/env python3
"""
Shared per-subject QC report: a tab-separated file with the columns
participant_id, qc (1 keep, 0 exclude), optional extra columns, then reason.
A per-run report (write_run_qc_tsv) has one row per check instead: check,
qc, reason.

Every NTUI QC step writes its report through write_qc_tsv and reads one back
through read_qc_tsv. The file stays readable by cortical_tiles --sk_qc_path
and prune_failed_subjects --qc. Standard library only: no toolchain import.
A per-subject file whose rows carry an acquisition column (stage 1 --bids, one
row per scan) may hold one participant_id several times; read_qc_tsv refuses it.
"""

import csv
import logging
import numbers
import os
import tempfile
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Protocol, TextIO

ID_COLUMN = "participant_id"
QC_COLUMN = "qc"
REASON_COLUMN = "reason"
CHECK_COLUMN = "check"
ACQUISITION_COLUMN = "acquisition"  # stage 1 --bids extra column: one row per scan
REASON_SEPARATOR = ";"
REASON_MISSING_CROP = "missing_crop"
REASON_SKIPPED = "skipped"
CROP_KIND_MASK = "mask"
CROP_SIDES = ("L", "R")
CROP_MASK_FOLDER = "mask"  # <crops_dir>/<region>/mask, the cortical_tiles cropping type
CROP_FILE_STEMS = {"foldlabel": "label"}  # kinds whose files carry another stem than the kind name
CROP_SUBJECT_COLUMN = "Subject"
_RESERVED = (ID_COLUMN, QC_COLUMN, REASON_COLUMN)
_MESSAGE_SPACES = str.maketrans(dict.fromkeys(("\n", "\r", "\t", REASON_SEPARATOR), " "))


class SkipRecord(Protocol):
    """One skip-list entry of a side, as a cortical_tiles SkipEntry gives it."""

    subject: str
    step: str
    exc_type: str
    message: str


def _qc_value(value: object) -> str | None:
    """Return "1" or "0" for a valid qc value, else None."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, numbers.Integral):
        return str(int(value)) if value in (0, 1) else None
    if isinstance(value, str) and value in ("0", "1"):
        return value
    return None


def _cell(value: object) -> str:
    """Text written for an extra or reason cell: "" for None."""
    return "" if value is None else str(value)


def _check_extra_columns(extra_columns: Sequence[str]) -> None:
    """Raise ValueError on a reserved or repeated extra column name."""
    seen = set()
    for name in extra_columns:
        if name in _RESERVED:
            raise ValueError(f"extra column {name!r} clashes with a fixed QC column")
        if name in seen:
            raise ValueError(f"extra column {name!r} is repeated")
        seen.add(name)


def _row_cells(
    index: int, row: Mapping[str, object], seen_keys: set[tuple[str, ...]], key_columns: Sequence[str]
) -> dict[str, object]:
    """Validate row ``index`` and return it with participant_id and qc as written text.

    A row repeats an earlier one when its participant_id and its ``key_columns`` cells, as written, are equal.
    """
    subject = row.get(ID_COLUMN)
    if subject is None or str(subject) == "":
        raise ValueError(f"row {index}: missing participant_id")
    subject = str(subject)
    key = (subject, *(_cell(row.get(name)) for name in key_columns))
    if key in seen_keys:
        raise ValueError(f"row {index} ({subject}): participant_id repeats an earlier row")
    seen_keys.add(key)
    if QC_COLUMN not in row:
        raise ValueError(f"row {index} ({subject}): missing qc")
    qc = _qc_value(row[QC_COLUMN])
    if qc is None:
        raise ValueError(f"row {index} ({subject}): qc must be 0 or 1, got {row[QC_COLUMN]!r}")
    return {**row, ID_COLUMN: subject, QC_COLUMN: qc}


def write_qc_tsv(
    path: str | os.PathLike,
    rows: Iterable[Mapping[str, object]],
    extra_columns: Sequence[str] = (),
) -> None:
    """Write one tab-separated row per subject, atomically.

    Every row is validated before the file system is touched; an invalid row
    raises ValueError naming its index and participant_id, and leaves any
    existing file at ``path`` unchanged. A participant_id may repeat only when ACQUISITION_COLUMN is an extra
    column and the acquisition cells differ (one row per scan).
    """
    extra_columns = tuple(extra_columns)
    _check_extra_columns(extra_columns)
    key_columns = (ACQUISITION_COLUMN,) if ACQUISITION_COLUMN in extra_columns else ()
    seen_keys: set[tuple[str, ...]] = set()
    checked = [_row_cells(i, row, seen_keys, key_columns) for i, row in enumerate(rows)]

    header = [ID_COLUMN, QC_COLUMN, *extra_columns, REASON_COLUMN]
    _write_atomic(
        path,
        header,
        (
            {
                ID_COLUMN: row[ID_COLUMN],
                QC_COLUMN: row[QC_COLUMN],
                **{name: _cell(row.get(name)) for name in (*extra_columns, REASON_COLUMN)},
            }
            for row in checked
        ),
    )


def write_run_qc_tsv(path: str | os.PathLike, rows: Iterable[Mapping[str, object]]) -> None:
    """Write one tab-separated row per check (check, qc, reason), atomically.

    Every row is validated before the file system is touched; a missing or
    repeated check name or a qc other than 0 or 1 raises ValueError naming the
    row index, and leaves any existing file at ``path`` unchanged.
    """
    checked = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        name = row.get(CHECK_COLUMN)
        if name is None or str(name) == "":
            raise ValueError(f"row {index}: missing check")
        name = str(name)
        if name in seen:
            raise ValueError(f"row {index} ({name}): check repeats an earlier row")
        seen.add(name)
        qc = _qc_value(row.get(QC_COLUMN))
        if qc is None:
            raise ValueError(f"row {index} ({name}): qc must be 0 or 1, got {row.get(QC_COLUMN)!r}")
        checked.append({CHECK_COLUMN: name, QC_COLUMN: qc, REASON_COLUMN: _cell(row.get(REASON_COLUMN))})
    _write_atomic(path, [CHECK_COLUMN, QC_COLUMN, REASON_COLUMN], checked)


class _LineFeedRows:
    """File-like front of ``handle``: each csv row keeps its quoting and ends in a line feed."""

    def __init__(self, handle: TextIO) -> None:
        self._handle = handle

    def write(self, line: str) -> int:
        """Write one csv row, its ``\\r\\n`` terminator turned into ``\\n``."""
        return self._handle.write(line.removesuffix("\r\n") + "\n")


def _write_atomic(path: str | os.PathLike, header: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    """Write ``rows`` under ``header`` to a temporary file, then move it onto ``path``."""
    directory = os.path.dirname(os.path.abspath(os.fspath(path)))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".qc_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                _LineFeedRows(handle),
                fieldnames=list(header),
                delimiter="\t",
                lineterminator="\r\n",
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def read_qc_tsv(path: str | os.PathLike, delimiter: str = "\t") -> list[dict[str, object]]:
    """Return one record per data row of a QC file, tab-separated unless ``delimiter`` says otherwise.

    ``delimiter`` exists for the comma-separated --sk_qc_path files cortical_tiles accepts.
    Values are the cell text, except qc which becomes int 0 or 1. A file
    without a reason column gets ``reason = ""`` on every record. Raises
    ValueError, message starting with the path, on a missing participant_id
    or qc column, a repeated participant_id or a qc cell other than 0 or 1.
    """
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        header = list(reader.fieldnames or [])
        for column in (ID_COLUMN, QC_COLUMN):
            if column not in header:
                raise ValueError(f"{path}: header has no {column} column")
        records = []
        seen_ids = set()
        for line in reader:
            record = {name: line.get(name) or "" for name in header}
            subject = record[ID_COLUMN]
            if subject in seen_ids:
                raise ValueError(f"{path}: participant_id {subject!r} repeats an earlier row")
            seen_ids.add(subject)
            qc = str(record[QC_COLUMN]).strip()
            if qc not in ("0", "1"):
                raise ValueError(f"{path}: qc of {subject!r} must be 0 or 1, got {record[QC_COLUMN]!r}")
            record[QC_COLUMN] = int(qc)
            record.setdefault(REASON_COLUMN, "")
            records.append(record)
    return records


def read_crop_subjects(path: str, is_bids: bool = False) -> set[str]:
    """Non-empty Subject cells of a crop subject CSV and, with ``is_bids``, also each cell cut to its participant_id.

    A BIDS scan row (participant_id the whole cell) and a subject folder row (the cut) are both listed by a cell.
    An absent or unreadable file, or one without a Subject column, gives the empty set.
    """
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            cells = [line.get(CROP_SUBJECT_COLUMN) for line in csv.DictReader(handle)]
    except (OSError, ValueError, csv.Error):
        return set()
    listed = {cell for cell in cells if cell}
    return listed | {compute_participant_id(cell, is_bids) for cell in listed}


def _list_crop_steps(
    crops_dir: str | os.PathLike, regions: Sequence[str], kinds: Sequence[str], is_bids: bool, sides: Sequence[str]
) -> list[tuple[str, bool, set[str] | None]]:
    """(reason, array usable, subjects of the CSV) by region, side, kind; the kind mask has no CSV, so None."""
    steps = []
    for region in regions:
        folder = os.path.join(crops_dir, region, CROP_MASK_FOLDER)
        for side in sides:
            for kind in kinds:
                stem = os.path.join(folder, side + CROP_FILE_STEMS.get(kind, kind))
                array = f"{stem}.npy"
                is_usable = os.path.isfile(array) and os.path.getsize(array) > 0
                listed = None if kind == CROP_KIND_MASK else read_crop_subjects(f"{stem}_subject.csv", is_bids)
                steps.append((f"{REASON_MISSING_CROP}:{kind}:{side}:{region}", is_usable, listed))
    return steps


def fetch_crop_qc_rows(  # noqa: PLR0913 - keyword-only sides, stage 2 positional call kept
    crops_dir: str | os.PathLike,
    regions: Sequence[str],
    kinds: Sequence[str],
    subjects: Iterable[str] | None = None,
    is_bids: bool = False,
    *,
    sides: Sequence[str] = CROP_SIDES,
) -> list[dict[str, object]]:
    """One QC row per subject over the crop files of ``kinds`` in <crops_dir>/<region>/mask, sorted by participant_id.

    The shared crop-completeness check: ``subjects`` None takes the subjects the subject CSVs name, so
    ``kinds`` holding mask alone gives no row. A subject gets a missing_crop reason for an unusable array
    or a CSV not listing it, on the hemisphere ``sides`` only. Read-only; an absent or unreadable file is a
    gap, never an exception.
    """
    return _build_crop_qc_rows(_list_crop_steps(crops_dir, regions, kinds, is_bids, sides), subjects, is_bids)


def _build_crop_qc_rows(
    steps: Sequence[tuple[str, bool, set[str] | None]], subjects: Iterable[str] | None, is_bids: bool = False
) -> list[dict[str, object]]:
    """One QC row per subject, sorted: the missing_crop reasons of ``steps`` in step order, each once.

    ``subjects`` None takes the subjects the subject CSVs of ``steps`` name, cut to the participant_id with ``is_bids``.
    """
    if subjects is None:
        listed_ids = set().union(*(listed for _, _, listed in steps if listed is not None))
        cohort = {compute_participant_id(name, is_bids) for name in listed_ids}
    else:
        cohort = set(subjects)
    rows = []
    for subject in sorted(cohort):
        reasons = [
            reason
            for reason, is_usable, listed in steps
            if not is_usable or (listed is not None and subject not in listed)
        ]
        rows.append(
            {
                ID_COLUMN: subject,
                QC_COLUMN: 0 if reasons else 1,
                REASON_COLUMN: REASON_SEPARATOR.join(dict.fromkeys(reasons)),
            }
        )
    return rows


def fetch_grouped_crop_qc_rows(
    groups: Sequence[tuple[str, str, Sequence[str]]],
    kinds: Sequence[str],
    subjects: Iterable[str] | None = None,
    is_bids: bool = False,
) -> list[dict[str, object]]:
    """One QC row per subject over the crop groups (crops_dir, side, regions), sorted by participant_id.

    The crop QC of fetch_crop_qc_rows over several crops folders, one hemisphere side each: ``subjects`` None
    takes the union of the subjects the subject CSVs of every group name. The missing_crop reasons follow the
    group order, then region and kind order inside a group, each reason once. Read-only; an absent or
    unreadable file is a gap, never an exception.
    """
    steps = [
        step
        for crops_dir, side, regions in groups
        for step in _list_crop_steps(crops_dir, regions, kinds, is_bids, (side,))
    ]
    result = _build_crop_qc_rows(steps, subjects, is_bids)
    assert all(row["qc"] in (0, 1) for row in result), (
        'crop_qc_groups.fetch_grouped_crop_qc_rows post: all(row["qc"] in (0, 1) for row in result)'
    )
    return result


def select_qc_row(scan_id: str, row_ids: Container[str], subject_folder: str | None = None) -> str | None:
    """The QC row id that judges scan_id: scan_id when it is in row_ids, else subject_folder when it is given and in
    row_ids, else None."""
    if scan_id in row_ids:
        return scan_id
    if subject_folder is not None and subject_folder in row_ids:
        return subject_folder
    return None


def compute_participant_id(key: str, is_bids: bool) -> str:
    """Participant_id of a subject key: with ``is_bids`` the text before the first underscore, else the whole key."""
    return key.partition("_")[0] if is_bids else key


def compute_skip_reason(side: str, entry: SkipRecord) -> str:
    """Reason skipped:<side>:<step>:<exc_type>:<message> of a skip-list entry of ``side``.

    A line break, tab or reason separator of the message becomes a space, so the reason stays one field of a cell.
    The message comes last and keeps its colons: ``split(":", 4)`` gives the fields back.
    """
    message = entry.message.translate(_MESSAGE_SPACES)
    return f"{REASON_SKIPPED}:{side}:{entry.step}:{entry.exc_type}:{message}"


def _is_missing_crop_of(reason: str, side: str) -> bool:
    """True for a missing_crop:<kind>:<side>:<region> reason of ``side``."""
    fields = reason.split(":", 3)
    return len(fields) == 4 and fields[0] == REASON_MISSING_CROP and fields[2] == side


def _index_skip_reasons(
    skips: Mapping[str, Iterable[SkipRecord]], is_bids: bool
) -> dict[tuple[str, str], dict[str, None]]:
    """Distinct skip reasons by (row id, side), in file order: the dict keys.

    Each entry is indexed by its whole subject and, with ``is_bids``, also by its participant_id: a BIDS scan row gets
    the entries of its own scan, a subject folder row those of all its scans.
    """
    index: dict[tuple[str, str], dict[str, None]] = {}
    for side, entries in skips.items():
        for entry in entries:
            for row_id in dict.fromkeys((entry.subject, compute_participant_id(entry.subject, is_bids))):
                index.setdefault((row_id, side), {})[compute_skip_reason(side, entry)] = None
    return index


def _replace_row_reasons(
    row: Mapping[str, object], index: Mapping[tuple[str, str], Mapping[str, None]]
) -> dict[str, object]:
    """A copy of ``row``: on each side with both, its skip reasons replace its missing_crop reasons."""
    cell = row.get(REASON_COLUMN)
    kept = str(cell).split(REASON_SEPARATOR) if cell else []
    added: list[str] = []
    for side in CROP_SIDES:
        side_reasons = index.get((str(row[ID_COLUMN]), side))
        if side_reasons and any(_is_missing_crop_of(reason, side) for reason in kept):
            kept = [reason for reason in kept if not _is_missing_crop_of(reason, side)]
            added.extend(side_reasons)
    if not added:
        return dict(row)
    return {**row, REASON_COLUMN: REASON_SEPARATOR.join([*kept, *added])}


def replace_missing_crop_reasons(
    rows: Iterable[Mapping[str, object]], skips: Mapping[str, Iterable[SkipRecord]], is_bids: bool = False
) -> list[dict[str, object]]:
    """New rows with the skip-list cause of a subject in place of its missing_crop reasons, side by side.

    ``skips`` maps a side to its entries in file order. A side with no entry of the subject, or no missing_crop
    reason in the row, stays as it is; qc, participant_id and row order never change. The cell holds the kept
    reasons, then the skip reasons, L before R. Pure: the caller reads the skip lists.
    """
    index = _index_skip_reasons(skips, is_bids)
    return [_replace_row_reasons(row, index) for row in rows]


def log_qc_exclusions(rows: Iterable[Mapping[str, object]], stage_logger: logging.Logger, step: str = "input") -> int:
    """Log one ERROR per qc 0 row on stage_logger, in the name of ``step``, and return how many rows have qc 0."""
    excluded = [row for row in rows if row[QC_COLUMN] == 0]
    for row in excluded:
        stage_logger.error(f"{step} QC excluded {row[ID_COLUMN]}: {row[REASON_COLUMN]}", stacklevel=2)
    return len(excluded)


log_input_qc_exclusions = log_qc_exclusions  # the name stage 3 imports


def summarise_qc(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Return subject, excluded and excluded-per-reason counts."""
    n_subjects = 0
    n_excluded = 0
    per_reason: dict[str, int] = {}
    for record in records:
        n_subjects += 1
        if int(record[QC_COLUMN]) != 0:
            continue
        n_excluded += 1
        reason = record.get(REASON_COLUMN)
        if reason:
            per_reason[reason] = per_reason.get(reason, 0) + 1
    return {"n_subjects": n_subjects, "n_excluded": n_excluded, "excluded_per_reason": per_reason}
