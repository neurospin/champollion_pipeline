"""The exact-name-first name rule and the --scan-choices table (participant_id, acquisition, graph_label, graph_folder).

match_names is the one rule the --session, --run and --analysis filters follow everywhere (select_graphs, the
pre-check, stage 2 and main.py's scan choice): a name equal to the filter text is selected alone, else the names the
text matches at their start (Python re.match). read_scan_choices and write_scan_choices read and write the
tab-separated file that names, per subject folder, the t1mri acquisition folders stage 2 keeps (one line per
acquisition folder; empty for a subject folder holding no t1mri folder), its labelling set (graph_label) and its graph
folders (graph_folder, relative to the subject folder; one line per folder). Standard library only.
"""

import csv
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

SCAN_CHOICES_COLUMNS = ("participant_id", "acquisition", "graph_label", "graph_folder")  # the columns written
REQUIRED_COLUMNS = ("participant_id", "acquisition")  # the columns a file must have
_DELIMITER = "\t"


@dataclass(frozen=True)
class ScanChoice:
    """The choices of one subject folder.

    acquisitions: its t1mri acquisition folders, file order, each once (empty: none named, a subject folder holding
    no t1mri folder); graph_label: its labelling set ("": none named); graph_folders: its graph folders relative to
    it, POSIX, file order, each once.
    """

    acquisitions: tuple[str, ...] = ()
    graph_label: str = ""
    graph_folders: tuple[str, ...] = ()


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


def read_scan_choices(path: str) -> dict[str, ScanChoice]:
    """Subject folder name -> its ScanChoice, in first-line order.

    The columns are found by name in the header line: participant_id and acquisition required, graph_label and
    graph_folder optional, other columns ignored; values are read without their surrounding spaces; an empty
    acquisition cell adds no name. Several lines of one participant_id agreeing on the graph_label merge their
    acquisition and graph_folder values (non-empty, each file order, each once). Raises ScanChoicesFileError naming
    path for an unreadable file, a missing header or column, an empty participant_id, two lines of one
    participant_id with different graph_label values, or lines of one participant_id with and without an
    acquisition.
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
        raise ScanChoicesFileError(f"{path}: no header line (columns {', '.join(REQUIRED_COLUMNS)})")
    for column in REQUIRED_COLUMNS:
        if column not in header:
            raise ScanChoicesFileError(f"{path}: the header line has no {column} column")
    choices: dict[str, ScanChoice] = {}
    for line_number, row in enumerate(rows, start=2):
        subject, acquisition, label, folder = ((row.get(column) or "").strip() for column in SCAN_CHOICES_COLUMNS)
        if not subject:
            raise ScanChoicesFileError(f"{path}, line {line_number}: empty participant_id")
        choices[subject] = _merged_line(path, line_number, subject, choices.get(subject), (acquisition, label, folder))
    assert all(choices), "scan-choices-table.read_scan_choices post: every key non-empty"
    assert all(all(choice.graph_folders) and all(choice.acquisitions) for choice in choices.values()), (
        "scan-choices-table.read_scan_choices post: every graph_folders and acquisitions value non-empty"
    )
    assert all(
        len(set(choice.graph_folders)) == len(choice.graph_folders)
        and len(set(choice.acquisitions)) == len(choice.acquisitions)
        for choice in choices.values()
    ), "scan-choices-table.read_scan_choices post: no name twice in one tuple"
    return choices


def _merged_line(
    path: str, line_number: int, subject: str, known: ScanChoice | None, cells: tuple[str, str, str]
) -> ScanChoice:
    """The ScanChoice of ``subject`` once the line ``cells`` (acquisition, graph_label, graph_folder) is read."""
    acquisition, label, folder = cells
    folders = (folder,) if folder else ()
    names = (acquisition,) if acquisition else ()
    if known is None:
        return ScanChoice(names, label, folders)
    if known.graph_label != label:
        raise ScanChoicesFileError(
            f"{path}, line {line_number}: {subject} has two graph labels, {known.graph_label!r} and {label!r}"
        )
    if bool(known.acquisitions) != bool(names):
        raise ScanChoicesFileError(f"{path}, line {line_number}: {subject} has lines with and without an acquisition")
    added_names = tuple(name for name in names if name not in known.acquisitions)
    added = tuple(name for name in folders if name not in known.graph_folders)
    return ScanChoice(known.acquisitions + added_names, label, known.graph_folders + added)


def write_scan_choices(path: str, choices: Mapping[str, ScanChoice]) -> None:
    """Write the header line of SCAN_CHOICES_COLUMNS, then the lines of each item of choices, in mapping order.

    Per acquisition folder (tuple order): one line per graph folder below ``t1mri/<acquisition>/``, else one line with
    an empty graph_folder cell; then one line per graph folder below none of them (first acquisition cell); a subject
    folder with neither acquisitions nor graph folders gets one line with empty cells. utf-8, newline "\\n"; an
    OSError reaches the caller.
    """
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=_DELIMITER, lineterminator="\n")
        writer.writerow(SCAN_CHOICES_COLUMNS)
        for subject, choice in choices.items():
            writer.writerows((subject, *cells) for cells in _choice_lines(choice))


def _choice_lines(choice: ScanChoice) -> list[tuple[str, str, str]]:
    """The (acquisition, graph_label, graph_folder) cells of the lines of one subject folder, in written order."""
    label = choice.graph_label
    lines = []
    placed: set[str] = set()
    for name in choice.acquisitions:
        below = [folder for folder in choice.graph_folders if folder.startswith(f"t1mri/{name}/")]
        placed.update(below)
        lines.extend((name, label, folder) for folder in below or ("",))
    first = choice.acquisitions[0] if choice.acquisitions else ""
    lines.extend((first, label, folder) for folder in choice.graph_folders if folder not in placed)
    return lines or [("", label, "")]


def find_wrong_acquisition_cells(
    choices: Mapping[str, ScanChoice], classic: Collection[str], held: Collection[str]
) -> list[str]:
    """One clause per subject folder of ``choices`` (mapping order) that ``held`` holds and whose acquisition cell is
    wrong: empty while it is in ``classic`` (holds a t1mri folder), or filled while it is not. [] when none; no I/O."""
    result = []
    for subject, choice in choices.items():
        if subject not in held:
            continue
        if subject in classic and not choice.acquisitions:
            result.append(f"{subject}: the acquisition cell is empty, but {subject} holds a t1mri folder")
        elif subject not in classic and choice.acquisitions:
            names = ", ".join(choice.acquisitions)
            result.append(f"{subject}: acquisition {names}, but {subject} holds no t1mri folder")
    assert len(result) <= len(choices), (
        "scan-choices-table.find_wrong_acquisition_cells post: len(result) <= len(choices)"
    )
    return result
