"""
Stage 2 input listing and input QC: the subject folders of the input, the folders --path_to_graph
matches (``*`` its only wildcard, BIDS volume ids through cortical_tiles' session_key) and their graphs as
graph items, the --sk_qc_path
file, the input_qc.tsv rows, the temporary subject-ID finders and the end status of the stage. Moved
from run_cortical_tiles.py, which no longer re-exports them.
"""

import csv
import glob
import os
from collections.abc import Callable, Sequence
from os.path import isdir, join
from pathlib import PurePath
from typing import NamedTuple

from cortical_tiles.brainvisa.utils.skip_list import session_key
from soma import aims

from champollion_pipeline.file_indexer.pipeline_checks import T1MRI_DIR, acquisition_names, natural_key
from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.run_cortical_tiles_graphs import GraphListing
from champollion_pipeline.utils.graph_item import GraphItem
from champollion_pipeline.utils.morphologist_qc import (
    REASON_INVALID_MORPHOLOGIST_QC,
    REASON_MORPHOLOGIST_FAILED,
    has_morphologist_failure,
    is_scan_failed,
    read_morphologist_qc,
    warn_absent_subjects,
)
from champollion_pipeline.utils.qc_report import REASON_SEPARATOR, read_qc_tsv, select_qc_row
from champollion_pipeline.utils.skeleton_qc import compute_skeleton_reasons, has_skeleton_reason, save_crop_qc
from champollion_pipeline.utils.subject_folders import list_morphologist_subjects
from champollion_pipeline.utils.subject_name import subject_name_problem

GRAPH_WILDCARD = "*"  # the only wildcard read in --path_to_graph
GRAPH_SIDES = ("L", "R")
SK_QC_TSV_MARK = ".tsv"  # as cortical_tiles: tab-separated when the path contains it, else comma-separated
REASON_MISSING_GRAPH_STEM = "missing_graph_"  # + side
REASON_NOT_IN_SK_QC = "not_in_sk_qc_file"
REASON_EXCLUDED_BY_SK_QC = "excluded_by_sk_qc"
REASON_NO_SUBJECT_FOLDER = "no_subject_folder"
REASON_INVALID_SK_QC = "invalid_sk_qc_file"
CROP_STATUS_PARTIAL = 3  # generate_sulcal_regions.py: some subjects skipped, at least one left


class CropQc(NamedTuple):
    """The crop_qc.tsv of a stage 2 run and whether an input_qc.tsv row holds a skeleton or Morphologist reason."""

    path: str  # crop_qc.tsv written by this run, "" when none
    is_partial: bool  # an input_qc.tsv row holds a skeleton reason or morphologist_failed


def find_subject_folder(row_id: str, folders: Sequence[str]) -> str | None:
    """The subject folder of an input_qc.tsv row id: itself, else the longest folder it starts with plus "_"."""
    if row_id in folders:
        return row_id
    owners = [folder for folder in folders if row_id.startswith(f"{folder}_")]
    return max(owners, key=len) if owners else None


def resolve_graph_paths(morpho_dir: str, path_to_graph: str, subject: str) -> list[str]:
    """Folders under ``<morpho_dir>/<subject>`` that path_to_graph matches.

    ``*`` is the only wildcard (other glob characters are literal); each match is
    returned relative to the subject folder. A subject id that is not a plain
    folder name, or a path leaving the subject folder, matches nothing.
    """
    if subject_name_problem(subject):
        return []
    subject_dir = join(morpho_dir, subject)
    pattern = GRAPH_WILDCARD.join(glob.escape(part) for part in path_to_graph.split(GRAPH_WILDCARD))
    rels = set()
    for match in glob.glob(join(glob.escape(subject_dir), pattern)):
        if not isdir(match):
            continue
        rel = os.path.relpath(match, subject_dir)
        if rel in (os.curdir, os.pardir) or rel.startswith(os.pardir + os.sep):
            continue
        rels.add(rel)
    return sorted(rels)


def glob_graph_items(input_abs: str, path_to_graph: str) -> list[GraphItem]:
    """One item per L*.arg or R*.arg file of the folders ``path_to_graph`` matches in each subject folder.

    Item path ``<subject>/<rel>/<name>`` in POSIX form, relative to ``input_abs``; attributes subject, hemisphere
    (the name's first letter) and labelling_set None. A folder that cannot be listed is skipped. Sorted by
    natural_key of the path: one natural order, not the text order of the wildcard. No file opened.
    """
    items = []
    for subject in list_input_subjects(input_abs):
        for rel in resolve_graph_paths(input_abs, path_to_graph, subject):
            folder = join(input_abs, subject, rel)
            try:
                names = sorted(os.listdir(folder))
            except OSError:
                continue
            for name in names:
                if name.endswith(".arg") and name[:1] in GRAPH_SIDES and os.path.isfile(join(folder, name)):
                    path = PurePath(subject, rel, name).as_posix()
                    items.append(GraphItem(path, {"subject": subject, "hemisphere": name[0], "labelling_set": None}))
    return sorted(items, key=lambda item: natural_key(item.path))


def list_skeleton_search_folders(
    input_abs: str, path_sk_with_hull: str, subject: str, is_bids: bool = False
) -> list[str]:
    """The ``<subject>/t1mri/<acquisition>`` folders the skeleton look-up of ``path_sk_with_hull`` reaches for the
    input_qc.tsv row ``subject``.

    When the value's first segment is the t1mri folder and a second one follows, the existing folders the
    first two segments match (``*`` the only wildcard, resolve_graph_paths' rule), each as
    ``<subject>/<rel>`` in POSIX form, sorted; else none. A BIDS subject folder row keeps every folder; any
    other row keeps the folders whose scan key is the row id (a classic row its own acquisition folder). No file
    opened.
    """
    first, _, rest = path_sk_with_hull.partition("/")
    acquisition = rest.partition("/")[0]
    if first != T1MRI_DIR or not acquisition:
        return []
    folder = find_subject_folder(subject, list_input_subjects(input_abs))
    if folder is None:
        return []
    rels = resolve_graph_paths(input_abs, f"{first}/{acquisition}", folder)
    if not (is_bids and folder == subject):  # a scan row, or any classic row: the folders of that scan only
        rels = [rel for rel in rels if scan_key(folder, join(input_abs, folder, rel, ""), is_bids) == subject]
    return sorted(f"{folder}/{PurePath(rel).as_posix()}" for rel in rels)


def resolve_bids_graph_paths(morpho_dir: str, path_to_graph: str, volume_id: str) -> list[str]:
    """Folders of resolve_graph_paths for the subject of a BIDS volume id whose session_key is that id.

    The subject is the id text before the first ``_``; cortical_tiles' session_key reads each folder
    path relative to the subject folder, so a root path holding ses/acq/run text does not count.
    """
    subject = volume_id.partition("_")[0]
    rels = resolve_graph_paths(morpho_dir, path_to_graph, subject)
    return [rel for rel in rels if session_key(subject, rel, True) == volume_id]


def list_input_subjects(input_dir: str) -> list[str]:
    """Sorted subject folder names of ``input_dir``, by the shared rule; none for a non-directory."""
    return list_morphologist_subjects(input_dir)


def fetch_sk_qc_ids(path: str) -> dict[str, int]:
    """Map each participant_id of a --sk_qc_path file to its qc.

    The file is read as cortical_tiles reads it: tab-separated when the path contains .tsv, else
    comma-separated. Raises OSError, ValueError or csv.Error on a file to refuse.
    """
    records = read_qc_tsv(path, delimiter="\t" if SK_QC_TSV_MARK in path else ",")
    sk_qc = {str(record["participant_id"]): int(record["qc"]) for record in records}
    if "" in sk_qc:
        raise ValueError(f"{path}: empty participant_id")
    return sk_qc


def has_hemisphere_graph(input_abs: str, path_to_graph: str, subject: str, side: str) -> bool:
    """True when a folder path_to_graph matches for ``subject`` holds a <side>*.arg file."""
    for graph_path in resolve_graph_paths(input_abs, path_to_graph, subject):
        pattern = join(glob.escape(join(input_abs, subject, graph_path)), f"{side}*.arg")
        if any(os.path.isfile(match) for match in glob.glob(pattern)):
            return True
    return False


def _has_folder_graph(input_abs: str, subject: str, rels: list[str], side: str) -> bool:
    """True when one of the folders ``rels`` of the subject folder ``subject`` holds a regular <side>*.arg file."""
    for rel in rels:
        pattern = join(glob.escape(join(input_abs, subject, rel)), f"{side}*.arg")
        if any(os.path.isfile(match) for match in sorted(glob.glob(pattern))):
            return True
    return False


def _group_scan_folders(input_abs: str, path_to_graph: str, subject: str, is_bids: bool) -> dict[str, list[str]]:
    """Scan key -> the folders path_to_graph matches in the subject folder ``subject`` that give that key (each
    folder path read with a trailing separator, so the classic key reads the folder itself)."""
    groups: dict[str, list[str]] = {}
    for rel in resolve_graph_paths(input_abs, path_to_graph, subject):
        groups.setdefault(scan_key(subject, join(input_abs, subject, rel, ""), is_bids), []).append(rel)
    return groups


def compute_sk_qc_reason(
    subject: str, sk_qc: dict[str, int] | None, is_refused: bool, subject_folder: str | None = None
) -> str | None:
    """Reason the --sk_qc_path file gives against the row ``subject``, None when it gives none.

    The file row is the one holding ``subject``, else the one holding ``subject_folder`` when given.
    """
    if is_refused:
        return REASON_INVALID_SK_QC
    if sk_qc is None:
        return None
    key = select_qc_row(subject, sk_qc, subject_folder)
    if key is None:
        return REASON_NOT_IN_SK_QC
    return REASON_EXCLUDED_BY_SK_QC if sk_qc[key] == 0 else None


def fetch_scan_graph_sides(
    input_abs: str, path_to_graph: str | None, subject: str, graphs: GraphListing | None, is_bids: bool
) -> dict[str, set[str]]:
    """Scan key -> the sides holding a graph, for the subject folder ``subject``; {} when it holds none.

    With ``graphs`` (no --path_to_graph), its entries of that folder; else the folders path_to_graph matches, grouped
    by scan key, a side counting when a folder of the group holds a <side>*.arg file. Both modes: outside BIDS mode a
    named t1mri acquisition folder gives the key <subject>_<acquisition>, else the key is the folder name.
    """
    if graphs is not None:
        return {
            key: {side for side in GRAPH_SIDES if graphs.graphs[key].get(side)}
            for key, owner in graphs.subjects.items()
            if owner == subject
        }
    if not any(has_hemisphere_graph(input_abs, path_to_graph or "", subject, side) for side in GRAPH_SIDES):
        return {}
    groups = _group_scan_folders(input_abs, path_to_graph or "", subject, is_bids)
    return {
        key: {side for side in GRAPH_SIDES if _has_folder_graph(input_abs, subject, rels, side)}
        for key, rels in groups.items()
    }


def compute_scan_crop_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The crop scan rows of ``rows``: the rows of the scans with at least one hemisphere graph, qc 0 rows included.

    The same dicts, cells and order. A no_subject_folder row (whatever reason follows it) and a folder missing the
    graph of every side give no row.
    """
    all_missing = {f"{REASON_MISSING_GRAPH_STEM}{side}" for side in GRAPH_SIDES}
    crop_rows = []
    for row in rows:
        parts = set(str(row["reason"]).split(REASON_SEPARATOR))
        if REASON_NO_SUBJECT_FOLDER not in parts and not all_missing <= parts:
            crop_rows.append(row)
    return crop_rows


def has_scan_id_sk_qc_row(rows: list[dict[str, object]], folders: Sequence[str], sk_qc: dict[str, int] | None) -> bool:
    """True when a --sk_qc_path id is the participant_id of a scan row (not a subject folder name)."""
    if sk_qc is None:
        return False
    return any(
        row_id in sk_qc and row_id != find_subject_folder(row_id, folders)
        for row_id in (str(row["participant_id"]) for row in rows if row["reason"] != REASON_NO_SUBJECT_FOLDER)
    )


def save_stage2_crop_qc(
    derivatives_dir: str, rows: list[dict[str, object]], input_abs: str, sk_qc_abs: str, is_bids: bool
) -> CropQc:
    """Write the crop_qc.tsv of the run when one is needed; return it and whether a row holds a skeleton reason or
    morphologist_failed.

    Outside BIDS mode, save_crop_qc of the rows, also written on a morphologist_failed row. In BIDS mode the file holds
    the crop scan rows (one per scan with a hemisphere graph, its qc included), and is also written on a
    morphologist_failed row, on a qc 0 crop scan row or when a scan row's own id is in the valid --sk_qc_path file
    (read again, silently).
    """
    has_failure = any(has_morphologist_failure(row) for row in rows)
    is_partial = has_failure or any(has_skeleton_reason(row) for row in rows)
    if not is_bids:
        return CropQc(save_crop_qc(derivatives_dir, rows, None, has_failure), is_partial)
    folders = list_input_subjects(input_abs)
    scan_rows = compute_scan_crop_rows(rows)
    is_forced = (
        has_failure
        or any(row["qc"] == 0 for row in scan_rows)
        or has_scan_id_sk_qc_row(rows, folders, _read_valid_sk_qc(sk_qc_abs))
    )
    return CropQc(save_crop_qc(derivatives_dir, rows, scan_rows, is_forced), is_partial)


def _read_valid_sk_qc(sk_qc_abs: str) -> dict[str, int] | None:
    """The --sk_qc_path ids of fetch_sk_qc_ids; None without a file or for a refused one (the runner logged it)."""
    if not sk_qc_abs:
        return None
    try:
        return fetch_sk_qc_ids(sk_qc_abs)
    except (OSError, ValueError, csv.Error):
        return None


def compute_end_status(status: int, is_partial: bool) -> int:
    """``status``, or CROP_STATUS_PARTIAL when a skeleton reason or morphologist_failed excluded a subject from a run
    that would return 0."""
    return CROP_STATUS_PARTIAL if is_partial and status == 0 else status


def fetch_input_qc_rows(  # noqa: PLR0913 - path_sk_with_hull and graphs optional, five-argument calls kept
    input_abs: str,
    path_to_graph: str | None,
    sk_qc: dict[str, int] | None,
    is_refused: bool,
    is_input_only: bool,
    path_sk_with_hull: str | None = None,
    graphs: GraphListing | None = None,
    is_bids: bool = False,
) -> list[dict[str, object]]:
    """input_qc.tsv rows: per input subject folder one row per scan key (sorted), else one folder-name row; then,
    unless ``is_input_only``, the file ids naming no folder and no row.

    Reasons in order: missing_graph_L, missing_graph_R, L then R skeleton (with path_sk_with_hull), the file reason.
    A scan has the graph of a side when ``graphs`` (graph discovery, no path_to_graph) lists one for its key, else
    when a folder of its key that ``path_to_graph`` matches holds a <side>*.arg file. In both modes the scan key is
    scan_key's (outside BIDS mode <subject>_<acquisition> for a named t1mri acquisition folder, else the folder name).
    A skeleton counts for a row only inside the row's scan folder (list_row_scan_folders), in both modes; the subject
    folder row of a folder with no graph reads every skeleton below the folder.
    """
    subjects = list_input_subjects(input_abs)
    rows: list[dict[str, object]] = []
    for subject in subjects:
        found = fetch_scan_graph_sides(input_abs, path_to_graph, subject, graphs, is_bids)
        scans = found or {subject: set()}
        for row_id in sorted(scans):
            reasons = [f"{REASON_MISSING_GRAPH_STEM}{side}" for side in GRAPH_SIDES if side not in scans[row_id]]
            if path_sk_with_hull is not None:
                is_kept = _fetch_row_skeleton_filter(input_abs, subject, row_id, is_bids) if found else None
                reasons += _compute_row_skeleton_reasons(input_abs, path_sk_with_hull, subject, is_kept)
            sk_qc_reason = compute_sk_qc_reason(row_id, sk_qc, is_refused, subject)
            if sk_qc_reason:
                reasons.append(sk_qc_reason)
            rows.append({"participant_id": row_id, "qc": 0 if reasons else 1, "reason": REASON_SEPARATOR.join(reasons)})
    if sk_qc is not None and not is_input_only:
        known = set(subjects) | {str(row["participant_id"]) for row in rows}
        rows.extend(
            {"participant_id": subject, "qc": 0, "reason": REASON_NO_SUBJECT_FOLDER}
            for subject in sorted(set(sk_qc) - known)
        )
    return rows


def apply_morphologist_qc(
    rows: list[dict[str, object]], input_abs: str, path_to_graph: str | None, graphs: GraphListing | None, is_bids: bool
) -> list[dict[str, object]]:
    """``rows``, edited in place, with the reason of the Morphologist QC file <input>/qc/qc.tsv appended last.

    No file: rows unchanged. A file to refuse (its ERROR record is the reader's): every row qc 0 with
    invalid_morphologist_qc_file. Else one WARNING per subject folder the file does not name, and each row but a
    no_subject_folder row with a scan read that the file marks as failed gets qc 0 with morphologist_failed.
    """
    qc = read_morphologist_qc(input_abs)
    if not qc.is_present:
        return rows
    if not qc.is_valid:
        for row in rows:
            _append_reason(row, REASON_INVALID_MORPHOLOGIST_QC)
        return rows
    folders = list_input_subjects(input_abs)
    warn_absent_subjects(qc, folders)
    for row in rows:
        if row["reason"] == REASON_NO_SUBJECT_FOLDER:
            continue
        subject, scans = _list_read_scans(
            input_abs, str(row["participant_id"]), folders, path_to_graph, graphs, is_bids
        )
        if any(is_scan_failed(qc, subject, scan) for scan in scans):
            _append_reason(row, REASON_MORPHOLOGIST_FAILED)
    return rows


def _append_reason(row: dict[str, object], reason: str) -> None:
    """Give ``row`` qc 0 and ``reason`` after the reasons it already holds."""
    parts = [part for part in str(row["reason"] or "").split(REASON_SEPARATOR) if part]
    row["qc"], row["reason"] = 0, REASON_SEPARATOR.join([*parts, reason])


def _list_read_scans(  # noqa: PLR0913 - the row, the input and the three graph look-up options
    input_abs: str,
    row_id: str,
    folders: Sequence[str],
    path_to_graph: str | None,
    graphs: GraphListing | None,
    is_bids: bool,
) -> tuple[str, list[str]]:
    """The subject folder of the row ``row_id`` and the texts of the scans stage 2 reads for it.

    BIDS mode: the row id after its subject folder name. Outside BIDS mode, with ``graphs``, the listed graph paths of
    the row's scan relative to its subject folder; else per side the first sorted ``<rel>/<name>`` of the <side>*.arg
    files of the folders path_to_graph matches whose scan key is the row id (the first match cortical_tiles' glob
    reads for that scan). No graph, no text.
    """
    subject = find_subject_folder(row_id, folders) or row_id
    if is_bids:
        return subject, [row_id[len(subject) :]]
    subject_dir = join(input_abs, subject)
    if graphs is not None:
        paths = [path for side_paths in graphs.graphs.get(row_id, {}).values() for path in side_paths]
        return subject, [os.path.relpath(join(input_abs, path), subject_dir) for path in paths]
    rels = [
        rel
        for rel in resolve_graph_paths(input_abs, path_to_graph or "", subject)
        if scan_key(subject, join(subject_dir, rel, ""), False) == row_id
    ]
    return subject, [scan for side in GRAPH_SIDES if (scan := _find_first_side_graph(subject_dir, rels, side))]


def _find_first_side_graph(subject_dir: str, rels: list[str], side: str) -> str | None:
    """The first, in sorted POSIX order, ``<rel>/<name>`` of the regular <side>*.arg files of the folders ``rels``."""
    found = [
        PurePath(rel, os.path.basename(match)).as_posix()
        for rel in rels
        for match in sorted(glob.glob(join(glob.escape(join(subject_dir, rel)), f"{side}*.arg")))
        if os.path.isfile(match)
    ]
    return min(found) if found else None


def list_row_scan_folders(input_abs: str, subject: str, row_id: str, is_bids: bool) -> list[str]:
    """The absolute scan folders of the input_qc.tsv row ``row_id`` of the subject folder ``subject``.

    Each ``<input_abs>/<subject>/t1mri/<acquisition>`` folder, in acquisition_names' order, whose scan key (the folder
    read with a trailing separator) is ``row_id``; several when several give that key. None gives the subject folder
    (no t1mri acquisition folder: a morphologist-cli or morphologist-bids subject folder). The input QC owner of the
    rule the pre-check applies: a skeleton counts for a scan only inside its scan folder. Folder names only, no file
    opened; O(acquisition folders).
    """
    subject_dir = join(input_abs, subject)
    acquisitions = (join(subject_dir, T1MRI_DIR, name) for name in acquisition_names(subject_dir))
    folders = [folder for folder in acquisitions if scan_key(subject, join(folder, ""), is_bids) == row_id]
    result = folders or [subject_dir]
    assert result and all(folder.startswith(subject_dir) for folder in result), "list_row_scan_folders post"
    return result


def _fetch_row_skeleton_filter(input_abs: str, subject: str, row_id: str, is_bids: bool) -> Callable[[str], bool]:
    """The ``is_kept`` of the row ``row_id``: a skeleton path counts only inside one of the row's scan folders
    (list_row_scan_folders, listed once) and, for a scan row (``row_id`` other than ``subject``), only when its scan
    key is ``row_id``. O(scan folders) per path."""
    prefixes = tuple(
        os.path.normpath(folder) + os.sep for folder in list_row_scan_folders(input_abs, subject, row_id, is_bids)
    )
    is_scan_row = row_id != subject

    def is_kept(path: str) -> bool:
        if not os.path.normpath(path).startswith(prefixes):
            return False
        return not is_scan_row or scan_key(subject, path, is_bids) == row_id

    return is_kept


def _compute_row_skeleton_reasons(
    input_abs: str, path_sk_with_hull: str, subject: str, is_kept: Callable[[str], bool] | None
) -> list[str]:
    """Skeleton reasons of a row of the subject folder ``subject``: the matches of ``path_sk_with_hull`` and the cli
    skeletons below the folder, counting only the files ``is_kept`` keeps (the row's scan folder filter; None, for the
    subject folder row of a folder with no graph, keeps every file)."""
    folders = resolve_graph_paths(input_abs, path_sk_with_hull, subject)
    return compute_skeleton_reasons(join(input_abs, subject), folders, aims.read, is_kept)


# TEMPORARY (DEF-CORTILES-BDRABCZUK-9C7D2B9265BC)
def find_dotted_ids(input_dir: str) -> list[str]:
    """Sorted input subject IDs (the list_input_subjects names) that contain a dot; none for a non-directory."""
    return [name for name in list_input_subjects(input_dir) if "." in name]
