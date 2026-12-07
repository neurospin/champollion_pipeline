"""
Row builders of the labelling QC TSV: the scan-row and graph-discovery functions, no command line.

generate_labelling_qc.py holds the GenerateLabellingQC command line and re-exports these names.

TASK-SCANKEY-BDRABCZUK-AC9CE6984FFB / COMP-LABELLING-QC.
"""

import csv
import glob
import os
import os.path
import posixpath
from collections.abc import Callable, Iterable, Mapping, Sequence

from champollion_pipeline.file_indexer.graph_plan import GraphPlan, compute_graph_plan, get_graph_label
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer, natural_key
from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.run_cortical_tiles_graphs import graph_filters
from champollion_pipeline.utils.lib import LABELLING_SESSION_CANDIDATES
from champollion_pipeline.utils.scan_choices import read_scan_choices
from champollion_pipeline.utils.subject_folders import list_morphologist_subjects

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIDES = ("L", "R")
QC_COLUMNS = ("participant_id", "qc", "labelled_L", "labelled_R", "reason")
GRAPH_WILDCARD = "*"

REASON_AMBIGUOUS_BIDS_PATH = "ambiguous_bids_path"
REASON_NO_SESSION_DIR = "no_session_dir"
REASON_EMPTY_SESSION_DIR = "empty_session_dir"
REASON_MISSING_BOTH = "missing_both"
REASON_MISSING_L = "missing_L"
REASON_MISSING_R = "missing_R"
REASON_OK = ""

# Sentinel returned by find_graph_dir when a BIDS glob yields more than one match.
GRAPH_DIR_AMBIGUOUS = object()


# ---------------------------------------------------------------------------
# Module-level functions (picklable for joblib worker processes)
# ---------------------------------------------------------------------------


def fetch_subject_names(subjects_dir: str) -> list:
    """Return the subject folders of subjects_dir in ascending order, by the shared subject-folder rule."""
    return list_morphologist_subjects(subjects_dir)


def discover_graph_folder(
    subject_dir: str, path_filter: Callable[[str], bool] | None = None
) -> tuple[str | None, dict[str, set[str]]]:
    """Return the graph folder of a subject found by graph discovery, and the sides each labelling set holds there.

    The folder is the one holding the first labelled graph in natural path order, else the first graph; the sides
    map labelling-set name to the hemispheres ("L", "R") graphs exist for in that folder. (None, {}) when the
    subject has no graph.
    ``path_filter`` given: only the graphs whose path (relative to subject_dir) it accepts count; None keeps all.

    Raises:
        LooseGraphError: a graph sits directly in subject_dir and its name does not start with sub-.
    """
    items = FileIndexStageIndexer("").discover_graphs(subject_dir)
    if path_filter is not None:
        items = [item for item in items if path_filter(item.path)]
    if not items:
        return None, {}

    def folder_of(item) -> str:
        folder = posixpath.dirname(item.path)
        return posixpath.dirname(folder) if item.attributes["labelling_set"] else folder

    labelled = [item for item in items if item.attributes["labelling_set"]]
    graph_folder = folder_of((labelled or items)[0])
    sides: dict[str, set[str]] = {}
    for item in labelled:
        if folder_of(item) == graph_folder and item.attributes["hemisphere"]:
            sides.setdefault(item.attributes["labelling_set"], set()).add(item.attributes["hemisphere"])
    return os.path.join(subject_dir, *graph_folder.split("/")) if graph_folder else subject_dir, sides


def find_graph_dir(subject_dir: str, path_to_graph: str | None, is_bids: bool):
    """Return the resolved graph directory for a subject.

    path_to_graph None: the graph folder found by graph discovery below subject_dir (None when no graph).

    Given, classic layout (or BIDS without '*'): returns os.path.join(subject_dir, path_to_graph)
    without checking existence.

    Given, BIDS layout with '*': globs for matching directories under subject_dir.
    Returns the single match, None (0 matches), or GRAPH_DIR_AMBIGUOUS (>1 match).
    """
    if path_to_graph is None:
        return discover_graph_folder(subject_dir)[0]
    if is_bids and GRAPH_WILDCARD in path_to_graph:
        pattern = os.path.join(glob.escape(subject_dir), path_to_graph)
        matches = sorted(d for d in glob.glob(pattern) if os.path.isdir(d))
        if len(matches) == 1:
            return matches[0]
        if len(matches) == 0:
            return None
        return GRAPH_DIR_AMBIGUOUS
    return os.path.join(subject_dir, path_to_graph)


def make_graph_filename(side: str, subject: str, labelling_session: str) -> str:
    """Return the expected labelled graph filename for one hemisphere.

    Pattern: <S><subject>_<session>.arg
    """
    return f"{side}{subject}_{labelling_session}.arg"


def compute_reason(has_session_dir: bool, is_session_empty: bool, labelled: dict) -> str:
    """Return the first applicable reason code (pure function).

    Precedence:
      no_session_dir → empty_session_dir → missing_both → missing_L → missing_R → "".
    """
    if not has_session_dir:
        return REASON_NO_SESSION_DIR
    if is_session_empty:
        return REASON_EMPTY_SESSION_DIR
    has_l = labelled.get("L", False)
    has_r = labelled.get("R", False)
    if not has_l and not has_r:
        return REASON_MISSING_BOTH
    if not has_l:
        return REASON_MISSING_L
    if not has_r:
        return REASON_MISSING_R
    return REASON_OK


def find_session(graph_dir: str, sessions: tuple[str, ...]) -> str | None:
    """First of sessions whose folder exists under graph_dir (an empty folder counts), or None."""
    for session in sessions:
        if os.path.isdir(os.path.join(graph_dir, session)):
            return session
    return None


def fetch_subject_row(  # noqa: PLR0913 - path_filter keyword-only, the five positional inputs kept
    subjects_dir: str,
    subject: str,
    path_to_graph: str | None,
    sessions: tuple[str, ...],
    is_bids: bool,
    *,
    path_filter: Callable[[str], bool] | None = None,
) -> dict:
    """Build one TSV row for a subject; all dict values are strings.

    path_to_graph None: the graph folder and the labelled hemispheres come from graph discovery, restricted by
    path_filter when given (ignored with a path_to_graph).
    """
    subject_dir = os.path.join(subjects_dir, subject)
    discovered_sides = None
    if path_to_graph is None:
        graph_dir, discovered_sides = discover_graph_folder(subject_dir, path_filter=path_filter)
    else:
        graph_dir = find_graph_dir(subject_dir, path_to_graph, is_bids)

    # BIDS glob returned more than one match — ambiguous path.
    if graph_dir is GRAPH_DIR_AMBIGUOUS:
        return {
            "participant_id": subject,
            "qc": "0",
            "labelled_L": "False",
            "labelled_R": "False",
            "reason": REASON_AMBIGUOUS_BIDS_PATH,
        }

    # No graph dir resolved (0 BIDS glob matches).
    if graph_dir is None:
        return {
            "participant_id": subject,
            "qc": "0",
            "labelled_L": "False",
            "labelled_R": "False",
            "reason": REASON_NO_SESSION_DIR,
        }

    labelling_session = find_session(graph_dir, sessions)

    if labelling_session is None:
        return {
            "participant_id": subject,
            "qc": "0",
            "labelled_L": "False",
            "labelled_R": "False",
            "reason": REASON_NO_SESSION_DIR,
        }

    session_dir = os.path.join(graph_dir, labelling_session)
    entries = os.listdir(session_dir)
    is_session_empty = len(entries) == 0

    if discovered_sides is None:
        labelled = {
            side: os.path.isfile(os.path.join(session_dir, make_graph_filename(side, subject, labelling_session)))
            for side in SIDES
        }
    else:
        labelled = {side: side in discovered_sides.get(labelling_session, ()) for side in SIDES}

    reason = compute_reason(has_session_dir=True, is_session_empty=is_session_empty, labelled=labelled)

    # Architecture: labelled_S is False for both sides when reason is one of the first three.
    if reason in (REASON_AMBIGUOUS_BIDS_PATH, REASON_NO_SESSION_DIR, REASON_EMPTY_SESSION_DIR):
        labelled = {"L": False, "R": False}

    qc = "1" if (labelled.get("L", False) and labelled.get("R", False)) else "0"

    return {
        "participant_id": subject,
        "qc": qc,
        "labelled_L": str(labelled.get("L", False)),
        "labelled_R": str(labelled.get("R", False)),
        "reason": reason,
    }


def make_scan_path_filter(volume_id: str, folder: str, bids: bool) -> Callable[[str], bool]:
    """Predicate keeping the graph paths of one scan: those whose scan key is the fused volume id.

    The predicate takes a graph path, POSIX, relative to the subject folder ``folder`` (the file path graph
    discovery returns) and keeps it when its scan key is ``volume_id``, so each scan reads its own graphs; in both
    modes (outside BIDS mode a subject folder whose graphs lie in default_acquisition keeps them all).
    """

    def is_scan_path(rel: str) -> bool:
        return scan_key(folder, rel, bids) == volume_id

    return is_scan_path


def compute_selected_plan(  # noqa: PLR0913 - keyword-only run options beside the two positional inputs
    input_abs: str,
    labels: Sequence[str] | None,
    *,
    bids: bool,
    session: str = "",
    run: str = "",
    analysis: str = "",
    scan_choices: str = "",
) -> GraphPlan:
    """The graph plan run_cortical_tiles.py selects below ``input_abs`` under the same options."""
    return compute_graph_plan(
        input_abs,
        labels or [],
        FileIndexStageIndexer("").select_graphs,
        bids=bids,
        filters=graph_filters(session, run, analysis),
        choices=read_scan_choices(scan_choices) if scan_choices else {},
    )


def check_loose_graphs(input_abs: str, subjects: Iterable[str]) -> None:
    """Raise LooseGraphError for a graph directly in a non-sub- subject folder of ``subjects``."""
    indexer = FileIndexStageIndexer("")
    for subject in sorted(subjects):
        indexer.discover_graphs(os.path.join(input_abs, subject))


def find_kept_session(pools: Mapping[str, list[str]]) -> str | None:
    """Name of the first folder, in natural order, holding a labelled graph of ``pools``; None when none is labelled."""
    folders = {
        os.path.dirname(path) for side in SIDES for path in pools.get(side, []) if get_graph_label(path) is not None
    }
    if not folders:
        return None
    return os.path.basename(min(folders, key=natural_key))


def fetch_scan_row(  # noqa: PLR0913 - keyword-only options beside the four positional inputs
    subjects_dir: str,
    subject: str,
    key: str,
    pools: Mapping[str, list[str]],
    *,
    explicit: str | None = None,
    bids: bool = False,
) -> dict[str, str]:
    """Build the TSV row of one selected scan from the graphs stage 2 selects for it; all values are strings."""
    if explicit is not None:
        path_filter = make_scan_path_filter(key, subject, bids)
        row = fetch_subject_row(subjects_dir, subject, None, (explicit,), False, path_filter=path_filter)
        result = {**row, "participant_id": key}
    else:
        result = _compute_pool_row(key, pools)
    assert result["participant_id"] == key, 'COMP-LABELLING-QC.fetch_scan_row post: result["participant_id"] == key'
    assert result["qc"] in ("0", "1"), 'COMP-LABELLING-QC.fetch_scan_row post: result["qc"] in ("0", "1")'
    assert tuple(result) == QC_COLUMNS, "COMP-LABELLING-QC.fetch_scan_row post: keys == QC_COLUMNS"
    return result


def _compute_pool_row(key: str, pools: Mapping[str, list[str]]) -> dict[str, str]:
    """Row of a scan from its side pools: each side labelled when its selected graphs are labelled."""
    labelled = {side: any(get_graph_label(path) is not None for path in pools.get(side, [])) for side in SIDES}
    if any(labelled.values()):
        reason = compute_reason(has_session_dir=True, is_session_empty=False, labelled=labelled)
    else:
        paths = [path for side in SIDES for path in pools.get(side, [])]
        graph_dir = os.path.dirname(min(paths, key=natural_key))
        session = find_session(graph_dir, LABELLING_SESSION_CANDIDATES)
        if session is None:
            reason = REASON_NO_SESSION_DIR
        elif not sorted(os.listdir(os.path.join(graph_dir, session))):
            reason = REASON_EMPTY_SESSION_DIR
        else:
            reason = REASON_MISSING_BOTH
    if reason in (REASON_NO_SESSION_DIR, REASON_EMPTY_SESSION_DIR):
        labelled = {"L": False, "R": False}
    return {
        "participant_id": key,
        "qc": "1" if labelled["L"] and labelled["R"] else "0",
        "labelled_L": str(labelled["L"]),
        "labelled_R": str(labelled["R"]),
        "reason": reason,
    }


def save_qc_tsv(rows: list, output_path: str) -> None:
    """Write rows as a tab-separated file at output_path.

    Parent directories are created as needed. The file uses a newline terminator
    of '\\n' so the output is byte-identical across platforms.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QC_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
