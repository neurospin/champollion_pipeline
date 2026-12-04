#!/usr/bin/env python3
"""
Walk a Morphologist subjects directory and write a labelling QC TSV.

Reports, per scan that run_cortical_tiles.py selects (per subject with --path_to_graph), whether the
labelled graphs that cortical_tiles' remove_ventricle needs (both hemispheres) exist.

TASK-199 / COMP-LABELLING-QC.
"""

import csv
import glob
import logging
import os
import os.path
import posixpath
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime

from champollion_utils.script_builder import ScriptBuilder
from joblib import Parallel, delayed

from champollion_pipeline.derivatives_layout import compute_run_log_path
from champollion_pipeline.file_indexer.graph_plan import GraphPlan, compute_graph_plan, get_graph_label
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer, natural_key
from champollion_pipeline.file_indexer.scan_id import scan_key
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.run_cortical_tiles_graphs import (
    GRAPH_FILTER_HELP,
    GRAPH_LABEL_HELP,
    SCAN_CHOICES_HELP,
    SESSION_EXTRA,
    GraphListing,
    compute_several_sets_message,
    graph_filters,
)
from champollion_pipeline.utils.lib import (
    LABELLING_SESSION_CANDIDATES,
    ExplicitLabellingSession,
    labelling_session_candidates,
)
from champollion_pipeline.utils.scan_choices import read_scan_choices
from champollion_pipeline.utils.subject_folders import list_morphologist_subjects

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LABELLING_SESSION_DEFAULT = LABELLING_SESSION_CANDIDATES[0]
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


# ---------------------------------------------------------------------------
# CLI class
# ---------------------------------------------------------------------------


class GenerateLabellingQC(ScriptBuilder):
    """Walk a Morphologist subjects directory and write a labelling QC TSV."""

    def __init__(self):
        super().__init__(
            script_name="generate_labelling_qc",
            description=(
                "Walk a Morphologist subjects directory and write a TSV reporting, "
                "per scan that run_cortical_tiles.py selects (per subject with --path_to_graph), whether the "
                "labelled graphs for both hemispheres exist."
            ),
        )
        (
            self.add_argument(
                "input",
                help="Path to the Morphologist subjects directory (one subdirectory per subject).",
            )
            .add_argument(
                "output",
                help="Path to the output QC TSV file.",
            )
            .add_optional_argument(
                "--path_to_graph",
                "Optional override: relative path from each subject directory to the graph folder "
                "(same as --path_to_graph in run_cortical_tiles.py). "
                "With --bids, may contain a '*' wildcard. Default: one row per scan that run_cortical_tiles.py "
                "selects, keyed by its scan key.",
            )
            .add_argument(
                "--labelling_session",
                action=ExplicitLabellingSession,
                default=LABELLING_SESSION_DEFAULT,
                help=(
                    "Name of the labelling session subdirectory. When given, only that session is checked; "
                    "when omitted, with --path_to_graph the first existing folder of "
                    f"{', '.join(LABELLING_SESSION_CANDIDATES)}, without it the folder of the labelling set "
                    "run_cortical_tiles.py keeps."
                ),
            )
            .add_argument("--graph_label", action="append", default=None, metavar="LABEL", help=GRAPH_LABEL_HELP)
            .add_argument(
                "--session",
                default="",
                metavar="REGEX",
                help=GRAPH_FILTER_HELP.format(prefix="ses-", extra=SESSION_EXTRA),
            )
            .add_argument("--scan-choices", default="", metavar="FILE", help=SCAN_CHOICES_HELP)
            .add_flag(
                "--bids",
                "Interpret '*' in --path_to_graph as a glob wildcard (BIDS layout); without --path_to_graph, key and "
                "select scans as run_cortical_tiles.py --bids does.",
            )
            .add_optional_argument(
                "--njobs",
                "Number of parallel worker processes used to check subjects (default: 1).",
                type_=int,
                default=1,
            )
        )

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: .log/generate_labelling_qc_<stamp>.log next to the output TSV."""
        return compute_run_log_path(os.path.dirname(self.args.output), self.script_name, datetime.now().astimezone())

    def _fetch_selected_rows(self, input_abs: str) -> list[dict[str, str]] | None:
        """One row per scan run_cortical_tiles.py selects; one WARNING per undecided subject folder; None (after one
        ERROR) on a listing error, as stage 2 stops with status 2."""
        try:
            plan = compute_selected_plan(
                input_abs,
                self.args.graph_label,
                bids=self.args.bids,
                session=self.args.session,
                scan_choices=self.args.scan_choices,
            )
            check_loose_graphs(input_abs, plan.labels)
        except ValueError as error:  # LooseGraphError and ScanChoicesFileError included
            logger.error(str(error))
            return None
        for subject in sorted(plan.undecided):
            several = {os.path.join(input_abs, subject): plan.undecided[subject]}
            logger.warning(compute_several_sets_message(GraphListing(several_sets=several)))
        explicit = self.args.labelling_session if getattr(self.args, "labelling_session_explicit", False) else None
        return Parallel(n_jobs=self.args.njobs)(
            delayed(fetch_scan_row)(
                input_abs, plan.subjects[key], key, plan.pools[key], explicit=explicit, bids=self.args.bids
            )
            for key in sorted(plan.pools)
        )

    def run(self) -> int:
        """Walk subjects directory, check labelling graphs, write QC TSV; return 1 when no subject has qc 1."""
        subjects_dir = self.args.input
        if not os.path.isdir(subjects_dir):
            raise ValueError(f"Input is not a directory: {subjects_dir}")

        if self.args.path_to_graph is not None:
            rows = Parallel(n_jobs=self.args.njobs)(
                delayed(fetch_subject_row)(
                    subjects_dir,
                    subject,
                    self.args.path_to_graph,
                    labelling_session_candidates(self.args),
                    self.args.bids,
                )
                for subject in fetch_subject_names(subjects_dir)
            )
        else:
            rows = self._fetch_selected_rows(os.path.abspath(subjects_dir))
            if rows is None:
                return 2
        rows = sorted(rows, key=lambda r: r["participant_id"])
        save_qc_tsv(rows, self.args.output)

        total = len(rows)
        n_pass = sum(1 for r in rows if r["qc"] == "1")
        logger.output(f"Total: {total}  qc=1: {n_pass}  qc=0: {total - n_pass}")

        reason_counts = Counter(r["reason"] for r in rows if r["reason"])
        for reason, count in sorted(reason_counts.items()):
            logger.output(f"{reason}: {count}")

        for row in rows:
            if row["qc"] == "0":
                logger.error(f"labelling QC excluded {row['participant_id']}: {row['reason']}")
        if n_pass == 0:
            logger.fail(f"no subject passed the labelling QC, see {self.args.output}")
            return 1
        return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """Run the labelling QC script."""
    init_pipeline_process()
    return GenerateLabellingQC().main()


if __name__ == "__main__":
    exit(main())
