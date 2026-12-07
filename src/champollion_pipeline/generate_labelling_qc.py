#!/usr/bin/env python3
"""
Walk a Morphologist subjects directory and write a labelling QC TSV.

Reports, per scan that run_cortical_tiles.py selects (per subject with --path_to_graph), whether the
labelled graphs that cortical_tiles' remove_ventricle needs (both hemispheres) exist. The row builders live in
generate_labelling_qc_rows.py; their names stay importable from this module.

TASK-199 / COMP-LABELLING-QC.
"""

import logging
import os
from collections import Counter
from datetime import datetime

from champollion_utils.script_builder import ScriptBuilder
from joblib import Parallel, delayed

from champollion_pipeline.derivatives_layout import compute_run_log_path
from champollion_pipeline.generate_labelling_qc_rows import (
    QC_COLUMNS,
    REASON_NO_SESSION_DIR,
    check_loose_graphs,
    compute_selected_plan,
    discover_graph_folder,
    fetch_scan_row,
    fetch_subject_names,
    fetch_subject_row,
    find_graph_dir,
    find_kept_session,
    make_scan_path_filter,
    save_qc_tsv,
)
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.run_cortical_tiles_graphs import (
    GRAPH_FILTER_HELP,
    GRAPH_LABEL_HELP,
    SCAN_CHOICES_HELP,
    SESSION_EXTRA,
    GraphListing,
    compute_several_sets_message,
)
from champollion_pipeline.utils.lib import (
    LABELLING_SESSION_CANDIDATES,
    ExplicitLabellingSession,
    labelling_session_candidates,
)

# The row functions live in generate_labelling_qc_rows; they stay importable from here.
__all__ = [
    "LABELLING_SESSION_DEFAULT",
    "QC_COLUMNS",
    "REASON_NO_SESSION_DIR",
    "GenerateLabellingQC",
    "check_loose_graphs",
    "compute_selected_plan",
    "discover_graph_folder",
    "fetch_scan_row",
    "fetch_subject_names",
    "fetch_subject_row",
    "find_graph_dir",
    "find_kept_session",
    "main",
    "make_scan_path_filter",
    "save_qc_tsv",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LABELLING_SESSION_DEFAULT = LABELLING_SESSION_CANDIDATES[0]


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
