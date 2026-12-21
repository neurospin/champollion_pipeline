#!/usr/bin/env python3
"""
Script to generate graphs with morphologist from the user's raw data.
"""

import argparse
import contextlib
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from os import getcwd
from os.path import basename, join
from typing import NamedTuple

from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.derivatives_layout import (
    DERIVATIVES_DIRNAME,
    MORPHOLOGIST_DERIVATIVES_FOLDER,
    compute_run_log_derivatives_dir,
    compute_run_log_path,
)
from champollion_pipeline.file_indexer.scan_id import SCAN_KEY_PARTS
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.stage_progress import SubjectCounts, write_progress
from champollion_pipeline.utils.input_kind import T1_SUFFIXES, find_t1_files, stage1_subjects_dir
from champollion_pipeline.utils.lib import NO_SULCAL_RECOGNITION_OPTION
from champollion_pipeline.utils.nifti_check import check_nifti_inputs
from champollion_pipeline.utils.qc_report import ACQUISITION_COLUMN, write_qc_tsv

INPUT_QC_FILENAME = "input_qc.tsv"
DUPLICATE_SUBJECT = "duplicate_subject"
NO_BIDS_SUBJECT = "no_bids_subject"
NO_BIDS_ENTITY = "no_bids_entity"
DEFAULT_ACQUISITION = "default_acquisition"
T1W_ENDING = "_T1w"  # input_kind's _BIDS_T1_ENDING is private
# Seconds between two graph searches while morphologist-cli runs.
# Read through the module global at every wait, so it is never copied at start.
PROGRESS_SCAN_SECONDS = 5
GRAPH_SUBFOLDERS = ("default_analysis", "folds", "3.1")  # below t1mri/<acquisition>
GRAPH_SIDES = ("L", "R")
_TRAILER_INPUT_CHECK_HELP = (
    "Judge each gzip-compressed input by its gzip size trailer (ISIZE) instead of decompressing it, with the full "
    "check whenever the trailer differs from the expected size; blind spot: a file whose deflate stream is damaged "
    "before an intact size trailer gets qc 1 under this option (the default full check flags it truncated)."
)

# Sulcal recognition runs by default since release 1.0.1: the old opt-in is refused, naming the opt-out.
REMOVED_SULCAL_RECOGNITION_OPTION = "--enable-sulcal-recognition"
REMOVED_SULCAL_RECOGNITION_MESSAGE = (
    f"{REMOVED_SULCAL_RECOGNITION_OPTION} was removed: sulcal recognition now runs by default; "
    f"give {NO_SULCAL_RECOGNITION_OPTION} to skip it (edit replay configs that set the old option)"
)

logger = logging.getLogger(__name__)


def _is_removed_option(arg: str) -> bool:
    """True when ``arg`` is the removed --enable-sulcal-recognition option, bare or with an ``=value``."""
    return arg == REMOVED_SULCAL_RECOGNITION_OPTION or arg.startswith(f"{REMOVED_SULCAL_RECOGNITION_OPTION}=")


def _participant_id(name: str) -> str:
    """Return ``name`` without its first matching T1_SUFFIXES suffix; the whole name if that leaves nothing."""
    for suffix in T1_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)] or name
    return name


def _parse_njobs(text: str) -> int:
    """Value of --njobs: an integer of at least 1; anything else is an argparse error (exit status 2)."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer of at least 1, got {text!r}")
    return value


def _is_ascii_alnum(text: str) -> bool:
    """True when ``text`` is non-empty and only ASCII letters or digits."""
    return text.isascii() and text.isalnum()


def _bids_entity(entity: str) -> tuple[str, str] | None:
    """Return (key, label) of a ``key-label`` BIDS entity, both ASCII letters or digits, else None."""
    key, sep, label = entity.partition("-")
    if sep != "-" or not _is_ascii_alnum(key) or not _is_ascii_alnum(label):
        return None
    return key, label


class _InputKey(NamedTuple):
    """QC key of one input file: participant_id, acquisition folder ("" when none) and refusal reason ("" when none)."""

    participant_id: str
    acquisition: str
    refusal: str


def _bids_name_text(name: str, participant_id: str) -> str:
    """Text between sub-<label>_ and the _T1w ending or the file extension; "" when there is none.

    A lone ``_`` (``sub-01__T1w``) stays as text, so that name is refused rather than read as having none.
    """
    rest = _participant_id(name).removeprefix(participant_id).removesuffix(T1W_ENDING)
    return rest.removeprefix("_") or rest


def _compute_bids_key(name: str) -> _InputKey:
    """QC key of a BIDS-named file: sub-<label>, its acquisition folder, and its refusal.

    The acquisition folder is the file name text after sub-<label>_, verbatim, or default_acquisition when there is
    none. A name not starting with sub-<label> is refused as no_bids_subject (empty folder); a text holding a part
    other than a ``key-value`` entity is refused as no_bids_entity (the text kept as folder).
    """
    participant_id = _bids_participant_id(name)
    if participant_id is None:
        return _InputKey(_participant_id(name), "", NO_BIDS_SUBJECT)
    text = _bids_name_text(name, participant_id)
    if not text:
        return _InputKey(participant_id, DEFAULT_ACQUISITION, "")
    if all(_bids_entity(part) for part in text.split("_")):
        return _InputKey(participant_id, text, "")
    return _InputKey(participant_id, text, NO_BIDS_ENTITY)


def _compute_entity_key(acquisition: str) -> tuple[str | None, ...]:
    """Values of the SCAN_KEY_PARTS entities of an acquisition folder, None for an absent one.

    The first value of each key counts, so an absent entity equals only an absent one and the order of the
    entities in the folder text does not count.
    """
    values: dict[str, str] = {}
    for part in acquisition.split("_"):
        entity = _bids_entity(part)
        if entity is not None:
            values.setdefault(*entity)
    return tuple(values.get(key) for key in SCAN_KEY_PARTS)


def _bids_participant_id(name: str) -> str | None:
    """Return ``sub-<label>`` of a BIDS file name, the label ended by ``_`` or ``.``, else None."""
    subject = _bids_entity(name.partition(".")[0].split("_")[0])
    if subject is None or subject[0] != "sub":
        return None
    return f"sub-{subject[1]}"


def _compute_graph_paths(subjects_dir: str, row: Mapping[str, object], is_bids: bool) -> tuple[str, str]:
    """Paths of the L and R graphs of one input_qc.tsv row. No I/O.

    The folder is <subjects_dir>/<participant_id>/t1mri/<acquisition>/default_analysis/folds/3.1, the acquisition
    being the row's acquisition column under --bids, default_acquisition without it.
    """
    participant_id = str(row["participant_id"])
    acquisition = str(row[ACQUISITION_COLUMN]) if is_bids else DEFAULT_ACQUISITION
    folder = join(subjects_dir, participant_id, "t1mri", acquisition, *GRAPH_SUBFOLDERS)
    left, right = (join(folder, f"{side}{participant_id}.arg") for side in GRAPH_SIDES)
    return left, right


def _compute_subject_counts(
    rows: Sequence[Mapping[str, object]], done: int, is_finished: bool, n_left_out: int = 0
) -> SubjectCounts:
    """Subject counts of the input_qc.tsv rows with ``done`` kept scans done. No I/O.

    total = rows, skipped = rows with qc 0 plus the ``n_left_out`` qc 1 rows left out of morphologist-cli;
    failed = kept rows handed to morphologist-cli and not done once it has exited, else 0.
    """
    skipped = sum(1 for row in rows if row["qc"] == 0) + n_left_out
    kept = sum(1 for row in rows if row["qc"] == 1)
    failed = kept - n_left_out - done if is_finished else 0
    return SubjectCounts(total=len(rows), done=done, failed=failed, skipped=skipped)


def _has_fresh_graphs(paths: tuple[str, str], run_start: float) -> bool:
    """True when both graphs are regular files modified at or after ``run_start``. Never raises.

    A graph that cannot be read (missing included) counts as missing.
    """
    for path in paths:
        try:
            info = os.stat(path)
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_mtime < run_start:
            return False
    return True


class _SubjectProgress:
    """Stage 1 subject progress in <subjects_dir>/progress.json (Observer of the Morphologist graph folders).

    Written once after the input QC, rewritten by a daemon search thread every PROGRESS_SCAN_SECONDS only when the
    counts change (failed 0), and written once more after morphologist-cli exits (failed = kept scans not done).
    """

    def __init__(
        self,
        subjects_dir: str,
        rows: Sequence[Mapping[str, object]],
        is_bids: bool,
        run_start: float,
        left_out: Collection[tuple[str, str]] = frozenset(),
    ):
        self._subjects_dir = subjects_dir
        self._rows = list(rows)
        self._run_start = run_start
        kept_graphs = [_compute_graph_paths(subjects_dir, row, is_bids) for row in self._rows if row["qc"] == 1]
        self._kept_graphs = [paths for paths in kept_graphs if paths not in left_out]
        self._n_left_out = len(kept_graphs) - len(self._kept_graphs)
        self._last_saved: SubjectCounts | None = None
        self._stop = threading.Event()

    def _save(self, counts: SubjectCounts) -> bool:
        """Write ``counts``; keep them as the last write only when the file was replaced."""
        saved = write_progress(self._subjects_dir, **counts.as_dict())
        if saved:
            self._last_saved = counts
        return saved

    def save_start(self) -> bool:
        """Write the counts of the input QC (done and failed 0); True when the file was written."""
        return self._save(_compute_subject_counts(self._rows, 0, False, self._n_left_out))

    def save_final(self) -> bool:
        """Write the final counts of a run that starts no morphologist-cli; True when the file was written."""
        return self._save(_compute_subject_counts(self._rows, 0, True, self._n_left_out))

    def _count_done(self) -> int:
        """Number of kept scans whose two graphs were written during this run."""
        return sum(1 for paths in self._kept_graphs if _has_fresh_graphs(paths, self._run_start))

    def _save_if_changed(self) -> None:
        """Write the running counts only when they differ from the last write (a failed write is retried)."""
        counts = _compute_subject_counts(self._rows, self._count_done(), False, self._n_left_out)
        if counts != self._last_saved:
            self._save(counts)

    def _search_loop(self) -> None:
        """Search the graphs every PROGRESS_SCAN_SECONDS (read at each wait) until stopped."""
        while not self._stop.wait(PROGRESS_SCAN_SECONDS):
            self._save_if_changed()

    @contextlib.contextmanager
    def searching(self) -> Iterator[None]:
        """Search the graphs from a daemon thread while the body runs, then write the final counts.

        The final write runs in ``finally``, after the thread has stopped, so it also follows a KeyboardInterrupt
        (raised once the child has exited) and only one thread ever writes at a time.
        """
        thread = threading.Thread(target=self._search_loop, name="morphologist-progress", daemon=True)
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join()
            self._save(_compute_subject_counts(self._rows, self._count_done(), True, self._n_left_out))


class GenerateMorphologistGraphs(ScriptBuilder):
    """Script for generating graphs with morphologist."""

    def __init__(self):
        super().__init__(
            script_name="morphologist_graphs_generator",
            description="Generating graphs with morphologist from the user raw data.",
        )
        # Configure arguments using method chaining
        (
            self.add_argument("input", help="Absolute path to the user's raw data.")
            .add_argument(
                "output",
                help="Absolute path to the generated graphs from morphologist. "
                "Morphologist will create a $output/derivatives/morphologist-6.0/ "
                "directory for output generations.",
            )
            .add_flag("--parallel", "Enable parallel processing using Soma-Workflow (--swf).")
            .add_flag(
                NO_SULCAL_RECOGNITION_OPTION,
                "Skip Morphologist's sulcal recognition (default: it runs and labels the graphs, 10-20 min per "
                "subject); unlabelled graphs give no whole-brain volume in stage 2 and no sulcal snapshots in stage 6.",
            )
            .add_flag(
                "--bids",
                "Input is BIDS-named: morphologist-cli gets subject sub-<label> and, as acquisition folder, the file "
                "name text between sub-<label> and _T1w (default_acquisition when none).",
            )
            .add_flag(
                "--overwrite",
                "Recompute the Morphologist graphs of input files whose two graphs already exist "
                "(default: leave those files out of morphologist-cli).",
            )
            .add_optional_argument(
                "--njobs",
                "Number of processes of the input NIfTI check (default: the CPU count; at most one per input file).",
                default=None,
                type_=_parse_njobs,
            )
            .add_flag("--trailer-input-check", _TRAILER_INPUT_CHECK_HELP)
        )
        # The input_qc.tsv rows of the last input QC, read by the subject progress of run().
        self._input_qc_rows: list[dict[str, object]] = []

    def parse_args(self, args: Sequence[str] | None = None) -> argparse.Namespace:
        """Refuse the removed --enable-sulcal-recognition option (one ERROR, exit 2), else parse ``args``.

        The refusal comes before argparse, so it also wins over --help; ``args`` None reads sys.argv[1:].
        """
        argv = sys.argv[1:] if args is None else list(args)
        if any(_is_removed_option(arg) for arg in argv):
            logger.error(REMOVED_SULCAL_RECOGNITION_MESSAGE)
            raise SystemExit(2)
        return super().parse_args(argv)

    def _get_input_files(self):
        """Return the T1 files of the input directory, as paths relative to it."""
        return find_t1_files(self.args.input)

    def _input_key(self, name: str) -> _InputKey:
        """QC key of one input file name, folders excluded."""
        if self.args.bids:
            return _compute_bids_key(name)
        return _InputKey(_participant_id(name), "", "")

    def _attribute_args(self, kept: list[str]) -> list[str]:
        """capsul -a arguments naming the subject and acquisition folder of the kept files under --bids, else none.

        One file gets plain values, several get lists in ``kept`` order (capsul iterates over them). Only kept files
        reach here, so each value holds only ASCII letters, digits, ``-`` and ``_``.
        """
        if not self.args.bids:
            return []
        keys = [self._input_key(basename(name)) for name in kept]
        if len(keys) == 1:
            return ["-a", f"subject={keys[0].participant_id}", "-a", f"acquisition={keys[0].acquisition}"]
        subjects = [key.participant_id for key in keys]
        acquisitions = [key.acquisition for key in keys]
        return ["-a", f"subject={subjects!r}", "-a", f"acquisition={acquisitions!r}"]

    @staticmethod
    def _find_colliding_scans(groups: dict[tuple[str, str], list[tuple[str, str]]]) -> set[tuple[str, str]]:
        """Scans of one participant whose different acquisition folders hold equal SCAN_KEY_PARTS entities.

        Only scans none of whose files is refused count (a refused one goes out on its own reason).
        """
        index: dict[tuple[str, tuple[str | None, ...]], list[tuple[str, str]]] = {}
        for scan, files in groups.items():
            if not any(refusal for _, refusal in files):
                index.setdefault((scan[0], _compute_entity_key(scan[1])), []).append(scan)
        return {scan for scans in index.values() if len(scans) > 1 for scan in scans}

    @staticmethod
    def _compute_scan_refusal(files: list[tuple[str, str]], collides: bool) -> tuple[str, ...] | None:
        """QC reasons of one scan from its (relative path, refusal) files without reading them; None when its one
        file needs the header check."""
        if len(files) > 1 or collides:
            return (DUPLICATE_SUBJECT,)
        refusal = files[0][1]
        if refusal:
            return (refusal,)
        return None

    def _compute_input_qc(self, input_files: list[str]) -> tuple[list[dict[str, object]], set[str]]:
        """The input_qc.tsv rows of input_files (participant_id, qc an int, reason, acquisition under --bids) and the
        kept relative paths. Writes nothing and logs nothing (check_nifti_inputs only reads).

        The scans left for the header check are checked in one check_nifti_inputs call over --njobs processes; the
        rows follow the sorted scans whatever order the checks finish in.
        """
        groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for name in input_files:
            key = self._input_key(basename(name))
            groups.setdefault((key.participant_id, key.acquisition), []).append((name, key.refusal))
        colliding = self._find_colliding_scans(groups) if self.args.bids else set()

        scans = sorted(groups.items())
        refusals = [self._compute_scan_refusal(files, scan in colliding) for scan, files in scans]
        to_check = [
            join(self.args.input, files[0][0])
            for (_, files), refused in zip(scans, refusals, strict=True)
            if refused is None
        ]
        checked = iter(check_nifti_inputs(to_check, self.args.njobs, by_trailer=self.args.trailer_input_check))

        rows: list[dict[str, object]] = []
        kept = set()
        for (scan, files), refused in zip(scans, refusals, strict=True):
            reasons = tuple(next(checked)) if refused is None else refused
            row: dict[str, object] = {"participant_id": scan[0], "qc": 0 if reasons else 1, "reason": ";".join(reasons)}
            if self.args.bids:
                row[ACQUISITION_COLUMN] = scan[1]
            rows.append(row)
            if not reasons:
                kept.add(files[0][0])
        return rows, kept

    def _run_input_qc(self, input_files):
        """Check each input file, write input_qc.tsv, log each exclusion, and return the kept relative paths."""
        rows, kept = self._compute_input_qc(input_files)
        self._input_qc_rows = rows
        qc_path = join(self.args.output, DERIVATIVES_DIRNAME, MORPHOLOGIST_DERIVATIVES_FOLDER, INPUT_QC_FILENAME)
        write_qc_tsv(qc_path, rows, extra_columns=(ACQUISITION_COLUMN,) if self.args.bids else ())
        for row in rows:
            if row["qc"] == 0:
                logger.error("input QC excluded %s: %s", row["participant_id"], row["reason"])
        if not kept:
            logger.fail("no input file passed the input QC, see %s", qc_path)
        return [name for name in input_files if name in kept]

    def _find_left_out(self, kept: list[str]) -> dict[str, tuple[str, str]]:
        """Kept files whose two graphs exist, mapped to their graph paths; {} under --overwrite.

        Logs one [SKIP] record per file left out, naming its participant_id and acquisition folder.
        """
        if self.args.overwrite:
            return {}
        subjects_dir = stage1_subjects_dir(self.args.output)
        left_out: dict[str, tuple[str, str]] = {}
        for name in kept:
            key = self._input_key(basename(name))
            row = {"participant_id": key.participant_id, ACQUISITION_COLUMN: key.acquisition}
            paths = _compute_graph_paths(subjects_dir, row, self.args.bids)
            if _has_fresh_graphs(paths, float("-inf")):
                left_out[name] = paths
                folder = key.acquisition if self.args.bids else DEFAULT_ACQUISITION
                logger.trace(
                    "[SKIP] %s/%s: Morphologist graphs exist (--overwrite to recompute)", key.participant_id, folder
                )
        return left_out

    def compute_input_qc_rows(self) -> list[dict[str, object]]:  # noqa: V103 - used by plan_mode
        """The rows the input QC of run() would write to input_qc.tsv; [] when run() stops before it. Writes nothing.
        The output folder is not checked: an absent one gives the rows written once the run created it."""
        if not self.validate_paths([self.args.input]):
            return []
        return self._compute_input_qc(self._get_input_files())[0]

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: <output>/derivatives/morphologist-6.0/.log/morphologist_<stamp>.log."""
        return compute_run_log_path(
            compute_run_log_derivatives_dir("morphologist", self.args.output),
            "morphologist",
            datetime.now().astimezone(),
        )

    def run(self):
        """Execute the morphologist script."""
        run_start = time.time()
        logger.trace(f"Current working directory: {getcwd()}")

        # Validate paths
        if not self.validate_paths([self.args.input, self.args.output]):
            raise ValueError("generate_morphologist_graphs.py: Please input valid paths.")

        input_files = self._get_input_files()
        try:
            kept = self._run_input_qc(input_files)
        except BrokenProcessPool as error:
            logger.error(
                "stage 1 input NIfTI check failed: BrokenProcessPool, a check worker process ended abruptly (%s)", error
            )
            return 1
        left_out = self._find_left_out(kept)
        to_run = [name for name in kept if name not in left_out]
        progress = _SubjectProgress(
            stage1_subjects_dir(self.args.output),
            self._input_qc_rows,
            self.args.bids,
            run_start,
            frozenset(left_out.values()),
        )
        progress.save_start()
        if not kept:
            return 1
        if not to_run:
            progress.save_final()
            return 0

        # Build command
        # Nonoverlap is the format with a t1mri folder, with or without --bids: left alone, morphologist-cli
        # picks morphologist-bids-2.0, which has none, so stages 2+ would find no scan. With --bids the
        # subject and acquisition attributes place each file at sub-<label>/t1mri/<acquisition folder>.
        io_format = "morphologist-auto-nonoverlap-1.0"
        cmd = [
            "morphologist-cli",
            *to_run,
            self.args.output,
            "--",
            "--if",
            io_format,
            "--of",
            io_format,
            *self._attribute_args(to_run),
        ]

        # Add parallel processing flag (capsul options come first)
        if self.args.parallel:
            cmd.append("--swf")

        # Sulcal recognition runs by default; --no-sulcal-recognition skips it (process parameters come last)
        # Must disable BOTH sulci_labelling and sulcal_morphometry (which depends on it)
        # CAPSUL pipeline_steps do not cascade dependencies automatically
        # One argv element, no quotes: without a shell nothing strips them (NTUI: no shell sees user names).
        if self.args.no_sulcal_recognition:
            cmd.append("pipeline_steps=sulci_labelling=False, sulcal_morphometry=False")

        with progress.searching():
            return self.execute_command(cmd, shell=False, cwd=self.args.input)


def main():
    """Main entry point."""
    init_pipeline_process()
    script = GenerateMorphologistGraphs()
    return script.main()


if __name__ == "__main__":
    exit(main())
