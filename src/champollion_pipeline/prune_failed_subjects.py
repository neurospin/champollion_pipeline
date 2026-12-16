#!/usr/bin/env python3
"""
Remove cortical_tiles outputs for subjects that failed QC.

Scans the cortical_tiles derivatives directory, reads a QC TSV/CSV file, and
deletes all files belonging to subjects with qc==0 or absent from the QC file.
This brings the output directory to the same state as if --sk_qc_path had been
passed to run_cortical_tiles.py from the start. With an acquisition column
(stage 1 --bids input_qc.tsv) the QC rows are matched per scan crop id.
"""

import logging
import os
import re
from collections.abc import Collection, Container, Mapping
from dataclasses import dataclass
from datetime import datetime
from os.path import exists, isdir, join
from pathlib import Path, PurePath

import numpy as np
import pandas as pd
from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION, compute_run_log_path
from champollion_pipeline.file_indexer.scan_id import ScanId, scan_key
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.utils.cortical_tiles_config import CROPS_DIRNAME, compute_versioned_crops_dir
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from champollion_pipeline.utils.qc_report import ACQUISITION_COLUMN, ID_COLUMN, QC_COLUMN, select_qc_row
from champollion_pipeline.utils.subject_name import subject_name_problem

logger = logging.getLogger(__name__)

CROP_SUFFIX = "_cropped_skeleton.nii.gz"
CROP_SIDES = ("L", "R")
SUBJECT_CSV_SUFFIX = "_subject.csv"


def _is_token_of(subject: str, text: str) -> bool:
    """True when subject occurs in text bounded on each side by '_', '.' or a text boundary."""
    return re.search(r"(?<![^_.])" + re.escape(subject) + r"(?![^_.])", text) is not None


def _matches(name: str, dirs: Collection[str], subject: str) -> bool:
    """True when subject is one of dirs or a whole '_'/'.' token of name."""
    return subject in dirs or _is_token_of(subject, name)


def _file_belongs_to(
    rel_path: PurePath, subjects: Collection[str], shadowing: Mapping[str, Collection[str]] | None = None
) -> bool:
    """True when a subject ID is a whole directory of rel_path or a whole '_'/'.' token of its name, unshadowed.

    '-' is not a delimiter, so sub-10 never matches sub-1. A subject does not count when one of its
    shadowing[subject] IDs (kept IDs holding it as a token) also matches rel_path.
    """
    shields = shadowing or {}
    dirs = set(rel_path.parent.parts)
    for subject in subjects:
        if _matches(rel_path.name, dirs, subject) and not any(
            _matches(rel_path.name, dirs, kept) for kept in shields.get(subject, ())
        ):
            return True
    return False


def _in_masks_scope(rel_path: PurePath, masks: str) -> bool:
    """True for a file outside crops/; for a file under crops/, True only when it lies under crops/<masks>/."""
    parts = rel_path.parts
    if parts[0] != CROPS_DIRNAME:
        return True
    return len(parts) > 2 and parts[1] == masks


def _crop_ids(side_dir: Path) -> set[str]:
    """<id> of each regular file <id>_cropped_skeleton.nii.gz of side_dir (empty when side_dir is missing)."""
    if not side_dir.is_dir():
        return set()
    return {
        f.name[: -len(CROP_SUFFIX)]
        for f in side_dir.iterdir()
        if f.is_file() and f.name.endswith(CROP_SUFFIX) and len(f.name) > len(CROP_SUFFIX)
    }


def _kept_rows_mask(qc_table: pd.DataFrame) -> pd.Series:
    """Per row, True when its qc is not 0 (pd.to_numeric with errors="coerce").

    0 and 0.0 fail; 1, an empty or a non-numeric cell pass, as _read_passing_subjects (qc != 0).
    """
    return pd.to_numeric(qc_table[QC_COLUMN], errors="coerce") != 0


def _scan_crop_id(subject: str, acquisition: str) -> str:
    """Crop id of one scan row: the BIDS key when the acquisition holds an entity, else the classic key.

    The BIDS key is the subject plus the ses-, acq-, run- and ana- entities of the acquisition folder; when
    it is the bare subject the folder names no entity and the classic key <subject>_<folder> applies
    (the bare subject for default_acquisition and the other NO_ACQUISITION_FOLDERS).
    """
    scan = ScanId(subject, acquisition, bids=True)
    bids_id = str(scan)
    return bids_id if bids_id != subject else scan_key(subject, scan.path_prefix + "/", False)


def _row_crop_ids(rows: pd.DataFrame) -> set[str]:
    """Crop ids (_scan_crop_id) of rows. O(rows)."""
    return {
        _scan_crop_id(subject, acquisition)
        for subject, acquisition in zip(rows[ID_COLUMN], rows[ACQUISITION_COLUMN], strict=True)
    }


def compute_kept_crop_ids(qc_table: pd.DataFrame) -> set[str]:
    """Crop ids (_scan_crop_id) of the rows whose qc is not 0. O(rows)."""
    return _row_crop_ids(qc_table[_kept_rows_mask(qc_table)])


def compute_conflicting_crop_ids(qc_table: pd.DataFrame) -> list[str]:
    """Sorted crop ids that are the crop id of a row whose qc is 0 and of a row whose qc is not 0.

    Two qc 0 rows of one crop id are no conflict. Same qc rule as compute_kept_crop_ids.
    """
    is_kept = _kept_rows_mask(qc_table)
    return sorted(_row_crop_ids(qc_table[~is_kept]) & _row_crop_ids(qc_table[is_kept]))


def compute_conflicting_participant_ids(qc_table: pd.DataFrame) -> list[str]:
    """Sorted participant_ids of a row whose qc is 0 and of a row whose qc is not 0 (_kept_rows_mask).

    Two qc 0 rows (or two non-0 rows) of one participant_id are no conflict. O(rows + n log n).
    """
    is_kept = _kept_rows_mask(qc_table)
    ids = qc_table[ID_COLUMN]
    return sorted(set(ids[~is_kept]) & set(ids[is_kept]))


def compute_participant_passes(qc_table: pd.DataFrame) -> dict[str, bool]:
    """participant_id -> True when its row's qc is not 0 (_kept_rows_mask), bool values.

    Pre: compute_conflicting_participant_ids(qc_table) == [] (repeated ids then share one verdict). O(rows).
    """
    return dict(zip(qc_table[ID_COLUMN], _kept_rows_mask(qc_table).tolist(), strict=True))


def compute_subject_folders(crop_id: str, row_ids: Container[str]) -> list[str]:
    """Sorted ids P in row_ids such that crop_id starts with P + "_": P = crop_id[:i] for each i with crop_id[i] == "_".

    O(len(crop_id)) membership tests, never a scan of row_ids.
    """
    return sorted(crop_id[:i] for i, char in enumerate(crop_id) if char == "_" and crop_id[:i] in row_ids)


def compute_ambiguous_crop_ids(crop_ids: Collection[str], passes: Mapping[str, bool]) -> list[str]:
    """Sorted crop ids not in passes whose subject folders hold both a True and a False verdict.

    Subject folders: compute_subject_folders(c, passes). O(sum len(c) + n log n).
    """
    return sorted(
        crop_id
        for crop_id in crop_ids
        if crop_id not in passes and len({passes[p] for p in compute_subject_folders(crop_id, passes)}) > 1
    )


def compute_kept_subject_keyed_ids(crop_ids: Collection[str], passes: Mapping[str, bool]) -> set[str]:
    """Crop ids whose judging row passes: the own row, else the first subject folder row (select_qc_row).

    Pre: compute_ambiguous_crop_ids(crop_ids, passes) == [] (so any candidate folder gives the same verdict).
    """
    kept: set[str] = set()
    for crop_id in crop_ids:
        folders = compute_subject_folders(crop_id, passes)
        row = select_qc_row(crop_id, passes, folders[0] if folders else None)
        if row is not None and passes[row]:
            kept.add(crop_id)
    return kept


def compute_shadowing_ids(pruned: Collection[str], kept: Collection[str]) -> dict[str, tuple[str, ...]]:
    """Per pruned ID, the sorted kept IDs holding it as a whole '_'/'.' token; IDs with none are left out.

    sub-006 pruned and sub-006_ses-V1 kept give {"sub-006": ("sub-006_ses-V1",)}. O(len(pruned) * len(kept)).
    """
    shadowing: dict[str, tuple[str, ...]] = {}
    for subject in sorted(pruned):
        holders = tuple(
            sorted(candidate for candidate in kept if candidate != subject and _is_token_of(subject, candidate))
        )
        if holders:
            shadowing[subject] = holders
    return shadowing


@dataclass(frozen=True)
class AggregatePlan:
    """Rows of one <region>/mask/<name>_subject.csv and its paired <name>.npy to filter out."""

    csv_path: Path
    npy_path: Path
    removed: tuple[int, ...]
    n_rows: int


def _paired_npy(csv_path: Path) -> Path:
    """<name>.npy beside <name>_subject.csv."""
    return csv_path.with_name(csv_path.name[: -len(SUBJECT_CSV_SUFFIX)] + ".npy")


def _read_subject_csv(csv_path: Path) -> pd.DataFrame:
    """Subject CSV as exact strings (no NA parsing); an empty file reads as no column."""
    try:
        return pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _npy_rows(npy_path: Path) -> int:
    """Row count of an array file read without pickle; ValueError for a 0-d array."""
    arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    if arr.ndim == 0:
        raise ValueError("0-d array")
    return arr.shape[0]


def _plan_pair(csv_path: Path, subjects: Collection[str]) -> tuple[AggregatePlan | None, str | None]:
    """Plan of one CSV/npy pair (None when no row matches or no npy), or its input-check problem."""
    npy_path = _paired_npy(csv_path)
    if not npy_path.is_file():
        return None, None
    df = _read_subject_csv(csv_path)
    if df.shape[1] == 0:
        return None, f"{csv_path}: no subject column"
    removed = tuple(int(i) for i in np.flatnonzero(df.iloc[:, 0].isin(list(subjects)).to_numpy()))
    if not removed:
        return None, None
    n_rows = len(df)
    try:
        arr_rows = _npy_rows(npy_path)
    except (OSError, ValueError) as exc:
        return None, f"{npy_path}: unreadable array ({exc})"
    if arr_rows != n_rows:
        return None, f"{npy_path}: {arr_rows} array rows but {n_rows} subject rows in {csv_path.name}"
    return AggregatePlan(csv_path=csv_path, npy_path=npy_path, removed=removed, n_rows=n_rows), None


def plan_aggregate_rows(crops_dir: str, subjects: Collection[str]) -> tuple[list[AggregatePlan], list[str]]:
    """Read-only. Plans (removed non-empty), sorted by csv_path, and one problem text per invalid pair."""
    plans: list[AggregatePlan] = []
    problems: list[str] = []
    for csv_path in sorted(Path(crops_dir).glob(f"*/mask/*{SUBJECT_CSV_SUFFIX}")):
        plan, problem = _plan_pair(csv_path, subjects)
        if problem is not None:
            problems.append(problem)
        elif plan is not None:
            plans.append(plan)
    return plans, problems


def _replace_via_tmp(path: Path, write, mode: str) -> None:
    """Write through an open handle on the sibling <name>.tmp, then os.replace it onto path."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, mode, **({"newline": ""} if "b" not in mode else {})) as fh:
        write(fh)
    os.replace(tmp, path)


def filter_aggregate_rows(plan: AggregatePlan) -> str | None:
    """Rewrite npy then csv without plan.removed rows, order kept; re-read both; problem text or None."""
    removed = list(plan.removed)
    arr = np.load(plan.npy_path, allow_pickle=False)
    df = _read_subject_csv(plan.csv_path)
    pruned = set(df.iloc[removed, 0])
    kept = np.delete(arr, removed, axis=0)
    df_kept = df.drop(index=removed)
    _replace_via_tmp(plan.npy_path, lambda fh: np.save(fh, kept), "wb")
    _replace_via_tmp(plan.csv_path, lambda fh: df_kept.to_csv(fh, index=False), "w")

    expected = plan.n_rows - len(removed)
    arr_rows = _npy_rows(plan.npy_path)
    df_after = _read_subject_csv(plan.csv_path)
    if not arr_rows == len(df_after) == expected:
        return (
            f"{plan.npy_path}: {arr_rows} array rows and {len(df_after)} subject rows after filtering, "
            f"expected {expected}"
        )
    if df_after.shape[1] and df_after.iloc[:, 0].isin(list(pruned)).any():
        return f"{plan.csv_path}: still lists a pruned subject after filtering"
    return None


class PruneFailedSubjects(ScriptBuilder):
    """Remove cortical_tiles outputs for QC-failing subjects."""

    def __init__(self):
        super().__init__(
            script_name="prune_failed_subjects",
            description="Remove cortical_tiles outputs for subjects that failed QC.",
        )
        (
            self.add_argument(
                "output",
                help="Absolute path to the cortical_tiles output directory "
                "(the directory passed as --output to run_cortical_tiles.py).",
            )
            .add_required_argument(
                "--qc",
                "Path to QC TSV/CSV file with 'participant_id' and 'qc' columns "
                "(same format as --sk-qc-path in run_cortical_tiles.py). "
                "Subjects with qc==0 or absent from this file will be removed. "
                "With an 'acquisition' column (stage 1 --bids input_qc.tsv) each row stands for the crop id of its "
                "scan and only crop ids of rows with qc==0 or of no row are removed.",
            )
            .add_flag("--dry-run", "Print files that would be deleted without deleting them.")
            .add_optional_argument(
                "--masks",
                "Mask version of the crops to prune: crops/<masks>/2mm under the derivatives directory "
                f"(default {DEFAULT_MASKS_VERSION}). Files under other crops/<version>/ trees are left untouched.",
                default=DEFAULT_MASKS_VERSION,
            )
        )

    def _discover_subjects(self, crops_dir: str) -> set[str]:
        """IDs of crops_dir/<region>/mask/<side>crops/<id>_cropped_skeleton.nii.gz, side in CROP_SIDES."""
        subjects: set[str] = set()
        for region_dir in Path(crops_dir).iterdir():
            if not region_dir.is_dir():
                continue
            for side in CROP_SIDES:
                subjects |= _crop_ids(region_dir / "mask" / f"{side}crops")
        return subjects

    def _read_passing_subjects(self, qc_path: str) -> set:
        """participant_ids of the rows whose qc is not 0."""
        table = self._read_qc_table(qc_path)
        return set(table.loc[_kept_rows_mask(table), ID_COLUMN])

    def _read_qc_table(self, qc_path: str) -> pd.DataFrame:
        """The QC file as exact strings: tab-separated for .tsv, else comma-separated; no NA parsing."""
        sep = "\t" if qc_path.endswith(".tsv") else ","
        return pd.read_csv(qc_path, sep=sep, dtype=str, keep_default_na=False)

    def _select_subjects(self, all_subjects: set[str]) -> tuple[set[str], dict[str, tuple[str, ...]]]:
        """(to_remove, shadowing): by crop id with an acquisition column; no acquisition column: _select_subject_keyed.

        Raises ValueError, before any listing or deletion, when the QC file has conflicting or ambiguous rows.
        """
        qc_table = self._read_qc_table(self.args.qc)
        if ACQUISITION_COLUMN not in qc_table.columns:
            return self._select_subject_keyed(all_subjects, qc_table)
        conflicting = compute_conflicting_crop_ids(qc_table)
        if conflicting:
            raise ValueError(
                f"Refusing to prune: --qc {self.args.qc} maps each of these crop ids to a row with qc 0 "
                f"and a row with a qc value other than 0: {conflicting}"
            )
        kept = compute_kept_crop_ids(qc_table)
        to_remove = all_subjects - kept
        return to_remove, compute_shadowing_ids(to_remove, kept)

    def _select_subject_keyed(
        self, all_subjects: set[str], qc_table: pd.DataFrame
    ) -> tuple[set[str], dict[str, tuple[str, ...]]]:
        """(to_remove, shadowing) without an acquisition column; ValueError on conflicting or ambiguous rows."""
        conflicting = compute_conflicting_participant_ids(qc_table)
        if conflicting:
            raise ValueError(
                f"Refusing to prune: --qc {self.args.qc} has a row with qc 0 and a row with a qc value other than 0 "
                f"for each of these participant_ids: {conflicting}"
            )
        passes = compute_participant_passes(qc_table)
        ambiguous = compute_ambiguous_crop_ids(all_subjects, passes)
        if ambiguous:
            raise ValueError(
                f"Refusing to prune: --qc {self.args.qc} has no row for each of these crop ids and the rows of their "
                f"candidate subject folders disagree on qc: {ambiguous}"
            )
        kept = compute_kept_subject_keyed_ids(all_subjects, passes)
        to_remove = all_subjects - kept
        return to_remove, compute_shadowing_ids(to_remove, kept | {p for p, ok in passes.items() if ok})

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: <output>/.log/prune_failed_subjects_<stamp>.log (<output> = derivatives)."""
        return compute_run_log_path(self.args.output, self.script_name, datetime.now().astimezone())

    def _resolve_crops_dir(self, derivatives_dir: str) -> str:
        """crops/<masks>/2mm under derivatives_dir; ValueError, before any deletion, when it cannot be used."""
        if not exists(derivatives_dir):
            raise ValueError(
                f"Derivatives directory not found: {derivatives_dir}\n"
                f"Expected {DERIVATIVES_FOLDER}/ inside {self.args.output}"
            )
        masks = self.args.masks
        reason = subject_name_problem(masks)
        if reason is not None:
            raise ValueError(f"Invalid --masks {masks!r}: {reason}.")
        crops_dir = compute_versioned_crops_dir(derivatives_dir, masks)
        if not isdir(crops_dir):
            message = f"Crops directory for --masks {masks} not found: {crops_dir}"
            legacy = join(derivatives_dir, CROPS_DIRNAME, "2mm")
            if isdir(legacy):
                message += (
                    f"; a legacy unversioned crops directory exists at {legacy}: rerun run_cortical_tiles.py on "
                    f"{self.args.output} to move it under crops/<masks_version>/2mm"
                )
            raise ValueError(message)
        return crops_dir

    def _delete_subject_files(
        self, derivatives_dir: str, to_remove: set[str], shadowing: Mapping[str, Collection[str]]
    ) -> int:
        """Delete (or list under --dry-run) the in-scope files of to_remove; return their count (P3/P4)."""
        deleted = 0
        for root, dirs, files in os.walk(derivatives_dir):
            dirs.sort()
            for fname in sorted(files):
                rel = PurePath(root, fname).relative_to(derivatives_dir)
                if _in_masks_scope(rel, self.args.masks) and _file_belongs_to(rel, to_remove, shadowing):
                    fpath = join(root, fname)
                    if self.args.dry_run:
                        logger.output(f"[dry-run] Would delete: {fpath}")
                    else:
                        os.remove(fpath)
                        logger.output(f"Removed: {fpath}")
                    deleted += 1
        return deleted

    def run(self):
        """Execute the prune operation."""
        derivatives_dir = join(self.args.output, DERIVATIVES_FOLDER)
        crops_dir = self._resolve_crops_dir(derivatives_dir)

        all_subjects = self._discover_subjects(crops_dir)
        to_remove, shadowing = self._select_subjects(all_subjects)

        if not to_remove:
            logger.output(f"All {len(all_subjects)} subjects pass QC. Nothing to prune in {crops_dir}.")
            return 0

        logger.output(f"Subjects to remove ({len(to_remove)}): {sorted(to_remove)}")

        plans, problems = plan_aggregate_rows(crops_dir, to_remove)
        if not self._check_aggregates(problems):
            return 1

        deleted = self._delete_subject_files(derivatives_dir, to_remove, shadowing)
        aggregates_ok = self._prune_aggregates(plans)

        action = "Would delete" if self.args.dry_run else "Deleted"
        logger.output(f"Summary: {len(to_remove)} subjects removed, {action.lower()} {deleted} files.")
        return 0 if aggregates_ok else 1

    def _check_aggregates(self, problems: list[str]) -> bool:
        """A1 per input-check problem; True when there is none."""
        for problem in problems:
            logger.error(f"Refusing to prune: {problem}.")
        return not problems

    def _prune_aggregates(self, plans: list[AggregatePlan]) -> bool:
        """P6 per plan under --dry-run; else filter each plan (P7, or A2 on a failed check). False after an A2."""
        ok = True
        for plan in plans:
            if self.args.dry_run:
                logger.output(
                    f"[dry-run] Would filter rows {list(plan.removed)} from: {plan.npy_path} and {plan.csv_path.name}"
                )
                continue
            problem = filter_aggregate_rows(plan)
            if problem is not None:
                logger.error(f"Aggregate check failed after filtering: {problem}.")
                ok = False
            else:
                logger.output(f"Filtered rows {list(plan.removed)} from: {plan.npy_path} and {plan.csv_path.name}")
        return ok


def main():
    init_pipeline_process()
    script = PruneFailedSubjects()
    return script.main()


if __name__ == "__main__":
    exit(main())
