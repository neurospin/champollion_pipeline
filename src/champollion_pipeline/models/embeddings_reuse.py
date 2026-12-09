"""Stage 4 reuse of an existing full_embeddings.csv without --overwrite: skip, trim or evaluate again."""

import csv
import logging
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from os.path import dirname, exists
from pathlib import Path
from typing import NamedTuple

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output/fail

from champollion_pipeline.models.embeddings_qc import EMBEDDINGS_ID_COLUMN, remove_subject_rows
from champollion_pipeline.utils.qc_report import ID_COLUMN, read_crop_subjects, read_qc_tsv

INPUT_QC_FILENAME = "input_qc.tsv"


class ExistingEmbeddingsPlan(NamedTuple):
    """What stage 4 does, without --overwrite, with a model's existing full_embeddings.csv."""

    evaluate: bool  # run evaluate.py for this model
    drop: frozenset[str]  # ids whose rows leave the file: subjects absent from the run


def plan_existing_embeddings(
    file_ids: Sequence[str] | None,
    listed: frozenset[str],
    excluded: frozenset[str],
    run_ids: frozenset[str] | None,
) -> ExistingEmbeddingsPlan:
    """Decide whether an existing embeddings file is evaluated again and which rows leave it.

    ``kept`` is ``listed - excluded``. No subject list: skip, nothing dropped. No table: evaluate. Otherwise the
    rows of ids absent from ``run_ids`` (``listed`` when None) are dropped, and the file is evaluated again only
    when a kept subject has no row.
    """
    if not listed:
        return ExistingEmbeddingsPlan(False, frozenset())
    if file_ids is None:
        return ExistingEmbeddingsPlan(True, frozenset())
    held = frozenset(file_ids)
    drop = held - (run_ids if run_ids is not None else listed)
    return ExistingEmbeddingsPlan(not (listed - excluded) <= held, drop)


def read_embeddings_lines(path: str) -> tuple[str, list[tuple[str, str]]] | None:
    """The header line and one (ID cell, raw line) per data line of an embeddings CSV; None when no table.

    Line ends are kept; blank lines are left out; a line too short for the ID cell gives id "". None when the file
    cannot be read or its header has no ID cell.
    """
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            lines = handle.readlines()
        header = next(csv.reader(lines[:1]), [])
        if EMBEDDINGS_ID_COLUMN not in header:
            return None
        id_index = header.index(EMBEDDINGS_ID_COLUMN)
        rows = []
        for line in lines[1:]:
            if not line.strip():
                continue
            cells = next(csv.reader([line]), [])
            rows.append((cells[id_index] if len(cells) > id_index else "", line))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return lines[0], rows


def write_reused_rows(path: str, reused: Mapping[str, str]) -> None:
    """Replace, atomically, the data lines of ``path`` whose ID is in ``reused`` with the reused line.

    Header and row order stay those of ``path``; a file that reads as no table is left untouched.
    """
    table = read_embeddings_lines(path)
    if table is None:
        return
    header, rows = table
    lines = [header]
    for row_id, line in rows:
        if row_id in reused:
            line = reused[row_id] if reused[row_id].endswith(("\n", "\r")) else reused[row_id] + "\n"
        lines.append(line)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=dirname(path), prefix=".reused_", suffix=".tmp", delete=False
    ) as temp:
        temp_path = temp.name
    try:
        Path(temp_path).write_text("".join(lines), encoding="utf-8", newline="")
        shutil.copymode(path, temp_path)
        os.replace(temp_path, path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise


def read_run_ids(input_qc_path: str) -> frozenset[str] | None:
    """The participant_ids of the run's input_qc.tsv; None when that file does not exist (input QC not run)."""
    if not exists(input_qc_path):
        return None
    return frozenset(str(row[ID_COLUMN]) for row in read_qc_tsv(input_qc_path))


def log_dropped_rows(log: logging.Logger, saving_path: str, n_dropped: int) -> None:
    """Log on ``log`` at INFO the count of rows of subjects absent from input_qc.tsv that left ``saving_path``."""
    if n_dropped >= 1:
        log.info(f"{saving_path}: dropped {n_dropped} row(s) of subjects absent from {INPUT_QC_FILENAME}")


def plan_existing_file(  # noqa: PLR0913 - the logger and label of the stage beside the four planning inputs
    log: logging.Logger,
    label: str,
    saving_path: str,
    subjects_path: str,
    excluded: frozenset[str],
    run_ids: frozenset[str] | None,
) -> tuple[bool, dict[str, str], int]:
    """Act on an existing embeddings file without --overwrite; return evaluate, the reused lines, the drop count.

    Not evaluated: logs [SKIP] on ``log``, removes the rows of subjects absent from the run and logs their count.
    Evaluated: the reused lines are the first previous line of each kept subject (a subject with two previous rows
    reuses the first); the drop count is the number of previous lines whose id leaves the file.
    """
    previous = read_embeddings_lines(saving_path)
    rows = previous[1] if previous is not None else []
    listed = frozenset(read_crop_subjects(subjects_path))
    plan = plan_existing_embeddings(
        [row_id for row_id, _line in rows] if previous is not None else None, listed, excluded, run_ids
    )
    if not plan.evaluate:
        log.trace(f"[SKIP] {label} — already exists (--overwrite to recompute)")
        if plan.drop:
            log_dropped_rows(log, saving_path, remove_subject_rows(saving_path, plan.drop))
        return False, {}, 0
    kept = listed - excluded
    reused: dict[str, str] = {}
    for row_id, line in rows:
        if row_id in kept:
            reused.setdefault(row_id, line)
    return True, reused, sum(1 for row_id, _line in rows if row_id in plan.drop)
